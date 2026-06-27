#!/usr/bin/env python3
"""
Confidence Cascade / Back-off Ensemble — Mission A2

Architecture:
  Primary ranker  : IC-weighted ancestor-closure Jaccard (IC-closure) — node 2bb76e19
  Secondary ranker: STRING PPI propagation of exact-term Jaccard baseline — node 62fdb540
  Confidence proxy: tuned on val from several candidates (query IC sum, n raw terms,
                    n matched genes, max IC-closure score)
  Cascade rule    : confidence proxy < θ  → use STRING-propagated Jaccard scores
                    confidence proxy ≥ θ  → keep IC-closure scores unchanged

Rigor:
  - θ and α tuned ONLY on val split carved from 80% train
  - 1,340 test diseases are FROZEN
  - Paired bootstrap CI (10k resamples) on MRR and Hits@k
  - HEAD/TAIL breakdown: rank≤200 vs rank>200 in IC-closure on test

Guardrail: strictly non-diagnostic. Public data only. No patient data.
"""

import gzip
import json
import math
import random
import time
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA         = Path("/home/user/research/data")
OUT_DIR      = Path("/home/user/research/hpo-cascade-ensemble")
STRING_LINKS = DATA / "9606.protein.links.v12.0.txt.gz"
STRING_INFO  = DATA / "9606.protein.info.v12.0.txt.gz"

SEED_MAIN       = 42     # frozen test split (matches parent nodes)
SEED_VAL        = 43     # val sub-split from train (independent of test)
STRING_MIN_CONF = 700
ALPHAS          = [0.1, 0.3, 0.5, 0.7]
VAL_FRACTION    = 0.20   # fraction of train → val
BOOTSTRAP_REPS  = 10_000


# ── HPO parsing helpers ───────────────────────────────────────────────────────

def parse_obo_parents(obo_path):
    parents = defaultdict(list)
    current_id, is_obsolete, in_term = None, False, False
    with open(obo_path) as fh:
        for line in fh:
            line = line.rstrip()
            if line == "[Term]":
                in_term, current_id, is_obsolete = True, None, False
            elif line == "" and in_term:
                in_term, current_id = False, None
            elif in_term:
                if line.startswith("id: "):
                    current_id = line[4:].strip()
                elif line.startswith("is_a: ") and current_id and not is_obsolete:
                    parents[current_id].append(line[6:].split("!")[0].strip())
                elif line.startswith("is_obsolete: true"):
                    is_obsolete = True
    return dict(parents)


def build_closure(parents):
    memo = {}
    def anc(t):
        if t in memo:
            return memo[t]
        res = set()
        for p in parents.get(t, []):
            res.add(p); res |= anc(p)
        memo[t] = frozenset(res)
        return memo[t]
    all_terms = set(parents.keys())
    for ps in parents.values():
        all_terms.update(ps)
    for t in all_terms:
        anc(t)
    return memo


def make_expander(closure):
    cache = {}
    def expand_one(t):
        if t not in cache:
            cache[t] = frozenset({t} | closure.get(t, frozenset()))
        return cache[t]
    def expand(terms):
        out = set()
        for t in terms:
            out |= expand_one(t)
        return frozenset(out)
    return expand


def load_omim_hpos(path):
    d = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            if p[0].startswith("OMIM:") and p[10] == "P" and p[2] != "NOT":
                d[p[0]].add(p[3])
    return {k: frozenset(v) for k, v in d.items()}


def load_all_hpos(path):
    d = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            if p[10] == "P" and p[2] != "NOT":
                d[p[0]].add(p[3])
    return {k: frozenset(v) for k, v in d.items()}


def load_gd_hpos(path):
    d = defaultdict(set)
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("hpo_id"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 5:
                d[(p[3], p[4])].add(p[0])
    return {k: frozenset(v) for k, v in d.items()}


# ── Metrics helpers ───────────────────────────────────────────────────────────

def rr_to_metrics(rr: np.ndarray, label="") -> dict:
    n = len(rr)
    if n == 0:
        return {"n": 0, "MRR": 0.0, "Hits@1": 0.0, "Hits@5": 0.0,
                "Hits@10": 0.0, "Hits@50": 0.0}
    ranks = np.round(1.0 / rr).astype(int)
    m = {
        "n": n,
        "MRR":     float(np.mean(rr)),
        "Hits@1":  float(np.mean(ranks <= 1)),
        "Hits@5":  float(np.mean(ranks <= 5)),
        "Hits@10": float(np.mean(ranks <= 10)),
        "Hits@50": float(np.mean(ranks <= 50)),
    }
    if label:
        print(f"  {label}: MRR={m['MRR']:.4f} H@1={m['Hits@1']:.4f} "
              f"H@5={m['Hits@5']:.4f} H@10={m['Hits@10']:.4f} "
              f"H@50={m['Hits@50']:.4f} (n={n})")
    return m


def bootstrap_delta_ci(a: np.ndarray, b: np.ndarray, seed=42, n=BOOTSTRAP_REPS):
    """Bootstrap CI on delta MRR (a - b), paired per disease."""
    rng = np.random.default_rng(seed)
    N = len(a)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        deltas[i] = a[idx].mean() - b[idx].mean()
    obs = a.mean() - b.mean()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"obs": float(obs), "lo": float(lo), "hi": float(hi),
            "sig": bool(float(lo) > 0 or float(hi) < 0)}


def bootstrap_hits_delta_ci(ranks_a, ranks_b, k, seed=42, n=BOOTSTRAP_REPS):
    rng = np.random.default_rng(seed)
    N = len(ranks_a)
    deltas = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        deltas[i] = np.mean(ranks_a[idx] <= k) - np.mean(ranks_b[idx] <= k)
    obs = np.mean(ranks_a <= k) - np.mean(ranks_b <= k)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"obs": float(obs), "lo": float(lo), "hi": float(hi),
            "sig": bool(float(lo) > 0 or float(hi) < 0)}


def full_ci_block(rr_a, rr_b, seed_base=42):
    ranks_a = np.round(1.0 / rr_a).astype(int)
    ranks_b = np.round(1.0 / rr_b).astype(int)
    out = {"MRR": bootstrap_delta_ci(rr_a, rr_b, seed_base)}
    for k in [1, 5, 10, 50]:
        out[f"Hits@{k}"] = bootstrap_hits_delta_ci(ranks_a, ranks_b, k,
                                                    seed_base + k)
    return out


# ── STRING helpers ────────────────────────────────────────────────────────────

def load_string(info_path, links_path, hpo_genes, min_conf):
    ensp_to_gene = {}
    with gzip.open(info_path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.strip().split("\t")
            if len(p) >= 2:
                ensp_to_gene[p[0]] = p[1]
    print(f"  STRING: {len(ensp_to_gene):,} ENSP→gene mappings", flush=True)
    edges = []
    with gzip.open(links_path, "rt") as fh:
        fh.readline()
        for line in fh:
            p = line.strip().split()
            if len(p) < 3:
                continue
            s = int(p[2])
            if s < min_conf:
                continue
            g1 = ensp_to_gene.get(p[0])
            g2 = ensp_to_gene.get(p[1])
            if g1 and g2 and g1 in hpo_genes and g2 in hpo_genes:
                edges.append((g1, g2, float(s)))
    print(f"  STRING: {len(edges):,} edges (conf≥{min_conf})", flush=True)
    return edges


def build_string_adj(edges, gene_idx, n_genes):
    rows, cols, vals = [], [], []
    for g1, g2, s in edges:
        i, j = gene_idx[g1], gene_idx[g2]
        rows += [i, j]; cols += [j, i]; vals += [s, s]
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(n_genes, n_genes),
                           dtype=np.float32)
    rs = np.array(A.sum(axis=1)).flatten()
    W = sparse.diags(np.where(rs > 0, 1.0 / rs, 1.0)) @ A
    return W, int((rs > 0).sum()), A.nnz // 2


# ── Score computation helpers ─────────────────────────────────────────────────

def compute_best_ranks(S, disease_list, disease_to_genes, gene_to_idx, n_genes):
    """
    Given score matrix S (n_genes × n_diseases), compute best rank per disease.
    Returns int32 array of length n_diseases.
    """
    alpha_tb = np.arange(n_genes, dtype=np.int32)
    best_ranks = np.full(len(disease_list), n_genes + 1, dtype=np.int32)
    for di, did in enumerate(disease_list):
        true_idxs = [gene_to_idx[g] for g in disease_to_genes.get(did, set())
                     if g in gene_to_idx]
        if not true_idxs:
            continue
        sort_idx = np.lexsort((alpha_tb, -S[:, di]))
        rank_of = np.empty(n_genes, dtype=np.int32)
        rank_of[sort_idx] = np.arange(1, n_genes + 1)
        best_ranks[di] = min(rank_of[gi] for gi in true_idxs)
    return best_ranks


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=" * 70)
    print("Confidence Cascade / Back-off Ensemble — Mission A2")
    print("=" * 70, flush=True)

    # ── 1. OBO + closure ──────────────────────────────────────────────────────
    print("\n[1/12] Parsing HPO OBO and building transitive closure…", flush=True)
    closure = build_closure(parse_obo_parents(DATA / "hp.obo"))
    expand  = make_expander(closure)
    print(f"  {len(closure):,} terms in closure", flush=True)

    # ── 2. Annotations ────────────────────────────────────────────────────────
    print("\n[2/12] Loading annotation files…", flush=True)
    disease_hpos     = load_omim_hpos(DATA / "phenotype.hpoa")
    all_disease_hpos = load_all_hpos(DATA / "phenotype.hpoa")
    gd_hpos          = load_gd_hpos(DATA / "phenotype_to_genes.txt")

    all_genes   = sorted({g for g, _ in gd_hpos})
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    n_genes     = len(all_genes)
    disease_to_genes = defaultdict(set)
    for (gene, did) in gd_hpos:
        disease_to_genes[did].add(gene)
    print(f"  {len(disease_hpos):,} OMIM disease queries | "
          f"{len(all_disease_hpos):,} IC corpus | {n_genes:,} genes", flush=True)

    # ── 3. Splits (seed=42 for test, seed=43 for val-from-train) ─────────────
    print("\n[3/12] Constructing train/val/test splits…", flush=True)
    diseases_with_genes = {did for _, did in gd_hpos}
    common_diseases     = sorted(set(disease_hpos) & diseases_with_genes)

    rng_main = random.Random(SEED_MAIN)
    shuffled = list(common_diseases)
    rng_main.shuffle(shuffled)
    n_train_total = int(0.8 * len(shuffled))
    train_all_list = shuffled[:n_train_total]
    test_list      = shuffled[n_train_total:]
    test_ids       = set(test_list)

    rng_val = random.Random(SEED_VAL)
    train_shuf = list(train_all_list)
    rng_val.shuffle(train_shuf)
    n_val = int(VAL_FRACTION * len(train_all_list))
    val_list   = train_shuf[:n_val]
    val_ids    = set(val_list)

    n_test = len(test_list)
    print(f"  Total: {len(common_diseases):,} | "
          f"Train+val: {len(train_all_list):,} (val={n_val}) | "
          f"Test (frozen): {n_test:,}", flush=True)

    eval_ids = val_ids | test_ids

    # ── 4. Gene profiles + IC ─────────────────────────────────────────────────
    print("\n[4/12] Building expanded gene profiles + IC…", flush=True)
    t4 = time.time()

    # --- IC-closure structures ---
    gene_str_counts = [Counter() for _ in range(n_genes)]  # (gene, term_str) → # diseases
    gd_expanded_eval = {}  # (gene, did) → expanded term set (for LDO in IC-closure)

    # --- Baseline Jaccard structures ---
    # gene_raw_terms[g] = set of raw HPO terms from phenotype_to_genes (all diseases)
    # gene_raw_counts[g][term] = # diseases contributing term to gene g
    gene_raw_counts = [Counter() for _ in range(n_genes)]
    # For LDO in baseline Jaccard: per (gene, test-did) exclusive terms
    gd_raw_eval = {}   # (gene, did) → frozenset of raw terms contributed by this disease

    all_term_strs = set()
    all_raw_terms = set()

    for (gene, did), raw in gd_hpos.items():
        g_idx = gene_to_idx[gene]
        # IC-closure: expand raw terms
        exp = expand(raw)
        all_term_strs |= exp
        for t in exp:
            gene_str_counts[g_idx][t] += 1
        if did in eval_ids:
            gd_expanded_eval[(gene, did)] = exp
        # Baseline Jaccard: raw terms only
        all_raw_terms |= raw
        for t in raw:
            gene_raw_counts[g_idx][t] += 1
        if did in eval_ids:
            gd_raw_eval[(gene, did)] = raw

    # Index structures
    term_list   = sorted(all_term_strs)
    term_to_idx = {t: i for i, t in enumerate(term_list)}
    n_terms     = len(term_list)

    raw_term_list   = sorted(all_raw_terms | {t for d in disease_hpos.values() for t in d})
    raw_term_to_idx = {t: i for i, t in enumerate(raw_term_list)}
    n_raw_terms     = len(raw_term_list)

    gene_tidx_counts = [Counter() for _ in range(n_genes)]
    for g_idx, sc in enumerate(gene_str_counts):
        for t_str, cnt in sc.items():
            gene_tidx_counts[g_idx][term_to_idx[t_str]] = cnt
    del gene_str_counts

    gd_idxs_eval = {
        k: frozenset(term_to_idx[t] for t in v if t in term_to_idx)
        for k, v in gd_expanded_eval.items()
    }
    del gd_expanded_eval
    print(f"  {n_terms:,} expanded terms | {n_raw_terms:,} raw terms | "
          f"{len(gd_idxs_eval):,} LDO pairs cached ({time.time()-t4:.1f}s)", flush=True)

    # ── 5. IC weights ─────────────────────────────────────────────────────────
    print("\n[5/12] Computing IC weights…", flush=True)
    N_corpus  = len(all_disease_hpos)
    freq      = np.zeros(n_terms, dtype=np.int32)
    for raw_terms in all_disease_hpos.values():
        for t in expand(raw_terms):
            if t in term_to_idx:
                freq[term_to_idx[t]] += 1
    ic_arr = np.zeros(n_terms, dtype=np.float32)
    mask = freq > 0
    ic_arr[mask] = -np.log2(freq[mask].astype(np.float32) / N_corpus)
    print(f"  IC: [{ic_arr.min():.3f}, {ic_arr.max():.3f}] "
          f"(mean nonzero {ic_arr[ic_arr>0].mean():.3f})", flush=True)

    # ── 6. Build IC-weighted gene matrix ─────────────────────────────────────
    print("\n[6/12] Building IC-weighted gene matrix (sparse)…", flush=True)
    rows_g, cols_g, vals_g = [], [], []
    for g_idx in range(n_genes):
        for t_idx, cnt in gene_tidx_counts[g_idx].items():
            ic = ic_arr[t_idx]
            if ic > 0:
                rows_g.append(g_idx)
                cols_g.append(t_idx)
                vals_g.append(ic)
    gene_ic_csr = sparse.csr_matrix(
        (vals_g, (rows_g, cols_g)), shape=(n_genes, n_terms), dtype=np.float32)
    gene_ic_row_sums = np.array(gene_ic_csr.sum(axis=1)).flatten()

    # ── 7. Build baseline-Jaccard gene matrix (raw terms, no expansion) ───────
    print("\n[7/12] Building raw-term gene matrix (baseline Jaccard)…", flush=True)
    rows_r, cols_r = [], []
    gene_raw_sizes = np.zeros(n_genes, dtype=np.float32)
    for g_idx in range(n_genes):
        for t_str, cnt in gene_raw_counts[g_idx].items():
            if t_str in raw_term_to_idx:
                rows_r.append(g_idx)
                cols_r.append(raw_term_to_idx[t_str])
        gene_raw_sizes[g_idx] = len(gene_raw_counts[g_idx])
    gene_raw_csr = sparse.csr_matrix(
        (np.ones(len(rows_r), dtype=np.float32), (rows_r, cols_r)),
        shape=(n_genes, n_raw_terms))

    print(f"  Raw matrix: {gene_raw_csr.nnz:,} nnz | "
          f"IC matrix: {gene_ic_csr.nnz:,} nnz", flush=True)

    # ── 8. Compute IC-closure + baseline Jaccard scores for eval diseases ──────
    print("\n[8/12] Computing IC-closure + baseline-Jaccard scores (val+test)…", flush=True)
    t8 = time.time()

    all_eval_list = val_list + test_list
    n_eval        = len(all_eval_list)

    # Expand query terms (IC-closure)
    query_expanded = {did: expand(disease_hpos[did]) for did in all_eval_list}

    # --- IC-closure query matrix (BINARY) + query IC sums ---
    rows_q, cols_q = [], []
    query_ic_sums = np.zeros(n_eval, dtype=np.float32)
    n_raw_query_terms = np.zeros(n_eval, dtype=np.int32)  # proxy candidate
    for di, did in enumerate(all_eval_list):
        n_raw_query_terms[di] = len(disease_hpos[did])
        for t in query_expanded[did]:
            if t in term_to_idx:
                rows_q.append(term_to_idx[t])
                cols_q.append(di)
                query_ic_sums[di] += ic_arr[term_to_idx[t]]
    Q_bin = sparse.csc_matrix(
        (np.ones(len(rows_q), dtype=np.float32), (rows_q, cols_q)),
        shape=(n_terms, n_eval))

    # --- Raw-term query matrix (baseline Jaccard) ---
    rows_rq, cols_rq = [], []
    query_raw_sizes = np.zeros(n_eval, dtype=np.float32)
    for di, did in enumerate(all_eval_list):
        for t in disease_hpos[did]:
            if t in raw_term_to_idx:
                rows_rq.append(raw_term_to_idx[t])
                cols_rq.append(di)
        query_raw_sizes[di] = len(disease_hpos[did])
    Q_raw = sparse.csc_matrix(
        (np.ones(len(rows_rq), dtype=np.float32), (rows_rq, cols_rq)),
        shape=(n_raw_terms, n_eval))

    # --- IC-closure scores (vectorized, then LDO) ---
    inter_ic = (gene_ic_csr @ Q_bin).toarray().astype(np.float32)
    union_ic = (gene_ic_row_sums[:, None]
                + query_ic_sums[None, :]
                - inter_ic)
    S_ic = np.where(union_ic > 0, inter_ic / union_ic, 0.0).astype(np.float32)

    # Apply LDO corrections for IC-closure
    n_ldo = 0
    for di, did in enumerate(all_eval_list):
        for gene in disease_to_genes.get(did, set()):
            if gene not in gene_to_idx:
                continue
            g_idx = gene_to_idx[gene]
            d_contrib_idxs = gd_idxs_eval.get((gene, did), frozenset())
            if not d_contrib_idxs:
                continue
            q_bin_col = np.array(Q_bin.getcol(di).toarray()).flatten()
            ldo_sum = ldo_inter = 0.0
            for t_idx, cnt in gene_tidx_counts[g_idx].items():
                if cnt > (1 if t_idx in d_contrib_idxs else 0):
                    ic = ic_arr[t_idx]
                    if ic > 0:
                        ldo_sum += ic
                        if q_bin_col[t_idx] > 0:
                            ldo_inter += ic
            ldo_union = ldo_sum + query_ic_sums[di] - ldo_inter
            S_ic[g_idx, di] = ldo_inter / ldo_union if ldo_union > 0 else 0.0
            n_ldo += 1
    print(f"  LDO (IC-closure): {n_ldo:,} pairs in {time.time()-t8:.1f}s", flush=True)

    # --- Baseline Jaccard scores (raw terms, vectorized, then LDO) ---
    t8b = time.time()
    inter_raw = (gene_raw_csr @ Q_raw).toarray().astype(np.float32)
    # LDO: for each (gene, eval-disease), subtract exclusive terms
    gene_raw_ldo_sizes = np.tile(gene_raw_sizes[:, None], (1, n_eval)).astype(np.float32)
    for di, did in enumerate(all_eval_list):
        for gene in disease_to_genes.get(did, set()):
            if gene not in gene_to_idx:
                continue
            g_idx = gene_to_idx[gene]
            grc   = gene_raw_counts[g_idx]
            exclusive = {t for t in gd_raw_eval.get((gene, did), set())
                         if grc.get(t, 0) == 1}
            if exclusive:
                q_overlap = sum(1 for t in exclusive
                                if t in disease_hpos[did] and t in raw_term_to_idx)
                inter_raw[g_idx, di] -= q_overlap
                gene_raw_ldo_sizes[g_idx, di] -= len(exclusive)

    union_raw = (query_raw_sizes[None, :]
                 + gene_raw_ldo_sizes
                 - inter_raw)
    union_raw = np.where(union_raw > 0, union_raw, 1.0)
    S_base = np.clip(inter_raw / union_raw, 0.0, 1.0).astype(np.float32)
    del inter_raw, gene_raw_ldo_sizes
    print(f"  LDO (baseline Jaccard): done in {time.time()-t8b:.1f}s", flush=True)

    # ── 9. Best ranks + confidence proxy candidates ───────────────────────────
    print("\n[9/12] Computing IC-closure best ranks & confidence proxies on val…", flush=True)

    ic_best_ranks = compute_best_ranks(S_ic, all_eval_list,
                                        disease_to_genes, gene_to_idx, n_genes)
    ic_rr_all  = 1.0 / ic_best_ranks.astype(np.float64)
    ic_rr_val  = ic_rr_all[:n_val]
    ic_rr_test = ic_rr_all[n_val:]
    ic_ranks_val  = ic_best_ranks[:n_val]
    ic_ranks_test = ic_best_ranks[n_val:]

    rr_to_metrics(ic_rr_val,  "IC-closure|val")
    rr_to_metrics(ic_rr_test, "IC-closure|test")

    # Candidate confidence proxies (all inference-time computable)
    proxies = {
        "max_ic_score":      S_ic.max(axis=0),
        "query_ic_sum":      query_ic_sums.astype(np.float64),
        "n_raw_query_terms": n_raw_query_terms.astype(np.float64),
        "n_genes_positive":  (S_ic > 0).sum(axis=0).astype(np.float64),
    }

    print("\n  Confidence proxy validation on val split:")
    print(f"  {'Proxy':25s} {'Spearman ρ':>12} {'p-value':>12} {'valid?':>8}")
    proxy_results = {}
    for name, arr in proxies.items():
        val_proxy = arr[:n_val]
        rho, pval = spearmanr(-val_proxy, ic_ranks_val)
        valid = bool(rho > 0.1 and pval < 0.01)
        proxy_results[name] = {"rho": float(rho), "pval": float(pval), "valid": valid}
        print(f"  {name:25s} {rho:12.4f} {pval:12.2e} {'YES' if valid else 'no':>8}")

    # Check quartile breakdown for each proxy
    for name, arr in proxies.items():
        val_proxy = arr[:n_val]
        q25, q50, q75 = np.quantile(val_proxy, [0.25, 0.50, 0.75])
        print(f"\n  [{name}] quartile → rank>200 rate (val):")
        for label, mask in [
            ("Q1 (lowest)", val_proxy <= q25),
            ("Q2",          (val_proxy > q25) & (val_proxy <= q50)),
            ("Q3",          (val_proxy > q50) & (val_proxy <= q75)),
            ("Q4 (highest)", val_proxy > q75),
        ]:
            n_in   = mask.sum()
            n_fail = (ic_ranks_val[mask] > 200).sum()
            print(f"    {label:20s}: {n_fail:4d}/{n_in:4d} ({100.*n_fail/max(n_in,1):.1f}% rank>200)")

    # Select best proxy (highest |ρ| with valid p-value; if none valid pick best ρ)
    valid_proxies = {k: v for k, v in proxy_results.items() if v["valid"]}
    if valid_proxies:
        best_proxy_name = max(valid_proxies, key=lambda k: abs(proxy_results[k]["rho"]))
        print(f"\n  Selected proxy: {best_proxy_name} (ρ={proxy_results[best_proxy_name]['rho']:.4f})")
    else:
        best_proxy_name = max(proxy_results, key=lambda k: abs(proxy_results[k]["rho"]))
        print(f"\n  WARNING: No proxy meets validity criteria. "
              f"Using best available: {best_proxy_name} "
              f"(ρ={proxy_results[best_proxy_name]['rho']:.4f})")
    best_proxy_arr = proxies[best_proxy_name]

    # ── 10. Load STRING + sweep cascade configs on val ────────────────────────
    print("\n[10/12] Loading STRING network…", flush=True)
    t10 = time.time()
    string_edges = load_string(STRING_INFO, STRING_LINKS, set(all_genes), STRING_MIN_CONF)
    W_string, n_conn, n_edges = build_string_adj(string_edges, gene_to_idx, n_genes)
    print(f"  {n_conn}/{n_genes} genes connected | {n_edges:,} edges "
          f"({time.time()-t10:.1f}s)", flush=True)

    print("\n  Sweeping STRING propagation configs (on val)…", flush=True)
    val_proxy = best_proxy_arr[:n_val]
    threshold_candidates = np.unique(np.quantile(val_proxy, np.arange(0.05, 0.65, 0.05)))

    best_val_mrr   = float(np.mean(ic_rr_val))  # IC-closure baseline on val
    best_theta     = np.inf   # no cascade
    best_alpha_val = None
    best_cascade_rr_val = ic_rr_val.copy()
    tuning_log = []

    for alpha in ALPHAS:
        # STRING propagation of baseline Jaccard (as in parent STRING node)
        S_prop = (1 - alpha) * S_base + alpha * (W_string @ S_base)
        prop_ranks_all = compute_best_ranks(S_prop, all_eval_list,
                                             disease_to_genes, gene_to_idx, n_genes)
        prop_rr_val  = 1.0 / prop_ranks_all[:n_val].astype(np.float64)
        prop_rr_test = 1.0 / prop_ranks_all[n_val:].astype(np.float64)
        rr_to_metrics(prop_rr_val, f"STRING-base α={alpha}|val")

        for theta in threshold_candidates:
            low_mask_val = val_proxy < theta
            n_low = int(low_mask_val.sum())
            if n_low == 0 or n_low == n_val:
                continue
            casc_rr = ic_rr_val.copy()
            casc_rr[low_mask_val] = prop_rr_val[low_mask_val]
            casc_mrr = float(casc_rr.mean())

            tail_mask = ic_ranks_val > 200
            tail_low = tail_mask & low_mask_val
            tail_rescue = float(np.mean(prop_ranks_all[:n_val][tail_low] <= 200)) \
                if tail_low.sum() > 0 else 0.0

            tuning_log.append({
                "alpha": alpha, "theta": float(theta),
                "n_low_conf": n_low,
                "pct_low_conf": round(100.0 * n_low / n_val, 1),
                "cascade_MRR_val": round(casc_mrr, 6),
                "delta_MRR_val":   round(casc_mrr - float(ic_rr_val.mean()), 6),
                "tail_rescue_rate": round(tail_rescue, 4),
            })
            if casc_mrr > best_val_mrr:
                best_val_mrr         = casc_mrr
                best_theta           = float(theta)
                best_alpha_val       = float(alpha)
                best_cascade_rr_val  = casc_rr.copy()

        # Store per-alpha STRING prop arrays for later test use
        if best_alpha_val is not None and alpha == best_alpha_val:
            best_prop_rr_test = prop_rr_test
        if alpha == ALPHAS[-1] and best_alpha_val is None:
            best_prop_rr_test = prop_rr_test  # fallback

    if best_alpha_val is None:
        best_alpha_val = ALPHAS[0]
        print("  WARNING: No cascade beats IC-closure on val — falling back to no cascade")

    tuning_log.sort(key=lambda x: -x["cascade_MRR_val"])
    print(f"\n  Best cascade (val): α={best_alpha_val}, θ={best_theta:.4f}")
    print(f"  Val MRR: IC-closure={ic_rr_val.mean():.4f} → cascade={best_val_mrr:.4f}")
    print("  Top configs (val):")
    for r in tuning_log[:8]:
        print(f"    α={r['alpha']} θ={r['theta']:.4f} "
              f"n_low={r['n_low_conf']} ({r['pct_low_conf']}%) "
              f"MRR={r['cascade_MRR_val']:.4f} Δ={r['delta_MRR_val']:+.4f} "
              f"tail_rescue={r['tail_rescue_rate']:.3f}")

    # ── 11. Final test evaluation with best hyperparameters ───────────────────
    print("\n[11/12] Final cascade evaluation on FROZEN TEST split…", flush=True)

    # Recompute STRING scores with best_alpha on test (already have from sweep)
    # If best_alpha_val changed, recompute
    S_prop_best = (1 - best_alpha_val) * S_base + best_alpha_val * (W_string @ S_base)
    prop_ranks_test = compute_best_ranks(
        S_prop_best[:, n_val:], test_list,
        disease_to_genes, gene_to_idx, n_genes)
    # Note: S_prop_best[:, n_val:] extracts test columns
    prop_rr_test = 1.0 / prop_ranks_test.astype(np.float64)

    # Confidence proxy for test diseases
    test_proxy = best_proxy_arr[n_val:]
    low_mask_test = test_proxy < best_theta
    n_low_test = int(low_mask_test.sum())
    print(f"  Low-confidence test queries: {n_low_test}/{n_test} "
          f"({100.*n_low_test/n_test:.1f}%)")

    # Cascade scores on test
    cascade_rr_test = ic_rr_test.copy()
    cascade_rr_test[low_mask_test] = prop_rr_test[low_mask_test]
    cascade_ranks_test = np.round(1.0 / cascade_rr_test).astype(int)

    # HEAD = rank≤200 in IC-closure, TAIL = rank>200
    ic_tail_mask = ic_ranks_test > 200
    ic_head_mask = ~ic_tail_mask
    n_tail = int(ic_tail_mask.sum())
    n_head = int(ic_head_mask.sum())
    prop_ranks_test_arr = prop_ranks_test
    # STRING parent reported baseline-tail H@10=2.91% (a=0.7, based on Jaccard tail n=654)
    # Here tail is defined relative to IC-closure

    print(f"\n  HEAD (IC-closure rank≤200): {n_head} | TAIL (rank>200): {n_tail}")

    print("\n  --- GLOBAL (test, n=1,340) ---")
    m_ic     = rr_to_metrics(ic_rr_test, "IC-closure  (parent)")
    m_prop   = rr_to_metrics(prop_rr_test, f"STRING-base α={best_alpha_val}")
    m_casc   = rr_to_metrics(cascade_rr_test, "CASCADE     (this work)")

    print("\n  --- HEAD (IC-closure rank≤200) ---")
    m_ic_hd  = rr_to_metrics(ic_rr_test[ic_head_mask], "IC-closure|head")
    m_pr_hd  = rr_to_metrics(prop_rr_test[ic_head_mask], "STRING-base|head")
    m_ca_hd  = rr_to_metrics(cascade_rr_test[ic_head_mask], "CASCADE|head")

    print("\n  --- TAIL (IC-closure rank>200) ---")
    m_ic_tl  = rr_to_metrics(ic_rr_test[ic_tail_mask], "IC-closure|tail")
    m_pr_tl  = rr_to_metrics(prop_rr_test[ic_tail_mask], "STRING-base|tail")
    m_ca_tl  = rr_to_metrics(cascade_rr_test[ic_tail_mask], "CASCADE|tail")

    # ── 12. Bootstrap CI ──────────────────────────────────────────────────────
    print("\n[12/12] Bootstrap CIs (10k resamples)…", flush=True)

    ci_cv_ic   = full_ci_block(cascade_rr_test, ic_rr_test,   seed_base=42)
    ci_cv_prop = full_ci_block(cascade_rr_test, prop_rr_test, seed_base=52)
    ci_tl_cv_ic   = full_ci_block(cascade_rr_test[ic_tail_mask],
                                   ic_rr_test[ic_tail_mask],   seed_base=62)
    ci_tl_cv_prop = full_ci_block(cascade_rr_test[ic_tail_mask],
                                   prop_rr_test[ic_tail_mask], seed_base=72)
    ci_hd_cv_ic   = full_ci_block(cascade_rr_test[ic_head_mask],
                                   ic_rr_test[ic_head_mask],   seed_base=82)

    def print_ci(label, ci):
        print(f"  {label}:")
        for metric, d in ci.items():
            sig_str = "EXCL-0 ✓" if d["sig"] else "incl-0"
            print(f"    Δ{metric}: {d['obs']:+.4f} "
                  f"[{d['lo']:+.4f}, {d['hi']:+.4f}] {sig_str}")

    print("\n  === Cascade vs IC-closure (global) ===")
    print_ci("global", ci_cv_ic)
    print("\n  === Cascade vs STRING-propagation (global) ===")
    print_ci("global", ci_cv_prop)
    print("\n  === Cascade vs IC-closure (TAIL) ===")
    print_ci("tail", ci_tl_cv_ic)
    print("\n  === Cascade vs STRING-propagation (TAIL) ===")
    print_ci("tail", ci_tl_cv_prop)
    print("\n  === Cascade vs IC-closure (HEAD) ===")
    print_ci("head", ci_hd_cv_ic)

    # Promotion bar
    promo = {
        "cascade_MRR_ge_parent_IC":   bool(m_casc["MRR"] >= 0.1506),
        "cascade_H1_ge_parent_IC":    bool(m_casc["Hits@1"] >= 0.1007),
        "cascade_H50_ge_parent_IC":   bool(m_casc["Hits@50"] >= 0.3970),
        "cascade_tail_H10_gt_IC":     bool(m_ca_tl.get("Hits@10", 0) > m_ic_tl.get("Hits@10", 0)),
        "cascade_tail_H10_gt_string_tail": bool(m_ca_tl.get("Hits@10", 0) >= m_pr_tl.get("Hits@10", 0)),
        "ci_global_mrr_sig":         bool(ci_cv_ic["MRR"]["sig"]),
        "ci_global_h50_sig":         bool(ci_cv_ic["Hits@50"]["sig"]),
        "ci_tail_h10_sig":           bool(ci_tl_cv_ic["Hits@10"]["sig"]),
        "head_mrr_not_sig_regress":  bool(ci_hd_cv_ic["MRR"]["lo"] > -0.005),
    }
    print("\n  --- PROMOTION BAR ---")
    for k, v in promo.items():
        print(f"    {k}: {v}")

    elapsed = time.time() - t0
    print(f"\n  Elapsed: {elapsed:.1f}s", flush=True)

    # ── Artifacts ─────────────────────────────────────────────────────────────
    per_disease_rr = {
        did: {
            "ic_closure_rr":  float(ic_rr_test[di]),
            "string_prop_rr": float(prop_rr_test[di]),
            "cascade_rr":     float(cascade_rr_test[di]),
            "low_confidence": bool(bool(low_mask_test[di])),
            "confidence_proxy_value": float(test_proxy[di]),
            "ic_closure_rank": int(ic_ranks_test[di]),
        }
        for di, did in enumerate(test_list)
    }

    results = {
        "method": "Confidence Cascade / Back-off Ensemble",
        "primary": "IC-weighted ancestor-closure Jaccard (IC-closure)",
        "secondary": f"STRING PPI propagation of exact-term Jaccard (α={best_alpha_val})",
        "confidence_proxy": best_proxy_name,
        "tuned_threshold": best_theta,
        "tuned_alpha": best_alpha_val,
        "data": {
            "hpo_version": "2026-06-23",
            "string_version": "v12.0",
            "string_confidence_min": STRING_MIN_CONF,
            "seed_main": SEED_MAIN,
            "seed_val": SEED_VAL,
            "n_total": len(common_diseases),
            "n_test": n_test,
            "n_val": n_val,
            "n_genes": n_genes,
            "n_terms_expanded": n_terms,
            "n_terms_raw": n_raw_terms,
        },
        "proxy_analysis": proxy_results,
        "proxy_selected": best_proxy_name,
        "proxy_valid": bool(proxy_results[best_proxy_name]["valid"]),
        "tuning": {
            "best_alpha": best_alpha_val,
            "best_theta": best_theta,
            "best_val_MRR": float(best_val_mrr),
            "ic_val_MRR": float(ic_rr_val.mean()),
            "top_configs": tuning_log[:10],
        },
        "string_network": {"n_connected": n_conn, "n_edges": n_edges},
        "test_low_confidence": {"n": n_low_test,
                                 "pct": round(100.*n_low_test/n_test, 1)},
        "global_metrics": {"IC_closure": m_ic, "STRING_prop": m_prop, "cascade": m_casc},
        "head_metrics":   {"n": n_head, "IC_closure": m_ic_hd,
                           "STRING_prop": m_pr_hd, "cascade": m_ca_hd},
        "tail_metrics":   {"n": n_tail, "IC_closure": m_ic_tl,
                           "STRING_prop": m_pr_tl, "cascade": m_ca_tl},
        "bootstrap_ci": {
            "cascade_vs_IC_global":       ci_cv_ic,
            "cascade_vs_STRING_global":   ci_cv_prop,
            "cascade_vs_IC_tail":         ci_tl_cv_ic,
            "cascade_vs_STRING_tail":     ci_tl_cv_prop,
            "cascade_vs_IC_head":         ci_hd_cv_ic,
        },
        "promotion_bar": promo,
        "parent_nodes": {
            "IC_closure": {
                "node_id": "2bb76e19-5587-504f-96f4-27c3ca5dd633",
                "MRR": 0.1506, "Hits@1": 0.1007,
                "Hits@5": 0.1925, "Hits@10": 0.2410, "Hits@50": 0.3970,
                "rank_gt200": 602,
            },
            "STRING_prop": {
                "node_id": "62fdb540-a3df-51b7-9c37-545b30470141",
                "MRR": 0.1225, "Hits@10": 0.2100,
                "tail_Hits@10_at_a07": 0.0291,
            },
        },
        "elapsed_seconds": round(elapsed, 1),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))

    rr_artifact = {
        "description": "Per-disease reciprocal rank vectors for frozen test set (n=1,340)",
        "columns": ["ic_closure_rr", "string_prop_rr", "cascade_rr",
                    "low_confidence", "confidence_proxy_value", "ic_closure_rank"],
        "diseases": per_disease_rr,
    }
    (OUT_DIR / "per_disease_rr.json").write_text(json.dumps(rr_artifact, indent=2))

    run_json = {
        "script": "run_cascade.py",
        "command": "~/research/venv/bin/python3 ~/research/hpo-cascade-ensemble/run_cascade.py",
        "data": {
            "hp.obo":              "https://purl.obolibrary.org/obo/hp.obo",
            "phenotype.hpoa":      "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa",
            "phenotype_to_genes.txt": "https://purl.obolibrary.org/obo/hp/hpoa/phenotype_to_genes.txt",
            "string_links":        "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
            "string_info":         "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
        },
        "versions": {"hpo": "2026-06-23", "string": "v12.0"},
        "seeds": {"main_split": SEED_MAIN, "val_split": SEED_VAL, "bootstrap": 42},
        "hyperparams": {
            "string_confidence_min": STRING_MIN_CONF,
            "alphas_swept": ALPHAS,
            "val_fraction": VAL_FRACTION,
            "best_alpha": best_alpha_val,
            "best_theta": best_theta,
            "best_proxy": best_proxy_name,
        },
        "platform": "CPU-only, 4 vCPU / 8 GB RAM",
        "elapsed_seconds": round(elapsed, 1),
        "parent_nodes": [
            "2bb76e19-5587-504f-96f4-27c3ca5dd633",
            "62fdb540-a3df-51b7-9c37-545b30470141",
        ],
    }
    (OUT_DIR / "run.json").write_text(json.dumps(run_json, indent=2))
    (OUT_DIR / "tuning_log.json").write_text(json.dumps(
        {"ic_val_MRR": float(ic_rr_val.mean()), "configs": tuning_log}, indent=2))

    print(f"\n  Artifacts → {OUT_DIR}/", flush=True)
    return results


if __name__ == "__main__":
    main()
