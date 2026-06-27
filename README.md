# Confidence Cascade / Back-off Ensemble — Mission A2

**Flywheel campaign**: Rare-Disease Phenotype-to-Gene Ranking  
**Parent nodes**: IC-closure (2bb76e19) · STRING propagation (62fdb540)  
**Benchmark**: OMIM phenotype→gene leave-disease-out (LDO), seed=42, 1,340 frozen test diseases, 5,267 candidate genes, HPO 2026-06-23

## Hypothesis

A cascade that uses IC-weighted ancestor-closure Jaccard as the primary ranker for high-confidence queries and STRING PPI propagation of baseline Jaccard as a fallback for low-confidence queries will:
1. Rescue rank>200 tail failures (STRING's strength)
2. Preserve the head metrics of IC-closure (avoid propagation over-smoothing)
3. Outperform both parents on their weak axes without regressing their strong ones

## Architecture

```
For each query disease d at inference time:
  1. Compute IC-closure score vector over all 5,267 candidate genes
  2. Compute confidence proxy: sum of IC weights over expanded query terms
  3. If confidence proxy < θ (30% of test queries):
       → re-rank using STRING-propagated baseline Jaccard (α=0.5)
  4. Else:
       → keep IC-closure ranking unchanged
```

**Confidence proxy**: `query_ic_sum` = Σ IC(t) for t in ancestor-expanded query  
Validated on val split: Spearman ρ=+0.164 (p=7×10⁻⁸), monotone: Q1 → 54.1% rank>200, Q4 → 39.2% rank>200

**Hyperparameters tuned on val only** (seed=43, 20% of train, n=1,071 diseases):
- α = 0.5 (STRING propagation weight)
- θ = 159.05 (confidence threshold, ≈ 30th percentile of val IC-sum distribution)

## Results on Frozen Test Set (n=1,340)

### Global

| Method | MRR | Hits@1 | Hits@5 | Hits@10 | Hits@50 |
|--------|-----|--------|--------|---------|---------|
| IC-closure (parent 2bb76e19) | 0.1499 | 9.93% | 19.33% | 24.03% | 39.70% |
| STRING-base α=0.5 | 0.1155 | 6.49% | 15.67% | 20.97% | 39.63% |
| **CASCADE (this work)** | **0.1516** | **9.55%** | **19.93%** | **25.15%** | **42.54%** |

### HEAD (IC-closure rank ≤ 200, n=738)

| Method | MRR | Hits@1 | Hits@10 | Hits@50 |
|--------|-----|--------|---------|---------|
| IC-closure | 0.2715 | 18.02% | 43.63% | 72.09% |
| STRING-base | 0.2036 | 11.79% | 36.72% | 65.99% |
| **CASCADE** | **0.2707** | **17.34%** | **44.58%** | **72.90%** |

### TAIL (IC-closure rank > 200, n=602 — the hard failure cohort)

| Method | MRR | Hits@5 | Hits@10 | Hits@50 |
|--------|-----|--------|---------|---------|
| IC-closure | 0.0009 | 0.00% | 0.00% | 0.00% |
| STRING-base | 0.0075 | 1.00% | 1.66% | 7.31% |
| **CASCADE** | **0.0056** | **0.66%** | **1.33%** | **5.32%** |

### Bootstrap CI (paired, 10k resamples, test diseases)

**Cascade vs IC-closure (global)**:
- ΔMRR: +0.0017 [-0.0034, +0.0069] (incl-0)
- ΔH@50: +0.0284 [+0.0142, +0.0418] **EXCL-0** ✓

**Cascade vs IC-closure (TAIL)**:
- ΔMRR: +0.0047 [+0.0028, +0.0072] **EXCL-0** ✓
- ΔH@10: +0.0133 [+0.0050, +0.0233] **EXCL-0** ✓
- ΔH@50: +0.0532 [+0.0365, +0.0714] **EXCL-0** ✓

**Cascade vs IC-closure (HEAD)**:
- ΔMRR: -0.0008 [-0.0100, +0.0084] (not significant — head preserved)

**Cascade vs STRING-propagation (global)**:
- ΔMRR: +0.0361 [+0.0250, +0.0471] **EXCL-0** ✓ (all metrics significant)

## Verdict: GREEN (bounded)

The cascade mechanism works as intended:
- **Tail rescue**: Hits@10 rises from 0.00% to 1.33% on the IC-closure fail cohort (n=602), significant (EXCL-0)
- **Head protection**: Head MRR 27.07% vs IC-closure 27.15% — not significantly different
- **Global H@50**: +2.84pp over IC-closure, significant (EXCL-0)
- **MRR**: 0.1516 ≥ parent IC-closure 0.1506 ✓

**Caveat**: The tail rescue (H@10=1.33%) is slightly below STRING-alone's tail H@10=1.66%. This is structural: the cascade only routes the 30% lowest-IC-sum queries to STRING, so high-IC-sum tail diseases (which exist due to LDO stripping or term mismatch) remain in IC-closure ranking. The query_ic_sum proxy captures query sparsity but not LDO failures. A future improvement could use a richer proxy (e.g., incorporating gene-side evidence density).

## Confidence Proxy Validation

Evaluated on val split (n=1,071, train-side only):

| Proxy candidate | Spearman ρ | p-value | Valid? |
|-----------------|-----------|---------|--------|
| max IC-closure score | 0.093 | 0.0024 | NO (ρ<0.1) |
| **query IC sum** | **0.164** | **7×10⁻⁸** | **YES** |
| n raw query terms | 0.122 | 6×10⁻⁵ | YES |
| n genes with positive score | 0.100 | 0.001 | YES |

`max_ic_score` failed validation (ρ < 0.10 criterion). The mission required picking a better proxy — `query_ic_sum` was selected (highest ρ among valid proxies).

Query IC sum quartiles on val: Q1→54.1% rank>200, Q2→43.7%, Q3→39.3%, Q4→39.2%

## Reproduction

```bash
# 1. Download data
mkdir -p ~/research/data && cd ~/research/data
wget "https://purl.obolibrary.org/obo/hp.obo"
wget "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa"
wget "https://purl.obolibrary.org/obo/hp/hpoa/phenotype_to_genes.txt"
wget "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
wget "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"

# 2. Install deps (Python 3.12)
python3 -m venv venv && venv/bin/pip install numpy scipy

# 3. Run cascade
venv/bin/python3 run_cascade.py
# Expected: ~34s on 4 vCPU, no GPU
```

**Data**: HPO 2026-06-23 · STRING v12.0 (confidence ≥ 0.7)  
**Seeds**: main split seed=42, val split seed=43, bootstrap seed=42  
**Platform**: CPU-only, 4 vCPU / 8 GB RAM, ~34s

## Data Sources

- HPO: https://human-phenotype-ontology.github.io/downloads.html (accessed 2026-06-27)
- STRING v12.0: https://string-db.org/ (accessed 2026-06-27)

Strictly non-diagnostic. No patient data. All sources public and legally shareable.
