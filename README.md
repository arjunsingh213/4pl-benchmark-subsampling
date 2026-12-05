# Noise-Aware Optimal Subsampling of AI Benchmarks via Regularized Four-Parameter Item Response Theory

**Authors:** Arjun Singh Thakur, Khadar Ali Shaik, Sai Kiran Mudiraj, Prachi Thakur

Official code, verification scripts, experiment logs, and manuscript for *Noise-Aware Optimal Subsampling of AI Benchmarks via Regularized Four-Parameter Item Response Theory*.

## Overview

Static AI evaluation benchmarks frequently contain mislabeled answer keys, ambiguous prompts, and guessing floors that violate standard Two-Parameter Logistic (2PL) Item Response Theory assumptions. This repository provides:

1. **Analytical 4PL Fisher Information Bounds:**
   - **Proposition 1 (Tight Attenuation Bound):** $I_j(\theta) \le \frac{a_j^2 (d_j - c_j)^2}{4\,d_j(1 - c_j)} \le \frac{a_j^2 (d_j - c_j)}{4}$ for all $0 \le c_j < d_j \le 1$ and $\theta \in \mathbb{R}$.
   - **Proposition 2 (Exact Peak & Drift for $c_j = 0$):** Exact peak sensitivity occurs at $S^\star(d_j) = \frac{3 - \sqrt{9 - 8 d_j}}{4 d_j}$. Lowering an item's ceiling from $1.0$ to $0.8$ eliminates $31.8\%$ of peak Fisher information and shifts peak sensitivity downward by $0.267 / a_j$ units.
2. **MAP-Regularized Submodular Fisher Selection (`4PL-Fisher (MAP-Reg)`):**
   - Budget-constrained subsampling framed as normalized log-information maximization over an ability grid with a $(1 - 1/e)$ greedy guarantee in $O(K N G)$ time.
   - Weakly informative per-item Bayesian MAP priors ($\ln a_j \sim \mathcal{N}(0, 0.6^2)$, $d_j \sim \mathrm{Beta}(8, 1)$, $c_j \sim \mathrm{Beta}(1.5, 6.0)$) added to the summed binary cross-entropy and identifiability-anchored objective ($\lambda = 10$).
3. **Auditing vs. Selection Trade-Off:**
   - Unregularized 4PL (`4PL-Fisher (Unreg)`) separates corrupted items via $1 - \hat{d}_j$ at $0.894 \pm 0.020$ AUROC ($\eta = 10\%$) but suffers slope spikes ($p_{95}(\hat{a}_j) = 7.988$) on moderate model panels.
   - MAP regularization curbs slope spikes ($p_{95}(\hat{a}_j) = 2.303$), achieves the highest or tied-highest held-out Kendall $\tau$ in $19$ of $20$ synthetic $(\eta, K)$ settings, cuts ability RMSE by $41.3\%$--$55.9\%$ at $K = 100$ relative to `2PL-Fisher`, and stabilizes small-panel ($M = 12$) leave-one-model-out evaluation on PSN-IRT.

## Repository Layout

- `verify_theory.py` — Numerical verification of Propositions 1–2 and synthetic corruption AUROC.
- `run_4pl_benchmark.py` — Leak-free CPU benchmark runner for Experiments A (synthetic sweep), B ($d_{\min}$ ablation), and C (PSN-IRT 12-model LOMO), plus figure and LaTeX table generation.
- `results/` — Aggregated CSV logs (`synthetic_summary*.csv`, `ablation_dmin*.csv`, `psn_irt_summary*.csv`) and generated `booktabs` LaTeX tables (`latex_tables_reg.tex`).
- `figures/` — Publication figures in PDF and 300-DPI PNG formats (`fig_budget_curve_reg.*`, `fig_noise_comparison_reg.*`, `fig_audit_scatter_reg.*`, plus baseline unregularized plots).
- `paper.tex` / `paper.pdf` — Complete LaTeX manuscript and compiled PDF.
- `requirements.txt` — Python dependencies.

## Reproduction

Tested on CPU with Python 3.12 (`numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `torch 2.15.0+cpu`, `matplotlib 3.11.2`).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Verify Propositions 1-2 and single-seed corruption separation
python verify_theory.py

# 2. Run Experiments A, B, and C, and regenerate *_reg CSVs, tables, and figures
python run_4pl_benchmark.py
```

### Public PSN-IRT Dataset (Experiment C)

Third-party benchmark matrices are not committed to this repository. When running `run_4pl_benchmark.py`, the script checks for `data/combine.csv` and downloads it automatically if internet access is available. To stage it manually ahead of time:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/Joe-Hall-Lee/PSN-IRT/main/data/combine.csv -o data/combine.csv
```

If `data/combine.csv` is absent and offline, Experiment C is skipped cleanly while Experiments A and B complete normally.

## Summary of Held-Out Results ($K = 100$, 10 Seeds)

Values below are taken directly from `results/synthetic_summary_reg.csv` and `results/latex_tables_reg.tex` ($M_{\text{cal}} = 50$, $M_{\text{test}} = 30$, $N = 1{,}000$):

| $\eta$ | Selector | Kendall $\tau$ $\uparrow$ | Spearman $\rho$ $\uparrow$ | RMSE $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: |
| 0% | Uniform Random | $0.869 \pm 0.009$ | $0.968 \pm 0.004$ | $0.378 \pm 0.023$ |
| 0% | Stratified Diff. | $0.878 \pm 0.020$ | $0.973 \pm 0.006$ | $0.361 \pm 0.045$ |
| 0% | 2PL-Fisher | $0.892 \pm 0.023$ | $0.976 \pm 0.006$ | $0.398 \pm 0.040$ |
| 0% | 4PL-Fisher (Unreg) | $0.874 \pm 0.026$ | $0.971 \pm 0.009$ | $0.334 \pm 0.052$ |
| 0% | **4PL-Fisher (MAP-Reg)** | **$0.898 \pm 0.020$** | **$0.979 \pm 0.008$** | **$0.197 \pm 0.014$** |
| 5% | Uniform Random | $0.870 \pm 0.011$ | $0.968 \pm 0.005$ | $0.421 \pm 0.028$ |
| 5% | Stratified Diff. | $0.881 \pm 0.026$ | $0.972 \pm 0.010$ | $0.416 \pm 0.047$ |
| 5% | 2PL-Fisher | $0.891 \pm 0.019$ | $0.977 \pm 0.006$ | $0.435 \pm 0.056$ |
| 5% | 4PL-Fisher (Unreg) | $0.882 \pm 0.027$ | $0.974 \pm 0.011$ | $0.353 \pm 0.054$ |
| 5% | **4PL-Fisher (MAP-Reg)** | **$0.909 \pm 0.025$** | **$0.983 \pm 0.007$** | **$0.192 \pm 0.029$** |
| 10% | Uniform Random | $0.860 \pm 0.017$ | $0.964 \pm 0.007$ | $0.477 \pm 0.020$ |
| 10% | Stratified Diff. | $0.846 \pm 0.030$ | $0.961 \pm 0.012$ | $0.475 \pm 0.034$ |
| 10% | 2PL-Fisher | $0.887 \pm 0.031$ | $0.975 \pm 0.011$ | $0.494 \pm 0.023$ |
| 10% | 4PL-Fisher (Unreg) | $0.878 \pm 0.048$ | $0.972 \pm 0.019$ | $0.360 \pm 0.059$ |
| 10% | **4PL-Fisher (MAP-Reg)** | **$0.906 \pm 0.030$** | **$0.982 \pm 0.008$** | **$0.224 \pm 0.024$** |
| 20% | Uniform Random | $0.858 \pm 0.009$ | $0.964 \pm 0.005$ | $0.559 \pm 0.024$ |
| 20% | Stratified Diff. | $0.860 \pm 0.027$ | $0.966 \pm 0.012$ | $0.541 \pm 0.049$ |
| 20% | 2PL-Fisher | $0.883 \pm 0.017$ | $0.975 \pm 0.006$ | $0.554 \pm 0.039$ |
| 20% | 4PL-Fisher (Unreg) | $0.869 \pm 0.023$ | $0.971 \pm 0.007$ | $0.362 \pm 0.049$ |
| 20% | **4PL-Fisher (MAP-Reg)** | **$0.905 \pm 0.024$** | **$0.981 \pm 0.007$** | **$0.325 \pm 0.038$** |

## Citation

```bibtex
@article{thakur2026noiseaware,
  title={Noise-Aware Optimal Subsampling of AI Benchmarks via Regularized Four-Parameter Item Response Theory},
  author={Thakur, Arjun Singh and Shaik, Khadar Ali and Mudiraj, Sai Kiran and Thakur, Prachi},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE).
