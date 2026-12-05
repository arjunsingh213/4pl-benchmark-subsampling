"""CPU-only reproducible benchmark suite for Noise-Aware Optimal Subsampling via 4PL IRT."""

import os
import time
import urllib.request
import numpy as np
import pandas as pd
import torch
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
BUDGETS = [25, 50, 100, 200, 500]
NOISE_LEVELS = [0.00, 0.05, 0.10, 0.20]
DMIN_GRID = [0.00, 0.70, 0.80, 0.85, 0.90, 0.95]
SEEDS = list(range(10))
THETA_GRID = np.linspace(-2.0, 2.5, 25)
EPS_FISHER = 0.1
A_MIN = 0.5
D_MIN = 0.85
LAM_ANCHOR = 10.0


def sigmoid_np(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def fisher_4pl_matrix(theta_grid, a, b, c, d):
    """Return (N, G) Fisher information matrix evaluated on theta_grid."""
    logits = a[:, None] * (theta_grid[None, :] - b[:, None])
    s = sigmoid_np(logits)
    p = np.clip(c[:, None] + (d - c)[:, None] * s, 1e-12, 1.0 - 1e-12)
    num = (a[:, None] ** 2) * ((d - c)[:, None] ** 2) * ((s * (1.0 - s)) ** 2)
    return num / (p * (1.0 - p))


def compute_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=bool)
    pos = y_score[y_true]
    neg = y_score[~y_true]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    u = np.sum(ranks[:n_pos]) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def generate_synthetic_dataset(seed, eta, M_cal=50, M_test=30, N=1000):
    """Generate leak-free calibration/test splits with documented dual-mode item corruption.

    Corruption mechanism on eta * N randomly chosen items:
      - Half have capped ceiling feasibility d_j ~ U(0.20, 0.60) (broken test cases /
        unsolvable items where even high-ability models fail).
      - Half have mislabeled / inverted answer keys via independent label-flipping
        with probability p_flip_j ~ U(0.40, 0.85).
    """
    rng = np.random.default_rng(seed)

    theta_cal = rng.normal(0.0, 1.0, size=M_cal)
    theta_cal = (theta_cal - theta_cal.mean()) / theta_cal.std()

    theta_test = rng.normal(0.0, 1.0, size=M_test)
    theta_test = (theta_test - theta_test.mean()) / theta_test.std()

    a_true = rng.uniform(0.5, 2.5, size=N)
    b_true = rng.uniform(-2.0, 2.0, size=N)
    c_true = rng.uniform(0.0, 0.25, size=N)
    d_true = np.ones(N)

    n_corrupt = int(round(eta * N))
    is_corrupt = np.zeros(N, dtype=bool)
    corrupt_type = np.zeros(N, dtype=int)  # 0=clean, 1=capped ceiling, 2=label-flipped
    p_flip = np.zeros(N)

    if n_corrupt > 0:
        corrupt_idx = rng.choice(N, size=n_corrupt, replace=False)
        is_corrupt[corrupt_idx] = True
        half = n_corrupt // 2
        cap_idx = corrupt_idx[:half]
        flip_idx = corrupt_idx[half:]

        corrupt_type[cap_idx] = 1
        d_true[cap_idx] = rng.uniform(0.20, 0.60, size=len(cap_idx))
        c_true[cap_idx] = np.maximum(0.0, np.minimum(c_true[cap_idx], d_true[cap_idx] - 0.10))

        corrupt_type[flip_idx] = 2
        p_flip[flip_idx] = rng.uniform(0.40, 0.85, size=len(flip_idx))

    def sample_responses(theta_vec):
        probs = c_true[None, :] + (d_true - c_true)[None, :] * sigmoid_np(
            a_true[None, :] * (theta_vec[:, None] - b_true[None, :])
        )
        flip_mask = corrupt_type == 2
        if np.any(flip_mask):
            pf = p_flip[None, flip_mask]
            probs[:, flip_mask] = (1.0 - pf) * probs[:, flip_mask] + pf * (1.0 - probs[:, flip_mask])
        return rng.binomial(1, np.clip(probs, 0.0, 1.0)).astype(np.float32)

    Y_cal = sample_responses(theta_cal)
    Y_test = sample_responses(theta_test)
    return {
        "Y_cal": Y_cal,
        "Y_test": Y_test,
        "theta_cal": theta_cal,
        "theta_test": theta_test,
        "is_corrupt": is_corrupt,
        "corrupt_type": corrupt_type,
    }


def fit_irt_torch(Y, model_type="4pl", lam=LAM_ANCHOR, max_epochs=400, lr=0.08, seed=0):
    """Fit identifiability-anchored 2PL, unregularized 4PL, or MAP-regularized 4PL via projected Adam."""
    torch.manual_seed(seed)
    M, N = Y.shape
    Y_t = torch.tensor(Y, dtype=torch.float32)

    theta = torch.zeros(M, dtype=torch.float32, requires_grad=True)
    a = torch.ones(N, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(N, dtype=torch.float32, requires_grad=True)

    is_4pl = model_type in ("4pl", "4pl_reg")
    is_reg = model_type == "4pl_reg"

    if is_4pl:
        c = torch.full((N,), 0.05, dtype=torch.float32, requires_grad=True)
        d = torch.full((N,), 0.99, dtype=torch.float32, requires_grad=True)
        params = [theta, a, b, c, d]
    elif model_type == "2pl":
        c = torch.zeros(N, dtype=torch.float32)
        d = torch.ones(N, dtype=torch.float32)
        params = [theta, a, b]
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    opt = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.05)

    delta = 1e-4
    a_min, a_max = 1.0 / 15.0, 15.0
    prev_loss = float("inf")

    for epoch in range(max_epochs):
        opt.zero_grad()
        S = torch.sigmoid(a.unsqueeze(0) * (theta.unsqueeze(1) - b.unsqueeze(0)))
        if is_4pl:
            P = torch.clamp(c.unsqueeze(0) + (d - c).unsqueeze(0) * S, 1e-6, 1.0 - 1e-6)
        else:
            P = torch.clamp(S, 1e-6, 1.0 - 1e-6)

        bce = -(Y_t * torch.log(P) + (1.0 - Y_t) * torch.log(1.0 - P)).sum()
        th_mean = theta.mean()
        th_std = torch.sqrt(torch.mean((theta - th_mean) ** 2) + 1e-8)
        loss = bce + lam * (th_mean ** 2 + (th_std - 1.0) ** 2)

        if is_reg:
            prior_a = (torch.log(a) ** 2).sum() / (2.0 * (0.6 ** 2))
            prior_d = -7.0 * torch.log(torch.clamp(d, 1e-5, 1.0)).sum()
            prior_c = (
                -0.5 * torch.log(torch.clamp(c, 1e-5, 1.0)).sum()
                - 5.0 * torch.log(torch.clamp(1.0 - c, 1e-5, 1.0)).sum()
            )
            loss = loss + prior_a + prior_d + prior_c

        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            a.clamp_(a_min, a_max)
            b.clamp_(-2.0, 2.0)
            if is_4pl:
                c.clamp_(0.0, 1.0 - delta)
                d.clamp_(delta, 1.0)
                bad = (d - c) < delta
                if bad.any():
                    mid = torch.clamp(0.5 * (c[bad] + d[bad]), 0.5 * delta, 1.0 - 0.5 * delta)
                    c[bad] = mid - 0.5 * delta
                    d[bad] = mid + 0.5 * delta

        if epoch >= 120 and epoch % 20 == 0:
            cur_loss = float(loss.item())
            if abs(prev_loss - cur_loss) / max(abs(prev_loss), 1.0) < 1e-5:
                break
            prev_loss = cur_loss

    return (
        theta.detach().numpy(),
        a.detach().numpy(),
        b.detach().numpy(),
        c.detach().numpy(),
        d.detach().numpy(),
    )


def greedy_fisher_select(I_mat, candidate_mask, K, eps=EPS_FISHER):
    """Greedy maximization of sum_g ln(1 + sum_{j in S} I_j(theta_g) / eps).

    If |candidate_mask| < K (pool starvation), selects all candidates first and
    greedily backfills remaining slots from outside the clean pool so budget K is met.
    """
    N, G = I_mat.shape
    selected = []
    cur_sum = np.zeros(G, dtype=np.float64)
    used = np.zeros(N, dtype=bool)

    def pick_from(pool_idx, count):
        nonlocal cur_sum
        avail = pool_idx.copy()
        for _ in range(count):
            rem = avail[~used[avail]]
            if len(rem) == 0:
                break
            # ln(1 + (cur_sum + I)/eps) = ln(eps + cur_sum + I) - ln(eps)
            vals = np.sum(np.log(eps + cur_sum[None, :] + I_mat[rem]), axis=1)
            best_local = int(np.argmax(vals))
            best_idx = int(rem[best_local])
            selected.append(best_idx)
            used[best_idx] = True
            cur_sum = cur_sum + I_mat[best_idx]

    clean_idx = np.where(candidate_mask)[0]
    n_clean_take = min(K, len(clean_idx))
    pick_from(clean_idx, n_clean_take)

    shortfall = K - len(selected)
    if shortfall > 0:
        fallback_idx = np.where(~candidate_mask)[0]
        pick_from(fallback_idx, shortfall)

    return np.array(selected, dtype=int), shortfall > 0


def select_stratified(pass_rates, K, rng):
    """Sample K items evenly across 10 empirical pass-rate deciles."""
    N = len(pass_rates)
    order = np.lexsort((rng.random(N), pass_rates))
    strata = np.array_split(order, 10)
    base, rem = divmod(K, 10)
    chosen = []
    # Distribute remainder deterministically using rng permutation over strata
    rem_order = rng.permutation(10)
    counts = np.full(10, base, dtype=int)
    counts[rem_order[:rem]] += 1
    for stratum, cnt in zip(strata, counts):
        if cnt > 0:
            picks = rng.choice(stratum, size=min(cnt, len(stratum)), replace=False)
            chosen.append(picks)
    return np.concatenate(chosen)


def estimate_theta_map(Y_sub, a_sub, b_sub, c_sub, d_sub):
    """Estimate held-out ability via MAP with N(0, 1) prior using fine grid + vectorized golden-section."""
    M_test = Y_sub.shape[0]
    grid = np.linspace(-5.0, 5.0, 201)
    s_grid = sigmoid_np(a_sub[None, :] * (grid[:, None] - b_sub[None, :]))
    p_grid = np.clip(c_sub[None, :] + (d_sub - c_sub)[None, :] * s_grid, 1e-9, 1.0 - 1e-9)
    log_p = np.log(p_grid)
    log_1mp = np.log(1.0 - p_grid)

    nll_grid = 0.5 * (grid[None, :] ** 2) - (Y_sub @ log_p.T + (1.0 - Y_sub) @ log_1mp.T)
    best_idx = np.argmin(nll_grid, axis=1)
    lo = grid[np.maximum(0, best_idx - 2)].astype(np.float64)
    hi = grid[np.minimum(len(grid) - 1, best_idx + 2)].astype(np.float64)

    def eval_nll_vec(th_vec, mask=None):
        Y_m = Y_sub if mask is None else Y_sub[mask]
        s = sigmoid_np(a_sub[None, :] * (th_vec[:, None] - b_sub[None, :]))
        p = np.clip(c_sub[None, :] + (d_sub - c_sub)[None, :] * s, 1e-9, 1.0 - 1e-9)
        return 0.5 * (th_vec ** 2) - np.sum(Y_m * np.log(p) + (1.0 - Y_m) * np.log(1.0 - p), axis=1)

    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = 1.0 - inv_phi
    x1 = lo + inv_phi2 * (hi - lo)
    x2 = lo + inv_phi * (hi - lo)
    f1 = eval_nll_vec(x1)
    f2 = eval_nll_vec(x2)

    for _ in range(32):
        left_better = f1 < f2
        hi = np.where(left_better, x2, hi)
        lo = np.where(left_better, lo, x1)

        new_x2 = np.where(left_better, x1, lo + inv_phi * (hi - lo))
        new_x1 = np.where(left_better, lo + inv_phi2 * (hi - lo), x2)
        new_f2 = np.where(left_better, f1, np.empty(M_test))
        new_f1 = np.where(left_better, np.empty(M_test), f2)

        if np.any(left_better):
            new_f1[left_better] = eval_nll_vec(new_x1[left_better], left_better)
        if np.any(~left_better):
            new_f2[~left_better] = eval_nll_vec(new_x2[~left_better], ~left_better)

        x1, x2, f1, f2 = new_x1, new_x2, new_f1, new_f2

    return 0.5 * (lo + hi)


def eval_metrics(theta_hat, theta_true):
    tau = float(stats.kendalltau(theta_hat, theta_true).statistic)
    rho = float(stats.spearmanr(theta_hat, theta_true).statistic)
    rmse = float(np.sqrt(np.mean((theta_hat - theta_true) ** 2)))
    return tau, rho, rmse


def run_synthetic_experiments():
    print("=== Running Experiments A & B (Synthetic Sweep + MAP-Reg Ablation) ===")
    raw_rows = []
    ablation_rows = []
    diag_eta10 = {
        "unreg_auroc": [],
        "reg_auroc": [],
        "unreg_a_all": [],
        "reg_a_all": [],
        "unreg_a_p95": [],
        "reg_a_p95": [],
        "unreg_a_max": [],
        "reg_a_max": [],
    }
    scatter_cache = {}

    t_start = time.time()
    for eta in NOISE_LEVELS:
        eta_t0 = time.time()
        for seed in SEEDS:
            data = generate_synthetic_dataset(seed=seed, eta=eta)
            Y_cal, Y_test = data["Y_cal"], data["Y_test"]
            theta_test = data["theta_test"]
            is_corrupt = data["is_corrupt"]
            N = Y_cal.shape[1]

            _, a2, b2, c2, d2 = fit_irt_torch(Y_cal, model_type="2pl", seed=seed)
            _, a4, b4, c4, d4 = fit_irt_torch(Y_cal, model_type="4pl", seed=seed)
            _, a4r, b4r, c4r, d4r = fit_irt_torch(Y_cal, model_type="4pl_reg", seed=seed)

            if np.isclose(eta, 0.10):
                au_unreg = compute_auroc(is_corrupt, 1.0 - d4)
                au_reg = compute_auroc(is_corrupt, 1.0 - d4r)
                diag_eta10["unreg_auroc"].append(au_unreg)
                diag_eta10["reg_auroc"].append(au_reg)
                diag_eta10["unreg_a_all"].append(a4.copy())
                diag_eta10["reg_a_all"].append(a4r.copy())
                diag_eta10["unreg_a_p95"].append(float(np.percentile(a4, 95)))
                diag_eta10["reg_a_p95"].append(float(np.percentile(a4r, 95)))
                diag_eta10["unreg_a_max"].append(float(np.max(a4)))
                diag_eta10["reg_a_max"].append(float(np.max(a4r)))
                if seed == 0:
                    scatter_cache = {
                        "a_unreg": a4.copy(),
                        "d_unreg": d4.copy(),
                        "auroc_unreg": au_unreg,
                        "a_reg": a4r.copy(),
                        "d_reg": d4r.copy(),
                        "auroc_reg": au_reg,
                        "is_corrupt": is_corrupt.copy(),
                    }

            I2_mat = fisher_4pl_matrix(THETA_GRID, a2, b2, c2, d2)
            I4_mat = fisher_4pl_matrix(THETA_GRID, a4, b4, c4, d4)
            I4r_mat = fisher_4pl_matrix(THETA_GRID, a4r, b4r, c4r, d4r)
            pass_rates_cal = Y_cal.mean(axis=0)
            sel_rng = np.random.default_rng(10000 + seed)

            for K in BUDGETS:
                # 1. Uniform Random (20 draws per seed)
                rand_map_metrics = []
                rand_pr_metrics = []
                for _ in range(20):
                    idx_r = sel_rng.choice(N, size=K, replace=False)
                    th_r = estimate_theta_map(Y_test[:, idx_r], a2[idx_r], b2[idx_r], c2[idx_r], d2[idx_r])
                    rand_map_metrics.append(eval_metrics(th_r, theta_test))
                    pr_r = Y_test[:, idx_r].mean(axis=1)
                    pr_r_z = (pr_r - pr_r.mean()) / max(pr_r.std(), 1e-8)
                    rand_pr_metrics.append(eval_metrics(pr_r_z, theta_test))

                rm_mean = np.mean(rand_map_metrics, axis=0)
                rp_mean = np.mean(rand_pr_metrics, axis=0)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "Uniform Random",
                        "tau": rm_mean[0],
                        "rho": rm_mean[1],
                        "rmse": rm_mean[2],
                        "shortfall": False,
                    }
                )
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "Uniform Random (PassRate)",
                        "tau": rp_mean[0],
                        "rho": rp_mean[1],
                        "rmse": rp_mean[2],
                        "shortfall": False,
                    }
                )

                # 2. Stratified Diff.
                idx_s = select_stratified(pass_rates_cal, K, sel_rng)
                th_s = estimate_theta_map(Y_test[:, idx_s], a2[idx_s], b2[idx_s], c2[idx_s], d2[idx_s])
                ts, rs, es = eval_metrics(th_s, theta_test)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "Stratified Diff.",
                        "tau": ts,
                        "rho": rs,
                        "rmse": es,
                        "shortfall": False,
                    }
                )
                pr_s = Y_test[:, idx_s].mean(axis=1)
                pr_s_z = (pr_s - pr_s.mean()) / max(pr_s.std(), 1e-8)
                tsp, rsp, esp = eval_metrics(pr_s_z, theta_test)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "Stratified Diff. (PassRate)",
                        "tau": tsp,
                        "rho": rsp,
                        "rmse": esp,
                        "shortfall": False,
                    }
                )

                # 3. 2PL-Fisher
                idx_2, _ = greedy_fisher_select(I2_mat, np.ones(N, dtype=bool), K)
                th_2 = estimate_theta_map(Y_test[:, idx_2], a2[idx_2], b2[idx_2], c2[idx_2], d2[idx_2])
                t2, r2, e2 = eval_metrics(th_2, theta_test)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "2PL-Fisher",
                        "tau": t2,
                        "rho": r2,
                        "rmse": e2,
                        "shortfall": False,
                    }
                )

                # 4. 4PL-Fisher (Unreg)
                clean_mask = (a4 >= A_MIN) & (d4 >= D_MIN)
                idx_4, sf4 = greedy_fisher_select(I4_mat, clean_mask, K)
                th_4 = estimate_theta_map(Y_test[:, idx_4], a4[idx_4], b4[idx_4], c4[idx_4], d4[idx_4])
                t4, r4, e4 = eval_metrics(th_4, theta_test)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "4PL-Fisher (Unreg)",
                        "tau": t4,
                        "rho": r4,
                        "rmse": e4,
                        "shortfall": sf4,
                    }
                )

                # 5. 4PL-Fisher (MAP-Reg)
                clean_mask_r = (a4r >= A_MIN) & (d4r >= D_MIN)
                idx_4r, sf4r = greedy_fisher_select(I4r_mat, clean_mask_r, K)
                th_4r = estimate_theta_map(Y_test[:, idx_4r], a4r[idx_4r], b4r[idx_4r], c4r[idx_4r], d4r[idx_4r])
                t4r, r4r, e4r = eval_metrics(th_4r, theta_test)
                raw_rows.append(
                    {
                        "eta": eta,
                        "seed": seed,
                        "K": K,
                        "selector": "4PL-Fisher (MAP-Reg)",
                        "tau": t4r,
                        "rho": r4r,
                        "rmse": e4r,
                        "shortfall": sf4r,
                    }
                )

            # Experiment B at eta = 0.10 and K = 100 for MAP-Reg
            if np.isclose(eta, 0.10):
                for dm in DMIN_GRID:
                    if dm == 0.0:
                        mask = np.ones(N, dtype=bool)
                    else:
                        mask = (a4r >= A_MIN) & (d4r >= dm)
                    idx_ab, sf_ab = greedy_fisher_select(I4r_mat, mask, 100)
                    th_ab = estimate_theta_map(Y_test[:, idx_ab], a4r[idx_ab], b4r[idx_ab], c4r[idx_ab], d4r[idx_ab])
                    tab, rab, eab = eval_metrics(th_ab, theta_test)

                    flagged = ~mask
                    tp = int(np.sum(flagged & is_corrupt))
                    fp = int(np.sum(flagged & ~is_corrupt))
                    fn = int(np.sum(~flagged & is_corrupt))
                    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
                    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

                    ablation_rows.append(
                        {
                            "d_min": dm,
                            "seed": seed,
                            "tau": tab,
                            "rho": rab,
                            "rmse": eab,
                            "v_clean": int(mask.sum()),
                            "precision": prec,
                            "recall": rec,
                            "shortfall": sf_ab,
                        }
                    )

        print(f"  Completed eta={eta:.2f} (10 seeds) in {time.time() - eta_t0:.1f}s")

    print(f"Total synthetic sweep time: {time.time() - t_start:.1f}s")

    raw_df = pd.DataFrame(raw_rows)
    ab_raw_df = pd.DataFrame(ablation_rows)

    summary_df = (
        raw_df.groupby(["eta", "K", "selector"], as_index=False)
        .agg(
            tau_mean=("tau", "mean"),
            tau_std=("tau", "std"),
            rho_mean=("rho", "mean"),
            rho_std=("rho", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            shortfall_count=("shortfall", "sum"),
        )
        .sort_values(["eta", "K", "selector"])
    )

    ablation_df = (
        ab_raw_df.groupby("d_min", as_index=False)
        .agg(
            tau_mean=("tau", "mean"),
            tau_std=("tau", "std"),
            rho_mean=("rho", "mean"),
            rho_std=("rho", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            v_clean_mean=("v_clean", "mean"),
            v_clean_std=("v_clean", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            shortfall_count=("shortfall", "sum"),
        )
        .sort_values("d_min")
    )

    summary_df.to_csv(os.path.join(RESULTS_DIR, "synthetic_summary_reg.csv"), index=False)
    ablation_df.to_csv(os.path.join(RESULTS_DIR, "ablation_dmin_reg.csv"), index=False)

    unreg_all = np.concatenate(diag_eta10["unreg_a_all"])
    reg_all = np.concatenate(diag_eta10["reg_a_all"])
    diagnostics = {
        "unreg_auroc_mean": float(np.mean(diag_eta10["unreg_auroc"])),
        "unreg_auroc_std": float(np.std(diag_eta10["unreg_auroc"], ddof=1)),
        "reg_auroc_mean": float(np.mean(diag_eta10["reg_auroc"])),
        "reg_auroc_std": float(np.std(diag_eta10["reg_auroc"], ddof=1)),
        "unreg_a_p95_pooled": float(np.percentile(unreg_all, 95)),
        "unreg_a_max_pooled": float(np.max(unreg_all)),
        "reg_a_p95_pooled": float(np.percentile(reg_all, 95)),
        "reg_a_max_pooled": float(np.max(reg_all)),
        "unreg_a_p95_seed_mean": float(np.mean(diag_eta10["unreg_a_p95"])),
        "unreg_a_max_seed_mean": float(np.mean(diag_eta10["unreg_a_max"])),
        "reg_a_p95_seed_mean": float(np.mean(diag_eta10["reg_a_p95"])),
        "reg_a_max_seed_mean": float(np.mean(diag_eta10["reg_a_max"])),
    }

    return summary_df, ablation_df, scatter_cache, diagnostics


def run_psn_irt_experiment():
    """Optional Experiment C: Leave-One-Model-Out evaluation on public PSN-IRT matrix."""
    print("\n=== Running Experiment C (Public PSN-IRT Matrix) ===")
    os.makedirs("data", exist_ok=True)
    local_csv = os.path.join("data", "combine.csv")
    if not os.path.exists(local_csv):
        url = "https://raw.githubusercontent.com/Joe-Hall-Lee/PSN-IRT/main/data/combine.csv"
        try:
            urllib.request.urlretrieve(url, local_csv)
            print(f"  Downloaded PSN-IRT matrix to {local_csv}")
        except Exception as exc:
            print(f"  Network download failed ({exc}); skipping Experiment C cleanly.")
            return None, None

    Y_full = pd.read_csv(local_csv, header=None).to_numpy(dtype=np.float32)
    M, N_total = Y_full.shape
    print(f"  Loaded PSN-IRT matrix: M={M} models, N={N_total} items")

    rng = np.random.default_rng(2026)
    pool_idx = rng.choice(N_total, size=5000, replace=False)
    eval_mask = np.ones(N_total, dtype=bool)
    eval_mask[pool_idx] = False

    Y_pool = Y_full[:, pool_idx]
    ref_scores = Y_full[:, eval_mask].mean(axis=1)

    # Full-pool 4PL audits across all 12 models on the 5,000-item pool
    _, a_u, _, _, d_u = fit_irt_torch(Y_pool, model_type="4pl", seed=0)
    _, a_r, _, _, d_r = fit_irt_torch(Y_pool, model_type="4pl_reg", seed=0)

    audit_info = {
        "n_pool": 5000,
        "unreg_low_a": int(np.sum(a_u < A_MIN)),
        "unreg_low_d": int(np.sum(d_u < D_MIN)),
        "unreg_clean": int(np.sum((a_u >= A_MIN) & (d_u >= D_MIN))),
        "reg_low_a": int(np.sum(a_r < A_MIN)),
        "reg_low_d": int(np.sum(d_r < D_MIN)),
        "reg_clean": int(np.sum((a_r >= A_MIN) & (d_r >= D_MIN))),
    }
    print(
        f"  Audit Unreg  (5000 items): |V_clean|={audit_info['unreg_clean']}, "
        f"a_hat<{A_MIN}: {audit_info['unreg_low_a']}, d_hat<{D_MIN}: {audit_info['unreg_low_d']}"
    )
    print(
        f"  Audit MAP-Reg(5000 items): |V_clean|={audit_info['reg_clean']}, "
        f"a_hat<{A_MIN}: {audit_info['reg_low_a']}, d_hat<{D_MIN}: {audit_info['reg_low_d']}"
    )

    psn_budgets = [50, 100, 200]
    selectors = [
        "Uniform Random",
        "Stratified Diff.",
        "2PL-Fisher",
        "4PL-Fisher (Unreg)",
        "4PL-Fisher (MAP-Reg)",
    ]
    preds = {(K, sel): np.zeros(M, dtype=np.float64) for K in psn_budgets for sel in selectors}
    shortfalls = {
        (K, sel): 0 for K in psn_budgets for sel in ("4PL-Fisher (Unreg)", "4PL-Fisher (MAP-Reg)")
    }

    for m in range(M):
        train_idx = [i for i in range(M) if i != m]
        Y_tr = Y_pool[train_idx]
        y_te = Y_pool[m : m + 1]

        _, a2, b2, c2, d2 = fit_irt_torch(Y_tr, model_type="2pl", seed=m)
        _, a4, b4, c4, d4 = fit_irt_torch(Y_tr, model_type="4pl", seed=m)
        _, a4r, b4r, c4r, d4r = fit_irt_torch(Y_tr, model_type="4pl_reg", seed=m)

        I2_mat = fisher_4pl_matrix(THETA_GRID, a2, b2, c2, d2)
        I4_mat = fisher_4pl_matrix(THETA_GRID, a4, b4, c4, d4)
        I4r_mat = fisher_4pl_matrix(THETA_GRID, a4r, b4r, c4r, d4r)
        pr_tr = Y_tr.mean(axis=0)
        fold_rng = np.random.default_rng(500 + m)
        clean_mask = (a4 >= A_MIN) & (d4 >= D_MIN)
        clean_mask_r = (a4r >= A_MIN) & (d4r >= D_MIN)

        for K in psn_budgets:
            r_vals = []
            for _ in range(20):
                idx_r = fold_rng.choice(5000, size=K, replace=False)
                r_vals.append(estimate_theta_map(y_te[:, idx_r], a2[idx_r], b2[idx_r], c2[idx_r], d2[idx_r])[0])
            preds[(K, "Uniform Random")][m] = float(np.mean(r_vals))

            idx_s = select_stratified(pr_tr, K, fold_rng)
            preds[(K, "Stratified Diff.")][m] = estimate_theta_map(
                y_te[:, idx_s], a2[idx_s], b2[idx_s], c2[idx_s], d2[idx_s]
            )[0]

            idx_2, _ = greedy_fisher_select(I2_mat, np.ones(5000, dtype=bool), K)
            preds[(K, "2PL-Fisher")][m] = estimate_theta_map(
                y_te[:, idx_2], a2[idx_2], b2[idx_2], c2[idx_2], d2[idx_2]
            )[0]

            idx_4, sf = greedy_fisher_select(I4_mat, clean_mask, K)
            if sf:
                shortfalls[(K, "4PL-Fisher (Unreg)")] += 1
            preds[(K, "4PL-Fisher (Unreg)")][m] = estimate_theta_map(
                y_te[:, idx_4], a4[idx_4], b4[idx_4], c4[idx_4], d4[idx_4]
            )[0]

            idx_4r, sfr = greedy_fisher_select(I4r_mat, clean_mask_r, K)
            if sfr:
                shortfalls[(K, "4PL-Fisher (MAP-Reg)")] += 1
            preds[(K, "4PL-Fisher (MAP-Reg)")][m] = estimate_theta_map(
                y_te[:, idx_4r], a4r[idx_4r], b4r[idx_4r], c4r[idx_4r], d4r[idx_4r]
            )[0]

    rows = []
    for K in psn_budgets:
        for sel in selectors:
            est = preds[(K, sel)]
            tau = float(stats.kendalltau(est, ref_scores).statistic)
            rho = float(stats.spearmanr(est, ref_scores).statistic)
            rows.append(
                {
                    "K": K,
                    "selector": sel,
                    "kendall_tau": tau,
                    "spearman_rho": rho,
                    "shortfall_folds": shortfalls.get((K, sel), 0),
                }
            )
    psn_df = pd.DataFrame(rows)
    psn_df.to_csv(os.path.join(RESULTS_DIR, "psn_irt_summary_reg.csv"), index=False)
    print(psn_df.to_string(index=False))
    return psn_df, audit_info


def setup_pub_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def save_figure(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURES_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def generate_figures(summary_df, scatter_cache):
    setup_pub_style()
    selectors = [
        "Uniform Random",
        "Stratified Diff.",
        "2PL-Fisher",
        "4PL-Fisher (Unreg)",
        "4PL-Fisher (MAP-Reg)",
    ]
    styles = {
        "Uniform Random": {"color": "#7f7f7f", "marker": "o", "ls": ":"},
        "Stratified Diff.": {"color": "#e69f00", "marker": "s", "ls": "-."},
        "2PL-Fisher": {"color": "#0072b2", "marker": "^", "ls": "--"},
        "4PL-Fisher (Unreg)": {"color": "#d55e00", "marker": "D", "ls": "--"},
        "4PL-Fisher (MAP-Reg)": {"color": "#009e73", "marker": "P", "ls": "-"},
    }

    # Figure 1: Budget curve at eta = 10%
    sub_b = summary_df[np.isclose(summary_df["eta"], 0.10) & summary_df["selector"].isin(selectors)]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for sel in selectors:
        df_s = sub_b[sub_b["selector"] == sel].sort_values("K")
        st = styles[sel]
        x = df_s["K"].to_numpy()
        y = df_s["tau_mean"].to_numpy()
        sd = df_s["tau_std"].to_numpy()
        ax.plot(x, y, label=sel, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.0, ms=5.5)
        ax.fill_between(x, y - sd, y + sd, color=st["color"], alpha=0.10)
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Subsample Budget $K$")
    ax.set_ylabel(r"Held-out Kendall $\tau$")
    ax.set_title(r"Ability Recovery vs. Budget ($\eta = 10\%$ Corruption, 10 Seeds)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right")
    save_figure(fig, "fig_budget_curve_reg")

    # Figure 2: Two-panel Noise comparison at K = 100 (Kendall tau + RMSE)
    sub_n = summary_df[(summary_df["K"] == 100) & summary_df["selector"].isin(selectors)]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), sharex=True)
    x_base = np.arange(len(NOISE_LEVELS))
    offsets = np.linspace(-0.14, 0.14, len(selectors))
    for i, sel in enumerate(selectors):
        df_s = sub_n[sub_n["selector"] == sel].sort_values("eta")
        st = styles[sel]
        axes[0].errorbar(
            x_base + offsets[i],
            df_s["tau_mean"],
            yerr=df_s["tau_std"],
            label=sel,
            color=st["color"],
            marker=st["marker"],
            ls=st["ls"],
            lw=1.9,
            ms=5.2,
            capsize=3.0,
        )
        axes[1].errorbar(
            x_base + offsets[i],
            df_s["rmse_mean"],
            yerr=df_s["rmse_std"],
            label=sel,
            color=st["color"],
            marker=st["marker"],
            ls=st["ls"],
            lw=1.9,
            ms=5.2,
            capsize=3.0,
        )

    for ax in axes:
        ax.set_xticks(x_base)
        ax.set_xticklabels([f"{int(round(100 * e))}%" for e in NOISE_LEVELS])
        ax.set_xlabel(r"Corrupted Item Fraction $\eta$")
    axes[0].set_ylabel(r"Held-out Kendall $\tau$ ($\uparrow$)")
    axes[0].set_title(r"Rank Correlation vs. Corruption ($K = 100$)")
    axes[1].set_ylabel(r"Held-out RMSE ($\downarrow$)")
    axes[1].set_title(r"Calibration Error vs. Corruption ($K = 100$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=5,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    save_figure(fig, "fig_noise_comparison_reg")

    # Figure 3: Two-panel Audit scatter (Unreg vs MAP-Reg, Seed 0, eta = 10%)
    is_corrupt = scatter_cache["is_corrupt"]
    a_u, d_u, au_u = scatter_cache["a_unreg"], scatter_cache["d_unreg"], scatter_cache["auroc_unreg"]
    a_r, d_r, au_r = scatter_cache["a_reg"], scatter_cache["d_reg"], scatter_cache["auroc_reg"]

    xmax = min(8.0, max(float(np.percentile(a_u, 99.5)), float(np.percentile(a_r, 99.5))) + 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharex=True, sharey=True)
    panels = [
        (axes[0], a_u, d_u, au_u, "4PL-Fisher (Unreg)"),
        (axes[1], a_r, d_r, au_r, "4PL-Fisher (MAP-Reg)"),
    ]
    for idx_p, (ax, ah, dh, au, title) in enumerate(panels):
        ax.fill_between([A_MIN, xmax], D_MIN, 1.04, color="#009e73", alpha=0.07, zorder=0)
        ax.scatter(
            ah[~is_corrupt],
            dh[~is_corrupt],
            s=13,
            alpha=0.45,
            color="#0072b2",
            edgecolors="none",
            label=f"Clean ($n={int((~is_corrupt).sum())}$)",
        )
        ax.scatter(
            ah[is_corrupt],
            dh[is_corrupt],
            s=22,
            alpha=0.82,
            color="#d55e00",
            marker="x",
            lw=1.2,
            label=f"Corrupted ($n={int(is_corrupt.sum())}$)",
        )
        ax.axvline(A_MIN, color="#333333", ls="--", lw=1.1, label=rf"$a_{{\min}}={A_MIN}$, $d_{{\min}}={D_MIN}$")
        ax.axhline(D_MIN, color="#333333", ls="--", lw=1.1)
        p95_a = float(np.percentile(ah, 95))
        max_a = float(np.max(ah))
        ax.text(
            0.97,
            0.04,
            f"AUROC$(1 - \\hat{{d}}_j) = {au:.3f}$\n$p_{{95}}(\\hat{{a}}_j)={p95_a:.2f}$, $\\max={max_a:.2f}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
        )
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel(r"Fitted Discrimination $\hat{a}_j$")
        ax.set_title(rf"{title} ($\eta = 10\%$, Seed 0)")
        if idx_p == 0:
            ax.set_ylabel(r"Fitted Ceiling Feasibility $\hat{d}_j$")
            ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", bbox_to_anchor=(0.98, 0.20))

    fig.tight_layout()
    save_figure(fig, "fig_audit_scatter_reg")
    print("Generated updated PDF + PNG figures in figures/")


def generate_latex_tables(summary_df, ablation_df, psn_df, audit_info):
    """Build ready-to-paste booktabs LaTeX tables comparing all 5 methods."""
    main_selectors = [
        "Uniform Random",
        "Stratified Diff.",
        "2PL-Fisher",
        "4PL-Fisher (Unreg)",
        "4PL-Fisher (MAP-Reg)",
    ]
    lines = []
    lines.append("% Auto-generated by run_4pl_benchmark.py -- do not edit manually.")
    lines.append("% Requires \\usepackage{booktabs}\n")

    # Table 1: Kendall tau across all (eta, K)
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Held-out Kendall $\\tau$ (mean $\\pm$ std across 10 seeds) on synthetic benchmarks ($M_{\\text{cal}}=50$, $M_{\\text{test}}=30$, $N=1000$).}"
    )
    lines.append("\\label{tab:synthetic_tau_reg}")
    lines.append("\\begin{tabular}{llccccc}")
    lines.append("\\toprule")
    lines.append(
        "$\\eta$ & $K$ & Uniform Random & Stratified Diff. & 2PL-Fisher & 4PL-Fisher (Unreg) & 4PL-Fisher (MAP-Reg) \\\\"
    )
    lines.append("\\midrule")

    for i_e, eta in enumerate(NOISE_LEVELS):
        for i_k, K in enumerate(BUDGETS):
            sub = summary_df[
                np.isclose(summary_df["eta"], eta)
                & (summary_df["K"] == K)
                & summary_df["selector"].isin(main_selectors)
            ].set_index("selector")
            best_tau = sub["tau_mean"].max()
            cells = []
            for sel in main_selectors:
                m = sub.loc[sel, "tau_mean"]
                s = sub.loc[sel, "tau_std"]
                txt = f"{m:.3f} $\\pm$ {s:.3f}"
                if np.isclose(m, best_tau, atol=1e-4):
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            eta_col = f"{int(round(100 * eta))}\\%" if i_k == 0 else ""
            lines.append(f"{eta_col} & {K} & " + " & ".join(cells) + " \\\\")
        if i_e < len(NOISE_LEVELS) - 1:
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}\n")

    # Table 2: Detailed metrics at K = 100 across noise levels
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Detailed held-out ability recovery at budget $K=100$ across corruption levels $\\eta$.}")
    lines.append("\\label{tab:k100_detail_reg}")
    lines.append("\\begin{tabular}{llccc}")
    lines.append("\\toprule")
    lines.append("$\\eta$ & Selector & Kendall $\\tau$ $\\uparrow$ & Spearman $\\rho$ $\\uparrow$ & RMSE $\\downarrow$ \\\\")
    lines.append("\\midrule")
    for i_e, eta in enumerate(NOISE_LEVELS):
        sub = summary_df[
            np.isclose(summary_df["eta"], eta)
            & (summary_df["K"] == 100)
            & summary_df["selector"].isin(main_selectors)
        ].set_index("selector")
        best_tau = sub["tau_mean"].max()
        best_rho = sub["rho_mean"].max()
        best_rmse = sub["rmse_mean"].min()
        for i_s, sel in enumerate(main_selectors):
            row = sub.loc[sel]
            t_str = f"{row['tau_mean']:.3f} $\\pm$ {row['tau_std']:.3f}"
            r_str = f"{row['rho_mean']:.3f} $\\pm$ {row['rho_std']:.3f}"
            e_str = f"{row['rmse_mean']:.3f} $\\pm$ {row['rmse_std']:.3f}"
            if np.isclose(row["tau_mean"], best_tau, atol=1e-4):
                t_str = f"\\textbf{{{t_str}}}"
            if np.isclose(row["rho_mean"], best_rho, atol=1e-4):
                r_str = f"\\textbf{{{r_str}}}"
            if np.isclose(row["rmse_mean"], best_rmse, atol=1e-4):
                e_str = f"\\textbf{{{e_str}}}"
            eta_col = f"{int(round(100 * eta))}\\%" if i_s == 0 else ""
            lines.append(f"{eta_col} & {sel} & {t_str} & {r_str} & {e_str} \\\\")
        if i_e < len(NOISE_LEVELS) - 1:
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    # Table 3: Ceiling Threshold Ablation for 4PL-Fisher (MAP-Reg)
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Ceiling threshold $d_{\\min}$ ablation for \\texttt{4PL-Fisher (MAP-Reg)} at $\\eta = 10\\%$ and $K = 100$ (mean $\\pm$ std across 10 seeds).}"
    )
    lines.append("\\label{tab:ablation_dmin_reg}")
    lines.append("\\begin{tabular}{cccccc}")
    lines.append("\\toprule")
    lines.append("$d_{\\min}$ & $|\\mathcal{V}_{\\text{clean}}|$ & Precision & Recall & Kendall $\\tau$ $\\uparrow$ & RMSE $\\downarrow$ \\\\")
    lines.append("\\midrule")
    best_ab_tau = ablation_df["tau_mean"].max()
    best_ab_rmse = ablation_df["rmse_mean"].min()
    for _, row in ablation_df.iterrows():
        dm = row["d_min"]
        dm_str = f"{dm:.2f} (unfilt.)" if dm == 0.0 else f"{dm:.2f}"
        vc_str = f"{row['v_clean_mean']:.1f} $\\pm$ {row['v_clean_std']:.1f}"
        pr_str = "--" if np.isnan(row["precision_mean"]) else f"{row['precision_mean']:.3f}"
        rc_str = f"{row['recall_mean']:.3f}"
        t_str = f"{row['tau_mean']:.3f} $\\pm$ {row['tau_std']:.3f}"
        if np.isclose(row["tau_mean"], best_ab_tau, atol=1e-4):
            t_str = f"\\textbf{{{t_str}}}"
        e_str = f"{row['rmse_mean']:.3f} $\\pm$ {row['rmse_std']:.3f}"
        if np.isclose(row["rmse_mean"], best_ab_rmse, atol=1e-4):
            e_str = f"\\textbf{{{e_str}}}"
        lines.append(f"{dm_str} & {vc_str} & {pr_str} & {rc_str} & {t_str} & {e_str} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}\n")

    # Table 4: Optional PSN-IRT
    if psn_df is not None and audit_info is not None:
        lines.append("\\begin{table*}[t]")
        lines.append("\\centering")
        lines.append(
            f"\\caption{{PSN-IRT 12-model leave-one-model-out Kendall $\\tau$ (5,000-item pool; $|\\mathcal{{V}}_{{\\text{{clean}}}}|$: Unreg={audit_info['unreg_clean']}, MAP-Reg={audit_info['reg_clean']}).}}"
        )
        lines.append("\\label{tab:psn_lomo_reg}")
        lines.append("\\begin{tabular}{lccccc}")
        lines.append("\\toprule")
        lines.append(
            "$K$ & Uniform Random & Stratified Diff. & 2PL-Fisher & 4PL-Fisher (Unreg) & 4PL-Fisher (MAP-Reg) \\\\"
        )
        lines.append("\\midrule")
        for K in sorted(psn_df["K"].unique()):
            sub = psn_df[psn_df["K"] == K].set_index("selector")
            best_t = sub["kendall_tau"].max()
            cells = []
            for sel in main_selectors:
                val = sub.loc[sel, "kendall_tau"]
                txt = f"{val:.3f}"
                if np.isclose(val, best_t, atol=1e-4):
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            lines.append(f"{K} & " + " & ".join(cells) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table*}\n")

    tex_path = os.path.join(RESULTS_DIR, "latex_tables_reg.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Saved LaTeX tables to {tex_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    summary_df, ablation_df, scatter_cache, diag = run_synthetic_experiments()
    psn_df, audit_info = run_psn_irt_experiment()
    generate_figures(summary_df, scatter_cache)
    generate_latex_tables(summary_df, ablation_df, psn_df, audit_info)

    print("\n=== Key Diagnostics (Unreg vs. MAP-Reg) ===")
    print(
        f"AUROC(1 - d_hat) at eta=0.10 (10 seeds): "
        f"Unreg = {diag['unreg_auroc_mean']:.4f} +/- {diag['unreg_auroc_std']:.4f} | "
        f"MAP-Reg = {diag['reg_auroc_mean']:.4f} +/- {diag['reg_auroc_std']:.4f}"
    )
    print(
        f"Fitted a_hat at eta=0.10 (pooled 10k items): "
        f"Unreg p95={diag['unreg_a_p95_pooled']:.3f}, max={diag['unreg_a_max_pooled']:.3f} | "
        f"MAP-Reg p95={diag['reg_a_p95_pooled']:.3f}, max={diag['reg_a_max_pooled']:.3f}"
    )
    print(
        f"Fitted a_hat at eta=0.10 (per-seed mean): "
        f"Unreg p95={diag['unreg_a_p95_seed_mean']:.3f}, max={diag['unreg_a_max_seed_mean']:.3f} | "
        f"MAP-Reg p95={diag['reg_a_p95_seed_mean']:.3f}, max={diag['reg_a_max_seed_mean']:.3f}"
    )
    sf_20_500 = summary_df[
        np.isclose(summary_df["eta"], 0.20)
        & (summary_df["K"] == 500)
        & summary_df["selector"].isin(["4PL-Fisher (Unreg)", "4PL-Fisher (MAP-Reg)"])
    ]
    print("Shortfall counts at eta=0.20, K=500:")
    print(sf_20_500[["selector", "shortfall_count"]].to_string(index=False))
    if audit_info is not None:
        print(
            f"PSN-IRT 5000-item audit: "
            f"Unreg (|V_clean|={audit_info['unreg_clean']}, a<0.5: {audit_info['unreg_low_a']}, d<0.85: {audit_info['unreg_low_d']}) | "
            f"MAP-Reg (|V_clean|={audit_info['reg_clean']}, a<0.5: {audit_info['reg_low_a']}, d<0.85: {audit_info['reg_low_d']})"
        )
    ab_shortfalls = ablation_df[ablation_df["shortfall_count"] > 0]
    if not ab_shortfalls.empty:
        print("Pool shortfalls detected in MAP-Reg d_min ablation:")
        print(ab_shortfalls[["d_min", "v_clean_mean", "shortfall_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
