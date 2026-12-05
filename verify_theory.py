"""Numerical verification of 4PL Fisher information theory and corruption detection."""

import time
import numpy as np
from scipy import optimize, stats
import torch

torch.set_num_threads(2)


def sigmoid_np(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def fisher_4pl_np(theta, a, b, c, d):
    s = sigmoid_np(a * (theta - b))
    p = c + (d - c) * s
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    num = (a ** 2) * ((d - c) ** 2) * ((s * (1.0 - s)) ** 2)
    den = p * (1.0 - p)
    return num / den


def verify_proposition_1(rng, n_samples=10000):
    a = rng.uniform(1.0 / 15.0, 15.0, size=n_samples)
    b = rng.uniform(-2.0, 2.0, size=n_samples)
    c = rng.uniform(0.0, 0.90, size=n_samples)
    d = rng.uniform(c + 1e-3, 1.0, size=n_samples)
    theta = rng.uniform(-4.0, 4.0, size=n_samples)

    info = fisher_4pl_np(theta, a, b, c, d)
    bound = 0.25 * (a ** 2) * (d - c)
    max_violation = float(np.max(info - bound))
    max_ratio = float(np.max(info / bound))
    passed = max_violation <= 1e-12

    print(f"[Proposition 1] Tested {n_samples} random (a, b, c, d, theta) tuples")
    print("  Bound: I_j(theta) <= a_j^2 * (d_j - c_j) / 4")
    print(f"  Max (I_j - bound): {max_violation:.3e} | Max ratio (I_j / bound): {max_ratio:.6f}")
    print(f"  Status: {'PASS' if passed else 'FAIL'}")
    return passed


def verify_proposition_1_tight(rng, n_samples=10000):
    a = rng.uniform(0.1, 5.0, size=n_samples)
    b = rng.uniform(-3.0, 3.0, size=n_samples)
    c = rng.uniform(0.0, 0.90, size=n_samples)
    d = rng.uniform(c + 1e-3, 1.0, size=n_samples)
    theta = rng.uniform(-3.0, 3.0, size=n_samples)

    info = fisher_4pl_np(theta, a, b, c, d)
    tight_bound = ((a ** 2) * ((d - c) ** 2)) / (4.0 * d * (1.0 - c))
    max_violation = float(np.max(info - tight_bound))
    max_ratio = float(np.max(info / tight_bound))
    passed = max_violation <= 1e-12

    print(f"[Proposition 1 (Tight)] Tested {n_samples} random (a, b, c, d, theta) tuples")
    print("  Bound: I_j(theta) <= a_j^2 * (d_j - c_j)^2 / (4 * d_j * (1 - c_j))")
    print(f"  Max (I_j - tight_bound): {max_violation:.3e} | Max (I_j / tight_bound): {max_ratio:.6f}")
    print(f"  Status: {'PASS' if passed else 'FAIL'}")
    return passed


def verify_proposition_2(rng, n_cases=200):
    d_vals = np.linspace(0.05, 1.0, n_cases)
    a_vals = rng.uniform(0.5, 3.0, size=n_cases)
    b_vals = rng.uniform(-2.0, 2.0, size=n_cases)

    max_s_err = 0.0
    max_i_rel_err = 0.0

    for a, b, d in zip(a_vals, b_vals, d_vals):
        s_star = (3.0 - np.sqrt(9.0 - 8.0 * d)) / (4.0 * d)
        theta_star = b + np.log(s_star / (1.0 - s_star)) / a
        i_star = fisher_4pl_np(theta_star, a, b, 0.0, d)

        res = optimize.minimize_scalar(
            lambda th: -fisher_4pl_np(th, a, b, 0.0, d),
            bounds=(b - 10.0 / a, b + 10.0 / a),
            method="bounded",
            options={"xatol": 1e-12},
        )
        s_num = float(sigmoid_np(a * (res.x - b)))
        i_num = float(-res.fun)

        max_s_err = max(max_s_err, abs(s_num - s_star))
        max_i_rel_err = max(max_i_rel_err, abs(i_num - i_star) / max(i_star, 1e-12))

    passed = max_s_err < 1e-6 and max_i_rel_err < 1e-6
    print(f"[Proposition 2] Tested {n_cases} values of d in [0.05, 1.0]")
    print("  Exact S*(d) = (3 - sqrt(9 - 8d)) / (4d)")
    print(f"  Max |S_num - S*|: {max_s_err:.3e} | Max rel I* err: {max_i_rel_err:.3e}")
    print(f"  Status: {'PASS' if passed else 'FAIL'}")
    return passed


def fit_4pl_torch(Y, lam=10.0, max_epochs=450, lr=0.08, seed=0):
    """Fit identifiability-anchored 4PL IRT via projected Adam on CPU."""
    torch.manual_seed(seed)
    M, N = Y.shape
    Y_t = torch.tensor(Y, dtype=torch.float32)

    theta = torch.zeros(M, dtype=torch.float32, requires_grad=True)
    a = torch.ones(N, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(N, dtype=torch.float32, requires_grad=True)
    c = torch.full((N,), 0.05, dtype=torch.float32, requires_grad=True)
    d = torch.full((N,), 0.99, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([theta, a, b, c, d], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.05)

    delta = 1e-4
    a_min, a_max = 1.0 / 15.0, 15.0
    prev_loss = float("inf")

    for epoch in range(max_epochs):
        opt.zero_grad()
        S = torch.sigmoid(a.unsqueeze(0) * (theta.unsqueeze(1) - b.unsqueeze(0)))
        P = torch.clamp(c.unsqueeze(0) + (d - c).unsqueeze(0) * S, 1e-6, 1.0 - 1e-6)

        bce = -(Y_t * torch.log(P) + (1.0 - Y_t) * torch.log(1.0 - P)).sum()
        th_mean = theta.mean()
        th_std = torch.sqrt(torch.mean((theta - th_mean) ** 2) + 1e-8)
        loss = bce + lam * (th_mean ** 2 + (th_std - 1.0) ** 2)
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            a.clamp_(a_min, a_max)
            b.clamp_(-2.0, 2.0)
            c.clamp_(0.0, 1.0 - delta)
            d.clamp_(delta, 1.0)
            bad = (d - c) < delta
            if bad.any():
                mid = torch.clamp(0.5 * (c[bad] + d[bad]), 0.5 * delta, 1.0 - 0.5 * delta)
                c[bad] = mid - 0.5 * delta
                d[bad] = mid + 0.5 * delta

        if epoch > 100 and epoch % 25 == 0:
            cur_loss = float(loss.item())
            if abs(prev_loss - cur_loss) / max(abs(prev_loss), 1.0) < 1e-6:
                break
            prev_loss = cur_loss

    return (
        theta.detach().numpy(),
        a.detach().numpy(),
        b.detach().numpy(),
        c.detach().numpy(),
        d.detach().numpy(),
    )


def compute_auroc(y_true, y_score):
    """Exact AUROC via Mann-Whitney U / rank sum."""
    y_true = np.asarray(y_true, dtype=bool)
    pos = y_score[y_true]
    neg = y_score[~y_true]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    u = np.sum(ranks[:n_pos]) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def verify_corruption_detection(rng, eta=0.10):
    M_cal, N = 50, 1000
    theta = rng.normal(0.0, 1.0, size=M_cal)
    theta = (theta - theta.mean()) / theta.std()

    a_true = rng.uniform(0.5, 2.5, size=N)
    b_true = rng.uniform(-2.0, 2.0, size=N)
    c_true = rng.uniform(0.0, 0.25, size=N)
    d_true = np.ones(N)

    n_corrupt = int(round(eta * N))
    corrupt_idx = rng.choice(N, size=n_corrupt, replace=False)
    is_corrupt = np.zeros(N, dtype=bool)
    is_corrupt[corrupt_idx] = True

    half = n_corrupt // 2
    cap_idx = corrupt_idx[:half]
    flip_idx = corrupt_idx[half:]
    d_true[cap_idx] = rng.uniform(0.20, 0.60, size=len(cap_idx))
    c_true[cap_idx] = np.maximum(0.0, np.minimum(c_true[cap_idx], d_true[cap_idx] - 0.10))

    probs = c_true[None, :] + (d_true - c_true)[None, :] * sigmoid_np(
        a_true[None, :] * (theta[:, None] - b_true[None, :])
    )
    if len(flip_idx) > 0:
        p_flip = rng.uniform(0.40, 0.85, size=len(flip_idx))
        probs[:, flip_idx] = (1.0 - p_flip[None, :]) * probs[:, flip_idx] + p_flip[None, :] * (
            1.0 - probs[:, flip_idx]
        )

    Y = rng.binomial(1, probs).astype(np.float32)

    t0 = time.time()
    th_hat, a_hat, b_hat, c_hat, d_hat = fit_4pl_torch(Y)
    elapsed = time.time() - t0

    auroc_d = compute_auroc(is_corrupt, 1.0 - d_hat)
    r_theta = float(stats.pearsonr(theta, th_hat)[0])
    print(f"[Corruption Detection] M_cal={M_cal}, N={N}, eta={eta:.2f} (fit time: {elapsed:.2f}s)")
    print(f"  Clean d_hat mean={d_hat[~is_corrupt].mean():.3f} (median={np.median(d_hat[~is_corrupt]):.3f})")
    print(f"  Corrupt d_hat mean={d_hat[is_corrupt].mean():.3f} (median={np.median(d_hat[is_corrupt]):.3f})")
    print(f"  AUROC(1 - d_hat): {auroc_d:.4f} | Calibration theta Pearson r: {r_theta:.4f}")
    return auroc_d > 0.85


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    p1 = verify_proposition_1(rng)
    p1_tight = verify_proposition_1_tight(rng)
    p2 = verify_proposition_2(rng)
    p3 = verify_corruption_detection(rng)
    if not (p1 and p1_tight and p2 and p3):
        raise SystemExit(1)
    print("\nAll theoretical and empirical sanity checks PASSED.")
