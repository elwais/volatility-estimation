"""Per-pass cost of the 1-D grid filter, for the grid-cost table in the deck.

One pass = one fixed-parameter filter run over the 1980-1999 sample (EJP's window). The volatility
state is 1-D in every model, so one pass is cheap; the table multiplies it by the number of
parameter-grid points and divides by 8 cores.

Models
======
`svj`, `svcj`
    Euler model of `svcj.py` at EJP (2003) Table III parameters. The state V_t is integrated on a
    log-spaced grid of `G` points; the volatility jump is integrated with `Q` equal-probability
    quadrature nodes. Percent returns.
`sv`
    Canonical log-SV at the posterior-mean parameters of the theta grid
    (`results/sv_grid_sp00.npz`). Uses `sv.grid_filter` with 201 points, decimal returns.

Output
======
Printed to stdout: seconds per pass for each model.

Usage
=====
    uv run python src/grid_cost.py
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import torch

import sv
from data import APPENDIX_START, EJP_END, ROOT, load_returns
from svcj import EJP_TABLE3

LOG2PI = math.log(2.0 * math.pi)
G_POINTS = 200
Q_NODES = 16


def normal_pdf(x: torch.Tensor, mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Gaussian density, elementwise.

    Parameters
    ==========
    x, mean, var : torch.Tensor
        Broadcastable. `var` is the variance, not the standard deviation.

    Returns
    =======
    torch.Tensor
        Density values with the broadcast shape.
    """
    return torch.exp(-0.5 * (LOG2PI + torch.log(var) + (x - mean) ** 2 / var))


def grid_loglik(
    y: np.ndarray,
    params: dict[str, float],
    n_grid: int = G_POINTS,
    n_nodes: int = Q_NODES,
    v_min: float = 0.02,
    v_max: float = 150.0,
) -> float:
    """Log-likelihood of the return series by the 1-D grid filter at fixed parameters.

    Parameters
    ==========
    y : np.ndarray
        Shape (T,). Daily percent log returns.
    params : dict
        Natural-unit parameters keyed by `svcj.NAMES`. Missing jump keys default to zero.
    n_grid : int
        Number of state grid points for V_t.
    n_nodes : int
        Number of equal-probability quadrature nodes for the volatility jump.
    v_min, v_max : float
        State grid bounds, in percent squared.

    Returns
    =======
    float
        Sum of one-step-ahead log predictive densities.
    """
    dtype = torch.float64
    lam = params.get("lam", 0.0)
    mu_v = params.get("mu_v", 0.0)
    rho_jump = params.get("rho_J", 0.0)
    mu_y = params.get("mu_y", 0.0)
    sigma_y_sq = params.get("sigma_y", 1.0) ** 2
    m, kappa, theta, sigma_v, rho = (params[k] for k in ("m", "kappa", "theta", "sigma_v", "rho"))

    state = torch.logspace(np.log10(v_min), np.log10(v_max), n_grid, dtype=dtype)
    cell = torch.empty_like(state)
    cell[1:-1] = (state[2:] - state[:-2]) / 2
    cell[0] = state[1] - state[0]
    cell[-1] = state[-1] - state[-2]

    if mu_v > 0:
        vol_jump = -mu_v * torch.log1p(-(torch.arange(n_nodes, dtype=dtype) + 0.5) / n_nodes)
    else:
        vol_jump = torch.zeros(1, dtype=dtype)

    drift = state + kappa * (theta - state)
    vol_scale = sigma_v * torch.sqrt(state)
    sqrt_state = torch.sqrt(state)
    var_jump = state + sigma_y_sq

    # start: stationary Gamma law of the diffusion, as in the particle filter
    gamma_shape = 2 * kappa * theta / sigma_v**2
    gamma_mean = theta + lam * mu_v / kappa
    start = (
        torch.distributions.Gamma(
            torch.tensor(gamma_shape, dtype=dtype),
            torch.tensor(gamma_shape / gamma_mean, dtype=dtype),
        )
        .log_prob(state)
        .exp()
        * cell
    )
    start = start / start.sum()

    var_no_jump = (vol_scale**2 * (1 - rho**2))[:, None]
    var_jump_next = (vol_scale**2 * (rho**2 * sigma_y_sq / var_jump + 1 - rho**2))[:, None]

    loglik = 0.0
    for y_t in y:
        std_return = (y_t - m) / sqrt_state
        kernel = (
            (1 - lam)
            * normal_pdf(y_t, torch.as_tensor(m, dtype=dtype), state)[:, None]
            * normal_pdf(
                state[None, :], (drift + vol_scale * rho * std_return)[:, None], var_no_jump
            )
        )
        if lam > 0:
            for node in vol_jump:
                jump_residual = y_t - m - mu_y - rho_jump * node
                kernel = kernel + (lam / vol_jump.numel()) * normal_pdf(
                    y_t, m + mu_y + rho_jump * node, var_jump
                )[:, None] * normal_pdf(
                    state[None, :],
                    (drift + node + vol_scale * rho * sqrt_state * jump_residual / var_jump)[
                        :, None
                    ],
                    var_jump_next,
                )
        joint = start[:, None] * kernel * cell[None, :]
        normalizer = joint.sum()
        loglik += float(torch.log(normalizer))
        start = joint.sum(0) / normalizer
    return loglik


def time_pass[T](fn: Callable[[], T]) -> tuple[float, T]:
    """Wall time of one call, in seconds, and its return value."""
    t0 = time.perf_counter()
    value = fn()
    return time.perf_counter() - t0, value


def main() -> None:
    torch.set_num_threads(1)  # one core: per-pass cost
    y_pct = load_returns(APPENDIX_START, EJP_END).to_numpy(dtype=np.float64)
    y_dec = y_pct / 100.0
    theta_end = np.load(ROOT / "results" / "sv_grid_sp00.npz")["theta_mean_end"]
    sv_theta = sv.Theta(mu=float(theta_end[0]), phi=float(theta_end[1]), sigma=float(theta_end[2]))

    print(f"S&P 500 {APPENDIX_START}..{EJP_END}, T = {y_pct.size} days, 1 core")

    seconds, _ = time_pass(lambda: sv.grid_filter(y_dec, sv_theta, n_grid=201, n_sd=7.0))
    print(f"sv    one pass {seconds:6.2f} s  (grid 201 points, posterior-mean theta)")

    for model in ("svj", "svcj"):
        seconds, _ = time_pass(lambda m=model: grid_loglik(y_pct, EJP_TABLE3[m]))
        print(
            f"{model:5s} one pass {seconds:6.2f} s  (G = {G_POINTS}, Q = {Q_NODES}, EJP Table III)"
        )


if __name__ == "__main__":
    main()
