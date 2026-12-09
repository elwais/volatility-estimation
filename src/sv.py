"""Canonical log-volatility SV model

Model (x = log-variance, y = daily log return)
---------------------------------------------
    x_t = mu + phi (x_{t-1} - mu) + sig w_t,   w_t ~ N(0, 1)     (hidden state)
    y_t = exp(x_t / 2) v_t,                    v_t ~ N(0, 1)     (observed return)

Stationary start: x_1 ~ N(mu, sig^2 / (1 - phi^2)).

The model has 3 implementations supplied in this file. First two were taken from
the SMC presentation (upon which the SMC^2 code was built upon) while the third
is the baseline that we'll pit against SVCJ with SMC^2.

`particle_filter`
    Bootstrap (SIS) particle filter at fixed (mu, phi, sig).
`grid_filter`
    Deterministic grid filter with fixed parameters.
`run_unknown_param`
    Grid over theta with a causal posterior weight per theta.

Units
=====
`particle_filter` implementation uses percent returns with mu the log of the
return variance in %^2`. `run_unknown_param` on the other hand grid uses decimal
returns since its prior is centred on decimal scales. As such, it converts its
log scores back to percent units. Therefore every NLPS reported from this module is in
percent units.

Usage
=====
    uv run python src/sv.py fixed   # PF and grid on 2020 -> results/sv_fixed_2020.npz
    uv run python src/sv.py grid    # theta grid on 2000-2020 -> results/sv_grid_sp00.npz
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import norm

from data import MAIN_START, ROOT, load_returns

FloatArr = NDArray[np.float64]

# Fixed-parameter setting of the pres2 SIS run (phi, sigma_w) and its particle count.
PRES2_PHI = 0.97
PRES2_SIGMA_W = 0.10
PRES2_PARTICLES = 2000
PRES2_SEEDS = tuple(range(20))

COVID_START = "2020-02-15"
COVID_END = "2020-04-30"

ANN_FACTOR = 100.0 * np.sqrt(252.0)  # decimal sigma -> annualized percent
T_HEAD = 504  # days used for the stage-A theta box
STAGE_A_LO = np.array([-10.0, 0.5, -4.0])  # (mu, atanh phi, log sig)
STAGE_A_HI = np.array([-6.0, 3.5, 0.0])


@dataclass(frozen=True)
class Theta:
    """Fixed parameters of the log-variance AR(1).

    Attributes
    ==========
    mu : float
        Long-run mean of the log-variance.
    phi : float
        Persistence, |phi| < 1.
    sigma : float
        Innovation standard deviation of the log-variance.
    """

    mu: float
    phi: float
    sigma: float


@dataclass(frozen=True)
class Prior:
    """Gaussian prior on eta = (mu, atanh phi, log sig).

    The defaults are a weakly informative prior.
    """

    mu_mean: float = -8.0
    mu_sd: float = 2.0
    atanh_mean: float = 2.0
    atanh_sd: float = 1.0
    logsig_mean: float = -2.0
    logsig_sd: float = 1.0

    def mean(self) -> FloatArr:
        """Return the prior means in eta coordinates, shape (3,)."""
        return np.array([self.mu_mean, self.atanh_mean, self.logsig_mean])

    def sd(self) -> FloatArr:
        """Return the prior standard deviations in eta coordinates, shape (3,)."""
        return np.array([self.mu_sd, self.atanh_sd, self.logsig_sd])


# ---------------------------------------------------------------------------
# Parameter transforms and prior
# ---------------------------------------------------------------------------


def eta_to_theta(eta: FloatArr) -> tuple[FloatArr, FloatArr, FloatArr]:
    """Map unconstrained eta = (mu, atanh phi, log sig) to (mu, phi, sig).

    Parameters
    ==========
    eta : np.ndarray
        Shape (..., 3).

    Returns
    =======
    mu, phi, sigma : np.ndarray
        Each of shape (...).
    """
    return eta[..., 0], np.tanh(eta[..., 1]), np.exp(eta[..., 2])


def log_prior(eta: FloatArr, prior: Prior) -> FloatArr:
    """Return the unnormalized Gaussian log prior density of eta.

    Parameters
    ==========
    eta : np.ndarray
        Shape (..., 3).
    prior : Prior
        Prior means and standard deviations.

    Returns
    =======
    np.ndarray
        Shape (...). Additive constants are dropped; they cancel in every posterior weight.
    """
    standardized = (eta - prior.mean()) / prior.sd()
    return -0.5 * np.sum(standardized * standardized, axis=-1)


def stationary_sd(phi: FloatArr | float, sigma: FloatArr | float) -> FloatArr | float:
    """Return the stationary standard deviation of the log-variance, sig / sqrt(1 - phi^2).

    Parameters
    ==========
    phi : float or np.ndarray
        Persistence.
    sigma : float or np.ndarray
        Innovation standard deviation.

    Returns
    =======
    float or np.ndarray
        Same shape as the broadcast of `phi` and `sigma`.
    """
    return sigma / np.sqrt(1.0 - phi**2)


def eta_grid(lo: FloatArr, hi: FloatArr, n: int) -> FloatArr:
    """Return a uniform tensor grid over eta-space.

    Parameters
    ==========
    lo, hi : np.ndarray
        Shape (3,). Lower and upper bounds of each eta coordinate.
    n : int
        Points per axis.

    Returns
    =======
    np.ndarray
        Shape (n**3, 3).
    """
    axes = [np.linspace(lo[coord], hi[coord], n) for coord in range(3)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([mesh_axis.ravel() for mesh_axis in mesh], axis=1)


# ---------------------------------------------------------------------------
# Fixed-parameter bootstrap particle filter (pres2 SIS)
# ---------------------------------------------------------------------------


def center_log_variance(y: FloatArr) -> float:
    """Return log of the sample variance of `y`, the pres2 choice of mu.

    Parameters
    ==========
    y : np.ndarray
        Shape (T,). Returns in the units the filter will use.

    Returns
    =======
    float
        `log(var(y, ddof=1))`.

    Notes
    =====
    This uses the whole of `y`. When `y` is a full evaluation window, mu carries
    look-ahead information about the period being scored. It is reproduced here only so
    that the fixed-parameter results match pres2.
    """
    return float(np.log(max(float(np.var(y, ddof=1)), float(np.finfo(np.float64).tiny))))


def systematic_resample(weights: FloatArr, rng: np.random.Generator) -> NDArray[np.intp]:
    """Return N ancestor indices from systematic resampling.

    Parameters
    ==========
    weights : np.ndarray
        Shape (N,). Normalized particle weights.
    rng : np.random.Generator
        Consumes one uniform draw.

    Returns
    =======
    np.ndarray
        Shape (N,) of integer particle indices.
    """
    n_particles = weights.size
    cumulative = np.cumsum(weights, dtype=np.float64)
    cumulative[-1] = 1.0  # guard against 1 - 1e-16 drift pushing a pointer past the end
    uniform_draw = float(rng.random())
    positions = (uniform_draw + np.arange(n_particles, dtype=np.float64)) / n_particles
    return np.searchsorted(cumulative, positions, side="left")


def particle_filter(
    y: FloatArr,
    mu: float,
    phi: float = PRES2_PHI,
    sigma_w: float = PRES2_SIGMA_W,
    n_particles: int = PRES2_PARTICLES,
    seed: int = 42,
    resample_threshold: float = 0.5,
) -> FloatArr:
    """Run a bootstrap particle filter at fixed parameters.

    Parameters
    ==========
    y : np.ndarray
        Shape (T,). Returns, in the units implied by `mu`.
    mu, phi, sigma_w : float
        Fixed parameters; see `Theta`.
    n_particles : int
        Number of particles N.
    seed : int
        Seed for `numpy.random.default_rng`.
    resample_threshold : float
        Resample when the effective sample size falls below `resample_threshold * N`.

    Returns
    =======
    np.ndarray
        Shape (T,). Per-day log predictive densities log p-hat(y_t | y_1:t-1).

    Notes
    =====
    The start is the stationary law of x. The proposal is the transition prior, so the
    weight at each step is the observation density. Weights are kept in log space.
    """
    rng = np.random.default_rng(seed)
    n_obs = y.size

    stationary_std = sigma_w / float(np.sqrt(1.0 - phi**2))
    particles = rng.normal(loc=mu, scale=stationary_std, size=n_particles)
    log_w = np.full(n_particles, -float(np.log(float(n_particles))), dtype=np.float64)

    log_z_inc = np.empty(n_obs)

    for t in range(n_obs):
        if t > 0:  # at t = 0 the particles already come from the stationary law
            noise = rng.normal(0.0, sigma_w, size=n_particles)
            particles = mu + phi * (particles - mu) + noise

        # log p(y_t | x_t) = -0.5 log 2pi - x/2 - 0.5 y^2 exp(-x)
        log_lik = (
            -0.5 * np.log(2.0 * np.pi) - 0.5 * particles - 0.5 * y[t] * y[t] * np.exp(-particles)
        )
        log_w_unnorm = log_w + log_lik

        step_log_evidence = float(logsumexp(log_w_unnorm))
        log_z_inc[t] = step_log_evidence
        log_w = log_w_unnorm - step_log_evidence

        weights = np.exp(log_w)

        n_eff = 1.0 / float(np.sum(weights**2))
        if n_eff < resample_threshold * n_particles:
            particles = particles[systematic_resample(weights, rng)]
            log_w = np.full(n_particles, -float(np.log(float(n_particles))), dtype=np.float64)

    return log_z_inc


# ---------------------------------------------------------------------------
# Fixed-parameter grid filter (exact up to discretization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridResult:
    """Output of `grid_filter`.

    Attributes
    ==========
    log_z_inc : np.ndarray
        Shape (T,). Log predictive density log p(y_t | y_1:t-1, theta).
    pred_m1 : np.ndarray
        Shape (T,). E[exp(x_{t+1} / 2) | y_1:t], the one-step-ahead predictive volatility.
    pred_m2 : np.ndarray
        Shape (T,). E[exp(x_{t+1}) | y_1:t], the one-step-ahead predictive variance.
    """

    log_z_inc: FloatArr
    pred_m1: FloatArr
    pred_m2: FloatArr


def grid_filter(y: FloatArr, theta: Theta, n_grid: int = 201, n_sd: float = 7.0) -> GridResult:
    """Filter one fixed theta on a regular grid of log-variance values.

    Parameters
    ==========
    y : np.ndarray
        Shape (T,). Returns, in the units implied by `theta.mu`.
    theta : Theta
        Fixed parameters.
    n_grid : int
        Number of grid points for x.
    n_sd : float
        Grid half-width in stationary standard deviations around `theta.mu`.

    Returns
    =======
    GridResult
        Per-day log predictive densities and one-step-ahead predictive moments.

    Notes
    =====
    The transition matrix `trans[a, b] = p(grid_a | grid_b) dx` is built once. Each step
    predicts with `trans @ post`, then applies the observation density `N(y_t; 0, exp(x/2)^2)`.
    """
    mu, phi, sigma = theta.mu, theta.phi, theta.sigma
    stationary_sd_value = float(stationary_sd(phi, sigma))
    grid = np.linspace(mu - n_sd * stationary_sd_value, mu + n_sd * stationary_sd_value, n_grid)
    grid_step = grid[1] - grid[0]

    next_mean = mu + phi * (grid - mu)
    standardized = (grid[:, None] - next_mean[None, :]) / sigma
    transition = (
        np.exp(-0.5 * standardized * standardized) / (np.sqrt(2.0 * np.pi) * sigma) * grid_step
    )  # trans[a, b]: from b to a
    vol_grid = np.exp(grid / 2.0)
    var_grid = np.exp(grid)

    posterior = norm.pdf(grid, loc=mu, scale=stationary_sd_value) * grid_step
    posterior /= posterior.sum()

    n_obs = y.size
    log_z_inc = np.empty(n_obs)
    pred_m1 = np.empty(n_obs)
    pred_m2 = np.empty(n_obs)
    for t in range(n_obs):
        if t > 0:
            predicted = np.maximum(transition @ posterior, 0.0)
            predicted /= predicted.sum()
        else:
            predicted = posterior
        likelihood = norm.pdf(y[t], loc=0.0, scale=vol_grid)
        evidence = float(np.sum(predicted * likelihood))
        log_z_inc[t] = np.log(evidence)
        posterior = predicted * likelihood / evidence
        predictive = np.maximum(transition @ posterior, 0.0)
        predictive /= predictive.sum()
        pred_m1[t] = float(predictive @ vol_grid)
        pred_m2[t] = float(predictive @ var_grid)
    return GridResult(log_z_inc, pred_m1, pred_m2)


# ---------------------------------------------------------------------------
# Unknown-parameter run: grid over theta with causal posterior weights
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThetaGridResult:
    """Stacked `GridResult` outputs over a grid of theta.

    Attributes
    ==========
    log_z_inc : np.ndarray
        Shape (K, T). Per-theta log predictive densities.
    pred_m1 : np.ndarray
        Shape (K, T). Per-theta E[exp(x_{t+1} / 2) | y_1:t].
    pred_m2 : np.ndarray
        Shape (K, T). Per-theta E[exp(x_{t+1}) | y_1:t].
    """

    log_z_inc: FloatArr
    pred_m1: FloatArr
    pred_m2: FloatArr


def _theta_worker(
    args: tuple[FloatArr, FloatArr, int, float],
) -> tuple[FloatArr, FloatArr, FloatArr]:
    y, eta, n_grid, n_sd = args
    mu, phi, sigma = eta_to_theta(eta)
    grid_result = grid_filter(
        y, Theta(float(mu), float(phi), float(sigma)), n_grid=n_grid, n_sd=n_sd
    )
    return grid_result.log_z_inc, grid_result.pred_m1, grid_result.pred_m2


def theta_grid_filter(
    y: FloatArr,
    eta: FloatArr,
    n_grid: int = 201,
    n_sd: float = 7.0,
    procs: int = 8,
) -> ThetaGridResult:
    """Run `grid_filter` for every eta row in parallel.

    Parameters
    ==========
    y : np.ndarray
        Shape (T,). Returns in decimal units (see the module Units note).
    eta : np.ndarray
        Shape (K, 3). Grid points in eta-space.
    n_grid, n_sd : int, float
        Passed to `grid_filter`.
    procs : int
        Worker processes.

    Returns
    =======
    ThetaGridResult
        Arrays with one row per theta.
    """
    jobs = [(y, row, n_grid, n_sd) for row in eta]
    with Pool(procs) as pool:
        worker_results = pool.map(_theta_worker, jobs, chunksize=max(1, len(jobs) // (4 * procs)))
    return ThetaGridResult(
        np.stack([o[0] for o in worker_results]),
        np.stack([o[1] for o in worker_results]),
        np.stack([o[2] for o in worker_results]),
    )


def theta_posterior(logprior: FloatArr, log_z_inc: FloatArr) -> FloatArr:
    """Return causal theta weights w[k, t] proportional to prior_k * prod_{s<=t} p(y_s | theta_k).

    Parameters
    ==========
    logprior : np.ndarray
        Shape (K,). Unnormalized log prior at each grid point.
    log_z_inc : np.ndarray
        Shape (K, T). Per-theta one-step log predictive densities.

    Returns
    =======
    np.ndarray
        Shape (K, T). Each column sums to one.
    """
    cumulative_log = np.cumsum(log_z_inc, axis=1) + logprior[:, None]
    cumulative_log -= cumulative_log.max(axis=0, keepdims=True)
    weights = np.exp(cumulative_log)
    weights /= weights.sum(axis=0, keepdims=True)
    return weights


def calibrate_box(
    y_head: FloatArr, prior: Prior, n_a: int = 9, n_b: int = 15, n_sd: float = 4.0, procs: int = 8
) -> tuple[FloatArr, FloatArr, FloatArr]:
    """Choose the stage-B theta grid from a coarse stage-A pass on the first days.

    Stage A is an `n_a**3` box over `STAGE_A_LO`..`STAGE_A_HI`, filtered on `y_head`.
    Its posterior mean and sd (floored at 0.1) set the stage-B box at `+/- n_sd` sd.

    Parameters
    ==========
    y_head : np.ndarray
        Shape (T_head,). Early returns in decimal units.
    prior : Prior
        Prior for the posterior weights.
    n_a, n_b : int
        Points per axis in stages A and B.
    n_sd : float
        Half-width of the stage-B box in stage-A sd.
    procs : int
        Worker processes.

    Returns
    =======
    eta_b : np.ndarray
        Shape (n_b**3, 3). Stage-B grid.
    lo_b, hi_b : np.ndarray
        Shape (3,). Stage-B box bounds.
    """
    eta_a = eta_grid(STAGE_A_LO, STAGE_A_HI, n_a)
    stage_a_log_evidence = theta_grid_filter(y_head, eta_a, procs=procs).log_z_inc
    stage_a_weights = theta_posterior(log_prior(eta_a, prior), stage_a_log_evidence)[:, -1]
    stage_a_mean = stage_a_weights @ eta_a
    stage_a_sd = np.maximum(
        np.sqrt(np.maximum(stage_a_weights @ (eta_a - stage_a_mean) ** 2, 0.0)), 0.1
    )
    box_lo, box_hi = stage_a_mean - n_sd * stage_a_sd, stage_a_mean + n_sd * stage_a_sd
    return eta_grid(box_lo, box_hi, n_b), box_lo, box_hi


@dataclass(frozen=True)
class GridVolResult:
    """Output of `run_unknown_param`.

    Attributes
    ==========
    dates : np.ndarray
        Shape (T,) of 'YYYY-MM-DD' strings.
    y_pct : np.ndarray
        Shape (T,). Input returns in percent.
    vol_mean : np.ndarray
        Shape (T,). E[sigma_{t+1} | y_1:t] in annualized percent, averaged over x and theta.
    vol_sd : np.ndarray
        Shape (T,). Predictive sd of the annualized volatility, over x and theta.
    logev_inc_pct : np.ndarray
        Shape (T,). Theta-marginal log p(y_t | y_1:t-1) in percent units.
    theta_mean_end : np.ndarray
        Shape (3,). Posterior mean of (mu, phi, sig) after the last day.
    edge_mass_end : float
        Posterior mass on the boundary of the stage-B box after the last day.
        A large value means the box is too small.
    box_lo, box_hi : np.ndarray
        Shape (3,). Stage-B box bounds in eta-space.
    n_theta : int
        Number of stage-B grid points.
    wall : float
        Wall-clock seconds.
    """

    dates: NDArray[np.str_]
    y_pct: FloatArr
    vol_mean: FloatArr
    vol_sd: FloatArr
    logev_inc_pct: FloatArr
    theta_mean_end: FloatArr
    edge_mass_end: float
    box_lo: FloatArr
    box_hi: FloatArr
    n_theta: int
    wall: float


def run_unknown_param(
    y_pct: FloatArr,
    dates: NDArray[np.str_],
    t_head: int = T_HEAD,
    prior: Prior | None = None,
    procs: int = 8,
) -> GridVolResult:
    """Run the theta-grid filter over a whole return series.

    Parameters
    ==========
    y_pct : np.ndarray
        Shape (T,). Daily percent log returns.
    dates : np.ndarray
        Shape (T,). Date labels for the returns.
    t_head : int
        Days used for the stage-A calibration of the theta box.
    prior : Prior, optional
        Defaults to `Prior()`.
    procs : int
        Worker processes.

    Returns
    =======
    GridVolResult
        Day-by-day volatility forecasts and log scores, plus diagnostics for the theta box.
    """
    prior = Prior() if prior is None else prior
    start_time = time.perf_counter()
    y = y_pct / 100.0  # decimal returns for the grid

    eta_b, box_lo, box_hi = calibrate_box(y[:t_head], prior, procs=procs)
    grid_results = theta_grid_filter(y, eta_b, procs=procs)

    log_prior_values = log_prior(eta_b, prior)
    theta_weights = theta_posterior(log_prior_values, grid_results.log_z_inc)  # weights after y_1:t
    vol_mean = ANN_FACTOR * np.sum(theta_weights * grid_results.pred_m1, axis=0)
    vol_sd = np.sqrt(
        np.maximum(
            ANN_FACTOR**2 * np.sum(theta_weights * grid_results.pred_m2, axis=0) - vol_mean**2, 0.0
        )
    )

    # Theta-marginal one-step predictive: weights after y_1:t-1, prior at t = 0.
    prior_weights = np.exp(log_prior_values - log_prior_values.max())
    prior_weights /= prior_weights.sum()
    weights_prev = np.concatenate([prior_weights[:, None], theta_weights[:, :-1]], axis=1)
    log_max = grid_results.log_z_inc.max(axis=0)
    log_evidence_decimal = log_max + np.log(
        np.sum(weights_prev * np.exp(grid_results.log_z_inc - log_max), axis=0)
    )
    log_evidence_pct = log_evidence_decimal - np.log(100.0)  # density of percent returns

    on_boundary = np.zeros(eta_b.shape[0], dtype=bool)
    for coord in range(3):
        on_boundary |= (eta_b[:, coord] <= box_lo[coord] + 1e-9) | (
            eta_b[:, coord] >= box_hi[coord] - 1e-9
        )
    theta_values = np.stack(eta_to_theta(eta_b), axis=1)

    return GridVolResult(
        dates=dates,
        y_pct=y_pct,
        vol_mean=vol_mean,
        vol_sd=vol_sd,
        logev_inc_pct=log_evidence_pct,
        theta_mean_end=theta_weights[:, -1] @ theta_values,
        edge_mass_end=float(theta_weights[on_boundary, -1].sum()),
        box_lo=box_lo,
        box_hi=box_hi,
        n_theta=eta_b.shape[0],
        wall=time.perf_counter() - start_time,
    )


# ---------------------------------------------------------------------------
# Command-line entry points
# ---------------------------------------------------------------------------


def run_fixed_2020() -> None:
    """Score 2020 at the pres2 fixed parameters with the PF and the exact grid filter."""
    series = load_returns("2020-01-01", "2020-12-31")
    y = series.to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(series.index).strftime("%Y-%m-%d").to_numpy().astype(str)
    mu = center_log_variance(y)
    theta = Theta(mu, PRES2_PHI, PRES2_SIGMA_W)

    sis = np.stack([particle_filter(y, mu, seed=k) for k in PRES2_SEEDS])
    sis42 = particle_filter(y, mu, seed=42)
    grid_log_scores = grid_filter(y, theta, n_grid=2001, n_sd=8.0).log_z_inc

    in_covid = (dates >= COVID_START) & (dates <= COVID_END)
    print(f"{'method':14s} {'NLPS 2020':>10s} {'sd':>6s} {'NLPS COVID':>11s}")
    for name, log_scores in [
        ("PF 20 seeds", sis),
        ("PF seed 42", sis42[None]),
        ("grid", grid_log_scores[None]),
    ]:
        nlps_total = -log_scores.sum(axis=1)
        sd_total = nlps_total.std(ddof=1) if log_scores.shape[0] > 1 else 0.0
        print(
            f"{name:14s} {nlps_total.mean():10.2f} {sd_total:6.2f} "
            + f"{-log_scores[:, in_covid].sum(axis=1).mean():11.2f}"
        )
    print(f"mu = {mu:.4f} (log var of 2020 returns, look-ahead as in pres2)")

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    np.savez(
        output_dir / "sv_fixed_2020.npz",
        dates=dates,
        y=y,
        sis=sis,
        sis42=sis42,
        grid=grid_log_scores,
        mu=mu,
    )
    print(f"wrote {output_dir / 'sv_fixed_2020.npz'}")


def run_grid_sp00() -> None:
    """Run the theta grid on the 2000-2020 sample and save the day-by-day output."""
    series = load_returns(MAIN_START, "2020-12-31")
    y_pct = series.to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(series.index).strftime("%Y-%m-%d").to_numpy().astype(str)
    result = run_unknown_param(y_pct, dates)

    in_covid = (dates >= COVID_START) & (dates <= COVID_END)
    in_2020 = np.char.startswith(dates, "2020")
    print(
        f"{y_pct.size} days {dates[0]}..{dates[-1]}, "
        + f"{result.n_theta} theta, wall {result.wall:.0f}s"
    )
    print(
        f"edge mass at end {result.edge_mass_end:.1e}; theta end "
        + f"(mu, phi, sig) {np.round(result.theta_mean_end, 4)}"
    )
    print(
        f"NLPS COVID {-result.logev_inc_pct[in_covid].sum():.2f}, 2020 "
        + f"{-result.logev_inc_pct[in_2020].sum():.2f}, "
        + f"2000-2020 {-result.logev_inc_pct.sum():.2f}"
    )

    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    np.savez(
        output_dir / "sv_grid_sp00.npz",
        dates=dates,
        y=y_pct,
        vol_mean=result.vol_mean,
        vol_sd=result.vol_sd,
        logev_inc_pct=result.logev_inc_pct,
        theta_mean_end=result.theta_mean_end,
        edge_mass_end=result.edge_mass_end,
        box_lo=result.box_lo,
        box_hi=result.box_hi,
        n_theta=result.n_theta,
        walltime=result.wall,
    )
    print(f"wrote {output_dir / 'sv_grid_sp00.npz'}")


def main() -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("command", choices=["fixed", "grid"])
    args = parser.parse_args()
    if args.command == "fixed":
        run_fixed_2020()
    else:
        run_grid_sp00()


if __name__ == "__main__":
    main()
