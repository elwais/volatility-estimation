"""SVCJ model of Eraker, Johannes, & Polson (2003), Euler-discretized daily (their eq. 2).

Includes the SMC^2 implementation.

We use EJP as shorthand for the above authors.

Note that the notation here corresponds to the original paper, differing from
the notation in the accompanying presentation (which was heavily adapted to
match notation with the canonical AR(1) SV.

The SVCJ model is given by

    y_{t+1} = m + sqrt(V_t) e^y_{t+1} + J_{t+1} xi^y_{t+1}
    V_{t+1} = V_t + kappa (theta - V_t) + sigma_v sqrt(V_t) e^v_{t+1} + J_{t+1} xi^v_{t+1}
    corr(e^y, e^v) = rho,  J ~ Bernoulli(lam),  xi^v ~ Exp(mean mu_v),
    xi^y | xi^v ~ N(mu_y + rho_J xi^v, sigma_y^2)

The SVCJ model has 10 parmaeters total. Fixing xi^v to 0 drops mu_v and rho_J,
thus yielding the SVJ model by Bates (2000).

Parameters may be in either log-, atanh-, or logit-space such that the MH
random walk can be unconstrained. (They are given the appropriate inverting
function to map to the original parameter representation in the model.)

Priors follow EJP Appendix A (mean-zero vague normals for m and rho_J,
half-normals for kappa and kappa*theta, IG(2.5, 0.1) on sigma_v^2, U(-1,1) on
rho, Beta(2,40) on lam, N(0,100) on mu_y, IG(5,20) on sigma_y^2, Gamma(20, rate
10) on mu_v).

Note that y_{t+1} depends on V_t (known at t), so the weight p(y_{t+1} | V_t,
xi^v) is computed with the jump indicator J, after which the jump size xi^y is
integrated out analytically. Then (J, e^y, e^v) are drawn from their exact
conditional given y_{t+1}, and V_{t+1} is propagated. Only xi^v is sampled
blind from its prior.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from data import APPENDIX_START, EJP_END, MAIN_START, load_returns

NAMES = ["m", "kappa", "theta", "sigma_v", "rho", "lam", "mu_y", "sigma_y", "mu_v", "rho_J"]
DIM = {"svj": 8, "svcj": 10}
LOG2PI = math.log(2.0 * math.pi)
V_FLOOR = 1e-4  # daily %^2 floor: V is clamped here after each Euler step (reflecting floor)


def _lgamma(x: float) -> float:
    """Return the log of the Gamma function.

    Parameters
    ==========
    x : float
        Positive argument.

    Returns
    =======
    float
        `log(Gamma(x))`.
    """
    return math.lgamma(x)


def _ig_logpdf(x: torch.Tensor, shape: float, rate: float) -> torch.Tensor:
    """Return the log density of an inverse-gamma distribution, elementwise.

    Parameters
    ==========
    x : torch.Tensor
        Points at which to evaluate the density (positive).
    shape : float
        Shape parameter.
    rate : float
        Rate parameter (the scale of the reciprocal gamma).

    Returns
    =======
    torch.Tensor
        `log IG(x | a, b)` with the same shape as `x`.
    """
    return shape * math.log(rate) - _lgamma(shape) - (shape + 1.0) * torch.log(x) - rate / x


def _norm_logpdf(x: torch.Tensor, mean: float, var: float) -> torch.Tensor:
    """Return the log density of a normal distribution, elementwise.

    Parameters
    ==========
    x : torch.Tensor
        Points at which to evaluate the density.
    mean : float
        Mean of the normal distribution.
    var : float
        Variance (not standard deviation) of the normal distribution.

    Returns
    =======
    torch.Tensor
        `log N(x | mean, var)` with the same shape as `x`.
    """
    return -0.5 * (LOG2PI + math.log(var) + (x - mean) ** 2 / var)


def _reseed(generator: torch.Generator, device: torch.device) -> None:
    """Seed torch's global RNG from `generator`.

    `torch.distributions` samplers take no generator argument, so their draws are made
    reproducible by reseeding the global RNG from `generator` immediately before each call.

    Parameters
    ==========
    generator : torch.Generator
        Source of the new seed.
    device : torch.device
        Device on which the seed is drawn from `generator`.
    """
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=device).item())
    _ = torch.manual_seed(seed)


@dataclass
class Params:
    """Model parameters in natural units, one tensor per parameter.

    Attributes
    ==========
    m, kappa, theta, sigma_v, rho, lam, mu_y, sigma_y, mu_v, rho_J : torch.Tensor
        Parameter values. Shape is (M,) for M parameter draws, or (M, 1) after `col`.
        Parameters that the model does not use are zero, except `sigma_y`, which is 1.
    vol_jumps : bool
        True for SVCJ only (volatility jumps on).
    """

    m: torch.Tensor
    kappa: torch.Tensor
    theta: torch.Tensor
    sigma_v: torch.Tensor
    rho: torch.Tensor
    lam: torch.Tensor
    mu_y: torch.Tensor
    sigma_y: torch.Tensor
    mu_v: torch.Tensor
    rho_J: torch.Tensor
    vol_jumps: bool

    def col(self) -> Params:
        """Return a copy with every parameter reshaped to (M, 1).

        Returns
        =======
        Params
            Same flags, with each tensor of shape (M, 1) so it broadcasts against (M, N)
            particle arrays.
        """
        keyword_arguments = {k: getattr(self, k)[:, None] for k in NAMES}
        return Params(**keyword_arguments, vol_jumps=self.vol_jumps)

    def stack(self) -> torch.Tensor:
        """Stack the parameters into one tensor, columns in `NAMES` order.

        Returns
        =======
        torch.Tensor
            Shape (M, len(NAMES)).
        """
        return torch.stack([getattr(self, k) for k in NAMES], dim=1)


def to_params(eta: torch.Tensor, model: str) -> Params:
    """Map unconstrained coordinates to natural-unit parameters.

    Parameters
    ==========
    eta : torch.Tensor
        Shape (M, DIM[model]). Each row is one parameter draw in unconstrained space:
        identity for m and mu_y, log for kappa, theta, sigma_v, sigma_y and mu_v,
        atanh for rho, logit for lam, identity for rho_J.
    model : str
        `"svj"` or `"svcj"`.

    Returns
    =======
    Params
        Natural-unit parameters, each of shape (M,).
    """
    dim = DIM[model]
    M = eta.shape[0]
    zeros = torch.zeros(M, dtype=eta.dtype, device=eta.device)
    lam = torch.sigmoid(eta[:, 5]) if dim >= 8 else zeros
    mu_y = eta[:, 6] if dim >= 8 else zeros
    sigma_y = torch.exp(eta[:, 7]) if dim >= 8 else zeros + 1.0
    mu_v = torch.exp(eta[:, 8]) if dim >= 10 else zeros
    rho_J = eta[:, 9] if dim >= 10 else zeros
    return Params(
        m=eta[:, 0],
        kappa=torch.exp(eta[:, 1]),
        theta=torch.exp(eta[:, 2]),
        sigma_v=torch.exp(eta[:, 3]),
        rho=torch.tanh(eta[:, 4]),
        lam=lam,
        mu_y=mu_y,
        sigma_y=sigma_y,
        mu_v=mu_v,
        rho_J=rho_J,
        vol_jumps=dim >= 10,
    )


def from_natural(natural_params: np.ndarray, model: str) -> np.ndarray:
    """Map natural-unit parameters to unconstrained coordinates (inverse of `to_params`).

    Parameters
    ==========
    natural_params : np.ndarray
        Shape (..., k) with k >= DIM[model]. The last axis holds the natural parameters in
        `NAMES` order; only the first DIM[model] entries are read.
    model : str
        `"svj"` or `"svcj"`.

    Returns
    =======
    np.ndarray
        Shape (..., DIM[model]) of unconstrained coordinates.
    """
    dim = DIM[model]
    natural_params = np.asarray(natural_params, dtype=float)
    eta = np.empty((*natural_params.shape[:-1], dim))
    eta[..., 0] = natural_params[..., 0]
    eta[..., 1] = np.log(natural_params[..., 1])
    eta[..., 2] = np.log(natural_params[..., 2])
    eta[..., 3] = np.log(natural_params[..., 3])
    eta[..., 4] = np.arctanh(natural_params[..., 4])
    if dim >= 8:
        eta[..., 5] = np.log(natural_params[..., 5] / (1 - natural_params[..., 5]))
        eta[..., 6] = natural_params[..., 6]
        eta[..., 7] = np.log(natural_params[..., 7])
    if dim >= 10:
        eta[..., 8] = np.log(natural_params[..., 8])
        eta[..., 9] = natural_params[..., 9]
    return eta


def log_prior(eta: torch.Tensor, model: str) -> torch.Tensor:
    """Return the log prior density of unconstrained parameters.

    The priors are EJP (2003) Appendix A, stated on the natural scale. The log Jacobian of
    the transform to `eta` is included, so the value is a density in `eta`.

    Parameters
    ==========
    eta : torch.Tensor
        Shape (M, DIM[model]) of unconstrained draws.
    model : str
        `"svj"` or `"svcj"`.

    Returns
    =======
    torch.Tensor
        Shape (M,). Entries are -inf where the density is not finite.
    """
    dim = DIM[model]
    params = to_params(eta, model)
    log_density = _norm_logpdf(params.m, 0.0, 25.0)
    # kappa ~ N+(0,1); kappa*theta ~ N+(0,1)  => density in (log kappa, log theta):
    # 2N(kappa) * 2N(kappa theta) * kappa  [d(k theta)/d theta] * kappa * theta [log Jacobians]
    kappa_theta = params.kappa * params.theta
    log_density = (
        log_density
        + math.log(2.0)
        + _norm_logpdf(params.kappa, 0.0, 1.0)
        + math.log(2.0)
        + _norm_logpdf(kappa_theta, 0.0, 1.0)
    )
    log_density = log_density + torch.log(params.kappa) + eta[:, 1] + eta[:, 2]
    # sigma_v^2 ~ IG(2.5, 0.1); d sigma_v^2 / d log sigma_v = 2 sigma_v^2
    sigma_v_sq = params.sigma_v**2
    log_density = (
        log_density + _ig_logpdf(sigma_v_sq, 2.5, 0.1) + math.log(2.0) + torch.log(sigma_v_sq)
    )
    # rho ~ U(-1,1); rho = tanh(u)
    log_density = log_density + math.log(0.5) + torch.log1p(-(params.rho**2))
    if dim >= 8:
        beta_a, beta_b = 2.0, 40.0
        log_beta_norm = _lgamma(beta_a) + _lgamma(beta_b) - _lgamma(beta_a + beta_b)
        log_density = (
            log_density
            + (beta_a - 1) * torch.log(params.lam)
            + (beta_b - 1) * torch.log1p(-params.lam)
            - log_beta_norm
        )
        log_density = log_density + torch.log(params.lam) + torch.log1p(-params.lam)
        log_density = log_density + _norm_logpdf(params.mu_y, 0.0, 100.0)
        sigma_y_sq = params.sigma_y**2
        log_density = (
            log_density + _ig_logpdf(sigma_y_sq, 5.0, 20.0) + math.log(2.0) + torch.log(sigma_y_sq)
        )
    if dim >= 10:
        gamma_shape, gamma_rate = 20.0, 10.0
        log_density = (
            log_density
            + gamma_shape * math.log(gamma_rate)
            - _lgamma(gamma_shape)
            + (gamma_shape - 1) * torch.log(params.mu_v)
            - gamma_rate * params.mu_v
        )
        log_density = log_density + torch.log(params.mu_v)
        log_density = log_density + _norm_logpdf(params.rho_J, 0.0, 4.0)
    return torch.where(
        torch.isfinite(log_density), log_density, torch.full_like(log_density, -torch.inf)
    )


def sample_prior(
    M: int, model: str, generator: torch.Generator, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Draw M parameter vectors from the prior, in unconstrained coordinates.

    Parameters
    ==========
    M : int
        Number of draws.
    model : str
        `"svj"` or `"svcj"`.
    generator : torch.Generator
        Random number generator.
    device : torch.device
        Device for the returned tensor.
    dtype : torch.dtype
        Floating-point dtype for the returned tensor.

    Returns
    =======
    torch.Tensor
        Shape (M, DIM[model]), in the coordinates used by `to_params`.
    """
    dim = DIM[model]
    draw_normal = lambda *s: torch.randn(*s, generator=generator, device=device, dtype=dtype)  # noqa: E731
    draw_uniform = lambda *s: torch.rand(*s, generator=generator, device=device, dtype=dtype)  # noqa: E731

    def gamma(shape: float, rate: float) -> torch.Tensor:
        """Draw M Gamma(shape, rate) variates, reseeding from `generator` first."""
        distribution = torch.distributions.Gamma(
            torch.full((M,), shape, device=device, dtype=dtype),
            torch.full((M,), rate, device=device, dtype=dtype),
        )
        _reseed(generator, device)
        return distribution.sample()

    eta = torch.empty(M, dim, device=device, dtype=dtype)
    eta[:, 0] = 5.0 * draw_normal(M)
    kappa = draw_normal(M).abs().clamp_min(1e-6)
    kappa_theta = draw_normal(M).abs().clamp_min(1e-8)
    eta[:, 1] = torch.log(kappa)
    eta[:, 2] = torch.log(kappa_theta / kappa)
    eta[:, 3] = 0.5 * torch.log(1.0 / gamma(2.5, 0.1))  # sigma_v^2 = 1/Gamma(a, rate b) ~ IG(a, b)
    eta[:, 4] = torch.atanh((2.0 * draw_uniform(M) - 1.0).clamp(-0.999999, 0.999999))
    if dim >= 8:
        gamma_a, gamma_b = gamma(2.0, 1.0), gamma(40.0, 1.0)
        lam = gamma_a / (gamma_a + gamma_b)
        eta[:, 5] = torch.log(lam / (1 - lam))
        eta[:, 6] = 10.0 * draw_normal(M)
        eta[:, 7] = 0.5 * torch.log(1.0 / gamma(5.0, 20.0))
    if dim >= 10:
        eta[:, 8] = torch.log(gamma(20.0, 10.0))
        eta[:, 9] = 2.0 * draw_normal(M)
    return eta


# --------------------------------------------------------------------------- particle filter


@dataclass
class Bank:
    """State of M particle filters, each with N particles.

    Attributes
    ==========
    V : torch.Tensor
        Shape (M, N). Variance particles V_t, which drive the next return.
    log_weights : torch.Tensor
        Shape (M, N). Normalized log weights.
    log_evidence : torch.Tensor
        Shape (M,). Accumulated log-likelihood estimate log p-hat(y_{1:t} | theta).
    """

    V: torch.Tensor  # (M, N) variance particles V_t (drive y_{t+1})
    log_weights: torch.Tensor  # (M, N) normalized log weights
    log_evidence: torch.Tensor  # (M,) cumulative log-likelihood estimate


def init_bank(params: Params, N: int, generator: torch.Generator) -> Bank:
    """Initialize M filters with N particles drawn from the stationary variance law.

    V_0 is Gamma-distributed with the stationary mean of the square-root process, including
    the jump contribution `lam * mu_v / kappa`. Weights start uniform.

    Parameters
    ==========
    params : Params
        Parameters of shape (M,) for M independent filters.
    N : int
        Particles per filter.
    generator : torch.Generator
        Random number generator.

    Returns
    =======
    Bank
        Initial state with `log_evidence` set to zero.
    """
    M = params.m.shape[0]
    device, dtype = params.m.device, params.m.dtype
    mean = params.theta + params.lam * params.mu_v / params.kappa
    shape = (2.0 * params.kappa * params.theta / params.sigma_v**2).clamp(0.5, 1e4)
    rate = shape / mean
    _reseed(generator, device)
    gamma_draw = torch.distributions.Gamma(
        shape[:, None].expand(M, N), rate[:, None].expand(M, N)
    ).sample()
    V = gamma_draw.clamp_min(V_FLOOR)
    log_weights = torch.full((M, N), -math.log(N), device=device, dtype=dtype)
    return Bank(
        V=V, log_weights=log_weights, log_evidence=torch.zeros(M, device=device, dtype=dtype)
    )


def _systematic(log_weights: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw systematic resampling indices independently for each row.

    Parameters
    ==========
    log_weights : torch.Tensor
        Shape (M, N). Normalized log weights.
    generator : torch.Generator
        Random number generator; one uniform draw per row.

    Returns
    =======
    torch.Tensor
        Shape (M, N) of integer particle indices.
    """
    M, N = log_weights.shape
    weights = torch.softmax(log_weights, dim=1)
    cdf = torch.cumsum(weights, dim=1)
    cdf[:, -1] = 1.0
    start_offset = torch.rand(
        M, 1, generator=generator, device=log_weights.device, dtype=log_weights.dtype
    )
    positions = (
        start_offset + torch.arange(N, device=log_weights.device, dtype=log_weights.dtype)[None, :]
    ) / N
    return torch.searchsorted(cdf, positions).clamp_max(N - 1)


def pf_step(
    filter_bank: Bank,
    column_params: Params,
    y: float,
    generator: torch.Generator,
    ess_frac: float = 0.5,
):
    """Advance M particle filters by one daily return.

    Parameters
    ==========
    filter_bank : Bank
        Current filter state.
    column_params : Params
        Column parameters, each of shape (M, 1); see `Params.col`.
    y : float
        Observed daily return y_{t+1} in percent units.
    generator : torch.Generator
        Random number generator for all draws.
    ess_frac : float, default 0.5
        Resample a row when its effective sample size falls below `ess_frac * N`.

    Returns
    =======
    filter_bank : Bank
        Updated state, with `log_evidence` increased by `log_predictive_density`.
    log_predictive_density : torch.Tensor
        Shape (M,). Incremental log-likelihood log p-hat(y_{t+1} | y_{1:t}, theta).
    jump_prob : torch.Tensor
        Shape (M,). Filtered jump probability P-hat(J_{t+1} = 1 | y_{1:t+1}, theta).
    Vmean : torch.Tensor
        Shape (M,). Filtered mean E-hat[V_{t+1} | y_{1:t+1}, theta], the variance that drives
        the next return.

    Notes
    =====
    The step is fully adapted in the return. The jump indicator and jump size xi^y are
    integrated out analytically. Only xi^v is drawn blind, from its prior.
    """
    V, log_weights = filter_bank.V, filter_bank.log_weights
    M, N = V.shape
    device, dtype = V.device, V.dtype
    sd_from_V = torch.sqrt(V)
    no_jump_residual = y - column_params.m
    no_jump_log_likelihood = -0.5 * (
        LOG2PI + torch.log(V) + no_jump_residual * no_jump_residual / V
    )
    if column_params.vol_jumps:
        uniform_draw = torch.rand(M, N, generator=generator, device=device, dtype=dtype)
        vol_jump_size = -column_params.mu_v * torch.log1p(-uniform_draw)
    else:
        vol_jump_size = torch.zeros_like(V)
    jump_return_var = V + column_params.sigma_y**2
    jump_residual = y - column_params.m - column_params.mu_y - column_params.rho_J * vol_jump_size
    jump_log_likelihood = -0.5 * (
        LOG2PI + torch.log(jump_return_var) + jump_residual * jump_residual / jump_return_var
    )
    log_prob_no_jump = torch.log1p(-column_params.lam) + no_jump_log_likelihood
    log_prob_jump = torch.log(column_params.lam) + jump_log_likelihood
    log_likelihood = torch.logaddexp(log_prob_no_jump, log_prob_jump)
    jump_probability = torch.exp(log_prob_jump - log_likelihood)
    log_weights_unnorm = log_weights + log_likelihood
    log_predictive_density = torch.logsumexp(log_weights_unnorm, dim=1)
    log_weights = log_weights_unnorm - log_predictive_density[:, None]
    weights = torch.exp(log_weights)
    jump_prob = (weights * jump_probability).sum(1)

    # adaptive resampling (rows independently)
    ess = 1.0 / (weights * weights).sum(1)
    needs_resampling = ess < ess_frac * N
    if bool(needs_resampling.any()):
        resample_index = _systematic(log_weights, generator)
        resample_mask = needs_resampling[:, None]
        V = torch.where(resample_mask, torch.gather(V, 1, resample_index), V)  # pyright: ignore[reportConstantRedefinition]
        sd_from_V = torch.where(
            resample_mask, torch.gather(sd_from_V, 1, resample_index), sd_from_V
        )
        vol_jump_size = torch.where(
            resample_mask, torch.gather(vol_jump_size, 1, resample_index), vol_jump_size
        )
        jump_probability = torch.where(
            resample_mask, torch.gather(jump_probability, 1, resample_index), jump_probability
        )
        jump_residual = torch.where(
            resample_mask, torch.gather(jump_residual, 1, resample_index), jump_residual
        )
        jump_return_var = torch.where(
            resample_mask, torch.gather(jump_return_var, 1, resample_index), jump_return_var
        )
        log_weights = torch.where(
            resample_mask, torch.full_like(log_weights, -math.log(N)), log_weights
        )

    # exact conditional draws of (J, e^y, e^v) given y, then propagate V
    z_return = torch.randn(M, N, generator=generator, device=device, dtype=dtype)
    z_vol = torch.randn(M, N, generator=generator, device=device, dtype=dtype)
    ey_no_jump = no_jump_residual / sd_from_V
    jump_indicator = (
        torch.rand(M, N, generator=generator, device=device, dtype=dtype) < jump_probability
    )
    ey_jump = (
        sd_from_V * jump_residual / jump_return_var
        + torch.sqrt(column_params.sigma_y**2 / jump_return_var) * z_return
    )
    return_shock = torch.where(jump_indicator, ey_jump, ey_no_jump)
    vol_shock = column_params.rho * return_shock + torch.sqrt(1.0 - column_params.rho**2) * z_vol
    V_next = (
        V
        + column_params.kappa * (column_params.theta - V)
        + column_params.sigma_v * sd_from_V * vol_shock
    )
    if column_params.vol_jumps:
        V_next = V_next + torch.where(
            jump_indicator, vol_jump_size, torch.zeros_like(vol_jump_size)
        )
    V_next = V_next.clamp_min(V_FLOOR)
    Vmean = (torch.exp(log_weights) * V_next).sum(1)
    return (
        Bank(
            V=V_next,
            log_weights=log_weights,
            log_evidence=filter_bank.log_evidence + log_predictive_density,
        ),
        log_predictive_density,
        jump_prob,
        Vmean,
    )


def run_pf(y: torch.Tensor, params: Params, N: int, generator: torch.Generator) -> Bank:
    """Run one particle filter over a whole return series at fixed parameters.

    Parameters
    ==========
    y : torch.Tensor
        Shape (T,). Daily returns in percent units.
    params : Params
        Parameters of shape (M,) for M independent filters.
    N : int
        Particles per filter.
    generator : torch.Generator
        Random number generator.

    Returns
    =======
    Bank
        Final state after all T steps. `log_evidence` holds the log-likelihood estimate.
    """
    filter_bank = init_bank(params, N, generator)
    column_params = params.col()
    for t in range(y.shape[0]):
        filter_bank, _, _, _ = pf_step(filter_bank, column_params, float(y[t]), generator)
    return filter_bank


# --------------------------------------------------------------------------- simulation


def simulate(
    natural_params: dict[str, float], T: int, substeps: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate the SVCJ model by Euler steps on a grid of `1 / substeps` days.

    Follows EJP (2003) Appendix C. Each day is split into `substeps` Euler steps, and
    jumps are checked at each step.

    Parameters
    ==========
    natural_params : dict[str, float]
        Natural-unit parameters keyed by the names in `NAMES`.
    T : int
        Number of trading days to simulate.
    substeps : int
        Euler steps per day.
    seed : int
        Seed for `numpy.random.default_rng`.

    Returns
    =======
    y : np.ndarray
        Shape (T,). Daily percent log returns.
    Vd : np.ndarray
        Shape (T,). Variance at the start of each day.
    Jd : np.ndarray
        Shape (T,), bool. True if at least one jump occurred during the day.
    """
    rng = np.random.default_rng(seed)
    step = 1.0 / substeps
    m, kappa, theta, sigma_v, rho = (
        natural_params["m"],
        natural_params["kappa"],
        natural_params["theta"],
        natural_params["sigma_v"],
        natural_params["rho"],
    )
    lam, mu_y, sigma_y, mu_v, rho_J = (
        natural_params["lam"],
        natural_params["mu_y"],
        natural_params["sigma_y"],
        natural_params["mu_v"],
        natural_params["rho_J"],
    )
    V = theta + lam * mu_v / kappa
    y = np.zeros(T)
    Vd = np.zeros(T)
    Jd = np.zeros(T, dtype=bool)
    for t in range(T):
        Vd[t] = V
        for _ in range(substeps):
            z_return = rng.standard_normal()
            z_vol = rho * z_return + math.sqrt(1 - rho * rho) * rng.standard_normal()
            V_positive = max(V, 0.0)
            return_increment = m * step + math.sqrt(V_positive * step) * z_return
            variance_increment = (
                kappa * (theta - V_positive) * step + sigma_v * math.sqrt(V_positive * step) * z_vol
            )
            if rng.random() < lam * step:
                vol_jump = rng.exponential(mu_v) if mu_v > 0 else 0.0
                return_increment += mu_y + rho_J * vol_jump + sigma_y * rng.standard_normal()
                variance_increment += vol_jump
                Jd[t] = True
            y[t] += return_increment
            V = V + variance_increment  # pyright: ignore[reportConstantRedefinition]
    return y, Vd, Jd


# ---------------------------------------------------------------------------
# SMC^2 (Chopin, Jacob & Papaspiliopoulos 2013) for the SVJ and SVCJ models
# ---------------------------------------------------------------------------
#
# Outer layer: M theta-particles (unconstrained eta) with normalized weights W.
# Inner layer: for each theta, an N-particle fully adapted filter (`pf_step`).
#
# Each day t:
#   1. advance all M inner filters by y_t, giving incremental log-likelihoods inc_m;
#   2. log p-hat(y_t | y_{1:t-1}) = logsumexp(log W + log_predictive_density),
#      then log W += log_predictive_density;
#   3. record posterior summaries of theta, the filtered spot variance and jump probability;
#   4. if ESS < ess_frac * M: resample theta-particles (with their filters), then n_moves
#      PMMH random-walk moves whose likelihoods come from fresh filters re-run over y_{1:t};
#   5. if the mean PMMH acceptance falls below acc_low: double N (exchange step: fresh 2N
#      filters, reweight theta-particles by Z-hat_2N / Z-hat_N), up to n_max.


@dataclass
class Settings:
    """Tuning of one SMC^2 run.

    Attributes
    ==========
    model : str
        `"svj"` or `"svcj"`.
    M : int
        Number of theta-particles.
    N : int
        Initial number of state particles per theta.
    n_max : int
        Upper limit on N after doubling.
    n_moves : int
        PMMH moves per resampling step.
    rw_scale : float
        Random-walk scale. 0 means 2.38 / sqrt(d).
    acc_low : float
        Mean PMMH acceptance below which N is doubled.
    ess_frac : float
        Resample theta-particles when ESS < ess_frac * M.
    seed : int
        Seed for the torch generators.
    checkpoints : list of int
        Day indices at which to save theta-particles and state draws.
    ckpt_states : int
        State draws V_t saved per theta-particle at each checkpoint.
    """

    model: str = "svcj"
    M: int = 1000
    N: int = 200
    n_max: int = 6400
    n_moves: int = 3
    rw_scale: float = 0.0
    acc_low: float = 0.15
    ess_frac: float = 0.5
    seed: int = 0
    # Not exposed by the CLI: `svcj.py smc2` leaves this empty, so the saved
    # `checkpoints` array and the `ckpt_*` arrays are always empty in results/.
    checkpoints: list[int] = field(default_factory=list)
    ckpt_states: int = 64


def _systematic_1d(W: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Systematic resampling of M theta-particles with weights W (one uniform draw)."""
    M = W.shape[0]
    cdf = torch.cumsum(W, 0)
    cdf[-1] = 1.0
    start_offset = torch.rand(1, generator=generator, device=W.device, dtype=W.dtype)
    positions = (start_offset + torch.arange(M, device=W.device, dtype=W.dtype)) / M
    return torch.searchsorted(cdf, positions).clamp_max(M - 1)


def _take(filter_bank: Bank, resample_index: torch.Tensor) -> Bank:
    """Return the bank with its rows (theta-particles) reordered by `resample_index`."""
    return Bank(
        V=filter_bank.V[resample_index],
        log_weights=filter_bank.log_weights[resample_index],
        log_evidence=filter_bank.log_evidence[resample_index],
    )


def _select(accepted: torch.Tensor, candidate: Bank, current: Bank) -> Bank:
    """Row-wise choice: take `candidate` where `accepted` is True, else `current`."""
    mask = accepted[:, None]
    return Bank(
        V=torch.where(mask, candidate.V, current.V),
        log_weights=torch.where(mask, candidate.log_weights, current.log_weights),
        log_evidence=torch.where(accepted, candidate.log_evidence, current.log_evidence),
    )


def _rerun(
    y_hist: torch.Tensor,
    eta: torch.Tensor,
    model: str,
    N: int,
    generator: torch.Generator,
    chunk: int,
) -> Bank:
    """Run fresh N-particle filters over `y_hist` for every row of `eta`.

    Rows are processed in chunks of `chunk` to bound memory.
    """
    chunks = []
    for start in range(0, eta.shape[0], chunk):
        params = to_params(eta[start : start + chunk], model)
        chunks.append(run_pf(y_hist, params, N, generator))
    return Bank(
        V=torch.cat([piece.V for piece in chunks]),
        log_weights=torch.cat([piece.log_weights for piece in chunks]),
        log_evidence=torch.cat([piece.log_evidence for piece in chunks]),
    )


def run_smc2(
    y_np: np.ndarray, settings: Settings, device: str = "cpu", log: Callable[[str], None] = print
) -> dict[str, np.ndarray | float | str]:
    """Run SMC^2 over a whole return series.

    Parameters
    ==========
    y_np : np.ndarray
        Shape (T,). Daily percent log returns.
    settings : Settings
        Run tuning.
    device : str
        Torch device, e.g. `"cpu"` or `"cuda"`.
    log : callable
        Receives one progress line each time the resampling step runs.

    Returns
    =======
    dict
        Per-day arrays (`logev_inc`, `ess`, `spotvar`, `spotsqrt`, `jumpprob`,
        `acc`, `N`, `wall`, `resampled`, `theta_mean`, `theta_sd`), cumulative
        `logev`, final particles `final_nat` and `final_W`, `particle_steps`, and
        `walltime`. Checkpoint arrays `ckpt_<t>_nat`, `ckpt_<t>_W`, `ckpt_<t>_V`
        are added for each day in `st.checkpoints`.
    """
    dtype = torch.float64
    torch_device = torch.device(device)
    generator = torch.Generator(device=torch_device)
    generator.manual_seed(settings.seed)
    torch.manual_seed(settings.seed)
    y = torch.as_tensor(np.array(y_np, dtype=np.float64), dtype=dtype, device=torch_device)
    T = y.shape[0]
    dim = DIM[settings.model]
    M, N = settings.M, settings.N
    scale = settings.rw_scale if settings.rw_scale > 0 else 2.38 / math.sqrt(dim)

    def chunk_for(n_particles: int) -> int:  # keep M_chunk * N <= ~4e6 particles per pass
        return max(1, min(M, int(4e6 // n_particles)))

    eta = sample_prior(M, settings.model, generator, torch_device, dtype)
    log_prior_values = log_prior(eta, settings.model)
    filter_bank = init_bank(to_params(eta, settings.model), N, generator)
    log_weights = torch.full((M,), -math.log(M), device=torch_device, dtype=dtype)

    daily_records: dict[str, np.ndarray] = {
        k: np.full(T, np.nan)
        for k in ["logev_inc", "ess", "spotvar", "spotsqrt", "jumpprob", "acc", "N", "wall"]
    }
    daily_records["theta_mean"] = np.full((T, 10), np.nan)
    daily_records["theta_sd"] = np.full((T, 10), np.nan)
    daily_records["resampled"] = np.zeros(T, dtype=bool)
    checkpoint: dict[str, np.ndarray] = {}
    particle_steps = 0.0
    start_time = time.time()

    for t in range(T):
        params = to_params(eta, settings.model)
        filter_bank, log_predictive_density, jump_prob, Vmean = pf_step(
            filter_bank, params.col(), float(y[t]), generator, settings.ess_frac
        )
        particle_steps += M * N
        log_predictive_density = torch.nan_to_num(log_predictive_density, nan=-torch.inf)
        daily_records["logev_inc"][t] = float(
            torch.logsumexp(log_weights + log_predictive_density, 0)
        )
        log_weights = log_weights + log_predictive_density
        log_weights = log_weights - torch.logsumexp(log_weights, 0)
        W = torch.exp(log_weights)
        parameters_in_natural_units = params.stack()
        mean = W @ parameters_in_natural_units
        daily_records["theta_mean"][t] = mean.cpu().numpy()
        daily_records["theta_sd"][t] = (
            torch.sqrt(torch.clamp(W @ (parameters_in_natural_units - mean) ** 2, min=0))
            .cpu()
            .numpy()
        )
        daily_records["spotvar"][t] = float(W @ Vmean)
        # E[sqrt(V)] over theta and state particles; no RNG use.
        daily_records["spotsqrt"][t] = float(
            W @ (torch.exp(filter_bank.log_weights) * torch.sqrt(filter_bank.V)).sum(1)
        )
        daily_records["jumpprob"][t] = float(W @ jump_prob)
        ess = float(1.0 / (W * W).sum())
        daily_records["ess"][t] = ess
        daily_records["N"][t] = N

        if ess < settings.ess_frac * M and t + 1 < T:
            daily_records["resampled"][t] = True
            resample_index = _systematic_1d(W, generator)
            eta, log_prior_values, filter_bank = (
                eta[resample_index],
                log_prior_values[resample_index],
                _take(filter_bank, resample_index),
            )
            log_weights = torch.full((M,), -math.log(M), device=torch_device, dtype=dtype)
            y_hist = y[: t + 1]
            acceptance_rates = []
            for _ in range(settings.n_moves):
                eta_cov = torch.cov(eta.T).reshape(dim, dim) + 1e-10 * torch.eye(
                    dim, device=torch_device, dtype=dtype
                )
                cholesky_factor = torch.linalg.cholesky(eta_cov)
                proposal = (
                    eta
                    + scale
                    * torch.randn(M, dim, generator=generator, device=torch_device, dtype=dtype)
                    @ cholesky_factor.T
                )
                log_prior_proposal = log_prior(proposal, settings.model)
                prior_is_finite = torch.isfinite(log_prior_proposal)
                proposal = torch.where(
                    prior_is_finite[:, None], proposal, eta
                )  # rejected anyway; avoid NaN filters
                nb = _rerun(y_hist, proposal, settings.model, N, generator, chunk_for(N))
                particle_steps += M * N * (t + 1)
                log_accept_ratio = (
                    log_prior_proposal
                    - log_prior_values
                    + nb.log_evidence
                    - filter_bank.log_evidence
                )
                log_accept_ratio = torch.where(
                    prior_is_finite & torch.isfinite(nb.log_evidence),
                    log_accept_ratio,
                    torch.full_like(log_accept_ratio, -torch.inf),
                )
                accepted = (
                    torch.log(torch.rand(M, generator=generator, device=torch_device, dtype=dtype))
                    < log_accept_ratio
                )
                eta = torch.where(accepted[:, None], proposal, eta)
                log_prior_values = torch.where(accepted, log_prior_proposal, log_prior_values)
                filter_bank = _select(accepted, nb, filter_bank)
                acceptance_rates.append(float(accepted.double().mean()))
            daily_records["acc"][t] = float(np.mean(acceptance_rates))
            if daily_records["acc"][t] < settings.acc_low and settings.n_max > N:
                N_doubled = min(2 * N, settings.n_max)
                nb = _rerun(y_hist, eta, settings.model, N_doubled, generator, chunk_for(N_doubled))
                particle_steps += M * N_doubled * (t + 1)
                log_weights = nb.log_evidence - filter_bank.log_evidence
                log_weights = torch.nan_to_num(log_weights, nan=-torch.inf)
                log_weights = log_weights - torch.logsumexp(log_weights, 0)
                filter_bank, N = nb, N_doubled  # pyright: ignore[reportConstantRedefinition]
                log(f"  t={t} N -> {N}")
            mean_str = np.array2string(
                daily_records["theta_mean"][t][:dim], precision=4, suppress_small=True
            )
            log(
                f"t={t:5d} ess={ess:7.1f} acc={daily_records['acc'][t]:.2f} N={N} "
                + f"logev={np.nansum(daily_records['logev_inc'][: t + 1]):.2f} "
                + f"wall={time.time() - start_time:.0f}s mean={mean_str}"
            )

        if t in settings.checkpoints:
            theta_weights = torch.exp(log_weights)
            checkpoint[f"ckpt_{t}_nat"] = to_params(eta, settings.model).stack().cpu().numpy()
            checkpoint[f"ckpt_{t}_W"] = theta_weights.cpu().numpy()
            # K draws of V_t per theta-particle, on a separate RNG so the main stream is untouched.
            checkpoint_generator = torch.Generator(device=torch_device).manual_seed(10_000 + t)
            n_draws = min(settings.ckpt_states, N)
            draw_index = torch.multinomial(
                torch.exp(filter_bank.log_weights),
                n_draws,
                replacement=True,
                generator=checkpoint_generator,
            )
            checkpoint[f"ckpt_{t}_V"] = (
                torch.gather(filter_bank.V, 1, draw_index).float().cpu().numpy()
            )
        daily_records["wall"][t] = time.time() - start_time

    result: dict[str, np.ndarray | float | str] = dict(daily_records)
    result["logev"] = np.cumsum(daily_records["logev_inc"])
    result["final_nat"] = to_params(eta, settings.model).stack().cpu().numpy()
    result["final_W"] = torch.exp(log_weights).cpu().numpy()
    result["particle_steps"] = particle_steps
    result["walltime"] = time.time() - start_time
    result.update(checkpoint)
    return result


# ---------------------------------------------------------------------------
# Data, EJP reference values and command-line entry points
# ---------------------------------------------------------------------------

# EJP (2003) Table III, S&P 500 1980-1999 posterior means (natural units, order NAMES).
EJP_TABLE3: dict[str, dict[str, float]] = {
    "svj": dict(
        m=0.0496,
        kappa=0.0128,
        theta=0.8136,
        sigma_v=0.0954,
        rho=-0.4668,
        lam=0.0060,
        mu_y=-2.5862,
        sigma_y=4.0720,
    ),
    "svcj": dict(
        m=0.0554,
        kappa=0.0260,
        theta=0.5376,
        sigma_v=0.0790,
        rho=-0.4838,
        lam=0.0066,
        mu_y=-1.7533,
        sigma_y=2.8864,
        mu_v=1.4832,
        rho_J=-0.6008,
    ),
}

# EJP (2003) Table VIII simulation truth for SVCJ.
SIM_TRUTH: dict[str, float] = dict(
    m=0.05,
    kappa=0.03,
    theta=0.5,
    sigma_v=0.10,
    rho=-0.5,
    lam=0.008,
    mu_y=-2.0,
    sigma_y=3.5,
    mu_v=1.0,
    rho_J=-0.4,
)

# Real-data windows: name -> (first, last) calendar date.
EJP_WINDOWS: dict[str, tuple[str, str]] = {
    "sp80": (APPENDIX_START, EJP_END),  # EJP's 1980-1999 sample
    "sp00": (MAIN_START, "2020-12-31"),  # warm-up 2000-2019, then the COVID year
    "sp15": ("2015-01-01", "2020-12-31"),  # warm-up 2015-2019, then the COVID year
    "sp20": ("2020-01-01", "2020-12-31"),  # COVID year only (cold start from the prior)
}


def load_data(name: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return returns, date labels and any extra arrays for a named dataset.

    Parameters
    ==========
    name : str
        A key of `EJP_WINDOWS`, or `"simK"` for a simulated SVCJ path with seed K.

    Returns
    =======
    y : np.ndarray
        Shape (T,). Daily percent log returns.
    dates : np.ndarray
        Shape (T,) of 'YYYY-MM-DD' strings (indices for simulated data).
    extra : dict
        Empty for real data; `V_true` and `J_true` for simulated data.
    """
    if name.startswith("sim"):
        seed = int(name[3:])
        y, V, jump_indicator = simulate(SIM_TRUTH, T=4000, substeps=20, seed=1000 + seed)
        return y, np.arange(y.size).astype(str), {"V_true": V, "J_true": jump_indicator}
    if name not in EJP_WINDOWS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(EJP_WINDOWS)} or simK")
    start, end = EJP_WINDOWS[name]
    series = load_returns(start, end)
    return (
        series.to_numpy(dtype=np.float64),
        pd.DatetimeIndex(series.index).strftime("%Y-%m-%d").to_numpy().astype(str),
        {},
    )


def run_pf_test(
    model: str, data: str, R: int, seed: int, output_path: str, device: str
) -> dict[int, tuple[float, float, float]]:
    """Sizing check: R independent filters at the EJP Table III estimates, for several N.

    Parameters
    ==========
    model, data : str
        Model name and dataset name, as in `load_data`.
    R : int
        Independent filters per N.
    seed : int
        Torch seed.
    output_path : str
        JSON file to write `{N: (mean, sd, seconds)}` to.
    device : str
        Torch device.

    Returns
    =======
    dict
        Maps N to (mean, sd of the log-likelihood estimates, wall seconds).
    """
    y, _, _ = load_data(data)
    torch_device = torch.device(device)
    generator = torch.Generator(device=torch_device)
    generator.manual_seed(seed)
    torch.manual_seed(seed)
    natural_params = SIM_TRUTH if data.startswith("sim") else EJP_TABLE3[model]
    natural_vector = np.array([[natural_params.get(k, 0.5) for k in NAMES]])
    eta = torch.as_tensor(
        from_natural(natural_vector, model), dtype=torch.float64, device=torch_device
    ).repeat(R, 1)
    results: dict[int, tuple[float, float, float]] = {}
    for N in [100, 200, 400, 800, 1600]:
        start_time = time.time()
        filter_bank = run_pf(
            torch.as_tensor(y, dtype=torch.float64, device=torch_device),
            to_params(eta, model),
            N,
            generator,
        )
        log_evidence = filter_bank.log_evidence.cpu().numpy()
        results[N] = (
            float(log_evidence.mean()),
            float(log_evidence.std()),
            time.time() - start_time,
        )
        print(
            (
                f"N={N:5d} loglik mean {log_evidence.mean():.2f} sd {log_evidence.std():.3f} "
                + f"({time.time() - start_time:.1f}s for {R} filters)"
            ),
            flush=True,
        )
    with open(output_path, "w") as output_file:
        json.dump(results, output_file, indent=1)
    return results


def run_smc2_cli(args: argparse.Namespace) -> None:
    """Run one SMC^2 job from parsed arguments and save it as `.npz`."""
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    y, dates, extra = load_data(args.data)
    if args.T:
        y, dates = y[: args.T], dates[: args.T]
    print(f"data={args.data} T={y.size} model={args.model} device={device}", flush=True)
    settings = Settings(
        model=args.model, M=args.M, N=args.N, n_max=args.n_max, n_moves=args.n_moves, seed=args.seed
    )
    result = run_smc2(y, settings, device=device, log=lambda s: print(s, flush=True))
    result.update(extra)
    result["y"] = y
    result["dates"] = dates
    result["settings"] = json.dumps(vars(args))
    result["checkpoints"] = np.array(settings.checkpoints)
    # numpy types **kwds against its allow_pickle keyword; the keys here are data names only
    np.savez_compressed(args.out, **{k: np.asarray(v) for k, v in result.items()})  # pyright: ignore[reportArgumentType]
    print(
        (
            f"done: walltime {result['walltime']:.0f}s, particle-steps "
            + f"{result['particle_steps']:.3g}, log evidence {np.asarray(result['logev'])[-1]:.2f}"
        ),
        flush=True,
    )


def main() -> None:
    """Parse the subcommand and run it."""
    parser = argparse.ArgumentParser(
        description="SVJ / SVCJ inference: SMC^2 and particle-filter sizing."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    smc2_parser = subparsers.add_parser("smc2", help="one SMC^2 run")
    smc2_parser.add_argument("--model", default="svcj", choices=list(DIM))
    smc2_parser.add_argument("--data", default="sp80", help=f"{list(EJP_WINDOWS)} or simK")
    smc2_parser.add_argument("--seed", type=int, default=0)
    smc2_parser.add_argument("--M", type=int, default=1000)
    smc2_parser.add_argument("--N", type=int, default=200)
    smc2_parser.add_argument("--n-max", type=int, default=6400)
    smc2_parser.add_argument("--n-moves", type=int, default=3)
    smc2_parser.add_argument("--T", type=int, default=0, help="truncate the data (testing)")
    smc2_parser.add_argument("--device", default=None)
    smc2_parser.add_argument("--out", required=True)

    pf_parser = subparsers.add_parser("pf-test", help="particle-filter sizing at EJP Table III")
    pf_parser.add_argument("--model", default="svcj", choices=list(DIM))
    pf_parser.add_argument("--data", default="sp80", help=f"{list(EJP_WINDOWS)} or simK")
    pf_parser.add_argument("--seed", type=int, default=0)
    pf_parser.add_argument("--R", type=int, default=200, help="independent filters per N")
    pf_parser.add_argument("--device", default=None)
    pf_parser.add_argument("--out", required=True, help="JSON output")

    args = parser.parse_args()
    if args.command == "smc2":
        run_smc2_cli(args)
    else:
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        run_pf_test(args.model, args.data, args.R, args.seed, args.out, device)


if __name__ == "__main__":
    main()
