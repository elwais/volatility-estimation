"""Appendix: SVCJ posterior means against EJP (2003) Table III.

Reads the saved SMC^2 runs in `results/` and prints the Markdown table. It is the table on the
deck's last appendix slide ("SVCJ priors and posteriors vs. EJP").

Columns
=======
EJP 1980-1999
    Table III posterior mean and sd (Eraker, Johannes & Polson 2003), MCMC on the same sample.
Ours 1980-1999
    SVCJ SMC^2, 3 seeds (`sp80_svcj_s0..2`), posterior at 1999-12-31.
Ours 2000-2020
    SVCJ SMC^2, 20 seeds (`sp00_svcj_s0..19`), posterior at 2020-12-31.

Our cells are the mean of the posterior means across seeds, with the seed-averaged posterior sd in
parentheses. Caveat: the 2000-2020 column uses a different sample from EJP's, so the EJP comparison
is about the sample period as much as the estimator.

Usage
=====
    uv run python src/appendix_ejp.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import ROOT
from svcj import EJP_TABLE3, NAMES

RESULTS = ROOT / "results"

END_1980_1999 = "1999-12-31"
END_2000_2020 = "2020-12-31"

# EJP (2003) Table III, SVCJ posterior sd, in NAMES order. Means are read from svcj.EJP_TABLE3.
EJP_SD = {
    "m": 0.011,
    "kappa": 0.004,
    "theta": 0.05,
    "sigma_v": 0.007,
    "rho": 0.06,
    "lam": 0.0020,
    "mu_y": 1.56,
    "sigma_y": 0.57,
    "mu_v": 0.34,
    "rho_J": 0.99,
}

# Deck row order: (label, prior, NAMES key). Labels match the slide's notation.
ROWS = [
    ("mu", "N(0, 25)", "m"),
    ("kappa", "N+(0, 1)", "kappa"),
    ("xbar", "kappa xbar ~ N+(0, 1)", "theta"),
    ("sigma_x", "sigma_x^2 ~ IG(2.5, 0.1)", "sigma_v"),
    ("rho", "U(-1, 1)", "rho"),
    ("lambda", "Beta(2, 40)", "lam"),
    ("m_x", "Gamma(20, 10)", "mu_v"),
    ("m_y", "N(0, 100)", "mu_y"),
    ("sigma_y", "sigma_y^2 ~ IG(5, 20)", "sigma_y"),
    ("rho_J", "N(0, 4)", "rho_J"),
]


def posterior_at(prefix: str, seeds: range, end: str) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and sd for each seed at the given date.

    Parameters
    ==========
    prefix : str
        Result file prefix, e.g. `sp00_svcj`; seed `s` is appended as `_s{s}`.
    seeds : range
        Seeds to read.
    end : str
        Date of the posterior to read, `YYYY-MM-DD`. Must be a trading day in the run.

    Returns
    =======
    means, sds : np.ndarray
        Shape (len(seeds), len(NAMES)), natural units in `NAMES` order.
    """
    means, sds = [], []
    for s in seeds:
        r = np.load(RESULTS / f"{prefix}_s{s}.npz", allow_pickle=True)
        dates = pd.DatetimeIndex(pd.to_datetime(r["dates"]))
        date_values = dates.to_numpy()
        target = np.datetime64(end)
        i = int(np.searchsorted(date_values, target))
        if date_values[i] != target:
            raise ValueError(f"{prefix}_s{s}: {end} is not a date in the run")
        means.append(r["theta_mean"][i])
        sds.append(r["theta_sd"][i])
    return np.array(means), np.array(sds)


def build_table() -> str:
    """Markdown table for the appendix.

    Returns
    =======
    str
        Markdown table: posterior mean (mean posterior sd) for each parameter.
    """
    m80, s80 = posterior_at("sp80_svcj", range(3), END_1980_1999)
    m00, s00 = posterior_at("sp00_svcj", range(20), END_2000_2020)

    lines = []
    for label, prior, key in ROWS:
        j = NAMES.index(key)
        ejp = (EJP_TABLE3["svcj"][key], EJP_SD[key])
        ours80 = (float(m80[:, j].mean()), float(s80[:, j].mean()))
        ours00 = (float(m00[:, j].mean()), float(s00[:, j].mean()))
        lines.append(
            f"| {label} | {prior} | {ejp[0]:.4g} ({ejp[1]:.3g}) | {ours80[0]:.4g} "
            + f"({ours80[1]:.3g}) | {ours00[0]:.4g} ({ours00[1]:.3g}) |"
        )
    head = (
        "| Param. | Prior | EJP 1980-1999 (Table III) | Ours 1980-1999 | Ours 2000-2020 |\n"
        "| --- | --- | ---: | ---: | ---: |"
    )
    return head + "\n" + "\n".join(lines) + "\n"


def main() -> None:
    print(build_table())


if __name__ == "__main__":
    main()
