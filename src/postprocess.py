"""Figures for the deck, computed from the saved `.npz` results only.

Inputs (all in `results/`)
==========================
`sp00_svcj_s0..19.npz`, `sp00_svj_s0..19.npz`
    SMC^2 runs on 2000-01-03..2020-12-31 (from `svcj.py smc2`).
`sp80_svcj_s0..2.npz`
    SMC^2 runs on 1980-01-02..1999-12-31 (appendix comparison with EJP).
`sv_grid_sp00.npz`
    Log-SV theta-grid filter (from `sv.py grid`). `logev_inc_pct` is in percent units.
`sv_fixed_2020.npz`
    Fixed-theta log-SV: bootstrap SIS (`sis`, 20 seeds) and exact grid (`grid`).
    From `sv.py fixed`.

Outputs
=======
`figures/c6_nlps_2000.{pdf,png}` and `figures/c7_nlps_2020.{pdf,png}`.
The numbers on the slides are typed into `presentation.typ` by hand from the runs.

Conventions
===========
NLPS is the negative log predictive score: minus the sum of one-step log predictive densities.
Lower is better. The COVID window is 15 Feb to 30 Apr 2020; "2020" is 2020-01-01..2020-12-31.

Usage
=====
    uv run python src/postprocess.py
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEEDS = range(20)
ROLL = 63  # trading days in the rolling mean
COVID = ("2020-02-15", "2020-04-30")


@dataclass(frozen=True)
class SMC2Run:
    """Daily one-step log predictive densities and dates from one saved SMC^2 run."""

    dates: pd.DatetimeIndex
    logev_inc: pd.Series


def load_smc2(name: str) -> SMC2Run:
    """Read one SMC^2 run: daily log predictive densities."""
    r = np.load(RESULTS / f"{name}.npz", allow_pickle=True)
    dates = pd.DatetimeIndex(pd.to_datetime(r["dates"]))
    return SMC2Run(dates=dates, logev_inc=pd.Series(r["logev_inc"], index=dates))


def nlps_daily(model: str) -> np.ndarray:
    """(seeds, T) daily NLPS terms of SMC^2 runs, percent units."""
    return -np.stack([load_smc2(f"sp00_{model}_s{s}").logev_inc.to_numpy() for s in SEEDS])


def cumulative_diff(
    a: np.ndarray, base: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error of the cumulative difference a - base over days in `mask`.

    The cumulative sum restarts at the first day of the mask.
    """
    ca = np.cumsum(a[:, mask], axis=1)
    cb = np.cumsum(base[:, mask], axis=1)
    se2 = cb.var(axis=0, ddof=1) / cb.shape[0]
    if ca.shape[0] > 1:
        se2 = se2 + ca.var(axis=0, ddof=1) / ca.shape[0]
    return ca.mean(axis=0) - cb.mean(axis=0), np.sqrt(se2)


def nlps_figures() -> None:
    """Figures c6 (2000-2020) and c7 (2020): NLPS difference versus SVCJ, positive = SVCJ better."""
    d = load_smc2("sp00_svcj_s0").dates
    base = nlps_daily("svcj")
    g = np.load(RESULTS / "sv_grid_sp00.npz", allow_pickle=True)
    others = {
        "SVJ (return jumps)": (nlps_daily("svj"), "C4"),
        "log-SV grid": (-g["logev_inc_pct"][None, :], "C0"),
    }
    p2 = np.load(RESULTS / "sv_fixed_2020.npz", allow_pickle=True)
    pres2 = np.full((p2["sis"].shape[0], d.size), np.nan)
    pres2[:, d.year == 2020] = -p2["sis"]
    extra_2020 = {"fixed-theta log-SV (pres2)": (pres2, "C2")}
    roll = {
        name: pd.Series(a.mean(0) - base.mean(0), index=d).rolling(ROLL).mean()
        for name, (a, _) in others.items()
    }

    def make(
        mask: np.ndarray,
        title: str,
        out: str,
        monthly: bool,
        extra: dict[str, tuple[np.ndarray, str]] | None = None,
    ) -> None:
        fig, (ax, bx) = plt.subplots(
            2, 1, figsize=(8.0, 5.0), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]}
        )
        dm = d[mask]
        for name, (a, c) in others.items():
            mean, se = cumulative_diff(a, base, mask)
            ax.plot(dm, mean, color=c, lw=1.0, label=name)
            ax.fill_between(dm, mean - 2 * se, mean + 2 * se, color=c, alpha=0.25, lw=0)
            bx.plot(dm, roll[name][mask], color=c, lw=1.0, label=name)
        for name, (a, c) in (
            extra or {}
        ).items():  # cumulative panel only, filter starts 2020-01-02
            mean, se = cumulative_diff(a, base, mask)
            ax.plot(dm, mean, color=c, lw=1.0, ls="--", label=name)
            ax.fill_between(dm, mean - 2 * se, mean + 2 * se, color=c, alpha=0.25, lw=0)
            in_2020 = d.year == 2020  # the filter starts 2020-01-02: 2020 days only
            r = pd.Series(a[:, in_2020].mean(0) - base[:, in_2020].mean(0), index=d[in_2020])
            r = r.rolling(ROLL, min_periods=21).mean()
            bx.plot(d[in_2020], r, color=c, lw=1.0, ls="--", label=name)
        for x in (ax, bx):
            x.axhline(0, color="k", lw=0.6)
            x.grid(alpha=0.3)
            x.axvspan(pd.Timestamp(COVID[0]), pd.Timestamp(COVID[1]), color="0.85", lw=0, zorder=0)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("cumulative NLPS\nmodel $-$ SVCJ")
        ax.legend(fontsize=8, loc="upper left", frameon=False)
        bx.set_title(
            f"{ROLL}-day rolling mean of the daily NLPS difference"
            + (" (pres2: from 21 days, all 2020 days until 63 exist)" if extra else ""),
            fontsize=9,
        )
        bx.set_ylabel("daily NLPS\nmodel $-$ SVCJ")
        if monthly:
            bx.xaxis.set_major_locator(mdates.MonthLocator())
            bx.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        else:
            bx.xaxis.set_major_locator(mdates.YearLocator(2))
            bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        bx.set_xlim(dm[0], dm[-1])
        fig.tight_layout()
        FIGURES.mkdir(exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(FIGURES / f"{out}.{ext}", dpi=200)
        plt.close(fig)

    make(
        np.ones(d.size, bool),
        "Cumulative NLPS difference vs. SVCJ, window from 2000-01-03 (positive = SVCJ better)",
        "c6_nlps_2000",
        monthly=False,
    )
    make(
        np.asarray(d.year == 2020),
        "Cumulative NLPS difference vs. SVCJ, window from 2020-01-02 (grey: COVID window)",
        "c7_nlps_2020",
        monthly=True,
        extra=extra_2020,
    )


def main() -> None:
    nlps_figures()
    print("wrote figures/c6_nlps_2000.{pdf,png}, figures/c7_nlps_2020.{pdf,png}")


if __name__ == "__main__":
    main()
