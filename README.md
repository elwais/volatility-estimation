# SVCJ and log-SV filters for S&P 500 returns

SMC² for SVJ and SVCJ (Eraker, Johannes & Polson 2003) on daily S&P 500 percent log returns.
Compared with a canonical log-SV grid filter and a fixed-θ particle filter. Metric: NLPS.

The slide deck (`presentation.typ`) is written in [Typst](https://typst.app) with the
[Touying](https://github.com/touying-typ/touying) package.

## Installation

Requires Python 3.13 or newer.

I recommend using [`uv`](https://docs.astral.sh/uv/) for installation, but
`pip` will suffice.

### With uv (recommended)

```
uv sync --dev
```

Run commands as `uv run python ...`.

### With pip

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt
```

Run commands as `python ...`. `requirements.txt` pins the versions in `uv.lock`.
For GPU runs, install a CUDA build of `torch` from [pytorch.org](https://pytorch.org) first.

## Usage

Examples use `uv run python`. With pip, drop `uv run`.

### Produce the presentation

Uses the saved runs in `results/`. No model runs needed.

```
uv run python src/deck.py                 # figures, presentation.pdf
uv run python src/deck.py --pdf-only      # compile only; figures already built
```

Output: `figures/c6_*`, `figures/c7_*`, `presentation.pdf`.
The first compile downloads Typst packages, so it needs network access.

### Simulation and model runs

One SMC² run, saved as `.npz`:

```
uv run python src/svcj.py smc2 --model svcj --data sp00 --seed 0 ^
    --M 1000 --N 800 --n-max 6400 --n-moves 3 ^
    --out results/sp00_svcj_s0.npz
```

`^` is the Windows line continuation. Use `\` on macOS / Linux, or put the command on one line.

- `--model`: `svj` or `svcj`.
- `--data`: `sp80` (1980–1999), `sp00` (2000–2020), `sp15`, `sp20`, or `simK` (simulated SVCJ path, seed `K`).
- `--N` defaults to 200. Saved runs use 800, so pass it explicitly.
- `--device` defaults to CUDA if available, else CPU.
- CPU smoke test: `--M 60 --N 100 --T 400 --device cpu`.

Particle-filter check on a simulated SVCJ path (`sim0`, parameters `SIM_TRUTH` in `svcj.py`):

```
uv run python src/svcj.py pf-test --model svcj --data sim0 --R 20 --out pft.json
```

Log-SV filters and grid timings:

```
uv run python src/sv.py grid     # log-SV theta grid, 2000–2020 -> results/sv_grid_sp00.npz (~2 min)
uv run python src/sv.py fixed    # log-SV fixed theta, 2020 -> results/sv_fixed_2020.npz (~1 min)
uv run python src/grid_cost.py   # grid-cost timings, printed (~20 s)
```

Full SMC² set: SVJ and SVCJ, `sp00` seeds 0–19; `sp80` SVCJ seeds 0–2. Full size
(M=1000, N=800, n_max=6400) needs a CUDA GPU and many hours. Each run is one `smc2` command
above with the matching `--model`, `--data`, `--seed` and `--out`.

Loop on macOS / Linux:

```
for m in svj svcj; do for s in $(seq 0 19); do
  uv run python src/svcj.py smc2 --model $m --data sp00 --seed $s \
      --M 1000 --N 800 --n-max 6400 --n-moves 3 --out results/sp00_${m}_s$s.npz
done; done
```

Loop on Windows (PowerShell):

```
foreach ($m in "svj", "svcj") { foreach ($s in 0..19) {
  uv run python src/svcj.py smc2 --model $m --data sp00 --seed $s `
      --M 1000 --N 800 --n-max 6400 --n-moves 3 --out "results/sp00_$($m)_s$s.npz"
} }
```

Refetch the data (needs network; overwrites `data/gspc.csv`):

```
uv run python src/data.py fetch
```

## Project structure

```
presfinal/
├── presentation.typ      slide deck source
├── bib.yml               bibliography
├── requirements.txt      pinned dependencies for pip
├── pyproject.toml        dependencies, ruff and basedpyright config
├── uv.lock               locked versions for uv
├── src/
│   ├── data.py           S&P 500 loader; fetch()
│   ├── svcj.py           SVJ and SVCJ: particle filter, SMC², simulation, pf-test
│   ├── sv.py             canonical log-SV: fixed theta and theta grid
│   ├── grid_cost.py      1-D grid cost timings
│   ├── postprocess.py    results/ -> figures/
│   ├── appendix_ejp.py   SVCJ posteriors vs EJP Table III
│   └── deck.py           postprocess, then compile presentation.typ
├── data/gspc.csv         daily S&P 500 close and returns, 1979–2026
├── results/              saved .npz runs (~44 MB)
├── figures/              c6 (2000–2020), c7 (COVID) as PDF and PNG
```

`results/` names:

| Pattern | Contents |
| --- | --- |
| `sp00_svcj_s{0..19}.npz`, `sp00_svj_s{0..19}.npz` | SMC² runs, 2000–2020 |
| `sp80_svcj_s{0..2}.npz` | SMC² runs, 1980–1999 (appendix) |
| `sv_grid_sp00.npz` | log-SV theta grid, 2000–2020 |
| `sv_fixed_2020.npz` | log-SV fixed theta, 2020 |

SMC² `.npz` files hold daily `logev_inc` (log predictive density) and `dates`.
`sv_grid_sp00.npz` stores the same quantity as `logev_inc_pct` (percent units).
`postprocess.py` reads only `results/`; it does not run models.
