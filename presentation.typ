// ======================================================================
// ======================================================================
// presentation.typ: Sequential Monte Carlo for Volatility, with an SMC^2 Extension
//   ECE 693B (Monte Carlo Methods) · Project
//
// Theme: Touying with metropolis. Palette and fonts defined below.
//
// Notation (shared by every slide):
//   t = 1, ..., T          trading day; T = 253 returns in 2020
//   x_t, y_t               latent log-variance, observed log-return
//   theta = (mu, phi, sigma_w)   SV parameters
//   i = 1, ..., N          state particle index (superscript (i)); N = 800
//   m = 1, ..., M          parameter particle index; M = 1000
//   N_"eff"                effective sample size, 1 / sum_i overline(w)^2
//
//   compile:          uv run python src/deck.py
//                     (or: typst compile --root . presentation.typ presentation.pdf)
// ======================================================================

// ------------------------------- palette ------------------------------

#let NAVY = rgb("#082366") // titles, headings, labels
#let RULE = rgb("#D2E0F8") // hairlines
#let SOFT-BG = rgb("#ECF4FD") // soft box fill
// #let PAGE-BG = rgb("#FBFCFD") // page background
#let PAGE-BG = white // page background
#let TEXT = rgb("#222222") // body copy
#let MUTED = rgb("#595959") // secondary copy
#let HIGHLIGHT = rgb("#096EF4") // emphasised words
#let DOT = rgb("#1A73E8") // list markers

// Aliases used by the slides below.
#let INK = NAVY
#let ACCENT = HIGHLIGHT
#let HAIRLINE = RULE
#let ACCENT-SOFT = SOFT-BG
#let ACCENT-DARK = NAVY

// ------------------------------ primitives ----------------------------

// Used to force a following inline equation to center relative to the whole
// slide rather than to its list item (reference-deck idiom).
#let phantom = h(1fr)

#let hrulefill = line(length: 100%, stroke: 0.6pt + RULE)

// Compact italic aside.
#let kicker(it) = text(style: "italic", fill: MUTED, it)

// Small muted caveat or provenance line.
#let note(it) = text(size: 0.82em, fill: MUTED, it)

// ------------------------------- blocks -------------------------------

// Circled number + title + body, for the steps of the proof.
#let step(n, title, body) = grid(
  columns: (1.5em, 1fr),
  column-gutter: 0.55em,
  align: (left + top, left + top),
  box(
    radius: 50%,
    fill: HIGHLIGHT,
    inset: (x: 0.28em, y: 0.06em),
    text(fill: white, weight: "bold", str(n)),
  ),
  [
    #text(weight: "bold", fill: NAVY, title)
    #v(1.5pt)
    #body
  ],
)

// Soft box with a navy left rule. The sibling deck uses the same treatment
// for its one interpretive point per slide.
#let takeaway(it) = box(
  width: 100%,
  fill: SOFT-BG,
  stroke: (left: 3pt + NAVY),
  inset: (x: 12pt, y: 8pt),
  radius: 2pt,
  text(fill: TEXT, it),
)

// The same treatment, labelled, for the claim the proof has to establish.
#let claimbox(it) = box(
  width: 100%,
  fill: SOFT-BG,
  stroke: (left: 3pt + NAVY),
  inset: (x: 12pt, y: 8pt),
  radius: 2pt,
  [
    #text(weight: "bold", fill: NAVY, "Claim.")
    #h(0.4em)
    #it
  ],
)

// Pseudocode-like algorithm blocks
#import "@preview/algorythmst:0.1.0": *

// Syntax sugar for citing
#import "@preview/citesugar:0.2.0": *
#show cite: citesugar

#import "@preview/touying:0.7.3": *
#import themes.metropolis: *

#let smc = [SMC²]

#show: metropolis-theme.with(
  config-info(
    title: text(
      fill: NAVY,
      [Financial Volatility Estimation, Revisted with #smc],
    ),
    subtitle: text(
      fill: MUTED,
      [Unlocking Usage of Jump Models with Unknown Parameters],
    ),
    author: [Elwais Golbuu],
    date: [December 7, 2026],
    institution: [ECE 693B: Monte Carlo Methods],
  ),
  config-colors(
    primary: NAVY,
    primary-light: RULE,
    secondary: NAVY,
    neutral-lightest: PAGE-BG,
    neutral-dark: MUTED,
    neutral-darkest: TEXT,
  ),
  config-methods(alert: (self: none, body) => text(fill: HIGHLIGHT, body)),
)

#let FONT-SIZE = 17pt

#set text(font: "Inter", size: FONT-SIZE)
#show math.equation: set text(font: "STIX Two Math", size: FONT-SIZE)
#show raw: set text(font: "Iosevka NF", size: FONT-SIZE - 4pt)

#set list(marker: text(fill: DOT, $bullet$))
#set par(leading: 0.58em)

#title-slide()

#set text(font: "Inter", size: FONT-SIZE - 3pt)
#show math.equation: set text(font: "STIX Two Math", size: FONT-SIZE - 3pt)
#outline(depth: 1, indent: 1em)
#set text(font: "Inter", size: FONT-SIZE)
#show math.equation: set text(font: "STIX Two Math", size: FONT-SIZE)

//////////////////////// SLIDE DECK MARKUP STARTS HERE /////////////////////////

= Volatility and the Stochastic Volatility (SV) Model

== Volatility is the market speed

#show quote.where(block: true): it => {
  // Reconstruct the block quote block
  block(width: 100%, inset: (left: 1.5em), stroke: (left: 2pt + gray))[
    // Render the main quote body
    #it.body

    // Check if an attribution exists and style it
    #if it.attribution != none {
      align(end)[
        #v(0.5em) // Add some vertical space
        #text(style: "italic", size: 0.9em)[--- #it.attribution]
      ]
    }
  ]
}

- Volatility: how fast the market price fluctuates
  - Or how much the price fluctuates for a fixed time interval

- Option: "pay now, obtain gains later"
  - "Call": pay for your right to buy something later (possibly below market rate)
  - "Put": pay to obligate entity to buy something from you later (possibly above market rate)

- Options garner additional savings/loss with large volatility

#takeaway[When buying/selling options, volatility helps you determine how
  worthwhile/risky an option is.]

== SV model is AR(1) and affects return values

- The "canonical" model @L3MREPRP for discrete $t$:
  $
    X_t & = mu + phi (X_(t-1) - mu) + sigma_w W_t, & quad W_t ~ cal(N)(0, 1) \
    Y_t & = exp(X_t \/ 2) V_t,                     &      quad V_t ~ 𝒩(0, 1) \
  $
  with $μ, φ, σ_w$ as parameters and $x_1$ drawn from $𝒩(μ, σ_w^2 \/ (1 - φ^2))$

- Posterior updates recursively
  $
    p(x_t | y_(1:t)) ∝ p(y_t | x_t) ∫ p(x_t | x_(t-1)) p(x_(t-1) | y_(1:t-1)) dif x_(t-1)
  $
  with
  $
    p(x_t | x_(t-1)) & = 𝒩(x_t; μ + φ(x_(t-1)-μ), σ_w^2) \
        p(y_t | x_t) & = 𝒩(y_t; 0, exp(x_t))
  $
- Integral and normalizer have no closed form, but can be approximated
  - E.g. a grid filter

= Augmenting the SV Model with "Jumps"

== Standard SV model does not account for "jumps"

- @SMGPQARM[p:] found that fitting standard SV models to option prices in 1988-1993 (post-'87
  crash) required extreme parameters
  - Using a model that accounted for spikes in returns didn't have as extreme parameters

- @X5EXHWYZ[p:] found evidence that volatility also has that "jump"

- Both developed their own models, which are grid-filter usable for known params

== A general jump model

// Source: Eraker, Johannes & Polson (2003) @X5EXHWYZ.
//   - Eq. (2), p. 1276: the daily (Delta = 1 day) time-discretization used for estimation.
//     Their Y is the log *price*, so their left side Y_(t+1) - Y_t is our return Y_t below;
//     their V_(t Delta) drives the return over (t, t+1], hence V_(t-1) here.
//   - Eq. (1), p. 1272: the continuous-time model. Eqs. (1)-(2) are written once for all
//     models; SVCJ is picked out by the text just below Eq. (1): "The SVCJ model has
//     contemporaneous arrivals, N^y_t = N^v_t = N_t, and correlated jump sizes,
//     xi^v ~ exp(mu_v) and xi^y | xi^v ~ N(mu_y + rho_J xi^v, sigma_y^2)". SVJ (Bates 2000):
//     return jumps only (lambda_v = 0); SV (Heston 1993): no jumps.
//   - Jump times: Bernoulli with probability lambda Delta (text after Eq. (2), p. 1276).
// Symbol remap, EJP Eq. (2) -> this slide (code name in src/svcj.py in brackets):
//   EJP:   Y_(t+1) - Y_t = mu + sqrt(V_t) eps^y_(t+1) + xi^y_(t+1) J_(t+1)
//          V_(t+1)       = V_t + kappa (theta - V_t) + sigma_v sqrt(V_t) eps^v_(t+1) + xi^v_(t+1) J_(t+1)
//   Slide: Y_t = mu + sqrt(X_(t-1)) V_t + J_t B_t
//          X_t = X_(t-1) + kappa (xbar - X_(t-1)) + sigma_x sqrt(X_(t-1)) W_t + J_t A_t
//   Time:  EJP index t+1 -> slide index t (EJP Y_t is log price; slide Y_t is the return)
//   V_t (variance)           -> X_t
//   eps^v (variance noise)   -> W_t
//   eps^y (return noise)     -> V_t
//   xi^v (variance jump)     -> A_t
//   xi^y (return jump)       -> B_t
//   J (jump indicator)       -> J_t
//   mu (return drift)        -> mu        [m]
//   kappa (mean reversion)   -> kappa     [kappa]
//   theta (long-run var.)    -> xbar      [theta]
//   sigma_v (vol of var.)    -> sigma_x   [sigma_v]
//   rho (eps^y, eps^v corr.) -> rho       [rho]
//   lambda (jump prob./day)  -> lambda    [lam]
//   mu_v (mean of xi^v)      -> m_x       [mu_v]
//   mu_y (mean of xi^y)      -> m_y       [mu_y]
//   sigma_y (sd of xi^y)     -> sigma_y   [sigma_y]
//   rho_J (xi^y on xi^v)     -> rho_J     [rho_J]
//   Units: returns in percent per day, so X is daily variance in %^2.

- SVCJ model @X5EXHWYZ can be expressed as
  $
    X_t & = X_(t-1) + κ (macron(x) - X_(t-1)) + σ_x sqrt(X_(t-1)) thin W_t + J_t A_t \
    Y_t & = mu + sqrt(X_(t-1)) thin V_t + J_t B_t \
  $
  - Note that $X_t$ here is _not_ the log-variance
  - $W_t, V_t ~ 𝒩(0, 1)$ with correlation $rho$
  - $J_t ~ "Bernoulli"(λ)$ indicates the jump at day $t$
  - Jump sizes: $A_t ~ "Exp"("mean" m_x)$, $B_t | A_t ~ 𝒩(m_y + ρ_J A_t, σ_y^2)$
- SVJ sets $A_t = 0$

- 10 parameters: $μ$, $κ$, $macron(x)$, $σ_x$, $ρ$, $λ$, $m_x$, $m_y$, $σ_y$, $ρ_J$


= Addressing Unknown Parameters for the Jump Models

== A natural solution: the grid filter to approximate the posterior

- Recall: the prediction integral and normalizer are intractable
- Solution: take grid of different $x_(t)$ values ${x_t^((1)), ..., x_t^((M))}$ and evaluate numerator
  - Normalizing with sums of numerator approximates posterior

- Taking average of $x_t^((i))$ with weights $hat(p)(x_t^((i)) | y_(1:t))$ then gives the mean posterior estimate
- Roughly $𝒪(M^2)$

== The grid filter can work with unknown parameters---sort of

- The grid filter works for unknown parameters as well!
  - The grid includes the parameter space and computes the joint posterior

- Summing over $i$ gives $hat(p)(θ^((j)) | y_(1:t))$; estimate with MAP or posterior mean
- Roughly $𝒪(M^2 · N^d)$: *computationally expensive for large $d$*


== The grid filter is too darn slow for unknown SVCJ parameters

// Per-pass costs measured with src/grid_cost.py (1-D grid over V_t, 200 points,
// 16 quadrature nodes for the volatility jump; S&P 500 1980-1999, 5056 days, 1 CPU core).
// Canonical-SV row: per-pass time from src/grid_cost.py; the full 3375-point sweep (src/sv.py grid) took 131 s on 8 cores.

#{
  set figure(numbering: none)
  show math.equation: set text(size: FONT-SIZE - 3pt)
  figure(
    table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, center, center, right, right),
      stroke: none,
      inset: (x: 0.6em, y: 0.45em),
      table.hline(stroke: 1pt + NAVY),
      table.header(
        [*Model*], [*Params*], [*Grid points* ($15^d$)], [*Trajectory on a point*], [*Est. duration on 8 cores*]
      ),
      table.hline(stroke: 0.5pt + NAVY),
      [Canonical SV], [3], [$3.4 times 10^3$], [0.17 s], [1.2 minutes],
      [SVJ], [8], [$2.6 times 10^9$], [1.6 s], [17 years],
      [SVCJ], [10], [$5.8 times 10^11$], [13.5 s], [30,900 years],
      table.hline(stroke: 1pt + NAVY),
    ),
  )
}

$
  "Est. duration on 8 cores" = ("Trajectory on a point" · "Grid points") / (8 "cores")
$

== #smc not as slow for large $d$

- Recall the rough algorithm:
  1. Keep $M$ guesses (particles) for the parameters $θ$, each with its own state filter of $N$ particles
  2. Inner weights and outer weights form a joint posterior over state and parameters
- Roughly $𝒪(M · N)$ instead of $𝒪(M^2 · N^d)$, so the number of parameters costs much less

== #smc: algorithm

#pseudo(
  title: [Basic #smc, adapted from @O6PSKGWP[p:]],
  line-gap: 0.6em,
)[
  *Input*: prior $p(θ)$, data $y_(1:T)$, $M$ parameter particles, $N$ state particles per filter, step count $T$ \
  *Do*
  1. Draw $θ^((m)) ~ p(θ)$
  2. For $m ∈ {1, ..., M}$: set $w^((m)) = 1\/M$
  3. For $t ∈ {1, ..., T}$:
    1. For $m ∈ {1, ..., M}$:
      - Run one step of a particle filter for $x_t$ with $θ^((m))$ and $y_t$
      - *Store* $hat(p)(y_t | y_(1:t-1), θ^((m)))$ from its weights
    2. Update $w^((m)) <- w^((m)) · hat(p)(y_t | y_(1:t-1), θ^((m)))$
      #comment[\# Weighted set ${θ^((m)), w^((m))}$ approximates $p(θ | y_(1:t))$#h(1fr)]
    3. If $"ESS" < M\/2$:
      - Resample all $θ^((m))$
      - Rejuvenate all $θ^((m))$ with Metropolis step(s)
      - For $m ∈ {1, ..., M}$: run inner filters to current time $t$
  3. *Return*: weighted particles $θ^((m))$ approximating $p(θ | y_(1:T))$
]

= Experiments

== Setup

- *Data:* S&P 500 daily log returns from 2000--2020 (≈5284 trading days)
- *Models and implementations:*
  - Canonical SV with grid filter for unknown parameters
  - Canonical SV with $phi = 0.97$, $sigma_w = 0.10$, and $μ$ = log sample variance of all 2020 returns
  - SVCJ with #smc and parameter priors from @X5EXHWYZ[p:]
  - SVJ similar to SVCJ
- *Settings:*
  - $M = 1000$ parameter particles
  - $N = 800$ state particles
    - Doubled (up to at most 6400) when the Metropolis acceptance falls below 0.15 @O6PSKGWP
  - MH proposal: multivar Gaussian walk with variance $2.38^2 · "Cov"(θ^((m))) \/d$ motivated by @YXJJD5Q3
  - 3 Metropolis moves per resampling step // Precedent: Gilks, Berzuini (2001) on resample-move
- *Compute:* NVIDIA A100 GPUs (three hosts)
  - One 2000--2020 SVCJ run takes about 9 minutes on a GPU
  - 40 runs (SVJ and SVCJ $times$ 20 seeds) roughly split across GPUs taking 1--4.5 h each

== Evaluation

- *Metric:* negative log predictive score (NLPS) on 2020 days
  - Used by @JTZBMJCC[p:] for evaluating S&P 500 forecast goodness
  - Akin to a "loss" (so smaller is better)
  - NLPS scores how unlikely a return is under the "learned" predictive density
  $
    hat(p)(y_t | y_(1:t-1)) & = sum_(m=1)^M w^((m)) hat(p)(y_t | y_(1:t-1), θ^((m))) \
                   "NLPS"_T & = -sum_(t=1)^T log hat(p)(y_t | y_(1:t-1)) \
  $

- *Seeds:* 20 per model, reported as mean $plus.minus$ standard error

= Results

== COVID NLPS across models

#figure(table(
  columns: (auto, auto, auto, auto),
  align: (left, right, right, right),
  stroke: none,
  inset: (x: 0.6em, y: 0.35em),
  table.hline(stroke: 1pt + NAVY),
  table.header([*Model*], [*COVID NLPS*], [*2020 NLPS*], [*Seeds*]),
  table.hline(stroke: 0.5pt + NAVY),
  // Canonical SV rows: grid = src/sv.py grid (deterministic; percent units); fixed = src/sv.py fixed
  // (pres2 SIS, N = 2000, 20 seeds, starts 2020-01-02).
  [Canonical SV, grid (learned $θ$)], [$150.78$], [$450.14$], [---],
  [Canonical SV, fixed $θ$ (pres2)], [$156.07 plus.minus 0.28$], [$486.21 plus.minus 0.29$], [20],
  [SVJ], [$170.39 plus.minus 0.08$], [$468.84 plus.minus 0.07$], [20],
  [SVCJ], [$bold(149.72 plus.minus 0.03)$], [$bold(444.36 plus.minus 0.05)$], [20],
  table.hline(stroke: 1pt + NAVY),
))

== NLPS difference vs. SVCJ: 2000--2020

// Positive = SVCJ better; mean of 20 seeds. Top: cumulative NLPS difference from 2000-01-03.
// Bottom: 63-day rolling mean of the daily difference. Figure: src/postprocess.py.
#align(center)[#image("figures/c6_nlps_2000.pdf", height: 390pt)]

== NLPS difference vs. SVCJ: COVID

// Positive = SVCJ better. Top: cumulative from 2020-01-02; each term still forecasts with all data since 2000.
// Bottom: 63-day trailing rolling mean. SVJ and the grid use the window back into 2019; pres2 restarts on 2020-01-02 (min 21 days). Dashed green: pres2 fixed-theta log-SV (phi 0.97, sigma_w 0.10,
// mu = log sample variance of 2020 returns, which is look-ahead). SIS filter, N = 2000, 20 seeds, from 2020-01-02.
// Figure: src/postprocess.py.
#align(center)[#image("figures/c7_nlps_2020.pdf", height: 390pt)]

== Discussion and open questions

- Canonical SV sometimes outperforms SVCJ in the middle of crashes (e.g. late March 2020)
- SVCJ of a different "lineage"
  - SVCJ came out of the Heston SV, developed independently of the canonical SV
  - Could a "jump" model born out of the canonical SV do better than SVCJ?
- Could perhaps use option pricing as additional observations
  - Used by datasets like the VIX

#pagebreak()

== References

#bibliography(
  "bib.yml",
  style: "institute-of-electrical-and-electronics-engineers",
  title: none,
)

#set heading(outlined: false)

= Appendix

== One-step grid filter for known parameters

#pseudo(
  title: [One-step grid filter for known parameters],
)[
  *Input*: $hat(p)(x_(t-1)^((k)) | y_(1:t-1))$ from prev grid, known $y_t$, chosen grid state values $x_t^((i))$ with $i ∈ {1, ..., M}$. \
  *Do*
  1. For each $i ∈ {1, ..., M}$:
    1. Evaluate $hat(p)(x_t^((i)) | y_(1:t-1)) = sum_(k=1)^M p(x_t^((i)) | x^((k))_(t-1)) hat(p)(x_(t-1)^((k)) | y_(1:t-1))$
      #comment[\# Posterior cond. on prev obs#h(1fr)]
    2. *Store* $tilde(p)(x_t^((i)) | y_(1:t)) = p(y_t | x_t^((i))) · hat(p)(x_t^((i)) | y_(1:t-1))$
      #comment[\# Include current obs#h(1fr)]
  2. Set $Z = sum_(i=1)^M tilde(p)(x^((i))_t | y_(1:t))$
    #comment[\# Normalizer #h(1fr)]
  3. *Return* $hat(p)(· | y_(1:t)) = tilde(p)(· | y_(1:t)) \/ Z$ #comment[\# This is a numerical PMF supported on the grid values $x_t^((i))$#h(1fr)]
]

== One-step grid filter for $d$ unknown parameters

#pseudo(
  title: [One-step grid filter for $d$ unknown parameters],
)[
  *Input*: $hat(p)(x_(t-1)^((k)), θ^((j)) | y_(1:t-1))$ (at $t = 1$: prior), $y_t$, $x_t^((i))$, $θ^((j)) ∈ ℝ^d$ with $j ∈ {1, ...,N}^d$\
  *Do*
  1. For each $j ∈ {1, ..., N}^d$:
    - Do steps 1--2 of the one-step grid filter with $θ^((j))$ and joint input above
    - *Store* the _unnormalized_ posterior $tilde(p)_j (x_t^((i)) | y_(1:t))$
  2. Compute $Z = sum_(i, j) tilde(p)_j (x_t^((i)) | y_(1:t))$
  3. *Return* $hat(p)(x_t^((i)), θ^((j)) | y_(1:t)) = tilde(p)_j (x_t^((i)) | y_(1:t))\/ Z$ #comment[\# This is a numerical joint PMF on $x_t^((i))$ and $θ^((j))$#h(1fr)]
]

== Log-SV grid filter (unknown parameters): parameter box

- Model: $x_t = μ + φ(x_(t-1) - μ) + σ_w w_t$, #h(0.3em) $y_t | x_t ~ 𝒩(0, e^(x_t))$ #h(0.3em) (decimal daily returns)
// Source: src/sv.py (grid), results/sv_grid_sp00.npz. Box in eta = (mu, atanh phi, log sigma_w).
// Stage A: 9^3 grid, eta in [-10, -6] x [0.5, 3.5] x [-4, 0] on the first 504 days. Stage B box = stage-A mean +/- 4 sd.
// eta box: [-10.178, -7.313] x [0.4265, 3.6202] x [-2.7348, -0.6114]; 15 points/axis, 3375 points; 201-point
// state grid at +/- 7 stationary sd per theta. 131 s on 8 cores. Edge mass at 2020-12-31: 1.0e-4.
// Annualized vol for mu: sqrt(252 exp(mu)).
- Uniform grid in $(μ, op("atanh") φ, log σ_w)$, 15 points per axis: $15^3 = 3375$ points

#text(size: 15pt)[
  #align(center)[#table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, center, center, center, center),
    stroke: none,
    inset: (x: 0.6em, y: 0.3em),
    table.hline(stroke: 1pt + NAVY),
    table.header([*Param.*], [*Prior*], [*Grid range*], [*Step*], [*Post. mean, end 2020*]),
    table.hline(stroke: 0.5pt + NAVY),
    [$μ$], [$𝒩(-8, 2^2)$], [$[-10.18, -7.31]$], [$0.20$], [$-9.44$],
    [$φ$], [$op("atanh") φ ~ 𝒩(2, 1^2)$], [$[0.40, 0.9986]$], [$0.23$ in $op("atanh") φ$], [$0.980$],
    [$σ_w$], [$log σ_w ~ 𝒩(-2, 1^2)$], [$[0.065, 0.54]$], [$0.15$ in $log σ_w$], [$0.212$],
    table.hline(stroke: 1pt + NAVY),
  )]
]

- $μ$ range = 9.8--41% annualized vol $sqrt(252 e^μ)$; posterior mean $≈ 14%$
- Box = posterior mean $plus.minus 4$ sd from a coarse $9^3$ pass on 2000--2001 (first 504 days)
- Posterior mass on the box edges at the end of 2020: $10^(-4)$, box does not truncate the posterior

== Resample-move step of #smc used

// Implemented in src/svcj.py (run_smc2). Our runs: K = 3 moves, alpha_low = 0.15,
// N starts at 800, N_max = 6400, M = 1000. Moves act on transformed parameters (log / atanh / logit),
// proposals outside the prior support are rejected. Old filters are discarded on doubling (no reuse).
#pseudo(
  title: [Resample-move step of #smc with $N$ doubling (run at time $t$ when ESS $< M\/2$)],
  line-gap: 0.62em,
)[
  *Input*: $θ^((m))$, $w^((m))$, $N$-inner filters with estimates $hat(Z)^((m)) = hat(p)(y_(1:t) | θ^((m)))$\
  #h(3em)MCMC move count $K$, doubling trigger $α_"low"$, doubling limit $N_"max"$ \
  *Do*
  1. Resample the $θ^((m))$ (with filters and $hat(Z)^((m))$) by $w^((m))$; set $w^((m)) = 1\/M$
  2. Execute $K$ times: #comment[\# Metropolis (PMMH) moves at the current $N$#h(1fr)]
    - For $m ∈ {1, ..., M}$:
      - Propose $θ' ~ 𝒩(θ^((m)), (2.38^2\/d) Σ)$, $Σ$ = sample covariance of the $θ^((m))$
      - Run a new $N$-particle filter with $θ'$ over $y_(1:t)$; get $hat(Z)'$
      - With prob. $min(1, p(θ') hat(Z)' \/ (p(θ^((m))) hat(Z)^((m))))$: replace $θ^((m))$, its filter and $hat(Z)^((m))$
  3. If mean acceptance rate $< α_"low"$ and $N < N_"max"$: #comment[\# Exchange step; increases runtime#h(1fr)]
    1. Set $N <- min(2N, N_"max")$
    2. For $m ∈ {1, ..., M}$: replace the filter by a new $N$-particle one over $y_(1:t)$; get $hat(Z)_"new"^((m))$
    3. Set $w^((m)) ∝ hat(Z)_"new"^((m)) \/ hat(Z)^((m))$, then $hat(Z)^((m)) <- hat(Z)_"new"^((m))$
  4. *Return* mutated $θ^((m))$, $w^((m))$, filters, and new $N$
]

== SVCJ ingredients: conditional distributions used by the inner filter

// Implemented in src/svcj.py (pf_step). J_t and B_t are integrated out exactly; A_t is drawn from its prior;
// J_t, V_t, W_t are then drawn exactly given y_t. Conditioning on X_(t-1), not X_t: EJP's daily Euler step, Eq. (2) p. 1276.
// State floored at V_FLOOR = 1e-4 in code.
#text(size: 15pt)[
  *Jump pieces:* $J_t ~ "Bernoulli"(λ)$, #h(0.5em) $A_t ~ "Exp"("mean" m_x)$, #h(0.5em) $B_t | A_t ~ 𝒩(m_y + ρ_J A_t, σ_y^2)$

  *Return, given the previous variance* (shorthand $x = X_(t-1)$, $r = y_t - μ - m_y - ρ_J A_t$):
  $
    p(y_t | x, J_t = 0) &= 𝒩(y_t; μ, x) \
    p(y_t | x, J_t = 1, A_t) &= 𝒩(y_t; μ + m_y + ρ_J A_t, x + σ_y^2) \
    p(y_t | x, A_t) &= (1 - λ) thin 𝒩(y_t; μ, x) + λ thin 𝒩(y_t; μ + m_y + ρ_J A_t, x + σ_y^2) #h(1em) #text(fill: gray)[\# particle weight]
  $
  *Jump given the return:* $P(J_t = 1 | y_t, x, A_t) = λ thin 𝒩(y_t; μ + m_y + ρ_J A_t, x + σ_y^2) \/ p(y_t | x, A_t)$

  *Return noise given the return:* $J_t = 0$: $V_t = (y_t - μ)\/sqrt(x)$; #h(0.5em)
  $J_t = 1$: $V_t ~ 𝒩(sqrt(x) thin r \/ (x + σ_y^2), thin σ_y^2 \/ (x + σ_y^2))$

  *State noise given return noise:* $W_t | V_t ~ 𝒩(ρ V_t, 1 - ρ^2)$ #h(1em) #text(fill: gray)[\# leverage]

  *New state:* $X_t = x + κ(macron(x) - x) + σ_x sqrt(x) thin W_t + J_t A_t$, i.e.
  $
    X_t | x, y_t, J_t, A_t, V_t ~ 𝒩(x + κ(macron(x) - x) + J_t A_t + σ_x ρ sqrt(x) thin V_t, thin σ_x^2 (1 - ρ^2) x)
  $
]

== SVCJ priors and posteriors vs. @X5EXHWYZ[p:]

- 1980--1999 runs were used to roughly determine if a 2000-start was sufficient

// Priors: EJP Appendix A, as coded in src/svcj.py log_prior. N(mean, variance); N^+ = half-normal;
// IG(shape, scale); Gamma(shape, rate) (prior mean of m_x = 2). The prior on xbar is on kappa*xbar.
// EJP column: Table III, SVCJ, MCMC on S&P 500 1980-1999 (posterior mean and sd).
// Ours 1980-1999: SMC^2 on the same sample (results/sp80_svcj_s0..2), posterior at 1999-12-31, mean over 3 seeds.
// Ours 2000-2020: results/sp00_svcj_s0..19, posterior at 2020-12-31, mean over 20 seeds.
// Same data, EJP vs ours: within ~2 sd except xbar (+3 sd) and sigma_x (+6 sd); unexplained (candidates:
// slow mixing of EJP's single-site variance updates for sigma_x; discretization details). rho_J is weakly
// identified (EJP sd 0.99). 2000-2020 in readable units: long-run vol sqrt(252 xbar) 14.3% (EJP 11.6%),
// drift 6%/yr (EJP 14%), half-life ln2/kappa 22 days (EJP 27), 1.9 jumps/yr (EJP 1.7), leverage -0.82 (EJP -0.48).
#text(size: 15pt)[
  #align(center)[#table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, left, right, right, right),
    stroke: none,
    inset: (x: 0.5em, y: 0.25em),
    table.hline(stroke: 1pt + NAVY),
    table.header([*Param.*], [*Prior*], [*@X5EXHWYZ's, 1980--1999*], [*Ours, 1980--1999*], [*Ours, 2000--2020*]),
    table.hline(stroke: 0.5pt + NAVY),
    [$μ$], [$𝒩(0, 25)$], [$0.055 (0.011)$], [$0.052 (0.011)$], [$0.024 (0.012)$],
    [$κ$], [$𝒩^+(0, 1)$], [$0.026 (0.004)$], [$0.033 (0.006)$], [$0.032 (0.003)$],
    [$macron(x)$], [$κ macron(x) ~ 𝒩^+(0, 1)$], [$0.54 (0.05)$], [$0.69 (0.05)$], [$0.82 (0.10)$],
    [$σ_x$], [$σ_x^2 ~ "IG"(2.5, 0.1)$], [$0.079 (0.007)$], [$0.125 (0.012)$], [$0.179 (0.010)$],
    [$ρ$], [$𝒰(-1, 1)$], [$-0.48 (0.06)$], [$-0.45 (0.06)$], [$-0.82 (0.02)$],
    [$λ$], [$"Beta"(2, 40)$], [$0.0066 (0.0020)$], [$0.0045 (0.0014)$], [$0.0075 (0.0022)$],
    [$m_x$], [$"Gamma"(20, 10)$], [$1.48 (0.34)$], [$1.81 (0.35)$], [$2.46 (0.38)$],
    [$m_y$], [$𝒩(0, 100)$], [$-1.75 (1.56)$], [$-1.50 (1.21)$], [$-1.94 (0.63)$],
    [$σ_y$], [$σ_y^2 ~ "IG"(5, 20)$], [$2.89 (0.57)$], [$2.34 (0.53)$], [$1.67 (0.26)$],
    [$ρ_J$], [$𝒩(0, 4)$], [$-0.60 (0.99)$], [$-1.91 (0.61)$], [$-0.12 (0.18)$],
    table.hline(stroke: 1pt + NAVY),
  )]
  #text(
    size: 12pt,
  )[Posterior mean (sd). Returns in % per day; $X_t$ in $%^2$. $𝒩$(mean, variance); IG(shape, scale); Gamma(shape, rate). EJP: MCMC; ours: #smc, 3 seeds (1980--1999) and 20 seeds (2000--2020).]
]
