# Methodology

*English version below, followed by the French version ([Version française](#méthodologie)).*

The objective of this project is to construct a dynamic portfolio allocation engine capable of optimizing multi-asset weights under realistic position bounds, non-Gaussian return distributions, and explicit transaction costs. In classical Markowitz (1952) mean-variance theory, asset returns are evaluated solely through their first two moments $`(\boldsymbol{\mu}, \boldsymbol{\Sigma})`$, under the implicit assumption that return distributions are symmetric and light-tailed and that rebalancing is frictionless. On real financial markets — across equities, bonds, commodities, and cryptocurrencies — returns exhibit pronounced negative skewness, fat tails (excess kurtosis), and unstable sample covariance matrices over short rolling windows, while unconstrained mean-variance weights routinely generate excessive turnover that erodes net performance once proportional transaction fees are applied (DeMiguel et al., 2009).

To address these limitations simultaneously, we formulate portfolio selection at each monthly rebalancing date as the maximization of a multi-moment, turnover-penalized fitness function over a constrained weight domain:

```math
\mathcal{F}(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\mu} - \lambda_{\text{var}}\,\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\,\mathbf{w} + \lambda_{\text{skew}}\,\mathcal{S}_p(\mathbf{w}) - \lambda_{\text{kurt}}\,\mathcal{K}_p(\mathbf{w}) - \lambda_{\text{turn}}\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1,
```

where expected returns $`\boldsymbol{\mu}`$ are estimated with a dual exponential moving average (EMA) trend filter, the covariance matrix $`\boldsymbol{\Sigma}_{\text{LW}}`$ is regularized via Ledoit-Wolf shrinkage (Ledoit and Wolf, 2004), $`\mathcal{S}_p(\mathbf{w})`$ and $`\mathcal{K}_p(\mathbf{w})`$ measure portfolio empirical skewness and excess kurtosis, and $`\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1`$ penalizes rebalancing turnover directly in proportion to trading fees.

Because standardized third and fourth moments are non-convex functions of $`\mathbf{w}`$ and the $`L_1`$ turnover penalty is non-differentiable wherever $`w_i = w_{\text{prev}, i}`$, gradient-based convex solvers cannot be applied directly without smooth relaxations or loss of generality. We therefore solve the problem with a continuous genetic algorithm (GA) compiled with Numba (`@njit`), combining elitist tournament selection, BLX-$`\alpha`$ crossover (Eshelman and Schaffer, 1993), zero-sum pairwise bump mutation, and an exact feasibility repair operator supporting both Long-Only ($`\sum_i w_i = 1`$) and Long/Short ($`\sum_i |w_i| = 1`$) mandates. To avoid single-period or overfitting bias, validation relies on an out-of-sample walk-forward backtest with explicit transaction fees across 159 scenarios (2007–2023) spanning major crises and seven asset classes, evaluated head-to-head against classical Markowitz-family solvers across ten risk-return and tail metrics, full quantile distributions (5th–95th percentiles), pairwise win rates, and three hyperparameter configurations. This note presents the mathematical framework, estimators, and genetic operators (sections 1 to 4), then details the Python/Numba implementation, walk-forward backtest engine, and empirical robustness study (sections 5 and 6). For the full academic write-up, see [docs/report.pdf](docs/report.pdf).

## 1. Mathematical framework

### 1.1 Portfolio representation, returns, and admissible sets

Consider an investment universe of $`n \geq 2`$ assets with daily adjusted closing prices $`P_{t, i} > 0`$. For statistical estimation, daily logarithmic returns are computed as:

```math
r_{t, i} = \ln\!\left(\frac{P_{t, i}}{P_{t-1, i}}\right).
```

During walk-forward portfolio simulation between two rebalancing dates, portfolio value evolves according to simple arithmetic returns $`R_{t, i} = P_{t, i} / P_{t-1, i} - 1`$, since linear wealth aggregation across assets holds exactly in arithmetic returns:

```math
R_{p, t} = \sum_{i=1}^{n} w_i\, R_{t, i} = \mathbf{w}^\top \mathbf{R}_t.
```

Two feasible weight spaces are supported, parameterized by position caps $`w_{\max} = 0.25`$ and short limit $`w_{\text{short}} = -0.15`$:

- **Long-Only domain.** Full investment without leverage or short selling:

```math
\mathcal{W}_{\text{LO}} = \left\{\mathbf{w} \in \mathbb{R}^n \;\middle|\; \sum_{i=1}^n w_i = 1, \quad 0 \leq w_i \leq w_{\max}\;\; \forall i \in \{1, \dots, n\}\right\}.
```

  Feasibility requires $`n\, w_{\max} \geq 1`$ (e.g., at least $`4`$ assets for $`w_{\max} = 0.25`$; when an input universe has $`n = 3`$ assets, the repair operator gracefully falls back to the equal-weight vector $`\mathbf{w} = \frac{1}{n}\mathbf{1}`$).

- **Long/Short domain.** Bounded gross exposure with capped short positions:

```math
\mathcal{W}_{\text{LS}} = \left\{\mathbf{w} \in \mathbb{R}^n \;\middle|\; \sum_{i=1}^n |w_i| = 1, \quad w_{\text{short}} \leq w_i \leq w_{\max}\;\; \forall i \in \{1, \dots, n\}\right\}.
```

  Enforcing $`\sum_{i=1}^n |w_i| = 1`$ bounds total gross leverage to $`100\%`$, preventing extreme offsetting long/short bets that would otherwise amplify estimation error.

### 1.2 Higher-order moments and non-Gaussian risk

Let $`\mathbf{R}_{\text{hist}} \in \mathbb{R}^{L \times n}`$ denote the matrix of trailing daily log-returns over the lookback window of length $`L = 252`$ trading days, and let $`r_{p, t} = (\mathbf{R}_{\text{hist}} \mathbf{w})_t`$ be the implied historical portfolio return series for candidate weights $`\mathbf{w}`$, with sample mean $`\bar{r}_p = \frac{1}{L}\sum_{t=1}^L r_{p, t}`$ and sample standard deviation $`s_p = \sqrt{\frac{1}{L}\sum_{t=1}^L (r_{p, t} - \bar{r}_p)^2}`$.

Beyond the annualized variance $`\sigma_p^2(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}`$, we evaluate the standardized third and fourth central moments:

```math
\mathcal{S}_p(\mathbf{w}) = \frac{1}{L}\sum_{t=1}^L \left(\frac{r_{p, t} - \bar{r}_p}{s_p}\right)^3, \qquad \mathcal{K}_p(\mathbf{w}) = \frac{1}{L}\sum_{t=1}^L \left(\frac{r_{p, t} - \bar{r}_p}{s_p}\right)^4 - 3.
```

Financially, $`\mathcal{S}_p(\mathbf{w}) > 0`$ indicates positive asymmetry (larger upside gains than downside losses), while $`\mathcal{K}_p(\mathbf{w}) > 0`$ measures excess tail thickness relative to a Gaussian distribution ($`\mathcal{K} = 0`$) and signals elevated crash risk (Harvey et al., 2010; Briec et al., 2007). Evaluating $`\mathcal{S}_p`$ and $`\mathcal{K}_p`$ directly on the projected scalar time series $`\mathbf{R}_{\text{hist}} \mathbf{w}`$ requires $`\mathcal{O}(L n)`$ operations per candidate, avoiding the $`\mathcal{O}(n^3)`$ and $`\mathcal{O}(n^4)`$ storage and contraction cost of explicit co-skewness and co-kurtosis tensors.

We also define the diversification ratio in `financial_indicators.py` as an auxiliary structural diagnostic:

```math
\mathrm{DR}(\mathbf{w}) = \frac{\sum_{i=1}^n w_i \sqrt{(\boldsymbol{\Sigma}_{\text{LW}})_{ii}}}{\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}}}.
```

### 1.3 Transaction costs and turnover friction

When rebalancing from the previous allocation $`\mathbf{w}_{\text{prev}}`$ to a new vector $`\mathbf{w}`$, the portfolio turnover is measured by the $`L_1`$ distance:

```math
\mathcal{T}(\mathbf{w}, \mathbf{w}_{\text{prev}}) = \|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1 = \sum_{i=1}^n |w_i - w_{\text{prev}, i}|.
```

With a proportional one-way transaction fee rate $`c = 0.2\%`$ (`TRANSACTION_FEE = 0.002`), rebalancing reduces portfolio wealth multiplicatively by $`1 - c\,\mathcal{T}(\mathbf{w}, \mathbf{w}_{\text{prev}})`$. Because rebalancing occurs every $`\Delta t = 21`$ trading days ($`252 / \Delta t = 12`$ times per year), the annualized turnover penalty weight in the objective function is calibrated directly to the annualized fee rate:

```math
\lambda_{\text{turn}} = c \cdot \frac{252}{\Delta t} = 0.002 \times 12 = 0.024.
```

### 1.4 Multi-moment objective function

Combining return, variance, higher moments, and turnover friction yields the scalar fitness maximized at each rebalancing date:

> **Optimization problem.** Given $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}}, \mathbf{w}_{\text{prev}})`$ and nonnegative preference parameters $`(\lambda_{\text{var}}, \lambda_{\text{skew}}, \lambda_{\text{kurt}}, \lambda_{\text{turn}})`$, find:
>
> ```math
> \mathbf{w}^* = \arg\max_{\mathbf{w} \in \mathcal{W}} \left[\mathbf{w}^\top \boldsymbol{\mu} - \lambda_{\text{var}}\,\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\,\mathbf{w} + \lambda_{\text{skew}}\,\mathcal{S}_p(\mathbf{w}) - \lambda_{\text{kurt}}\,\mathcal{K}_p(\mathbf{w}) - \lambda_{\text{turn}}\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1\right].
> ```

Unlike quadratic mean-variance utility, this objective is neither concave (due to the nonlinear ratios in $`\mathcal{S}_p`$ and $`\mathcal{K}_p`$) nor everywhere differentiable (due to the $`L_1`$ kink at $`\mathbf{w} = \mathbf{w}_{\text{prev}}`$ and the gross-exposure constraint $`\sum |w_i| = 1`$ in Long/Short mode). A derivative-free metaheuristic operating directly on the feasible domain is therefore a natural solver.

## 2. Market parameter estimation

### 2.1 Covariance shrinkage (Ledoit-Wolf)

To remain reactive to volatility regime shifts (such as the 2008 financial crisis or the March 2020 shock), the covariance matrix is estimated on a short trailing window of length $`T_{\text{short}} \in \{21, 50\}`$ trading days rather than the full 252-day lookback. When $`n`$ approaches or exceeds $`T_{\text{short}}`$ (e.g., $`n = 35`$ assets with $`T_{\text{short}} = 21`$), the sample covariance matrix $`\mathbf{S}`$ is rank-deficient or severely ill-conditioned, causing unstable weights in variance-based optimizers.

We therefore apply the analytical linear shrinkage estimator of Ledoit and Wolf (2004), which forms a convex combination of the sample covariance $`\mathbf{S}`$ and a scaled identity target $`\bar{\sigma}^2 \mathbf{I}`$:

```math
\boldsymbol{\Sigma}_{\text{LW}} = 252 \cdot \big((1 - \hat{\delta})\,\mathbf{S} + \hat{\delta}\,\bar{\sigma}^2\,\mathbf{I}\big), \qquad \bar{\sigma}^2 = \frac{\operatorname{tr}(\mathbf{S})}{n},
```

where the shrinkage intensity $`\hat{\delta} \in [0, 1]`$ is computed in closed form by minimizing the expected Frobenius norm loss $`\mathbb{E}[\|\boldsymbol{\Sigma}_{\text{LW}}/252 - \boldsymbol{\Sigma}_{\text{true}}\|_F^2]`$ via `sklearn.covariance.LedoitWolf`. The resulting matrix is strictly positive definite and well conditioned even in high-dimensional multi-asset universes.

### 2.2 Expected return estimation (Dual EMA momentum)

Sample mean returns over short windows are notoriously noisy and often lead mean-variance optimizers to chase isolated spikes. By default (`USE_EMA_ESTIMATOR = True`), expected returns are estimated with a dual exponential moving average momentum ratio computed on price levels:

```math
\mu_i = \frac{\text{EMA}_{\text{fast}}(P_i)}{\text{EMA}_{\text{slow}}(P_i)} - 1,
```

with spans $`N_{\text{fast}} = 40`$ and $`N_{\text{slow}} = 200`$ trading days (`adjust=False`, smoothing factor $`\alpha = 2 / (N + 1)`$). Intuitively, $`\mu_i > 0`$ signals a sustained medium-term uptrend while $`\mu_i < 0`$ flags a bearish regime, damping high-frequency return noise. When `USE_EMA_ESTIMATOR = False`, the code falls back to the annualized total trailing return over `LOOKBACK_WINDOW` days:

```math
\mu_i = \left(\frac{P_{t, i}}{P_{t - L, i}} - 1\right)\frac{252}{L}.
```

## 3. Continuous genetic algorithm and operators

### 3.1 Encoding, initialization, and elitist tournament selection

Each chromosome in the population of size $`N_{\text{pop}}`$ is a continuous weight vector $`\mathbf{w}^{(k)} \in \mathcal{W} \subset \mathbb{R}^n`$. At each rebalancing date, the initial population is sampled independently from $`\mathcal{U}(w_{\min}, w_{\max})^n`$ — where $`w_{\min} = 0`$ in Long-Only mode and $`w_{\min} = w_{\text{short}} = -0.15`$ in Long/Short mode — and immediately projected onto $`\mathcal{W}`$ via the repair operator (section 3.3).

At generation $`g \in \{0, \dots, G_{\max} - 1\}`$, all $`N_{\text{pop}}`$ candidates are scored by $`\mathcal{F}(\mathbf{w}^{(k)})`$ and sorted in descending order of fitness:

```math
\mathcal{F}(\mathbf{w}^{(0)}) \geq \mathcal{F}(\mathbf{w}^{(1)}) \geq \dots \geq \mathcal{F}(\mathbf{w}^{(N_{\text{pop}}-1)}).
```

The global incumbent $`(\mathbf{w}^*, \mathcal{F}^*)`$ is updated whenever $`\mathcal{F}(\mathbf{w}^{(0)}) > \mathcal{F}^*`$. Transition to generation $`g + 1`$ combines two selection mechanisms:

- **Elitism ($`5\%`$).** The top $`N_{\text{elite}} = \lfloor 0.05\,N_{\text{pop}} \rfloor`$ individuals are copied verbatim into the next generation, guaranteeing monotonic non-degradation of the best solution found.
- **Tournament selection ($`k = 3`$).** Each of the remaining $`N_{\text{pop}} - N_{\text{elite}}`$ offspring requires two parents. For each parent, $`3`$ indices $`\{i_1, i_2, i_3\}`$ are drawn uniformly with replacement from $`\{0, \dots, N_{\text{pop}} - 1\}`$. Because the population is already sorted in descending fitness order, selecting the tournament winner reduces in $`\mathcal{O}(1)`$ to picking $`p = \min(i_1, i_2, i_3)`$.

### 3.2 BLX-$`\alpha`$ crossover and pairwise bump mutation

To explore the continuous simplex without premature collapse to parent averages, we use the Blend Crossover operator BLX-$`\alpha`$ (Eshelman and Schaffer, 1993) with $`\alpha = 0.5`$. Given two parents $`\mathbf{p}_1, \mathbf{p}_2`$, each gene $`c_i`$ of the offspring $`\mathbf{c}`$ is drawn independently from an interval expanded by $`\alpha\, d_i`$ on both sides:

```math
c_i \sim \mathcal{U}\big(\min(p_{1, i}, p_{2, i}) - \alpha\, d_i,\;\; \max(p_{1, i}, p_{2, i}) + \alpha\, d_i\big), \qquad d_i = |p_{1, i} - p_{2, i}|.
```

Setting $`\alpha = 0.5`$ balances exploitation (sampling between parents) and exploration (extrapolating beyond parent bounds), which is particularly valuable near box boundaries $`w_i = 0`$ or $`w_i = w_{\max}`$.

Mutation is applied to each offspring with probability $`p_m`$ (`MUTATION_RATE`). Rather than perturbing a single coordinate independently — which immediately violates the budget constraint — we apply a **zero-sum pairwise bump mutation**: two distinct indices $`i \neq j`$ are sampled uniformly and a transfer $`\delta \sim \mathcal{U}(0.01, 0.05)`$ is executed whenever both box bounds remain satisfied:

```math
\begin{cases} w_i \leftarrow w_i + \delta, \\ w_j \leftarrow w_j - \delta, \end{cases} \qquad \text{if } w_i + \delta \leq w_{\max} \text{ and } w_j - \delta \geq w_{\min}.
```

### 3.3 Exact feasibility repair operator

Because BLX-$`\alpha`$ crossover can produce coordinates outside $`[w_{\min}, w_{\max}]`$ or a weight sum different from $`1`$, every offspring passes through `repair_chromosome` before entering the next generation.

- **Long-Only projection ($`w_{\min} \geq 0`$).** Coordinates are first clipped to $`[w_{\min}, w_{\max}]`$. Then, for up to $`5`$ iterations (stopping early once $`|\Delta| < 10^{-7}`$), the residual budget gap $`\Delta = 1 - \sum_{i=1}^n w_i`$ is redistributed proportionally to each asset's remaining room $`R_i`$ before reaching its bound:

```math
R_i = \begin{cases} w_{\max} - w_i & \text{if } \Delta > 0, \\ w_i - w_{\min} & \text{if } \Delta < 0, \end{cases} \qquad w_i \leftarrow \mathrm{clip}\!\left(w_i + \Delta \cdot \frac{R_i}{\sum_{j=1}^n R_j},\; w_{\min},\; w_{\max}\right).
```

  Because proportional redistribution never reverses the sign of the gap and saturates at most a subset of assets per pass, numerical feasibility $`\sum_i w_i = 1`$ with $`w_i \in [w_{\min}, w_{\max}]`$ is attained within a few passes.

- **Long/Short projection ($`w_{\min} < 0`$).** After initial clipping to $`[w_{\text{short}}, w_{\max}]`$, the operator iteratively rescales the vector by $`1 / \sum_{i=1}^n |w_i|`$ and re-clips any violating coordinates for up to $`10`$ iterations, stopping as soon as no coordinate is clipped (with an equal-weight fallback if gross exposure falls below $`10^{-10}`$ or $`n \max(|w_{\text{short}}|, |w_{\max}|) < 1`$).

## 4. Classical benchmark optimizers

Every backtest scenario compares the genetic algorithm against two classical Markowitz-family solvers using the exact same market estimators $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}})`$ and the same transaction fee schedule, plus the CAC 40 (`^FCHI`) passive equity index.

### 4.1 Minimum variance (projected Newton-Raphson)

To compute the global minimum-variance benchmark without an external QP solver, `newton_raphson_variance` minimizes the penalized quadratic objective $`\frac{1}{2}\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}} \mathbf{w} + \frac{1}{2}(\mathbf{1}^\top \mathbf{w} - 1)^2`$ starting from $`\mathbf{w}^{(0)} = \frac{1}{n}\mathbf{1}`$. Its gradient and constant Hessian are:

```math
\nabla \phi(\mathbf{w}) = \boldsymbol{\Sigma}_{\text{LW}}\mathbf{w} + \left(\sum_{i=1}^n w_i - 1\right)\mathbf{1}, \qquad \mathbf{H} = \boldsymbol{\Sigma}_{\text{LW}} + \mathbf{1}\mathbf{1}^\top.
```

At each iteration (up to $`20`$ iterations, stopping tolerance $`\|\mathbf{w}^{(k+1)} - \mathbf{w}^{(k)}\|_2 < 10^{-5}`$), the Newton step $`\mathbf{d} = -\mathbf{H}^{-1}\nabla\phi(\mathbf{w}^{(k)})`$ is computed via `np.linalg.solve` and projected onto the nonnegative orthant $`\mathbf{w}^{(k+1)} = \max(\mathbf{w}^{(k)} + \mathbf{d}, \mathbf{0})`$, followed by final normalization $`\mathbf{w} \leftarrow \mathbf{w} / \sum_i w_i`$. Note that this benchmark is always Long-Only and does not impose the per-asset cap $`w_{\max}`$.

### 4.2 Maximum Sharpe ratio (SLSQP)

The `max_sharpe` benchmark minimizes the negative Sharpe ratio (with $`r_f = 0`$ inside the optimizer) under the linear equality constraint $`\sum_{i=1}^n w_i = 1`$ and box bounds $`w_i \in [w_{\min}, w_{\max}]`$:

```math
\min_{\mathbf{w} \in \mathbb{R}^n} \; -\frac{\mathbf{w}^\top \boldsymbol{\mu}}{\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}}} \qquad \text{subject to} \quad \sum_{i=1}^n w_i = 1, \quad w_{\min} \leq w_i \leq w_{\max},
```

solved via `scipy.optimize.minimize(..., method='SLSQP')` initialized at $`\mathbf{w}^{(0)} = \frac{1}{n}\mathbf{1}`$. Neither classical benchmark incorporates higher-order moments or a turnover penalty, which explains both their sharper sensitivity to estimation noise and their substantially higher rebalancing turnover.

## 5. Python implementation and backtesting pipeline

### 5.1 Modular architecture

The codebase separates configuration, market estimation, numerical indicators, optimization engines, and batch testing across dedicated modules:

- `config.py` centralizes all GA hyperparameters (`POPULATION_SIZE`, `GENERATIONS`, `MUTATION_RATE`, `ELITISM_COUNT`), temporal windows (`LOOKBACK_WINDOW`, `SHORT_WINDOW`, `REBALANCE_FREQ`), fitness weights (`RISK_AVERSION`, `SKEWNESS_PREFERENCE`, `KURTOSIS_AVERSION`, `TURNOVER_AVERSION`), position bounds, and single-run scenario settings.
- `market_data.py` computes daily log-returns (`compute_log_returns`) and returns the triplet $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}})`$ via `get_market_estimators`.
- `financial_indicators.py` implements Numba-compiled indicators (`portfolio_variance`, `turnover`, `portfolio_moments`, `diversification_ratio`).
- `genetic_algorithm/` groups the four continuous GA building blocks (`fitness.py`, `crossover.py`, `mutation.py`, `repair.py`), all decorated with `@njit`.
- `classic_optimization.py` provides the `newton_raphson_variance` and `max_sharpe` benchmark solvers.
- `main.py` implements the compiled evolution loop (`evolve_population`), the single-step wrapper (`genetic_algorithm`), and the walk-forward backtest engine (`run_backtest`) with four-panel equity-curve and weight-stackplot output.
- `test_scenarios.py` defines the asset universes (French, European, US, emerging, ETF, bond, commodity, cryptocurrency, and multi-asset mixes up to 35 assets) and the list `TEST_SCENARIOS` of 159 scenarios.
- `general_tests.py` downloads the full historical price panel once (`2007-01-01` to `2024-01-01`), dispatches all 159 scenarios in parallel via `ProcessPoolExecutor`, computes standardized risk-return metrics (`compute_metrics`), saves charts and CSV outputs, and formats a text summary report.

### 5.2 Numba JIT acceleration

Running a genetic algorithm with $`N_{\text{pop}} = 800`$ individuals over $`G_{\max} = 1000`$ generations requires $`8 \times 10^5`$ multi-moment fitness evaluations per rebalancing date — roughly $`7.5 \times 10^7`$ evaluations over an 8-year monthly backtest, and over $`10^{10}`$ evaluations across the full 159-scenario test suite. Pure Python loops would be prohibitively slow.

By compiling `evolve_population` and every operator it invokes (`evaluate_population`, `evaluate_portfolio_fitness1`, `portfolio_variance`, `turnover`, `portfolio_moments`, `blx_alpha_crossover`, `bump_mutation`, `repair_chromosome`) into native machine code with Numba `@njit`, the entire generational loop executes without Python interpreter overhead. Inside `genetic_algorithm/fitness.py`, `evaluate_population` explicitly sets `@njit(parallel=False)` so that multi-core parallelism is handled cleanly at the outer scenario level by `ProcessPoolExecutor` in `general_tests.py` without thread oversubscription.

### 5.3 Walk-forward backtest engine and performance metrics

For each scenario `(label, start, end, assets, allow_short)`, `run_backtest` aligns historical close prices with forward-fill followed by backward-fill, drops tickers with more than $`20\%`$ missing observations, and starts trading at index `start_idx = LOOKBACK_WINDOW` (`252` trading days) with initial wealth normalized to `100` for all four strategies.

At every rebalancing step $`i \in \{252, 252 + 21, \dots\}`$:
1. Market estimators $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}})`$ are computed strictly from historical data `data.iloc[:i]` (no look-ahead bias).
2. Weights $`\mathbf{w}_{\text{GA}}, \mathbf{w}_{\text{MV}}, \mathbf{w}_{\text{MS}}`$ are optimized independently.
3. For every rebalancing date after the initial allocation, proportional transaction fees are deducted immediately from portfolio value: $`V \leftarrow V \cdot (1 - c\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1)`$.
4. Portfolio value compounds daily over the holding period `[i, min(i + 21, T))` using arithmetic daily returns.

Post-backtest evaluation in `compute_metrics` clips anomalous single-day Yahoo Finance data spikes to `[-0.9, 1.0]` and reports:
- **Total and annualized return:** $`R_{\text{ann}} = (V_T / V_0)^{252 / N_{\text{days}}} - 1`$.
- **Annualized volatility:** $`\sigma_{\text{ann}} = \operatorname{std}(R_p)\sqrt{252}`$.
- **Sharpe and Sortino ratios:** computed against a $`2\%`$ annualized risk-free rate ($`r_{f, \text{daily}} = 1.02^{1/252} - 1`$), with Sortino using the annualized standard deviation of strictly negative daily returns.
- **Maximum drawdown and Calmar ratio:** $`\mathrm{MDD} = \min_t (V_t / \max_{s \leq t} V_s - 1)`$ and $`\mathrm{Calmar} = R_{\text{ann}} / |\mathrm{MDD}|`$.
- **Tail risk:** empirical daily 95% Value-at-Risk ($`5^{\text{th}}`$ percentile of daily returns) and Conditional Value-at-Risk (mean of returns below $`\mathrm{VaR}_{95\%}`$).
- **Mean rebalancing turnover:** average $`L_1`$ weight change across rebalancing dates (`weights_df.iloc[::REBALANCE_FREQ].diff().abs().sum(axis=1).mean()`).

## 6. Empirical robustness study and numerical considerations

### 6.1 Experimental design across 159 scenarios and three configurations

To assess sensitivity to risk aversion and evolutionary budget, the complete 159-scenario suite (`145` Long-Only, `14` Long/Short) was executed across three archived configurations in `backtest_results/`:

| Configuration | Folder | $`N_{\text{pop}}`$ | $`G_{\max}`$ | $`p_m`$ | $`T_{\text{short}}`$ | $`\lambda_{\text{var}}`$ | GA Ann. Ret. | GA Vol. | GA Sharpe | GA Sortino | GA Max DD | GA Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config 1 (Defensive) | `test_complet_1` | `1000` | `3000` | `0.15` | `21` | `2.0` | `8.08%` | `14.85%` | `0.503` | `0.578` | `-27.65%` | `0.060` |
| Config 2 (Balanced) | `test_complet_2` | `800` | `1000` | `0.10` | `50` | `0.8` | `9.73%` | `16.82%` | `0.528` | `0.587` | `-29.82%` | `0.138` |
| Config 3 (Growth) | `test_complet_3` | `800` | `1000` | `0.10` | `50` | `0.5` | `9.71%` | `17.72%` | `0.533` | `0.569` | `-29.82%` | `0.143` |
| Max Sharpe (SLSQP) | *Reference* | — | — | — | — | — | `8.05%` | `14.74%` | `0.503` | `0.548` | `-27.17%` | `0.313` |
| Min Variance (NR) | *Reference* | — | — | — | — | — | `4.70%` | `12.56%` | `0.339` | `0.407` | `-22.85%` | `0.297` |

Key empirical patterns from Configuration 2 (`backtest_results/test_complet_2/robust_summary.tex` and `resultats.csv`):

- **Win rates and quantile dispersion.** Against Minimum Variance, the GA wins in `66.0%` of scenarios on Sharpe (median gap `+0.078`), `66.7%` on Sortino (`+0.084`), and achieves lower turnover in `89.9%` of scenarios (`143/159`). Against Maximum Sharpe, the GA achieves a slight majority win rate on Sharpe (`50.3%`) and Sortino (`50.9%`), delivers a higher median annualized return (`9.73%` vs `8.05%`), and achieves strictly lower turnover in `94.3%` of scenarios (`150/159`, median `0.138` vs `0.313`). Across the 5th / 25th / 50th / 75th / 95th percentiles, GA Sharpe dispersion (`-0.520 / 0.187 / 0.528 / 0.816 / 1.405`) and Sortino dispersion (`-0.790 / 0.207 / 0.587 / 0.988 / 1.765`) confirm consistent gains across the interquartile range compared with Maximum Sharpe (`-0.412 / 0.174 / 0.503 / 0.811 / 1.570` and `-0.613 / 0.200 / 0.548 / 0.954 / 1.933`).
- **Regime breakdown.** The GA outperforms Maximum Sharpe in bull markets (median Sharpe `0.909` vs `0.833`), crisis windows (`0.651` vs `0.562`), and full multi-year cycles (`0.524` vs `0.478`), whereas Maximum Sharpe holds an edge in pure bear-market windows (`0.230` vs `0.191`) where slow EMA-200 signals react with greater lag.
- **Asset classes and dimensionality.** The GA's advantage widens in heterogeneous, higher-dimensional universes — US equities (`0.596` vs `0.561`), European equities (`0.531` vs `0.455`), cryptocurrencies (`1.076` vs `1.002`), and diversified multi-asset mixes (`0.528` vs `0.478`) — while trailing slightly in commodities (`0.149` vs `0.222`) and narrow French equity subsets (`0.480` vs `0.503`).
- **Long-Only vs Long/Short.** On the `14` paired Long/Short scenarios, the GA lifts median Sharpe from `0.524` (Long-Only) to `0.670` (Sortino `0.869`, turnover `0.181`), whereas SLSQP Maximum Sharpe degrades to `0.432` (turnover `0.435`).

### 6.2 Numerical precautions and limitations

Several implementation choices and limitations must be kept in mind when interpreting results:

- **Zero-variance and division guards.** Both `portfolio_moments` and `diversification_ratio` guard against near-degenerate return streams (`std < 1e-8`, `port_vol < 1e-8`), and `get_market_estimators` falls back to $`0.01\,\mathbf{I}`$ if fewer than two return observations are available.
- **Benchmark constraint asymmetry in Long/Short mode.** In Long/Short scenarios (`allow_short = True`), the GA repair operator enforces a gross exposure constraint $`\sum_i |w_i| = 1`$, whereas `max_sharpe` enforces a net exposure constraint $`\sum_i w_i = 1`$ (allowing gross leverage above $`1`$) and `newton_raphson_variance` remains strictly Long-Only. Part of the GA's turnover and stability advantage in Long/Short scenarios stems directly from bounding gross exposure.
- **In-sample estimator vs out-of-sample risk-free rate.** `max_sharpe` maximizes $`\mathbf{w}^\top \boldsymbol{\mu} / \sigma_p`$ with $`r_f = 0`$, while `compute_metrics` evaluates realized Sharpe and Sortino ratios against $`r_f = 2\%`$ per annum.
- **Data cleaning and look-ahead precaution.** In `general_tests.py` and `main.py`, `ffill().bfill()` is applied to the downloaded price matrix to align assets with different trading calendars or later inception dates (e.g., cryptocurrencies in 2007–2023 universes). Backfilling flattens pre-inception prices to a constant value (zero return and zero variance prior to listing), which can artificially attract minimum-variance or low-risk allocations before an asset's true listing date.
- **Stochasticity.** Because `evolve_population` does not fix a Numba random seed, repeated executions of the same scenario produce slightly different trajectories (for instance, `UltraDiv35_2015_2023` and `UltraDiv35_FullCycle` share identical tickers and dates yet yield `19.76%` and `20.73%` annualized return respectively). Aggregate conclusions are therefore drawn exclusively from medians and quantiles over all 159 scenarios.

## References

- Briec, W., Kerstens, K. and Jokung, O. (2007). Mean-variance-skewness portfolio performance gauging: a general shortage function and dual approach. *Management Science*, 53(1), 135-149.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the $`1/N`$ portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Eshelman, L. J. and Schaffer, J. D. (1993). Real-coded genetic algorithms and interval-schemata. In *Foundations of Genetic Algorithms*, Vol. 2, 187-202. Morgan Kaufmann.
- Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
- Harvey, C. R., Liechty, J. C., Liechty, M. W. and Müller, P. (2010). Portfolio selection with higher moments. *Quantitative Finance*, 10(5), 469-485.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.

---

# Méthodologie

L'objectif de ce projet est de concevoir un moteur d'allocation dynamique de portefeuille capable d'optimiser les pondérations multi-actifs sous contraintes de bornes de position, distributions de rendements non gaussiennes et frais de transaction explicites. Dans la théorie classique moyenne-variance de Markowitz (1952), les actifs ne sont évalués qu'à travers leurs deux premiers moments $`(\boldsymbol{\mu}, \boldsymbol{\Sigma})`$, sous l'hypothèse implicite de rendements symétriques à queues fines et de rééquilibrages sans frottement. Sur les marchés financiers réels — actions, obligations, matières premières et cryptomonnaies — les rendements présentent une asymétrie négative marquée, des queues épaisses (kurtosis excédentaire) et des matrices de covariance empiriques instables sur fenêtres courtes, tandis que les poids moyenne-variance non pénalisés génèrent un turnover élevé qui dégrade la performance nette dès l'introduction de frais de courtage proportionnels (DeMiguel et al., 2009).

Pour traiter conjointement ces limites, la sélection de portefeuille à chaque date de rééquilibrage mensuel est formulée comme la maximisation d'une fonction de fitness multi-moments pénalisée par le turnover sur un domaine contraint :

```math
\mathcal{F}(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\mu} - \lambda_{\text{var}}\,\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\,\mathbf{w} + \lambda_{\text{skew}}\,\mathcal{S}_p(\mathbf{w}) - \lambda_{\text{kurt}}\,\mathcal{K}_p(\mathbf{w}) - \lambda_{\text{turn}}\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1,
```

où les rendements espérés $`\boldsymbol{\mu}`$ sont estimés par un filtre de tendance à double moyenne mobile exponentielle (EMA), la matrice de covariance $`\boldsymbol{\Sigma}_{\text{LW}}`$ est régularisée par rétrécissement de Ledoit-Wolf (Ledoit et Wolf, 2004), $`\mathcal{S}_p(\mathbf{w})`$ et $`\mathcal{K}_p(\mathbf{w})`$ mesurent l'asymétrie (*skewness*) et l'aplatissement centré (*excess kurtosis*) empiriques du portefeuille, et $`\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1`$ pénalise directement la rotation du portefeuille à hauteur des coûts de transaction.

Les moments standardisés d'ordres 3 et 4 étant des fonctions non convexes de $`\mathbf{w}`$ et la norme $`L_1`$ du turnover n'étant pas différentiable aux points $`w_i = w_{\text{prev}, i}`$, les solveurs convexes par gradient ne s'appliquent pas directement sans approximations lisses. On résout donc le problème au moyen d'un algorithme génétique (AG) continu compilé à la volée avec Numba (`@njit`), combinant élitisme, sélection par tournoi, croisement BLX-$`\alpha`$ (Eshelman et Schaffer, 1993), mutation par paire à somme nulle (*bump mutation*) et un opérateur de réparation exacte prenant en charge les mandats Long-Only ($`\sum_i w_i = 1`$) comme Long/Short ($`\sum_i |w_i| = 1`$). Pour éviter tout biais de surapprentissage ou de sélection de période, la validation repose sur un backtest *walk-forward* hors échantillon incluant des frais de transaction explicites sur 159 scénarios (2007–2023) couvrant les grandes crises de marché et sept classes d'actifs, comparé à armes égales aux solveurs classiques de Markowitz sur dix métriques rendement/risque/queues, la distribution complète des quantiles (5e au 95e centile), les taux de victoire appariés et trois configurations d'hyperparamètres. Cette note présente le cadre mathématique, les estimateurs et les opérateurs génétiques (sections 1 à 4), puis détaille l'implémentation Python/Numba, le moteur de backtest *walk-forward* et l'étude empirique de robustesse (sections 5 et 6). Le rapport académique complet est disponible dans [docs/report.pdf](docs/report.pdf).

## 1. Cadre mathématique

### 1.1 Représentation du portefeuille, rendements et espaces admissibles

On considère un univers d'investissement de $`n \geq 2`$ actifs de prix de clôture ajustés journaliers $`P_{t, i} > 0`$. Pour l'estimation statistique, les log-rendements journaliers sont définis par :

```math
r_{t, i} = \ln\!\left(\frac{P_{t, i}}{P_{t-1, i}}\right).
```

Lors de la simulation *walk-forward* entre deux dates de rééquilibrage, la valorisation du portefeuille repose sur les rendements arithmétiques simples $`R_{t, i} = P_{t, i} / P_{t-1, i} - 1`$, puisque l'agrégation linéaire de la richesse entre actifs est exacte en rendements arithmétiques :

```math
R_{p, t} = \sum_{i=1}^{n} w_i\, R_{t, i} = \mathbf{w}^\top \mathbf{R}_t.
```

Deux domaines admissibles sont pris en charge, paramétrés par un plafond de pondération $`w_{\max} = 0{,}25`$ et une borne de vente à découvert $`w_{\text{short}} = -0{,}15`$ :

- **Mode Long-Only.** Investissement intégral sans levier ni vente à découvert :

```math
\mathcal{W}_{\text{LO}} = \left\{\mathbf{w} \in \mathbb{R}^n \;\middle|\; \sum_{i=1}^n w_i = 1, \quad 0 \leq w_i \leq w_{\max}\;\; \forall i \in \{1, \dots, n\}\right\}.
```

  La faisabilité exige $`n\, w_{\max} \geq 1`$ (soit au moins $`4`$ actifs pour $`w_{\max} = 0{,}25`$ ; pour un univers de $`n = 3`$ actifs, l'opérateur de réparation se replie proprement sur le portefeuille équipondéré $`\mathbf{w} = \frac{1}{n}\mathbf{1}`$).

- **Mode Long/Short.** Exposition brute bornée avec positions vendeuses plafonnées :

```math
\mathcal{W}_{\text{LS}} = \left\{\mathbf{w} \in \mathbb{R}^n \;\middle|\; \sum_{i=1}^n |w_i| = 1, \quad w_{\text{short}} \leq w_i \leq w_{\max}\;\; \forall i \in \{1, \dots, n\}\right\}.
```

  Imposer $`\sum_{i=1}^n |w_i| = 1`$ plafonne le levier brut à $`100\,\%`$ et empêche la formation de positions acheteuses et vendeuses extrêmes qui amplifieraient le bruit d'estimation.

### 1.2 Moments d'ordre supérieur et risque non gaussien

Soit $`\mathbf{R}_{\text{hist}} \in \mathbb{R}^{L \times n}`$ la matrice des log-rendements journaliers sur la fenêtre historique glissante de longueur $`L = 252`$ jours de bourse, et soit $`r_{p, t} = (\mathbf{R}_{\text{hist}} \mathbf{w})_t`$ la série de rendements historiques induite par un candidat $`\mathbf{w}`$, de moyenne empirique $`\bar{r}_p = \frac{1}{L}\sum_{t=1}^L r_{p, t}`$ et d'écart-type empirique $`s_p = \sqrt{\frac{1}{L}\sum_{t=1}^L (r_{p, t} - \bar{r}_p)^2}`$.

Au-delà de la variance annualisée $`\sigma_p^2(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}`$, on évalue les troisième et quatrième moments centrés réduits :

```math
\mathcal{S}_p(\mathbf{w}) = \frac{1}{L}\sum_{t=1}^L \left(\frac{r_{p, t} - \bar{r}_p}{s_p}\right)^3, \qquad \mathcal{K}_p(\mathbf{w}) = \frac{1}{L}\sum_{t=1}^L \left(\frac{r_{p, t} - \bar{r}_p}{s_p}\right)^4 - 3.
```

Sur le plan financier, $`\mathcal{S}_p(\mathbf{w}) > 0`$ traduit une asymétrie favorable (gains extrêmes plus amples que les pertes extrêmes), tandis que $`\mathcal{K}_p(\mathbf{w}) > 0`$ mesure l'excès d'épaisseur des queues par rapport à une loi normale ($`\mathcal{K} = 0`$) et signale un risque de krach accru (Harvey et al., 2010 ; Briec et al., 2007). Évaluer $`\mathcal{S}_p`$ et $`\mathcal{K}_p`$ directement sur la série scalaire projetée $`\mathbf{R}_{\text{hist}} \mathbf{w}`$ ne coûte que $`\mathcal{O}(L n)`$ opérations par individu, évitant le stockage et la contraction en $`\mathcal{O}(n^3)`$ et $`\mathcal{O}(n^4)`$ des tenseurs explicites de co-skewness et de co-kurtosis.

Le module `financial_indicators.py` implémente également le ratio de diversification à titre d'indicateur structurel auxiliaire :

```math
\mathrm{DR}(\mathbf{w}) = \frac{\sum_{i=1}^n w_i \sqrt{(\boldsymbol{\Sigma}_{\text{LW}})_{ii}}}{\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}}}.
```

### 1.3 Coûts de transaction et frottement de turnover

Lors du passage de l'allocation précédente $`\mathbf{w}_{\text{prev}}`$ au nouveau vecteur $`\mathbf{w}`$, la rotation du portefeuille (*turnover*) est mesurée par la distance $`L_1`$ :

```math
\mathcal{T}(\mathbf{w}, \mathbf{w}_{\text{prev}}) = \|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1 = \sum_{i=1}^n |w_i - w_{\text{prev}, i}|.
```

Avec un taux de frais proportionnels $`c = 0{,}2\,\%`$ (`TRANSACTION_FEE = 0.002`), chaque rééquilibrage réduit multiplicativement la valeur du portefeuille d'un facteur $`1 - c\,\mathcal{T}(\mathbf{w}, \mathbf{w}_{\text{prev}})`$. Comme le rééquilibrage intervient tous les $`\Delta t = 21`$ jours de bourse (soit $`252 / \Delta t = 12`$ fois par an), le coefficient de pénalisation du turnover dans la fonction de fitness est directement calibré sur le coût annualisé :

```math
\lambda_{\text{turn}} = c \cdot \frac{252}{\Delta t} = 0{,}002 \times 12 = 0{,}024.
```

### 1.4 Fonction objectif multi-moments

L'agrégation du rendement espéré, de la variance robuste, des moments d'ordre supérieur et du frottement de turnover définit la fonction de fitness maximisée à chaque date de rééquilibrage :

> **Problème d'optimisation.** Étant donnés $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}}, \mathbf{w}_{\text{prev}})`$ et des coefficients de préférence positifs ou nuls $`(\lambda_{\text{var}}, \lambda_{\text{skew}}, \lambda_{\text{kurt}}, \lambda_{\text{turn}})`$, trouver :
>
> ```math
> \mathbf{w}^* = \arg\max_{\mathbf{w} \in \mathcal{W}} \left[\mathbf{w}^\top \boldsymbol{\mu} - \lambda_{\text{var}}\,\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\,\mathbf{w} + \lambda_{\text{skew}}\,\mathcal{S}_p(\mathbf{w}) - \lambda_{\text{kurt}}\,\mathcal{K}_p(\mathbf{w}) - \lambda_{\text{turn}}\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1\right].
> ```

Contrairement à l'utilité quadratique moyenne-variance, cet objectif n'est ni concave (en raison des rapports non linéaires intervenant dans $`\mathcal{S}_p`$ et $`\mathcal{K}_p`$) ni partout différentiable (en raison de la singularité $`L_1`$ en $`\mathbf{w} = \mathbf{w}_{\text{prev}}`$ et de la contrainte d'exposition brute $`\sum |w_i| = 1`$ en mode Long/Short). Une métaheuristique sans dérivées opérant directement sur le domaine admissible constitue dès lors un solveur naturel.

## 2. Estimation des paramètres de marché

### 2.1 Rétrécissement de covariance (Ledoit-Wolf)

Afin de réagir rapidement aux changements de régime de volatilité (crise de 2008, choc de mars 2020), la matrice de covariance est estimée sur une fenêtre courte de longueur $`T_{\text{short}} \in \{21, 50\}`$ jours de bourse plutôt que sur l'année complète. Dès que $`n`$ se rapproche ou dépasse $`T_{\text{short}}`$ (par exemple $`n = 35`$ actifs pour $`T_{\text{short}} = 21`$), la covariance empirique $`\mathbf{S}`$ devient singulière ou très mal conditionnée, ce qui déstabilise les optimiseurs fondés sur la variance.

On applique donc l'estimateur par rétrécissement linéaire analytique de Ledoit et Wolf (2004), qui combine de façon convexe la covariance empirique $`\mathbf{S}`$ et une cible isotrope $`\bar{\sigma}^2 \mathbf{I}`$ :

```math
\boldsymbol{\Sigma}_{\text{LW}} = 252 \cdot \big((1 - \hat{\delta})\,\mathbf{S} + \hat{\delta}\,\bar{\sigma}^2\,\mathbf{I}\big), \qquad \bar{\sigma}^2 = \frac{\operatorname{tr}(\mathbf{S})}{n},
```

où l'intensité de rétrécissement $`\hat{\delta} \in [0, 1]`$ est déterminée sous forme fermée en minimisant l'erreur quadratique attendue en norme de Frobenius $`\mathbb{E}[\|\boldsymbol{\Sigma}_{\text{LW}}/252 - \boldsymbol{\Sigma}_{\text{true}}\|_F^2]`$ via `sklearn.covariance.LedoitWolf`. La matrice obtenue est strictement définie positive et bien conditionnée, même sur des univers multi-actifs de grande dimension.

### 2.2 Estimation des rendements espérés (Double EMA)

Les moyennes empiriques de rendements sur fenêtres courtes sont notoirement bruitées et conduisent fréquemment les optimiseurs moyenne-variance à surréagir à des mouvements isolés. Par défaut (`USE_EMA_ESTIMATOR = True`), les rendements espérés sont estimés à partir d'un ratio de moyennes mobiles exponentielles calculées sur les niveaux de prix :

```math
\mu_i = \frac{\text{EMA}_{\text{fast}}(P_i)}{\text{EMA}_{\text{slow}}(P_i)} - 1,
```

avec des horizons $`N_{\text{fast}} = 40`$ et $`N_{\text{slow}} = 200`$ jours de bourse (`adjust=False`, facteur de lissage $`\alpha = 2 / (N + 1)`$). Intuitivement, $`\mu_i > 0`$ identifie une tendance haussière de moyen terme tandis que $`\mu_i < 0`$ signale un régime baissier, en filtrant le bruit haute fréquence. Lorsque `USE_EMA_ESTIMATOR = False`, le code bascule sur le rendement cumulé annualisé sur la fenêtre `LOOKBACK_WINDOW` :

```math
\mu_i = \left(\frac{P_{t, i}}{P_{t - L, i}} - 1\right)\frac{252}{L}.
```

## 3. Algorithme génétique continu et opérateurs

### 3.1 Codage, initialisation et sélection élitiste par tournoi

Chaque chromosome de la population de taille $`N_{\text{pop}}`$ est un vecteur continu de pondérations $`\mathbf{w}^{(k)} \in \mathcal{W} \subset \mathbb{R}^n`$. À chaque date de rééquilibrage, la population initiale est tirée indépendamment selon $`\mathcal{U}(w_{\min}, w_{\max})^n`$ — avec $`w_{\min} = 0`$ en mode Long-Only et $`w_{\min} = w_{\text{short}} = -0{,}15`$ en mode Long/Short — puis immédiatement projetée sur $`\mathcal{W}`$ par l'opérateur de réparation (section 3.3).

À la génération $`g \in \{0, \dots, G_{\max} - 1\}`$, les $`N_{\text{pop}}`$ candidats sont évalués par $`\mathcal{F}(\mathbf{w}^{(k)})`$ puis triés par fitness décroissante :

```math
\mathcal{F}(\mathbf{w}^{(0)}) \geq \mathcal{F}(\mathbf{w}^{(1)}) \geq \dots \geq \mathcal{F}(\mathbf{w}^{(N_{\text{pop}}-1)}).
```

La meilleure solution globale $`(\mathbf{w}^*, \mathcal{F}^*)`$ est mise à jour dès que $`\mathcal{F}(\mathbf{w}^{(0)}) > \mathcal{F}^*`$. Le passage à la génération $`g + 1`$ combine deux mécanismes :

- **Élitisme ($`5\,\%`$).** Les $`N_{\text{elite}} = \lfloor 0{,}05\,N_{\text{pop}} \rfloor`$ meilleurs individus sont recopiés à l'identique dans la génération suivante, garantissant la non-régression de la meilleure solution rencontrée.
- **Sélection par tournoi ($`k = 3`$).** Chacun des $`N_{\text{pop}} - N_{\text{elite}}`$ enfants requiert deux parents. Pour chaque parent, $`3`$ indices $`\{i_1, i_2, i_3\}`$ sont tirés uniformément avec remise dans $`\{0, \dots, N_{\text{pop}} - 1\}`$. La population étant déjà triée par score décroissant, sélectionner le vainqueur du tournoi revient en $`\mathcal{O}(1)`$ à retenir $`p = \min(i_1, i_2, i_3)`$.

### 3.2 Croisement BLX-$`\alpha`$ et mutation bump par paire

Pour explorer le simplexe continu sans effondrement prématuré vers la moyenne des parents, on emploie le croisement barycentrique étendu BLX-$`\alpha`$ (Eshelman et Schaffer, 1993) avec $`\alpha = 0{,}5`$. À partir de deux parents $`\mathbf{p}_1, \mathbf{p}_2`$, chaque composante $`c_i`$ de l'enfant $`\mathbf{c}`$ est tirée indépendamment sur un intervalle élargi de $`\alpha\, d_i`$ de part et d'autre :

```math
c_i \sim \mathcal{U}\big(\min(p_{1, i}, p_{2, i}) - \alpha\, d_i,\;\; \max(p_{1, i}, p_{2, i}) + \alpha\, d_i\big), \qquad d_i = |p_{1, i} - p_{2, i}|.
```

Le choix $`\alpha = 0{,}5`$ équilibre exploitation (échantillonnage entre les parents) et exploration (extrapolation au-delà de l'intervalle parental), ce qui est particulièrement utile au voisinage des bornes $`w_i = 0`$ et $`w_i = w_{\max}`$.

La mutation s'applique à chaque enfant avec probabilité $`p_m`$ (`MUTATION_RATE`). Plutôt que de perturber une seule coordonnée — ce qui violerait immédiatement la contrainte budgétaire — on applique une **mutation bump par paire à somme nulle** : deux actifs distincts $`i \neq j`$ sont tirés uniformément et un transfert $`\delta \sim \mathcal{U}(0{,}01, 0{,}05)`$ est appliqué dès lors que les bornes restent respectées :

```math
\begin{cases} w_i \leftarrow w_i + \delta, \\ w_j \leftarrow w_j - \delta, \end{cases} \qquad \text{si } w_i + \delta \leq w_{\max} \text{ et } w_j - \delta \geq w_{\min}.
```

### 3.3 Opérateur de réparation exacte

Le croisement BLX-$`\alpha`$ pouvant générer des coordonnées hors de $`[w_{\min}, w_{\max}]`$ ou une somme de poids différente de $`1`$, chaque enfant passe dans `repair_chromosome` avant d'intégrer la génération suivante.

- **Projection Long-Only ($`w_{\min} \geq 0`$).** Les coordonnées sont d'abord bornées dans $`[w_{\min}, w_{\max}]`$. Puis, sur au plus $`5`$ itérations (avec arrêt anticipé dès $`|\Delta| < 10^{-7}`$), l'écart budgétaire résiduel $`\Delta = 1 - \sum_{i=1}^n w_i`$ est redistribué proportionnellement à la marge disponible $`R_i`$ de chaque actif avant sa borne :

```math
R_i = \begin{cases} w_{\max} - w_i & \text{si } \Delta > 0, \\ w_i - w_{\min} & \text{si } \Delta < 0, \end{cases} \qquad w_i \leftarrow \mathrm{clip}\!\left(w_i + \Delta \cdot \frac{R_i}{\sum_{j=1}^n R_j},\; w_{\min},\; w_{\max}\right).
```

  La redistribution proportionnelle ne renversant jamais le signe de l'écart et saturant au plus un sous-ensemble d'actifs par passe, la faisabilité numérique $`\sum_i w_i = 1`$ avec $`w_i \in [w_{\min}, w_{\max}]`$ est atteinte en quelques itérations.

- **Projection Long/Short ($`w_{\min} < 0`$).** Après un bornage initial dans $`[w_{\text{short}}, w_{\max}]`$, l'opérateur normalise itérativement le vecteur par $`1 / \sum_{i=1}^n |w_i|`$ puis re-borne les coordonnées dépassant les limites sur au plus $`10`$ itérations, en s'arrêtant dès qu'aucun écrêtage n'a lieu (avec repli sur le portefeuille équipondéré si l'exposition brute devient inférieure à $`10^{-10}`$ ou si $`n \max(|w_{\text{short}}|, |w_{\max}|) < 1`$).

## 4. Solveurs classiques de référence

Chaque scénario de backtest compare l'algorithme génétique à deux solveurs classiques issus du cadre de Markowitz utilisant exactement les mêmes estimateurs de marché $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}})`$ et la même grille de frais de transaction, ainsi qu'à l'indice passif CAC 40 (`^FCHI`).

### 4.1 Minimisation de variance (Newton-Raphson projeté)

Pour calculer le portefeuille de variance minimale sans solveur QP externe, `newton_raphson_variance` minimise l'objectif quadratique pénalisé $`\frac{1}{2}\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}} \mathbf{w} + \frac{1}{2}(\mathbf{1}^\top \mathbf{w} - 1)^2`$ à partir de $`\mathbf{w}^{(0)} = \frac{1}{n}\mathbf{1}`$. Son gradient et sa hessienne constante s'écrivent :

```math
\nabla \phi(\mathbf{w}) = \boldsymbol{\Sigma}_{\text{LW}}\mathbf{w} + \left(\sum_{i=1}^n w_i - 1\right)\mathbf{1}, \qquad \mathbf{H} = \boldsymbol{\Sigma}_{\text{LW}} + \mathbf{1}\mathbf{1}^\top.
```

À chaque itération (au plus $`20`$ itérations, critère d'arrêt $`\|\mathbf{w}^{(k+1)} - \mathbf{w}^{(k)}\|_2 < 10^{-5}`$), le pas de Newton $`\mathbf{d} = -\mathbf{H}^{-1}\nabla\phi(\mathbf{w}^{(k)})`$ est résolu par `np.linalg.solve` puis projeté sur l'orthant positif $`\mathbf{w}^{(k+1)} = \max(\mathbf{w}^{(k)} + \mathbf{d}, \mathbf{0})`$, avant une normalisation finale $`\mathbf{w} \leftarrow \mathbf{w} / \sum_i w_i`$. Noter que cette référence reste toujours Long-Only et n'impose pas de plafond individuel $`w_{\max}`$.

### 4.2 Maximisation du ratio de Sharpe (SLSQP)

La référence `max_sharpe` minimise l'opposé du ratio de Sharpe (avec $`r_f = 0`$ dans l'optimiseur) sous contrainte d'égalité $`\sum_{i=1}^n w_i = 1`$ et contraintes de boîte $`w_i \in [w_{\min}, w_{\max}]`$ :

```math
\min_{\mathbf{w} \in \mathbb{R}^n} \; -\frac{\mathbf{w}^\top \boldsymbol{\mu}}{\sqrt{\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\, \mathbf{w}}} \qquad \text{sous contraintes} \quad \sum_{i=1}^n w_i = 1, \quad w_{\min} \leq w_i \leq w_{\max},
```

résolu via `scipy.optimize.minimize(..., method='SLSQP')` initialisé en $`\mathbf{w}^{(0)} = \frac{1}{n}\mathbf{1}`$. Aucun des deux benchmarks classiques n'intègre les moments d'ordre supérieur ni la pénalité de turnover, ce qui explique à la fois leur plus grande sensibilité au bruit d'estimation et leur rotation nettement plus élevée.

## 5. Implémentation Python et pipeline de backtest

### 5.1 Architecture modulaire

Le code sépare la configuration, l'estimation de marché, les indicateurs numériques, les moteurs d'optimisation et la batterie de tests en modules dédiés :

- `config.py` centralise les hyperparamètres de l'AG (`POPULATION_SIZE`, `GENERATIONS`, `MUTATION_RATE`, `ELITISM_COUNT`), les fenêtres temporelles (`LOOKBACK_WINDOW`, `SHORT_WINDOW`, `REBALANCE_FREQ`), les coefficients de fitness (`RISK_AVERSION`, `SKEWNESS_PREFERENCE`, `KURTOSIS_AVERSION`, `TURNOVER_AVERSION`), les bornes de poids et les paramètres d'exécution unitaire.
- `market_data.py` calcule les log-rendements journaliers (`compute_log_returns`) et renvoie le triplet $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}})`$ via `get_market_estimators`.
- `financial_indicators.py` implémente les indicateurs compilés Numba (`portfolio_variance`, `turnover`, `portfolio_moments`, `diversification_ratio`).
- `genetic_algorithm/` regroupe les quatre briques continues de l'AG (`fitness.py`, `crossover.py`, `mutation.py`, `repair.py`), toutes décorées avec `@njit`.
- `classic_optimization.py` fournit les benchmarks `newton_raphson_variance` et `max_sharpe`.
- `main.py` implémente la boucle évolutionnaire compilée (`evolve_population`), l'enveloppe d'optimisation (`genetic_algorithm`) et le moteur de backtest *walk-forward* (`run_backtest`) produisant un graphique à quatre panneaux (courbes de valeur et allocations empilées).
- `test_scenarios.py` définit les univers d'actifs (actions FR, EU, US, émergents, ETF, obligations, matières premières, cryptomonnaies et portefeuilles multi-actifs jusqu'à 35 titres) ainsi que le catalogue `TEST_SCENARIOS` de 159 scénarios.
- `general_tests.py` télécharge l'historique complet en une passe (`2007-01-01` à `2024-01-01`), lance les 159 scénarios en parallèle via `ProcessPoolExecutor`, calcule les métriques de performance (`compute_metrics`), exporte les graphiques et CSV et génère un rapport de synthèse texte.

### 5.2 Accélération par compilation JIT (Numba)

Exécuter un algorithme génétique de $`N_{\text{pop}} = 800`$ individus sur $`G_{\max} = 1000`$ générations représente $`8 \times 10^5`$ évaluations multi-moments par date de rééquilibrage — soit environ $`7{,}5 \times 10^7`$ évaluations sur un backtest mensuel de 8 ans, et plus de $`10^{10}`$ évaluations sur l'ensemble des 159 scénarios. Des boucles Python interprétées seraient rédhibitoires.

En compilant `evolve_population` ainsi que l'ensemble des opérateurs appelés (`evaluate_population`, `evaluate_portfolio_fitness1`, `portfolio_variance`, `turnover`, `portfolio_moments`, `blx_alpha_crossover`, `bump_mutation`, `repair_chromosome`) en code machine natif via `@njit`, la boucle complète s'exécute sans surcoût d'interpréteur. Dans `genetic_algorithm/fitness.py`, `evaluate_population` fixe volontairement `@njit(parallel=False)` afin de laisser le parallélisme multicœur s'exprimer proprement au niveau externe des scénarios via `ProcessPoolExecutor` dans `general_tests.py`, sans surcharge de threads.

### 5.3 Moteur de backtest *walk-forward* et métriques d'évaluation

Pour chaque scénario `(label, start, end, assets, allow_short)`, `run_backtest` aligne les séries de clôture par propagation avant puis arrière (`ffill().bfill()`), écarte les titres présentant plus de $`20\,\%`$ de données manquantes et démarre la simulation à l'indice `start_idx = LOOKBACK_WINDOW` (`252` jours de bourse) avec une base normalisée à `100` pour les quatre stratégies.

À chaque date de rééquilibrage $`i \in \{252, 252 + 21, \dots\}`$ :
1. Les estimateurs $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}}, \mathbf{R}_{\text{hist}})`$ sont calculés exclusivement sur l'historique passé `data.iloc[:i]` (sans biais de prévoyance).
2. Les pondérations $`\mathbf{w}_{\text{GA}}, \mathbf{w}_{\text{MV}}, \mathbf{w}_{\text{MS}}`$ sont optimisées séparément.
3. À compter du deuxième rééquilibrage, les frais de transaction proportionnels sont prélevés immédiatement sur la valeur du portefeuille : $`V \leftarrow V \cdot (1 - c\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1)`$.
4. La valeur du portefeuille est composée quotidiennement sur le segment de détention `[i, min(i + 21, T))` à partir des rendements arithmétiques journaliers.

En fin de simulation, `compute_metrics` borne les rendements journaliers aberrants issus de Yahoo Finance à `[-0.9, 1.0]` et calcule :
- **Rendement total et annualisé :** $`R_{\text{ann}} = (V_T / V_0)^{252 / N_{\text{days}}} - 1`$.
- **Volatilité annualisée :** $`\sigma_{\text{ann}} = \operatorname{std}(R_p)\sqrt{252}`$.
- **Ratios de Sharpe et Sortino :** évalués par rapport à un taux sans risque annualisé de $`2\,\%`$ ($`r_{f, \text{daily}} = 1{,}02^{1/252} - 1`$), le Sortino utilisant l'écart-type annualisé des seuls rendements journaliers strictement négatifs.
- **Perte maximale et ratio de Calmar :** $`\mathrm{MDD} = \min_t (V_t / \max_{s \leq t} V_s - 1)`$ et $`\mathrm{Calmar} = R_{\text{ann}} / |\mathrm{MDD}|`$.
- **Risque de queue :** Value-at-Risk journalière historique à $`95\,\%`$ ($`5^{\text{e}}`$ centile des rendements journaliers) et Conditional Value-at-Risk (moyenne des rendements inférieurs à $`\mathrm{VaR}_{95\%}`$).
- **Turnover moyen par rééquilibrage :** moyenne de la variation $`L_1`$ des poids aux dates de rééquilibrage (`weights_df.iloc[::REBALANCE_FREQ].diff().abs().sum(axis=1).mean()`).

## 6. Étude empirique de robustesse et points numériques

### 6.1 Protocole expérimental sur 159 scénarios et trois configurations

Pour mesurer la sensibilité à l'aversion au risque et au budget évolutionnaire, la batterie complète de 159 scénarios (`145` Long-Only, `14` Long/Short) a été exécutée sur trois configurations archivées dans `backtest_results/` :

| Configuration | Dossier | $`N_{\text{pop}}`$ | $`G_{\max}`$ | $`p_m`$ | $`T_{\text{short}}`$ | $`\lambda_{\text{var}}`$ | Rdt Ann. AG | Vol. AG | Sharpe AG | Sortino AG | Max DD AG | Turnover AG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Config 1 (Défensive) | `test_complet_1` | `1000` | `3000` | `0.15` | `21` | `2.0` | `8.08%` | `14.85%` | `0.503` | `0.578` | `-27.65%` | `0.060` |
| Config 2 (Équilibrée) | `test_complet_2` | `800` | `1000` | `0.10` | `50` | `0.8` | `9.73%` | `16.82%` | `0.528` | `0.587` | `-29.82%` | `0.138` |
| Config 3 (Dynamique) | `test_complet_3` | `800` | `1000` | `0.10` | `50` | `0.5` | `9.71%` | `17.72%` | `0.533` | `0.569` | `-29.82%` | `0.143` |
| Max Sharpe (SLSQP) | *Référence* | — | — | — | — | — | `8.05%` | `14.74%` | `0.503` | `0.548` | `-27.17%` | `0.313` |
| Min Variance (NR) | *Référence* | — | — | — | — | — | `4.70%` | `12.56%` | `0.339` | `0.407` | `-22.85%` | `0.297` |

Principaux enseignements de la configuration 2 (`backtest_results/test_complet_2/robust_summary.tex` et `resultats.csv`) :

- **Taux de victoire et dispersion par quantiles.** Face à la minimisation de variance, l'AG l'emporte sur `66.0%` des scénarios en Sharpe (écart médian `+0.078`), `66.7%` en Sortino (`+0.084`) et affiche un turnover inférieur dans `89.9%` des cas (`143/159`). Face au Maximum Sharpe, l'AG atteint une légère majorité de victoires en Sharpe (`50.3%`) et Sortino (`50.9%`), délivre un rendement annualisé médian nettement supérieur (`9.73%` contre `8.05%`) et obtient un turnover strictement inférieur dans `94.3%` des scénarios (`150/159`, médiane `0.138` contre `0.313`). Sur les quantiles 5e / 25e / 50e / 75e / 95e, la dispersion du Sharpe (`-0.520 / 0.187 / 0.528 / 0.816 / 1.405`) et du Sortino (`-0.790 / 0.207 / 0.587 / 0.988 / 1.765`) confirme la régularité du gain sur l'intervalle interquartile face au Maximum Sharpe (`-0.412 / 0.174 / 0.503 / 0.811 / 1.570` et `-0.613 / 0.200 / 0.548 / 0.954 / 1.933`).
- **Analyse par régime.** L'AG surperforme le Maximum Sharpe en marché haussier (Sharpe médian `0.909` contre `0.833`), en période de crise (`0.651` contre `0.562`) et sur cycles longs (`0.524` contre `0.478`), tandis que le Maximum Sharpe conserve un avantage en marché baissier pur (`0.230` contre `0.191`), où la moyenne mobile lente EMA-200 réagit avec davantage d'inertie.
- **Classes d'actifs et dimension.** L'avantage de l'AG se renforce dans les univers hétérogènes et de grande taille — actions américaines (`0.596` contre `0.561`), actions européennes (`0.531` contre `0.455`), cryptomonnaies (`1.076` contre `1.002`) et portefeuilles multi-actifs diversifiés (`0.528` contre `0.478`) — alors qu'il reste légèrement en retrait sur les matières premières (`0.149` contre `0.222`) et les paniers actions français concentrés (`0.480` contre `0.503`).
- **Long-Only contre Long/Short.** Sur les `14` scénarios appariés en mode Long/Short, le Sharpe médian de l'AG progresse de `0.524` (Long-Only) à `0.670` (Sortino `0.869`, turnover `0.181`), tandis que le Maximum Sharpe SLSQP recule à `0.432` (turnover `0.435`).

### 6.2 Précautions numériques et limites

Plusieurs choix techniques et limites méthodologiques doivent être pris en compte lors de l'interprétation des résultats :

- **Protections contre les divisions par zéro.** `portfolio_moments` et `diversification_ratio` traitent explicitement les séries à variance quasi nulle (`std < 1e-8`, `port_vol < 1e-8`), et `get_market_estimators` bascule sur $`0{,}01\,\mathbf{I}`$ si moins de deux observations de rendement sont disponibles.
- **Asymétrie des contraintes en mode Long/Short.** En mode Long/Short (`allow_short = True`), l'opérateur de réparation de l'AG impose une exposition brute unitaire $`\sum_i |w_i| = 1`$, alors que `max_sharpe` impose une exposition nette unitaire $`\sum_i w_i = 1`$ (autorisant un levier brut supérieur à $`1`$) et `newton_raphson_variance` reste strictement Long-Only. Une partie de la stabilité et de la baisse du turnover de l'AG en Long/Short découle directement de ce contrôle de l'exposition brute.
- **Taux sans risque interne contre métrique réalisée.** `max_sharpe` maximise $`\mathbf{w}^\top \boldsymbol{\mu} / \sigma_p`$ avec $`r_f = 0`$, tandis que `compute_metrics` évalue les ratios de Sharpe et Sortino réalisés par rapport à $`r_f = 2\,\%`$ par an.
- **Nettoyage des données et pré-historique.** Dans `general_tests.py` et `main.py`, `ffill().bfill()` est appliqué à la matrice des prix téléchargés pour aligner des actifs aux calendriers ou dates d'introduction hétérogènes (par exemple des cryptomonnaies dans des univers 2007–2023). Le remplissage rétroactif (`bfill`) fige le prix avant la date de lancement à une constante (rendement nul et variance nulle), ce qui peut attirer artificiellement les allocations défensives avant la cotation réelle de l'actif.
- **Stochasticité de l'optimiseur.** `evolve_population` ne fixant pas de graine aléatoire Numba, deux exécutions d'un même scénario produisent des trajectoires légèrement différentes (à titre d'exemple, `UltraDiv35_2015_2023` et `UltraDiv35_FullCycle` partagent les mêmes actifs et dates mais donnent respectivement `19.76%` et `20.73%` de rendement annualisé). Les conclusions générales reposent donc exclusivement sur les médianes et quantiles agrégés sur les 159 scénarios.

## Références

- Briec, W., Kerstens, K. et Jokung, O. (2007). Mean-variance-skewness portfolio performance gauging: a general shortage function and dual approach. *Management Science*, 53(1), 135-149.
- DeMiguel, V., Garlappi, L. et Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the $`1/N`$ portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Eshelman, L. J. et Schaffer, J. D. (1993). Real-coded genetic algorithms and interval-schemata. In *Foundations of Genetic Algorithms*, Vol. 2, 187-202. Morgan Kaufmann.
- Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
- Harvey, C. R., Liechty, J. C., Liechty, M. W. et Müller, P. (2010). Portfolio selection with higher moments. *Quantitative Finance*, 10(5), 469-485.
- Ledoit, O. et Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.
