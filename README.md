# Dynamic Multi-Moment Portfolio Optimization Using a Numba-Accelerated Genetic Algorithm

I implemented a continuous, Numba-accelerated genetic algorithm (GA) for dynamic portfolio allocation under position limits and explicit transaction cost penalties. Unlike classical Markowitz mean-variance optimization, the objective function jointly incorporates expected return, Ledoit-Wolf shrinkage variance, empirical skewness, excess kurtosis, and $`L_1`$ rebalancing turnover. Rather than relying on single-period or cherry-picked runs, the optimizer is evaluated through an out-of-sample walk-forward backtest across 159 multi-asset scenarios (2007–2023) spanning major crisis regimes, benchmarked head-to-head against projected Newton-Raphson Minimum Variance, SLSQP Maximum Sharpe Ratio, and the CAC 40 index across ten risk-return metrics, full quantile distributions, pairwise win rates, and three hyperparameter configurations.

## Methods

At each monthly rebalancing date ($`\Delta t = 21`$ trading days), the optimizer searches for a portfolio weight vector $`\mathbf{w} = (w_1, \dots, w_n)^\top`$ maximizing a multi-moment, turnover-penalized fitness function:

```math
\mathcal{F}(\mathbf{w}) = \mathbf{w}^\top \boldsymbol{\mu} - \lambda_{\text{var}}\,\mathbf{w}^\top \boldsymbol{\Sigma}_{\text{LW}}\,\mathbf{w} + \lambda_{\text{skew}}\,\mathcal{S}_p(\mathbf{w}) - \lambda_{\text{kurt}}\,\mathcal{K}_p(\mathbf{w}) - \lambda_{\text{turn}}\,\|\mathbf{w} - \mathbf{w}_{\text{prev}}\|_1
```

where $`\mathcal{S}_p(\mathbf{w})`$ and $`\mathcal{K}_p(\mathbf{w})`$ denote the empirical skewness and excess kurtosis of portfolio log-returns over the trailing 252-day lookback window, $`\boldsymbol{\Sigma}_{\text{LW}}`$ is the annualized Ledoit-Wolf shrinkage covariance matrix estimated on a shorter window ($`T_{\text{short}} \in \{21, 50\}`$ days), and $`\boldsymbol{\mu}`$ is estimated via a dual exponential moving average momentum filter $`\mu_i = \text{EMA}_{40}(P_i)/\text{EMA}_{200}(P_i) - 1`$. The annualized turnover penalty is calibrated directly to proportional transaction costs $`c = 0.2\%`$ via $`\lambda_{\text{turn}} = c \cdot (252 / \Delta t) = 0.024`$.

Feasibility is enforced exactly at every generation through a custom repair operator:

- Long-Only mode: $`\sum_{i=1}^n w_i = 1`$ with $`w_i \in [0, w_{\max}]`$ ($`w_{\max} = 0.25`$), projected via iterative proportional redistribution on remaining box capacity.
- Long/Short mode: gross exposure $`\sum_{i=1}^n |w_i| = 1`$ with $`w_i \in [-0.15, 0.25]`$, projected via iterative gross-exposure scaling and clipping.

Because higher-order moments and $`L_1`$ turnover render $`\mathcal{F}(\mathbf{w})`$ non-convex and non-smooth, optimization is carried out with a continuous genetic algorithm compiled with Numba (`@njit`), combining 5% elitism, tournament selection ($`k = 3`$), BLX-$`\alpha`$ crossover ($`\alpha = 0.5`$), and zero-sum pairwise bump mutation ($`\delta \sim \mathcal{U}(0.01, 0.05)`$).

**Figure 1.** Continuous genetic algorithm architecture and walk-forward rebalancing loop (Configuration 2).

<p align="center">
  <img src="figures/01_ga_workflow.svg" alt="Figure 1: Continuous genetic algorithm architecture and operators" width="860" />
</p>

Backtesting and validation protocol:

- **Walk-forward execution with explicit friction:** all market estimators are recomputed strictly from trailing prices (`data.iloc[:i]`) at each monthly rebalance, and proportional transaction fees (`0.2%`) are deducted multiplicatively on realized $`L_1`$ turnover before compounding daily arithmetic returns.
- **Cross-regime and multi-asset stress testing:** 159 scenarios (`145` Long-Only, `14` Long/Short; 3 to 35 assets) span 2007–2023 across seven asset classes and explicitly isolate major market dislocations (2008 Global Financial Crisis, 2010–2013 Eurozone debt crisis, 2020 COVID-19 crash, 2022–2023 rate-hiking cycle and crypto drawdown).
- **Controlled head-to-head benchmarking:** every scenario feeds identical estimators $`(\boldsymbol{\mu}, \boldsymbol{\Sigma}_{\text{LW}})`$ and transaction fees to the GA, projected Newton-Raphson Minimum Variance, and SLSQP Maximum Sharpe solvers alongside the passive CAC 40 benchmark.
- **Distribution-level evaluation:** performance is judged across ten risk-return and tail metrics (annualized return, volatility, Sharpe, Sortino, Calmar, Max Drawdown, daily 95% VaR/CVaR, skewness/kurtosis, and turnover) summarized through medians, 5th–95th percentile dispersion, pairwise win rates, regime/asset-class slices, and sensitivity across three hyperparameter configurations (`test_complet_1` to `test_complet_3`).

Modeling assumptions:

- Historical adjusted close prices are sourced from Yahoo Finance (`yfinance`) and forward/backward filled to align trading calendars across asset classes; survivorship bias and delisting effects are not modeled.
- Transaction costs are modeled as a flat proportional fee of `0.2%` on one-way turnover at each rebalancing date, without bid-ask spread variation, slippage, short-borrowing fees, or market impact.
- Empirical skewness and excess kurtosis are estimated over a finite 252-day rolling sample and are therefore sensitive to outlier returns.
- Because the genetic algorithm is stochastic and unseeded, individual scenario trajectories exhibit minor run-to-run variance; conclusions are therefore drawn from aggregate medians and quantiles across all 159 scenarios.

Full mathematical derivations and implementation details are in [methodology.md](methodology.md) (English and French). The complete academic project report is available in [docs/report.pdf](docs/report.pdf).

## Results

Backtest suite: `159` scenarios (`145` Long-Only, `14` Long/Short) spanning `2007` to `2023`, archived across three hyperparameter configurations in `backtest_results/`. The primary table below reports medians across all 159 scenarios for Configuration 2 (`POPULATION_SIZE = 800`, `GENERATIONS = 1000`, `MUTATION_RATE = 0.10`, `SHORT_WINDOW = 50`, $`\lambda_{\text{var}} = 0.8`$, $`\lambda_{\text{skew}} = 0.05`$, $`\lambda_{\text{kurt}} = 0.01`$).

| Model | Ann. Return | Ann. Vol. | Sharpe | Sortino | Max DD | Calmar | VaR 95% | CVaR 95% | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Genetic Algorithm (Config 2) | `9.73%` | `16.82%` | `0.528` | `0.587` | `-29.82%` | `0.333` | `-1.61%` | `-2.58%` | `0.138` |
| Maximum Sharpe (SLSQP) | `8.05%` | `14.74%` | `0.503` | `0.548` | `-27.17%` | `0.331` | `-1.39%` | `-2.24%` | `0.313` |
| Minimum Variance (NR) | `4.70%` | `12.56%` | `0.339` | `0.407` | `-22.85%` | `0.252` | `-1.15%` | `-1.93%` | `0.297` |
| Benchmark (CAC 40) | `4.20%` | `15.89%` | `0.214` | `0.223` | `-38.56%` | `0.109` | `-1.49%` | `-2.51%` | `0.000` |

Cross-scenario dispersion (5th / 25th / 50th / 75th / 95th percentiles) confirms that GA improvements hold across the bulk of the distribution rather than isolated outliers: Sharpe quantiles are `-0.520 / 0.187 / 0.528 / 0.816 / 1.405` versus `-0.412 / 0.174 / 0.503 / 0.811 / 1.570` for Max Sharpe, and Sortino quantiles are `-0.790 / 0.207 / 0.587 / 0.988 / 1.765` versus `-0.613 / 0.200 / 0.548 / 0.954 / 1.933`. Across the three archived risk-aversion settings (`test_complet_1` to `test_complet_3`), raising $`\lambda_{\text{var}}`$ to `2.0` (Config 1) lowers median volatility to `14.85%`, Max DD to `-27.65%`, and turnover to `0.060` (Sharpe `0.503`), while lowering $`\lambda_{\text{var}}`$ to `0.5` (Config 3) raises median Sharpe to `0.533` at `17.72%` volatility (turnover `0.143`).

**Figure 2.** Multi-asset backtest and monthly weight allocations on `Global20_2015_2023` (20 assets, Long-Only): GA (`+14.24%` p.a., Sharpe `0.759`, turnover `0.232`) versus Max Sharpe (`+10.47%`, Sharpe `0.805`, turnover `0.486`) and Min Variance (`+3.38%`, Sharpe `0.276`).

<p align="center">
  <img src="figures/02_global20_2015_2023.png" alt="Figure 2: Global 20 multi-asset backtest and weight allocations (2015-2023)" width="620" />
</p>

**Figure 3.** Concentrated growth equity backtest on `US_MegaTech_2015_2023` (7 assets, Long-Only): GA (`+27.05%` p.a., Sharpe `0.998`, Max DD `-44.68%`, turnover `0.121`) versus Max Sharpe (`+25.78%`, Sharpe `0.964`, Max DD `-47.74%`, turnover `0.231`).

<p align="center">
  <img src="figures/03_us_megatech_2015_2023.png" alt="Figure 3: US MegaTech backtest and weight allocations (2015-2023)" width="620" />
</p>

**Figure 4.** Global Financial Crisis stress test on `Global_GFC_2007_2009` (20 assets, Long-Only): GA (`+1.73%` p.a., Max DD `-18.81%`) versus Max Sharpe (`+0.87%`, Max DD `-14.62%`), Min Variance (`+0.21%`, Max DD `-13.02%`), and CAC 40 (`-14.94%`, Max DD `-55.23%`).

<p align="center">
  <img src="figures/04_global_gfc_2007_2009.png" alt="Figure 4: Global 20 backtest during the 2007-2009 Global Financial Crisis" width="620" />
</p>

**Figure 5.** High-dimensional multi-asset allocation on `UltraDiv35_2015_2023` (35 assets, Long-Only): GA (`+19.76%` p.a., Sharpe `0.831`, Sortino `0.983`, turnover `0.334`) versus Max Sharpe (`+10.84%`, Sharpe `0.750`, turnover `0.613`) and Min Variance (`+3.09%`, Sharpe `0.212`).

<p align="center">
  <img src="figures/05_ultradiv35_2015_2023.png" alt="Figure 5: Ultra-diversified 35-asset backtest and weight allocations (2015-2023)" width="620" />
</p>

Across all 159 scenarios, the genetic algorithm achieves the highest median annualized return (`9.73%`), Sharpe ratio (`0.528`), Sortino ratio (`0.587`), and Calmar ratio (`0.333`), while delivering strictly lower rebalancing turnover than SLSQP Maximum Sharpe in `94.3%` of scenarios (`150/159`; median `0.138` vs `0.313`) and than Minimum Variance in `89.9%` (`143/159`; median `0.297`). Pairwise Sharpe win rates stand at `66.0%` against Minimum Variance (`66.7%` on Sortino) and `50.3%` against Maximum Sharpe (`50.9%` on Sortino). Outperformance is strongest in bull markets (`0.909` vs `0.833`), crisis periods (`0.651` vs `0.562`), high-dimensional multi-asset universes, and Long/Short scenarios (`n = 14`, median Sharpe `0.670` vs `0.432` for Max Sharpe, with turnover `0.181` vs `0.435`). Conversely, Minimum Variance systematically maintains lower volatility (`12.56%`) and shallower drawdowns (`-22.85%`), and Maximum Sharpe retains a modest edge in pure bear-market equity subsets (`0.230` vs `0.191`) and commodities (`0.222` vs `0.149`).

## Repository layout

- `main.py`: Numba-compiled genetic evolution loop (`evolve_population`), single-scenario walk-forward backtest engine (`run_backtest`), and four-panel performance/allocation chart generator.
- `genetic_algorithm/`: continuous genetic operators compiled with Numba (`fitness.py`, `crossover.py`, `mutation.py`, `repair.py`).
- `market_data.py`: log-return computation, Ledoit-Wolf shrinkage covariance estimation, and dual-EMA expected return estimation.
- `financial_indicators.py`: Numba-accelerated portfolio variance, $`L_1`$ turnover, empirical skewness/excess kurtosis, and diversification ratio.
- `classic_optimization.py`: benchmark solvers — projected Newton-Raphson minimum variance (`newton_raphson_variance`) and constrained SLSQP maximum Sharpe (`max_sharpe`).
- `config.py`: centralized hyperparameters for the genetic algorithm, lookback/rebalancing windows, moment preferences, transaction costs, and position bounds.
- `test_scenarios.py` and `general_tests.py`: catalog of 159 multi-asset/multi-regime backtest scenarios and parallel batch runner (`ProcessPoolExecutor`) computing performance metrics, CSV summaries, and scenario charts.
- `methodology.md`: complete mathematical formulation, operator specification, and implementation notes (English and French).
- `docs/report.pdf`: full academic project report (in French).
- `figures/`: curated numbered figures referenced in the documentation (`01_ga_workflow.svg` and `02_` to `05_`).
- `backtest_results/`: full archived outputs across the three tested hyperparameter configurations (`test_complet_1`, `test_complet_2`, `test_complet_3`), each containing 159 scenario charts, `resultats.csv`, and LaTeX summary tables.

## Usage

```bash
pip install -r requirements.txt
python main.py
python general_tests.py
```

`main.py` runs a single walk-forward backtest on the ticker list and dates configured in `config.py`, downloading historical close prices via `yfinance`. `general_tests.py` executes the full 159-scenario benchmark suite in parallel and writes CSV summaries and charts to `figure/`. Precomputed outputs for all three hyperparameter configurations are already archived in `backtest_results/`.

## References

- Briec, W., Kerstens, K. and Jokung, O. (2007). Mean-variance-skewness portfolio performance gauging: a general shortage function and dual approach. *Management Science*, 53(1), 135-149.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the $`1/N`$ portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Eshelman, L. J. and Schaffer, J. D. (1993). Real-coded genetic algorithms and interval-schemata. In *Foundations of Genetic Algorithms*, Vol. 2, 187-202. Morgan Kaufmann.
- Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
- Harvey, C. R., Liechty, J. C., Liechty, M. W. and Müller, P. (2010). Portfolio selection with higher moments. *Quantitative Finance*, 10(5), 469-485.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.
