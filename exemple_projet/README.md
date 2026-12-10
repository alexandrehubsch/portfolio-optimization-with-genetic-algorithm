# Calibration of Power-Law SSVI Implied Volatility Surface to Deribit Options Data and Extraction of Risk-Neutral Terminal Density

I fitted implied volatilities, derived from an arbitrage-free SSVI model, to current Deribit BTC option data, while imposing static no-arbitrage constraints. Two methods were employed to extract risk-neutral terminal densities from the surface; the Durrleman (2005) formula as well as central finite differences (Breeden & Litzenberger, 1978). These were then compared to raw market quote differentiation as well as the ATM lognormal benchmark.

## Methods

All calculations were performed in terms of forward log-moneyness, $k = \ln(K/F_T)$, and total implied variance, $w(k,T)=\sigma_{\text{imp}}^{2}(k,T)\cdot T$, where all prices are evaluated under the absence of discounting ($D(T)=1$). For each time horizon, we determined the ATM total variance $\theta_T=w(0,T)$ through linear interpolation at $k=0$ and cumulative max projection to ensure that $\theta_T$ was increasing with time. Therefore, our entire surface is defined over three global parameters ($\rho$, $\eta$, $\gamma$):

$$w(k,\theta_T)=\frac{\theta_T}{2}\left[1+\rho\varphi(\theta_T)\cdot k + \sqrt{\left[\varphi(\theta_T)\cdot k+\rho\right]^2+1-\rho^2}\right],\qquad \varphi(\theta)=\frac{\eta}{\theta^\gamma(1+\theta)^{1-\gamma}}.$$

These parameters were estimated using least-squares estimation of implied volatility using SLSQP optimization, subject to $\gamma \in (0,\frac{1}{2}]$ and $\eta(1+|\rho|) \leq 2$ (split into the two smooth inequalities $\eta(1+\rho) \leq 2$ and $\eta(1-\rho) \leq 2$ for SLSQP). Together with $\partial_T \theta_T \geq 0$, these constraints prevent both calendar arbitrage ($\partial_T w \geq 0$) and butterfly arbitrage ($g(k) \geq 0$).
These conditions have been shown to be sufficient to preclude both forms of arbitrage (Gatheral and Jacquier, 2014), which were confirmed through numerical verification after fitting the model on the domain $[-1.5, 1.5]$.

Modeling assumptions:
- The implied volatility reference extracted from Deribit `mark_iv` is smoothed by the exchange's internal model. Fit errors against raw bid/ask implied volatilities would be larger.
- A global three-parameter power-law SSVI surface is parsimonious and therefore cannot match very short-dated curvature, leaving residuals around 2 volatility points at the shortest expiry.
- We assume zero interest rates ($D(T) = 1$) and use a continuous 365-day year count.

Full mathematical derivations and implementation details are in [methodology.md](methodology.md) (English and French).

## Results

Snapshot: Deribit BTC options, `2026-12-03 20:23 UTC` (`data/btc_options_20261203_2023.csv`), filtered to 342 liquid out-of-the-money options across 8 expiries (`7.5` to `294.5` days; 0 expiries required monotonicity adjustment on $\theta_T$).

| Metric | Value |
| --- | --- |
| Calibrated parameters $(\rho, \eta, \gamma)$ | $(-0.4652,\; 1.3394,\; 0.4659)$ |
| No-arbitrage bound $\eta(1 + \|\rho\|)$ (limit 2.0) | `1.9624` |
| Overall implied volatility RMSE | `1.71` vol pts |
| Shortest expiry RMSE (`2026-12-11`, `7.5` days) | `2.04` vol pts |
| Butterfly check $\min_k g(k)$ on $[-1.5, 1.5]$ | `0.2693` ($\geq 0$) |
| Calendar check $\min \Delta_T w(k, T)$ on $[-1.5, 1.5]$ | `0.00448` ($\geq 0$) |
| Raw Breeden-Litzenberger (`T = 21.5` days, 39 strikes) | `5/37` negative points ($\min q = -1.05 \times 10^{-5}$) |
| SSVI density integral / $\mathbb{E}^{\mathbb{Q}}[S_T]$ ($F_T = 52\,253$ USD) | `0.9935` / `52,161` USD |
| Max discrepancy between FD (method A) and Durrleman (method B) | `2.61e-10` |
| Downside tail $\mathbb{Q}(S_T < 0.8 F_T)$: SSVI vs ATM lognormal | `12.06%` vs `11.59%` |

**Figure 1.** Market implied volatility smiles (`mark_iv`) and global SSVI fit across six maturities.

![Figure 1: BTC implied volatility smiles and SSVI fit](figures/01_ssvi_smiles.png)

**Figure 2.** Slowly rotating 3D calibrated SSVI implied volatility surface overlaid with Deribit market quotes.

![Figure 2: Animated 3D calibrated SSVI implied volatility surface](figures/02_ssvi_surface_3d.gif)

**Figure 3.** Numerical static arbitrage verification on $k \in [-1.5, 1.5]$: non-crossing total variance slices $w(k, T)$ (left) and positive Durrleman function $g(k) \geq 0$ (right).

![Figure 3: Calendar and butterfly static arbitrage checks](figures/03_arbitrage_checks.png)

**Figure 4.** Direct non-uniform Breeden-Litzenberger differentiation of raw Deribit mid quotes versus SSVI (left), and smooth SSVI density (Durrleman vs finite differences) against the ATM lognormal benchmark at $T = 21.5$ days (right).

![Figure 4: Risk-neutral density extraction from raw quotes versus SSVI and ATM lognormal](figures/04_risk_neutral_density.png)

**Figure 5.** Risk-neutral log-return densities $p_T(k)$ across expiries (left) and term structure of $\mathbb{Q}(S_T < 0.8 F_T)$ under SSVI versus ATM lognormal (right).

![Figure 5: Risk-neutral log-return densities and 20% downside tail probability across expiries](figures/05_term_structure_densities.png)

Direct non-uniform second differentiation of raw Deribit mid quotes at $T = 21.5$ days produces oscillations and 5 negative density values out of 37 interior strikes. Differentiating the calibrated SSVI surface removes these oscillations while preserving the negative skew ($\rho = -0.4652$) across maturities. At short expiries ($T \leq 21$ days), the skew raises $\mathbb{Q}(S_T < 0.8 F_T)$ above the ATM lognormal benchmark; at longer horizons ($T \geq 56$ days), the right-shifted mode and heavy deep-downside tail reduce probability mass around $-20\%$ relative to the lognormal approximation.

## Repository layout

- `model.py`: pure vectorized NumPy/SciPy functions for Black pricing, SSVI surface and analytical derivatives, Durrleman function, uniform and non-uniform Breeden-Litzenberger densities, ATM variance curve, SLSQP calibration, and arbitrage checks.
- `main.py`: Deribit snapshot download/caching, option chain cleaning, calibration, numerical arbitrage checks, density extraction, and figure generation.
- `plots.py` and `paper.mplstyle`: Matplotlib publication figures with LaTeX rendering.
- `test_model.py`: 13 `pytest` unit tests checking mathematical invariants (Black bounds, finite-difference derivative checks, Durrleman flat-smile limit, butterfly and calendar arbitrage checks, $4\varepsilon/h^2$ noise amplification, martingale moments, and synthetic parameter recovery).
- `methodology.md`: mathematical background and implementation specification (English and French).
- `data/` and `figures/`: cached Deribit snapshot (`72 KB`) and 5 numbered figures (`01_` to `05_`, including the animated 3D surface GIF).

## Usage

```bash
pip install -r requirements.txt
pytest test_model.py -v
python main.py
```

`main.py` reuses the latest `data/btc_options_*.csv` snapshot when present; remove the CSV in `data/` to pull a fresh snapshot from the public Deribit API. Figures use LaTeX rendering (`text.usetex: True` in `paper.mplstyle`) when a local LaTeX distribution is available, and fall back to Matplotlib's mathtext otherwise.

## References

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621-651.
- Durrleman, V. (2005). *From implied to spot volatilities*. PhD thesis, Princeton University.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59-71.
- Kellerer, H. G. (1972). Markov-Komposition und eine Anwendung auf Martingale. *Mathematische Annalen*, 198(2), 99-122.
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469-480.
