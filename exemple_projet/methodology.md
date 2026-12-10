# Methodology

*English version below, followed by the French version ([Version française](#méthodologie)).*

The objective of this project is to reconstruct, from a snapshot of European Bitcoin options listed on Deribit, the risk-neutral probability distribution of the future price $S_T$ at a given expiry $T$. In undiscounted prices ($D(T) = 1$, so that the forward satisfies $F_T = \mathbb{E}^{\mathbb{Q}}[S_T]$), the price of a call with strike $K$ is $C(K, T) = \mathbb{E}^{\mathbb{Q}}[(S_T - K)^+]$ and fully determines the risk-neutral density $q$ of $S_T$ under $\mathbb{Q}$ via the formula of Breeden and Litzenberger (1978):

$$q(K) = \frac{\partial^2 C}{\partial K^2}(K, T).$$

Having this density makes it possible to read directly from the options market the asymmetry (*skew*) and the weight of the distribution tails that at-the-money volatility ignores, for example via the risk-neutral probability of a drop greater than $20\%$, $\mathbb{Q}(S_T < 0.8\,F_T)$, compared against a Black lognormal distribution with the same ATM variance. In practice, applying this second differentiation directly to market quotes fails: Deribit only lists a finite number of irregularly spaced strikes contaminated by quoting noise $\varepsilon$ (bid/ask spread, tick size), which finite differences amplify as $4\varepsilon / h^2$ (section 3.2) to the point of producing large oscillations and negative densities ($q < 0$), synonymous with butterfly arbitrage (section 6.1).

To regularize the problem without introducing static arbitrage across strikes or across expiries, we work in forward log-moneyness $k = \ln(K / F_T)$ and total implied variance $w(k, T) = \sigma_{\text{imp}}^2(k, T)\,T$, and we fit the surface globally with the power-law SSVI (*Surface Stochastic Volatility Inspired*) model of Gatheral and Jacquier (2014). Starting from the at-the-money total variance curve $\theta_T = w(0, T)$ interpolated from the market, the entire surface depends on only three parameters $(\rho, \eta, \gamma)$:

$$w(k, \theta_T) = \frac{\theta_T}{2}\left(1 + \rho\,\varphi(\theta_T)\,k + \sqrt{\big(\varphi(\theta_T)\,k + \rho\big)^2 + 1 - \rho^2}\right), \qquad \varphi(\theta) = \frac{\eta}{\theta^{\gamma}(1 + \theta)^{1 - \gamma}}.$$

The explicit conditions $\partial_T \theta_T \geq 0$, $\gamma \in (0, \tfrac{1}{2}]$, and $\eta(1 + |\rho|) \leq 2$, enforced directly during constrained least-squares calibration (`SLSQP`), are analytically sufficient to exclude both calendar arbitrage ($\partial_T w \geq 0$) and butterfly arbitrage ($g(k) \geq 0$ in the sense of Durrleman, section 4.3). Once the surface is calibrated, the risk-neutral density $q(K)$ is extracted via two independent routes that must agree: analytically through Durrleman's function $g(k)$ and the closed-form SSVI derivatives,

$$q(K) = \frac{g(k)}{K\sqrt{2\pi\,w(k)}}\exp\!\left(-\frac{d_2(k)^2}{2}\right), \qquad d_2(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2},$$

and numerically by central finite differences on the theoretical Black prices implied by $w(k, \theta_T)$. We then verify on the resulting density positivity $q \geq 0$, normalization $\int_0^{+\infty} q(K)\,\mathrm{d}K = 1$, and the martingale condition $\int_0^{+\infty} K\,q(K)\,\mathrm{d}K = F_T$. This note presents the mathematical framework and short proofs (sections 1 to 4), then details the vectorized Python implementation, post-calibration checks on Deribit data, and the unit test suite (sections 5 to 7).

## 1. Mathematical framework

### 1.1 Black formula

The price of a European call is given by the risk-neutral valuation formula:

$$C(K, T) = D(T)\, \mathbb{E}^{\mathbb{Q}}\big[(S_T - K)^+\big]$$

where $D(T)$ is the discount factor and $\mathbb{Q}$ is the risk-neutral measure. The forward price is given by:

$$F_T = \mathbb{E}^{\mathbb{Q}}[S_T]$$

This requires knowing the distribution of $S_T$ under $\mathbb{Q}$ in order to compute the expectation.

In this project, the forward of each expiry is given and interest rates are zero. We therefore work in undiscounted prices (i.e., $D(T) = 1$).

Black's formula (the Black-Scholes model expressed on the forward) assumes that $\ln(S_T/F_T)$ follows a normal distribution with variance $\sigma^2 T$:

$$C_{\text{Black}}(F_T, K, \sigma, T) = F_T\, N(d_1) - K\, N(d_2), \qquad d_{1,2} = \frac{\ln(F_T/K) \pm \tfrac{1}{2} \sigma^2 T}{\sigma\sqrt{T}},$$

where $N$ is the cumulative distribution function of the standard normal distribution $\mathcal{N}(0, 1)$.

### 1.2 Implied volatility

The vega $\mathcal{V} = F_T\,N'(d_1)\sqrt{T}$ is strictly positive (for $F_T, T > 0$), so $\sigma \mapsto C_{\text{Black}}(F_T, K, \sigma, T)$ is strictly increasing: to every arbitrage-free market price corresponds a unique implied volatility $\sigma_{\text{imp}}(K, T)$. If the assumptions of the Black model held, this volatility would be constant. It is not on any market. For a fixed expiry $T$, the curve $K \mapsto \sigma_{\text{imp}}(K, T)$ forms a smile (or a skew when asymmetry dominates), and the surface $(K, T) \mapsto \sigma_{\text{imp}}(K, T)$ constitutes the implied volatility surface.

Deribit publishes an implied volatility per option (`mark_iv`, in percent). The code therefore never inverts the Black formula.

### 1.3 Dimensionless variables

We set $$k = \ln(K / F_T), \qquad w(k, T) = \sigma_{\text{imp}}^2(k, T)\, T$$ as the forward log-moneyness and total implied variance. Thus $d_{1,2} = -k/\sqrt{w} \pm \sqrt{w}/2$, and the normalized price $c = C/F_T$ depends only on $(k, w)$:

$$c(k, w) = N(d_1) - e^{k}\, N(d_2).$$

Note that with $\partial_w d_1 = \frac{k}{2 w^{3/2}} + \frac{1}{4\sqrt w}$ and $\partial_w d_2 = \frac{k}{2 w^{3/2}} - \frac{1}{4\sqrt w}$,

$$\frac{\partial c}{\partial w} = N'(d_1)\, \partial_w d_1 - e^{k} N'(d_2)\, \partial_w d_2 = N'(d_1)\big(\partial_w d_1 - \partial_w d_2\big) = \frac{N'(d_1)}{2\sqrt w} > 0.$$

At fixed $k$, the normalized price is strictly increasing in $w$.

## 2. Static arbitrage

A static arbitrage is a portfolio of options and forwards, set up today and never rebalanced, that costs nothing and whose payoff is non-negative, and strictly positive with non-zero probability. A surface that admits one cannot be used for pricing.

### 2.1 Kellerer's theorem

Any family of integrable probability measures $(\tilde{\mu}_T)_{T \geq 0}$ that is increasing in convex order — that is, satisfying $T \mapsto \int \phi\,\mathrm{d}\tilde{\mu}_T$ non-decreasing for every convex function $\phi$ — is realized as the marginal distributions of a martingale.

### 2.2 Sufficient condition for a surface $C(K,T)$ to be arbitrage-free

> Checking the absence of butterfly arbitrage and calendar arbitrage (in addition to boundary conditions) is sufficient to guarantee that a surface $C(K,T)$ is free of static arbitrage.

*Proof sketch.* A surface is free of static arbitrage if and only if there exists a non-negative martingale $(M_T)_{T \geq 0}$ (representing $S_T/F_T$) such that $C(K,T) = F_T\,\mathbb{E}^{\mathbb{Q}}\big[(M_T - K/F_T)^+\big]$.
Let us therefore show that the absence of butterfly and calendar arbitrage implies the existence of such a martingale, which immediately rules out any arbitrage.

- Butterfly arbitrage. At fixed $T$, the absence of butterfly arbitrage ensures the convexity of $K \mapsto C(K,T)$ (a portfolio long $\lambda$ calls at $K_1$, long $(1-\lambda)$ calls at $K_2$, and short $1$ call at $\lambda K_1 + (1-\lambda)K_2$ has a non-negative terminal payoff by convexity of $K \mapsto (x-K)^+$, hence a non-negative initial cost $\lambda C(K_1,T) + (1-\lambda)C(K_2,T) - C(\lambda K_1 + (1-\lambda)K_2, T) \geq 0$) and the boundary conditions guarantee, by Breeden-Litzenberger, that there exists a random variable $S_T \geq 0$ with law $\mu_T$ satisfying $\int_0^{+\infty} \mu_T(\mathrm{d}x) = 1$ and $\mathbb{E}^{\mu_T}[S_T] = F_T$, such that $\mathbb{E}^{\mu_T}[(S_T - K)^+] = C(K,T)$ for all $K \geq 0$. We denote by $\tilde{\mu}_T$ the normalized distribution.

- Calendar arbitrage. The absence of calendar arbitrage ensures that $T \mapsto \int_0^{+\infty} (x - e^k)^+\,\tilde{\mu}_T(\mathrm{d}x)$ is non-decreasing for every $k \in \mathbb{R}$ (at fixed log-moneyness $k$, this integral equals the normalized price $c(k,T) = C(F_T e^k, T)/F_T$, which must increase with $T$ to prevent any calendar arbitrage), a property that extends to every convex function on $\mathbb{R}_+$ by approximation. Kellerer's theorem then guarantees the existence of a martingale $(M_T)_{T \geq 0}$ with marginals $\tilde{\mu}_T$, which concludes the proof.

### 2.3 Durrleman condition

At fixed $T$, let $w' = \partial_k w$ and $w'' = \partial_k^2 w$ denote the derivatives with respect to log-moneyness $k = \ln(K/F_T)$.

> **Durrleman criterion (2005).** In terms of total implied variance $w(k, T)$, the convexity condition $\partial_K^2 C(K,T) \geq 0$ (absence of butterfly arbitrage) is equivalent to $g(k) \geq 0$ for all $k \in \mathbb{R}$, where
> $$g(k) = \left(1 - \frac{k\, w'(k)}{2\, w(k)}\right)^2 - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{w''(k)}{2}.$$

The risk-neutral density $p(k) = K\,\partial_K^2 C(K, T)$ of the log-return $X = \ln(S_T / F_T)$ then writes directly:

$$p(k) = \frac{g(k)}{\sqrt{2\pi\, w(k)}} \exp\!\left(-\frac{d_2(k)^2}{2}\right), \qquad d_2(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2}.$$

When $w$ is constant in $k$, we have $w' = w'' = 0$ and thus $g \equiv 1$. Since $d_2(k)^2 = (k + w/2)^2 / w$, the expression for $p(k)$ reduces to

$$p(k) = \frac{1}{\sqrt{2\pi w}} \exp\!\left(-\frac{(k + w/2)^2}{2w}\right),$$

which is the density of $\mathcal{N}(-w/2, w)$: we recover the exact lognormal distribution of the Black model. In practice, the arbitrage checker evaluates $g$ on a fine grid of $k$ and checks numerically that $\min_k g(k) \geq 0$.

## 3. Risk-neutral density

### 3.1 Breeden-Litzenberger formula

> **Breeden-Litzenberger formula (1978).** In the absence of discounting ($D(T) = 1$), the risk-neutral probability density $q$ of $S_T$ under $\mathbb{Q}$ is given by the second derivative of the call price with respect to strike:
> $$q(K) = \frac{\partial^2 C}{\partial K^2}(K, T).$$

*Proof.* Let $q$ be the density of $S_T$ under $\mathbb{Q}$. In undiscounted prices, the European call price writes:

$$C(K, T) = \int_K^{+\infty} (s - K)\, q(s)\, \mathrm{d}s.$$

Since the integrand vanishes at $s = K$, differentiation under the integral sign gives:

$$\frac{\partial C}{\partial K}(K, T) = -\int_K^{+\infty} q(s)\, \mathrm{d}s = -\mathbb{Q}(S_T > K).$$

Differentiating a second time with respect to $K$ yields $q(K) = \partial_K^2 C(K, T)$ directly.

In the presence of discounting ($D(T) \neq 1$), the relation writes more generally $q(K) = D(T)^{-1}\,\partial_K^2 C(K, T)$. This result has the major advantage of being independent of any parametric model. Its limitation is practical, however: the formula requires a continuum of smooth prices, whereas the market only provides a few dozen noisy strikes per expiry. This is precisely what justifies differentiating the calibrated SSVI surface rather than raw quotes.

### 3.2 Instability on raw data and numerical density calculation

On a discrete, non-uniform market grid $K_0 < K_1 < \dots < K_{n-1}$, the second derivative at interior point $K_i$ is approximated by a three-point finite difference:

$$q_{\text{raw}}(K_i) = \frac{2}{K_{i+1} - K_{i-1}}\left(\frac{C(K_{i+1}, T) - C(K_i, T)}{K_{i+1} - K_i} - \frac{C(K_i, T) - C(K_{i-1}, T)}{K_i - K_{i-1}}\right).$$

If observed prices are contaminated by market noise $\tilde{C}(K_i, T) = C(K_i, T) + \varepsilon_i$ with $|\varepsilon_i| \leq \varepsilon$ (bid/ask spread, tick size, asynchronicity), a typical spacing $h$ amplifies the error in the second derivative up to:

$$\left|\frac{\tilde{C}(K + h) - 2\,\tilde{C}(K) + \tilde{C}(K - h)}{h^2} - \frac{C(K + h) - 2\,C(K) + C(K - h)}{h^2}\right| \leq \frac{4\,\varepsilon}{h^2}.$$

Second differentiation is therefore an ill-posed problem: a small quoting error is enough to produce strong oscillations and negative values ($q_{\text{raw}} < 0$), a phenomenon demonstrated experimentally on raw Deribit quotes in section 6.1.

Once the SSVI surface is calibrated, two independent methods allow $q(K)$ to be evaluated cleanly:

- Method A (finite differences). On a uniform strike grid of step $h$, we evaluate theoretical prices $C(K_i, T)$ via the Black formula from the SSVI total variance $w(k_i, T)$, then approximate the second derivative by central difference:

$$q(K_i) \approx \frac{C(K_{i+1}, T) - 2\,C(K_i, T) + C(K_{i-1}, T)}{h^2}.$$

- Method B (analytical). Starting from the density $p(k)$ of the log-return $X = \ln(S_T / F_T)$ obtained via Durrleman's formula (section 2.3), a change of variable on $S_T = F_T e^X$ directly gives:

$$q(K) = p\big(\ln(K / F_T)\big)\,\frac{\mathrm{d}}{\mathrm{d}K}\ln(K / F_T) = \frac{p\big(\ln(K / F_T)\big)}{K}.$$

Both methods must coincide up to discretization error. Method B has the advantage of not depending on any step size $h$, while Method A remains general and applicable to any pricing model.

### 3.3 Consistency checks

Any valid risk-neutral density must satisfy three fundamental properties:

$$q(K) \geq 0 \quad (\forall K > 0), \qquad \int_0^{+\infty} q(K)\, \mathrm{d}K = 1, \qquad \int_0^{+\infty} K\, q(K)\, \mathrm{d}K = F_T.$$

The third equality expresses the martingale property $\mathbb{E}^{\mathbb{Q}}[S_T] = F_T$. On a necessarily truncated numerical grid, these two integrals only equal $1$ and $F_T$ to within a few $10^{-3}$. In practice, a grid covering the interval $\pm 6\sqrt{\theta_T}$ in log-moneyness $k$ (about six standard deviations of $\ln(S_T / F_T)$) makes the probability mass lost in the tails negligible.

### 3.4 Lognormal benchmark

To isolate the information carried by the smile beyond the volatility level alone, we compare the extracted density $q$ against the Black lognormal density constructed from the ATM total variance $w_{\text{ATM}} = \sigma_{\text{ATM}}^2 T$ alone:

$$q_{\text{LN}}(K) = \frac{1}{K\sqrt{2\pi\, w_{\text{ATM}}}} \exp\!\left(-\frac{\big(\ln(K / F_T) + w_{\text{ATM}}/2\big)^2}{2\, w_{\text{ATM}}}\right).$$

The gap between $q$ and $q_{\text{LN}}$ directly measures the effect of asymmetry (skew) and tail heaviness. We summarize this gap with a readable indicator: the risk-neutral probability of a drop greater than $20\%$, namely $\mathbb{Q}(S_T < 0.8\,F_T)$, evaluated under each of the two densities.

## 4. Arbitrage-free surface modeling: from SVI to SSVI

The previous sections pose the exact problem to be solved: to extract a usable risk-neutral density via Breeden-Litzenberger or Durrleman (section 3), it is essential to have a continuous total variance surface $w(k, T)$ that fits discrete market quotes while guaranteeing the absence of static arbitrage — namely neither butterfly arbitrage nor calendar arbitrage (section 2).

### 4.1 Historical approach: raw SVI and its limitations

To smooth a smile at fixed expiry $T$, the standard parameterization introduced by Gatheral (2004) is SVI (*Stochastic Volatility Inspired*), which describes total implied variance using five parameters $(a, b, \rho, m, \sigma)$:

$$w(k) = a + b\left(\rho\,(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right).$$

This hyperbola is asymptotically affine in the wings (slopes $-b(1 - \rho)$ as $k \to -\infty$ and $b(1 + \rho)$ as $k \to +\infty$), which satisfies Lee's (2004) moment formula: without arbitrage, $w(k)/|k| \leq 2$ as $|k| \to +\infty$.

However, raw SVI is poorly suited to building a complete arbitrage-free surface:

- each expiry is calibrated independently with five parameters ($60$ parameters for $12$ maturities), with no guarantee that two adjacent slices do not cross (calendar arbitrage);
- the butterfly no-arbitrage conditions on $(a, b, \rho, m, \sigma)$ admit no simple analytical characterization, preventing them from being cleanly enforced during optimization.

### 4.2 Moving to the SSVI model

To remove both obstacles, Gatheral and Jacquier (2014) parameterize the surface globally from the ATM total variance curve $\theta_T = w(0, T)$, directly observable on the market:

$$w(k, \theta_T) = \frac{\theta_T}{2}\left(1 + \rho\, \varphi(\theta_T)\, k + \sqrt{\big(\varphi(\theta_T)\, k + \rho\big)^2 + 1 - \rho^2}\right),$$

where $\rho \in (-1, 1)$ controls asymmetry ($\rho < 0$ for a downside skew, $\rho > 0$ for an upside skew, common on Bitcoin) and $\varphi(\theta) > 0$ governs curvature as a function of variance level. At $k = 0$, one immediately checks $w(0, \theta_T) = \theta_T$.

We adopt the power-law form of Gatheral and Jacquier (2014):

$$\varphi(\theta) = \frac{\eta}{\theta^{\gamma}\,(1 + \theta)^{1 - \gamma}}, \qquad \eta > 0, \quad \gamma \in \left(0, \tfrac{1}{2}\right],$$

which reproduces the strong curvature of short-dated smiles ($\varphi(\theta) \approx \eta\,\theta^{-\gamma}$) and their flattening at long maturities ($\varphi(\theta) \approx \eta / \theta$). Once $\theta_T$ is estimated, the entire surface depends only on three global parameters $(\rho, \eta, \gamma)$, which strongly stabilizes calibration.

At fixed maturity, setting $\varphi = \varphi(\theta)$, $z = \varphi k + \rho$, and $R = \sqrt{z^2 + 1 - \rho^2}$, the derivatives required by Durrleman's criterion (section 2.3) are obtained in closed form:

$$w'(k) = \frac{\theta\varphi}{2}\left(\rho + \frac{z}{R}\right), \qquad w''(k) = \frac{\theta\varphi^2}{2}\cdot\frac{1 - \rho^2}{R^3} > 0.$$

Each SSVI slice is thus strictly convex in $k$, with two direct consequences:

- **Wing behavior.** Since $z/R \to \pm 1$ as $k \to \pm\infty$, the limiting slopes equal $\frac{\theta\varphi}{2}(1 + \rho)$ on the right and $-\frac{\theta\varphi}{2}(1 - \rho)$ on the left; Lee's bound ($|w'| \leq 2$) therefore imposes the necessary condition $\theta\varphi(\theta)\,(1 + |\rho|) \leq 4$.
- **Strict positivity.** The vanishing $w'(k) = 0$ is equivalent to $z = -\rho$ ($R = 1$), reached at $k^* = -2\rho / \varphi$, whence:

$$\min_{k \in \mathbb{R}} w(k, \theta) = \theta\,(1 - \rho^2) > 0$$

whenever $\theta > 0$ and $|\rho| < 1$. Total variance therefore never vanishes (which avoids any division by zero in $g(k)$).

### 4.3 Analytical no-arbitrage conditions

The decisive advantage of SSVI over SVI is that both static no-arbitrage conditions of section 2 translate directly into explicit constraints on $(\theta_T, \rho, \eta, \gamma)$, without point-by-point checks during optimization.

#### Calendar arbitrage

Since the normalized price $c(k, w)$ is strictly increasing in $w$ at fixed $k$ (section 1.3), the calendar condition $T \mapsto c(k, T)$ non-decreasing (section 2.2) is equivalent to $\partial_T w(k, T) \geq 0$ for all $k \in \mathbb{R}$ (non-crossing of slices).

> **Theorem 4.1 (Gatheral and Jacquier, 2014).** The SSVI surface is free of calendar arbitrage if and only if:
> 1. $\partial_T \theta_T \geq 0$ for all $T \geq 0$;
> 2. for all $\theta > 0$,
> $$0 \leq \partial_\theta\big(\theta\varphi(\theta)\big) \leq \frac{1}{\rho^2}\left(1 + \sqrt{1 - \rho^2}\right)\varphi(\theta).$$

*Verification for the power law.* Since $\theta\varphi(\theta) = \eta\left(\frac{\theta}{1 + \theta}\right)^{1-\gamma}$ is increasing in $\theta$ (as $1 - \gamma > 0$), its derivative satisfies:

$$\partial_\theta\big(\theta\varphi(\theta)\big) = \frac{(1 - \gamma)\,\varphi(\theta)}{1 + \theta} \leq \varphi(\theta) \leq \frac{1}{\rho^2}\left(1 + \sqrt{1 - \rho^2}\right)\varphi(\theta),$$

with the last inequality always holding for $|\rho| < 1$ (the bound being infinite at $\rho = 0$). Condition 2 is therefore automatically satisfied. Only condition 1 remains on the data: on real markets, where noise or a dated event may violate monotonicity, we enforce $\theta_{T_i} \leftarrow \max_{j \leq i} \theta_{T_j}$ by cumulative maximum (reporting the number of adjusted expiries).

#### Butterfly arbitrage

> **Theorem 4.2 (Gatheral and Jacquier, 2014).** The SSVI surface is free of butterfly arbitrage if, for all $\theta > 0$,
> $$\theta\varphi(\theta)\,(1 + |\rho|) < 4 \qquad \text{and} \qquad \theta\varphi(\theta)^2\,(1 + |\rho|) \leq 4.$$

This condition is sufficient (not necessary), and its first inequality directly strengthens Lee's bound from section 4.2.

*Reduction for the power law.* For $\gamma \in (0, \tfrac{1}{2}]$, we have $\theta/(1 + \theta) < 1$ and $1 - 2\gamma \geq 0$, whence $\theta\varphi(\theta) < \eta$ and:

$$\theta\varphi(\theta)^2 = \eta^2\, \theta^{1 - 2\gamma}(1 + \theta)^{2\gamma - 2} \leq \frac{\eta^2}{1 + \theta} \leq \eta^2.$$

Whenever $\eta(1 + |\rho|) \leq 2$, it follows immediately that $\theta\varphi(\theta)\,(1 + |\rho|) < 2 < 4$ and $\theta\varphi(\theta)^2\,(1 + |\rho|) \leq \frac{4}{1 + |\rho|} \leq 4$, which satisfies both inequalities of the theorem.

> **Summary.** Whenever $\gamma \in (0, \tfrac{1}{2}]$, $\eta(1 + |\rho|) \leq 2$, and $T \mapsto \theta_T$ is non-decreasing, the SSVI surface is analytically guaranteed to be free of static arbitrage (neither butterfly nor calendar). These are precisely the constraints enforced during calibration.

## 5. Python implementation and calibration pipeline

To translate the theoretical framework above into code rigorously, we build a Python processing pipeline structured around strict separation between pure numerical computation, data handling, and visualization. All mathematical calculations rely on `numpy` and `scipy` in vectorized form (with no Python loops over strikes).

### 5.1 Modular architecture

The project is organized into four modules with distinct responsibilities:

- `model.py` gathers pure functions exclusively (no disk I/O, no network calls, no plotting), taking and returning floats or `numpy.ndarray` arrays: Black pricing, SSVI parameterization and analytical derivatives, Durrleman criterion, risk-neutral densities, $\theta_T$ curve, SLSQP calibration, and arbitrage checks.
- `main.py` orchestrates the full pipeline: downloading or reloading the Deribit snapshot, cleaning the option chain (`pandas`), estimating $\theta_T$, calibrating $(\rho, \eta, \gamma)$, running numerical arbitrage checks, and extracting densities.
- `plots.py` generates the diagnostic and analysis figures with `matplotlib` and the `paper.mplstyle` stylesheet (LaTeX rendering enabled via `text.usetex: True`).
- `test_model.py` automatically validates via `pytest` the mathematical invariants established in sections 1 to 4 as well as parameter recovery on synthetic data.

### 5.2 Data acquisition and preprocessing (`main.py`)

Market data preparation is split into four successive functions:

1. **Download (`download_deribit_snapshot`).** Quotes are queried from Deribit's public endpoint `public/get_book_summary_by_currency?currency=BTC&kind=option` (no API key) using `urllib.request` and `json`. If the `"result"` field is missing or empty, a `RuntimeError` is raised without falling back to synthetic data. The response is converted into a `pandas.DataFrame` keeping only `instrument_name`, `mark_iv`, `underlying_price`, `bid_price`, `ask_price`, `open_interest`, and `creation_timestamp`.
2. **Local caching (`load_or_download_snapshot`).** To guarantee reproducibility of experiments, the script first looks for existing `data/btc_options_*.csv` files and reloads the most recent one. If none exists, it downloads a snapshot, timestamps it in UTC from the maximum of `creation_timestamp` (`pd.to_datetime(..., unit="ms", utc=True)`), and saves it in `data/`.
3. **Contract decoding (`parse_instrument_names`).** Each Deribit label (of the form `BTC-26MAR27-40000-C`) is split on `"-"` (`str.split("-", expand=True)`) to extract the expiry date set at 08:00 UTC (`pd.to_datetime(..., format="%d%b%y", utc=True) + pd.Timedelta(hours=8)`), the float `strike`, and the `option_type` (`"C"` or `"P"`).
4. **Variable computation and filtering (`clean_option_chain`).** Time to maturity $T$ is computed as the difference between expiry and `creation_timestamp` in 365-day years (Bitcoin trades continuously without a business-day calendar). We then define $F_T =$ `underlying_price`, $k = \ln(K / F_T)$, $\sigma_{\text{imp}} =$ `mark_iv` $/ 100$, and $w = \sigma_{\text{imp}}^2 T$, and apply the following filters:
   - keep only out-of-the-money options (calls for $K \geq F_T$, puts for $K < F_T$), which are more liquid; under zero interest rates, put-call parity ensures identical implied volatilities for a call and put at the same strike;
   - `bid_price > 0` and `implied_volatility > 0`;
   - maturity of at least $7$ days (`MIN_DAYS_TO_EXPIRY = 7`) and restriction to $|k| \leq 1$ (`MAX_ABS_LOG_MONEYNESS = 1.0`);
   - drop expiries with fewer than $5$ strikes remaining after filtering (`groupby("expiry")["strike"].transform("size") >= 5`).

The final table is sorted by `(time_to_maturity, log_moneyness)` (a `RuntimeError` is raised if empty).

> **Methodological note on `mark_iv`.** The volatility published by Deribit is a mark volatility already smoothed by the platform's internal model. Calibration is therefore performed on a smoother surface than the raw bid/ask order book: measured fit errors are mechanically lower than on raw quotes and must not be interpreted as SSVI error on unsmoothed quotes.

### 5.3 Vectorized mathematical building blocks (`model.py`)

Each formula from sections 1 to 4 is implemented as a vectorized function in `model.py`:

- **Pricing and SSVI surface.** `black_call_price(forward, strike_prices, total_variance)` evaluates $F_T N(d_1) - K N(d_2)$ via `scipy.stats.norm.cdf`. The curvature function $\varphi(\theta)$, total variance $w(k, \theta)$, and implied volatility $\sqrt{w / T}$ are computed respectively by `ssvi_phi_power_law`, `ssvi_total_variance`, and `ssvi_implied_volatility`. The function `ssvi_total_variance_derivatives` returns the analytical triplet $(w, w', w'')$ from section 4.2 in a single pass.
- **Durrleman criterion and densities.** `durrleman_g` directly evaluates $g(k)$ from $(k, w, w', w'')$. `density_from_durrleman` chains `ssvi_total_variance_derivatives` and `durrleman_g` to return the log-return density $p(k)$ (method B), with the strike conversion $q(K) = p(\ln(K / F_T)) / K$ applied in `main.py`. In parallel, `breeden_litzenberger_density` implements method A via vectorized central finite differences `(C[2:] - 2 * C[1:-1] + C[:-2]) / h**2` on a uniform grid (after checking `np.allclose(np.diff(strike_prices), step)`), while `breeden_litzenberger_nonuniform` applies the three-point second difference from section 3.2 on an irregular strike grid for the raw-quote test. Finally, `lognormal_density` provides the ATM benchmark $q_{\text{LN}}$, and `probability_below` integrates a density over $\{K < K_{\text{level}}\}$ using the trapezoidal rule (`np.trapezoid`).

### 5.4 Two-step calibration procedure

Calibration separates estimating the ATM term structure $\theta_T$ from globally fitting the three shape parameters $(\rho, \eta, \gamma)$, reducing the nonlinear optimization problem to three unknowns.

#### Step 1: estimation and monotonization of $\theta_T$ (`atm_total_variance_curve`)

From the flat arrays `(time_to_maturity, log_moneyness, total_variance)` produced by the cleaned chain:

1. extract the distinct maturities sorted in ascending order (`np.unique`);
2. for each maturity $T$, sort the slice in ascending log-moneyness (`np.argsort`) and evaluate raw ATM total variance by linear interpolation at $k = 0$ (`np.interp(0.0, k_slice, w_slice)`) between the two strikes bracketing the forward $F_T$;
3. to satisfy the calendar condition $\partial_T \theta_T \geq 0$ of Theorem 4.1 (section 4.3), apply a cumulative maximum (`np.maximum.accumulate`), $\theta_{T_i} \leftarrow \max_{j \leq i} \theta_{T_j}$, counting the number of expiries actually adjusted.

In `main.py`, each option is then assigned the value $\theta_{T_i}$ of its maturity via vectorized lookup `theta_curve[np.searchsorted(maturities, T)]`.

#### Step 2: constrained optimization of $(\rho, \eta, \gamma)$ (`calibrate_ssvi`)

Once the vector `theta_per_option` is built, the three global parameters are determined by minimizing the sum of squared implied-volatility residuals across all options and maturities:

$$\min_{\rho, \eta, \gamma} \sum_{i} \left(\sqrt{\frac{w(k_i, \theta_{T_i};\, \rho, \eta, \gamma)}{T_i}} - \sigma^{\text{mkt}}_i\right)^2.$$

Choosing the implied-volatility metric rather than total variance prevents long maturities (where $w = \sigma^2 T$ takes much larger values) from dominating the objective function.

Minimization is entrusted to the SLSQP algorithm (`scipy.optimize.minimize(..., method="SLSQP")`), initialized at $(\rho_0, \eta_0, \gamma_0) = (0.0,\, 1.0,\, 0.3)$, which handles both bounds and differentiable inequality constraints:

- **Numerical bounds.** We impose $\rho \in [-0.999,\, 0.999]$, $\eta \in [10^{-4},\, 4.0]$, and $\gamma \in [10^{-3},\, 0.5]$. The margins at the endpoints prevent numerical singularities at $\rho = \pm 1$, $\eta = 0$, or $\gamma = 0$ while respecting the theoretical domain $\gamma \in (0, \tfrac{1}{2}]$.
- **No-arbitrage constraints.** Since the sufficient condition $\eta(1 + |\rho|) \leq 2$ from section 4.3 is not differentiable at $\rho = 0$, it is supplied to SLSQP as two equivalent smooth constraints (`"type": "ineq"`, where SciPy's convention enforces $c(p) \geq 0$):

$$2 - \eta(1 + \rho) \geq 0, \qquad 2 - \eta(1 - \rho) \geq 0.$$

With only three parameters, SLSQP converges in under a second. If `result.success` is false, the function immediately raises a `RuntimeError` including `result.message` to forbid any downstream calculation with unconverged parameters. Fit quality is then evaluated in `main.py` via the RMSE in volatility points, overall and by expiry (a three-parameter global model typically leaves a residual on the order of one volatility point, more pronounced at short maturities where observed curvature is strong).

## 6. Post-calibration checks, extraction, and numerical considerations

### 6.1 Arbitrage checks, density extraction, and figures (`main.py`, `plots.py`)

Following calibration, the pipeline executes three verification and reporting steps:

- **Numerical no-arbitrage check.** On a fine grid `k_grid = np.linspace(-1.5, 1.5, 601)`, `check_butterfly_arbitrage` evaluates $\min_k g(k)$ for each maturity and `check_calendar_arbitrage` builds the matrix $W$ of size `(n_maturities, n_grid)` (`np.vstack`) to compute $\min \big(W_{i+1, \cdot} - W_{i, \cdot}\big)$ via `np.diff(W, axis=0)`. If either minimum is strictly negative, `main.py` raises a `RuntimeError`: since the theorems of section 4.3 rule out any arbitrage under the imposed constraints, a violation would necessarily reveal an implementation bug.
- **Experimental demonstration on raw quotes and density extraction.** We select the maturity closest to $30$ days (`DENSITY_TARGET_DAYS = 30`, via `np.argmin`). First, on options of that expiry with `ask_price > 0`, we compute raw mid prices in USD (`0.5 * (bid_price + ask_price) * forward`), convert out-of-the-money puts into calls by undiscounted put-call parity ($C(K) = P(K) + F_T - K$), and apply `breeden_litzenberger_nonuniform` directly to measure numerically $\min q_{\text{raw}}$, the number of negative values, and the raw integral. Next, on a uniform grid of $4001$ strikes covering $[F_T e^{-6\sqrt{\theta_T}},\, F_T e^{6\sqrt{\theta_T}}]$, `main.py` evaluates the SSVI density via analytical method B (`density_from_durrleman` divided by $K$), the finite-difference density A (`black_call_price` followed by `breeden_litzenberger_density`), and the lognormal benchmark (`lognormal_density`). We check numerically the total mass ($\approx 1$), the mean ($\approx F_T$), the maximum discrepancy between methods A and B, and compare the downside probability $\mathbb{Q}(S_T < 0.8\,F_T)$ under SSVI and under lognormal via `probability_below`.
- **Figure generation (`plots.py`).** Five numbered figures are saved in `figures/`:
  1. `01_ssvi_smiles.png` (`plot_ssvi_smiles`): comparison of market volatilities (points) and SSVI smiles (curves) across up to $6$ evenly spaced maturities;
  2. `02_ssvi_surface_3d.gif` (`plot_ssvi_surface_3d`): slowly rotating 3D calibrated SSVI implied volatility surface overlaid with Deribit market quotes;
  3. `03_arbitrage_checks.png` (`plot_arbitrage_checks`): side-by-side total variance slices $w(k, T)$ (non-crossing) and Durrleman curves $g(k)$ per maturity (positive above $g = 0$);
  4. `04_risk_neutral_density.png` (`plot_risk_neutral_density`): two-panel figure contrasting direct Breeden-Litzenberger differentiation on raw Deribit mid prices (with $q = 0$ reference highlighting oscillations and negative densities) against the smooth SSVI curve on the left, and the SSVI density (Durrleman and finite differences) against the ATM lognormal benchmark with vertical marker at $F_T$ on the right;
  5. `05_term_structure_densities.png` (`plot_term_structure_densities`): log-return risk-neutral densities $p_T(k)$ across expiries (left) and the term structure of $\mathbb{Q}(S_T < 0.8\,F_T)$ under SSVI versus ATM lognormal (right).

### 6.2 Numerical precautions

Three precautions govern the numerical stability of the implementation:

- **Strict positivity of $w$.** `durrleman_g` divides by $w(k)$. Section 4.2 guarantees $\min_k w(k, \theta) = \theta(1 - \rho^2) > 0$, ensuring numerically that no division by zero occurs whenever $\theta > 0$ and $|\rho| \leq 0.999$. Any non-positive value observed on the grid reveals an implementation defect.
- **Step-size trade-off $h$ in method A.** In central finite differences, too large a step $h$ biases the second-derivative approximation ($\mathcal{O}(h^2)$ truncation error), whereas too small a step amplifies floating-point roundoff error as $\varepsilon_{\text{machine}} \cdot C / h^2$ (with $C$ on the order of $10^4\text{ USD}$ and $h = 1\text{ USD}$, several significant digits are already lost). A $4001$-point grid on $[F_T e^{-6\sqrt{\theta_T}},\, F_T e^{6\sqrt{\theta_T}}]$ gives a step on the order of $F_T / 2000$, achieving a satisfactory trade-off validated in practice by agreement with analytical method B.
- **Saturation of the constraint $\eta(1 + |\rho|) = 2$.** When SLSQP converges exactly on the active boundary, market data would prefer a sharper curvature than allowed by the sufficient condition of Theorem 4.2. The calibration nonetheless remains valid and arbitrage-free; the value of $\eta(1 + |\rho|)$ is printed in `main.py` so that any saturation is made explicit.

## 7. Unit test validation (`test_model.py`)

Rather than hardcoding arbitrary numerical values, the `pytest` suite directly verifies the mathematical properties established in sections 1 to 4:

- **Analytical invariants of SSVI and Black.** Verification of $w(0, \theta) = \theta$ (`test_atm_total_variance_equals_theta`), arbitrage bounds and zero-volatility limit of the Black call (`test_black_call_price_bounds`), agreement of analytical derivatives $(w', w'')$ with central finite differences (`test_derivatives_match_finite_differences`), and exactness of the minimum $\min_k w(k, \theta) = \theta(1 - \rho^2)$ (`test_minimum_total_variance`).
- **Flat-smile limit and Durrleman criterion.** Check of $g \equiv 1$ for constant variance (`test_durrleman_flat_smile_equals_one`) and exact recovery of the Black lognormal density when $\rho = 0$ and $\eta \to 0$ (`test_flat_smile_density_is_lognormal`).
- **Static arbitrage and monotonicity.** Verification that $\min_k g(k) \geq 0$ on $[-3, 3]$ across a grid of parameters satisfying $\eta(1 + |\rho|) \leq 2$ and $\gamma \in (0, \tfrac{1}{2}]$ (`test_no_butterfly_arbitrage_when_constraint_holds`), effective detection of slice crossing when $\theta_T$ is reversed (`test_calendar_check`), and validation of cumulative-maximum projection (`test_atm_curve_is_monotone`).
- **Densities, noise amplification, and method agreement.** Verification of positivity, unit mass, and the martingale property $\mathbb{E}^{\mathbb{Q}}[S_T] = F_T$ on the grid truncated at $\pm 6\sqrt{\theta_T}$ (`test_density_integrates_to_one_and_is_martingale`), agreement between finite differences (method A) and analytical Durrleman formula (method B) (`test_breeden_litzenberger_matches_durrleman`), as well as exactness of `breeden_litzenberger_nonuniform` and $4\varepsilon / h^2$ amplification under market noise (`test_breeden_litzenberger_nonuniform_and_noise_amplification`).
- **Parameter recovery by calibration.** End-to-end test (`test_calibration_recovers_parameters`) on a synthetic surface of $5$ maturities ($25$ log-moneyness points in $[-0.5,\, 0.5]$ per slice) perturbed by centered Gaussian noise of $0.2$ volatility point (`np.random.default_rng(42)`), verifying that `calibrate_ssvi` recovers $(\rho, \eta, \gamma)$ within expected tolerances.

## References

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621-651.
- Durrleman, V. (2005). *From implied to spot volatilities*. PhD thesis, Princeton University.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. Presentation, Global Derivatives & Risk Management, Madrid.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59-71.
- Kellerer, H. G. (1972). Markov-Komposition und eine Anwendung auf Martingale. *Mathematische Annalen*, 198(2), 99-122.
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469-480.

---

# Méthodologie

L'objectif de ce projet est de reconstruire, à partir d'un instantané d'options européennes sur Bitcoin cotées sur Deribit, la loi de probabilité risque-neutre du prix futur $S_T$ à une échéance $T$ donnée. En prix non actualisés ($D(T) = 1$, de sorte que le forward vérifie $F_T = \mathbb{E}^{\mathbb{Q}}[S_T]$), le prix d'un call de strike $K$ s'écrit $C(K, T) = \mathbb{E}^{\mathbb{Q}}[(S_T - K)^+]$ et détermine entièrement la densité risque-neutre $q$ de $S_T$ sous $\mathbb{Q}$ par la formule de Breeden et Litzenberger (1978) :

$$q(K) = \frac{\partial^2 C}{\partial K^2}(K, T).$$

Disposer de cette densité permet de lire directement dans le marché des options l'asymétrie (*skew*) et le poids des queues de distribution que la volatilité à la monnaie ignore, par exemple via la probabilité risque-neutre d'une baisse de plus de $20\,\%$, $\mathbb{Q}(S_T < 0{,}8\,F_T)$, comparée à une loi log-normale de Black de même variance ATM. En pratique, appliquer directement cette dérivation seconde aux cotations de marché échoue : Deribit ne cote qu'un nombre fini de strikes espacés irrégulièrement et entachés d'un bruit de cotation $\varepsilon$ (fourchette bid/ask, pas de cotation), que les différences finies amplifient en $4\varepsilon / h^2$ (section 3.2) jusqu'à produire de fortes oscillations et des densités négatives ($q < 0$), synonymes d'arbitrage papillon (section 6.1).

Pour régulariser le problème sans introduire d'arbitrage statique entre strikes ni entre échéances, on travaille en log-moneyness forward $k = \ln(K / F_T)$ et en variance implicite totale $w(k, T) = \sigma_{\text{imp}}^2(k, T)\,T$, puis on ajuste globalement la nappe par le modèle SSVI (*Surface Stochastic Volatility Inspired*) en loi puissance de Gatheral et Jacquier (2014). À partir de la courbe de variance totale à la monnaie $\theta_T = w(0, T)$ interpolée sur le marché, toute la surface ne dépend plus que de trois paramètres $(\rho, \eta, \gamma)$ :

$$w(k, \theta_T) = \frac{\theta_T}{2}\left(1 + \rho\,\varphi(\theta_T)\,k + \sqrt{\big(\varphi(\theta_T)\,k + \rho\big)^2 + 1 - \rho^2}\right), \qquad \varphi(\theta) = \frac{\eta}{\theta^{\gamma}(1 + \theta)^{1 - \gamma}}.$$

Les conditions explicites $\partial_T \theta_T \geq 0$, $\gamma \in (0, \tfrac{1}{2}]$ et $\eta(1 + |\rho|) \leq 2$, imposées directement lors de la calibration par moindres carrés sous contraintes (`SLSQP`), suffisent analytiquement à exclure tout arbitrage calendaire ($\partial_T w \geq 0$) et tout arbitrage papillon ($g(k) \geq 0$ au sens de Durrleman, section 4.3). Une fois la nappe calibrée, la densité risque-neutre $q(K)$ s'extrait par deux voies indépendantes qui doivent coïncider : analytiquement via la fonction de Durrleman $g(k)$ et les dérivées fermées de SSVI,

$$q(K) = \frac{g(k)}{K\sqrt{2\pi\,w(k)}}\exp\!\left(-\frac{d_2(k)^2}{2}\right), \qquad d_2(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2},$$

et numériquement par différences finies centrées sur les prix théoriques de Black issus de $w(k, \theta_T)$. On contrôle ensuite sur la densité obtenue la positivité $q \geq 0$, la normalisation $\int_0^{+\infty} q(K)\,\mathrm{d}K = 1$ et la condition de martingale $\int_0^{+\infty} K\,q(K)\,\mathrm{d}K = F_T$. Cette note présente le cadre mathématique et les preuves courtes (sections 1 à 4), puis détaille l'implémentation Python vectorisée, les contrôles post-calibration sur données Deribit et la suite de tests unitaires (sections 5 à 7).

## 1. Cadre mathématique

### 1.1 Formule de Black 

Le prix d'un call européen est donné par la formule de valorisation sous mesure risque-neutre : 

$$C(K, T) = D(T)\, \mathbb{E}^{\mathbb{Q}}\big[(S_T - K)^+\big]$$

où $D(T)$ est le facteur d'actualisation et $\mathbb{Q}$ la mesure risque-neutre. Le prix forward est donné par :

$$F_T = \mathbb{E}^{\mathbb{Q}}[S_T]$$

Cela nécessite de connaître la distribution de $S_T$ sous $\mathbb{Q}$ afin de calculer l'espérance. 

Dans notre projet, le forward de chaque échéance est donné et les taux d'intérêt sont nuls. On travaille donc en prix non actualisés (soit $D(T) = 1$).

La formule de Black (modèle de Black-Scholes exprimé sur le forward) suppose que $\ln(S_T/F_T)$ suit une loi normale de variance $\sigma^2 T$ :

$$C_{\text{Black}}(F_T, K, \sigma, T) = F_T\, N(d_1) - K\, N(d_2), \qquad d_{1,2} = \frac{\ln(F_T/K) \pm \tfrac{1}{2} \sigma^2 T}{\sigma\sqrt{T}},$$

avec $N$ la fonction de répartition de la loi normale centrée réduite $\mathcal{N}(0, 1)$.

### 1.2 Volatilité implicite 

Le vega $\mathcal{V} = F_T\,N'(d_1)\sqrt{T}$ est strictement positif (pour $F_T, T > 0$), donc $\sigma \mapsto C_{\text{Black}}(F_T, K, \sigma, T)$ est strictement croissante : à tout prix de marché sans arbitrage correspond une unique volatilité implicite $\sigma_{\text{imp}}(K, T)$. Si les hypothèses du modèle de Black étaient vérifiées, cette volatilité serait constante. Elle ne l'est sur aucun marché. À échéance $T$ fixée, la courbe $K \mapsto \sigma_{\text{imp}}(K, T)$ forme un smile (ou un skew lorsque l'asymétrie domine), et la surface $(K, T) \mapsto \sigma_{\text{imp}}(K, T)$ constitue la nappe de volatilité implicite.

Deribit publie une volatilité implicite par option (`mark_iv`, en pourcentage). Le code n'inverse donc jamais la formule de Black.

### 1.3 Variables sans dimension

On pose $$k = \ln(K / F_T), \qquad w(k, T) = \sigma_{\text{imp}}^2(k, T)\, T$$ le log-moneyness forward et la variance implicite totale. Ainsi, $d_{1,2} = -k/\sqrt{w} \pm \sqrt{w}/2$, et le prix normalisé $c = C/F_T$ ne dépend plus que de $(k, w)$ :

$$c(k, w) = N(d_1) - e^{k}\, N(d_2).$$

Noter qu'avec $\partial_w d_1 = \frac{k}{2 w^{3/2}} + \frac{1}{4\sqrt w}$ et $\partial_w d_2 = \frac{k}{2 w^{3/2}} - \frac{1}{4\sqrt w}$,

$$\frac{\partial c}{\partial w} = N'(d_1)\, \partial_w d_1 - e^{k} N'(d_2)\, \partial_w d_2 = N'(d_1)\big(\partial_w d_1 - \partial_w d_2\big) = \frac{N'(d_1)}{2\sqrt w} > 0.$$

À $k$ fixé, le prix normalisé est strictement croissant en $w$.

## 2. Arbitrage statique 

Un arbitrage statique est un portefeuille d'options et de forwards, monté aujourd'hui et jamais rebalancé, qui ne coûte rien et dont le payoff est positif, strictement positif avec probabilité non nulle. Une nappe qui en autorise un ne peut pas servir à pricer.

### 2.1 Théorème de Kellerer 

Toute famille de mesures de probabilité $(\tilde{\mu}_T)_{T \geq 0}$ intégrables et croissante pour l'ordre convexe — c'est-à-dire vérifiant $T \mapsto \int \phi\,\mathrm{d}\tilde{\mu}_T$ croissante pour toute fonction convexe $\phi$ — est réalisée par les lois marginales d'une martingale.

### 2.2 Condition suffisante pour qu'une nappe $C(K,T)$ soit sans arbitrage

> Il suffit de contrôler l'absence d'arbitrage papillon et d'arbitrage calendaire (en plus des conditions aux bords) pour garantir qu'une nappe $C(K,T)$ est sans arbitrage statique.

*Idée de preuve.* Une nappe est sans arbitrage statique si et seulement s'il existe une martingale positive $(M_T)_{T \geq 0}$ (représentant $S_T/F_T$) telle que $C(K,T) = F_T\,\mathbb{E}^{\mathbb{Q}}\big[(M_T - K/F_T)^+\big]$. 
Montrons donc que l'absence d'arbitrage papillon et calendaire implique l'existence d'une telle martingale, ce qui exclut immédiatement tout arbitrage.

- Arbitrage papillon. À $T$ fixé, l'absence d'arbitrage papillon assure la convexité de $K \mapsto C(K,T)$ (un portefeuille long $\lambda$ calls $K_1$, long $(1-\lambda)$ calls $K_2$ et short $1$ call $\lambda K_1 + (1-\lambda)K_2$ a un payoff terminal positif par convexité de $K \mapsto (x-K)^+$, donc un coût initial positif ou nul $\lambda C(K_1,T) + (1-\lambda)C(K_2,T) - C(\lambda K_1 + (1-\lambda)K_2, T) \geq 0$) et les conditions aux bords garantissent, par Breeden-Litzenberger, qu'il existe une variable aléatoire $S_T \geq 0$ de loi $\mu_T$ vérifiant $\int_0^{+\infty} \mu_T(\mathrm{d}x) = 1$ et $\mathbb{E}^{\mu_T}[S_T] = F_T$, telle que $\mathbb{E}^{\mu_T}[(S_T - K)^+] = C(K,T)$ pour tout $K \geq 0$. On note $\tilde{\mu}_T$ la loi normalisée.

- Arbitrage calendaire. L'absence de l'arbitrage calendaire assure que $T \mapsto \int_0^{+\infty} (x - e^k)^+\,\tilde{\mu}_T(\mathrm{d}x)$ est croissante pour tout $k \in \mathbb{R}$ (à log-moneyness $k$ fixée, cette intégrale vaut le prix normalisé $c(k,T) = C(F_T e^k, T)/F_T$, qui doit croître avec $T$ pour empêcher tout arbitrage calendaire), propriété qui s'étend à toute fonction convexe sur $\mathbb{R}_+$ par approximation. Le théorème de Kellerer garantit alors l'existence d'une martingale $(M_T)_{T \geq 0}$ de marginales $\tilde{\mu}_T$, ce qui conclut. 

### 2.3 Condition de Durrleman

À $T$ fixé, notons $w' = \partial_k w$ et $w'' = \partial_k^2 w$ les dérivées par rapport à la log-moneyness $k = \ln(K/F_T)$.

> **Critère de Durrleman (2005).** En termes de variance totale implicite $w(k, T)$, la condition de convexité $\partial_K^2 C(K,T) \geq 0$ (absence d'arbitrage papillon) équivaut à $g(k) \geq 0$ pour tout $k \in \mathbb{R}$, où
> $$g(k) = \left(1 - \frac{k\, w'(k)}{2\, w(k)}\right)^2 - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right) + \frac{w''(k)}{2}.$$

La densité risque-neutre $p(k) = K\,\partial_K^2 C(K, T)$ du log-rendement $X = \ln(S_T / F_T)$ s'écrit alors directement :

$$p(k) = \frac{g(k)}{\sqrt{2\pi\, w(k)}} \exp\!\left(-\frac{d_2(k)^2}{2}\right), \qquad d_2(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2}.$$

Lorsque $w$ est constante en $k$, on a $w' = w'' = 0$ d'où $g \equiv 1$. Comme $d_2(k)^2 = (k + w/2)^2 / w$, l'expression de $p(k)$ se réduit à

$$p(k) = \frac{1}{\sqrt{2\pi w}} \exp\!\left(-\frac{(k + w/2)^2}{2w}\right),$$

qui est la densité de $\mathcal{N}(-w/2, w)$ : on retrouve exactement la distribution log-normale du modèle de Black. En pratique, le vérificateur d'arbitrage évalue $g$ sur une grille fine de $k$ et contrôle numériquement $\min_k g(k) \geq 0$.

## 3. Densité risque-neutre

### 3.1 Formule de Breeden-Litzenberger

> **Formule de Breeden-Litzenberger (1978).** En l'absence d'actualisation ($D(T) = 1$), la densité de probabilité risque-neutre $q$ de $S_T$ sous $\mathbb{Q}$ est donnée par la dérivée seconde du prix du call par rapport au strike :
> $$q(K) = \frac{\partial^2 C}{\partial K^2}(K, T).$$

*Démonstration.* Soit $q$ la densité de $S_T$ sous $\mathbb{Q}$. En prix non actualisés, le prix du call européen s'écrit :

$$C(K, T) = \int_K^{+\infty} (s - K)\, q(s)\, \mathrm{d}s.$$

L'intégrande s'annulant en $s = K$, la règle de dérivation sous le signe somme donne :

$$\frac{\partial C}{\partial K}(K, T) = -\int_K^{+\infty} q(s)\, \mathrm{d}s = -\mathbb{Q}(S_T > K).$$

En dérivant une seconde fois par rapport à $K$, on obtient directement $q(K) = \partial_K^2 C(K, T)$. 

En présence d'actualisation ($D(T) \neq 1$), la relation s'écrit plus généralement $q(K) = D(T)^{-1}\,\partial_K^2 C(K, T)$. Ce résultat présente l'avantage majeur d'être indépendant de tout modèle paramétrique. Sa limite est toutefois pratique : la formule exige un continuum de prix lisses, alors que le marché n'offre que quelques dizaines de strikes bruités par échéance. C'est précisément ce qui justifie de dériver la nappe SSVI calibrée plutôt que les cotations brutes.

### 3.2 Instabilité sur données brutes et calcul numérique de la densité

Sur une grille de marché discrète et non uniforme $K_0 < K_1 < \dots < K_{n-1}$, la dérivée seconde au point intérieur $K_i$ s'approche par différence finie à trois points :

$$q_{\text{brut}}(K_i) = \frac{2}{K_{i+1} - K_{i-1}}\left(\frac{C(K_{i+1}, T) - C(K_i, T)}{K_{i+1} - K_i} - \frac{C(K_i, T) - C(K_{i-1}, T)}{K_i - K_{i-1}}\right).$$

Si les prix observés sont entachés d'un bruit de marché $\tilde{C}(K_i, T) = C(K_i, T) + \varepsilon_i$ avec $|\varepsilon_i| \leq \varepsilon$ (fourchette bid/ask, pas de cotation, asynchronicité), un pas typique $h$ amplifie l'erreur dans la dérivée seconde jusqu'à :

$$\left|\frac{\tilde{C}(K + h) - 2\,\tilde{C}(K) + \tilde{C}(K - h)}{h^2} - \frac{C(K + h) - 2\,C(K) + C(K - h)}{h^2}\right| \leq \frac{4\,\varepsilon}{h^2}.$$

La différentiation seconde est donc un problème mal posé : une erreur de cotation faible suffit à produire des oscillations fortes et des valeurs négatives ($q_{\text{brut}} < 0$), phénomène mis en évidence expérimentalement sur les cotations brutes Deribit en section 6.1.

Une fois la nappe SSVI calibrée, deux méthodes indépendantes permettent d'évaluer proprement $q(K)$ :

- Méthode A (différences finies). Sur une grille régulière de strikes de pas $h$, on évalue les prix théoriques $C(K_i, T)$ par la formule de Black à partir de la variance totale $w(k_i, T)$ issue de SSVI, puis on approche la dérivée seconde par différence centrée :

$$q(K_i) \approx \frac{C(K_{i+1}, T) - 2\,C(K_i, T) + C(K_{i-1}, T)}{h^2}.$$

- Méthode B (analytique). À partir de la densité $p(k)$ du log-rendement $X = \ln(S_T / F_T)$ obtenue via la formule de Durrleman (section 2.3), un changement de variable sur $S_T = F_T e^X$ donne directement :

$$q(K) = p\big(\ln(K / F_T)\big)\,\frac{\mathrm{d}}{\mathrm{d}K}\ln(K / F_T) = \frac{p\big(\ln(K / F_T)\big)}{K}.$$

Les deux méthodes doivent coïncider à l'erreur de discrétisation près. La méthode B présente l'avantage de ne dépendre d'aucun pas $h$, tandis que la méthode A reste générale et applicable à n'importe quel modèle de valorisation.

### 3.3 Contrôles de cohérence

Toute densité risque-neutre valide doit satisfaire trois propriétés fondamentales :

$$q(K) \geq 0 \quad (\forall K > 0), \qquad \int_0^{+\infty} q(K)\, \mathrm{d}K = 1, \qquad \int_0^{+\infty} K\, q(K)\, \mathrm{d}K = F_T.$$

La troisième égalité traduit la propriété de martingale $\mathbb{E}^{\mathbb{Q}}[S_T] = F_T$. Sur une grille numérique nécessairement tronquée, ces deux intégrales n'égalent $1$ et $F_T$ qu'à quelques $10^{-3}$ près. En pratique, une grille couvrant l'intervalle $\pm 6\sqrt{\theta_T}$ en log-moneyness $k$ (soit environ six écarts-types de $\ln(S_T / F_T)$) rend la masse de probabilité perdue dans les queues négligeable.

### 3.4 Référence log-normale

Afin d'isoler l'information apportée par le smile au-delà du seul niveau de volatilité, on compare la densité extraite $q$ à la densité log-normale de Black construite à partir de la seule variance totale ATM $w_{\text{ATM}} = \sigma_{\text{ATM}}^2 T$ :

$$q_{\text{LN}}(K) = \frac{1}{K\sqrt{2\pi\, w_{\text{ATM}}}} \exp\!\left(-\frac{\big(\ln(K / F_T) + w_{\text{ATM}}/2\big)^2}{2\, w_{\text{ATM}}}\right).$$

L'écart entre $q$ et $q_{\text{LN}}$ mesure directement l'effet de l'asymétrie (skew) et de l'épaisseur des queues de distribution. On résume cet écart par un indicateur lisible : la probabilité risque-neutre d'une baisse supérieure à $20\,\%$, à savoir $\mathbb{Q}(S_T < 0{,}8\,F_T)$, évaluée sous chacune des deux densités.

## 4. Modélisation sans arbitrage de la nappe : de SVI à SSVI

Les sections précédentes posent le problème exact auquel il faut répondre : pour extraire une densité risque-neutre exploitable via Breeden-Litzenberger ou Durrleman (section 3), il est indispensable de disposer d'une nappe continue de variance totale $w(k, T)$ qui ajuste les cotations discrètes de marché tout en garantissant l'absence d'arbitrage statique — à savoir ni arbitrage papillon, ni arbitrage calendaire (section 2).

### 4.1 Approche historique : SVI (*raw*) et ses limites

Pour lisser un smile à échéance $T$ fixée, la paramétrisation standard introduite par Gatheral (2004) est SVI (*Stochastic Volatility Inspired*), qui décrit la variance implicite totale à l'aide de cinq paramètres $(a, b, \rho, m, \sigma)$ :

$$w(k) = a + b\left(\rho\,(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right).$$

Cette hyperbole est asymptotiquement affine dans les ailes (pentes $-b(1 - \rho)$ lorsque $k \to -\infty$ et $b(1 + \rho)$ lorsque $k \to +\infty$), ce qui respecte le théorème des moments de Lee (2004) : sans arbitrage, $w(k)/|k| \leq 2$ quand $|k| \to +\infty$.

Toutefois, SVI *raw* se prête mal à la construction d'une nappe complète sans arbitrage :

- chaque échéance est calibrée indépendamment avec cinq paramètres (soit $60$ paramètres pour $12$ maturités), sans aucune garantie que deux tranches voisines ne se croisent pas (arbitrage calendaire) ;
- les conditions d'absence d'arbitrage papillon sur $(a, b, \rho, m, \sigma)$ n'admettent pas de caractérisation analytique simple, ce qui empêche de les imposer proprement lors de l'optimisation.

### 4.2 Passage au modèle SSVI

Pour lever ces deux verrous, Gatheral et Jacquier (2014) paramètrent globalement la surface à partir de la courbe de variance totale ATM $\theta_T = w(0, T)$, directement observable sur le marché :

$$w(k, \theta_T) = \frac{\theta_T}{2}\left(1 + \rho\, \varphi(\theta_T)\, k + \sqrt{\big(\varphi(\theta_T)\, k + \rho\big)^2 + 1 - \rho^2}\right),$$

où $\rho \in (-1, 1)$ contrôle l'asymétrie ($\rho < 0$ pour un skew baissier, $\rho > 0$ pour un skew haussier, fréquent sur le Bitcoin) et $\varphi(\theta) > 0$ pilote la courbure en fonction du niveau de variance. En $k = 0$, on vérifie immédiatement $w(0, \theta_T) = \theta_T$.

On retient la forme en loi puissance (*power-law*) de Gatheral et Jacquier (2014) :

$$\varphi(\theta) = \frac{\eta}{\theta^{\gamma}\,(1 + \theta)^{1 - \gamma}}, \qquad \eta > 0, \quad \gamma \in \left(0, \tfrac{1}{2}\right],$$

qui reproduit la forte courbure des smiles courts ($\varphi(\theta) \approx \eta\,\theta^{-\gamma}$) et leur aplatissement aux échéances longues ($\varphi(\theta) \approx \eta / \theta$). Une fois $\theta_T$ estimée, toute la surface ne dépend plus que de trois paramètres globaux $(\rho, \eta, \gamma)$, ce qui stabilise fortement la calibration.

À maturité fixée, en posant $\varphi = \varphi(\theta)$, $z = \varphi k + \rho$ et $R = \sqrt{z^2 + 1 - \rho^2}$, les dérivées nécessaires au critère de Durrleman (section 2.3) s'obtiennent sous forme fermée :

$$w'(k) = \frac{\theta\varphi}{2}\left(\rho + \frac{z}{R}\right), \qquad w''(k) = \frac{\theta\varphi^2}{2}\cdot\frac{1 - \rho^2}{R^3} > 0.$$

Chaque tranche SSVI est ainsi strictement convexe en $k$, avec deux conséquences directes :

- **Comportement aux ailes.** Comme $z/R \to \pm 1$ lorsque $k \to \pm\infty$, les pentes limites valent $\frac{\theta\varphi}{2}(1 + \rho)$ à droite et $-\frac{\theta\varphi}{2}(1 - \rho)$ à gauche ; la borne de Lee ($|w'| \leq 2$) impose donc la condition nécessaire $\theta\varphi(\theta)\,(1 + |\rho|) \leq 4$.
- **Stricte positivité.** L'annulation $w'(k) = 0$ équivaut à $z = -\rho$ ($R = 1$), atteinte en $k^* = -2\rho / \varphi$, d'où :

$$\min_{k \in \mathbb{R}} w(k, \theta) = \theta\,(1 - \rho^2) > 0$$

dès que $\theta > 0$ et $|\rho| < 1$. La variance totale ne s'annule donc jamais (ce qui évite toute division par zéro dans $g(k)$).

### 4.3 Conditions analytiques d'absence d'arbitrage

L'intérêt décisif de SSVI par rapport à SVI est que les deux conditions d'absence d'arbitrage statique de la section 2 se traduisent directement en contraintes explicites sur $(\theta_T, \rho, \eta, \gamma)$, sans contrôle point par point durant l'optimisation.

#### Arbitrage calendaire

Le prix normalisé $c(k, w)$ étant strictement croissant en $w$ à $k$ fixé (section 1.3), la condition calendaire $T \mapsto c(k, T)$ croissante (section 2.2) équivaut à $\partial_T w(k, T) \geq 0$ pour tout $k \in \mathbb{R}$ (non-croisement des tranches).

> **Théorème 4.1 (Gatheral et Jacquier, 2014).** La nappe SSVI est sans arbitrage calendaire si et seulement si :
> 1. $\partial_T \theta_T \geq 0$ pour tout $T \geq 0$ ;
> 2. pour tout $\theta > 0$,
> $$0 \leq \partial_\theta\big(\theta\varphi(\theta)\big) \leq \frac{1}{\rho^2}\left(1 + \sqrt{1 - \rho^2}\right)\varphi(\theta).$$

*Vérification pour la loi puissance.* Comme $\theta\varphi(\theta) = \eta\left(\frac{\theta}{1 + \theta}\right)^{1-\gamma}$ est croissante en $\theta$ (car $1 - \gamma > 0$), sa dérivée vérifie :

$$\partial_\theta\big(\theta\varphi(\theta)\big) = \frac{(1 - \gamma)\,\varphi(\theta)}{1 + \theta} \leq \varphi(\theta) \leq \frac{1}{\rho^2}\left(1 + \sqrt{1 - \rho^2}\right)\varphi(\theta),$$

la dernière inégalité étant toujours vraie pour $|\rho| < 1$ (la borne étant infinie en $\rho = 0$). La condition 2 est donc automatiquement satisfaite. Seule subsiste la condition 1 sur les données : sur marché réel, où le bruit ou un événement daté peut violer la monotonie, on impose $\theta_{T_i} \leftarrow \max_{j \leq i} \theta_{T_j}$ par maximum cumulé (en reportant le nombre d'échéances corrigées).

#### Arbitrage papillon

> **Théorème 4.2 (Gatheral et Jacquier, 2014).** La nappe SSVI est sans arbitrage papillon si, pour tout $\theta > 0$,
> $$\theta\varphi(\theta)\,(1 + |\rho|) < 4 \qquad \text{et} \qquad \theta\varphi(\theta)^2\,(1 + |\rho|) \leq 4.$$

Cette condition est suffisante (non nécessaire), et sa première inégalité renforce directement la borne de Lee de la section 4.2.

*Réduction pour la loi puissance.* Pour $\gamma \in (0, \tfrac{1}{2}]$, on a $\theta/(1 + \theta) < 1$ et $1 - 2\gamma \geq 0$, d'où $\theta\varphi(\theta) < \eta$ et :

$$\theta\varphi(\theta)^2 = \eta^2\, \theta^{1 - 2\gamma}(1 + \theta)^{2\gamma - 2} \leq \frac{\eta^2}{1 + \theta} \leq \eta^2.$$

Dès lors que $\eta(1 + |\rho|) \leq 2$, il vient immédiatement $\theta\varphi(\theta)\,(1 + |\rho|) < 2 < 4$ et $\theta\varphi(\theta)^2\,(1 + |\rho|) \leq \frac{4}{1 + |\rho|} \leq 4$, ce qui satisfait les deux inégalités du théorème.

> **Synthèse.** Dès lors que $\gamma \in (0, \tfrac{1}{2}]$, $\eta(1 + |\rho|) \leq 2$ et $T \mapsto \theta_T$ est croissante, la nappe SSVI est garantie analytiquement sans arbitrage statique (ni papillon, ni calendaire). Ce sont précisément ces contraintes qui sont imposées lors de la calibration.

## 5. Implémentation Python et pipeline de calibration

Afin de traduire rigoureusement le cadre théorique précédent en code, on met en place une chaîne de traitement Python structurée autour de la séparation stricte entre calcul numérique pur, gestion des données et visualisation. L'ensemble des calculs mathématiques repose sur `numpy` et `scipy` de façon vectorisée (sans boucle Python sur les strikes).

### 5.1 Architecture modulaire

Le projet est organisé en quatre modules aux responsabilités distinctes :

- `model.py` rassemble exclusivement des fonctions pures (aucune entrée/sortie disque, aucun appel réseau, aucun tracé), recevant et renvoyant des flottants ou des tableaux `numpy.ndarray` : valorisation de Black, paramétrisation SSVI et dérivées analytiques, critère de Durrleman, densités risque-neutres, courbe $\theta_T$, calibration SLSQP et vérifications d'arbitrage.
- `main.py` orchestre le pipeline complet : téléchargement ou relecture de l'instantané Deribit, nettoyage de la chaîne d'options (`pandas`), estimation de $\theta_T$, calibration des paramètres $(\rho, \eta, \gamma)$, contrôles numériques d'arbitrage et extraction des densités.
- `plots.py` génère les figures de diagnostic et d'analyse avec `matplotlib` et la feuille de style `paper.mplstyle` (rendu LaTeX activé via `text.usetex: True`).
- `test_model.py` valide automatiquement par `pytest` les invariants mathématiques établis dans les sections 1 à 4 ainsi que la reconstitution des paramètres sur données synthétiques.

### 5.2 Acquisition et prétraitement des données (`main.py`)

La préparation des données de marché est découpée en quatre fonctions successives :

1. **Téléchargement (`download_deribit_snapshot`).** Les cotations sont interrogées via l'endpoint public `public/get_book_summary_by_currency?currency=BTC&kind=option` de Deribit (sans clé API) à l'aide de `urllib.request` et `json`. Si le champ `"result"` est absent ou vide, une `RuntimeError` est levée sans recourir à des données de secours. La réponse est convertie en `pandas.DataFrame` en ne conservant que `instrument_name`, `mark_iv`, `underlying_price`, `bid_price`, `ask_price`, `open_interest` et `creation_timestamp`.
2. **Mise en cache locale (`load_or_download_snapshot`).** Afin de garantir la reproductibilité des expériences, le script recherche d'abord les fichiers `data/btc_options_*.csv` existants et relit le plus récent. En leur absence, il télécharge un instantané, l'horodate en UTC à partir du maximum de `creation_timestamp` (`pd.to_datetime(..., unit="ms", utc=True)`) et le sauvegarde dans `data/`.
3. **Décodage des contrats (`parse_instrument_names`).** Chaque libellé Deribit (de la forme `BTC-26MAR27-40000-C`) est découpé sur `"-"` (`str.split("-", expand=True)`) afin d'extraire la date d'échéance fixée à 08:00 UTC (`pd.to_datetime(..., format="%d%b%y", utc=True) + pd.Timedelta(hours=8)`), le strike `strike` en flottant et le type `option_type` (`"C"` ou `"P"`).
4. **Calcul des variables et filtrage (`clean_option_chain`).** Le temps à maturité $T$ est calculé comme l'écart entre l'échéance et `creation_timestamp` en années de $365$ jours (le marché Bitcoin cotant en continu, sans calendrier de jours ouvrés). On définit ensuite $F_T =$ `underlying_price`, $k = \ln(K / F_T)$, $\sigma_{\text{imp}} =$ `mark_iv` $/ 100$ et $w = \sigma_{\text{imp}}^2 T$, puis on applique les filtres suivants :
   - conservation des seules options hors de la monnaie (calls pour $K \geq F_T$, puts pour $K < F_T$), plus liquides ; à taux nul, la parité call-put assure l'identité des volatilités implicites du call et du put de même strike ;
   - `bid_price > 0` et `implied_volatility > 0` ;
   - maturité d'au moins $7$ jours (`MIN_DAYS_TO_EXPIRY = 7`) et restriction au domaine $|k| \leq 1$ (`MAX_ABS_LOG_MONEYNESS = 1.0`) ;
   - élimination des échéances comptant moins de $5$ strikes après filtrage (`groupby("expiry")["strike"].transform("size") >= 5`).

La table finale est triée par `(time_to_maturity, log_moneyness)` (une `RuntimeError` est levée si elle est vide).

> **Remarque méthodologique sur `mark_iv`.** La volatilité publiée par Deribit est une volatilité de marquage déjà lissée par le modèle interne de la plateforme. La calibration s'effectue donc sur une surface plus régulière que le carnet d'ordres bid/ask brut : les erreurs d'ajustement mesurées sont mécaniquement plus faibles que sur des prix bruts et ne doivent pas être interprétées comme l'erreur de SSVI sur des cotations non lissées.

### 5.3 Briques mathématiques vectorisées (`model.py`)

Chaque formule des sections 1 à 4 est implémentée sous forme de fonction vectorisée dans `model.py` :

- **Valorisation et nappe SSVI.** `black_call_price(forward, strike_prices, total_variance)` évalue $F_T N(d_1) - K N(d_2)$ via `scipy.stats.norm.cdf`. La courbe de courbure $\varphi(\theta)$, la variance totale $w(k, \theta)$ et la volatilité implicite $\sqrt{w / T}$ sont calculées respectivement par `ssvi_phi_power_law`, `ssvi_total_variance` et `ssvi_implied_volatility`. La fonction `ssvi_total_variance_derivatives` renvoie en un seul passage le triplet analytique $(w, w', w'')$ de la section 4.2.
- **Critère de Durrleman et densités.** `durrleman_g` évalue directement $g(k)$ à partir de $(k, w, w', w'')$. `density_from_durrleman` enchaîne `ssvi_total_variance_derivatives` et `durrleman_g` pour renvoyer la densité $p(k)$ du log-rendement (méthode B), la conversion en strike $q(K) = p(\ln(K / F_T)) / K$ étant appliquée dans `main.py`. En parallèle, `breeden_litzenberger_density` met en œuvre la méthode A par différences finies centrées vectorisées `(C[2:] - 2 * C[1:-1] + C[:-2]) / h**2` sur une grille uniforme (après contrôle via `np.allclose(np.diff(strike_prices), step)`), tandis que `breeden_litzenberger_nonuniform` applique la différence seconde à trois points de la section 3.2 sur une grille de strikes irrégulière pour le test sur cotations brutes. Enfin, `lognormal_density` fournit la référence ATM $q_{\text{LN}}$ et `probability_below` intègre une densité sur le domaine $\{K < K_{\text{seuil}}\}$ par la méthode des trapèzes (`np.trapezoid`).

### 5.4 Procédure de calibration en deux étapes

La calibration sépare l'estimation de la structure par terme ATM $\theta_T$ de l'ajustement global des trois paramètres de forme $(\rho, \eta, \gamma)$, ce qui réduit le problème d'optimisation non linéaire à trois inconnues.

#### Étape 1 : estimation et monotonisation de $\theta_T$ (`atm_total_variance_curve`)

À partir des vecteurs plats `(time_to_maturity, log_moneyness, total_variance)` issus de la chaîne nettoyée :

1. on extrait les maturités distinctes triées par ordre croissant (`np.unique`) ;
2. pour chaque maturité $T$, on trie la tranche en log-moneyness croissant (`np.argsort`) et on évalue la variance totale ATM brute par interpolation linéaire en $k = 0$ (`np.interp(0.0, k_slice, w_slice)`) entre les deux strikes encadrant le forward $F_T$ ;
3. afin de satisfaire la condition calendaire $\partial_T \theta_T \geq 0$ du théorème 4.1 (section 4.3), on applique un maximum cumulé (`np.maximum.accumulate`), $\theta_{T_i} \leftarrow \max_{j \leq i} \theta_{T_j}$, en comptabilisant le nombre d'échéances effectivement corrigées.

Dans `main.py`, chaque option se voit ensuite attribuer la valeur $\theta_{T_i}$ de sa maturité par recherche vectorisée `theta_curve[np.searchsorted(maturities, T)]`.

#### Étape 2 : optimisation contrainte de $(\rho, \eta, \gamma)$ (`calibrate_ssvi`)

Une fois le vecteur `theta_per_option` construit, on détermine les trois paramètres globaux en minimisant la somme des carrés des résidus en volatilité implicite sur l'ensemble des options et des maturités :

$$\min_{\rho, \eta, \gamma} \sum_{i} \left(\sqrt{\frac{w(k_i, \theta_{T_i};\, \rho, \eta, \gamma)}{T_i}} - \sigma^{\text{mkt}}_i\right)^2.$$

Le choix de la métrique en volatilité implicite plutôt qu'en variance totale évite que les échéances longues (où $w = \sigma^2 T$ prend des valeurs nettement plus grandes) ne dominent la fonction objectif.

La minimisation est confiée à l'algorithme SLSQP (`scipy.optimize.minimize(..., method="SLSQP")`), initialisé en $(\rho_0, \eta_0, \gamma_0) = (0{,}0,\, 1{,}0,\, 0{,}3)$, qui prend en charge à la fois les bornes et les contraintes d'inégalité différentiables :

- **Bornes numériques.** On impose $\rho \in [-0{,}999,\, 0{,}999]$, $\eta \in [10^{-4},\, 4{,}0]$ et $\gamma \in [10^{-3},\, 0{,}5]$. Les marges aux extrémités empêchent les singularités numériques en $\rho = \pm 1$, $\eta = 0$ ou $\gamma = 0$ tout en respectant le domaine théorique $\gamma \in (0, \tfrac{1}{2}]$.
- **Contraintes de non-arbitrage.** La condition suffisante $\eta(1 + |\rho|) \leq 2$ de la section 4.3 n'étant pas différentiable en $\rho = 0$, elle est fournie à SLSQP sous la forme de deux contraintes lisses équivalentes (`"type": "ineq"`, où la convention SciPy impose $c(p) \geq 0$) :

$$2 - \eta(1 + \rho) \geq 0, \qquad 2 - \eta(1 - \rho) \geq 0.$$

Avec trois paramètres seulement, SLSQP converge en moins d'une seconde. Si `result.success` est faux, la fonction lève immédiatement une `RuntimeError` incluant `result.message` afin d'interdire tout calcul ultérieur avec des paramètres non convergés. La qualité d'ajustement est ensuite évaluée dans `main.py` par la RMSE en points de volatilité, globalement et par échéance (un modèle global à trois paramètres laisse typiquement un résidu de l'ordre du point de volatilité, plus marqué aux maturités courtes où la courbure observée est forte).

## 6. Vérifications post-calibration, extraction et points numériques

### 6.1 Contrôles d'arbitrage, extraction des densités et figures (`main.py`, `plots.py`)

À l'issue de la calibration, le pipeline exécute trois étapes de vérification et de restitution :

- **Contrôle numérique de l'absence d'arbitrage.** Sur une grille fine `k_grid = np.linspace(-1.5, 1.5, 601)`, `check_butterfly_arbitrage` évalue $\min_k g(k)$ pour chaque maturité et `check_calendar_arbitrage` construit la matrice $W$ de taille `(n_maturities, n_grid)` (`np.vstack`) pour calculer $\min \big(W_{i+1, \cdot} - W_{i, \cdot}\big)$ via `np.diff(W, axis=0)`. Si l'un de ces minima est strictement négatif, `main.py` lève une `RuntimeError` : les théorèmes de la section 4.3 excluant tout arbitrage sous les contraintes imposées, une violation trahirait nécessairement une erreur d'implémentation.
- **Démonstration expérimentale sur cotations brutes et extraction de la densité.** On sélectionne la maturité la plus proche de $30$ jours (`DENSITY_TARGET_DAYS = 30`, via `np.argmin`). D'abord, sur les options de cette échéance disposant d'un prix `ask_price > 0`, on calcule les prix mid bruts en USD (`0.5 * (bid_price + ask_price) * forward`), on convertit les puts hors de la monnaie en calls par parité call-put non actualisée ($C(K) = P(K) + F_T - K$) et l'on applique directement `breeden_litzenberger_nonuniform` afin de mesurer numériquement $\min q_{\text{brut}}$, le nombre de valeurs négatives et l'intégrale brute. Ensuite, sur une grille régulière de $4001$ strikes couvrant $[F_T e^{-6\sqrt{\theta_T}},\, F_T e^{6\sqrt{\theta_T}}]$, `main.py` évalue la densité SSVI par la méthode analytique B (`density_from_durrleman` divisée par $K$), la densité par différences finies A (`black_call_price` suivie de `breeden_litzenberger_density`), ainsi que la référence log-normale (`lognormal_density`). On contrôle numériquement la masse totale ($\approx 1$), l'espérance ($\approx F_T$), l'écart maximal entre les méthodes A et B, et l'on compare la probabilité de baisse $\mathbb{Q}(S_T < 0{,}8\,F_T)$ sous SSVI et sous log-normale via `probability_below`.
- **Production des figures (`plots.py`).** Cinq graphiques numérotés sont sauvegardés dans `figures/` :
  1. `01_ssvi_smiles.png` (`plot_ssvi_smiles`) : comparaison des volatilités de marché (points) et des smiles SSVI (courbes) sur au plus $6$ maturités régulièrement réparties ;
  2. `02_ssvi_surface_3d.gif` (`plot_ssvi_surface_3d`) : surface 3D calibrée SSVI animée lentement avec les cotations Deribit superposées ;
  3. `03_arbitrage_checks.png` (`plot_arbitrage_checks`) : juxtaposition des tranches de variance totale $w(k, T)$ (absence de croisement) et des courbes de Durrleman $g(k)$ par maturité (positivité au-dessus de l'axe $g = 0$) ;
  4. `04_risk_neutral_density.png` (`plot_risk_neutral_density`) : figure à deux panneaux opposant à gauche la dérivation directe de Breeden-Litzenberger sur les prix mid bruts Deribit (avec repère $q = 0$ mettant en évidence les oscillations et densités négatives) à la courbe SSVI lisse, et à droite la densité SSVI (Durrleman et différences finies) à la référence log-normale ATM, avec repère vertical au forward $F_T$ ;
  5. `05_term_structure_densities.png` (`plot_term_structure_densities`) : densités risque-neutres du log-rendement $p_T(k)$ selon l'échéance (à gauche) et structure par terme de $\mathbb{Q}(S_T < 0{,}8\,F_T)$ sous SSVI face à la référence log-normale ATM (à droite).

### 6.2 Précautions numériques

Trois points de vigilance gouvernent la stabilité numérique de l'implémentation :

- **Stricte positivité de $w$.** La fonction `durrleman_g` divise par $w(k)$. La section 4.2 garantit $\min_k w(k, \theta) = \theta(1 - \rho^2) > 0$, ce qui assure numériquement l'absence de division par zéro dès que $\theta > 0$ et $|\rho| \leq 0{,}999$. Toute valeur négative ou nulle observée sur la grille révèle un défaut d'implémentation.
- **Compromis sur le pas $h$ de la méthode A.** En différences finies centrées, un pas $h$ trop grand biaise l'approximation de la dérivée seconde (erreur de troncature en $\mathcal{O}(h^2)$), tandis qu'un pas trop petit amplifie l'erreur d'arrondi flottant en $\varepsilon_{\text{machine}} \cdot C / h^2$ (avec $C$ de l'ordre de $10^4\text{ USD}$ et $h = 1\text{ USD}$, plusieurs chiffres significatifs sont déjà perdus). Une grille de $4001$ points sur $[F_T e^{-6\sqrt{\theta_T}},\, F_T e^{6\sqrt{\theta_T}}]$ produit un pas de l'ordre de $F_T / 2000$, qui réalise un compromis satisfaisant, validé en pratique par la concordance avec la méthode analytique B.
- **Saturation de la contrainte $\eta(1 + |\rho|) = 2$.** Lorsque SLSQP converge exactement sur la frontière active, les données de marché tendraient vers une courbure plus marquée que celle autorisée par la condition suffisante du théorème 4.2. La calibration reste néanmoins valide et sans arbitrage ; la valeur de $\eta(1 + |\rho|)$ est donc affichée dans `main.py` afin de rendre explicite toute saturation.

## 7. Validation par tests unitaires (`test_model.py`)

Plutôt que de figer des valeurs numériques arbitraires, la suite `pytest` vérifie directement les propriétés mathématiques établies dans les sections 1 à 4 :

- **Invariants analytiques de SSVI et de Black.** Vérification de $w(0, \theta) = \theta$ (`test_atm_total_variance_equals_theta`), des bornes d'arbitrage et de la limite à volatilité nulle du call de Black (`test_black_call_price_bounds`), de la concordance des dérivées analytiques $(w', w'')$ avec les différences finies centrées (`test_derivatives_match_finite_differences`), et de l'exactitude du minimum $\min_k w(k, \theta) = \theta(1 - \rho^2)$ (`test_minimum_total_variance`).
- **Cas limite sans smile et critère de Durrleman.** Contrôle de $g \equiv 1$ pour une variance constante (`test_durrleman_flat_smile_equals_one`) et recouvrement exact de la densité log-normale de Black lorsque $\rho = 0$ et $\eta \to 0$ (`test_flat_smile_density_is_lognormal`).
- **Arbitrage statique et monotonie.** Vérification que $\min_k g(k) \geq 0$ sur $[-3, 3]$ pour une grille de paramètres satisfaisant $\eta(1 + |\rho|) \leq 2$ et $\gamma \in (0, \tfrac{1}{2}]$ (`test_no_butterfly_arbitrage_when_constraint_holds`), détection effective d'un croisement de tranches lorsque $\theta_T$ est inversée (`test_calendar_check`), et validation de la projection par maximum cumulé (`test_atm_curve_is_monotone`).
- **Densités, amplification du bruit et concordance des méthodes.** Vérification de la positivité, de la masse unitaire et de la propriété de martingale $\mathbb{E}^{\mathbb{Q}}[S_T] = F_T$ sur la grille tronquée à $\pm 6\sqrt{\theta_T}$ (`test_density_integrates_to_one_and_is_martingale`), de l'accord entre différences finies (méthode A) et formule analytique de Durrleman (méthode B) (`test_breeden_litzenberger_matches_durrleman`), ainsi que de l'exactitude de `breeden_litzenberger_nonuniform` et de l'amplification en $4\varepsilon / h^2$ sous bruit de marché (`test_breeden_litzenberger_nonuniform_and_noise_amplification`).
- **Reconstitution des paramètres par calibration.** Test bout-en-bout (`test_calibration_recovers_parameters`) sur une nappe synthétique de $5$ maturités ($25$ log-moneyness dans $[-0{,}5,\, 0{,}5]$ par tranche) perturbée par un bruit gaussien centré de $0{,}2$ point de volatilité (`np.random.default_rng(42)`), vérifiant que `calibrate_ssvi` retrouve $(\rho, \eta, \gamma)$ dans les tolérances attendues.

## Références

- Breeden, D. T. et Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621-651.
- Durrleman, V. (2005). *From implied to spot volatilities*. Thèse de doctorat, Princeton University.
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization with application to the valuation of volatility derivatives. Présentation, Global Derivatives & Risk Management, Madrid.
- Gatheral, J. et Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59-71.
- Kellerer, H. G. (1972). Markov-Komposition und eine Anwendung auf Martingale. *Mathematische Annalen*, 198(2), 99-122.
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469-480.
