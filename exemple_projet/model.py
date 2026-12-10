"""SSVI implied volatility surface, static arbitrage checks and risk-neutral densities."""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def black_call_price(forward: float,
                     strike_prices: float | np.ndarray,
                     total_variance: float | np.ndarray) -> float | np.ndarray:
    """Undiscounted Black call price F N(d1) - K N(d2)"""
    log_moneyness = np.log(strike_prices / forward)
    sqrt_w = np.sqrt(total_variance)
    d1 = -log_moneyness / sqrt_w + 0.5 * sqrt_w
    d2 = d1 - sqrt_w
    return forward * norm.cdf(d1) - strike_prices * norm.cdf(d2)


def ssvi_phi_power_law(theta: float | np.ndarray,
                       eta: float,
                       gamma: float) -> float | np.ndarray:
    """Power-law curvature function phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))"""
    return eta / (theta**gamma * (1.0 + theta) ** (1.0 - gamma))


def ssvi_total_variance(log_moneyness: float | np.ndarray,
                        theta: float | np.ndarray,
                        rho: float,
                        eta: float,
                        gamma: float) -> float | np.ndarray:
    """SSVI total implied variance w(k, theta)"""
    phi = ssvi_phi_power_law(theta, eta, gamma)
    z = phi * log_moneyness + rho
    return 0.5 * theta * (1.0 + rho * phi * log_moneyness + np.sqrt(z**2 + 1.0 - rho**2))


def ssvi_total_variance_derivatives(log_moneyness: float | np.ndarray,
                                    theta: float | np.ndarray,
                                    rho: float,
                                    eta: float,
                                    gamma: float) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Return (w, dw/dk, d2w/dk2) for one SSVI slice, in closed form."""
    phi = ssvi_phi_power_law(theta, eta, gamma)
    z = phi * log_moneyness + rho
    radius = np.sqrt(z**2 + 1.0 - rho**2)
    total_variance = 0.5 * theta * (1.0 + rho * phi * log_moneyness + radius)
    first_derivative = 0.5 * theta * phi * (rho + z / radius)
    second_derivative = 0.5 * theta * phi**2 * (1.0 - rho**2) / radius**3
    return total_variance, first_derivative, second_derivative


def durrleman_g(log_moneyness: float | np.ndarray,
                total_variance: float | np.ndarray,
                first_derivative: float | np.ndarray,
                second_derivative: float | np.ndarray) -> float | np.ndarray:
    """Durrleman function g(k); the slice is free of butterfly arbitrage iff g >= 0"""
    term_1 = (1.0 - log_moneyness * first_derivative / (2.0 * total_variance)) ** 2
    term_2 = 0.25 * first_derivative**2 * (1.0 / total_variance + 0.25)
    term_3 = 0.5 * second_derivative
    return term_1 - term_2 + term_3


def density_from_durrleman(log_moneyness: float | np.ndarray,
                           theta: float,
                           rho: float,
                           eta: float,
                           gamma: float) -> float | np.ndarray:
    """Risk-neutral density p(k) of X = ln(S_T / F) for one SSVI slice"""
    total_variance, first_derivative, second_derivative = ssvi_total_variance_derivatives(log_moneyness, theta, rho, eta, gamma)
    g_values = durrleman_g(log_moneyness, total_variance, first_derivative, second_derivative)
    sqrt_w = np.sqrt(total_variance)
    d2 = -log_moneyness / sqrt_w - 0.5 * sqrt_w
    return g_values / np.sqrt(2.0 * np.pi * total_variance) * np.exp(-0.5 * d2**2)


def lognormal_density(strike_prices: float | np.ndarray,
                      forward: float,
                      total_variance: float) -> float | np.ndarray:
    """Black (lognormal) density of S_T with E[S_T] = F and Var[ln S_T] = total_variance"""
    log_moneyness = np.log(strike_prices / forward)
    exponent = -((log_moneyness + 0.5 * total_variance) ** 2) / (2.0 * total_variance)
    return np.exp(exponent) / (strike_prices * np.sqrt(2.0 * np.pi * total_variance))


def breeden_litzenberger_density(strike_prices: np.ndarray,
                                 call_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Density q(K) = d2C/dK2 by central finite differences on a uniform strike grid. Returns the interior strikes and the density on those strikes (the two end points are dropped)
    """
    step = strike_prices[1] - strike_prices[0]
    if step <= 0.0 or not np.allclose(np.diff(strike_prices), step):
        raise ValueError("strike_prices must be strictly increasing and uniformly spaced.")
    second_difference = call_prices[2:] - 2.0 * call_prices[1:-1] + call_prices[:-2]
    density = second_difference / step**2
    return strike_prices[1:-1], density


def breeden_litzenberger_nonuniform(strike_prices: np.ndarray,
                                    call_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Discrete second derivative d2C/dK2 on a non-uniform strike grid to demonstrate that differentiating raw market quotes amplifies noise
    and produces oscillations or negative densities. Returns interior strikes and raw density
    """
    if not np.all(np.diff(strike_prices) > 0.0):
        raise ValueError("strike_prices must be strictly increasing.")
    step_left = strike_prices[1:-1] - strike_prices[:-2]
    step_right = strike_prices[2:] - strike_prices[1:-1]
    slope_left = (call_prices[1:-1] - call_prices[:-2]) / step_left
    slope_right = (call_prices[2:] - call_prices[1:-1]) / step_right
    density = 2.0 * (slope_right - slope_left) / (step_left + step_right)
    return strike_prices[1:-1], density

def atm_total_variance_curve(time_to_maturity: np.ndarray,
                             log_moneyness: np.ndarray,
                             total_variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ATM total variance theta_T for each maturity, made non-decreasing in T. Inputs are flat arrays with one entry per option. Returns (maturities, theta_curve), both sorted by T.
    """
    maturities = np.unique(time_to_maturity)
    raw_theta = np.empty(len(maturities))
    for i, maturity in enumerate(maturities):
        mask = time_to_maturity == maturity
        k_slice = log_moneyness[mask]
        w_slice = total_variance[mask]
        order = np.argsort(k_slice)
        raw_theta[i] = np.interp(0.0, k_slice[order], w_slice[order])
    theta_curve = np.maximum.accumulate(raw_theta)
    return maturities, theta_curve

def ssvi_implied_volatility(log_moneyness: float | np.ndarray,
                            time_to_maturity: float | np.ndarray,
                            theta: float | np.ndarray,
                            rho: float,
                            eta: float,
                            gamma: float) -> float | np.ndarray:
    """SSVI implied volatility sqrt(w / T)."""
    total_variance = ssvi_total_variance(log_moneyness, theta, rho, eta, gamma)
    return np.sqrt(total_variance / time_to_maturity)


def calibrate_ssvi(log_moneyness: np.ndarray,
                   time_to_maturity: np.ndarray,
                   implied_volatility: np.ndarray,
                   theta_per_option: np.ndarray) -> np.ndarray:
    """Fit (rho, eta, gamma) by least squares in implied volatility under the no-arbitrage constraints.

    theta_per_option holds, for each option, the ATM total variance of its maturity.
    Returns a NumPy array [rho, eta, gamma]. Raises RuntimeError if the optimiser fails.
    """
    def objective(params: np.ndarray) -> float:
        rho, eta, gamma = params
        model_vol = ssvi_implied_volatility(
            log_moneyness, time_to_maturity, theta_per_option, rho, eta, gamma
        )
        return float(np.sum((model_vol - implied_volatility) ** 2))

    initial_guess = np.array([0.0, 1.0, 0.3])
    bounds = [(-0.999, 0.999), (1e-4, 4.0), (1e-3, 0.5)]
    constraints = [
        {"type": "ineq", "fun": lambda p: 2.0 - p[1] * (1.0 + p[0])},
        {"type": "ineq", "fun": lambda p: 2.0 - p[1] * (1.0 - p[0])},
    ]
    result = minimize(objective, initial_guess, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"SSVI calibration failed: {result.message}")
    return result.x


def check_butterfly_arbitrage(log_moneyness_grid: np.ndarray,
                              theta_curve: np.ndarray,
                              rho: float,
                              eta: float,
                              gamma: float) -> np.ndarray:
    """Minimum of the Durrleman function g over the k grid, for each maturity (array of length n_maturities)."""
    min_g = np.empty(len(theta_curve))
    for i, theta in enumerate(theta_curve):
        total_variance, first_derivative, second_derivative = ssvi_total_variance_derivatives(
            log_moneyness_grid, theta, rho, eta, gamma
        )
        g_values = durrleman_g(log_moneyness_grid, total_variance, first_derivative, second_derivative)
        min_g[i] = np.min(g_values)
    return min_g


def check_calendar_arbitrage(log_moneyness_grid: np.ndarray,
                             theta_curve: np.ndarray,
                             rho: float,
                             eta: float,
                             gamma: float) -> float:
    """Smallest value of w(k, T_{i+1}) - w(k, T_i) over the grid and over consecutive maturities."""
    slices = [
        ssvi_total_variance(log_moneyness_grid, theta, rho, eta, gamma)
        for theta in theta_curve
    ]
    total_variance_matrix = np.vstack(slices)
    calendar_gaps = np.diff(total_variance_matrix, axis=0)
    return float(np.min(calendar_gaps))


def probability_below(strike_prices: np.ndarray,
                      density: np.ndarray,
                      level: float) -> float:
    """Risk-neutral probability Q(S_T < level), integrating a density given on a strike grid."""
    mask = strike_prices < level
    return float(np.trapezoid(density[mask], strike_prices[mask]))
