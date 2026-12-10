"""Unit tests on mathematical invariants of model.py. Run with:  pytest test_model.py -v"""

import numpy as np

import model

TRUE_RHO = -0.3
TRUE_ETA = 1.2
TRUE_GAMMA = 0.4
MATURITIES = np.array([0.05, 0.1, 0.25, 0.5, 1.0])
THETA_CURVE = 0.6**2 * MATURITIES
FORWARD = 60000.0


def test_atm_total_variance_equals_theta():
    for theta in THETA_CURVE:
        w_atm = model.ssvi_total_variance(0.0, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA)
        assert np.isclose(w_atm, theta)


def test_black_call_price_bounds():
    strike_prices = np.linspace(20000.0, 120000.0, 50)
    prices = model.black_call_price(FORWARD, strike_prices, 0.1)
    intrinsic_value = np.maximum(FORWARD - strike_prices, 0.0)
    assert np.all(prices >= intrinsic_value) and np.all(prices <= FORWARD)
    zero_vol_prices = model.black_call_price(FORWARD, strike_prices, 1e-12)
    assert np.allclose(zero_vol_prices, intrinsic_value, atol=1e-2)


def test_derivatives_match_finite_differences():
    log_moneyness = np.linspace(-1.0, 1.0, 201)
    theta = THETA_CURVE[2]
    step = 1e-4
    _, first_derivative, second_derivative = model.ssvi_total_variance_derivatives(
        log_moneyness, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA
    )
    w_plus = model.ssvi_total_variance(log_moneyness + step, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA)
    w_center = model.ssvi_total_variance(log_moneyness, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA)
    w_minus = model.ssvi_total_variance(log_moneyness - step, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA)
    numerical_first = (w_plus - w_minus) / (2.0 * step)
    numerical_second = (w_plus - 2.0 * w_center + w_minus) / step**2
    assert np.allclose(first_derivative, numerical_first, atol=1e-6)
    assert np.allclose(second_derivative, numerical_second, atol=1e-4)


def test_durrleman_flat_smile_equals_one():
    log_moneyness = np.linspace(-1.0, 1.0, 101)
    total_variance = 0.2 * np.ones_like(log_moneyness)
    zero_derivative = np.zeros_like(log_moneyness)
    assert np.allclose(model.durrleman_g(log_moneyness, total_variance, zero_derivative, zero_derivative), 1.0)


def test_no_butterfly_arbitrage_when_constraint_holds():
    log_moneyness_grid = np.linspace(-3.0, 3.0, 1201)
    for rho in (-0.7, -0.3, 0.0, 0.4, 0.8):
        max_eta = 2.0 / (1.0 + abs(rho))
        for eta in (0.3 * max_eta, 0.8 * max_eta, max_eta):
            for gamma in (0.1, 0.3, 0.5):
                min_g = model.check_butterfly_arbitrage(log_moneyness_grid, THETA_CURVE, rho, eta, gamma)
                assert np.all(min_g >= 0.0)


def test_minimum_total_variance():
    theta = THETA_CURVE[2]
    log_moneyness = np.linspace(-3.0, 3.0, 20001)
    total_variance = model.ssvi_total_variance(log_moneyness, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA)
    assert np.isclose(np.min(total_variance), theta * (1.0 - TRUE_RHO**2), rtol=1e-6)


def test_flat_smile_density_is_lognormal():
    theta = THETA_CURVE[2]
    strike_prices = np.linspace(20000.0, 140000.0, 1001)
    log_moneyness = np.log(strike_prices / FORWARD)
    ssvi_flat_density = model.density_from_durrleman(log_moneyness, theta, 0.0, 1e-8, TRUE_GAMMA) / strike_prices
    reference_density = model.lognormal_density(strike_prices, FORWARD, theta)
    assert np.allclose(ssvi_flat_density, reference_density, rtol=1e-5, atol=1e-10)


def test_density_integrates_to_one_and_is_martingale():
    theta = THETA_CURVE[1]
    half_span = 6.0 * np.sqrt(theta)
    strike_prices = np.linspace(FORWARD * np.exp(-half_span), FORWARD * np.exp(half_span), 4001)
    log_moneyness = np.log(strike_prices / FORWARD)
    density = model.density_from_durrleman(log_moneyness, theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA) / strike_prices
    assert np.all(density >= 0.0)
    assert np.isclose(np.trapezoid(density, strike_prices), 1.0, atol=2e-3)
    assert np.isclose(np.trapezoid(strike_prices * density, strike_prices), FORWARD, rtol=2e-3)


def test_breeden_litzenberger_matches_durrleman():
    theta = THETA_CURVE[1]
    half_span = 6.0 * np.sqrt(theta)
    strike_prices = np.linspace(FORWARD * np.exp(-half_span), FORWARD * np.exp(half_span), 4001)
    total_variance = model.ssvi_total_variance(
        np.log(strike_prices / FORWARD), theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA
    )
    call_prices = model.black_call_price(FORWARD, strike_prices, total_variance)
    strikes_inner, density_fd = model.breeden_litzenberger_density(strike_prices, call_prices)
    density_durrleman = (
        model.density_from_durrleman(
            np.log(strikes_inner / FORWARD), theta, TRUE_RHO, TRUE_ETA, TRUE_GAMMA
        )
        / strikes_inner
    )
    assert np.max(np.abs(density_fd - density_durrleman)) < 1e-3 * np.max(density_durrleman)


def test_breeden_litzenberger_nonuniform_and_noise_amplification():
    irregular_strikes = np.array([10000.0, 12000.0, 15000.0, 21000.0, 30000.0])
    _, second_derivative = model.breeden_litzenberger_nonuniform(irregular_strikes, irregular_strikes**2)
    assert np.allclose(second_derivative, 2.0)

    step = 1000.0
    uniform_strikes = np.arange(30000.0, 90001.0, step)
    call_prices = model.black_call_price(FORWARD, uniform_strikes, 0.05)
    _, density_nonuniform = model.breeden_litzenberger_nonuniform(uniform_strikes, call_prices)
    _, density_uniform = model.breeden_litzenberger_density(uniform_strikes, call_prices)
    assert np.allclose(density_nonuniform, density_uniform)

    eps = 50.0
    alternating_noise = eps * (-1.0) ** np.arange(len(uniform_strikes))
    _, density_noisy = model.breeden_litzenberger_nonuniform(uniform_strikes, call_prices + alternating_noise)
    assert np.allclose(np.abs(density_noisy - density_nonuniform), 4.0 * eps / step**2)
    assert np.any(density_noisy < 0.0)


def test_calendar_check():
    log_moneyness_grid = np.linspace(-1.5, 1.5, 301)
    assert model.check_calendar_arbitrage(log_moneyness_grid, THETA_CURVE, TRUE_RHO, TRUE_ETA, TRUE_GAMMA) >= 0.0
    assert model.check_calendar_arbitrage(log_moneyness_grid, THETA_CURVE[::-1], TRUE_RHO, TRUE_ETA, TRUE_GAMMA) < 0.0


def test_atm_curve_is_monotone():
    time_to_maturity = np.array([0.1, 0.1, 0.2, 0.2, 0.5, 0.5])
    log_moneyness = np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
    total_variance = np.array([0.02, 0.02, 0.01, 0.01, 0.05, 0.05])
    maturities, theta_curve = model.atm_total_variance_curve(
        time_to_maturity, log_moneyness, total_variance
    )
    assert np.allclose(maturities, [0.1, 0.2, 0.5])
    assert np.allclose(theta_curve, [0.02, 0.02, 0.05])


def test_calibration_recovers_parameters():
    rng = np.random.default_rng(42)
    k_per_slice = np.linspace(-0.5, 0.5, 25)
    log_moneyness = np.tile(k_per_slice, len(MATURITIES))
    time_to_maturity = np.repeat(MATURITIES, len(k_per_slice))
    theta_per_option = np.repeat(THETA_CURVE, len(k_per_slice))
    true_vol = model.ssvi_implied_volatility(
        log_moneyness, time_to_maturity, theta_per_option, TRUE_RHO, TRUE_ETA, TRUE_GAMMA
    )
    noisy_vol = true_vol + rng.normal(0.0, 0.002, size=len(true_vol))
    rho, eta, gamma = model.calibrate_ssvi(log_moneyness, time_to_maturity, noisy_vol, theta_per_option)
    assert abs(rho - TRUE_RHO) < 0.02
    assert abs(eta - TRUE_ETA) < 0.05
    assert abs(gamma - TRUE_GAMMA) < 0.05
