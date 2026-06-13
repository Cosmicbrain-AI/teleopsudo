"""One-Euro filter: it should denoise at rest yet barely lag a fast ramp."""

import numpy as np

from mimicxr.filters.one_euro import OneEuro


def test_denoises_constant_signal():
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(0)
    dt = 1 / 90.0
    out = []
    for _ in range(300):
        out.append(f(1.0 + rng.normal(0, 0.1), dt))
    tail = np.array(out[100:])
    # filtered noise std should be much smaller than the input noise std (0.1)
    assert tail.std() < 0.03
    assert abs(tail.mean() - 1.0) < 0.02


def test_higher_beta_reduces_lag_on_motion():
    dt = 1 / 90.0

    def ramp_lag(beta):
        f = OneEuro(min_cutoff=1.0, beta=beta)
        err = []
        for k in range(400):
            x = 0.01 * k
            y = f(x, dt)
            if k > 150:
                err.append(abs(float(y) - x))
        return float(np.mean(err))

    lag_low = ramp_lag(0.0)     # speed coefficient off: most lag
    lag_high = ramp_lag(0.2)    # speed coefficient on: less lag when moving
    assert lag_high < lag_low
    # and the adaptive filter keeps lag modest in absolute terms
    assert lag_high < 0.1


def test_reset_clears_state():
    f = OneEuro()
    dt = 1 / 90.0
    for _ in range(10):
        f(5.0, dt)
    f.reset()
    # first sample after reset is returned (nearly) unfiltered
    y = f(0.0, dt)
    assert abs(y) < 1e-6
