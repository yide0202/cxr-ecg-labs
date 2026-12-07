import numpy as np
import pandas as pd
from scipy.special import expit
from calibration import fit_temperature,slope_diagnostic

def test_temperature_guard_and_positive_scale():
    rng=np.random.default_rng(731)
    z=rng.normal(size=500)*3
    y=rng.binomial(1,expit(z/2))
    f=pd.DataFrame({'label':y,'logit':z,'split':'validation'})
    r=fit_temperature(f)
    assert np.isfinite(r['temperature']) and r['temperature']>0
    assert r['validation_NLL_after']<=r['validation_NLL_before']+1e-9
    assert np.array_equal(z>=0,z/r['temperature']>=0)
    f['split']='test'
    try:fit_temperature(f)
    except RuntimeError:pass
    else:raise AssertionError('Test-fitting guard failed')

def test_slope_diagnostic():
    rng=np.random.default_rng(23)
    z=rng.normal(size=1000)
    y=rng.binomial(1,expit(-.4+.7*z))
    s=slope_diagnostic(y,z,np.arange(len(y)))
    assert s['converged'] and not s['slope_applied_as_correction']
    assert s['slope_ci95_low']<=s['calibration_slope']<=s['slope_ci95_high']
