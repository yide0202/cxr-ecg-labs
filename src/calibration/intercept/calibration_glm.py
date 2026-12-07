"""Fixed offset-logistic GLM; no alternative calibration methods."""
import warnings
import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning

def fit_intercept(y, z, weights=None, *, maxiter=100, tol=1e-10):
 y=np.asarray(y,dtype=np.float64);z=np.asarray(z,dtype=np.float64)
 if weights is None: weights=np.ones(len(y),dtype=np.float64)
 else: weights=np.asarray(weights,dtype=np.float64)
 assert y.ndim==1 and y.shape==z.shape==weights.shape
 assert np.isfinite(z).all() and np.isin(y,[0.,1.]).all() and np.isfinite(weights).all() and (weights>=0).all()
 assert np.dot(weights,y)>0 and np.dot(weights,1-y)>0
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always')
  result=sm.GLM(y,np.ones((len(y),1),dtype=np.float64),family=sm.families.Binomial(),offset=z,freq_weights=weights).fit(maxiter=maxiter,tol=tol)
 messages=[{'category':type(w.message).__name__,'message':str(w.message)} for w in caught]
 separated=any(issubclass(w.category,PerfectSeparationWarning) for w in caught)
 alpha=float(result.params[0]);se=float(result.bse[0]);score=float(np.dot(weights,expit(z+alpha)-y))
 valid=bool(result.converged) and not separated and np.isfinite([alpha,se,score]).all()
 return dict(alpha=alpha if valid else float('nan'),model_based_se=se if valid else float('nan'),converged=bool(result.converged),valid=bool(valid),perfect_separation=bool(separated),iterations=int(result.fit_history['iteration']),score_residual=score,warnings=messages)