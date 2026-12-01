"""NanoReleaseLab TRACE-3: exactly three release models and reproducible selection.

Models: (1) unit-asymptote first-order; (2) unit-asymptote Weibull;
(3) ideal uniform homogeneous spherical Fickian diffusion with perfect sink.
Units: time in hours, release as fraction in [0,1].

All models are hypotheses or fitted descriptions; none makes clinical predictions.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.optimize import least_squares, minimize_scalar, brentq

MODELS = ('first_order','weibull','sphere')


def sphere_shape(z):
    """Released fraction for a uniform sphere for z = D*t/R^2 >= 0.

    Small-z asymptote removes the truncation artefact of the long-time eigenseries.
    For z < 0.015, F = 6 sqrt(z/pi) - 3 z plus exponentially small terms.
    Else 180-term eigenseries. Exact at z=0, continuity near branch boundary.
    """
    arr = np.asarray(z, dtype=float)
    if np.any(~np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError('z must be finite and nonnegative')
    flat = arr.reshape(-1)
    out = np.zeros(flat.size, dtype=float)
    small = (flat > 0)&(flat < 0.015)
    out[small] = 6*np.sqrt(flat[small]/np.pi) - 3*flat[small]
    big = flat >= 0.015
    if np.any(big):
        n = np.arange(1,181,dtype=float)
        exponent = -np.pi**2 * flat[big,None] * n[None,:]**2
        retained = 6/np.pi**2 * np.sum(np.exp(exponent)/(n[None,:]**2),axis=1)
        out[big] = 1-retained
    out=np.clip(out,0.0,1.0)
    return float(out[0]) if arr.ndim==0 else out.reshape(arr.shape)


def predict(model: str, t_h, params):
    """Parameterisation:
    first_order: [tau_h] so k_h^-1 = 1/tau_h
    weibull: [tau_h,beta]
    sphere: [tau_diff_h] with tau_diff_h = R^2 / D_eff, only combination
    identifiable from a curve unless radius is externally verified.
    """
    if model not in MODELS: raise ValueError(f'Unrecognised model {model}')
    t=np.asarray(t_h,dtype=float)
    if np.any(~np.isfinite(t)) or np.any(t<0): raise ValueError('Times must be finite and nonnegative')
    p=np.asarray(params,dtype=float)
    if p.size!=(2 if model=='weibull' else 1) or np.any(p<=0) or not np.all(np.isfinite(p)):
        raise ValueError('Invalid model parameters')
    if model=='first_order': return -np.expm1(-t/p[0])
    if model=='sphere': return sphere_shape(t/p[0])
    z=np.exp(np.clip(p[1]*np.log(np.maximum(t/p[0],1e-300)),-700,700))
    return np.where(t==0,0.,-np.expm1(-z))


def threshold_time(model, params, q):
    if not 0<q<1: raise ValueError('Threshold must lie in (0,1)')
    p=np.asarray(params,float)
    if model=='first_order': return float(-p[0]*np.log1p(-q))
    if model=='weibull': return float(p[0]*(-np.log1p(-q))**(1/p[1]))
    if model=='sphere':
        z = brentq(lambda x:sphere_shape(x)-q,1e-12,5,xtol=1e-12)
        return float(p[0]*z)
    raise ValueError(model)


@dataclass
class Fit:
    model:str
    status:str
    params:tuple
    rmse_pp:float
    mae_pp:float
    n:int
    message:str=''


def fit(model,t,y):
    if model not in MODELS: raise ValueError(model)
    t=np.asarray(t,float);y=np.asarray(y,float)
    if len(t)!=len(y) or len(t)<3 or np.any(~np.isfinite(t)) or np.any(~np.isfinite(y)) or np.any(t<0) or np.any((y<0)|(y>1)):
        return Fit(model,'invalid',tuple(),np.nan,np.nan,len(t),'Invalid fitting input or too few points')
    if model=='weibull' and len(t)<5:
        return Fit(model,'insufficient',tuple(),np.nan,np.nan,len(t),'Need >=5 observations for two parameters')
    tpos=t[t>0]; peak=float(np.max(tpos)) if len(tpos) else 1.
    low=max(1e-5,peak/1e6);hi=max(peak*1e3,1.)
    logs=(float(np.log(low)),float(np.log(hi)))
    def score_tau(lgt):
        yp=np.asarray(predict(model,t,[np.exp(lgt)]),float)
        return float(np.sum((yp-y)**2))
    try:
        if model!='weibull':
            sol=minimize_scalar(score_tau, bounds=logs,method='bounded', options={'xatol':1e-7,'maxiter':180})
            if not sol.success: raise RuntimeError(sol.message)
            p=(float(np.exp(sol.x)),)
        else:
            solbest=None
            for b0 in [0.55,1.0,1.7]:
                def residual(q):
                    par=np.exp(q)
                    return np.asarray(predict('weibull',t,par),float)-y
                x0=np.array([np.log(np.clip(np.median(tpos) if len(tpos) else peak,low,hi)), np.log(b0)])
                sol=least_squares(residual,x0,bounds=([logs[0],np.log(.15)],[logs[1],np.log(6)]),max_nfev=140,ftol=1e-9,xtol=1e-9)
                if solbest is None or np.sum(sol.fun**2)<np.sum(solbest.fun**2):solbest=sol
            if not solbest.success and solbest.status<=0:raise RuntimeError(solbest.message)
            p=tuple(np.exp(solbest.x).tolist())
        yp=np.asarray(predict(model,t,p),float)
        if np.any(~np.isfinite(yp)):raise RuntimeError('Nonfinite predictions')
        return Fit(model,'success',p,float(100*np.sqrt(np.mean((yp-y)**2))),float(100*np.mean(np.abs(yp-y))),len(t))
    except (RuntimeError,ValueError,FloatingPointError,OverflowError) as e:
        return Fit(model,'failed',tuple(),np.nan,np.nan,len(t),str(e))


def threshold_evidence(t,y,q):
    """What was observed about q? A monotone latent release is assumed.

    Returns interval that contains crossing when y has a crossing. Exact sample
    value is reported but the underlying crossing remains in [previous, sample].
    """
    t=np.asarray(t,float); y=np.asarray(y,float)
    if len(t)<2 or np.any(np.diff(t)<=0) or np.any(np.diff(y)<-1e-9):
        return {'status':'invalid', 'lower_h':np.nan,'upper_h':np.nan,'sampled_exact':False}
    if y[0]>=q:
        return {'status':'left_censored','lower_h':0.,'upper_h':float(t[0]),'sampled_exact':bool(np.isclose(y[0],q))}
    hit=np.flatnonzero(y>=q)
    if not len(hit):
        return {'status':'right_censored','lower_h':float(t[-1]),'upper_h':np.inf,'sampled_exact':False}
    j=int(hit[0]); return {'status':'interval','lower_h':float(t[j-1]),'upper_h':float(t[j]),'sampled_exact':bool(np.isclose(y[j],q))}


def compatible(predicted_h,ev):
    if not np.isfinite(predicted_h) or ev['status']=='invalid':return np.nan
    lo,hi=ev['lower_h'],ev['upper_h']
    return bool(predicted_h>=lo-1e-9 and predicted_h<=hi+1e-9)


def observation_views(df):
    """Keep same pre-screen as previous project; raw rows never modified."""
    profiles=[]
    for pid,g in df.groupby('global_profile_id',sort=True):
        g=g.sort_values('time_h',kind='stable')
        d=g[np.isfinite(g.time_h)&np.isfinite(g.release_percent)&(g.time_h>=0)&g.release_percent.between(0,100)]
        d=d.drop_duplicates('time_h',keep='first').sort_values('time_h')
        y=d.release_percent.to_numpy(float)/100.
        span=(np.max(y)-np.min(y)) if len(y) else 0
        hasflags=bool(g.any_point_quality_flag.fillna(False).astype(bool).any())
        strict=(len(d)>=6 and span>=.15 and not hasflags)
        temporal=(strict and len(d)>=9 and np.sum((y>=.1)&(y<=.9))>=3)
        profiles.append({'pid':str(pid),'data':d,'strict':bool(strict),'temporal':bool(temporal),'n_raw':len(g),'n_valid':len(d),'hasflags':hasflags})
    return profiles


def stable_group_key(meta_row):
    """Study-aware grouping using available source IDs; not proven across A/B papers."""
    r=meta_row
    cohort=str(r.get('cohort',''))
    paper=r.get('source_paper_id')
    doi=r.get('study_doi')
    study=r.get('source_study_ref')
    if isinstance(doi,str) and doi.strip():return 'doi:'+doi.lower().strip()
    if isinstance(paper,(int,float)) and np.isfinite(paper):return 'source_paper:'+cohort+':'+str(int(paper))
    if isinstance(study,str) and study.strip():return 'study:'+cohort+':'+study.strip()
    return 'unlinked:'+str(r.get('global_profile_id','unknown'))

