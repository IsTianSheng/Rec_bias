"""Finite-budget predeclared endpoint controller primitives (development only)."""
import numpy as np


def minimum_step(gq,gm,delta_q,delta_m,constrain_mass=True,relative_cutoff=1e-6):
    """Minimum Euclidean update on the retained SVD range, with residual audit."""
    A=np.stack([gq,gm]).astype(float) if constrain_mass else np.asarray(gm,float)[None,:]
    target=np.array([delta_q,delta_m],float) if constrain_mass else np.array([delta_m],float)
    if not np.isfinite(A).all() or not np.isfinite(target).all():raise ValueError('nonfinite controller input')
    u,s,v=np.linalg.svd(A,full_matrices=False)
    keep=s>max((s[0] if len(s) else 0)*relative_cutoff,1e-12)
    factors=np.zeros_like(s);factors[keep]=(u.T@target)[keep]/s[keep]
    step=v.T@factors
    return step,{'rank':int(keep.sum()),'requested_rank':A.shape[0],
      'singular_values':s.tolist(),'linear_residual_norm':float(np.linalg.norm(A@step-target)),
      'retained_condition':float(s[keep][0]/s[keep][-1]) if keep.any() else None}


def limit_update(current,step,trust,budget):
    if trust<=0 or budget<=0:raise ValueError('positive radii required')
    current,step=np.asarray(current,float),np.asarray(step,float)
    n=np.linalg.norm(step)
    if n>trust:step=step*(trust/n)
    request=current+step;n=np.linalg.norm(request)
    return request if n<=budget else request*(budget/n)


def feasible_mass_region(phead,n_head,n_tail):
    return 1/(n_tail+1)<=phead<=n_head/(n_head+1)
