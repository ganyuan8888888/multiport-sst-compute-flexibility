"""Solve a reduced integer schedule, certify its objective using the full LP relaxation."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp


def certified_incumbent(cost,nopt,mat,rows,bounds,choices,incumbent,lower,allowed_gap):
    if incumbent is None:return None
    lookup={tuple(map(int,r)) for r in incumbent}
    selection=np.fromiter((tuple(r) in lookup for r in choices),dtype=float,count=nopt)
    if int(selection.sum())!=len(incumbent):return None
    tail=mat[:,nopt:].tocoo()
    upper=np.asarray(rows.h);lhs=np.asarray(rows.l)
    if (np.any(tail.data>=0) or not np.isfinite(upper[tail.row]).all() or
            np.isfinite(lhs[tail.row]).any() or np.bincount(tail.row).max()>1):return None
    activity=mat[:,:nopt]@selection
    auxiliary=bounds.lb[nopt:].copy()
    np.maximum.at(auxiliary,tail.col,(activity[tail.row]-upper[tail.row])/(-tail.data))
    x=np.r_[selection,auxiliary];values=mat@x
    if (np.any(x>bounds.ub+1e-8) or np.any(x<bounds.lb-1e-8) or
            np.any(values>upper+1e-8) or np.any(values<lhs-1e-8)):return None
    value=float(cost@x);gap=max(0.,value-lower)/max(abs(value),1e-12)
    if gap<=allowed_gap:
        return SimpleNamespace(x=x,fun=value,mip_gap=gap,mip_dual_bound=lower,message="full LP bound, verified incumbent")
    return None


def solve(cost,nopt,mat,rows,bounds,options,choices,incumbent,admit_seed=False):
    init=perf_counter()
    cost=np.asarray(cost)
    binary=np.arange(len(cost))<nopt
    full=LinearConstraint(mat,rows.l,rows.h)
    relaxed=milp(cost,bounds=bounds,constraints=full,options={"threads":1,"presolve":True,"time_limit":options["time_limit"]})
    if relaxed.status!=0 or relaxed.x is None:
        return milp(cost,integrality=binary,bounds=bounds,constraints=full,options=options)
    # The input plan is optional. All jobs are free in the unrestricted
    # relaxation. A restricted incumbent can be issued only with a global bound.
    lower=float(relaxed.fun)
    if admit_seed:
        witness=certified_incumbent(cost,nopt,mat,rows,bounds,choices,incumbent,lower,options["mip_rel_gap"])
        if witness is not None:return witness
    keep=relaxed.x[:nopt]>1e-7
    if incumbent is not None:
        preferred={tuple(map(int,r)) for r in incumbent}
        keep |= np.fromiter((tuple(r) in preferred for r in choices),dtype=bool,count=nopt)
    chosen=np.r_[keep,np.ones(len(cost)-nopt,dtype=bool)]
    A=mat[:,chosen]
    ans=milp(cost[chosen],integrality=binary[chosen],bounds=Bounds(bounds.lb[chosen],bounds.ub[chosen]),
             constraints=LinearConstraint(A,rows.l,rows.h),
             options=dict(options,time_limit=min(5.,options["time_limit"]),mip_rel_gap=.002))
    if ans.x is not None:
        gap=max(0.,float(ans.fun-lower))/max(abs(ans.fun),1e-12)
        if gap<=options["mip_rel_gap"]+1e-10:
            x=np.zeros(len(cost));x[chosen]=ans.x
            values=mat@x
            if np.max(np.maximum(values-rows.h,np.array(rows.l)-values))>1e-5 or np.max(np.abs(x[:nopt]-np.rint(x[:nopt])))>1e-6:
                raise ArithmeticError("Certified scheduling witness violates a full model row")
            return SimpleNamespace(x=x,fun=float(ans.fun),mip_gap=gap,mip_dual_bound=lower,message="full LP bound")
    return milp(cost,integrality=binary,bounds=bounds,constraints=full,
                options=dict(options,time_limit=max(1.,options["time_limit"]-perf_counter()+init)))
