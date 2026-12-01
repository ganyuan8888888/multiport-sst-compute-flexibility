"""Warm-start the M4 integer master using feasible coordinate improvements to its own objective."""
import numpy as np

from dispatch import profiles
from inputs import DT
from r5_training_admission import margins, predecessor_limits
from recovery import H


def refine_seed(plan, inputs):
    jobs, ctx, _, power = inputs
    inference = ctx["inference"]
    price = ctx["price"]
    schedules = np.asarray(plan, dtype=int).copy()
    active = inference.copy()
    debt = np.zeros_like(active)
    rows = list(jobs.itertuples())
    states = [profiles(job) for job in rows]
    for j, p, t in schedules:
        job = rows[j]
        active[t:t+job.duration,p] += job.nodes
        debt[t:t+job.duration,p] += job.nodes * states[j][1]
    if any(m.min() < -1e-9 for m in margins(active,debt,inference)):
        return schedules

    counts = np.arange(25)
    levels = np.array([4,10,16,21])
    cost_of_seat = np.maximum(0., (counts[:,None]*(1.+levels/6.)-levels**2/12.).max(1))*.012
    own_limit, cross_limit = predecessor_limits()
    for job in sorted(rows,key=lambda item:-item.nodes*item.duration):
        j, n, duration = job.Index, job.nodes, job.duration
        phase, rollback = states[j]
        _, original_port, original_start = schedules[j]
        original_slice = slice(original_start,original_start+duration)
        active[original_slice,original_port] -= n
        debt[original_slice,original_port] -= n*rollback
        starts = np.arange(job.release, min(job.release+job.slack,len(active)-duration)+1)
        slots = starts[:,None]+np.arange(duration)
        # Add the job to each of three possible ports. For the two healthy-port
        # inequalities only the other ports' claims gain this added occupancy.
        a, avail, claim = active[slots], inference[slots], debt[slots]
        healthy = a.sum(axis=2, keepdims=True) - a
        own = .25*(a-avail+claim)+avail
        best = (np.inf,original_port,original_start)
        for p in range(3):
            other = [k for k in range(3) if k!=p]
            own_added = .25*n*(1.+rollback)
            fits = ((a[:,:,p]+n<=24) & (own[:,:,p]+own_added<=own_limit+1e-9)
                    & (own[:,:,p]+own_added+.5*H*healthy[:,:,p]<=cross_limit+1e-9)
                    & ((healthy[:,:,other]+n<=40).all(axis=2))
                    & ((own[:,:,other]+.5*H*(healthy[:,:,other]+n)<=cross_limit+1e-9).all(axis=2))).all(axis=1)
            seats = a[:,:,p].astype(int)
            fees = (DT*n*power[p]/1000.)*(price[slots]@phase)
            fees += .005*n*(starts-job.release)+.032*n*(p!=job.home)
            fees += (cost_of_seat[np.minimum(seats+n,24)]-cost_of_seat[seats]).sum(axis=1)
            for idx in np.flatnonzero(fits):
                candidate = (fees[idx],p,int(starts[idx]))
                if candidate < best: best = candidate
        if not np.isfinite(best[0]):raise ArithmeticError("Previously admissible assignment disappeared")
        _,p,t = best
        schedules[j,1:] = p,t
        active[t:t+duration,p] += n
        debt[t:t+duration,p] += n*rollback
    if any(m.min() < -1e-9 for m in margins(active,debt,inference)):
        raise ArithmeticError("Feasible warm start failed full successor constraints")
    return schedules
