"""Improve normal training cost with the full M4 predecessor and firm fault windows."""
import numpy as np
from dispatch import profiles
from inputs import DT
from r5_training_admission import admissible
from standby_gang_predecessor import SLOTS


def improve(plan,inputs):
    jobs,context,idle,power=inputs
    inference=context["inference"]
    price=context["price"]
    occupancy=np.zeros_like(inference)
    debt=np.zeros_like(occupancy)
    locked=np.zeros(len(occupancy),bool)
    for s in SLOTS:locked[s-1:s+6]=True
    jobrows=list(jobs.itertuples())
    profiles_by_job=[profiles(j) for j in jobrows]
    choice=np.asarray(plan).copy()
    def write(j,p,t,sign):
        task=jobrows[j];w=slice(t,t+task.duration)
        occupancy[w,p]+=sign*task.nodes
        debt[w,p]+=sign*profiles_by_job[j][1]*task.nodes
    for j,p,t in choice:write(j,p,t,1)
    if not admissible(occupancy+inference,debt,inference):
        raise ArithmeticError("Job improvement started with an inadmissible schedule")
    def feasible(t,p,job):
        w=slice(t,t+job.duration)
        seats=occupancy[w].copy();back=debt[w].copy()
        seats[:,p]+=job.nodes
        back[:,p]+=profiles_by_job[job.Index][1]*job.nodes
        return admissible(seats+inference[w],back,inference[w])
    def objective(j,p,t):
        job=jobrows[j];span=slice(t,t+job.duration)
        kwh=DT*job.nodes*profiles_by_job[j][0]*power[p]
        fee=.005*job.nodes*(t-job.release)+.032*job.nodes*(p!=job.home)
        return float(kwh@price[span]/1000.+fee)
    # Protect the issued duty in each outage window, including its thermal lead-in.
    for _ in range(2):
        changed=0
        for j in sorted(range(len(jobs)),key=lambda k:-jobrows[k].duration*jobrows[k].nodes):
            _,port,start=choice[j];job=jobrows[j]
            if locked[start:start+job.duration].any():continue
            write(j,port,start,-1)
            best=(objective(j,port,start),port,start)
            for t in range(job.release,min(288-job.duration,job.release+job.slack)+1):
                if locked[t:t+job.duration].any():continue
                for p in range(3):
                    fee=objective(j,p,t)
                    if fee<best[0]-1e-10 and feasible(t,p,job):best=(fee,p,t)
            _,pp,tt=best;choice[j,1:]=(pp,tt)
            write(j,pp,tt,1);changed+= (pp,tt)!=(port,start)
        if not changed:break
    if (occupancy+inference).max()>24 or (occupancy<0).any() or int(occupancy.sum())!=int((jobs.duration*jobs.nodes).sum()):
        raise ArithmeticError("Training placement exceeds physical capacity or changes service")
    if not admissible(occupancy+inference,debt,inference):
        raise ArithmeticError("Issued training schedule failed recovery admission")
    return choice
