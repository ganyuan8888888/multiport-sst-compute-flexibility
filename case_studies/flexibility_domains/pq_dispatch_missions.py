"""Paired task-release and three-outage experiments at identical battery and feeder settings."""
from pq_case_inputs import scheduled_day, POLICY, result as pq_file, reactive_commands
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
from shapely.geometry import mapping
from shapely.ops import unary_union
from threadpoolctl import threadpool_limits
from daily_action_sections import CommittedJobs, BankThermalState, StorageWindow
from mission_waves import MissionWaves
from pq_service_sections import (OUT, BITS, HOLD, STEPS, TaskSpectrum, ActionSweep, PCCPlane,
    Projection, history, front_history)
from recovery import snapshot,kernel
from recovery_geometry import ForwardOracle
from pq_polygon_sections import build,components

CASES=("Standing jobs","Released jobs","30 min","15 min","5 min")
TARGET=168

@lru_cache(maxsize=1)
def inputs():
    day=scheduled_day()
    return day,CommittedJobs(day,POLICY),MissionWaves(POLICY),np.load(OUT/"day_input.npz")["inference"],reactive_commands().to_numpy()

@lru_cache(maxsize=None)
def verified_guard(cap,e,hot,debt,h):
    inverse=int(kernel(cap,h)[0,e,hot,0])>=debt
    explicit=ForwardOracle(cap).feasible(e,hot,0,debt,h)
    if bool(inverse)!=bool(explicit):
        raise ArithmeticError("A control knot has discrepant inverse and forward classifications")
    return inverse

def adjusted(day,scope,waves,act,t):
    target=dict(day)
    target["load"]=day["load"].copy()
    target["load"][t]=act.load
    seats=day["seats"][t].astype(int).copy()
    roster=list(waves.signals[t])
    if act.job>=0:
        job=scope.jobs[act.job]
        if job.start_slot<t or not (job.release<=act.start<=job.release+job.slack):
            raise ArithmeticError("Single-gang shift violated release, commitment, or deadline")
        seats_day=day["seats"].copy()
        seats_day[job.start_slot:job.stop_slot,job.port]-=job.servers
        seats_day[act.start:act.start+job.duration,act.port]+=job.servers
        if seats_day.max()>24 or seats_day.min()<0 or not np.isclose(seats_day.sum(),day["seats"].sum()):
            raise ArithmeticError("The moved gang changed the contracted work or oversubscribed its destination")
        seats=seats_day[t].astype(int)
        entry=next(j for j in waves.signals[job.start_slot] if j.origin==act.job)
        roster=[j for j in roster if j.origin!=act.job]
        if act.start<=t<act.start+job.duration:
            roster.append(replace(entry,port=act.port,start=act.start))
    # Extract the identical held-out measured segment for every unaffected gang and carry
    # sample offset, checkpoint duty and inter-node lags along with each rescheduled gang.
    wave=np.zeros((int(HOLD/.02),3))
    ix=np.arange(len(wave))
    for j in roster:
        rec=waves.samples[j.record]
        origin=j.offset+waves.count*(t-j.start)
        for lag in j.inter_node_lags:
            wave[:,j.port]+=j.amplitude(t-j.start)*rec[(origin+lag+ix)%len(rec)]
    return target,seats,TaskSpectrum(wave)

def classify(action,seats,day,slot,inf,mem):
    dims=action.size
    rms=action.rms.reshape(-1,4)
    bank=BankThermalState.conditioned(mem,len(rms))
    for delta in STEPS:
        end,_,_=bank.advance(rms,delta)
    heat=end[:,1:].reshape(*dims,3)
    flags=np.ones((3,*dims),bool)
    for j,bits in enumerate(BITS):
        for i,u in enumerate(action.u):
            battery=action.path.setting(bits,u)
            energy=StorageWindow.step(action.path.store.energy,battery,HOLD)
            for port in range(3):
                state=snapshot(port,seats,energy,heat[j,i],day["pending"][slot,port],inf[slot])
                for b,h in enumerate((6,3,1)):
                    flags[b,j,i]&=verified_guard(*map(int,state),h)
    return flags

def section(task):
    slot,full=task
    day,scope,waves,inference,reactive=inputs()
    # Signed P is needed for the low-load overnight slice. At 14:00 only the
    # positive-import operating quadrant is reachable with the standing commitments.
    if full:
        pcc=PCCPlane(day,2.5,5.,slot)
        knots=161
    else:
        pcc=PCCPlane(day,2.5,5.,slot,[reactive[slot]],(-1250.,1250.))
        knots=49
    mem=history(day,slot)
    src=front_history(day,slot)
    masks=np.zeros((len(CASES),*pcc.shape),bool)
    log=[]
    for i,act in enumerate(scope.action_set(slot)):
        trial,seats,measured=adjusted(day,scope,waves,act,slot)
        action=ActionSweep(trial,knots,measured,slot)
        decision=Projection(pcc,action,mem,src)
        good=decision.at(None)["temp"]
        if i==0:masks[0]=good
        masks[1]|=good
        guards=classify(action,seats,day,slot,inference,mem)
        for j,guard in enumerate(guards):
            if np.all(guard):recover=good
            elif not np.any(guard):recover=np.zeros_like(good)
            else:recover=decision.at(None,guard)["temp"]
            masks[j+2]|=recover
        log.append((slot,full,act.job,act.port,act.start,*act.load,*seats,knots))
    if np.any(masks[0]&~masks[1]) or any(np.any(masks[i+1]&~masks[i]) for i in range(1,4)):
        raise ArithmeticError("Job release or a longer recovery window removed feasible witnesses")
    return slot,full,pcc.p,pcc.q,masks,log

def run():
    calls=[(TARGET,True),*((k,False) for k in range(0,288,6))]
    with ProcessPoolExecutor(4) as pool:
        values=list(pool.map(section,calls,chunksize=1))
    _,_,p,q,fields,_=values[0]
    np.savez_compressed(pq_file("dispatch_release_plane.npz"),p=p,q=q,masks=fields,names=CASES)
    geos=[];tracks=[]
    for name,field in zip(CASES,fields):
        geo,cover=build(field,p,q)
        geos.append(geo);tracks.append(cover)
    # Retain the narrow-region geometry wherever it was already witnessed by a
    # looser case, to avoid intersections caused solely by different line fitting.
    for i,j in ((4,3),(3,2),(0,1),(2,1)):
        geos[j]=unary_union((geos[j],geos[i]))
    for i,g in enumerate(geos):
        equals=[j for j,t in enumerate(fields) if np.array_equal(fields[i],t)]
        combined=unary_union([geos[j] for j in equals])
        for j in equals:geos[j]=combined
    document=[];audit=[]
    for n,g,r in zip(CASES,geos,tracks):
        excess=g.difference(r).area
        if excess>1.e-5 or len(components(g))!=len(components(r)):
            raise ArithmeticError("Polygon changed a component or escaped the corner-tested cover")
        document.append(dict(type="Feature",properties={"condition":n},geometry=mapping(g)))
        audit.append((n,r.area,g.area,len(components(g)),excess))
    (pq_file("dispatch_release_regions.geojson")).write_text(json.dumps(dict(type="FeatureCollection",features=document)),encoding="utf8")
    pd.DataFrame(audit,columns=["condition","grid_cover_area","polygon_area","components","outside_area"]).to_csv(pq_file("dispatch_release_area.csv"),index=False)
    panels=values[1:]
    clock=np.array([row[0] for row in panels])
    target=np.load(pq_file("pq_daily_conditioned_sections.npz"))
    if not np.array_equal(clock,target["slots"]):raise ArithmeticError("Daily slots do not align")
    np.savez_compressed(pq_file("dispatch_release_daily.npz"),slots=clock,p=panels[0][2],q=[z[3][0] for z in panels],
                        masks=np.stack([z[4][:,0,:] for z in panels]),names=CASES,schedule=target["schedule"])
    pd.DataFrame([r for trial in values for r in trial[-1]],columns=["slot","full_plane","job","dest","start","A_kW","B_kW","C_kW","A_seats","B_seats","C_seats","knots"]).to_csv(pq_file("dispatch_release_jobs.csv"),index=False)
    f=values[0];day=panels[list(clock).index(TARGET)]
    j=np.searchsorted(q,day[3][0]);ix=np.searchsorted(day[2],p)
    checks=[]
    for k,name in enumerate(CASES):
        agree=fields[k,j-1]==fields[k,j]
        diff=agree&(fields[k,j]!=day[4][k,0,ix]);checks.append((name,agree.sum(),diff.sum()))
        if diff.sum()>2:raise ArithmeticError("Plane and exactly scheduled Q disagree")
    pd.DataFrame(checks,columns=["condition","paired","differences"]).to_csv(pq_file("dispatch_release_crosscheck.csv"),index=False)
    print(pd.DataFrame(audit).to_string(index=False),flush=True)

if __name__=="__main__":
    with threadpool_limits(1):run()
