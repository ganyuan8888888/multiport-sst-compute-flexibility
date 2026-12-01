"""Look up a prevalidated reactive dispatch at measured, previously certified day states."""
from time import perf_counter_ns
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from inputs import OUT

class AdmittedCommand:
    def __init__(self):
        normal=np.load(OUT/"day_M4.npz");alternative=np.load(OUT/"day_M4cert.npz")
        slots=pd.read_csv(OUT/"joint_library_members.csv").sort_values("slot")
        self.command=slots.normal_q_kvar.to_numpy()
        self.thermal=np.r_[38.,slots.upper_peak_junction_C.to_numpy()[:-1]]
        self.energy=np.vstack((np.full(3,100.),normal["energy"][:-1]))
        def state(day):return np.concatenate([day["load"],day["seats"],day["pending"]],axis=1)
        self.cells=np.stack([state(normal),state(alternative)],axis=1)
    def query(self,t,power,occupancy,pending,energy,temperature):
        if max(temperature)>self.thermal[t]+1e-7 or np.max(abs(energy-self.energy[t]))>1e-7:return None
        state=np.concatenate((power,occupancy,pending))
        match=np.max(abs(self.cells[t]-state),axis=1)<=1e-7
        return float(self.command[t]) if match.any() else None

def acquire():
    store=AdmittedCommand();timing=[]
    for m in ("M4cert","M4ramp14"):
        d=np.load(OUT/f"day_{m}.npz")
        load,seat,pend,energy,temp,q=[d[x] for x in ("load","seats","pending","energy","Tj","q")]
        for t in range(len(q)):
            entry_energy=energy[t-1] if t else np.full(3,100.)
            entry_temp=temp[t-1] if t else np.full(4,38.)
            values=(t,load[t],seat[t],pend[t],entry_energy,entry_temp)
            for k in range(17):
                begin=perf_counter_ns()
                cmd=store.query(*values)
                elapsed=(perf_counter_ns()-begin)*1.e-3
                if cmd is None or abs(cmd-q[t])>1.e-6:raise ArithmeticError("Issued Q differs from admitted command")
                if k:timing.append((m,t,k,elapsed))
            if store.query(t,load[t]+1000.,seat[t],pend[t],entry_energy,entry_temp) is not None:
                raise ArithmeticError("Out-of-certificate load was admitted")
    pd.DataFrame(timing,columns="method slot repetition query_us".split()).to_csv(OUT/"certified_online_query.csv",index=False)

def identity_exchange():
    jobs=pd.read_csv(OUT/"jobs.csv");output=[]
    for m in ("M1","M2","M3","M4cert","M4ramp14"):
        a=np.load(OUT/f"assign_{m}.npz")["plan"];total=0.;minimum=0.;groups=0
        for signature,g in jobs.groupby(["nodes","checkpoint","duration","role"]):
            ids=g.index.to_numpy();p,s=a[ids,1],a[ids,2]
            delay=s[None,:]-g.release.to_numpy()[:,None]
            cost=.005*signature[0]*delay+.032*signature[0]*(p[None,:]!=g.home.to_numpy()[:,None])
            cost[(delay<0)|(delay>g.slack.to_numpy()[:,None])]=np.inf
            row,col=linear_sum_assignment(cost)
            total+=np.trace(cost);minimum+=cost[row,col].sum();groups+=1
        output.append((m,groups,total,minimum,total-minimum))
    pd.DataFrame(output,columns="method equal_profile_groups assigned_delay_and_placement_USD minimum_within_profiles_USD possible_saving_USD".split()).to_csv(OUT/"fixed_profile_exchange.csv",index=False)

if __name__=="__main__":acquire();identity_exchange()
