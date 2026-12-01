"""Common feedback recourse on the independent three-phase feeder, verified after each remedy.
Enumerates a feasible P-Q actuation path and retains the least voltage violation. The comparison
uses the same five-minute battery energy window, feeder, thermal and modulation bounds for all methods.
"""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from inputs import OUT
from grid_flexibility import temp_guess
from electrical import electrical_input,BusModel
from multiphase_powerflow import MultiphaseAC,extract_passive
from region_certificate import history
from case_flex_slices import TerminalSection
from rack_transfer import decide_fault,rack_loads,TransferEquipment
from checkpoints import normal
from task_recovery import PortRecovery

class CorrectivePoint:
    def __init__(self,model,trial,day,noise):
        self.model=model;self.row=trial;self.d=day;self.t=trial.slot
        self.p=day["load"][self.t]*(.9+.4*noise[4:7])
        self.b=day["battery"][self.t]
        old=day["energy"][self.t-1] if self.t else np.full(3,100.)
        eff=np.sqrt(.85)
        self.maxbat=np.clip((old-28.)*12.*eff,-100,100)
        self.minbat=np.clip((old-178.)*12./eff,-100,100)
        self.T=temp_guess(trial.ambient_C,day["Tj"][self.t])
        self.mem=history(day,self.t);self.feeder=trial.background;self.supply=trial.source_pu
        self.slot_price=np.load(OUT/"day_input.npz")["price"][self.t]
        self.initial=day["q"][self.t];self.rating=1250.*trial.derating
        self.evaluations=0

    def feasible_grid(self,p,q,prior=None):
        case=self.model.solve(p,q,self.feeder,previous=prior,source_scale=self.supply)
        self.evaluations+=1
        st=self.model.local_statistics(case)
        lim=self.rating*min(st[2:5])
        return case,st,lim

    def saturate(self,p,want,prior):
        q=want
        for _ in range(22):
            case,st,lim=self.feasible_grid(p,q,prior)
            cap=np.sqrt(max(0.,lim**2-p**2))
            update=np.clip(want,-cap,cap)
            if abs(update-q)<4e-6:
                return case,q,st,lim
            q=update;prior=case.v
        raise ArithmeticError("Corrective AC current iteration did not close.")

    def candidate(self,bat):
        phase,amps,loss=electrical_input((self.p-bat)*1000.,self.T)
        pg=(self.p-bat).sum()+loss.sum()/1000.
        site=TerminalSection.make(self.p-bat,bat,self.mem)
        if not site.thermal_ok():return None
        start,q,st,lim=self.saturate(pg,self.row.delivered_Q_kvar,None)
        def key(item):
            state,Q,z,S=item
            short=max(.95-z[0],0.)+max(z[1]-1.05,0.)
            cost=abs(Q-self.row.delivered_Q_kvar)+np.abs(bat-self.b).sum()
            return (round(short,9),cost)
        points=[(start,q,st,lim)]
        if key(points[0])[0]>0:
            _,sens,_=self.model.sensitivities(start,pg,q,self.feeder)
            pu=abs(start.v)/self.model.net.node_volts
            live=self.model.live
            ii=np.where(live)[0] if np.asarray(live).dtype==bool else live
            # Include both limits: nonmonotone slack at different locations can switch the binding bus.
            endpoints=[-self.rating,self.rating]
            for i in (ii[np.argmin(pu[ii])],ii[np.argmax(pu[ii])]):
                if abs(sens[i,1])>1e-11:
                    target=.950001 if pu[i]<.95 else 1.049999
                    endpoints.append(float(np.clip(q+(target-pu[i])/sens[i,1],-self.rating,self.rating)))
            for want in endpoints:
                points.append(self.saturate(pg,want,start.v))
        best=min(points,key=key)
        return key(best),pg,best[1],best[2],amps,site.decay,bat.copy()

    def search(self):
        normal=self.candidate(self.b)
        if normal is None:raise ArithmeticError("The normal pressure point violates an electrical admissibility criterion.")
        tests=[normal]
        if normal[0][0]>0:
            direction=self.maxbat if normal[3][0]<.95 else self.minbat
            for step in np.linspace(1/8.,1.,8):
                trial=self.candidate(self.b+step*(direction-self.b))
                if trial is not None:tests.append(trial)
                if trial is not None and trial[0][0]==0:break
        val,pg,q,z,amps,alpha,b=min(tests,key=lambda row:row[0])
        clip=bool(np.hypot(pg,q)>self.rating*min(z[2:5])+.002)
        if clip:raise ArithmeticError("A proposed corrective command violates actual AC current.")
        return (self.row.method,self.row.sample,self.t,pg,q,*b,z[0],z[1],alpha,amps.max(),z[6],
                z[0]<.95,z[1]>1.05,clip,self.evaluations)

def network_recourse():
    ref=pd.read_csv(OUT/"out_of_sample_smart.csv")
    base=np.load(OUT/"smart_day.npz")
    model=MultiphaseAC(extract_passive(str(base["bus"])))
    design=qmc.Sobol(8,scramble=True,seed=40837).random_base2(7)
    records=[]
    for m,g in ref.groupby("method"):
        day=dict(np.load(OUT/f"day_{m}.npz"))
        for z in g.itertuples():
            if z.below_voltage or z.above_voltage:
                records.append(CorrectivePoint(model,z,day,design[z.sample]).search())
            else:
                records.append((m,z.sample,z.slot,z.active_kW,z.delivered_Q_kvar,*day["battery"][z.slot],z.minimum_pu,
                                z.maximum_pu,z.decay_per_s,z.winding_rms_A,z.kcl_A,False,False,z.above_current_after,0))
    pd.DataFrame(records,columns=["method","sample","slot","P_kW","Q_kvar","bat_A","bat_B","bat_C","minimum_pu",
                                  "maximum_pu","decay_s","peak_A","KCL_A","under","over","above_current","PF_calls"]).to_csv(OUT/"common_voltage_recourse.csv",index=False)

def standby_frontier():
    plant=rack_loads("M4");base=normal("M4",save=False);equip=TransferEquipment()
    price=np.load(OUT/"day_input.npz")["price"];out=[];stored={}
    for slot in (48,96,144,168,216,252):
        for budget in range(13):
            for failed in range(3):
                mask,route,circuit,ris,ele=decide_fault("M4",slot,failed,plant,arm_limit=budget)
                ix=(slot,failed,mask)
                if ix not in stored:
                    game=PortRecovery("M4",failed,slot,6,base,wiring=(route,circuit,plant[0]))
                    stored[ix]=game.run()[0]
                z=stored[ix];n=sum(bin(q).count("1") for q in mask)
                cost=n*equip.armed_standby_w*price[slot]/1e6/12.
                out.append((budget,slot,failed+1,n,cost,z["all_restored"],z["recovery_electricity_USD"],
                            z["final_debt_server_s"],z["rollback_at_fault_server_s"],cost+z["recovery_electricity_USD"]))
    pd.DataFrame(out,columns=["budget","slot","port","armed","standby_USD","restored","recovery_USD","debt","rollback","total_USD"]).to_csv(OUT/"standby_budget_frontier.csv",index=False)

if __name__=="__main__":
    import sys
    with threadpool_limits(1):
        if "standby" in sys.argv:standby_frontier()
        else:network_recourse()
