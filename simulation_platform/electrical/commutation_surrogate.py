"""Fast per-bridge semiconductor loss and thermal propagation for schedule evaluation.

A signed edge current retains soft switching and internal circulating current.
The static fit uses only space-filling design points, independent of daily
schedules. Nominal daily wafer temperatures and losses are never fit targets.
The original hard-switching bound remains separately available for certification.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from electrical import flow_phi,exact_cycle,VDC,device
from commutation_losses import Curves,switching_cycle
from thermal import rainflow,relative_range
from inputs import OUT

def calibration():
    curves=Curves()
    points=qmc.Sobol(4,scramble=True,seed=88137).random_base2(10)
    rows=[]
    for row in points:
        net=-100e3+row[:3]*550e3
        temperature=25.+100.*row[3]
        phase=flow_phi(net)
        if np.max(abs(phase))>.85:continue
        detailed=switching_cycle(curves,phase,temperature)
        edge=detailed.transition_a[:,0]
        for p in range(4):
            base=.5*detailed.rms[p]**2*curves.resistance(detailed.rms[p],temperature)
            excess=detailed.semiconductor[p].mean()-base
            rows.append((edge[p],temperature,excess,*net))
    pd.DataFrame(rows,columns="signed_edge_A temperature_C edge_loss_W P_A_W P_B_W P_C_W".split()).to_csv(OUT/"loss_fit_workpoints.csv",index=False)

class LossSurface:
    def __init__(self):
        self.curves=Curves()
        d=pd.read_csv(OUT/"loss_fit_workpoints.csv")
        x=d[["signed_edge_A","temperature_C"]].to_numpy()
        self.model=LinearNDInterpolator(x,d.edge_loss_W.to_numpy(),rescale=True)
        self.nearest=NearestNDInterpolator(x,d.edge_loss_W.to_numpy(),rescale=True)

    def at(self,rms,edge,temperature):
        queries=np.column_stack((edge,temperature))
        estimate=self.model(queries)
        outside=~np.isfinite(estimate)
        if np.any(outside):estimate[outside]=self.nearest(queries[outside])
        ohmic=.5*rms*rms*self.curves.resistance(rms,temperature)
        return np.maximum(0.,ohmic+estimate),bool(outside.any())

    def mission(self,phases,dt=300.,ambient=38.):
        rth=self.curves.data["foster_K_W"];tau=self.curves.data["foster_s"]
        a=np.exp(-dt/tau);b=np.exp(-dt/180.)
        poles=np.zeros((4,len(rth)));plate=0.;t=np.full(4,ambient)
        out=[]
        for phase in phases:
            _,rms,knot,amps,_=exact_cycle(phase/(2*np.pi),np.full(4,VDC),return_trace=True)
            edge=np.array([np.interp((p/(2*np.pi))%1.,knot,amps[:,i]) for i,p in enumerate(phase)])
            for it in range(20):
                loss,extra=self.at(rms,edge,t)
                proj=a*poles+(1-a)*loss[:,None]*rth
                cool=b*plate+(1-b)*.045*4.*loss.sum()
                tn=ambient+proj.sum(1)+cool
                if np.max(abs(tn-t))<5e-7:break
                t=tn
            else:raise ArithmeticError("Reduced electrothermal iteration failed")
            t=tn;plate=cool;poles=proj
            out.append((loss.copy(),t.copy(),extra))
        loss=np.array([v[0] for v in out]);temps=np.array([v[1] for v in out])
        damage=[]
        for i in range(4):
            rf=rainflow(np.r_[ambient,temps[:,i]])
            damage.append(sum(relative_range(rf[:,0],rf[:,1])*rf[:,2]))
        return loss,temps,np.array(damage),np.array([v[2] for v in out],bool)

def evaluate():
    from sklearn.metrics import mean_squared_error
    surf=LossSurface();rows=[];traces=[]
    for method in ("M1","M2","M3","M4","M4ramp14","M4bankBalanced"):
        with np.load(OUT/f"day_{method}.npz") as d,np.load(OUT/f"device_mission_{method}.npz") as chip:
            estimate,t,damage,extra=surf.mission(d["phase"])
            ref=chip["Pchip"].mean(2);temperature=chip["Tj"].mean(2)
            prior=device(d["rms"],temperature)
            for lab,y in (("hard-switching design bound",prior),("signed edge surrogate",estimate)):
                err=y-ref;rmse=np.sqrt(np.mean(err**2))
                rows.append(dict(method=method,model=lab,samples=err.size,MAE_W=np.mean(abs(err)),RMSE_W=rmse,
                    max_abs_W=np.max(abs(err)),relative_RMSE_pct=100.*rmse/np.sqrt(np.mean(ref**2)),
                    temp_RMSE_C=np.sqrt(np.mean((t-temperature)**2)) if y is estimate else np.nan,
                    extrapolated_slots=int(extra.sum()) if y is estimate else 0))
            for k in range(len(t)):
                for p in range(4):
                    traces.append((method,k,p,ref[k,p],prior[k,p],estimate[k,p],temperature[k,p],t[k,p],extra[k]))
            np.savez_compressed(OUT/f"reduced_mission_{method}.npz",loss=estimate,temperature=t,damage=damage,outside=extra)
    pd.DataFrame(traces,columns="method slot port detailed_W hard_bound_W reduced_W detailed_C reduced_C extrapolated".split()).to_csv(OUT/"loss_holdout_predictions.csv",index=False)
    table=pd.DataFrame(rows);table.to_csv(OUT/"loss_holdout_errors.csv",index=False)
    print(table[["method","model","relative_RMSE_pct","extrapolated_slots"]].to_string(index=False),flush=True)
if __name__=="__main__":
    with threadpool_limits(1):
        calibration()
        evaluate()
