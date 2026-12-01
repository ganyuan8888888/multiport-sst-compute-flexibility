"""Four-spectrum constrained storage compensation sweep with fixed physical ramp and energy limits."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import BusModel,R_WIND,TAUS
from sampled_ports import HoldSystem,loss_factor,positive_residual,StorageWindow,constrained_spectrum

def sweep(tag="M4",prefix="",certified_command=False):
    day=np.load(OUT/f"day_{tag}.npz")
    t=int(day["alpha"].argmin())
    base=BusModel(day["load"][t]*1000.,day["battery"][t]*1000.)
    hold=HoldSystem.discretize(base.A,base.B,.002)
    f=np.array([1.,3.,7.,12.]);mag=np.array([6600.,4400.,2600.,1600.])*np.exp(1j*np.array([.31,1.2,-.45,.72]))
    gains=[loss_factor(base,k,R_WIND,orders=63,hold=hold) for k in f]
    shapes={"Balanced":np.tile(np.ones(3)/3,(len(f),1)),
            "Localized":np.tile([.05,.9,.05],(len(f),1)),
            "Zero sum":np.tile([1.,-.65,-.35],(len(f),1)),
            "Phase skew":np.stack((np.exp(1j*f/4),np.full(len(f),.35j),1-np.exp(1j*f/4)-.35j),axis=1)}
    rows=[]
    for name,w in shapes.items():
        demand=w*mag[:,None]
        ideal=sum(positive_residual(g,k)[0] for g,k in zip(gains,demand))
        one=0.
        for g,k in zip(gains,demand):
            constrained=g.copy()
            constrained[:,4:]=0.
            one+=positive_residual(constrained,k)[0]
        for kw in np.linspace(.5,15.,30):
            window=StorageWindow(f,1.,np.zeros(3),np.full(3,kw*1000.),np.full(3,100.),
                                 np.full(3,35.),np.full(3,175.),np.full(3,1.8e5),1/(2*np.pi*TAUS))
            ans,stats=constrained_spectrum(gains,demand,window)
            value=stats["constrained_loss_W"]
            if certified_command:
                from r2_spectral_validation import certify
                details, rounds = certify(name, t, f, gains, demand, window, value)
                value = rounds[-1]["feasible_loss_W"]
                np.testing.assert_allclose(ideal, sum(v["ideal_floor_W"] for v in details), rtol=0, atol=1e-9)
            if value<ideal-1e-10:raise ArithmeticError("Finite actuator beat the unrestricted projection.")
            rows.append((name,kw,one,ideal,value,stats["binding_guard"],stats["iterations"]))
    pd.DataFrame(rows,columns=["distribution","capacity_kW","single_channel_floor_W","three_channel_floor_W",
                              "realizable_W","active_constraint","iterations"]).to_csv(OUT/(prefix+"four_spectrum_capacity.csv"),index=False)
if __name__=="__main__":
    with threadpool_limits(1):sweep()
