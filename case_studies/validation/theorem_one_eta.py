"""S5–S8 on the full three-port complex load space and the two-dimensional zero-sum subspace."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import BusModel,CELLS,VDC,R_WIND,exact_cycle
from sampled_ports import loss_factor,HoldSystem
from commutation_losses import Curves

def run():
    source=np.load(OUT/"matched_task_spectra.npz");day=np.load(OUT/"day_M4.npz")
    base,store=source["baseline_kW"],source["storage_kW"]
    # S5 uses an orthonormal basis, so a unit norm perturbation has unit port-spectrum norm.
    u=np.array([[1.,1.],[-1.,1.],[0.,-2.]])/np.sqrt([2.,6.])
    seen=np.ones(3)/np.sqrt(3.);rot=np.array([[1,1j],[1j,1]])/np.sqrt(2.)
    curves=Curves();temp=day["Tj"][168]
    tests=[]
    for p in source["allocation_kW"]:
        net=np.array([p,390.-p,base[2]-store[2]])*1000.
        model=BusModel(net+1000.*store,1000.*store);hold=HoldSystem.discretize(model.A,model.B,.002)
        phi=np.r_[0.,model.phi]
        rms=exact_cycle(phi/(2*np.pi),np.full(4,VDC))[1]
        # Per switch in each symmetric full bridge: one half-cycle of conduction before rectification.
        rd=.5*curves.resistance(rms,temp)
        for hz in source["frequency"]:
            h=loss_factor(model,hz,np.ones(4),orders=63,hold=hold)[:,:3]
            for k,bridge in enumerate("PABC"):
                gain=h[k::4]*np.sqrt(rd[k])
                g=gain.conj().T@gain
                compressed=u.conj().T@g@u
                vals,v=np.linalg.eigh(compressed)
                eta=vals[-1];matched=u@v[:,-1]
                direct=np.linalg.norm(gain@matched)**2
                alternative=np.linalg.svd(gain@u@rot,compute_uv=False)[0]**2
                if abs(matched.sum())>1e-12 or abs(eta-direct)>2e-11*max(eta,1e-18) or not np.isclose(eta,alternative,rtol=1e-10,atol=1e-24):
                    raise ArithmeticError("Zero-sum extremum is inconsistent with the physical quadratic loss")
                cross=np.linalg.norm(u.conj().T@g@seen)
                y=.6+.3j;zw=np.array([.24+.7j,-.35+.47j]);load=seen*y+u@zw
                difference=abs(float(np.real(load.conj()@g@load-abs(y)**2*(seen@g@seen))))
                limit=eta*np.linalg.norm(zw)**2+2*cross*abs(y)*np.linalg.norm(zw)
                if difference>limit+1e-22:raise ArithmeticError("S8 general aggregate error exceeds bound")
                tests.append((p,hz,bridge,temp[k],rd[k],1e6*eta,1e6*direct,1e6*alternative,1e6*difference,1e6*limit,abs(matched.sum())))
    pd.DataFrame(tests,columns="port_A_kW frequency_Hz bridge junction_C half_cycle_resistance_ohm eta_W_per_kW2 witness_W_per_kW2 rotated_basis_W_per_kW2 general_error_W_per_kW2 general_bound_W_per_kW2 aggregate_residual".split()).to_csv(OUT/"theorem1_device_eta.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(1):run()
