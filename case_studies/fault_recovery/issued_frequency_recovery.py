"""Measure the zero-sum stress coefficient and recompute the matched daily mission from issued states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from inputs import OUT
from electrical import BusModel
from sampled_ports import HoldSystem,loss_factor
from commutation_losses import Curves
from matched_band_mission import phase_mission
from service_domain_projection import admission_sections,continuous_recovery_cells
from requalified_normal import CASES

def hidden_gain():
    day=np.load(OUT/f"day_{CASES['M4']}.npz")
    chip=np.load(OUT/f"device_mission_{CASES['M4']}.npz")
    centers=np.fft.rfftfreq(2000,.02)[1:].reshape(-1,2).mean(1)
    hz=centers[centers<=2.]
    u=np.array([[1.,1.],[-1.,1.],[0.,-2.]])/np.sqrt([2.,6.])
    curves=Curves();eta=np.empty((288,len(hz),4));witness_error=np.empty_like(eta)
    for slot in range(288):
        m=BusModel(day["load"][slot]*1000.,day["battery"][slot]*1000.)
        hold=HoldSystem.discretize(m.A,m.B,.002)
        initial=chip["Tj"][slot-1].mean(axis=1) if slot else np.full(4,38.)
        rd=.5*curves.resistance(day["rms"][slot],initial)
        for f,omega in enumerate(hz):
            h=loss_factor(m,omega,rd,hold=hold)[:,:3].reshape(-1,4,3).transpose(1,0,2)
            projected=h@u
            gram=projected.conj().transpose(0,2,1)@projected
            values,vec=np.linalg.eigh(gram)
            eta[slot,f]=values[:,-1]*1e6
            witness=np.einsum("ij,bj->bi",u,vec[:,:,-1])
            measured=np.sum(abs(np.einsum("bki,bi->bk",h,witness))**2,axis=1)*1e6
            witness_error[slot,f]=np.abs(measured-eta[slot,f])
            if np.max(abs(witness.sum(1)))>1.e-12 or not np.allclose(measured,eta[slot,f],atol=1.e-18,rtol=1.e-10):
                raise ArithmeticError("Unattained hidden-gain bound")
    np.savez_compressed(OUT/"issued_daily_device_eta.npz",hour=(np.arange(288)+.5)/12.,frequency_Hz=hz,
                        eta_W_per_kW2=eta,witness_error_W_per_kW2=witness_error,bridges=list("PABC"))

def recovery():
    continuous_recovery_cells("issued_")
    admission_sections(CASES["M4"],"issued_")

def phase():
    phase_mission(CASES["M4"],"issued_")

if __name__=="__main__":
    keys={"eta":hidden_gain,"recovery":recovery,"phase":phase}
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=[*keys,"all"],default="all",nargs="?")
    mode=ap.parse_args().mode
    with threadpool_limits(1):
        if mode=="all":
            with ProcessPoolExecutor(3) as ex:
                futures=[ex.submit(fn) for fn in keys.values()]
                for f in futures:f.result()
        else:keys[mode]()
