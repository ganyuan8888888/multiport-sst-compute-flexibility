"""Comparable error definitions for the validation rows specified in the manuscript plan."""
import re,zipfile,json
import numpy as np
import pandas as pd
from inputs import OUT,DATA,feature
from switch_check import reference
from electrical import FS,VDC,device
from scipy.signal import welch

def winding_rms_pairs():
    sim = np.loadtxt(OUT / "simscape_025ns.csv", delimiter=",")
    time = sim[:, 0]
    estimate = reference(time)
    clock = np.arange(int(np.floor(time[-1] * FS + 1.e-8)) + 1) / FS
    pred, truth = [], []
    for lo, hi in zip(clock[:-1], clock[1:]):
        use = (time >= lo - 1e-14) & (time <= hi + 1e-14)
        if use.sum() < 4:
            continue
        t = time[use]
        for group, signal in ((pred, estimate[use]), (truth, sim[use, 1:])):
            group.append(np.sqrt(np.trapz(signal**2, t, axis=0) / (t[-1] - t[0])))
    return np.asarray(pred), np.asarray(truth)


def run():
    rows=[]
    def add(label,refname,estimate,truth,unit,scale=None):
        pred=np.asarray(estimate,dtype=float);ref=np.asarray(truth,dtype=float)
        if pred.shape!=ref.shape:raise ValueError(label)
        err=(pred-ref).ravel()
        denom=np.linalg.norm(ref if scale is None else scale)
        if not denom>0:raise ArithmeticError("Undefined validation magnitude")
        rows.append((label,refname,err.size,unit,abs(err).mean(),np.sqrt(np.mean(err**2)),
                     abs(err).max(),100*np.linalg.norm(err)/denom))
    records=pd.read_csv(OUT/"sessions.csv").query("split=='test'")
    coefficients=json.loads((OUT/"mapping_coefficients.json").read_text("utf8"))
    with zipfile.ZipFile(DATA/"training.zip") as archive:
        match={f.CRC:f for f in archive.infolist() if f.filename.endswith(".csv") and "/Node_Dataset/" in f.filename}
        for hw,g in records.groupby("hardware"):
            y=[];fit=[]
            for row in g.itertuples():
                d=pd.read_csv(archive.open(match[row.archive_crc32]),usecols=lambda c:c=="timestamp" or bool(re.fullmatch(r"gpu\d+_(power_W|utilization_percent|mem_utilization)",c)))
                time=pd.to_datetime(d.timestamp,format="mixed").astype("int64").to_numpy()/1.e9
                z=np.c_[time,d.filter(regex="utilization_percent$").mean(axis=1)/100.,
                        d.filter(regex="mem_utilization$").mean(axis=1)/100.,d.filter(regex="_power_W$").mean(axis=1)*8/1000.]
                z=z[np.isfinite(z).all(1)];z=z[np.r_[True,np.diff(z[:,0])>0.]]
                sec=z[:,0]-z[0,0];dt=np.median(np.diff(z[:,0]));t=np.arange(0,sec[-1],dt)
                util,mem,truth=[np.interp(t,sec,z[:,i]) for i in (1,2,3)]
                y.extend(truth);fit.extend(feature(util,mem,dt)@np.asarray(coefficients[hw]))
            add(hw+" eight-GPU node power","Held-out session observations",fit,y,"kW")
    bench=pd.read_csv(OUT/"bench_terminal.csv")
    add("Four-port transferred power","Prototype measurements at four operating points",bench.calculated_W,bench.measured_W,"W")
    dense=np.loadtxt(OUT/"dense_sps_25ns.csv",delimiter=",")
    add("Grid interface power","25 ns switching simulation",dense[:,5],dense[:,6],"kW")
    pred,truth=winding_rms_pairs()
    add("Cycle RMS winding current","25 ns four-winding switching simulation",pred,truth,"A")
    v=np.load(OUT/"averaged_independent_windows.npz")
    y=np.vstack([v[k] for k in v.files]);add("Dynamic port voltage","Carrier-cycle mean",y[:,4:7],y[:,1:4],"V",y[:,1:4]-VDC)
    replay=np.load(OUT/"clocked_voltage_validation.npz")
    clk=np.vstack([replay[k] for k in replay.files])
    add("Independent converter voltage","Matched Simscape carrier mean",clk[:,3:6],clk[:,:3],"V",clk[:,:3]-VDC)
    h=pd.read_csv(OUT/"frequency_injections.csv")
    add("Port response magnitude","Independent injection response",h.analytic_mV_per_kW,h.observed_mV_per_kW,"mV/kW")
    add("Port response phase","Independent injection response",h.phase_time_deg-h.wrapped_phase_error_deg,h.phase_time_deg,"°")
    dos=np.load(OUT/"device_curves.npz")
    # Independent total-energy trace and the two component traces digitized from public device curves.
    onoff=np.r_[(dos["Eon_600_J"]+dos["Eoff_600_J"]),dos["Eon_800_J"]+dos["Eoff_800_J"]]*FS
    total=np.r_[dos["Etotal_600_J"],dos["Etotal_800_J"]]*FS
    add("Device switching loss","Independent datasheet curve for total switching energy",onoff,total,"W")
    day=np.load(OUT/"day_M4.npz");chip=np.load(OUT/"device_mission_M4.npz")
    loss=chip["Pchip"].mean(2)
    add("Dispatch-level loss per switch","Device model with commutation and dead time",device(day["rms"],chip["Tj"].mean(2)),loss,"W")
    pack=pd.read_csv(OUT/"paired_mesh_mission.csv")
    add("Peak junction temperature","Fine-mesh electrothermal model",pack.coarse_die_C,pack.fine_die_C,"°C",pack.fine_die_C-38.)
    pd.DataFrame(rows,columns="label reference samples units MAE RMSE max_abs relative_percent".split()).to_csv(OUT/"planned_validation_errors.csv",index=False)
if __name__=="__main__":run()
