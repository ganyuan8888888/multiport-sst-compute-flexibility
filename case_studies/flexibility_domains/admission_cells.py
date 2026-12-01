"""Construct a day of local load boxes for use inside the discrete job scheduler.

Each box carries the physical inverse, thermal history and a quadratic stability
metric. The fast linearized states are continuous between adjacent slots. The
change in metric at each transition is explicitly charged against the certified
decay over the preceding dwell. Storage power is fixed to the scheduled plan.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cholesky,eigh,eigvalsh,solve_triangular
from threadpoolctl import threadpool_limits

from electrical import VDC,BusModel,exact_cycle,flow_phi
from inputs import OUT
from region_certificate import grid_upper,up
from trajectory_certificate import (DesignLimits,ElectrothermalMemory,FastEnvelope,
                                   Interval,SharedLyapunov,StoredEnergy,down,enclose_link)
from thermal import RTH
from region_certificate import ThermalMemory


@dataclass
class LocalMetric:
    W: np.ndarray
    U: np.ndarray
    Ui: np.ndarray
    scaling: np.ndarray

    @classmethod
    def from_operating_point(cls,fast):
        found=SharedLyapunov.fit([fast],rate=6.)
        if found is None:
            return None
        U=cholesky(found.weight,lower=False)
        Uinv=solve_triangular(U,np.eye(len(U)))
        return cls(found.weight,U,Uinv,found.scale)

    def physical_weight(self):
        s=self.scaling
        return self.W/(s[:,None]*s[None,:])

    def uniform_decay(self,fast):
        ratio=self.scaling[None,:]/self.scaling[:,None]
        base=self.U@(fast.state_matrix*ratio)@self.Ui
        bound=up(abs(self.U)@(fast.matrix_radius*ratio)@abs(self.Ui))
        sym=(base+base.T)*.5
        err=(bound+bound.T)*.5
        # Extremal Rayleigh bounds from entrywise magnitude and spectral norm.
        # The two methods have different conservatism at zeros of the drift.
        radius=np.linalg.eigvalsh(err)[-1]
        global_upper=np.linalg.eigvalsh(sym)[-1]+radius
        centers=np.diag(sym)+np.diag(err)
        off=abs(sym)+err
        dsum=off.sum(axis=1)-np.diag(off)
        gershgorin=np.max(centers+dsum)
        return float(down(-min(global_upper,gershgorin)))

    def log_jump_to(self,other):
        # Generalized eigenvalue in the old normalized basis, avoiding the
        # ill-conditioning of capacitor/controller mixed physical coordinates.
        transform=other.U@(np.diag(self.scaling/other.scaling)@self.Ui)
        return float(up(np.log(np.linalg.svd(transform,compute_uv=False)[0])))


@dataclass
class PlantCell:
    slot: int
    width_W: float
    load_center: np.ndarray
    storage_W: np.ndarray
    reactive_var: float
    thermal_low: np.ndarray
    thermal_high: np.ndarray
    thermal_peak: float
    peak_rms: np.ndarray
    cap_phase: float
    ac_guard_VA: float
    decay_per_s: float
    log_jump: float
    energy_kWh: np.ndarray
    current_limit_kvar: float
    active_cause: str


class DayCellBuilder:
    def __init__(self,day,widths=(0.,1.,2.,4.,7.,11.,16.,23.,32.)):
        self.day=day
        self.widths=np.asarray(widths)*1000.
        self.limits=DesignLimits()
        if np.any(np.diff(self.widths)<=0.) or self.widths[0]!=0.:
            raise ValueError("Candidate physical radii must begin at zero and increase.")

    def nominal_metrics(self):
        metrics=[]
        centers=[]
        for load,battery in zip(self.day["load"],self.day["battery"]):
            fast=enclose_link(Interval.constant(1000.*load),Interval.constant(1000.*battery))
            if fast is None:
                raise ArithmeticError("Nominal load does not have a certified inverse at a recorded workpoint.")
            metric=LocalMetric.from_operating_point(fast)
            if metric is None:
                raise ArithmeticError("Nominal fast matrix lacks a local decay metric.")
            centers.append(fast)
            metrics.append(metric)
        return centers,metrics

    def candidate(self,k,width,mem,metric,jump,nominal):
        st=self.limits
        load=1000.*self.day["load"][k]
        bat=1000.*self.day["battery"][k]
        if np.any(load-width<=0.) or np.max(abs(load-bat)+width)>st.branch_W:
            return None,"terminal power"
        fast=nominal if width==0. else enclose_link(Interval.around(load,width),Interval.constant(bat))
        if fast is None or fast.phase.worst_abs().max()>st.phase_rad:
            return None,"phase inverse"
        if np.any(fast.winding.hi>np.asarray(st.winding_A)):
            return None,"winding RMS"
        decay=metric.uniform_decay(fast)
        if decay-max(jump,0.)/300.<st.minimum_decay:
            return None,"dwell and fast stability"
        end,peak=mem.advance(fast.winding,300.,st.junction_C)
        if np.max(peak)>st.junction_C:
            return None,"junction temperature"
        lower=(load-bat).sum()-3*width
        upper=(load-bat).sum()+3*width
        ac_p=grid_upper((lower,upper),fast.winding.hi,0.,st)
        rating=st.ac_VA*st.voltage_floor
        if ac_p>=rating:
            return None,"AC power"
        qcap=np.sqrt((rating-ac_p)*(rating+ac_p))
        cmd=np.clip(self.day["q"][k]*1000.,-qcap*.996,qcap*.996)
        guard=rating-np.hypot(ac_p,cmd)
        result=PlantCell(k,float(width),load,bat,float(cmd),end.junction().lo,
                         end.junction().hi,float(peak.max()),fast.winding.hi,
                         float(fast.phase.worst_abs().max()),float(guard),decay,jump,
                         self.day["energy"][k].copy(),qcap/1000.,"largest tested radius")
        return (result,end),"accepted"

    def solve(self):
        centers,metrics=self.nominal_metrics()
        mem=ElectrothermalMemory.inherit(ThermalMemory(np.zeros((4,len(RTH))),0.))
        boxes=[]
        times=len(self.day["load"])
        for k in range(times):
            # Check the last-to-first metric jump too. The thermal proof covers one specified day.
            jump=metrics[k].log_jump_to(metrics[(k+1)%times])
            previous=None
            for width in self.widths:
                cur,reason=self.candidate(k,width,mem,metrics[k],jump,centers[k])
                if cur is None:
                    if previous is not None:
                        previous[0].active_cause=reason
                    break
                previous=cur
            if previous is None:
                raise ArithmeticError(f"No admissible nominal box in slot {k}, reason {reason}.")
            cell,mem=previous
            boxes.append(cell)
        return boxes


def export_cells(cells):
    records=[]
    for c in cells:
        row=dict(slot=c.slot,halfwidth_kW=c.width_W/1000.,q_kvar=c.reactive_var/1000.,
                 qcap_kvar=c.current_limit_kvar,upper_junction_C=c.thermal_peak,
                 maximum_phase_rad=c.cap_phase,ac_margin_VA=c.ac_guard_VA,
                 decay_s=c.decay_per_s,log_metric_jump=c.log_jump,
                 dwell_decay_s=c.decay_per_s-max(0.,c.log_jump)/300.,next_failure=c.active_cause)
        for p in range(3):
            name="ABC"[p]
            row[f"lower_{name}_kW"]=(c.load_center[p]-c.width_W)/1000.
            row[f"upper_{name}_kW"]=(c.load_center[p]+c.width_W)/1000.
            row[f"energy_{name}_kWh"]=c.energy_kWh[p]
            row[f"terminal_{name}_temp_C"]=c.thermal_high[p+1]
        records.append(row)
    pd.DataFrame(records).to_csv(OUT/"robust_admission_cells.csv",index=False)


def test_vertices(day,cells):
    from itertools import product
    rows=[]
    for slot in (0,48,96,144,168,216,252,287):
        c=cells[slot]
        rated=1.25e6*.95
        for mask in product((-1,1),repeat=3):
            load=c.load_center+c.width_W*np.asarray(mask)
            p=load-c.storage_W
            phase=flow_phi(p)
            exact=exact_cycle(phase/(2*np.pi),np.full(4,VDC))[1]
            base=BusModel(load,c.storage_W)
            if np.any(exact>c.peak_rms+1e-8) or base.alpha<c.decay_per_s-1e-5:
                raise ArithmeticError("Independent cell vertex escaped its analytic enclosure.")
            rows.append(dict(slot=slot,vertex="".join("+" if m>0 else "-" for m in mask),
                             peak_rms_A=exact.max(),phase_rad=max(abs(phase)),decay_s=base.alpha,
                             difference_rms_A=np.min(c.peak_rms-exact),
                             difference_decay_s=base.alpha-c.decay_per_s))
    pd.DataFrame(rows).to_csv(OUT/"admission_cell_vertices.csv",index=False)


def study():
    day=dict(np.load(OUT/"day_M4.npz"))
    builder=DayCellBuilder(day)
    cells=builder.solve()
    test_vertices(day,cells)
    export_cells(cells)
    print(pd.Series([c.width_W/1000. for c in cells]).value_counts().sort_index().to_string())


if __name__=="__main__":
    with threadpool_limits(1):
        study()
