"""Multi-centre physical admission with cross-centre dwell and thermal certification.

Reference, relaxed economic and midpoint workpoints define a library at each
slot. The master can choose any library member at any step. A common thermal
interval is propagated through all allowed transitions, and metric jumps are
charged for every pair of adjacent members. Membership keeps the three load
coordinates tied to one cell, so no fictitious corners spanning different centres
can enter the discrete scheduler.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from admission_cells import DayCellBuilder,LocalMetric,PlantCell
from certified_job_dispatch import GangCatalog,RecoveryOracle,solve_master,physical_replay
from electrical import BusModel,VDC,exact_cycle,flow_phi
from inputs import NT,OUT
from region_certificate import ThermalMemory
from thermal import RTH,mission
from trajectory_certificate import ElectrothermalMemory,Interval,enclose_link


def hull(values):
    lower=np.minimum.reduce([a.lo for a in values])
    upper=np.maximum.reduce([a.hi for a in values])
    return Interval(lower,upper)


def union_memory(values):
    ambient=values[0].ambient
    if any(q.ambient!=ambient for q in values):
        raise ValueError("All local models must share the same specified coolant inlet.")
    return ElectrothermalMemory(hull([v.poles for v in values]),hull([v.plate for v in values]),ambient)


@dataclass
class LibrarySlot:
    index: int
    cells: list
    witnesses: list
    incoming: ElectrothermalMemory
    outgoing: ElectrothermalMemory
    q_kvar: float
    worst_jumps: np.ndarray

    def ranges(self):
        lows=[(c.load_center-c.width_W)/1000. for c in self.cells]
        highs=[(c.load_center+c.width_W)/1000. for c in self.cells]
        return np.asarray(lows),np.asarray(highs)

    def membership_distance(self,load):
        low,high=self.ranges()
        sides=np.maximum(low-load,load-high)
        # L-infinity distance to a union of Cartesian boxes, signed negative
        # in its interior. Each maximum is taken before minimizing over cells.
        return float(np.min(sides.max(axis=1)))

    def union_volume(self):
        low,high=self.ranges()
        # At most three boxes. Exact inclusion-exclusion handles coincident boxes
        # and disjoint branch centers as well as partial intersections.
        from itertools import combinations
        volume=0.
        for size in range(1,len(low)+1):
            for ix in combinations(range(len(low)),size):
                indices=list(ix)
                overlap=np.maximum(0.,high[indices].min(axis=0)-low[indices].max(axis=0))
                volume+=(-1)**(size+1)*np.prod(overlap)
        return volume


class PhysicalLibrary:
    def __init__(self,day,proposal):
        self.base=day
        self.names=("preventive","economic","midpoint")
        loads=(day["load"],proposal,.5*(day["load"]+proposal))
        self.builders=[]
        self.nom=[]
        self.metric=[]
        for x in loads:
            d=dict(day)
            d["load"]=x
            builder=DayCellBuilder(d)
            central,metrics=builder.nominal_metrics()
            self.builders.append(builder)
            self.nom.append(central)
            self.metric.append(metrics)

    def transitions(self,t):
        n=len(self.names)
        jump=np.empty((n,n))
        for i,j in product(range(n),repeat=2):
            current=self.metric[i][t]
            following=self.metric[j][(t+1)%NT]
            jump[i,j]=current.log_jump_to(following)
        return jump

    def enumerate(self):
        memory=ElectrothermalMemory.inherit(ThermalMemory(np.zeros((4,len(RTH))),0.))
        states=[]
        for t in range(NT):
            jumps=self.transitions(t)
            cells=[]
            endings=[]
            witnesses=[]
            for j,builder in enumerate(self.builders):
                last=None
                # Many candidate workpoints coincide outside the shifted jobs'
                # footprints. Avoid adding duplicate cells to the union master.
                center=builder.day["load"][t]*1000.
                if any(np.max(np.abs(c.load_center-center))<1.e-9 for c in cells):
                    continue
                for w in builder.widths:
                    val,cause=builder.candidate(t,w,memory,self.metric[j][t],
                                                jumps[j].max(),self.nom[j][t])
                    if val is None:
                        if last is not None:last[0].active_cause=cause
                        break
                    last=val
                if last is None:
                    if j==0:
                        raise ArithmeticError(f"The baseline workpoint failed at slot {t}.")
                    continue
                cell,ending=last
                cells.append(cell)
                endings.append(ending)
                witnesses.append(self.names[j])
            end=union_memory(endings)
            qcap=min(c.current_limit_kvar for c in cells)
            q=np.clip(self.base["q"][t],-qcap*.996,qcap*.996)
            states.append(LibrarySlot(t,cells,witnesses,memory,end,float(q),jumps))
            memory=end
        return states


class MultipleCellOracle(RecoveryOracle):
    def __init__(self,library,g):
        records=[]
        self.states=library
        for st in library:
            low,high=st.ranges()
            tq=st.outgoing.junction().hi
            begin=st.incoming.junction().hi
            c=st.cells[0]
            row=dict(slot=st.index,q_kvar=st.q_kvar)
            for p,letter in enumerate("ABC"):
                row[f"lower_{letter}_kW"]=low[:,p].min()
                row[f"upper_{letter}_kW"]=high[:,p].max()
                row[f"energy_{letter}_kWh"]=c.energy_kWh[p]
                row[f"terminal_{letter}_temp_C"]=max(tq[p+1],begin[p+1])
            records.append(row)
        super().__init__(pd.DataFrame(records),g)

    def install_load_rows(self,rows,objective):
        for st in self.states:
            t=st.index
            low,high=st.ranges()
            if len(low)==1:
                for p in range(3):
                    baseline=self.g.base_load[t,p]
                    rows.constrain(self.g.watts[t][p],low[0,p]-baseline-1.e-8,
                                   high[0,p]-baseline+1.e-8,"one certified member")
                continue
            sel=np.arange(len(objective),len(objective)+len(low))
            objective.extend([0.]*len(low))
            rows.constrain(zip(sel,[1.]*len(sel)),1.,1.,"one centre per operating point")
            for p in range(3):
                baseline=self.g.base_load[t,p]
                lower=list(self.g.watts[t][p])+[(j,-x) for j,x in zip(sel,low[:,p])]
                upper=list(self.g.watts[t][p])+[(j,-x) for j,x in zip(sel,high[:,p])]
                rows.constrain(lower,-baseline-1.e-8,np.inf,"shared centre lower face")
                rows.constrain(upper,-np.inf,-baseline+1.e-8,"shared centre upper face")

    def excursion(self,load):
        return np.asarray([[st.membership_distance(p)] for st,p in zip(self.states,load)])

    def assign(self,load):
        labels=[]
        clearance=[]
        for st,p in zip(self.states,load):
            low,high=st.ranges()
            margin=np.minimum(p[None,:]-low,high-p[None,:]).min(axis=1)
            ix=int(margin.argmax())
            labels.append(st.witnesses[ix])
            clearance.append(margin[ix])
        return labels,np.asarray(clearance)


def independent_sequence(library,day,seed):
    rng=np.random.default_rng(seed)
    wind=[]
    member=[]
    for t,st in enumerate(library):
        ix=int(rng.integers(len(st.cells)))
        cell=st.cells[ix]
        # Mix vertices and interior driving points in the same causal trajectory.
        z=(rng.choice([-1.,1.],size=3) if t%2 else rng.uniform(-1.,1.,3))
        demand=cell.load_center+cell.width_W*z
        p=demand-cell.storage_W
        true=BusModel(demand,cell.storage_W)
        phase=flow_phi(p)
        rms=exact_cycle(phase/(2*np.pi),np.full(4,VDC))[1]
        if np.any(rms>cell.peak_rms+1.e-8) or true.alpha<cell.decay_per_s-1.e-5:
            raise ArithmeticError(f"Independent current or linearization check failed at {t}.")
        if st.membership_distance(demand/1000.)>1.e-7:
            raise ArithmeticError("Selected excitation is outside the same certified cell.")
        wind.append(rms)
        member.append(st.witnesses[ix])
    tj,_,_,_,_=mission(np.asarray(wind))
    result=[]
    for st,v,which in zip(library,tj,member):
        envelope=st.outgoing.junction()
        excess=max(np.max(v-envelope.hi),np.max(envelope.lo-v),0.)
        if excess>2.e-5:
            raise ArithmeticError(f"Switched box sequence escaped its outgoing thermal hull by {excess}.")
        result.append(dict(sample=seed,slot=st.index,member=which,max_Tj_C=v.max(),
                           lower_C=envelope.lo.max(),upper_C=envelope.hi.max(),excess_K=excess))
    return result


def run():
    day=dict(np.load(OUT/"day_M4.npz"))
    economic=np.load(OUT/"admitted_jobs_unrestricted.npz")["load"]
    nominal=np.load(OUT/"assign_M4.npz")["plan"]
    library=PhysicalLibrary(day,economic).enumerate()
    g=GangCatalog(nominal)
    oracle=MultipleCellOracle(library,g)
    result=solve_master(g,oracle,with_cells=True,seconds=100.)
    report=physical_replay(result,day,oracle.table)
    labels,clearance=oracle.assign(result.placed_load)
    records=[]
    for st,label,margin in zip(library,labels,clearance):
        row=dict(slot=st.index,members=len(st.cells),selected=label,min_face_slack_kW=margin,
                 normal_q_kvar=st.q_kvar,union_volume_kW3=st.union_volume(),
                 first_volume_kW3=(2.*st.cells[0].width_W/1000.)**3,
                 worst_log_metric_jump=st.worst_jumps.max(),
                 minimum_dwell_decay_s=min(c.decay_per_s-max(c.log_jump,0.)/300. for c in st.cells),
                 upper_peak_junction_C=max(c.thermal_peak for c in st.cells))
        records.append(row)
    pd.DataFrame(records).to_csv(OUT/"joint_library_members.csv",index=False)
    out=dict(model="adaptive union",jobs=len(result.plan),changed=np.sum(np.any(result.plan!=nominal,axis=1)),
             members_outside_cells=result.health.outside_cells,minimum_recovery_margin=result.health.worst_service,
             objective=result.cost,bound=result.lower_bound,gap=result.gap,iterations=result.iterations,
             recovery_disjunctions=result.cut_count,rows=result.size[0],variables=result.size[1],
             nonzeros=result.size[2],solver_seconds=result.elapsed_s,status=result.status,**report)
    pd.DataFrame([out]).to_csv(OUT/"certified_union_master.csv",index=False)
    np.savez_compressed(OUT/"admitted_jobs_union.npz",plan=result.plan,load=result.placed_load,
                        q_kvar=oracle.table.q_kvar.to_numpy())
    audit=[]
    for seed in (1129,1130,1131,1132):
        audit.extend(independent_sequence(library,day,seed))
    pd.DataFrame(audit).to_csv(OUT/"joint_library_sequence_audit.csv",index=False)
    print(out,flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
