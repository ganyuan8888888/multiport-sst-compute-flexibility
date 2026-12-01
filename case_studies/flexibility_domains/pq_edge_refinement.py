"""Off-grid edge refinement and independent witness checks of the published P–Q regions."""
from pq_case_inputs import scheduled_day, POLICY, result as pq_file, reactive_commands
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from pq_service_sections import (OUT,SLOT,HOLD,GRID,RATING,PEAK_TEMP,STEPS,ActionSweep,
                                TaskSpectrum,MissionWaves,front_history,damage_index,BankThermalState)
from pq_history_tangent import RadialTangent, PhysicalWitness
from network import background
from region_certificate import history,ThermalMemory


class ConditionalEdge:
    def __init__(self,day,solver,spectrum,initial=None):
        self.solver=solver
        self.feeder=RadialTangent(int(day["node"]),background()[SLOT])
        self.memory=history(day,SLOT)
        self.front=front_history(day,SLOT).condition(initial)
        self.amps=np.linspace(0.,83.,3201)
        self.ac_peak,self.ac_damage,self.ac_loss,_,_=self.front.replay(self.amps,STEPS)
        self.site,self.peak,self.damage=solver.thermal(self.memory,initial)
        self.spectrum=spectrum
        if initial is not None:
            bank=BankThermalState.conditioned(self.memory,1,initial)
            self.memory=ThermalMemory(bank.theta[0],bank.sink[0])

    def margins(self,p,q,budget):
        amps,grid=self.feeder.solve(p,q)
        site=p-np.interp(amps,self.amps,self.ac_loss)
        scalar=min(RATING-np.hypot(p,q), (GRID.rated_current-amps)*20., grid)
        static,dynamic,thermal=-np.inf,-np.inf,-np.inf
        if scalar< -5.:
            return np.full(3,scalar)
        for j,x in enumerate(self.site):
            if x[-1]-x[0]<1.e-7:continue
            u=np.interp(site,x,self.solver.u)
            available=min(site-x[0],x[-1]-site)
            base=min(scalar,available,np.interp(site,x,self.solver.eligible[j]))
            static=max(static,base)
            if base< -5.:
                continue
            dyn=min(base,np.interp(site,x,self.solver.transient[j,:,0])-6.)
            for z in (1,2):
                power=p+np.interp(site,x,self.solver.transient[j,:,z])
                i,s=self.feeder.solve(power,q)
                dyn=min(dyn,RATING-np.hypot(power,q),20.*(GRID.rated_current-i),s)
            dynamic=max(dynamic,dyn)
            use=max(np.interp(site,x,self.damage[j]),np.interp(amps,self.amps,self.ac_damage))
            therm=min(dyn,PEAK_TEMP-np.interp(amps,self.amps,self.ac_peak),PEAK_TEMP-np.interp(site,x,self.peak[j]),1.-use/budget)
            thermal=max(thermal,therm)
        return np.maximum([-1.e5]*3,[static,dynamic,thermal])

    def positive_outer(self,p):
        candidates=np.linspace(900.,1250.,15)
        m=np.array([self.margins(p,q,1.e-4) for q in candidates])
        result=[]
        for k in (0,1):
            good=np.flatnonzero(m[:,k]>=0)
            if not good.size or good[-1]==len(m)-1:
                raise ArithmeticError("Sampled shoulder did not bracket the true upper edge")
            i=good[-1]
            value=brentq(lambda q:self.margins(p,q,1.e-4)[k],candidates[i],candidates[i+1],xtol=5.e-7)
            result.append(value)
        if result[0]<result[1]-1.e-6:raise ArithmeticError("Dynamic shoulder exceeds static boundary")
        return result

    def exact_cross_section(self,p,budget):
        # Locate all intervals, including internal gaps, and keep the physical equality
        # delimiting each sign change. This search is independent of marching contours.
        q=np.linspace(-1250.,1250.,251)
        vals=np.asarray([self.margins(p,v,budget)[2] for v in q])
        crossings=[]
        for i in np.flatnonzero((vals[:-1]>=0)!=(vals[1:]>=0)):
            lim=brentq(lambda y:self.margins(p,y,budget)[2],q[i],q[i+1],xtol=5.e-7)
            crossings.append((lim,1 if vals[i]<0 else -1))
        return crossings

    def verify_cut(self,day,p,budget):
        # The physical replay inverts the dispatch and AC loss afresh, without an
        # interpolation in command or heat; no mask or coordinate bin is used by it.
        oracle=PhysicalWitness(day,self.memory,self.front,self.spectrum,budget)
        rows=[]
        for q,sign in self.exact_cross_section(p,budget):
            inside_q=q+sign*.25
            witness=oracle.feasible(p,inside_q)
            if witness is None or oracle.feasible(p,q-sign*.25) is not None:
                raise ArithmeticError(f"Classification failed around the continuous transition at {p} kW, {q} kvar")
            i,grid=self.feeder.solve(p,q)
            _,dmg,_,_,_=self.front.replay([i],STEPS)
            rows.append((p,budget,q,sign,inside_q,*witness,i,float(dmg[0]),grid))
        return rows


def run():
    day=scheduled_day()
    wave,_=MissionWaves(POLICY).slot(SLOT)
    response=TaskSpectrum(wave[:int(HOLD/.02)])
    sweep=ActionSweep(day,321,response)
    study=ConditionalEdge(day,sweep,response)
    shoulder=[]
    for p in np.linspace(320.,560.,81):
        qs,qd=study.positive_outer(p)
        shoulder.append((p,qs,qd,qs-qd))
    pd.DataFrame(shoulder,columns=["P_kW","static_Qmax","dynamic_Qmax","lost_kvar"]).to_csv(pq_file("pq_continuous_shoulder.csv"),index=False)
    cuts=[]
    for temp,budget,p in ((None,1.e-4,250.),(None,1.e-5,250.),(None,1.e-6,450.),(58.,.01,250.),(60.,.01,250.)):
        s=study if temp is None else ConditionalEdge(day,sweep,response,temp)
        for row in s.verify_cut(day,p,budget):cuts.append(("Recorded" if temp is None else str(int(temp)),*row))
    fields=["history","P_kW","budget","Q_crossing","entry","checked_interior_Q","witness_branch","control",
            "residual_kW","magnetic_damage","front_A","front_damage","feeder_slack"]
    pd.DataFrame(cuts,columns=fields).to_csv(pq_file("pq_checked_sections.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(1):
        run()
