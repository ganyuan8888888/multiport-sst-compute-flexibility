"""Batched electrothermal fixed point on the calibrated temperature-dependent loss surface."""
import numpy as np
from scipy.signal import lfilter
from commutation_surrogate import LossSurface
from electrical import VDC,exact_cycle
from thermal import rainflow,relative_range


class BatchLossSurface(LossSurface):
    def mission(self,phases,dt=300.,ambient=38.):
        rms=[];edges=[]
        for phase in phases:
            lag=phase/(2*np.pi)
            _,amp,knots,trace,_=exact_cycle(lag,np.full(4,VDC),return_trace=True)
            rms.append(amp);edges.append([np.interp(p%1.,knots,trace[:,i]) for i,p in enumerate(lag)])
        rms=np.asarray(rms);edges=np.asarray(edges).ravel()
        temperature=np.full(rms.shape,ambient)
        tau=self.curves.data["foster_s"];thermal=self.curves.data["foster_K_W"]
        a=np.exp(-dt/tau);plate=np.exp(-dt/180.)
        for _ in range(40):
            samples=np.column_stack((edges,temperature.ravel()))
            estimate=self.model(samples);outside=~np.isfinite(estimate)
            if outside.any():estimate[outside]=self.nearest(samples[outside])
            loss=np.maximum(0.,.5*rms**2*self.curves.resistance(rms,temperature)+estimate.reshape(rms.shape))
            rise=sum(lfilter([(1-pole)*resistance],[1.,-pole],loss,axis=0) for pole,resistance in zip(a,thermal))
            cooling=lfilter([(1-plate)*.045*4],[1.,-plate],loss.sum(1))
            fresh=ambient+rise+cooling[:,None]
            if np.max(abs(fresh-temperature))<1e-9:break
            temperature=fresh
        else:
            return super().mission(phases,dt,ambient)
        wear=[]
        for series in fresh.T:
            counts=rainflow(np.r_[ambient,series]);wear.append(np.dot(relative_range(counts[:,0],counts[:,1]),counts[:,2]))
        return loss,fresh,np.asarray(wear),outside.reshape(rms.shape).any(axis=1)


def verify():
    from inputs import OUT
    import pandas as pd
    reference=LossSurface();batched=BatchLossSurface();rows=[]
    for tag in ("M3thermalAllocation","M4thermalAllocation","M4firmReserve","M4deadlineService"):
        phase=np.load(OUT/f"day_{tag}.npz")["phase"]
        original=reference.mission(phase);new=batched.mission(phase)
        err=[float(np.max(abs(a-b))) for a,b in zip(original[:3],new[:3])]
        if max(err)>2e-7 or not np.array_equal(original[-1],new[-1]):raise ArithmeticError((tag,err))
        rows.append(dict(schedule=tag,max_W=err[0],max_K=err[1],max_damage=err[2]))
    pd.DataFrame(rows).to_csv(OUT/"m4_surface_batch_check.csv",index=False)


if __name__=="__main__":verify()
