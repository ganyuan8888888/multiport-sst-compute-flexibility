"""Analytic winding-current and electrothermal derivatives at a four-port power command.

An implicit solve differentiates secondary phase with respect to power. Within
each bridge commutation sector the knot times, periodic DC correction, current
endpoints and exact mean-square quadrature are differentiated explicitly. Tied
switching edges use an independent symmetric directional replay, because the
order of two knots can then exchange.
"""
from dataclasses import dataclass
import numpy as np

from electrical import B,CELLS,FS,R_WIND,VDC,device,exact_cycle,flow_phi,pattern
from sampled_ports import port_derivatives
from thermal import RTH,TAU,RSINK,TSINK


@dataclass(frozen=True)
class PhaseResponse:
    phi: np.ndarray
    dp: np.ndarray
    load: np.ndarray
    residual_w: float

    @classmethod
    def solve(cls,load_W):
        p=np.asarray(load_W,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            raise ValueError("Three finite DC power commands are required.")
        phi=flow_phi(p)
        volts=np.full(3,VDC)
        current,j,g=port_derivatives(phi[1:],volts)
        residual=np.max(abs(VDC*current-p))
        if residual>1.e-3:
            raise ArithmeticError("Implicit phase branch residual exceeds 1 mW.")
        d=np.linalg.solve(VDC*j,np.eye(3))
        return cls(phi,np.vstack((np.zeros(3),d)),p,residual)


def current_event_grid(phase):
    events=[(0.,None),(1.,None)]
    for j,x in enumerate(phase.phi/(2*np.pi)):
        for edge in (x,x+.5):
            t=edge%1.
            if j==0:
                if 1.e-11<t<1.-1.e-11:events.append((t,None))
            else:
                events.append((t,j))
    events.sort(key=lambda e:e[0])
    t=np.array([e[0] for e in events])
    if np.min(np.diff(t))<2.e-9:
        return None
    derivative=np.array([np.zeros(3) if j is None else phase.dp[j]/(2*np.pi) for _,j in events])
    return t,derivative


@dataclass
class MagneticTangent:
    power: np.ndarray
    rms: np.ndarray
    rms_per_W: np.ndarray
    phase: np.ndarray
    phase_per_W: np.ndarray
    output_per_W: np.ndarray
    mechanism: str


def differenced_currents(phase):
    dx=np.maximum(1.,abs(phase.load)*2.e-5)
    p0,i0=exact_cycle(phase.phi/(2*np.pi),np.full(4,VDC))
    d=np.zeros((4,3));q=d.copy()
    for j,step in enumerate(dx):
        kick=np.zeros(3)
        kick[j]=step
        samples=[]
        for s in (1.,-1.):
            phi=flow_phi(phase.load+kick*s)
            samples.append(exact_cycle(phi/(2*np.pi),np.full(4,VDC)))
        d[:,j]=(samples[0][1]-samples[1][1])/(2*step)
        q[:,j]=(samples[0][0]-samples[1][0])/(2*step)
    return MagneticTangent(p0,i0,d,phase.phi,phase.dp,q,"tied commutations")


def magnetic_tangent(load_W):
    phase=PhaseResponse.solve(load_W)
    times=current_event_grid(phase)
    if times is None:
        return differenced_currents(phase)
    t,dtimes=times
    h=np.diff(t)
    dh=np.diff(dtimes,axis=0)
    vb=VDC*pattern((t[:-1]+t[1:])*.5,phase.phi/(2*np.pi),np.zeros(4))
    slopes=vb@B.T/FS
    x=np.vstack((np.zeros(4),np.cumsum(slopes*h[:,None],axis=0)))
    dx=np.concatenate((np.zeros((1,4,3)),np.cumsum(slopes[:,:,None]*dh[:,None,:],axis=0)),axis=0)
    avg=.5*(x[:-1]+x[1:])
    davg=.5*(dx[:-1]+dx[1:])
    offset=(avg*h[:,None]).sum(axis=0)
    doffset=(avg[:,:,None]*dh[:,None,:]+davg*h[:,None,None]).sum(axis=0)
    x=x-offset
    dx=dx-doffset
    y,z=x[:-1],x[1:]
    a,b=dx[:-1],dx[1:]
    quad=(y*y+y*z+z*z)/3.
    dquad=((2*y+z)[:,:,None]*a+(y+2*z)[:,:,None]*b)/3.
    square=(h[:,None]*quad).sum(axis=0)
    dsquare=(dquad*h[:,None,None]+quad[:,:,None]*dh[:,None,:]).sum(axis=0)
    rms=np.sqrt(square)
    if np.any(rms<1.e-9):
        return differenced_currents(phase)
    d_rms=dsquare/(2*rms[:,None])
    avg=.5*(y+z);da=.5*(a+b)
    p=(vb*avg*h[:,None]).sum(axis=0)
    d_p=(vb[:,:,None]*(da*h[:,None,None]+avg[:,:,None]*dh[:,None,:])).sum(axis=0)
    predicted=np.vstack((np.ones(3),-np.eye(3)))/CELLS
    if np.max(abs(d_p-predicted))>1.e-8:
        raise ArithmeticError("Differentiated terminal powers violate transformer power balance.")
    return MagneticTangent(p,rms,d_rms,phase.phi,phase.dp,d_p,"analytic switching events")


def table_value_slope(x,knots,values):
    v=np.asarray(x,dtype=float)
    ix=np.clip(np.searchsorted(knots,v,side="right")-1,0,len(knots)-2)
    out=np.interp(v,knots,values)
    slope=np.diff(values)[ix]/np.diff(knots)[ix]
    slope=np.where((v<knots[0])|(v>knots[-1]),0.,slope)
    return out,slope


def switch_loss_tangent(amps,temperature):
    i=np.asarray(amps,dtype=float)
    t=np.asarray(temperature,dtype=float)
    r,dr=table_value_slope(t,np.array([25.,75.,125.,175.]),
                           np.array([.008,.0098,.0124,.0157]))
    e,de=table_value_slope(i*np.sqrt(2.),np.array([0.,25.,75.,150.,225.,300.]),
                           np.array([.52,1.02,2.02,3.37,5.06,6.95])*1e-3)
    scale=FS*VDC/600.
    term=1.+.0011*(t-25.)
    power=.5*i*i*r+scale*e*term
    slope_i=i*r+scale*term*de*np.sqrt(2.)
    slope_t=.5*i*i*dr+scale*.0011*e
    if np.max(abs(power-device(i,t)))>1.e-10:
        raise ArithmeticError("Tangent and primal switch dissipation disagree.")
    return power,slope_i,slope_t


@dataclass(frozen=True)
class ThermalPoint:
    junction: np.ndarray
    poles: np.ndarray
    plate: float
    junction_per_W: np.ndarray
    switch_watts: np.ndarray
    switch_per_W: np.ndarray


def advance_temperature(magnetic,theta,plate,ambient,seconds):
    if seconds<0. or np.shape(theta)!=(4,len(TAU)):
        raise ValueError("Invalid Foster state or time step.")
    a=np.exp(-seconds/TAU)
    b=np.exp(-seconds/TSINK)
    start=ambient+(theta*a).sum(axis=1)+plate*b
    kernel=np.diag(np.full(4,((1-a)*RTH).sum()))+4*RSINK*(1-b)*np.ones((4,4))
    T=start.copy()
    for _ in range(12):
        power,di,dtemp=switch_loss_tangent(magnetic.rms,T)
        eq=T-start-kernel@power
        J=np.eye(4)-kernel*dtemp[None,:]
        if np.max(abs(eq))<1.e-10:
            break
        T-=np.linalg.solve(J,eq)
    else:
        raise ArithmeticError("Nonlinear endpoint thermal balance did not converge.")
    rate=np.linalg.solve(J,kernel@(di[:,None]*magnetic.rms_per_W))
    dp=di[:,None]*magnetic.rms_per_W+dtemp[:,None]*rate
    poles=theta*a+(1-a)*power[:,None]*RTH
    sink=plate*b+4*RSINK*(1-b)*power.sum()
    if np.max(abs(ambient+poles.sum(axis=1)+sink-T))>1.e-8:
        raise ArithmeticError("Junction derivative operating point failed the heat balance.")
    return ThermalPoint(T,poles,sink,rate,power,dp)


@dataclass(frozen=True)
class PowerPoint:
    wind: MagneticTangent
    heat: ThermalPoint
    p_grid_kW: float
    loss_kW: float
    pgrid_per_kW: np.ndarray
    loss_per_kW: np.ndarray
    tj_per_kW: np.ndarray


def conversion(load_kW,battery_kW,theta,plate,ambient,seconds=300.):
    net=(np.asarray(load_kW)-np.asarray(battery_kW))*1000.
    field=magnetic_tangent(net)
    therm=advance_temperature(field,theta,plate,ambient,seconds)
    copper=R_WIND*field.rms**2
    dcu=2*(R_WIND*field.rms)[:,None]*field.rms_per_W
    lost=(4*therm.switch_watts+copper).sum()*CELLS/1000.
    dl=(4*therm.switch_per_W+dcu).sum(axis=0)*CELLS
    # These output derivatives are taken with respect to NET load. A battery
    # injection uses the same magnitudes with opposite signs.
    return PowerPoint(field,therm,float(net.sum()/1000.+lost),float(lost),1.+dl,dl,therm.junction_per_W*1000.)


def verify():
    from inputs import OUT
    from region_certificate import history
    import pandas as pd
    day=dict(np.load(OUT/"day_M4.npz"))
    rows=[]
    for slot in (0,48,96,144,168,216,252,287):
        m=history(day,slot)
        p=day["load"][slot]
        b=day["battery"][slot]
        exact=conversion(p,b,m.theta,m.sink,38.)
        for axis in range(3):
            kick=np.eye(3)[axis]*.005
            ahead=conversion(p+kick,b,m.theta,m.sink,38.)
            back=conversion(p-kick,b,m.theta,m.sink,38.)
            fd=(ahead.p_grid_kW-back.p_grid_kW)/.01
            dt=(ahead.heat.junction-back.heat.junction)/.01
            di=(ahead.wind.rms-back.wind.rms)/.01
            exp=abs(fd-exact.pgrid_per_kW[axis])
            err=np.max(abs(dt-exact.tj_per_kW[:,axis]))
            ei=np.max(abs(di-1000*exact.wind.rms_per_W[:,axis]))
            if max(exp,err,ei)>1e-5:
                raise ArithmeticError("Analytic magnetic/thermal Jacobian differs from central difference.")
            rows.append(dict(slot=slot,axis=axis,grid_derivative_error=exp,
                             temperature_K_kW_error=err,winding_A_kW_error=ei,
                             mechanism=exact.wind.mechanism))
    pd.DataFrame(rows).to_csv(OUT/"operating_tangent_audit.csv",index=False)


if __name__=="__main__":
    verify()
