"""Independent commutating L/R, nonlinear dc ports and sampled PI replay at the Simscape gate clock."""
import numpy as np
from bus_integrator import njit
from electrical import FS,B,R_WIND,C,CELLS,KP,KI,TAUL,TAUS,VDC
from inputs import OUT

@njit(cache=True)
def derivative(x,gate,load,batt):
    volts=np.empty(4);volts[0]=VDC;volts[1:]=x[4:7]
    out=np.empty(13)
    out[:4]=B@(gate*volts-R_WIND*x[:4])
    out[4:7]=(-gate[1:]*x[1:4]-x[7:10]+x[10:13])*CELLS/C
    out[7:10]=(load/(CELLS*np.maximum(x[4:7],480.))-x[7:10])/TAUL
    out[10:13]=(batt/(CELLS*np.maximum(x[4:7],480.))-x[10:13])/TAUS
    return out

@njit(cache=True)
def run_clock(init,gate_steps,subs):
    # Match the digital gate update, the one-carrier voltage sample delay, and the
    # separate one-tick commutation-current memory. Refine the integration within
    # the identical held 100 ns gate interval without changing its switching times.
    dt=1./(FS*gate_steps);h=dt/subs
    x=np.zeros(13);x[:4]=init[5:9];x[4:7]=VDC;x[7:10]=init[9:12]/(CELLS*VDC);x[10:13]=init[12:15]/(CELLS*VDC)
    nominal=init[2:5];delay=np.full(3,VDC);memory=x[:4].copy();pi=np.zeros(3);phase=np.zeros(4);cycles=np.zeros((240,3))
    for k in range(240*gate_steps):
        tick=k%gate_steps;which=k//gate_steps
        if tick==0:
            err=VDC-delay
            raw=nominal+KP*err+KI*pi
            phase[1:]=np.minimum(.85,np.maximum(-.85,raw))
            pi+=(err+(phase[1:]-raw)/KP)/FS
            delay=x[4:7].copy()
        pos=(tick/gate_steps-phase/(2*np.pi))%1.
        gate=np.where(pos<.5,1.,-1.)
        blank=(pos<FS*120e-9)|((pos>=.5)&(pos<.5+FS*120e-9))
        for b in range(4):
            if blank[b]:gate[b]=-np.sign(memory[b])
        memory=x[:4].copy()
        load=init[9:12] if which<70 else init[15:18];batt=init[12:15] if which<70 else init[18:21]
        for _ in range(subs):
            k1=derivative(x,gate,load,batt);k2=derivative(x+h*.5*k1,gate,load,batt)
            k3=derivative(x+h*.5*k2,gate,load,batt);k4=derivative(x+h*k3,gate,load,batt)
            before=x[4:7].copy();x+=h*(k1+2*k2+2*k3+k4)/6.
            cycles[which]+=.5*(before+x[4:7])/(gate_steps*subs)
    return cycles

def run():
    z=np.load(OUT/"averaged_independent_windows.npz");out={}
    for k in (1,2):
        init=np.loadtxt(OUT/f"closed_init_{k}.csv",delimiter=",")
        coarse=run_clock(init,500,1);fine=run_clock(init,500,2);ref=z[f"case{k}"][:,1:4]
        delta=np.max(abs(coarse-fine))
        if delta>.001:raise ArithmeticError("Carrier mean failed 100 to 50 ns integration refinement")
        out[f"case{k}"]=np.c_[ref,fine,coarse]
        print(k,delta,"max from Simscape",abs(fine-ref).max(),flush=True)
    np.savez_compressed(OUT/"clocked_voltage_validation.npz",**out)
if __name__=="__main__":run()
