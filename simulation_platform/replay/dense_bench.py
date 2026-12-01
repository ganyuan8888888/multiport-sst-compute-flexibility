"""Map all 48 non-overlapping day intervals to independent switching and analytic tests."""
import numpy as np
from inputs import OUT
from electrical import FS,VDC,CELLS,flow_phi,exact_cycle,terminal,pattern
def prepare():
    day=np.load(OUT/'day_M4.npz');pq=(day['load']-day['battery']).reshape(48,6,3).mean(axis=1)*1000
    gates=[];rows=[];cycles=6;init=None
    for j,p in enumerate(pq):
        phase=flow_phi(p);lag=phase/(2*np.pi)
        cp,i,k,ct,g=exact_cycle(lag,np.full(4,VDC),return_trace=True)
        if init is None:init=ct[0]
        for c in range(cycles):
            ticks=k[:-1];signals=pattern(ticks+1e-10,lag,np.zeros(4))
            gates.extend(np.c_[(j*cycles+c+ticks)/FS,signals])
        rows.append([j,j*.5+.25,*p/1000,terminal(phase)[0]*CELLS/1000,*phase[1:]])
    gates.append([48*cycles/FS,*gates[-1][1:]])
    np.savetxt(OUT/'dense_gates.csv',gates,delimiter=',');np.savetxt(OUT/'dense_init.csv',init[None,:],delimiter=',')
    np.savetxt(OUT/'dense_reference.csv',rows,delimiter=',',header='block,hour,A_kW,B_kW,C_kW,analytical_kW,phase_A,phase_B,phase_C',comments='')
if __name__=='__main__':prepare()
