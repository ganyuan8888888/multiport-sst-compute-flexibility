"""Prepare fault-free, synchronization, thermal and protection boundary windows from actual schedules."""
import numpy as np
from electrical import exact_cycle,FS,flow_phi,pattern
from inputs import OUT
def prepare(policy="M4",prefix="",cases=(1,2,3,4)):
    x=np.load(OUT/f'day_{policy}.npz'); tel=np.load(OUT/'telemetry.npz')
    stages=[int(x['alpha'].argmin()),int(x['seats'].sum(axis=1).argmax()),int(x['Tj'].max(axis=1).argmax()),168]
    np.savetxt(OUT/(prefix+'selected_replay_slots.csv'),[stages[i-1] for i in cases],fmt='%d')
    v=np.full(4,800.)
    for j in cases:
        k=stages[j-1]
        p=x['load'][k]*1000;b=x['battery'][k]*1000
        phase=flow_phi(p-b);lag=phase/(2*np.pi)
        _,_,knots,cur,_=exact_cycle(lag,v,return_trace=True)
        target=p.copy();target_b=b.copy()
        if j==1:target*=1.035
        elif j==2:
            # Genuine adjacent observations at the steepest held-out H100 increment, in original units.
            h=tel['H100_LLM_y'];bb=tel['B200_LLM_y'];dh=np.diff(h);i=np.argmax(abs(dh));target+=1e3*np.array([dh[i]*6,np.diff(bb)[i]*4,dh[i]*6])/.955
        elif j==3:target_b+=np.array([3e3,-5e3,2e3])
        else:target[1]=0;target_b[1]=0
        np.savetxt(OUT/f'{prefix}closed_init_{j}.csv',np.r_[j,k,phase[1:],cur[0],p,b,target,target_b][None,:],delimiter=',')
    if prefix:
        return
    lag=flow_phi(np.array([190,255,160])*1e3)/(2*np.pi)
    _,_,k,i,s=exact_cycle(lag,v,return_trace=True)
    ts=np.unique(np.hstack([k[:-1]+q for q in range(5)]))
    np.savetxt(OUT/'simscape_gates.csv',np.c_[ts/FS,pattern(ts+1e-9,lag,np.zeros(4))],delimiter=',')
    np.savetxt(OUT/'simscape_initial.csv',i[0][None,:],delimiter=',')
if __name__=='__main__':prepare()
