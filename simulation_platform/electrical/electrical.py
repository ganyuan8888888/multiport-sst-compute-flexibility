"""Four winding link, exact switching-event integration and nonlinear three-bus control.
SI throughout. Positive terminal power is injected into the high frequency link.
Positive load is withdrawn at a dc bus; storage is positive on discharge.
"""
import numpy as np
from scipy.optimize import root
from scipy.integrate import solve_ivp
from scipy.linalg import eigvals
from numpy.linalg import solve
FS=20000.
VDC=800.
CELLS=45
L=np.diag(np.array([38.,71.,82.,63.])*1e-6)+1.85e-3*np.ones((4,4))
B=np.linalg.inv(L)
R_WIND=np.array([.016,.021,.024,.019])
C=np.array([.084,.106,.092])
KP=np.array([.0024,.0020,.0023])
KI=np.array([.78,.64,.72])
TAUL=np.array([.004,.0028,.005])
TAUS=np.array([.018,.013,.024])
SWCAP=np.array([450e3]*3)
def terminal(phi,v=None,binv=B,fs=FS):
    """SPS average from the exact triangular pairwise power law."""
    v=np.full(len(phi),VDC) if v is None else np.asarray(v)
    d=phi[None,:]-phi[:,None]       # positive lag downstream of row i
    g=-binv*v[:,None]*v[None,:]/(2*np.pi*fs)
    return (g*d*(1-abs(d)/np.pi)).sum(axis=1)
def flow_phi(power, v=None, cells=CELLS, start=None):
    power=np.asarray(power)
    def residual(phi): return -terminal(np.r_[0.,phi],v)[1:]*cells-power
    q=root(residual,np.zeros(3) if start is None else start,tol=2e-11)
    if np.max(abs(residual(q.x)))>2e-4 or np.max(abs(q.x))>1.5: raise ValueError('QAB phase branch infeasible')
    return np.r_[0.,q.x]
def pattern(t,lag,inner):
    """Three-level bridge: widening both zero plateaus gives phase-duty operation."""
    a=(np.asarray(t)[:,None]-lag[None,:])%1
    return (((a>=inner)&(a<.5-inner)).astype(float)-((a>=.5+inner)&(a<1-inner)).astype(float))
def exact_cycle(lag,v,invL=B,fs=FS,inner=None,return_trace=False):
    """Integrate each constant-voltage interval exactly, enforce zero dc current."""
    lag=np.asarray(lag);v=np.asarray(v)
    inner=np.zeros_like(lag) if inner is None else np.asarray(inner)
    knots=np.unique(np.round(np.r_[0,1,((lag[:,None]+np.c_[inner,.5-inner,.5+inner,1-inner])%1).ravel()],13))
    h=np.diff(knots); sign=pattern((knots[:-1]+knots[1:])/2,lag,inner)
    vb=sign*v
    slope=vb@invL.T
    di=slope*h[:,None]/fs
    i=np.vstack([np.zeros(len(lag)),np.cumsum(di,axis=0)])
    i-=np.sum((i[1:]+i[:-1])*.5*h[:,None],axis=0)
    rms=np.sqrt(np.sum(h[:,None]*(i[1:]**2+i[1:]*i[:-1]+i[:-1]**2)/3,axis=0))
    p=(vb*(i[1:]+i[:-1])*.5*h[:,None]).sum(axis=0)
    if return_trace: return p,rms,knots,i,sign
    return p,rms
def harmonic(lag,v,invL=B,fs=FS,inner=None,nh=401):
    inner=np.zeros_like(lag) if inner is None else np.asarray(inner)
    k=np.arange(1,2*nh,2)[:,None]
    vb=2*v/(1j*np.pi*k)*np.cos(2*np.pi*k*inner)*np.exp(-2j*np.pi*k*lag)
    current=(vb@invL.T)/(2j*np.pi*k*fs)
    return 2*(vb*current.conj()).real.sum(axis=0),np.sqrt(2*np.sum(abs(current)**2,axis=0))
def device(rms,Tj=65.,fs=FS):
    """One switch, 50% conduction. Hard-switching upper-duty design; no guaranteed ZVS credit."""
    r=np.interp(Tj,[25,75,125,175],[.008,.0098,.0124,.0157])
    isw=np.asarray(rms)*np.sqrt(2)
    e=np.interp(isw,[0,25,75,150,225,300],[.52,1.02,2.02,3.37,5.06,6.95])*1e-3
    return .5*rms**2*r+fs*e*VDC/600*(1+.0011*(np.asarray(Tj)-25))
def electrical_input(net,Tj=65.):
    phi=flow_phi(net); _,rms=exact_cycle(phi/(2*np.pi),np.full(4,VDC))
    loss=4*device(rms,Tj)+R_WIND*rms**2
    return phi,rms,loss*CELLS
def bridge_current(phi,v):
    return -CELLS*terminal(np.r_[0.,phi],np.r_[VDC,v])[1:]/v
def jac(f,x):
    x=np.asarray(x,float); h=np.maximum(abs(x)*2.e-6,2e-6)
    return np.column_stack([(f(x+e)-f(x-e))/(2*h[i]) for i,e in enumerate(np.diag(h))])
class BusModel:
    def __init__(self,pload,storage=None):
        self.p=np.asarray(pload,float);self.s=np.zeros(3) if storage is None else np.asarray(storage,float)
        self.v=np.full(3,VDC);self.phi=flow_phi(self.p-self.s)[1:]
        self.x=np.r_[self.v,[0.]*3,self.p/VDC,self.s/VDC]
        J=jac(lambda q:bridge_current(q,self.v),self.phi)
        G=jac(lambda v:bridge_current(self.phi,v),self.v)
        ident=np.eye(3);zero=np.zeros((3,3));diag=np.diag; cinv=diag(1/C)
        self.J,self.G=J,G
        self.A=np.block([[cinv@(G-J@diag(KP)),cinv@J@diag(KI),-cinv,cinv],[-ident,zero,zero,zero],[-diag(self.p/VDC**2/TAUL),zero,-diag(1/TAUL),zero],[-diag(self.s/VDC**2/TAUS),zero,zero,-diag(1/TAUS)]])
        self.B=np.vstack([np.zeros((6,6)),np.column_stack([diag(1/(VDC*TAUL)),zero]),np.column_stack([zero,diag(1/(VDC*TAUS))])])
        self.alpha=-eigvals(self.A).real.max()
    def fr(self,f):
        return solve(2j*np.pi*f*np.eye(12)-self.A,self.B)[:3]
    def minimum_return_difference(self,frequencies):
        z=2j*np.pi*np.asarray(frequencies,dtype=float)[:,None]
        eye=np.eye(3)
        ysrc=eye*(z*C)[:,None,:]-self.G+self.J*(KP+KI/z)[:,None,:]
        l=1/(1+z*TAUL)
        b=1/(1+z*TAUS)
        ynet=eye*((-self.p*l+self.s*b)/VDC**2)[:,None,:]
        ret=eye+np.linalg.solve(ysrc,ynet)
        return np.linalg.svd(ret,compute_uv=False)[:,-1].min()

    def nodal(self,f):
        z=2j*np.pi*f
        Ysrc=np.diag(z*C)-self.G+self.J@np.diag(KP+KI/z)
        l=1/(1+z*TAUL);b=1/(1+z*TAUS)
        Ynet=np.diag((-self.p*l+self.s*b)/VDC**2)
        ret=np.eye(3)+solve(Ysrc,Ynet)
        return solve(Ysrc+Ynet,np.column_stack([-np.diag(l),np.diag(b)])/VDC),np.linalg.svd(ret,compute_uv=False)[-1],np.linalg.inv(Ysrc+Ynet)
    def rhs(self,t,x,inp):
        v,z,il,ib=np.split(x,4)
        u=inp(t)
        e=VDC-v; phi=self.phi+KP*e+KI*z
        actual=np.clip(phi,-.85,.85)
        return np.r_[(bridge_current(actual,v)-il+ib)/C,e+(actual-phi)/KP,((self.p+u[:3])/v-il)/TAUL,((self.s+u[3:])/v-ib)/TAUS]
    def simulate(self,t,inp,x0=None):
        s=solve_ivp(lambda t,x:self.rhs(t,x,inp),(t[0],t[-1]),self.x if x0 is None else x0,t_eval=t,method='DOP853',atol=2e-9,rtol=2e-8,max_step=min(.001,t[-1]/25))
        if not s.success: raise RuntimeError(s.message)
        return s.y.T
def stress_matrix(model,f):
    """Stack odd-harmonic winding-current sensitivities; keep both frequency sidebands.
    Norms are period means. Controls perturb the bridge phase and winding voltages.
    """
    H=model.fr(f);v=model.v;lag=model.phi
    h=np.arange(1,64,2)[:,None]
    phase=np.r_[0.,lag]
    base=2*np.r_[VDC,v]/(1j*np.pi*h)*np.exp(-1j*h*phase)
    dphi=-np.diag(KP+KI/(2j*np.pi*f))@H
    U=np.vstack([np.zeros((1,6)),H])
    F=np.vstack([np.zeros((1,6)),dphi])
    rows=[]
    for side in [1,-1]:
        for j,order in enumerate(h[:,0]):
            vbase=base[j] if side==1 else base[j].conj()
            dv=vbase[:,None]*(U/np.r_[VDC,v][:,None]-1j*side*order*F)
            di=(B@dv)/(2j*np.pi*(side*order*FS+f))
            rows.append(np.sqrt(.008*CELLS)*di)
    gain=np.vstack(rows);return gain,gain.conj().T@gain
def bench():
    eq=np.array([48.166,69.947,63.540,51.947])*1e-6
    k=np.array([[0,.3123,.2847,.3946],[.4535,0,.2141,.3221],[.3756,.1945,0,.4098],[.4256,.2392,.3350,0]])
    b=(np.eye(4)-k)/eq[:,None];b=(b+b.T)/2
    volts=np.array([[100,280,60,340],[200,460,380,160],[300,250,520,440],[400,500,300,450]])
    phi=np.array([[0,.1926,.1931,.2005],[0,.2238,.2133,.1936],[0,.2175,.2145,.2113],[0,.1553,.1432,.1371]])
    d=np.array([[.0048,.1006,.0027,.1621],[.0049,.1604,.1339,.0063],[.0576,.0061,.0673,.0675],[.0569,.0795,.0041,.0055]])
    measured=np.array([[424.54,-147.14,-40.409,-205.83],[1184.2,-474.68,-387.07,-249.25],[2753.5,-615.32,-909.72,-1109.8],[3226.,-1248.6,-772.4,-1062.3]])
    calc=np.array([exact_cycle(p,v,b,1e5,di)[0] for p,v,di in zip(phi,volts,d)])
    return measured,calc,b,volts,phi,d
