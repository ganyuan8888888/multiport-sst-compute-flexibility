"""Schedule the three banks on tariff blocks using the nonlinear electrothermal operating point."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog,brentq

from dispatch import ETA
from inputs import DT
from network import background
from r5_secure_tariff import derivatives,grid_values,physical
from standby_gang_predecessor import SLOTS


def stored(bank):
    return 100.-DT*np.cumsum(np.where(bank>=0,bank/ETA,bank*ETA),axis=0)


def market_blocks(grid,price,first_free):
    # A block command changes at an issued power transition or a published tariff edge.
    steps=np.abs(np.diff(grid))
    edges=set((np.flatnonzero(steps[first_free-1:]>1.)+first_free).tolist())
    used=int((steps[:first_free-1]>.012).sum())
    edges.add(first_free)
    price_edges=sorted((i for i in range(first_free+1,len(grid)) if price[i]!=price[i-1]),
                       key=lambda i:-abs(price[i]-price[i-1]))
    for edge in price_edges:
        if len(edges)>=max(1,13-used):break
        edges.add(edge)
    start=sorted(edges)
    pulse=np.zeros((len(grid),len(start)))
    for k,(left,right) in enumerate(zip(start,start[1:]+[len(grid)])):
        pulse[left:right,k]=1.
    return pulse


def project_cycle(load,bank,adjust,closure):
    # Restore exact unrounded end-of-day SOC after sign changes, with one scalar per port.
    result=bank+adjust
    for p in range(result.shape[1]):
        signal=result[:,p]
        def residual(x):
            b=signal+x*closure
            return np.where(b>=0,b/ETA,b*ETA).sum()
        if abs(residual(0.))>1.e-8:
            amount=brentq(residual,-100.,100.,xtol=1.e-10)
            result[:,p]+=amount*closure
    return result,stored(result)


def run(old_load,new_load,old_bank,old_energy,ctx,reference,floors,first_free,curves,node,mode,trace=None):
    price=ctx["price"];bg=background();n=len(price)
    old=physical(old_load,old_bank,old_energy,price,reference,curves)
    initial_bank=old_bank+(new_load-old_load)
    initial_energy=stored(initial_bank)
    old_ac=grid_values(old.grid,bg,node)
    perturbed=grid_values(old.grid+1.,bg,node)
    vgrad=[b-a for a,b in zip(old_ac,perturbed)]
    pulse=market_blocks(old.grid,price,first_free)
    basis=sparse.kron(sparse.csr_matrix(pulse),sparse.eye(3),format="csr")
    dense=basis.toarray()
    k=dense.shape[1]
    no_action=physical(new_load,initial_bank,initial_energy,price,reference,curves)
    iterate=no_action
    best=None
    # Make the residual correction where the bank still has the final, known tariff block.
    close=pulse[:,-1]
    for step,radius in enumerate((18.,7.,2.5)):
        G,T,A=derivatives(new_load,iterate,curves)
        grid=(G@basis).toarray();temp=(T@basis).toarray();decay=(A@basis).toarray()
        energy=-DT*np.cumsum(np.where(iterate.bank>=0,1./ETA,ETA)[:,:,None]*dense.reshape(n,3,k),axis=0)
        idx=np.arange(n)
        upper=[];limit=[]
        def le(a,b):
            upper.append(np.asarray(a).reshape(-1,k))
            limit.append(np.asarray(b).reshape(-1))
        # Check actual storage, transferable power and recoverability at every endpoint.
        le(energy,178.-iterate.energy);le(-energy,iterate.energy-43.5)
        le(dense,100.-iterate.bank.ravel());le(-dense,100.+iterate.bank.ravel())
        net=new_load-iterate.bank
        le(-dense,old.peak-net.ravel());le(dense,old.peak+net.ravel())
        for f in range(3):
            healthy=[p for p in range(3) if p!=f]
            e=iterate.energy[:,healthy].sum(1);eg=energy[:,healthy,:].sum(1)
            le(-eg,e-floors[:,f]);le(-eg[:-1],e[:-1]-floors[1:,f])
        # The same pre-fault energy allocation is available for the scheduled departures.
        pre=np.asarray(SLOTS)-1
        le(-energy[pre],iterate.energy[pre]-old.energy[pre])
        full=old.temperature.max();room=full-iterate.temperature.ravel()
        crit=room<.6
        le(temp[crit],room[crit]-np.maximum(-room[crit],0.))
        damage_row=iterate.damage_gradient.ravel()@temp
        wear_room=old.damage-iterate.damage
        le(damage_row,wear_room-max(-wear_room,0.))
        le(-decay,iterate.decay-old.decay.min()+1.e-9)
        near=old_ac[0].min()
        le(-vgrad[0][:,None]*grid,old_ac[0]-near+vgrad[0]*(iterate.grid-old.grid)+2.e-11)
        ceiling=old_ac[1].max()
        le(vgrad[1][:,None]*grid,ceiling-old_ac[1]-vgrad[1]*(iterate.grid-old.grid)+2.e-11)
        qslot=int(np.argmax(old_ac[2]))
        le(grid[qslot],old.grid[qslot]-iterate.grid[qslot])
        called=iterate.grid<reference;service=DT*grid[called].sum(0)
        le(service,iterate.release-old.release)
        wallet=DT*(price@grid)/1000.
        signed=np.sign(iterate.bank).ravel()
        expense=wallet+.012*DT*(signed@dense)
        le(wallet,old.purchase-iterate.purchase)
        le(expense,old.bill-iterate.bill)
        change=np.diff(iterate.grid);difference=np.diff(grid,axis=0)
        ordinary=(pulse[1:]==pulse[:-1]).all(1)&(idx[:-1]>=first_free-1)
        for sign in (-1.,1.):
            allowed=np.maximum(.010,np.abs(np.diff(old.grid)))
            le(sign*difference[ordinary],allowed[ordinary]-sign*change[ordinary]+1.e-9)
            le(sign*difference,abs(np.diff(old.grid)).max()-sign*change)
        equality=energy[-1];target=100.-iterate.energy[-1]
        # Protect the operating point used for the held 300-second high-frequency replay.
        equality=np.vstack((equality,dense[168*3:169*3]))
        target=np.r_[target,(new_load[168]-iterate.bank[168])-(old_load[168]-old_bank[168])]
        c=expense+.008*service if mode=="cash" else service+.02*expense
        if step:
            # Once a market shift is found, repair the nonlinear margins on the
            # new physical trajectory, while keeping half the predicted delivery.
            le(service,.5*max(iterate.release-old.release,0.))
            c=damage_row+.15*expense
        answer=linprog(c,A_ub=np.vstack(upper),b_ub=np.concatenate(limit),A_eq=equality,b_eq=target,
                       bounds=(-radius,radius),method="highs",options={"threads":1})
        if not answer.success:
            if trace is not None:trace.append(dict(iteration=step+1,accepted=False,reason=answer.message))
            break
        full_step=(basis@answer.x).reshape(n,3)
        candidate=None;next_try=None
        for fraction in (1.,.5,.25,.125,.0625):
            bank,energy_trace=project_cycle(new_load,iterate.bank,full_step*fraction,close)
            if np.max(abs(bank))>100.+1.e-7 or np.max(energy_trace)>178.+1.e-7 or np.min(energy_trace)<43.5-1.e-7:continue
            if (np.min(energy_trace[pre]-old.energy[pre])< -1.e-7 or any(
                 np.min(energy_trace[:,[p for p in range(3) if p!=f]].sum(1)-floors[:,f]) < -1.e-7 or
                 np.min(energy_trace[:-1,[p for p in range(3) if p!=f]].sum(1)-floors[1:,f]) < -1.e-7
                 for f in range(3))):continue
            candidate=physical(new_load,bank,energy_trace,price,reference,curves)
            if next_try is None:next_try=candidate
            gains=dict(bill=old.bill-candidate.bill,purchase=old.purchase-candidate.purchase,
                       release=candidate.release-old.release,temp=old.temperature.max()-candidate.temperature.max(),
                       damage=old.damage-candidate.damage,decay=candidate.decay.min()-old.decay.min(),
                       peak=old.peak-candidate.peak,ramp=old.ramp-candidate.ramp)
            eligible=min(gains.values())>=-1.e-8 and gains["bill"]>1.e-6
            if eligible:
                low,worst,q=grid_values(candidate.grid,bg,node)
                gains.update(voltage=low.min()-old_ac[0].min(),deviation=old_ac[1].max()-worst.max(),q=q.max()-old_ac[2].max())
                eligible=min(gains["voltage"],gains["deviation"])>=-1.e-10 and gains["q"]>=-1.e-7
            if trace is not None:trace.append(dict(iteration=step+1,fraction=fraction,accepted=eligible,**gains))
            if eligible:
                best=candidate
                break
        if best is not None or next_try is None:break
        iterate=next_try
    if best is None:return None
    return best.bank,best.energy
