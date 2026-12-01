"""Model-parallel iteration graph, activation memory, power bins and electrical replay."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.signal import welch
from threadpoolctl import threadpool_limits

from collective_machine import GPU,RankPlacement,Interconnect,GPUDesign,Arena,Graph,Event,Engine,add_ring
from fabric import Fabric
from inputs import OUT
from electrical import BusModel,VDC
from bus_integrator import advance_record


@dataclass(frozen=True)
class TransformerShape:
    layers: int=12
    hidden: int=2048
    heads: int=16
    expansion: int=4
    length: int=512
    sequences: int=2
    microbatches: int=8
    data: int=2
    pipeline: int=2
    tensor: int=2

    def validate(self):
        if min(self.layers,self.hidden,self.heads,self.expansion,self.length,self.sequences,
               self.microbatches,self.data,self.pipeline,self.tensor)<1:
            raise ValueError("Invalid transformer model or parallelism.")
        if self.layers%self.pipeline or self.hidden%self.heads or self.heads%self.tensor:
            raise ValueError("The chosen pipeline and tensor degrees must divide the model layout.")

    @property
    def ranks(self):
        return [GPU(d,s,t) for d,s,t in product(range(self.data),range(self.pipeline),range(self.tensor))]

    @property
    def layer_parameters(self):
        # Dense attention Q/K/V/O plus two FFN projections and four normalization vectors.
        h=self.hidden
        return (4+2*self.expansion)*h*h+4*h

    @property
    def local_parameters(self):
        return self.layer_parameters*self.layers//self.pipeline//self.tensor

    @property
    def tokens(self):
        return self.sequences*self.length

    @property
    def activation_bytes(self):
        return 2*self.tokens*self.hidden

    @property
    def stage_layers(self):
        return self.layers//self.pipeline

    def attention(self,backward):
        h=self.hidden
        n=self.tokens
        t=self.tensor
        # QKV and output projection plus QKᵀ and AV. The latter scale quadratically
        # with sequence length. Dense training, including masked blocks, is assumed.
        projection=8*n*h*h/t
        pairwise=4*n*self.length*h/t
        f=(projection+pairwise)*(2 if backward else 1)*self.stage_layers
        activations=2*(n*h*4/t+n*self.length*self.heads/t)
        weights=2*4*h*h/t
        traffic=(activations*(3 if backward else 2)+weights*(2 if backward else 1))*self.stage_layers
        return f,traffic

    def feedforward(self,backward):
        n,h,t=self.tokens,self.hidden,self.tensor
        f=4*n*h*(h*self.expansion)/t
        weight_bytes=4*h*(h*self.expansion)/t
        movement=2*n*h*(2+self.expansion/t)
        factors=(2,3) if backward else (1,2)
        return f*factors[0]*self.stage_layers,(weight_bytes*factors[0]+movement*factors[1])*self.stage_layers

    def forward_residency(self,recompute):
        # Kept residual input for recomputation; otherwise include local QKV,
        # softmax probability and intermediate FF activations through all layers.
        residual=self.activation_bytes*self.stage_layers
        if recompute:
            return int(residual)
        qkv=3*self.activation_bytes/self.tensor
        softmax=2*self.sequences*self.heads*self.length**2/self.tensor
        ff=self.activation_bytes*self.expansion/self.tensor
        return int(residual+(qkv+softmax+ff)*self.stage_layers)


def place(shape,layout):
    out=[]
    for rank in shape.ranks:
        if layout=="local TP":
            node=rank.replica*shape.pipeline+rank.stage
        elif layout=="cross-node TP":
            node=rank.lane*shape.pipeline+rank.stage
        else:
            raise ValueError("Unknown node placement.")
        port=node%3
        hw="B200" if port==1 else "H100"
        out.append(RankPlacement(rank,node,port,hw))
    return out


def devices(placements):
    stats=json.loads((OUT/"mapping_coefficients.json").read_text(encoding="utf8"))
    table={}
    for item in placements:
        idle,active=stats[item.hardware+"_idle_active_kW"]
        h=item.hardware
        # Sustained design roofline is deliberately specified apart from the
        # measured endpoint power levels. Each calibration is for an eight-GPU node.
        if h=="H100":
            spec=(190.,2.1,80.,4.6e-6)
        else:
            spec=(300.,3.3,180.,4.1e-6)
        p0=idle*1000./8
        p1=active*1000./8
        table[item.rank]=GPUDesign(h,*spec,p0,p1,p0+.42*(p1-p0))
    return table


def add_kernel(graph,name,rank,parents,arithmetic,memory,workspace,iteration,
               allocation=(),release=(),priority=1):
    ev=Event(name,set(parents),rank,role="compute",flops=arithmetic,readwrite_bytes=memory,
             workspace_bytes=workspace,allocate=allocation,free=release,priority=priority,
             iteration=iteration)
    return graph.add(ev)


def pipeline_order(stages,stage,microbatches,schedule):
    if schedule=="fill drain":
        return [("F",i) for i in range(microbatches)]+[("B",i) for i in reversed(range(microbatches))]
    if schedule!="1F1B":
        raise ValueError("Unknown pipeline schedule.")
    warm=min(stages-stage-1,microbatches)
    ordered=[("F",i) for i in range(warm)]
    for i in range(microbatches-warm):
        ordered.extend([("F",warm+i),("B",i)])
    ordered.extend(("B",i) for i in range(microbatches-warm,microbatches))
    return ordered


class TrainingGraph:
    def __init__(self,shape,recompute,schedule):
        shape.validate()
        self.shape=shape
        self.recompute=recompute
        self.schedule=schedule
        self.graph=Graph()
        self.begin={}
        self.finish={}
        self.traffic_payload=0

    def kernels(self,it,rep,stage,mb,backward):
        s=self.shape
        ranks=[GPU(rep,stage,t) for t in range(s.tensor)]
        role="B" if backward else "F"
        key=(it,rep,stage,mb,role)
        name=f"{it}-{rep}-{stage}-{mb}-{role}"
        begin=self.graph.add(Event(name+"-start",set(),iteration=it))
        self.begin[key]=begin
        previous={begin}
        prior=["feedforward","attention"] if backward else ["attention","feedforward"]
        if backward and self.recompute:
            prior=["recompute attention","recompute feedforward"]+prior
        layer_order=range(s.stage_layers-1,-1,-1) if backward else range(s.stage_layers)
        for layer,phase in product(layer_order,prior):
            local=[]
            label=f"{name}-layer{layer}-{phase}"
            is_recompute=phase.startswith("recompute")
            coeff=(s.attention if phase.endswith("attention") else s.feedforward)
            arith,mem=coeff(backward and not is_recompute)
            for r in ranks:
                workspace=s.activation_bytes*(1+s.expansion/s.tensor)
                token=(it,rep,stage,mb,r.lane,layer)
                alloc=(token,s.forward_residency(self.recompute)//s.stage_layers) if not backward and phase==prior[-1] else ()
                free=token if backward and phase==prior[-1] else ()
                local.append(add_kernel(self.graph,label+"-"+str(r.lane),r,previous,
                                         arith/s.stage_layers,mem/s.stage_layers,workspace,it,alloc,free,priority=int(not backward)))
            # Row-parallel projection returns a complete residual to each lane.
            end=add_ring(self.graph,ranks,s.activation_bytes,local,label+"-allreduce",it)
            previous={end}
        self.finish[key]=next(iter(previous))

    def wire_stage(self,it,rep,stage,mb,backward):
        s=self.shape
        dst=stage-1 if backward else stage+1
        if not 0<=dst<s.pipeline:
            return
        role="B" if backward else "F"
        sends=tuple((GPU(rep,stage,t),GPU(rep,dst,t),s.activation_bytes) for t in range(s.tensor))
        parent=self.finish[it,rep,stage,mb,role]
        transfer=self.graph.add(Event(f"{it}-{rep}-{stage}-{mb}-{role}-activation",
                                      {parent},role="transport",sends=sends,iteration=it))
        self.graph.depends(self.begin[it,rep,dst,mb,role],transfer)

    def finite_iteration(self,it,previous):
        s=self.shape
        for d,p,m,b in product(range(s.data),range(s.pipeline),range(s.microbatches),(False,True)):
            self.kernels(it,d,p,m,b)
        for d,p,m,b in product(range(s.data),range(s.pipeline),range(s.microbatches),(False,True)):
            self.wire_stage(it,d,p,m,b)
        for d,p in product(range(s.data),range(s.pipeline)):
            order=pipeline_order(s.pipeline,p,s.microbatches,self.schedule)
            for step,(role,m) in enumerate(order):
                key=(it,d,p,m,role)
                if step:
                    last,n=order[step-1]
                    self.graph.depends(self.begin[key],self.finish[it,d,p,n,last])
                elif previous is not None:
                    self.graph.depends(self.begin[key],previous)
                if role=="B":
                    self.graph.depends(self.begin[key],self.finish[it,d,p,m,"F"])
        masters=[]
        for p,t in product(range(s.pipeline),range(s.tensor)):
            ranks=[GPU(d,p,t) for d in range(s.data)]
            producers=[self.finish[it,d,p,m,"B"] for d in range(s.data) for m in range(s.microbatches)]
            grad=2*s.local_parameters
            parent=add_ring(self.graph,ranks,grad,producers,f"{it}-{p}-{t}-gradient",it)
            for rank in ranks:
                params=s.local_parameters
                masters.append(add_kernel(self.graph,f"{it}-{rank.key}-adam",rank,[parent],16*params,
                                          28*params,4*params,it))
        return self.graph.add(Event(f"iteration-{it}-updated",set(masters),iteration=it))

    def build(self,iterations):
        previous=None
        for it in range(iterations):
            previous=self.finite_iteration(it,previous)
        return self.graph


def occupancy(segments,duration,dt):
    # Union of overlapping communication intervals, then exact area in every
    # measurement bin. A simultaneous send and receive occupies the engine once.
    n=int(np.ceil(duration/dt))
    delta=np.zeros(n+1)
    if not segments:return delta[:-1]
    merged=[]
    for a,b in sorted(segments):
        if merged and a<=merged[-1][1]+1.e-13:
            merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:
            merged.append((a,b))
    for a,b in merged:
        left=int(a//dt)
        right=min(n-1,int(np.nextafter(b,-np.inf)//dt))
        if right<left or left>=n:continue
        if left==right:
            delta[left]+=(b-a)/dt
        else:
            delta[left]+=((left+1)*dt-a)/dt
            delta[right]+=(b-right*dt)/dt
            if right>left+1:
                delta[left+1:right]+=1.
    if delta.max()>1+1.e-8:
        raise ArithmeticError("Engine occupancy exceeded a bin duration.")
    return np.clip(delta[:-1],0.,1.)


def power_signal(exec_result,placements,devices,dt=.002):
    activities=defaultdict(list)
    for start,end,r,kind in exec_result.occupancy:
        activities[r,kind].append((start,end))
    n=int(np.ceil(exec_result.makespan/dt))
    powers=np.zeros((n,3))
    parts=np.zeros((3,3))
    for item in placements:
        rank=item.rank
        d=devices[rank]
        comp=occupancy(activities[rank,"compute"],exec_result.makespan,dt)
        comm=occupancy(activities[rank,"transport"],exec_result.makespan,dt)
        active=occupancy(activities[rank,"transport"]+activities[rank,"compute"],exec_result.makespan,dt)
        # The communication increment is credited only during the part of a bin
        # for which computation is not already using the same device power budget.
        waiting=np.maximum(0.,active-comp)
        p=d.idle_W+comp*(d.compute_W-d.idle_W)+waiting*(d.transport_W-d.idle_W)
        if p.min()<d.idle_W-1e-7 or p.max()>d.compute_W+1e-7:
            raise ArithmeticError("Power attribution exceeded measured endpoint levels.")
        powers[:,item.cluster]+=p
        parts[item.cluster]+=np.array([comp.sum(),comm.sum(),(comp+comm-active).sum()])*dt
    return powers,parts


def experiment(shape,layout,recompute,schedule):
    places=place(shape,layout)
    dev=devices(places)
    arena=Arena(dev,{r:shape.local_parameters*16 for r in shape.ranks})
    interconnect=Interconnect()
    graph=TrainingGraph(shape,recompute,schedule).build(2)
    result=Engine(graph,Fabric(interconnect.make(places)),arena).run()
    p,parts=power_signal(result,places,dev)
    day=np.load(OUT/"day_M4.npz")
    t=168
    dc=day["load"][t]*1000.
    bat=day["battery"][t]*1000.
    transformer=BusModel(dc,bat)
    elapsed=(np.arange(len(p))+1)*.002
    ripple=p-p.mean(axis=0)
    out,phase,_=advance_record(transformer.x,dc+ripple,bat,transformer.phi,.002,4)
    freq,spec=welch(ripple,fs=500.,nperseg=min(512,len(p)),axis=0,scaling="density")
    sample=dict(layout=layout,checkpointing=recompute,schedule=schedule,operations=result.completed,
                ranks=len(places),iterations=2,tokens_per_iteration=shape.microbatches*shape.tokens*shape.data,
                wall_s=result.makespan,maximum_allocated_GB=max(result.peak_memory.values())/1e9,
                payload_GB=result.payload_bytes/1.e9,link_GB=result.wire_bytes/1.e9,
                engine_overlap_s=parts[:,2].sum(),mean_GPU_W=p.sum(axis=1).mean()/len(places),
                max_DC_excursion_mV=1000.*np.max(abs(out[:,:3]-VDC)),
                bus_ripple_V2s=np.sum((out[:,:3]-VDC)**2)*.002,
                maximum_PSD_W2_Hz=spec.sum(axis=1).max())
    return sample,np.c_[elapsed,p,out[:,:3]],freq,spec


def study():
    rows=[]
    archived={}
    shape=TransformerShape()
    for j,(layout,rc,scheme) in enumerate(product(("local TP","cross-node TP"),(False,True),("1F1B","fill drain"))):
        summary,record,freq,spectral=experiment(shape,layout,rc,scheme)
        rows.append(summary)
        archived[f"case{j}_signal"]=record
        archived[f"case{j}_spectral"]=np.c_[freq,spectral]
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"training_execution_cases.csv",index=False)
    np.savez_compressed(OUT/"training_execution_traces.npz",**archived)
    print(df[["layout","schedule","checkpointing","wall_s","maximum_allocated_GB"]].to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        study()
