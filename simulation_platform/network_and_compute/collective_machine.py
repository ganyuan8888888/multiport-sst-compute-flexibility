"""Event-driven GPU kernel, collective communication and memory resource simulation.

The same physical link fabric used by checkpoint recovery serves GPU transfers.
The scheduler distinguishes execution engines, resident activation tensors, link
serialization, collectives and propagation. Device throughput is an engineering
input; this controlled experiment does not claim a measured NCCL kernel trace.
"""
from collections import defaultdict
from dataclasses import dataclass,field
from heapq import heappop,heappush
from itertools import count
from math import inf,isfinite

import numpy as np

from fabric import DirectedTopology,Fabric


@dataclass(frozen=True,order=True)
class GPU:
    replica: int
    stage: int
    lane: int

    @property
    def key(self):
        return f"d{self.replica}-p{self.stage}-t{self.lane}"


@dataclass(frozen=True)
class RankPlacement:
    rank: GPU
    node: int
    cluster: int
    hardware: str


@dataclass(frozen=True)
class Interconnect:
    local_gbps: float=800.
    nic_gbps: float=200.
    uplink_gbps: float=400.
    local_latency_s: float=1.3e-6
    switch_latency_s: float=2.6e-6
    nic_latency_s: float=3.1e-6
    goodput: float=.86

    def make(self,placements):
        topo=DirectedTopology()
        nodes={}
        clusters=set()
        for item in placements:
            if item.node in nodes and nodes[item.node]!=item.cluster:
                raise ValueError("A server can belong to only one power and network cluster.")
            nodes[item.node]=item.cluster
            clusters.add(item.cluster)
            topo.duplex("rank-"+item.rank.key,item.rank.key,f"local-{item.node}",
                        self.local_gbps,self.local_latency_s,self.goodput)
        for n,p in nodes.items():
            topo.duplex(f"nic-{n}",f"local-{n}",f"leaf-{p}",self.nic_gbps,self.nic_latency_s,self.goodput)
        for p in sorted(clusters):
            topo.duplex(f"uplink-{p}",f"leaf-{p}","spine",self.uplink_gbps,
                        self.switch_latency_s,self.goodput)
        return topo


@dataclass(frozen=True)
class GPUDesign:
    label: str
    tensor_TF_s: float
    memory_TB_s: float
    memory_GB: float
    launch_s: float
    idle_W: float
    compute_W: float
    transport_W: float

    def kernel(self,flops,bytes_moved):
        if not isfinite(flops+bytes_moved) or min(flops,bytes_moved)<0:
            raise ValueError("A kernel needs finite nonnegative arithmetic and memory traffic.")
        return self.launch_s+max(flops/(self.tensor_TF_s*1.e12),bytes_moved/(self.memory_TB_s*1.e12))

    def memory_ok(self,resident,workspace):
        return resident+workspace<=self.memory_GB*1.e9+1.e-6


@dataclass
class Arena:
    devices: dict
    parameter: dict
    alive: dict=field(default_factory=lambda:defaultdict(dict))
    peak: dict=field(default_factory=lambda:defaultdict(float))

    def allocate(self,rank,token,amount):
        if token in self.alive[rank]:
            raise ArithmeticError("Duplicate resident activation allocation.")
        self.alive[rank][token]=amount
        self.inspect(rank,0.)

    def release(self,rank,token):
        if token not in self.alive[rank]:
            raise ArithmeticError("Backward execution needs an activation that was already released.")
        del self.alive[rank][token]

    def inspect(self,rank,workspace):
        present=self.parameter[rank]+sum(self.alive[rank].values())
        self.peak[rank]=max(self.peak[rank],present+workspace)
        if not self.devices[rank].memory_ok(present,workspace):
            raise MemoryError(f"HBM capacity exceeded on {rank.key} at {present+workspace:g} bytes.")

    def finished(self):
        if any(v for v in self.alive.values()):
            raise ArithmeticError("Training iteration retained a stale activation tensor.")


@dataclass
class Event:
    name: str
    parents: set
    rank: object=None
    role: str="barrier"
    flops: float=0.
    readwrite_bytes: float=0.
    workspace_bytes: float=0.
    allocate: tuple=()
    free: tuple=()
    sends: tuple=()
    priority: int=0
    iteration: int=0


class Graph:
    def __init__(self):
        self.events=[]
        self.outgoing=defaultdict(list)
        self.labels={}

    def add(self,event):
        if event.name in self.labels:
            raise ValueError(f"Repeated event identity {event.name}")
        i=len(self.events)
        if any(parent<0 or parent>=i for parent in event.parents):
            raise ValueError("Create dependencies in topological order or attach them after construction.")
        self.events.append(event)
        self.labels[event.name]=i
        for parent in event.parents:
            self.outgoing[parent].append(i)
        return i

    def depends(self,child,parent):
        if child==parent:
            raise ValueError("A training event cannot depend on itself.")
        ev=self.events[child]
        if parent not in ev.parents:
            ev.parents.add(parent)
            self.outgoing[parent].append(child)

    def order(self):
        degree=[len(q.parents) for q in self.events]
        pending=[i for i,n in enumerate(degree) if n==0]
        visited=[]
        while pending:
            i=pending.pop()
            visited.append(i)
            for k in self.outgoing[i]:
                degree[k]-=1
                if degree[k]==0:pending.append(k)
        if len(visited)!=len(self.events):
            raise ArithmeticError("The pipeline, collective or engine order contains a dependency cycle.")
        return visited


@dataclass
class RingMessage:
    sender: int
    receiver: int
    chunk: int
    contributors: frozenset


def ring_protocol(size):
    if size<1:
        raise ValueError("A collective requires at least one participating rank.")
    known=[[frozenset([r]) for _ in range(size)] for r in range(size)]
    rounds=[]
    # Each rank forwards one reduced chunk per step. The set ledger checks for
    # double addition and proves the value arriving at each rank contains exactly
    # the inputs of the specified communicator.
    for step in range(size-1):
        wave=[]
        for rank in range(size):
            chunk=(rank-step)%size
            dest=(rank+1)%size
            wave.append(RingMessage(rank,dest,chunk,known[rank][chunk]))
        for msg in wave:
            before=known[msg.receiver][msg.chunk]
            if before&msg.contributors:
                raise ArithmeticError("An input was added twice in reduce-scatter.")
            known[msg.receiver][msg.chunk]=before|msg.contributors
        rounds.append(wave)
    for step in range(size-1):
        wave=[]
        for rank in range(size):
            chunk=(rank+1-step)%size
            dest=(rank+1)%size
            contributors=known[rank][chunk]
            if len(contributors)!=size:
                raise ArithmeticError("All-gather attempted to forward a partial sum.")
            wave.append(RingMessage(rank,dest,chunk,contributors))
        for msg in wave:
            known[msg.receiver][msg.chunk]=msg.contributors
        rounds.append(wave)
    expected=frozenset(range(size))
    if any(ch!=expected for row in known for ch in row):
        raise ArithmeticError("Ring all-reduce left a missing contributor or chunk.")
    return rounds


def add_ring(graph,ranks,payload,parents,label,iteration=0):
    n=len(ranks)
    sizes=np.full(n,payload//n,dtype=np.int64)
    sizes[:int(payload%n)]+=1
    if sizes.sum()!=payload:
        raise ArithmeticError("Tensor partition lost the last non-divisible bytes.")
    previous=set(parents)
    for k,rounds in enumerate(ring_protocol(n)):
        sends=tuple((ranks[q.sender],ranks[q.receiver],int(sizes[q.chunk])) for q in rounds)
        node=graph.add(Event(f"{label}-phase-{k}",previous,role="transport",sends=sends,iteration=iteration))
        previous={node}
    return graph.add(Event(label+"-complete",previous,iteration=iteration))


@dataclass
class Execution:
    first: np.ndarray
    last: np.ndarray
    peak_memory: dict
    occupancy: list
    wire_bytes: float
    payload_bytes: float
    resource_bytes: dict
    completed: int

    @property
    def makespan(self):
        return float(self.last.max(initial=0.))


class Engine:
    def __init__(self,graph,fabric,arena):
        graph.order()
        self.g=graph
        self.fabric=fabric
        self.arena=arena
        n=len(graph.events)
        self.left=np.array([len(ev.parents) for ev in graph.events])
        self.first=np.full(n,np.nan)
        self.end=np.full(n,np.nan)
        self.ready=[]
        self.busy={}
        self.compute=[]
        self.network={}
        self.flows=defaultdict(set)
        self.done=0
        self.serial=count()
        self.activity=[]
        self.payload=0.
        for i in np.flatnonzero(self.left==0):
            self.enqueue(int(i))

    def enqueue(self,index):
        ev=self.g.events[index]
        heappush(self.ready,(ev.priority,next(self.serial),index))

    def complete(self,i,t):
        if np.isfinite(self.end[i]):
            raise ArithmeticError("Duplicate event completion.")
        ev=self.g.events[i]
        self.end[i]=t
        self.done+=1
        if ev.role=="compute":
            del self.busy[ev.rank]
            if ev.free:self.arena.release(ev.rank,ev.free)
            if ev.allocate:
                token,amount=ev.allocate
                self.arena.allocate(ev.rank,token,amount)
        for child in self.g.outgoing[i]:
            self.left[child]-=1
            if self.left[child]==0:self.enqueue(child)
            if self.left[child]<0:raise ArithmeticError("Dependency counter underflow.")

    def launch(self):
        deferred=[]
        while self.ready:
            priority,seq,i=heappop(self.ready)
            ev=self.g.events[i]
            t=self.fabric.clock
            if ev.role=="compute":
                if ev.rank in self.busy:
                    deferred.append((priority,seq,i))
                    continue
                self.arena.inspect(ev.rank,ev.workspace_bytes)
                dt=self.arena.devices[ev.rank].kernel(ev.flops,ev.readwrite_bytes)
                self.busy[ev.rank]=i
                heappush(self.compute,(t+dt,i))
                self.first[i]=t
                self.activity.append((t,t+dt,ev.rank,"compute"))
            elif ev.role=="transport":
                self.first[i]=t
                for src,dst,amount in ev.sends:
                    if not amount:continue
                    key=self.fabric.submit(src.key,dst.key,amount,i,"collective")
                    self.payload+=amount
                    self.network[key]=(i,src,dst,t)
                    self.flows[i].add(key)
                if not self.flows[i]:
                    self.complete(i,t)
            else:
                self.first[i]=t
                self.complete(i,t)
        for item in deferred:heappush(self.ready,item)

    def run(self):
        while self.done<len(self.g.events):
            self.launch()
            if self.done==len(self.g.events):break
            compute_time=self.compute[0][0] if self.compute else inf
            net_time=self.fabric.next_event()
            upcoming=min(compute_time,net_time)
            if not isfinite(upcoming):
                raise ArithmeticError("No progress event for a partially executed training graph.")
            finished=self.fabric.advance_one(upcoming)
            t=self.fabric.clock
            for key in finished:
                i,src,dst,start=self.network.pop(key)
                self.activity.extend([(start,t,src,"transport"),(start,t,dst,"transport")])
                self.flows[i].remove(key)
                if not self.flows[i]:self.complete(i,t)
            while self.compute and self.compute[0][0]<=t+1.e-12:
                _,i=heappop(self.compute)
                self.complete(i,t)
        self.fabric.validate()
        self.arena.finished()
        if self.busy or self.network:
            raise ArithmeticError("A completed iteration has in-flight GPU or network work.")
        for i,ev in enumerate(self.g.events):
            if ev.parents and self.first[i]+1.e-11<max(self.end[j] for j in ev.parents):
                raise ArithmeticError("A dependency started before its producer finished.")
        return Execution(self.first,self.end,dict(self.arena.peak),self.activity,
                         sum(self.fabric.bytes_on_link.values()),self.payload,
                         dict(self.fabric.bytes_on_link),self.done)
