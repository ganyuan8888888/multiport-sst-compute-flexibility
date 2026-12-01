"""Normal execution, gang placement and remote durable checkpoints.

Alibaba supplies the cohort, release and duration. Checkpoint payload classes,
overlap fractions, fabrics and effective server work rates are case design data.
All-or-nothing acknowledgement is explicit across the physical rack shards.
"""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pandas as pd

from fabric import DirectedTopology, Fabric, FlowState
from inputs import OUT


@dataclass(frozen=True)
class TrainingJob:
    index: int
    origin: str
    role: str
    port: int
    start_slot: int
    duration: int
    servers: int
    checkpoint_slots: int
    release: int
    slack: int

    @property
    def stop_slot(self):
        return self.start_slot + self.duration

    @property
    def identity(self):
        return sha256((self.origin + "|" + self.role).encode()).digest()

    def payload(self):
        # Model, master weights and two optimizer moments per parameter, gathered once.
        params_billion = (7., 13., 34.)[int(self.identity[0]) % 3]
        state = params_billion * 1e9 * (2 + 4 + 4 + 4)
        return state + self.servers * 48 * 2**20

    def duty(self, age):
        if age == 0:
            return .72
        if (age + 1) % self.checkpoint_slots == 0:
            return .65
        return 1.

    def useful(self, elapsed):
        result = 0.
        for age in range(self.duration):
            wall = min(max(elapsed - age * 300., 0.), 300. * self.duty(age))
            result += wall * self.servers
        return result

    def planned_work(self, absolute_time):
        return self.useful(absolute_time - 300. * self.start_slot)


@dataclass(frozen=True)
class WritePlan:
    ready: float
    job: int
    checkpoint: int
    work: float
    port: int
    shards: tuple


def read_plan(method, *, plan=None):
    df = pd.read_csv(OUT / "jobs.csv")
    if plan is None:
        with np.load(OUT / ("assign_" + method + ".npz")) as f:
            plan = f["plan"]
    result = []
    for row in plan:
        j, p, s = map(int, row)
        a = df.iloc[j]
        result.append(TrainingJob(j, str(a.job), str(a.role), p, s, int(a.duration),
                                  int(a.nodes), int(a.checkpoint), int(a.release), int(a.slack)))
    if sorted(x.index for x in result) != list(range(len(df))):
        raise ArithmeticError("Every task must have exactly one start and port.")
    return sorted(result, key=lambda j: j.index)


def seating(jobs, inference):
    by_port = defaultdict(list)
    resources = defaultdict(dict)
    assignment = {}
    for job in jobs:
        by_port[job.port].append(job)
    for slot in range(len(inference)):
        for p in range(3):
            current = resources[p]
            expired = [server for server, end in current.items() if end <= slot]
            for server in expired:
                del current[server]
            starting = [j for j in by_port[p] if j.start_slot == slot]
            for j in sorted(starting, key=lambda job: (-job.servers, job.index)):
                free = [k for k in range(24) if k not in current]
                if len(free) < j.servers + inference[slot, p]:
                    raise RuntimeError("Insufficient unreserved gang capacity.")
                group = tuple(free[:j.servers])
                for k in group:
                    current[k] = j.stop_slot
                assignment[j.index] = group
            if len(current) + inference[slot, p] > 24:
                raise ArithmeticError("Training and critical inference reservations exceed a port.")
    return assignment


def writes_for(jobs, seats):
    result = []
    for j in jobs:
        serial = 0
        shards = defaultdict(int)
        for server in seats[j.index]:
            shards[server // 6] += 1
        payloads = tuple((r, j.payload() * n / j.servers) for r, n in sorted(shards.items()))
        for age in range(j.duration):
            if (age + 1) % j.checkpoint_slots and age < j.duration - 1:
                continue
            ready = (j.start_slot + age + j.duty(age)) * 300.
            serial += 1
            result.append(WritePlan(ready, j.index, serial, j.planned_work(ready),
                                    j.port, payloads))
    return sorted(result, key=lambda x: (x.ready, x.job, x.checkpoint))


class DurableLedger:
    def __init__(self, jobs):
        self.times = defaultdict(list)
        self.work = defaultdict(list)
        self.bytes = defaultdict(list)
        self.log = []
        self.jobs = jobs

    def commit(self, write, at):
        j = write.job
        data = sum(b for _, b in write.shards)
        previous = self.work[j][-1] if self.work[j] else 0.
        saved = max(previous, write.work)
        self.times[j].append(at)
        self.work[j].append(saved)
        self.bytes[j].append(data)
        self.log.append(dict(job=j, port=write.port, checkpoint=write.checkpoint,
                             ready_s=write.ready, committed_s=at, payload_bytes=data,
                             write_duration_s=at - write.ready, saved_server_s=saved,
                             new_server_s=saved - previous))

    def at(self, job, instant):
        idx = bisect_right(self.times[job], instant) - 1
        if idx < 0:
            return 0., 0.
        return self.work[job][idx], self.bytes[job][idx]


class CheckpointTraffic:
    def __init__(self, fabric):
        self.fabric = fabric
        self.remaining = {}
        self.owner = {}
        self.writes = {}

    def start(self, write, weight=1.):
        tag = (write.job, write.checkpoint)
        if tag in self.writes:
            raise ValueError("Duplicate distributed checkpoint transaction.")
        self.writes[tag] = write
        self.remaining[tag] = set()
        for rack, amount in write.shards:
            key = self.fabric.submit(f"rack-{write.port}-{rack}", "durable-store",
                                     amount, write.job, "checkpoint-write",weight=weight)
            self.owner[key] = tag
            self.remaining[tag].add(key)
        return tag

    def arrivals(self, completed):
        commits = []
        for key in completed:
            if key not in self.owner:
                continue
            tag = self.owner[key]
            self.remaining[tag].remove(key)
            if not self.remaining[tag]:
                commits.append(self.writes[tag])
        return commits


def normal(method, save=True, topology=None, *, scheduled_jobs=None, deadline_tail=None):
    if scheduled_jobs is not None and save:
        raise ValueError("An in-memory schedule must use a separate experimental ledger")
    jobs = read_plan(method) if scheduled_jobs is None else scheduled_jobs
    with np.load(OUT / "day_input.npz") as data:
        seats = seating(jobs, data["inference"])
    writes = writes_for(jobs, seats)
    fabric = Fabric(DirectedTopology.cluster() if topology is None else topology)
    traffic = CheckpointTraffic(fabric)
    ledger = DurableLedger(jobs)
    ledger.tail_moves = []
    tail_after = {}
    if deadline_tail is None:
        deadline_tail = method in ("M4deadlineService","M4onlineService")
        if not deadline_tail and scheduled_jobs is None:
            with np.load(OUT/f"assign_{method}.npz") as issued:
                deadline_tail=bool(issued["deadline_tail"]) if "deadline_tail" in issued else False
    if deadline_tail:
        by_id = {j.index: j for j in jobs}
        for final in writes:
            job = by_id[final.job]
            if final.checkpoint < 2 or job.duration < 2 or (job.duration-1) % job.checkpoint_slots:
                continue
            # At the end of the service day, a write that could miss the deadline even
            # with the whole store link warrants advancing the last compute segment.
            if final.ready < job.stop_slot*300.-1e-8 or final.ready+sum(b for _,b in final.shards)/fabric.topology.capacity["checkpoint-io"] <= 86400.:
                continue
            tail_after[job.index, final.checkpoint-1] = (job, final)
    k = 0
    while k < len(writes) or fabric.active or fabric.propagating:
        next_write = writes[k].ready if k < len(writes) else float("inf")
        event = min(next_write, fabric.next_event())
        if not np.isfinite(event):
            raise RuntimeError("Distributed storage blocked with pending transactions.")
        completed = fabric.advance_one(event)
        for write in traffic.arrivals(completed):
            ledger.commit(write, fabric.clock)
            tail = tail_after.pop((write.job,write.checkpoint),None)
            if tail is not None:
                job, final = tail
                slot_start = (job.stop_slot-1)*300.
                busy = (final.work-write.work)/job.servers
                if slot_start-300. <= fabric.clock < slot_start and busy > 0.:
                    # The same gang is still leased. Resume only after every shard
                    # acknowledged the previous transaction, at the original speed.
                    ready = fabric.clock+busy
                    if ready < final.ready-1e-8:
                        where = writes.index(final,k)
                        writes[where] = replace(final,ready=ready)
                        writes[k:] = sorted(writes[k:],key=lambda w:(w.ready,w.job,w.checkpoint))
                        ledger.tail_moves.append(dict(job=job.index,port=job.port,servers=job.servers,
                            prior_ready_s=write.ready,prior_ack_s=fabric.clock,nominal_start_s=slot_start,
                            nominal_ready_s=final.ready,actual_ready_s=ready,
                            advanced_compute_s=min(slot_start-fabric.clock,busy)))
        while k < len(writes) and writes[k].ready <= fabric.clock + 1e-10:
            traffic.start(writes[k])
            k += 1
    fabric.validate()
    for job in jobs:
        expected = job.useful(job.duration * 300.)
        saved, _ = ledger.at(job.index, fabric.clock)
        if abs(saved - expected) > 1e-6:
            raise ArithmeticError("Remote checkpoint did not commit all completed work.")
    if save:
        result = pd.DataFrame(ledger.log)
        result.to_csv(OUT / f"checkpoints_{method}.csv", index=False)
        links = pd.DataFrame(sorted(fabric.bytes_on_link.items()), columns=["link", "wire_bytes"])
        links.to_csv(OUT / f"fabric_{method}.csv", index=False)
    return jobs, writes, ledger


if __name__ == "__main__":
    for scheme in ("M1", "M2", "M3", "M4"):
        jobs, writes, ledger = normal(scheme)
        print(scheme, len(jobs), len(writes), pd.DataFrame(ledger.log).write_duration_s.max(),
              flush=True)
