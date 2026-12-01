"""Causal recovery of complete task checkpoints following a single port isolation.

The deadline benchmark is the durable work on the pre-fault schedule by the same
absolute time. Physical seats, fabric transfers, new admissions, computed work,
lost volatile state and completed remote writes are checked independently.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil, inf
import numpy as np
import pandas as pd

from fabric import DirectedTopology, Fabric, FlowState
from checkpoints import normal, seating, CheckpointTraffic
from inputs import OUT


@dataclass
class RecoverTask:
    job: object
    target: float
    saved: float
    initial_saved: float
    payload_bytes: float
    due: float
    work: float
    phase: str = "waiting"
    port: int = -1
    seats: tuple = ()
    pending: set = field(default_factory=set)
    claimed_checkpoint: float = 0.
    lost: float = 0.
    executed: float = 0.
    restarts: int = 0
    transferred: float = 0.
    finished: float = inf

    def release(self):
        return self.job.start_slot * 300.


def prefix_state(writes, instant, fabric, traffic, ledger=None):
    k = 0
    if ledger is not None:
        # Restore from an observed empty link. Receipts after the fault cannot
        # establish that a preceding transfer had finished at the restart time.
        receipts = {(r["job"],r["checkpoint"]):r["committed_s"] for r in ledger.log
                    if r["committed_s"] < instant}
        last = 0.
        for i,write in enumerate(writes):
            end = min(instant,write.ready)
            if last+1e-8 < end:
                k = i
                fabric.clock = (last+end)*.5
            if write.ready >= instant or last == inf:
                break
            last = max(last,receipts.get((write.job,write.checkpoint),inf))
    while fabric.clock < instant - 1e-9:
        nw = writes[k].ready if k < len(writes) else inf
        until = min(nw, instant, fabric.next_event())
        traffic.arrivals(fabric.advance_one(until))
        while k < len(writes) and writes[k].ready <= fabric.clock + 1e-9:
            traffic.start(writes[k])
            k += 1
    return k


class PortRecovery:
    def __init__(self, method, port, slot, horizon, history, link_scale=1., detection_s=1.25, wiring=None, recorder=None, operating_day=None, checkpoint_reservation=None, recovery_placement=None, controller=None, resume_idle_prefix=False, bandwidth_policy=None):
        self.method = method
        self.controller = method if controller is None else controller
        self.recorder = recorder
        self.recovery_placement = recovery_placement
        self.bandwidth_policy = bandwidth_policy
        self.failed = port
        self.start = slot * 300.
        self.end = self.start + horizon * 300.
        self.detect = self.start + detection_s
        self.jobs, self.writes, self.baseline = history
        self.day = dict(np.load(OUT / ("day_" + method + ".npz"))) if operating_day is None else operating_day
        self.workload = dict(np.load(OUT / "day_input.npz"))
        self.seating = seating(self.jobs, self.workload["inference"])
        self.normal_seats = self._occupancy()
        self.fabric = Fabric(DirectedTopology.cluster(uplink_gbps=200. * link_scale,
                                                      checkpoint_gbps=80. * link_scale))
        self.traffic = CheckpointTraffic(self.fabric)
        self.write_index = prefix_state(self.writes, self.start, self.fabric, self.traffic,
                                        self.baseline if resume_idle_prefix else None)
        self.wiring = wiring
        self.native_jobs = set()
        self.failed_allocations = defaultdict(set)
        self.native_racks = defaultdict(set)
        if wiring is None:
            self.fabric.disconnect(f"leaf-{port}")
        else:
            route, timings, self.rack_kw = wiring
            self.route = route
            self.timings = timings
            for r, state in enumerate(timings):
                if state is None or not state.retained:
                    self.fabric.disconnect(f"rack-{port}-{r}")
            for j in self.jobs:
                if j.port != port:
                    continue
                original = self.seating[j.index]
                racks = {k // 6 for k in original}
                native = all(timings[r] is not None and timings[r].eligible and
                             (timings[r].retained or j.start_slot * 300 >= self.start + timings[r].restart_s)
                             for r in racks)
                if native:
                    self.native_jobs.add(j.index)
                for k in range(max(slot, j.start_slot), min(slot + horizon, j.stop_slot)):
                    self.failed_allocations[k].update(original)
                    if native:
                        self.native_racks[k].update(original)
        self.checkpoint_reservation=checkpoint_reservation
        self.healthy_receipts={}
        self.tasks = {}
        self.flows = {}
        self.events = []
        self.samples = []
        self.affected_rollback = 0.
        self.critical_shortfall = 0.
        self.critical_demand = 0.
        self.recovery_energy_kwh = np.zeros(3)
        self.secondary_cost = 0.
        self.snapshot_reserved = np.zeros(3, dtype=int)
        self.last_decision = self.start
        self.max_current_A = 0.
        self.min_reserve_kwh = inf
        for j in self.jobs:
            if j.port != port or j.start_slot * 300. >= self.end:
                continue
            saved, size = self.baseline.at(j.index, self.start)
            target, _ = self.baseline.at(j.index, self.end)
            if target <= saved + 1e-7:
                continue
            if j.index not in self.native_jobs:
                self.affected_rollback += max(0., j.planned_work(self.start) - saved)
            self.tasks[j.index] = RecoverTask(j, target, saved, saved, size,
                                               min(self.end, (j.stop_slot + j.slack) * 300.),
                                               saved)
            if j.index in self.native_jobs:
                self.tasks[j.index].phase = "native"
        self.initial_debt = sum(x.target - x.saved for x in self.tasks.values())

    def _occupancy(self):
        h = int(self.end / 300.)
        store = [defaultdict(set) for _ in range(h)]
        for j in self.jobs:
            if j.port == self.failed:
                continue
            for slot in range(max(0, j.start_slot), min(j.stop_slot, h)):
                store[slot][j.port].update(self.seating[j.index])
        return store

    def available(self, instant, *, commit=True):
        slot = min(len(self.normal_seats) - 1, int(instant / 300.))
        inf_nodes = self.workload["inference"][slot]
        free = {}
        for p in range(3):
            physical = sorted(set(range(24)) - self.normal_seats[slot][p])
            free[p] = set(physical[int(inf_nodes[p]):]) if p != self.failed else set()
        pending = int(inf_nodes[self.failed])
        if self.wiring is not None:
            # Healthy physical GPUs and re-fed GPUs retain distinct server identities.
            original_inference = sorted(set(range(24)) - self.failed_allocations[slot])[:pending]
            awake = set()
            for rack, timing in enumerate(self.timings):
                if timing is None or not timing.eligible:
                    continue
                if timing.retained or instant >= self.start + timing.restart_s:
                    if commit:
                        self.fabric.topology.offline.discard(f"rack-{self.failed}-{rack}")
                    awake.update(range(6 * rack, 6 * rack + 6))
            alive_inf = awake & set(original_inference)
            pending -= len(alive_inf)
            for server in awake - self.native_racks[slot] - alive_inf:
                electrical_port = self.route[server // 6]
                free[electrical_port].add(24 + server)
        # Give critical inference seats first, allocating to the largest free healthy pool.
        while pending and any(free.values()):
            p = max(free, key=lambda q: (len(free[q]), -q))
            free[p].remove(max(free[p]))
            pending -= 1
        if commit:
            self.snapshot_reserved = np.array([24 - len(free[p]) for p in range(3)])
        return free, pending, int(inf_nodes.sum())

    def _release(self, task):
        task.seats = ()
        task.port = -1
        task.pending.clear()

    def _preempt(self, task, why):
        outstanding = list(task.pending)
        for f in outstanding:
            self.fabric.cancel(f)
            self.flows.pop(f, None)
        task.lost += max(0., task.work - task.saved)
        task.work = task.saved
        self._release(task)
        task.phase = "waiting" if task.saved < task.target else "done"
        self.events.append((self.fabric.clock, task.job.index, why, task.saved))

    def _start_transfer(self, task, reading):
        counts = defaultdict(int)
        for k in task.seats:
            endpoint = (self.failed, (k - 24) // 6) if k >= 24 else (task.port, k // 6)
            counts[endpoint] += 1
        payload = task.payload_bytes if reading else task.job.payload()
        # Fresh jobs boot from the immutable parameter image, without optimizer state.
        if reading and payload <= 0.:
            payload = task.job.payload() * 2 / 14
        stage = "restore" if reading else "save"
        task.phase = stage
        task.pending.clear()
        for (physical, rack), n in counts.items():
            endpoint = f"rack-{physical}-{rack}"
            source, sink = ("durable-store", endpoint) if reading else (endpoint, "durable-store")
            size = payload * n / len(task.seats)
            weight = self.bandwidth_policy.transfer_weight(reading, len(counts)) if self.bandwidth_policy is not None else 1.
            key = self.fabric.submit(source, sink, size, task.job.index, stage, weight=weight)
            task.pending.add(key)
            self.flows[key] = task.job.index
        task.claimed_checkpoint = task.saved if reading else task.work
        self.events.append((self.fabric.clock, task.job.index, stage, task.claimed_checkpoint))

    def _commit(self, task):
        task.saved = max(task.saved, task.claimed_checkpoint)
        task.payload_bytes = task.job.payload()
        if task.saved >= task.target - 1e-7:
            task.finished = self.fabric.clock
            task.phase = "done"
            self._release(task)
        else:
            task.phase = "running"
        self.events.append((self.fabric.clock, task.job.index, "durable", task.saved))

    def accept(self, completed):
        for write in self.traffic.arrivals(completed):
            if self.checkpoint_reservation is not None and write.port!=self.failed:
                self.healthy_receipts.setdefault(write.job,[]).append((self.fabric.clock,write.work))
            if write.job in self.tasks:
                task = self.tasks[write.job]
                # A snapshot that passed the failed leaf before interruption may still commit.
                previous=task.saved
                task.saved = max(task.saved, min(task.target, write.work))
                task.payload_bytes = sum(x for _, x in write.shards)
                if task.saved >= task.target and task.phase != "done":
                    self._preempt(task, "retained remote copy")
                    task.finished = self.fabric.clock
                elif (self.bandwidth_policy is not None and task.saved>previous+1e-7 and
                      task.phase in ("restore","running") and
                      self.bandwidth_policy.refresh_profitable(self,task)):
                    # Cancel the older image. The new durable state must traverse the
                    # physical fabric into a full gang before computation can resume.
                    self._preempt(task,"reload newer durable checkpoint")
        for flow in completed:
            if flow not in self.flows:
                continue
            task = self.tasks[self.flows.pop(flow)]
            task.pending.remove(flow)
            if task.phase == "restore":
                task.transferred += self.fabric.flows[flow].total
            if not task.pending:
                if task.phase == "restore":
                    task.phase = "running"
                    task.work = task.claimed_checkpoint
                    task.restarts += 1
                elif task.phase == "save":
                    self._commit(task)

    def decide(self, instant):
        free, missing, total = self.available(instant)
        users = [x for x in self.tasks.values() if x.phase in ("running", "save", "restore")]
        used = defaultdict(set)
        for task in sorted(users, key=lambda t: (t.due, t.job.index)):
            p = task.port
            if not set(task.seats).issubset(free[p]):
                self._preempt(task, "healthy admission")
                continue
            if used[p].intersection(task.seats):
                raise ArithmeticError("Two recovery tasks claim the same physical server.")
            used[p].update(task.seats)
        for p in range(3):
            free[p] -= used[p]
        if instant >= self.detect - 1e-9:
            candidates = [v for v in self.tasks.values() if v.phase == "waiting" and
                          v.release() <= instant + 1e-9]
            order = self.recovery_placement.priority if self.recovery_placement is not None else lambda t: (t.due, -t.saved, t.job.index)
            for task in sorted(candidates, key=order):
                possible = [p for p in range(3) if len(free[p]) >= task.job.servers]
                if not possible:
                    continue
                # A causal placement decision reads only the historical state and current reservation.
                slot = min(287, int(instant / 300))
                if self.controller in ("M1","M3static"):
                    p = max(possible, key=lambda dest: (len(free[dest]), -dest))
                elif self.controller == "M2":
                    # Deadline-aware spatial assignment based on admitted compute and measured terminal power.
                    # Re-fed racks draw through their receiving port even though they retain server identity.
                    extra_kw = np.zeros(3)
                    for other in self.tasks.values():
                        if other.phase in ("running", "restore", "save"):
                            extra_kw[other.port] += len(other.seats) * (5.8 if other.port == 1 else 4.1)
                    if self.wiring is not None:
                        for rack, dest in enumerate(self.route):
                            if dest >= 0 and self.timings[rack].eligible and instant >= self.start+self.timings[rack].connect_s:
                                extra_kw[dest] += self.rack_kw[slot, self.failed, rack]
                    measured_room = 450. - self.day["load"][slot] + self.day["battery"][slot] - extra_kw
                    watts_per_server = np.array([4.1, 5.8, 4.1])
                    speed = np.minimum(task.job.servers, np.maximum(0., measured_room / watts_per_server))
                    def priority(dest):
                        time_to_finish = (task.target-task.saved) / speed[dest] if speed[dest] > 0 else inf
                        return (max(0., instant + time_to_finish - task.due), time_to_finish,
                                -len(free[dest]), -measured_room[dest], dest)
                    p = min(possible, key=priority)
                else:
                    p = max(possible, key=lambda dest: (len(free[dest]), -self.day["Tj"][slot, dest+1], -dest))
                allocation = tuple(sorted(free[p])[:task.job.servers])
                if self.recovery_placement is not None:
                    p, allocation = self.recovery_placement.choose(self, task, possible, free, instant)
                task.port, task.seats = p, allocation
                free[p] -= set(allocation)
                self._start_transfer(task, True)
        return missing, total

    def run(self):
        next_tick = self.start
        missing = total = 0
        while self.fabric.clock < self.end - 1e-8:
            now = self.fabric.clock
            while self.write_index < len(self.writes) and self.writes[self.write_index].ready <= now + 1e-9:
                w = self.writes[self.write_index]
                if w.port != self.failed or w.job in self.native_jobs:
                    weight=1.
                    if self.checkpoint_reservation is not None and now>=self.detect and w.job in self.tasks:
                        task=self.tasks[w.job]
                        if task.saved<task.target:
                            weight=self.checkpoint_reservation.get((w.job,w.checkpoint),1.)
                    if self.bandwidth_policy is not None and now>=self.detect and w.port!=self.failed:
                        weight=self.bandwidth_policy.healthy.get((w.job,w.checkpoint),weight)
                    self.traffic.start(w,weight=weight)
                self.write_index += 1
            if now >= next_tick - 1e-9 or abs(now - self.detect) < 1e-8:
                missing, total = self.decide(now)
                debt = sum(max(0., x.target - x.saved) for x in self.tasks.values())
                self.samples.append([now - self.start, debt, missing,
                                     sum(len(x.seats) for x in self.tasks.values()),
                                     sum(x.transferred for x in self.tasks.values())])
                if now >= next_tick - 1e-9:
                    next_tick += 5.
            active = [x for x in self.tasks.values() if x.phase == "running"]
            slot = min(287, int(now / 300))
            # Preserve surviving background services and the incremental branch power limit.
            extra = np.zeros(3)
            for task in active:
                extra[task.port] += len(task.seats) * (5.8 if task.port == 1 else 4.1)
            factors = np.ones(3)
            healthy = np.arange(3) != self.failed
            available_kw = 450. - self.day["load"][slot] + self.day["battery"][slot]
            transferred_load = np.zeros(3)
            if self.wiring is not None:
                for r, pr in enumerate(self.route):
                    if pr >= 0 and self.timings[r].eligible and now >= self.start + self.timings[r].connect_s:
                        transferred_load[pr] += self.rack_kw[slot, self.failed, r]
                available_kw -= transferred_load
            positive = extra > 0.
            factors[positive] = np.clip(available_kw[positive] / extra[positive], 0., 1.)
            rated_kw = 1250 * self.day["v"][slot, int(self.day["node"]) - 1]
            background_kw = (self.day["load"][slot] - self.day["battery"][slot])[healthy].sum()
            background_kw += transferred_load.sum()
            additional_kw = np.dot(factors, extra)
            if additional_kw > 0:
                factors *= np.clip((rated_kw - background_kw) / additional_kw, 0., 1.)
            rates = {x.job.index: len(x.seats) * factors[x.port] for x in active}
            finish = min((now + max(0., x.target - x.work) / rates[x.job.index] for x in active
                          if rates[x.job.index] > 0.), default=inf)
            nw = self.writes[self.write_index].ready if self.write_index < len(self.writes) else inf
            detect = self.detect if self.detect > now + 1e-9 else inf
            end = min(self.end, self.fabric.next_event(), next_tick, nw, detect, finish)
            dt = max(0., end - now)
            if self.recorder is not None and dt>0:
                self.recorder.interval(self,now,end,slot,healthy,transferred_load,factors*extra,active,rates,missing,total)
            for t in active:
                step = min(t.target - t.work, dt * rates[t.job.index])
                t.work += step
                t.executed += step
            self.recovery_energy_kwh += dt / 3600. * factors * extra
            self.secondary_cost += dt / 3600. * np.dot(factors, extra) * self.workload["price"][slot] / 1000.
            self.critical_shortfall += dt * missing
            self.critical_demand += dt * total
            self.max_current_A = max(self.max_current_A, max(
                (self.day["load"][slot, healthy] - self.day["battery"][slot, healthy] +
                 (transferred_load + factors * extra)[healthy]) * 1000 / 800.))
            self.min_reserve_kwh = min(self.min_reserve_kwh, self.day["energy"][slot, healthy].min())
            completed = self.fabric.advance_one(end)
            self.accept(completed)
            for task in active:
                if task.phase == "running" and task.work >= task.target - 1e-7:
                    self._start_transfer(task, False)
        self.fabric.validate()
        completed = [t for t in self.tasks.values() if t.saved >= t.target - 1e-6]
        remaining = sum(max(0., t.target - t.saved) for t in self.tasks.values())
        ret = dict(method=self.method, failed_port=self.failed + 1, fault_slot=int(self.start / 300),
                   horizon_min=(self.end - self.start) / 60, affected_jobs=len(self.tasks),
                   durable_jobs=len(completed), initial_debt_server_s=self.initial_debt,
                   final_debt_server_s=remaining, rollback_at_fault_server_s=self.affected_rollback,
                   interrupted_service_server_s=self.critical_shortfall,
                   inference_reserved_server_s=self.critical_demand,
                   restored_payload_GB=sum(t.transferred for t in self.tasks.values()) / 1e9,
                   recovery_electricity_kWh=self.recovery_energy_kwh.sum(),
                   recovery_electricity_USD=self.secondary_cost,
                   healthy_dc_current_peak_A=self.max_current_A, surviving_reserve_min_kWh=self.min_reserve_kwh,
                   last_durable_s=(max([self.start] + [t.finished for t in completed]) - self.start),
                   native_jobs=sum(k in self.native_jobs for k in self.tasks),
                   electrically_transferred_racks=0 if self.wiring is None else sum(p >= 0 for p in self.route),
                   all_restored=remaining <= 1e-6 and self.critical_shortfall <= 1e-6)
        if self.checkpoint_reservation is not None:
            shortage=0.
            for job in self.jobs:
                if job.port==self.failed:continue
                due=min(self.end,(job.stop_slot+job.slack)*300.)
                if due<=self.start:continue
                target,_=self.baseline.at(job.index,due)
                original,_=self.baseline.at(job.index,self.start)
                actual=max([original]+[work for instant,work in self.healthy_receipts.get(job.index,()) if instant<=due+1e-8])
                shortage+=max(0.,target-actual)
            ret["healthy_due_shortfall_server_s"]=shortage
        return ret, np.asarray(self.samples)


def scenarios():
    results = []
    for m in ("M1", "M2", "M3", "M4"):
        history = normal(m, save=True)
        traces = {}
        for slot in (48, 96, 144, 168, 216, 252):
            for p in range(3):
                case = PortRecovery(m, p, slot, 6, history)
                row, trace = case.run()
                results.append(row)
                traces[f"s{slot}_p{p + 1}"] = trace
        np.savez_compressed(OUT / ("task_recovery_" + m + ".npz"), **traces)
        print(m, "detailed fabric and task replay finished", flush=True)
    pd.DataFrame(results).to_csv(OUT / "task_recovery_cases.csv", index=False)


if __name__ == "__main__":
    scenarios()
