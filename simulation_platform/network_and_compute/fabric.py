"""Directed store-and-forward fabric for checkpoints and server-state migration.

A checkpoint write and its remote copy finish only after the bytes in every path
segment have drained. Sharing is recomputed when an endpoint, an active stream,
or a link changes. Queued, transmitting, propagation and committed byte counts
are explicit. All time values are seconds and all wire payloads are bytes.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from heapq import heappop, heappush
from itertools import count
from math import fsum, inf, isfinite, ulp
from typing import Dict, Tuple


@dataclass(frozen=True)
class Link:
    name: str
    source: str
    sink: str
    rate: float
    delay: float
    sharing: str
    active: bool = True

    def __post_init__(self):
        if self.rate <= 0 or self.delay < 0:
            raise ValueError("Invalid link rate or propagation delay.")


class FlowState(Enum):
    ACTIVE = 1
    IN_FLIGHT = 2
    COMPLETE = 3
    CANCELLED = 4


@dataclass
class Flow:
    key: int
    owner: int
    kind: str
    start: float
    total: float
    path: Tuple[str, ...]
    remaining: float
    weight: float
    rate_cap: float
    state: FlowState = FlowState.ACTIVE
    hop: int = 0
    wire_bytes: float = 0.
    completed_bytes: float = 0.
    wire_compensation: float = 0.
    ready: float = inf
    end: float = inf
    route_history: list = field(default_factory=list)

    @property
    def link(self):
        return self.path[self.hop]


class DirectedTopology:
    def __init__(self):
        self.links = {}
        self.outgoing = defaultdict(list)
        self.capacity = {}
        self.offline = set()

    def add(self, link):
        if link.name in self.links:
            raise ValueError("Repeated link identity.")
        if link.sharing in self.capacity and self.capacity[link.sharing] != link.rate:
            raise ValueError("A shared serializer has inconsistent rate declarations.")
        self.links[link.name] = link
        self.outgoing[link.source].append(link.name)
        self.capacity[link.sharing] = link.rate

    def duplex(self, name, a, b, gbps, latency, efficiency, shared=False):
        payload = gbps * 1e9 / 8 * efficiency
        for suffix, x, y in (("+", a, b), ("-", b, a)):
            channel = name if shared else name + suffix
            self.add(Link(name + suffix, x, y, payload, latency, channel))

    def route(self, source, sink, size):
        if source in self.offline or sink in self.offline:
            raise ValueError("Route endpoint is disconnected.")
        if source == sink:
            return tuple()
        pending = [(0., source, tuple())]
        best = {source: 0.}
        while pending:
            cost, node, path = heappop(pending)
            if cost > best[node]:
                continue
            if node == sink:
                return path
            for name in self.outgoing[node]:
                edge = self.links[name]
                if edge.sink in self.offline or name in self.offline:
                    continue
                next_cost = cost + edge.delay + size / edge.rate
                if next_cost < best.get(edge.sink, inf):
                    best[edge.sink] = next_cost
                    heappush(pending, (next_cost, edge.sink, path + (name,)))
        raise ValueError("No connected path between endpoints.")

    @classmethod
    def cluster(cls, port_count=3, racks_per_port=4, uplink_gbps=200.,
                checkpoint_gbps=80., efficiency=.86):
        model = cls()
        for port in range(port_count):
            leaf = f"leaf-{port}"
            for rack in range(racks_per_port):
                endpoint = f"rack-{port}-{rack}"
                model.duplex(endpoint + "-nic", endpoint, leaf, 100., 3e-6, efficiency)
            for spine in (0, 1):
                model.duplex(f"fabric-{port}-{spine}", leaf, f"spine-{spine}",
                             uplink_gbps, (4 + spine) * 1e-6, efficiency)
        for spine in (0, 1):
            model.duplex(f"store-uplink-{spine}", f"spine-{spine}", "store-switch",
                         2 * uplink_gbps, 6e-6, efficiency)
        model.duplex("checkpoint-io", "store-switch", "durable-store",
                     checkpoint_gbps, .00045, efficiency, shared=True)
        return model


def share(caps, weights, capacity):
    """Weighted max-min service at a link with individual endpoint rate caps."""
    if len(caps) != len(weights):
        raise ValueError("Link contenders and weights must have equal cardinality.")
    order = sorted(range(len(caps)), key=lambda k: caps[k] / weights[k])
    remaining = capacity
    total_weight = sum(weights)
    result = [0.] * len(caps)
    for index in order:
        proportional = max(0., remaining) * weights[index] / total_weight
        value = min(caps[index], proportional)
        result[index] = value
        remaining -= value
        total_weight -= weights[index]
    return result


class Fabric:
    def __init__(self, topology):
        self.topology = topology
        self.clock = 0.
        self.flows = {}
        self.history = []
        self._ids = count(1)
        self.bytes_on_link = defaultdict(float)
        self.link_compensation = defaultdict(float)
        self.last_active = {}
        self.active = set()
        self.propagating = set()

    def submit(self, source, sink, size, owner, kind, weight=1., rate_cap=inf):
        if size < 0 or not isfinite(size) or weight <= 0. or rate_cap <= 0.:
            raise ValueError("Invalid transfer request.")
        path = self.topology.route(source, sink, size)
        key = next(self._ids)
        f = Flow(key, owner, kind, self.clock, size, path, size, weight, rate_cap)
        self.flows[key] = f
        if not path or size == 0:
            f.remaining = 0.
            f.completed_bytes = size
            f.state = FlowState.COMPLETE
            f.end = self.clock
            self.history.append((self.clock, key, "commit", size))
        else:
            self.active.add(key)
        return key

    def cancel(self, key):
        f = self.flows[key]
        if f.state in (FlowState.CANCELLED, FlowState.COMPLETE):
            return
        self.active.discard(key)
        self.propagating.discard(key)
        f.state = FlowState.CANCELLED
        f.end = self.clock
        self.history.append((self.clock, key, "cancel", f.wire_bytes))

    def disconnect(self, node):
        self.topology.offline.add(node)
        cancelled = []
        for key in sorted(self.active | self.propagating):
            flow = self.flows[key]
            for name in flow.path[flow.hop:]:
                edge = self.topology.links[name]
                if node in (name, edge.source, edge.sink):
                    self.cancel(key)
                    cancelled.append(key)
                    break
        return cancelled

    def rates(self):
        grouped = defaultdict(list)
        for key in sorted(self.active):
            edge = self.topology.links[self.flows[key].link]
            grouped[edge.sharing].append(key)
        answer = {}
        for resource, keys in grouped.items():
            contenders = [self.flows[k] for k in keys]
            cap = self.topology.capacity[resource]
            rates = share([f.rate_cap for f in contenders], [f.weight for f in contenders], cap)
            if sum(rates) > cap * (1. + 2e-12):
                raise ArithmeticError("Aggregate wire rate exceeded its link capacity.")
            answer.update(zip(keys, rates))
        return answer

    def next_event(self, rates=None):
        if rates is None:
            rates = self.rates()
        event = min((self.flows[k].ready for k in self.propagating), default=inf)
        for k, rate in rates.items():
            if rate > 0.:
                event = min(event, self.clock + self.flows[k].remaining / rate)
        return event

    def _finish_hop(self, key):
        f = self.flows[key]
        f.remaining = 0.
        f.route_history.append((f.link, self.clock))
        f.state = FlowState.IN_FLIGHT
        f.ready = self.clock + self.topology.links[f.link].delay
        self.active.remove(key)
        self.propagating.add(key)

    def _arrivals(self):
        committed = []
        for key in sorted(tuple(self.propagating)):
            f = self.flows[key]
            if f.ready > self.clock + 2e-12:
                continue
            self.propagating.remove(key)
            if f.hop + 1 == len(f.path):
                f.end = self.clock
                f.state = FlowState.COMPLETE
                f.completed_bytes = f.total
                self.history.append((self.clock, key, "commit", f.total))
                committed.append(key)
            else:
                f.hop += 1
                f.remaining = f.total
                f.ready = inf
                f.state = FlowState.ACTIVE
                self.active.add(key)
        return committed

    def advance_one(self, until):
        if until < self.clock - 1e-10:
            raise ValueError("Fabric cannot run backwards.")
        rates = self.rates()
        end = min(until, self.next_event(rates))
        if not isfinite(end):
            raise ValueError("Unbounded advance on an idle fabric.")
        dt = max(0., end - self.clock)
        self.clock = end
        for k, rate in rates.items():
            f = self.flows[k]
            sent = min(dt * rate, f.remaining)
            f.remaining -= sent
            corrected = sent - f.wire_compensation
            new_total = f.wire_bytes + corrected
            f.wire_compensation = (new_total - f.wire_bytes) - corrected
            f.wire_bytes = new_total
            old = self.bytes_on_link[f.link]
            corrected = sent - self.link_compensation[f.link]
            self.bytes_on_link[f.link] = old + corrected
            self.link_compensation[f.link] = (self.bytes_on_link[f.link] - old) - corrected
            if f.remaining <= max(2e-5, rate * 4e-12, rate * 4e-16 * abs(end)):
                self._finish_hop(k)
        return self._arrivals()

    def advance(self, until):
        finished = []
        while self.clock < until - 1e-12:
            finished.extend(self.advance_one(until))
        return finished

    def validate(self):
        for f in self.flows.values():
            if f.remaining < 0. or f.remaining > f.total + 1e-4:
                raise ArithmeticError("A transfer violates its byte ledger.")
            if f.state == FlowState.COMPLETE:
                bound = max(.02, 1e-10 * f.total * max(1, len(f.path)))
                if abs(f.wire_bytes - f.total * len(f.path)) > bound:
                    raise ArithmeticError("End-to-end committed bytes disagree with hop counters.")
        total = fsum(self.bytes_on_link.values())
        if abs(total - fsum(f.wire_bytes for f in self.flows.values())) > max(.001, 2 * ulp(total)):
            raise ArithmeticError("Link and transfer byte counters disagree.")
