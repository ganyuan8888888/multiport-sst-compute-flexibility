"""Event-resolved inference service on the benchmark-compatible Azure cohort.

Anonymous trace inputs give arrival times and token counts. MLPerf server logs anchor
eight-GPU rates and loaded latency envelopes. Azure did not publish corresponding
served latencies; output percentiles therefore belong to this case model only.
"""
from collections import deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from time import perf_counter_ns
import re

import numpy as np
import pandas as pd

from inputs import DATA, OUT


@dataclass(frozen=True)
class ServiceEnvelope:
    hardware: str
    samples_s: float
    tokens_s: float
    first_min_s: float
    first_median_s: float
    first_p99_s: float
    output_min_s: float
    output_median_s: float
    output_p99_s: float
    memory_bytes: float
    context_limit: int = 4096
    kv_page_tokens: int = 16
    weight_bytes: float = 70e9
    memory_fraction: float = .82
    kv_bytes_token: int = 2 * 80 * 8 * 128 * 2

    @classmethod
    def read(cls, hw):
        body = (DATA / f"mlperf_{hw}.txt").read_text(encoding="utf8")
        if "Result is : VALID" not in body:
            raise ValueError("Only valid official MLPerf load-generator results may be fitted.")
        def num(key):
            matches = re.findall(r"^" + re.escape(key) + r"\s*:\s*([0-9.]+)", body,
                                 re.M | re.I)
            if not matches:
                raise KeyError(key)
            if len(set(matches)) > 1:
                raise ValueError("Ambiguous MLPerf performance key.")
            return float(matches[0])
        return cls(hw, num("Completed samples per second"), num("Completed tokens per second"),
                   num("Min First Token latency (ns)") * 1e-9,
                   num("50.00 percentile first token latency (ns)") * 1e-9,
                   num("99.00 percentile first token latency (ns)") * 1e-9,
                   num("Min Time to Output Token (ns)") * 1e-9,
                   num("50.00 percentile time to output token (ns)") * 1e-9,
                   num("99.00 percentile time to output token (ns)") * 1e-9,
                   8 * (80. if hw == "H100" else 180.) * 1e9)

    @property
    def prefix_lanes(self):
        return max(1, int(np.ceil(self.samples_s * self.first_median_s)))

    @property
    def resident_limit(self):
        # Reserve a full-context KV region for each admitted stream. The decision
        # is independent of the future completion length in the trace.
        full_pages = int(np.ceil(self.context_limit / self.kv_page_tokens))
        per_request = full_pages * self.kv_page_tokens * self.kv_bytes_token
        return int((self.memory_bytes * self.memory_fraction - self.weight_bytes) // per_request)

    def prefill_seconds(self, prompt_tokens, reference_length):
        processing = self.first_median_s - self.first_min_s
        return self.first_min_s + processing * prompt_tokens / reference_length

    def token_rate(self, active, servers):
        if active == 0 or servers < 1:
            return 0.
        load = min(1., active / (servers * self.tokens_s * self.output_median_s))
        delay = self.output_min_s + load * (self.output_median_s - self.output_min_s)
        return min(1 / delay, servers * self.tokens_s / active)


@dataclass(frozen=True)
class Request:
    key: int
    arrival: float
    context: int
    output: int


class InferencePool:
    def __init__(self, model, reference, port):
        self.model = model
        self.reference = reference
        self.port = port
        self.servers = 1
        self.clock = 0.
        self.virtual = 0.
        self.queue = deque()
        self.prefill = []
        self.decode = []
        self.service = {}
        self.records = []
        self.high_water = 0
        self.gpu_seconds = 0.
        self.roundoff_tokens = 0.

    def change_capacity(self, count):
        if count < 0:
            raise ValueError("Negative count of inference reservations.")
        self.servers = int(count)
        self._admit()

    def add(self, request):
        if request.arrival < self.clock - 1e-7:
            raise ValueError("An inference arrival was inserted after service advanced.")
        self.queue.append(request)
        self._admit()

    def _admit(self):
        cap = self.servers * self.model.resident_limit
        lanes = self.servers * self.model.prefix_lanes
        while self.queue and len(self.prefill) < lanes and len(self.prefill) + len(self.decode) < cap:
            item = self.queue.popleft()
            end = self.clock + self.model.prefill_seconds(item.context, self.reference)
            self.service[item.key] = [item, self.clock, np.nan]
            heappush(self.prefill, (end, item.key))
            self.high_water = max(self.high_water, len(self.prefill) + len(self.decode))

    def next_internal(self):
        prefix = self.prefill[0][0] if self.prefill else np.inf
        rate = self.model.token_rate(len(self.decode), self.servers)
        if self.decode and rate:
            distance = max(0., self.decode[0][0] - self.virtual)
            finish = self.clock + distance / rate
        else:
            finish = np.inf
        return min(prefix, finish)

    def _finish(self, key):
        item, start, first = self.service.pop(key)
        self.records.append((item.key, self.port, item.arrival, item.context,
                             item.output, start, first, self.clock))

    def _events(self):
        while self.decode and self.decode[0][0] <= self.virtual + 3e-9:
            virtual, key = heappop(self.decode)
            self.roundoff_tokens = max(self.roundoff_tokens, abs(virtual - self.virtual))
            self._finish(key)
        while self.prefill and self.prefill[0][0] <= self.clock + 1e-10:
            _, key = heappop(self.prefill)
            item = self.service[key][0]
            self.service[key][2] = self.clock
            if item.output <= 1:
                self._finish(key)
            else:
                heappush(self.decode, (self.virtual + item.output - 1, key))
        self._admit()

    def advance(self, until):
        if until < self.clock - 1e-9:
            raise ValueError("Request service cannot advance backwards.")
        while self.clock < until - 1e-9:
            at = min(until, self.next_internal())
            if not np.isfinite(at):
                raise RuntimeError("Unbounded clock on a pool with no available servers.")
            dt = at - self.clock
            self.virtual += dt * self.model.token_rate(len(self.decode), self.servers)
            if self.decode or self.prefill:
                self.gpu_seconds += dt * self.servers * 8
            self.clock = at
            self._events()
        self.clock = until


def traces():
    output = []
    audit = []
    for workload in ("conv", "code"):
        df = pd.read_csv(DATA / ("azure_" + workload + ".csv"))
        all_ns = pd.to_datetime(df.TIMESTAMP, format="mixed", utc=True).astype("int64").to_numpy()
        relative = (all_ns - np.min(all_ns)) / 1e9
        c, o = df.ContextTokens.to_numpy(), df.GeneratedTokens.to_numpy()
        # The subset definition belongs to this calibration test; the dispatch input
        # retains the full Azure workload, including overlength and zero-output requests.
        valid = (c > 0) & (o > 0) & (c + o <= 4096) & (relative < 3600.)
        idx = np.flatnonzero(valid)
        idx = idx[np.argsort(relative[idx], kind="stable")]
        output.append((relative[idx], c[idx], o[idx], idx))
        audit.append(dict(trace=workload, raw=len(df), included=len(idx),
                          excluded_context=int(((c + o) > 4096).sum()),
                          zero_output=int((o <= 0).sum()), median_context=np.median(c[idx])))
    return output, audit


def choose_port(key, reservations):
    total = sum(reservations)
    if not total:
        raise ValueError("At least one inference server is required.")
    # A deterministic weighted assignment independent of token counts and future duration.
    pos = ((int(key) * 2654435761) % 2**32) / 2**32 * total
    return int(np.searchsorted(np.cumsum(reservations), pos, side="right"))


def simulate_day(capacity=None, selector=None, output_prefix="inference"):
    trace, audit = traces()
    reference = np.median(np.concatenate([x[1] for x in trace]))
    envelopes = [ServiceEnvelope.read(x) for x in ("H100", "B200", "H100")]
    pools = [InferencePool(e, reference, p) for p, e in enumerate(envelopes)]
    arrivals = []
    for hour in range(24):
        t, c, o, idx = trace[hour % 2]
        for sub in range(len(t)):
            arrivals.append(Request(hour * 1000000 + int(idx[sub]),
                                    hour * 3600. + t[sub], int(c[sub]), int(o[sub])))
    plan = np.load(OUT / "day_input.npz")["inference"] if capacity is None else np.asarray(capacity)
    if plan.shape != (288, 3) or (plan < 0).any() or not np.all(plan == np.floor(plan)):
        raise ValueError("Expected one nonnegative integer reservation per port and slot")
    ix = 0
    routing_ns = 0
    for slot, seats in enumerate(plan):
        start = slot * 300.
        for port, pool in enumerate(pools):
            pool.advance(start)
            pool.change_capacity(seats[port])
        while ix < len(arrivals) and arrivals[ix].arrival < start + 300.:
            item = arrivals[ix]
            if selector is not None:
                for available in pools:
                    available.advance(item.arrival)
            dispatch_start = perf_counter_ns()
            port = choose_port(item.key, seats) if selector is None else selector(item.context, seats, pools)
            routing_ns += perf_counter_ns() - dispatch_start
            pools[port].advance(item.arrival)
            pools[port].add(item)
            ix += 1
    day_gpu_seconds=[]
    for p in pools:
        p.advance(86400.)
        day_gpu_seconds.append(float(p.gpu_seconds))
        # Service events straddling midnight use the final reservation until completion.
        if p.servers == 0 and (p.prefill or p.queue or p.decode):
            raise RuntimeError("The terminal service reservation cannot drain its backlog.")
        while p.prefill or p.decode or p.queue:
            p.advance(p.next_internal() + 1e-8)
    record = pd.DataFrame([row for pool in pools for row in pool.records],
                          columns=["request", "port", "arrival_s", "context_tokens",
                                   "output_tokens", "prefill_start_s", "first_s", "finish_s"])
    if len(record) != len(arrivals) or record.request.nunique() != len(record):
        raise ArithmeticError("Inference completion records do not match request identities.")
    if record.output_tokens.sum() != sum(v.output for v in arrivals):
        raise ArithmeticError("Decode completions do not conserve output tokens.")
    record["TTFT_s"] = record.first_s - record.arrival_s
    record["latency_s"] = record.finish_s - record.arrival_s
    record["TPOT_s"] = (record.finish_s - record.first_s) / (record.output_tokens - 1).replace(0, np.nan)
    record.to_parquet(OUT / (output_prefix + "_requests.parquet"), index=False)
    pd.DataFrame(audit).to_csv(OUT / (output_prefix + "_cohort.csv"), index=False)
    pd.DataFrame([dict(requests=ix,router_wall_s=routing_ns*1.e-9)]).to_csv(OUT/(output_prefix+"_router_clock.csv"),index=False)
    pd.DataFrame([dict(port=p.port,billed_gpu_s=day_gpu_seconds[p.port],tail_gpu_s=p.gpu_seconds-day_gpu_seconds[p.port]) for p in pools]).to_csv(OUT/(output_prefix+"_occupancy.csv"),index=False)
    rows = []
    for port, group in record.groupby("port"):
        for quant in (.50, .95, .99):
            vals = group[["TTFT_s", "latency_s", "TPOT_s"]].quantile(quant).to_dict()
            rows.append(dict(port=port + 1, quantile=quant, requests=len(group),
                             peak_resident=pools[port].high_water, **vals))
    pd.DataFrame(rows).to_csv(OUT / (output_prefix + "_percentiles.csv"), index=False)
    print(len(record), "requests", record.output_tokens.sum(), "output tokens", flush=True)
    return record


if __name__ == "__main__":
    simulate_day()
