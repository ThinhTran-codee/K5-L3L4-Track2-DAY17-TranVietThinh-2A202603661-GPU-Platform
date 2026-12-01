"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Queue-based autoscaling policy with cold-start awareness and scale-down stabilization."""
    cap = max(1e-6, float(obs.capacity))
    cur = obs.ready + obs.starting

    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    dt = (obs.t - prev_t) if prev_t is not None and obs.t > prev_t else float(DECIDE_EVERY)

    # Estimate arrival rate (tasks/s): served + queue growth rate.
    dq_rate = (obs.waiting - prev_w) / dt
    inst_rate = max(0.0, obs.running + dq_rate)
    if "rate_ema" not in mem:
        rate_ema = inst_rate
    else:
        alpha = 0.6 if inst_rate >= mem["rate_ema"] else 0.3
        rate_ema = alpha * inst_rate + (1.0 - alpha) * mem["rate_ema"]

    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting
    mem["rate_ema"] = rate_ema

    # Target workers to keep up with incoming rate + drain queued backlog.
    # Higher cold_s uses a slightly longer drain horizon so we don't over-provision for brief spikes.
    drain_s = max(float(DECIDE_EVERY), min(12.0, 0.35 * obs.cold_s + 3.0))
    rate_workers = rate_ema / cap
    backlog_workers = obs.waiting / (cap * drain_s)

    # Account for workers already starting: they will help soon, so only scale above `cur`
    # when projected demand (rate + backlog) genuinely exceeds `cur` capacity.
    desired = max(MIN_WORKERS, math.ceil(rate_workers + backlog_workers))

    # Avoid scaling up if current + starting workers can drain the queue well before a new
    # worker would finish cold start and arrival rate is already below current capacity.
    if desired > cur and rate_ema <= cur * cap * 0.9:
        net_drain = max(0.0, cur * cap - rate_ema)
        if net_drain > 0 and (obs.waiting / net_drain) <= max(2.0, obs.cold_s * 0.6):
            desired = cur

    desired = max(MIN_WORKERS, min(MAX_WORKERS, desired))

    # Scale-down stabilization window: hold recent peak recommendation to avoid thrashing cold starts.
    hold_s = max(15.0, min(30.0, obs.cold_s * 0.75))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    hist = [(t, d) for t, d in hist if obs.t - t <= hold_s]
    mem["recs"] = hist

    if desired < cur:
        if obs.waiting > 0:
            # Never scale down while there is still a backlog waiting.
            desired = cur
        else:
            desired = max(d for _, d in hist)

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
