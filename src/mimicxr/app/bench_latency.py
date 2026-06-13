"""Latency + throughput benchmark for the MimicXR pipeline.

Runs the full retarget pipeline (filter -> predict -> body retarget -> arm IK ->
hand retarget -> safety) against the synthetic XR source and the dependency-free
sim robot, then reports per-stage timing and end-to-end motion-to-command
latency. No hardware or headset required, so this is the number you can quote
and reproduce anywhere.

    mimicxr-bench --ticks 2000 --hz 120

What it measures
----------------
* per-stage compute (filter / retarget / IK / hand / safety / send),
* total compute per tick,
* achieved control rate,
* p50 / p95 / p99 of total compute.

Note this is *compute* latency. End-to-end glass-to-motion latency on hardware
adds headset capture + WebRTC transport + actuator response, which the predictor
compensates for at runtime (see docs/LATENCY.md).
"""

from __future__ import annotations

import argparse

import numpy as np

from ..core.clock import now
from ..teleop.states import State
from .factory import build_default_session


def run_bench(ticks: int = 2000, hz: float = 120.0, warmup: int = 100) -> dict:
    session = build_default_session(robot="sim", hands="null", xr="synthetic",
                                    control_hz=hz, enable_prediction=True,
                                    upper_body_only=True)
    session.cfg.auto_calibrate = True

    # bring the session up without the rate-limited run loop so we measure
    # pure compute, ticking as fast as possible.
    session.robot.connect()
    for hand, _ in session.hands.values():
        hand.connect()
    session.xr.start()
    session.sm.to(State.HOMING)
    session._home_t0 = now()

    # wait for a first synthetic frame
    while session.xr.latest() is None:
        pass

    # force through HOMING -> READY quickly
    session.cfg.home_timeout_s = 0.0

    samples = {k: [] for k in
               ["filter", "retarget", "ik", "hand", "safety", "send", "total", "m2w"]}

    from ..core.clock import RateLimiter
    rl = RateLimiter(hz)
    last_seq = -1
    seen = 0
    t_deadline = now() + (ticks / hz) * 4.0 + 5.0  # generous wall-clock bound
    while len(samples["total"]) < ticks and now() < t_deadline:
        session._tick()
        rl.sleep()
        st = session.sm.state
        seq, _ = session.xr.poll()
        if st in (State.ACTIVE, State.ENGAGING) and seq != last_seq:
            last_seq = seq
            seen += 1
            if seen > warmup:
                lat = session.latency
                samples["filter"].append(lat.filter_ms)
                samples["retarget"].append(lat.retarget_ms)
                samples["ik"].append(lat.ik_ms)
                samples["hand"].append(lat.hand_ms)
                samples["safety"].append(lat.safety_ms)
                samples["send"].append(lat.send_ms)
                samples["total"].append(lat.total_compute_ms())
                samples["m2w"].append(lat.motion_to_wire_ms)

    session.shutdown()
    return {k: np.array(v) for k, v in samples.items()}


def _fmt(arr: np.ndarray) -> str:
    if arr.size == 0:
        return "    n/a"
    return (f"mean {arr.mean():6.3f}  p50 {np.percentile(arr,50):6.3f}  "
            f"p95 {np.percentile(arr,95):6.3f}  p99 {np.percentile(arr,99):6.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mimicxr-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticks", type=int, default=2000)
    ap.add_argument("--hz", type=float, default=120.0)
    ap.add_argument("--warmup", type=int, default=100)
    args = ap.parse_args(argv)

    s = run_bench(args.ticks, args.hz, args.warmup)
    print("\nMimicXR pipeline latency (ms), synthetic XR + sim robot")
    print("=" * 64)
    for stage in ["filter", "retarget", "ik", "hand", "safety", "send", "total"]:
        print(f"  {stage:9s} {_fmt(s[stage])}")
    print("-" * 64)
    tot = s["total"]
    if tot.size:
        print(f"  achievable control rate (1/total): {1000.0/tot.mean():7.0f} Hz")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
