"""`mimicxr-teleop` command line entrypoint.

Examples
--------
Run the dependency-free simulation demo (no hardware, no headset):

    mimicxr-teleop --robot sim --xr synthetic --auto-calibrate --duration 8

Drive a real Unitree G1 with BrainCo hands from a Quest 3 over WebXR:

    mimicxr-teleop --robot unitree_g1 --hands brainco_revo2 --xr webxr \\
        --net eth0 --cert cert.pem --key key.pem

The session is a normal Python object; this CLI just parses flags, builds it via
the factory, installs a Ctrl-C handler, and calls `run()`.
"""

from __future__ import annotations

import argparse
import signal
import sys

from ..core.registry import available_hands, available_robots
from .factory import build_default_session


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mimicxr-teleop", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="sim", help="robot backend key (default: sim)")
    p.add_argument("--hands", default="null", help="hand backend key (default: null)")
    p.add_argument("--xr", default="synthetic", choices=["synthetic", "webxr"],
                   help="XR source (default: synthetic)")
    p.add_argument("--net", default=None, help="network interface for DDS (e.g. eth0)")
    p.add_argument("--cert", default="cert.pem", help="TLS cert for WebXR (https)")
    p.add_argument("--key", default="key.pem", help="TLS key for WebXR (https)")
    p.add_argument("--hz", type=float, default=120.0, help="control rate (default: 120)")
    p.add_argument("--no-prediction", action="store_true",
                   help="disable predictive latency compensation")
    p.add_argument("--full-body", action="store_true",
                   help="enable whole-body mode (requires a trained policy)")
    p.add_argument("--auto-calibrate", action="store_true",
                   help="snapshot reference pose automatically once homed")
    p.add_argument("--duration", type=float, default=0.0,
                   help="stop after N seconds (0 = run until Ctrl-C)")
    p.add_argument("--list-backends", action="store_true",
                   help="print registered robot/hand backends and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_backends:
        print("robots:", ", ".join(available_robots()))
        print("hands: ", ", ".join(available_hands()))
        return 0

    session = build_default_session(
        robot=args.robot,
        hands=args.hands,
        xr=args.xr,
        network_interface=args.net,
        control_hz=args.hz,
        enable_prediction=not args.no_prediction,
        upper_body_only=not args.full_body,
        cert_file=args.cert,
        key_file=args.key,
    )
    session.cfg.auto_calibrate = args.auto_calibrate

    signal.signal(signal.SIGINT, lambda *_: session.request_estop())

    if args.duration > 0:
        import threading

        from ..core.clock import now
        t_end = now() + args.duration
        threading.Thread(
            target=lambda: _stop_after(session, t_end), daemon=True
        ).start()

    print(f"[mimicxr] starting: robot={args.robot} hands={args.hands} "
          f"xr={args.xr} hz={args.hz} "
          f"mode={'full-body' if args.full_body else 'upper-body'}")
    session.run()
    print("[mimicxr] stopped.")
    return 0


def _stop_after(session, t_end: float) -> None:
    from ..core.clock import RateLimiter, now
    rl = RateLimiter(20.0)
    while now() < t_end:
        rl.sleep()
    session._running = False


if __name__ == "__main__":
    sys.exit(main())
