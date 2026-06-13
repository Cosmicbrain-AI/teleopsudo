# MimicXR

Low latency, full body VR teleoperation for humanoid robots.

MimicXR turns a VR headset (Meta Quest 3 and other WebXR devices) into a full
body controller for a humanoid. The operator's head, hands, fingers and body
motion are captured over WebXR, retargeted to the robot in real time, and
streamed to the actuators with predictive latency compensation. It targets the
Unitree G1 first and is brand agnostic for both the robot and the dexterous
hands.

The design goal is simple: be faster and more accurate than the existing open
teleoperation stacks, while staying readable and easy to extend to new
hardware.

## Why this exists

The reference stacks (Unitree `xr_teleoperate`, OpenTeleVision `TeleVision`)
are excellent, but they share two limits:

1. They retarget the arms and hands, and drive locomotion from a joystick. The
   robot does not bend, squat, or walk because the operator does.
2. They solve a full nonlinear IK problem every frame, which is accurate but
   slow and variable in timing, and they smooth with a fixed window moving
   average, which trades jitter for constant lag.

MimicXR addresses both. It provides a true full body control path (arms, hands,
torso lean, squat, and locomotion) and a retargeting pipeline engineered for
low, predictable latency.

## What makes it fast and accurate

- **One Euro adaptive filtering** instead of a moving average. It smooths hard
  when the operator is still and barely filters when they move, so it kills
  jitter without adding constant lag.
- **Predictive latency compensation.** The pipeline measures its own end to end
  latency and extrapolates the operator's motion forward by that amount, so the
  robot tracks where the hand is now, not where it was.
- **Warm started differential IK.** Each tick is a single convex QP that takes
  one Gauss Newton step from the previous solution. Because the operator moves
  continuously, the previous configuration is an excellent guess, so one step
  per tick tracks to sub millimetre at a fixed, tiny compute cost.
- **Decoupled multi rate pipeline.** The XR source runs on its own thread and
  publishes to a latest wins mailbox, so a slow render or a network hiccup never
  stalls the control loop. The loop always consumes the freshest target.
- **Analytic, brand agnostic hand retargeting.** Finger features (curl,
  opposition, spread) map to a normalised [0, 1] command per actuated DoF, so
  any hand backend (BrainCo, Inspire, Unitree Dex3) consumes the same
  interchange format.

## Two control modes

- **Upper body mode** drives the arms with IK and the fingers analytically,
  keeps the torso lean and squat targets live, and locks the legs. This matches
  the behaviour of the baseline stacks and runs without any trained policy.
- **Full body mode** adds a pluggable reinforcement learning whole body policy
  (loaded as ONNX or TensorRT) that produces balanced leg and torso motion from
  the retargeted reference. Training the policy is out of scope here; MimicXR
  provides the runtime contract (observation and action layout) the policy
  plugs into.

## Quick start

No robot and no headset required. The dependency free simulation path runs on
any machine with numpy:

```bash
pip install -e .
mimicxr-teleop --robot sim --xr synthetic --auto-calibrate --duration 8
```

Benchmark the pipeline latency:

```bash
mimicxr-bench --ticks 2000 --hz 120
```

From Python:

```python
from mimicxr import build_default_session

session = build_default_session(robot="sim")
session.cfg.auto_calibrate = True
session.run()
```

## Running on real hardware

Drive a Unitree G1 with BrainCo hands from a Quest 3 over WebXR:

```bash
mimicxr-teleop \
    --robot unitree_g1 --hands brainco_revo2 --xr webxr \
    --net eth0 --cert cert.pem --key key.pem --auto-calibrate
```

This needs the Unitree SDK, a TLS certificate for the WebXR page (the headset
requires https), and the robot reachable on the given network interface. See
`docs/` for the hardware bring up details.

## Repository layout

```
src/mimicxr/
  core/        types, clock, lock free mailboxes, quaternion math, registry
  xr/          XR sources: WebXR server and a synthetic source for tests
  filters/     One Euro filter and the SE3 motion predictor
  retarget/    differential IK solver, kinematics, arm/body/hand retargeting
  policy/      whole body RL policy runtime (ONNX/TensorRT)
  robots/      robot backends (Unitree G1, sim) behind one interface
  hands/       hand backends (BrainCo, null) behind one interface
  comms/       DDS init helper and a ZeroMQ bridge for split deployments
  safety/      joint limit clamps and the tracking watchdog
  teleop/      the session state machine and the control loop
  app/         CLI entrypoint, benchmark harness, session factory
configs/        YAML for robots, hands, pipeline tuning, retargeting
tests/          end to end and unit tests, no hardware needed
docs/           architecture, latency, whole body contract, extension guides
webxr_client/   minimal browser client served to the headset
```

## Documentation

- `docs/ARCHITECTURE.md`: how the stage pipeline and threading fit together.
- `docs/LATENCY.md`: where latency comes from and how each technique reduces it.
- `docs/WHOLE_BODY.md`: the policy observation and action contract.
- `docs/ADDING_A_ROBOT.md`: bring a new humanoid up in one backend file.
- `docs/ADDING_A_HAND.md`: bring a new dexterous hand up in one backend file.

## Status and safety

This is a research stack. The simulation path is fully exercised by the test
suite. The hardware backends follow the documented Unitree and BrainCo
protocols, but you must verify joint ordering, limits, and gains against your
own firmware before driving a real robot. Always test with the robot on a stand,
keep an emergency stop within reach, and start in upper body mode.

## License

Apache License 2.0. See `LICENSE`.
