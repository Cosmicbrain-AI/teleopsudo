# Architecture

MimicXR is a staged, multi rate pipeline. Each stage is small, timestamped, and
talks to its neighbours through plain dataclasses, which is what lets the system
reason about latency and drop stale data deterministically.

## The data path

One control tick (default 120 Hz) flows like this:

```
XR source (own thread, ~90 Hz)
   -> Mailbox (latest wins, non blocking)
   -> One Euro filter        (head + both wrists)
   -> SE3 predictor          (extrapolate by measured latency)
   -> body retarget          (root, torso lean, squat, locomotion, wrists)
   -> arm IK                 (warm started QP -> arm joint angles)
   |  hand retarget          (analytic finger features -> normalised DoF)
   -> [optional] whole body policy (legs and torso balance from reference)
   -> assemble JointCommand
   -> safety clamps          (position, velocity, acceleration, NaN reject)
   -> robot.send()  +  hands.send()
   -> record per stage and motion to wire latency
```

## Why a mailbox, not a queue

A queue couples the producer and consumer rates: if the consumer is slower, the
queue grows and you end up acting on stale frames; if it is faster, it blocks.
The control loop must never act on stale data and must never block. So the XR
source writes into a single slot, latest wins mailbox. The control loop peeks
the freshest frame every tick without consuming it, and a sequence number tells
the loop whether the frame is new. Staleness is then a function of wall clock
age (the watchdog), not of whether a read happened to land between frames.

## Threading model

- The XR source owns one thread. It captures, packs an `XRFrame`, and publishes.
- The control loop is the single writer to the robot. It runs the filter,
  predictor, retargeting, IK, safety, and send inline. These are all either
  microsecond scale (filters, hand retarget, safety) or a single bounded QP
  step (IK), so they fit comfortably in a control period.
- The hand retarget and send run inline because they are microseconds. The code
  is structured so a blocking hand backend could be moved to its own thread
  without touching the rest of the loop.

If you split capture and control across two machines (a workstation plus the
robot's onboard computer), the `comms/zmq_bridge.py` module ships
`JointCommand`s over a conflated PUB/SUB socket so only the freshest command
survives the hop.

## State machine

The session enforces a small state machine so it never streams commands before
calibration or skips the ramp in that prevents a lurch when teleop engages:

```
IDLE -> HOMING -> READY -> CALIBRATING -> ENGAGING -> ACTIVE
ACTIVE <-> PAUSED
any -> ESTOP -> HOMING
any -> SHUTDOWN
```

- **HOMING** drives the robot to a known posture.
- **READY** holds at home and waits for calibration. With `auto_calibrate` it
  snapshots the operator reference automatically once a frame is available.
- **CALIBRATING** records the operator's neutral pose (arm span for scaling,
  heading for yaw alignment, wrist references).
- **ENGAGING** ramps a blend from the home posture to the live teleop target so
  the robot eases in rather than snapping.
- **ACTIVE** is full teleop.
- **ESTOP** drops to zero stiffness with damping, so the robot goes limp but
  controlled, and requires an explicit clear.

## Layering and brand agnosticism

Everything above the robot and hand interfaces is hardware neutral and speaks
only in joint names and the shared dataclasses. To add a humanoid you implement
`RobotInterface` and register it; to add a hand you implement `HandInterface`
and register it. The retargeting, IK, filtering, safety, and session code do not
change. See the extension guides for the step by step.

## Fallbacks

Every heavy dependency has a pure numpy fallback so the whole stack runs and is
testable without hardware:

- IK QP falls back from `qpsolvers` (OSQP) to a damped least squares closed form.
- The kinematic model falls back from Pinocchio (URDF) to an analytic serial
  chain model with a finite difference Jacobian.
- The robot falls back from the Unitree DDS backend to a zero dependency sim
  robot that tracks targets with a first order response.
- The XR source falls back from the WebXR server to a synthetic scripted source.

This is why `mimicxr-bench` and the test suite produce real numbers on any
laptop.
