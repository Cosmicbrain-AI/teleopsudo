# Latency

Perceived teleoperation latency is the time from the operator moving to the
robot moving the same way. It is the sum of several pieces, and MimicXR attacks
each one.

## Where latency comes from

```
operator motion
  -> headset capture + pose estimation        (device, fixed)
  -> WebXR / WebRTC transport to the host      (network)
  -> filtering                                 (algorithmic, tunable)
  -> retargeting + IK                          (compute)
  -> command serialisation + DDS to actuators  (transport)
  -> actuator response                         (mechanical, fixed)
```

Two of these are fixed by hardware (capture and actuator response). The rest are
software, and they are where a stack wins or loses.

## What MimicXR does about each piece

### Filtering lag

A fixed window moving average, used by most teleop stacks, trades jitter for
constant lag: the more you smooth, the laggier it feels, always, even when the
operator is holding still or moving fast. MimicXR uses a One Euro filter, a
first order low pass whose cutoff rises with the signal's speed. When the
operator is still it smooths hard and kills jitter; when they move fast it
barely filters and adds almost no lag. This is the single largest perceived
latency win for the least engineering, and it has no window buffer to fill.

### Compute time and timing jitter

The reference stacks solve a full nonlinear IK problem (CasADi plus IPOPT) every
frame. That is accurate but slow, and its run time varies with iteration count,
which adds timing jitter to the control loop. MimicXR frames each tick as a
single convex QP that takes one warm started Gauss Newton step toward the
target. The previous joint configuration is an excellent initial guess because
the operator moves continuously, so one step per tick tracks to sub millimetre
at a fixed, small, predictable cost. Levenberg Marquardt damping keeps it robust
near singularities, and a nullspace posture task keeps the elbows natural.

### Transport stalls

The XR source runs on its own thread and publishes to a latest wins mailbox, so
a slow render or a dropped packet never stalls the control loop. The loop always
acts on the freshest available frame and never blocks waiting for one.

### Residual latency: predict through it

Whatever latency remains (capture, transport, compute, actuation) is measured at
run time as the motion to wire delay, smoothed, and used as a prediction
horizon. The SE3 predictor extrapolates the filtered pose forward by that
horizon using a clamped constant velocity model, so the robot tracks where the
hand is now rather than where it was. The extrapolation is bounded and blended
down under high acceleration, so prediction never overshoots into instability.

## Measuring it

`mimicxr-bench` runs the full retargeting pipeline against the synthetic XR
source and the dependency free sim robot, then reports per stage timing, total
compute per tick, and the percentiles. Because it needs no hardware, the numbers
are reproducible anywhere:

```bash
mimicxr-bench --ticks 2000 --hz 120
```

It reports **compute** latency. End to end glass to motion latency on hardware
adds the fixed device capture and actuator response plus the WebRTC and DDS
transport, which the predictor is there to mask.

## A note on the numbers you will see in sim

In the dependency free sim path, the IK stage dominates the compute budget
because the analytic fallback kinematic model computes its Jacobian by finite
differences in pure numpy. That is the price of having zero dependencies. On
real hardware you load the URDF through Pinocchio, whose analytic Jacobian is a
C++ core and roughly an order of magnitude faster, so the IK stage drops well
under a millisecond and the loop runs comfortably at 120 to 200 Hz. Swapping the
model changes nothing else in the stack.

## Tuning

See `configs/pipeline/default.yaml` for the balanced profile and
`configs/pipeline/low_latency.yaml` for an aggressive one. The levers that
matter most:

- `filter.min_cutoff` and `filter.beta`: lower cutoff is smoother at rest;
  higher beta is snappier in motion.
- `predictor.max_horizon_s`: how far ahead to extrapolate. Larger hides more
  transport latency but is more sensitive to tracking noise.
- `ik.damping` and `ik.gain`: lower damping is sharper but less robust near
  singularities; gain in (0, 1] damps the closed loop response.
- `control_hz`: higher closes the loop more often at a higher compute cost.
