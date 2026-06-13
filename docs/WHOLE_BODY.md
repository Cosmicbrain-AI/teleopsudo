# Whole body mode

Upper body mode (arms, hands, torso targets, locked legs) needs no learning and
runs out of the box. Full body mode (the robot bends, squats, and walks because
the operator does, while staying balanced) needs a control policy, because a
legged robot cannot be position controlled into a balanced gait by IK alone.

MimicXR does not train that policy. It defines the runtime contract a trained
policy plugs into, so you can bring your own. This matches the modern approach
used by whole body humanoid teleoperation work (for example OmniH2O, H2O, TWIST,
ExBody2, HOVER): train a reinforcement learning motion tracking policy in
simulation that tracks a retargeted human reference while maintaining balance,
then run it as the low level controller.

## Where the policy sits

In full body mode the session calls the policy every tick:

```
body retarget -> BodyTarget (root, torso_rpy, locomotion_cmd, wrist targets)
arm IK        -> arm joint angles
policy.act(BodyTarget, RobotState) -> full body joint targets
                (the arm joints are then overwritten by the IK solution, so the
                 policy owns legs and torso, the IK owns the arms)
```

The arms stay on the deterministic IK path for precision; the policy owns the
legs and waist for balance and locomotion. The split is deliberate: you get
crisp manipulation and a learned, robust lower body at the same time.

## Observation contract

`WholeBodyPolicy.build_obs` assembles the observation vector. You must make this
match your training environment exactly. The default layout is:

```
[ root_lin_cmd (2)     forward, lateral velocity command, normalised
  yaw_rate     (1)     yaw rate command, normalised
  torso_rpy    (3)     desired torso roll, pitch, yaw (rad)
  q            (nq)    measured joint positions
  dq           (nq)    measured joint velocities
  last_action  (nq)    previous policy action
  proj_gravity (3) ]   gravity in the base frame (orientation cue)
```

`proj_gravity` is the world down vector rotated into the robot base frame, which
gives the policy a compact, yaw invariant sense of how the torso is tilted. With
no floating base estimate it defaults to straight down.

The locomotion command and torso targets come straight from the body
retargeter, so the operator stepping out of a deadzone or leaning over becomes a
velocity and torso command the policy tracks.

## Action contract

The policy outputs an action per actuated joint. MimicXR interprets it as a
residual around a default posture:

```
joint_target = default_q + action_scale * action
```

Set `default_q` to the posture your policy was trained around and `action_scale`
to the same value used in training (0.25 is a common choice). History length is
configurable if your policy is recurrent over stacked actions.

## Loading a policy

```python
from mimicxr.policy.wbc_policy import WholeBodyPolicy, PolicyConfig

cfg = PolicyConfig(
    onnx_path="assets/policies/g1_wbc.onnx",
    obs_dim=...,          # must equal len(build_obs(...))
    act_dim=29,
    action_scale=0.25,
    default_q=...,        # training default posture
)
policy = WholeBodyPolicy(cfg, joint_names)
policy.load()
```

Pass the policy into the session (or set `--full-body` on the CLI once the
factory is pointed at your ONNX file). ONNX runs on CPU or CUDA through
onnxruntime. A TensorRT path is stubbed for the lowest inference latency on
Jetson class hardware; implement `_load_tensorrt` against your engine.

## Training, briefly

Training is out of scope for this repository, but the contract above is the
interface to aim at. The usual recipe:

1. Retarget a human motion dataset to the robot to get reference trajectories.
2. Train a policy in simulation (Isaac Gym, MuJoCo, or similar) to track the
   reference while staying balanced, with domain randomisation for sim to real.
3. Export to ONNX with the exact observation and action layout above.
4. Drop the ONNX file in and switch the session to full body mode.

Until then, upper body mode gives you arms, hands, and torso targets today.
