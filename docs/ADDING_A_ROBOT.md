# Adding a robot

MimicXR is brand agnostic above the robot interface. Everything (filtering,
retargeting, IK, safety, the session) speaks only in joint names and shared
dataclasses. To support a new humanoid you write one backend class and register
it. Nothing else changes.

## 1. Implement the interface

Subclass `RobotInterface` from `mimicxr.robots.base`. You must provide the
actuated joint table and three methods:

```python
import numpy as np
from mimicxr.robots.base import RobotInterface, RobotState
from mimicxr.core.types import JointCommand
from mimicxr.core.registry import register_robot

@register_robot("my_humanoid")
class MyHumanoid(RobotInterface):
    name = "my_humanoid"

    def __init__(self, network_interface=None, joint_names=None, **kw):
        self.joint_names = joint_names or [...]   # motor index = list position
        n = len(self.joint_names)
        self.q_lower = np.array([...])            # per joint, radians
        self.q_upper = np.array([...])
        self.default_kp = np.full(n, 40.0)
        self.default_kd = np.full(n, 1.0)

    def connect(self):    ...   # open your transport (defer SDK imports here)
    def disconnect(self): ...
    def read(self) -> RobotState:
        ...                     # return measured q, dq, and root pose if you have it
    def send(self, cmd: JointCommand):
        ...                     # map cmd by joint name onto your actuators
```

Key conventions:

- **Joint order is the motor index map.** Position i in `joint_names` is motor i.
  Get this right against your firmware before anything else.
- **`send` maps by name.** A `JointCommand` carries its own `names`; index into
  your table by name so you are robust to partial commands.
- **Units are radians and seconds.** Positions in radians, velocities in
  radians per second, gains in your controller's units.
- **Defer hardware imports** into `connect` so the module loads on a dev machine
  without your SDK.

## 2. Provide a kinematic model for the arms

The arm IK needs forward kinematics and a Jacobian. Two options:

- **Production:** use `PinocchioModel` with your URDF. Pass the actuated arm
  joints and the end effector frame names. Pinocchio gives an exact, fast
  analytic Jacobian.
- **Quick start:** use the analytic `SerialArmsModel` (see
  `retarget/kinematics.py` and the `g1_dual_arm_model` factory) by describing
  each arm as a chain of axes and link offsets. This needs no URDF and is good
  enough to validate the full pipeline.

## 3. Write a config

Copy `configs/robots/_template.yaml` to `configs/robots/my_humanoid.yaml` and
fill in the joint table, arm frames, gains, and geometry (arm length, shoulder
width, stand height). The geometry drives the human to robot scaling in the body
retargeter.

## 4. Wire it into the factory

Add a branch in `app/factory.py` (or call the pieces yourself) so
`build_default_session(robot="my_humanoid")` constructs your backend, an
`ArmRetargeter` over your model, a `BodyRetargeter` with your geometry, your
hands, and a `JointSafety` built from your limits.

## 5. Validate before hardware

Run the pipeline against your model with the sim robot first:

```bash
mimicxr-bench --ticks 1000
mimicxr-teleop --robot sim --xr synthetic --auto-calibrate --duration 8
```

Then bring up hardware on a stand, in upper body mode, with an emergency stop in
reach. Check joint directions and limits at low gains before trusting the loop.
