# Assets

Large binary assets are not committed (see .gitignore). This is where they go.

## Robot models (URDF)

Put your robot's URDF and meshes under `assets/robots/<robot>/`. For the Unitree
G1, the official description lives in Unitree's `unitree_ros` and
`xr_teleoperate` repositories. Point `PinocchioModel` at the URDF you place here
to replace the dependency free analytic kinematics with an exact model:

```
assets/robots/g1/g1_29dof.urdf
assets/robots/g1/meshes/...
```

## Whole body policies (ONNX)

Put trained whole body policies under `assets/policies/`:

```
assets/policies/g1_wbc.onnx
```

The observation and action layout the runtime expects is documented in
`docs/WHOLE_BODY.md`. Without a policy the stack runs in upper body mode.
