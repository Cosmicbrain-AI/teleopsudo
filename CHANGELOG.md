# Changelog

All notable changes to MimicXR are documented here. The format follows
Keep a Changelog, and the project aims to follow semantic versioning.

## [0.1.0] - 2026-06-13

Initial release.

### Added
- Staged, multi rate teleoperation pipeline: XR ingest, One Euro filtering,
  SE3 predictive latency compensation, body retargeting, warm started
  differential IK, analytic hand retargeting, safety, and robot/hand output.
- Two control modes: upper body (arms, hands, torso targets, locked legs, no
  policy required) and full body (pluggable ONNX/TensorRT whole body policy for
  balanced legs and torso).
- Robot backends behind one interface: Unitree G1 (29 DoF, CycloneDDS) and a
  dependency free sim robot. Hand backends: BrainCo Revo2 (6 DoF) and a null
  hand. Plugin registry so new robots and hands are one file each.
- XR sources: WebXR server (Vuer based) and a synthetic source for tests and
  benchmarks. A minimal reference WebXR browser client under webxr_client/.
- Pure numpy fallbacks throughout (IK QP, kinematics with finite difference
  Jacobian, sim robot, synthetic XR) so the full stack runs and is testable
  with no hardware and no headset.
- CLI (mimicxr-teleop), latency benchmark (mimicxr-bench), and a session
  factory. ZeroMQ command bridge for split host deployments.
- YAML configs for robots, hands, pipeline tuning, and retargeting.
- Test suite covering filters, mailboxes, IK convergence and limits, and the
  end to end pipeline. Documentation: architecture, latency, whole body
  contract, and guides for adding a robot or a hand.

### Notes
- The IK stage in the dependency free sim path is dominated by the numpy finite
  difference Jacobian. On hardware, loading the URDF through Pinocchio replaces
  it with an analytic Jacobian that is roughly an order of magnitude faster.
- Hardware backends follow the documented Unitree and BrainCo protocols. Verify
  joint ordering, limits, and gains against your own firmware before driving a
  real robot.
