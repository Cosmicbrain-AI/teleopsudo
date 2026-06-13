# Adding a hand

Hands are brand agnostic through a normalised interchange format. The retargeter
turns the headset's hand skeleton into a vector of values in [0, 1], one per
actuated DoF, where 0 is fully open and 1 is fully closed or flexed. Each hand
backend maps that vector onto its own actuator ranges. To support a new hand you
write one backend class, register it, and provide a calibration map.

## 1. Implement the interface

Subclass `HandInterface` from `mimicxr.hands.base`:

```python
import numpy as np
from mimicxr.hands.base import HandInterface
from mimicxr.core.types import HandTarget, Handedness
from mimicxr.core.registry import register_hand

@register_hand("my_hand")
class MyHand(HandInterface):
    name = "my_hand"
    n_dof = 6
    dof_names = ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]

    def __init__(self, side: Handedness, network_interface=None, **kw):
        self.side = side

    def connect(self):    ...   # defer SDK imports here
    def disconnect(self): ...
    def send(self, target: HandTarget):
        dof = np.clip(target.dof, 0, 1)     # normalised [0,1]
        ...                                  # scale to your actuator units, send
    def read(self):
        ...                                  # return measured normalised dof, or None
```

Conventions:

- **Normalised [0, 1] in, your units out.** The whole stack speaks the
  interchange format; the backend is the only place that knows your ranges.
- **DoF order is yours,** but the calibration map (below) must produce DoFs in
  the same order your `send` expects.
- **Defer hardware imports** into `connect`.

## 2. Provide a calibration map

The analytic retargeter computes finger features from the 26 joint hand
skeleton:

- `thumb_curl`, `index_curl`, `middle_curl`, `ring_curl`, `pinky_curl`: per
  finger flexion in [0, 1].
- `thumb_opp`: thumb opposition in [0, 1].
- `spread`: index to pinky spread in [0, 1].

You map features to your DoFs with a list of `FingerMap` entries, one per DoF in
your hand's DoF order. Each is a linear calibration (`gain * feature + bias`,
clamped to `[lo, hi]`, optional `invert`); the first argument is the source
feature name:

```python
from mimicxr.retarget.hand_retarget import FingerMap, AnalyticHandRetargeter

# list order matches dof_names: thumb, thumb_aux, index, middle, ring, pinky
maps = [
    FingerMap("thumb_curl", gain=1.0),
    FingerMap("thumb_opp",  gain=1.0),
    FingerMap("index_curl", gain=1.0),
    FingerMap("middle_curl", gain=1.0),
    FingerMap("ring_curl",  gain=1.0),
    FingerMap("pinky_curl", gain=1.0),
]
retarget = AnalyticHandRetargeter(maps, smoothing=0.2)
```

Tune `gain` and `bias` so a fully closed human fist drives your hand fully
closed and an open hand drives it open. `smoothing` adds a light low pass on the
finger command. If you need higher fidelity than the analytic mapping, the
retargeter has an optimization hook you can extend, but the analytic path is
about five microseconds and is enough for most grasping.

## 3. Write a config

Copy one of `configs/hands/*.yaml` (BrainCo, Inspire, and Unitree Dex3 are
provided as examples spanning 6 and 7 DoF) and edit the DoF names, transport
topics, and the calibration maps.

## 4. Wire it into the factory

Add a branch in `_build_hands` in `app/factory.py` so
`build_default_session(hands="my_hand")` constructs your backend for both sides
paired with its retargeter.

## 5. Validate

Run the pipeline with the sim robot and your hand backend, and confirm the hand
receives normalised targets in range:

```bash
mimicxr-teleop --robot sim --hands my_hand --xr synthetic --auto-calibrate --duration 8
```

The `test_hands_receive_targets` test shows the expected shape and range.
