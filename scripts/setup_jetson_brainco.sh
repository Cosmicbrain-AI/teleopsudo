#!/usr/bin/env bash
# Bring up the BrainCo hand bridge on an onboard computer (for example a Jetson
# Orin NX, "PC2"). The BrainCo service is a serial to DDS bridge: it reads the
# hand over serial/USB and republishes on the DDS topics MimicXR drives
# (rt/brainco/<left|right>/<cmd|state>).
#
# This script is a guided checklist, not a turnkey installer, because the exact
# packages depend on your JetPack version and the BrainCo SDK you were shipped.
set -euo pipefail

echo "== MimicXR: BrainCo hand bridge setup =="

echo "[1/5] Checking serial device permissions"
if [ -e /dev/ttyUSB0 ]; then
  echo "  found /dev/ttyUSB0"
  sudo usermod -aG dialout "$USER" || true
  echo "  added $USER to dialout (re-login to take effect)"
else
  echo "  WARNING: /dev/ttyUSB0 not found. Plug in the hand and re-run."
fi

echo "[2/5] Installing CycloneDDS (used by unitree_sdk2_python and the bridge)"
echo "  Follow the Unitree SDK install if not present:"
echo "    https://github.com/unitreerobotics/unitree_sdk2_python"

echo "[3/5] Building the BrainCo serial2dds bridge"
echo "  Clone and build per the brainco_hand_service README:"
echo "    https://github.com/unitreerobotics/brainco_hand_service"

echo "[4/5] DDS topics expected by MimicXR:"
echo "    rt/brainco/left/cmd   rt/brainco/left/state"
echo "    rt/brainco/right/cmd  rt/brainco/right/state"
echo "  Position and speed are normalised [0,1]; recommended speed = 1.0."
echo "  Finger order: [thumb, thumb_aux, index, middle, ring, pinky]"

echo "[5/5] Smoke test from the retarget host:"
echo "    mimicxr-teleop --robot sim --hands brainco_revo2 --xr synthetic --auto-calibrate --duration 5"

echo "== Done. Start the bridge, then run MimicXR with --hands brainco_revo2. =="
