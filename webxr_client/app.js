// MimicXR reference WebXR client.
//
// The smallest useful capture loop: start an immersive VR session with hand
// tracking, sample the head pose and each hand's 25 joint transforms every
// animation frame, and stream them to the server as JSON over a WebSocket.
//
// This is a reference. Vuer (the default WebXRSource backend) gives you a more
// complete experience including passthrough video. See README.md.

const WS_PORT = 8013; // your custom server's websocket port
const wsUrl = `wss://${location.hostname}:${WS_PORT}`;
document.getElementById("ep").textContent = wsUrl;

const statusEl = document.getElementById("status");
const enterBtn = document.getElementById("enter");

// WebXR hand joints, in the order the spec enumerates them (wrist first).
const JOINT_NAMES = [
  "wrist",
  "thumb-metacarpal", "thumb-phalanx-proximal", "thumb-phalanx-distal", "thumb-tip",
  "index-finger-metacarpal", "index-finger-phalanx-proximal", "index-finger-phalanx-intermediate", "index-finger-phalanx-distal", "index-finger-tip",
  "middle-finger-metacarpal", "middle-finger-phalanx-proximal", "middle-finger-phalanx-intermediate", "middle-finger-phalanx-distal", "middle-finger-tip",
  "ring-finger-metacarpal", "ring-finger-phalanx-proximal", "ring-finger-phalanx-intermediate", "ring-finger-phalanx-distal", "ring-finger-tip",
  "pinky-finger-metacarpal", "pinky-finger-phalanx-proximal", "pinky-finger-phalanx-intermediate", "pinky-finger-phalanx-distal", "pinky-finger-tip",
];

let ws = null;
let xrSession = null;
let refSpace = null;

function connectSocket() {
  ws = new WebSocket(wsUrl);
  ws.onopen = () => setStatus("Streaming to server.");
  ws.onclose = () => setStatus("Socket closed.");
  ws.onerror = () => setStatus("Socket error. Is the server running with TLS?");
}

function setStatus(msg) {
  statusEl.textContent = msg;
}

async function init() {
  if (!("xr" in navigator)) {
    setStatus("WebXR not available in this browser.");
    return;
  }
  const ok = await navigator.xr.isSessionSupported("immersive-vr");
  if (!ok) {
    setStatus("immersive-vr not supported on this device.");
    return;
  }
  enterBtn.disabled = false;
  setStatus("Ready. Press Enter VR.");
  enterBtn.addEventListener("click", enterVR);
}

async function enterVR() {
  connectSocket();
  xrSession = await navigator.xr.requestSession("immersive-vr", {
    requiredFeatures: ["local-floor"],
    optionalFeatures: ["hand-tracking"],
  });
  refSpace = await xrSession.requestReferenceSpace("local-floor");
  xrSession.addEventListener("end", () => setStatus("Session ended."));
  xrSession.requestAnimationFrame(onFrame);
  setStatus("In session. Move your hands.");
}

function poseMatrix(pose) {
  // XRRigidTransform.matrix is a 16 element column major Float32Array.
  return Array.from(pose.transform.matrix);
}

function sampleHand(frame, inputSource) {
  if (!inputSource.hand) return null;
  const joints = [];
  for (const name of JOINT_NAMES) {
    const space = inputSource.hand.get(name);
    if (!space) { joints.push(null); continue; }
    const pose = frame.getJointPose ? frame.getJointPose(space, refSpace) : null;
    joints.push(pose ? Array.from(pose.transform.matrix) : null);
  }
  return { joints };
}

function onFrame(t, frame) {
  xrSession.requestAnimationFrame(onFrame);
  if (!ws || ws.readyState !== WebSocket.OPEN) return;

  const viewerPose = frame.getViewerPose(refSpace);
  if (!viewerPose) return;
  const head = poseMatrix(viewerPose.views[0]);

  let leftHand = null;
  let rightHand = null;
  for (const src of xrSession.inputSources) {
    if (src.handedness === "left") leftHand = sampleHand(frame, src);
    else if (src.handedness === "right") rightHand = sampleHand(frame, src);
  }

  ws.send(JSON.stringify({
    t: t / 1000.0,
    head,
    leftHand,
    rightHand,
  }));
}

init();
