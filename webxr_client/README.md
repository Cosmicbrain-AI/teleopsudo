# WebXR client

The shipped `WebXRSource` (in `src/mimicxr/xr/webxr_server.py`) uses
[Vuer](https://github.com/vuer-ai/vuer), which serves its own WebXR frontend and
streams head and hand tracking back over WebRTC. For the standard setup you do
not need anything in this folder: install the `xr` extra, generate certs with
`scripts/make_certs.sh`, run the teleop CLI with `--xr webxr`, and open the Vuer
URL on the headset.

This folder is a minimal, dependency free reference client for people who want
to run their own capture server instead of Vuer (for example to integrate with
an existing web app, or to capture extra trackers). It shows the smallest
WebXR session that reads the head pose and the 25 hand joints per hand and
streams them over a WebSocket as JSON.

The payload it sends matches what a custom server would convert into an
`XRFrame`:

```json
{
  "t": 1234.567,
  "head": [ /* 16 numbers, column major 4x4 */ ],
  "leftHand":  { "joints": [ [16 numbers], ... 25 entries ] },
  "rightHand": { "joints": [ [16 numbers], ... 25 entries ] }
}
```

Joint order follows the WebXR hand input spec (wrist first, then thumb to
pinky, four joints per finger plus tips). Transforms are in the XR reference
space; your server applies the same Y up to Z up basis change the bundled
`WebXRSource` does.

Files:

- `index.html`: enter VR button and status line.
- `app.js`: the WebXR session, hand joint sampling, and WebSocket streaming.

This is a reference, not a product. It has no video passthrough and no
reconnection logic. Use Vuer for the full experience.
