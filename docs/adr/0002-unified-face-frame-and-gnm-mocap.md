# ADR 0002: `UnifiedFaceFrame` Bus and Local `google/gnm` Reference-Video Mocap

- **Status:** Accepted (2026-12-25)
- **Scope:** `foundry-3d` facial mocap SDKs and downstream WebGPU/Blender applications

## Context

Multiple facial input sources exist across studios and runtimes: MediaPipe webcam tracking, iPhone TrueDepth UDP (`21412`), server-streamed audio-to-face, WebAudio `AudioFaceDsp`, `google/gnm` reference-video facial mocap, and OpenXR headsets.

## Decision

1. **Canonical `UnifiedFaceFrame` (`contracts/unified-face-frame.schema.json`):**
   - Built on **OpenXR-63 Core (`0..62`)**, aligned with Meta `XR_FB_face_tracking2` and Google `XR_ANDROID_face_tracking`.
   - Adds **Unified Tongue** (5 directional scalars), **Decoupled Binocular Gaze** (left/right yaw & pitch radians), **Head Pose** (unit quaternion + translation meters), and **Stylized Extras** (`earTwitchLeft`, `earTwitchRight`, `earFlatten`, `tailWagLeft`, `tailWagRight`).
   - Projects losslessly to canonical **ARKit-52** (`contracts/arkit52.json`) in `< 0.005 ms/frame`.
2. **`google/gnm` Role (Offline Local Reference-Video Mocap):**
   - `python/avatar_mocap_py/gnm_provider.py` runs strictly on local GPU/CPU hardware.
   - Marked strictly `privacyZone: "local_only"`. Human reference video must never be uploaded to any remote server or cloud GPU.
3. **Future XR Readiness:**
   - Decoupling transport from face rigs via `UnifiedFaceFrame` lets OpenXR devices bind directly to the same rigs with zero shader or morph-target changes.
