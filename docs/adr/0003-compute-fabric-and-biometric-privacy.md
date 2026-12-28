# ADR 0003: 3-Tier `ComputeFabric` Offload & Hard Biometric Privacy Guard

- **Status:** Accepted (2026-12-25)
- **Scope:** `foundry-3d` compute offload service and WebGPU avatar clients

## Context

Running large ONNX audio-to-face models in browser WASM imposes heavy downloads, heap spikes, and audio prebuffer latency, while local developer workloads (`google/gnm`, Blender Cycles baking, headless WebGPU QA) share limited unified memory.

## Decision

1. **Single `COMPUTE_ENDPOINT` Abstraction:**
   - `local_only`: Local daemon on `127.0.0.1:8790` with full privacy-local execution.
   - `vps_self_hosted`: Self-hosted CPU sidecar streaming quantized `Uint8Array[52]` (`1.56 to 3.12 KB/s`) audio-to-face frames via built-in `DeterministicAudioA2F` (or optional user-supplied ONNX weights on `CPUExecutionProvider`) and running CPU avatar finalize bakes.
   - `cloud_gpu`: Deferred opt-in burst tier for strictly non-biometric workloads (inactive by default).
2. **2-Lane 16 GB RAM Governor:**
   - **Lane 1 (Always-Warm SIMD CPU, `< 400 MiB`):** Audio-to-face streaming (`CPUExecutionProvider`, never CoreML EP), `toktx`/Meshopt, iPhone UDP `21412`.
   - **Lane 2 (Exclusive GPU/Blender Semaphore `= 1`):** `google/gnm`, Cycles GI baking, headless WebGPU QA.
3. **Hard Biometric Privacy Guard:**
   - `GET /v1/capabilities` exposes `privacyZone`.
   - Any request carrying `sensitivity: "biometric_private"` (face video, voice biometrics, true-depth captures) must return **HTTP 403** if `privacyZone !== "local_only"`.
