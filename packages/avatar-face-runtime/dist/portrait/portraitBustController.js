import { AnimationClip, AnimationMixer, Color, LoopOnce, LoopRepeat, MathUtils, Vector3, } from 'three/webgpu';
import { createRimDepthTransmissionPass } from '@foundry-3d/webgpu-kit';
import { ARKIT_INDEX, ARKIT_NAMES, clamp01 } from '../arkitNames.js';
import { copyAudioFaceFrame, createEmptyAudioFaceFrame } from '../audioFaceDsp.js';
import { TutorFaceDriver } from '../tutorFaceDriver.js';
export const DEFAULT_PORTRAIT_ACTIVITY_CLIPS = Object.freeze({
    listen: 'listen_think',
    ask: 'talk_ask',
    pointAt: 'explain',
    arcInToFace: 'explain',
    explain: 'explain',
    talk: 'talk',
    talk_ask: 'talk_ask',
    listen_think: 'listen_think',
});
export const DEFAULT_PORTRAIT_GESTURE_CLIPS = Object.freeze({
    point: 'explain',
    look_around: 'listen_think',
});
/**
 * Mix authored upper-body study loops under `TutorFaceDriver`.
 * One-shot gesture clips retain their head and neck tracks so nods and shakes
 * layer cleanly over procedural gaze.
 */
export class PortraitStudyMotion {
    head;
    neck;
    mixer;
    actions = new Map();
    idle;
    headMotion;
    neckMotion;
    real;
    activityClips;
    gestureClips;
    gesture;
    base = 'idle';
    speechHold = 0;
    constructor(gltf, head, neck, options = false) {
        this.head = head;
        this.neck = neck;
        const resolved = typeof options === 'boolean' ? { realistic: options } : options;
        this.real = Boolean(resolved.realistic);
        this.activityClips = resolved.activityClips ?? DEFAULT_PORTRAIT_ACTIVITY_CLIPS;
        this.gestureClips = resolved.gestureClips ?? DEFAULT_PORTRAIT_GESTURE_CLIPS;
        this.mixer = new AnimationMixer(gltf.scene);
        this.headMotion = head.quaternion.clone();
        this.neckMotion = neck.quaternion.clone();
        const loops = new Set(['idle', ...Object.values(this.activityClips)]);
        for (const clip of gltf.animations ?? []) {
            const tracks = clip.tracks.filter(track => !/^(leftEye|rightEye)\./.test(track.name)
                && !(loops.has(clip.name) && /^(head|neck)\./.test(track.name)));
            const filtered = new AnimationClip(clip.name, clip.duration, tracks);
            this.actions.set(clip.name, this.mixer.clipAction(filtered).setEffectiveWeight(0));
        }
        this.idle = this.actions.get('idle')?.setEffectiveWeight(1).play();
    }
    get current() {
        return this.gesture?.getClip().name ?? this.base;
    }
    play(id) {
        const action = this.actions.get(this.gestureClips[id] ?? id);
        if (!action || action === this.idle)
            return;
        this.gesture = action;
        action.reset().setLoop(LoopOnce, 1);
        action.clampWhenFinished = true;
    }
    step(dt, activity, speaking, reduced) {
        // Restore the mixer's own output before play() captures a binding's rest pose.
        // A gesture started mid-glance must never bake that glance into the next one.
        this.head.quaternion.copy(this.headMotion);
        this.neck.quaternion.copy(this.neckMotion);
        this.speechHold = speaking ? 0.35 : Math.max(0, this.speechHold - dt);
        this.base = this.activityClips[activity] ?? (this.speechHold > 0 ? 'talk' : 'idle');
        if (this.gesture && this.gesture.time >= this.gesture.getClip().duration - 0.18) {
            this.gesture = undefined;
        }
        const target = this.gesture ?? this.actions.get(this.base);
        // Crossfade from the actual in-flight weights, including interrupted gestures.
        const blend = 1 - Math.exp(-12 * dt);
        let total = 0;
        for (const action of this.actions.values()) {
            if (action === this.idle)
                continue;
            const desired = action === target ? (this.gesture ? 1 : this.real ? 0.36 : 0.62) : 0;
            if (!desired && !action.isScheduled())
                continue;
            if (desired && action !== this.gesture && action.loop !== LoopRepeat) {
                action.reset().setLoop(LoopRepeat, Infinity);
                action.clampWhenFinished = false;
            }
            const weight = MathUtils.lerp(action.weight, desired, blend);
            if (!desired && weight < 0.001) {
                action.stop().setEffectiveWeight(0);
                continue;
            }
            action.setEffectiveWeight(weight).play();
            total += weight;
        }
        if (this.idle) {
            this.idle.setEffectiveWeight(Math.max(0, 1 - total));
            this.idle.paused = reduced;
        }
        this.mixer.update(dt);
        this.headMotion.copy(this.head.quaternion);
        this.neckMotion.copy(this.neck.quaternion);
    }
    layerGesture() {
        this.head.quaternion.premultiply(this.headMotion);
        this.neck.quaternion.premultiply(this.neckMotion);
    }
    dispose() {
        this.mixer.stopAllAction();
        this.mixer.uncacheRoot(this.mixer.getRoot());
    }
}
/**
 * Shared lam-int8 calibration for stylized busts (Neko Scholar and Stylized Explorer).
 * Realistic portraits perform their own calibration via TutorFaceDriver's speechProfile.
 */
export function calibrateStylizedSpeech(out, frame, supportsCatExtras) {
    const w = copyAudioFaceFrame(out, frame).weights;
    const i = ARKIT_INDEX;
    w[i.jawOpen] = clamp01((w[i.jawOpen] - 0.018) * (supportsCatExtras ? 2.08 : 2.40));
    w[i.mouthPucker] = clamp01((w[i.mouthPucker] - 0.008) * (supportsCatExtras ? 1.28 : 1.68));
    w[i.mouthFunnel] = clamp01(w[i.mouthFunnel] * (supportsCatExtras ? 2.1 : 2.35));
    w[i.mouthClose] = clamp01((w[i.mouthClose] - 0.008) * (supportsCatExtras ? 1.65 : 1.55));
    w[i.mouthShrugUpper] = clamp01((w[i.mouthShrugUpper] - 0.055) * (supportsCatExtras ? 0.60 : 0.78));
    for (const index of [i.mouthLowerDownLeft, i.mouthLowerDownRight]) {
        w[index] = clamp01((w[index] - 0.032) * (supportsCatExtras ? 0.32 : 0.45));
    }
    for (const index of [i.mouthUpperUpLeft, i.mouthUpperUpRight]) {
        w[index] = clamp01((w[index] - 0.027) * (supportsCatExtras ? 0.65 : 0.82));
    }
    return out;
}
/**
 * Reusable portrait bust runtime combining `PortraitBustBinding`, `TutorFaceDriver`,
 * `PortraitStudyMotion`, resting stylized lip seal, optional `RimDepthTransmissionPass`,
 * and per-frame dynamic face stepping with zero DOM or app-bridge coupling.
 */
export class PortraitBustController {
    manifest;
    binding;
    driver;
    motion;
    root;
    real;
    speechProfile;
    face;
    rest;
    calibrated = createEmptyAudioFaceFrame();
    pose;
    rimPass;
    rimView = {
        center: new Vector3(),
        rimLightPos: new Vector3(),
        rimLightColor: new Color(),
    };
    constructor(gltf, manifest, binding, options = {}) {
        this.manifest = manifest;
        this.binding = binding;
        this.root = binding.root;
        this.real = manifest.style === 'realistic';
        this.speechProfile = options.speechProfile ?? (this.real ? 'realistic-female-v1/lam-int8' : undefined);
        const { head, neck } = binding.solver.humanoidBones;
        if (!head || !neck)
            throw new Error('Missing tutor head/neck humanoid bones.');
        const cat = Boolean(manifest.framing.supportsCatExtras);
        this.driver = new TutorFaceDriver({
            supportsCatExtras: cat,
            suppressWorldBeats: options.suppressWorldBeats ?? true,
            seed: options.seed ?? (cat ? 217 : 31),
            speechProfile: this.speechProfile,
        });
        this.driver.captureRestPose(binding.targets);
        this.face = binding.primaryFaceMesh;
        this.rest = Array.from(this.face.morphTargetInfluences ?? []);
        this.motion = new PortraitStudyMotion(gltf, head, neck, {
            realistic: this.real,
            activityClips: options.activityClips,
            gestureClips: options.gestureClips,
        });
    }
    update(input) {
        const { dt, time, rig, activity = 'idle', reducedMotion = false, stress = 0, speech: frame = null, bilabialContact, } = input;
        const cat = this.driver.supportsCatExtras;
        const speech = frame?.source === 'neural' && !this.real
            ? calibrateStylizedSpeech(this.calibrated, frame, cat)
            : frame;
        const compact = rig.camera.aspect > 1;
        const glance = !reducedMotion && activity === 'listen' ? 1 : 0;
        const pose = this.pose = this.driver.update({
            dt,
            timeSec: time,
            speech,
            activity,
            stress,
            reducedMotion,
            bilabialContact,
            gazeX: rig.orbit.yaw * 0.8 + (compact ? 0 : 0.12 * glance),
            gazeY: rig.orbit.pitch * 0.9 - (compact ? 0.13 * glance : 0),
        });
        const speaking = pose.speechSource !== 'none';
        this.motion.step(dt, activity, speaking, reducedMotion);
        this.driver.applyToRig(this.binding.targets);
        if (!this.real && this.face.morphTargetInfluences) {
            const w = this.face.morphTargetInfluences;
            const debug = this.driver.getDebugOverride();
            // Preserve the baked 0.20 Neko seal (0.32 on Explorer) only in silence.
            if (!speaking && debug?.mouthClose === undefined && !debug?.jawOpen) {
                const restClose = this.rest[ARKIT_INDEX.mouthClose];
                if (restClose !== undefined)
                    w[ARKIT_INDEX.mouthClose] = restClose;
            }
            if (!cat) {
                for (let i = 0; i < this.rest.length; i++) {
                    const name = ARKIT_NAMES[i];
                    const restWeight = this.rest[i];
                    if (!name || !restWeight || name === 'mouthClose' || debug?.[name] !== undefined)
                        continue;
                    const amount = restWeight * (name.startsWith('mouthSmile') ? 0.65 : 0.85);
                    w[i] = amount + (1 - amount) * (w[i] ?? 0);
                }
            }
        }
        this.motion.layerGesture();
        // Finish the spring pose before either depth or beauty can visit the
        // skeleton. r187 snapshots the last draw's boneMatrices on first use.
        this.binding.solver.step(dt);
        this.binding.updateDynamicFace();
        return pose;
    }
    updateRimView({ rimLight }) {
        const view = this.rimView;
        rimLight.target.getWorldPosition(view.center);
        rimLight.getWorldPosition(view.rimLightPos);
        view.rimLightColor.copy(rimLight.color).multiplyScalar(rimLight.intensity);
        return view;
    }
    applyQuality(settings, rig) {
        this.binding.setHairAlphaMode(settings.alphaMode, settings.alphaToCoverage);
        this.binding.setMicroStrandTier(settings.microStrandTier);
        this.binding.setMicroPoreEnabled(settings.realisticUltra);
        this.setRimEnabled(settings.realisticUltra, rig);
    }
    setRimEnabled(enabled, rig) {
        if (!enabled || !this.real) {
            this.disposeRim();
        }
        else if (!this.rimPass) {
            this.rimPass = createRimDepthTransmissionPass({
                ...this.updateRimView(rig),
                tier: 'ultra',
                radius: 0.17,
                // Blended hair casters have a deterministic shadow mask. Wet eyes
                // and camera-facing micro-strands cannot provide entry depths.
                filter: mesh => !Array.isArray(mesh.material) && (!mesh.material.transparent || mesh.castShadow),
            });
            this.binding.setRimDepthTransmission(this.rimPass.getShaderUniforms());
        }
    }
    renderRim(renderer, rig) {
        if (!this.rimPass)
            return false;
        const rendered = this.rimPass.render(renderer, rig.scene, this.updateRimView(rig));
        this.binding.setRimDepthTransmission(this.rimPass.getShaderUniforms());
        return rendered;
    }
    disposeRim() {
        if (!this.rimPass)
            return;
        this.binding.setRimDepthTransmission(null);
        this.rimPass.dispose();
        this.rimPass = undefined;
    }
    dispose() {
        this.disposeRim();
        this.root.removeFromParent();
        this.motion.dispose();
        this.binding.dispose();
    }
}
