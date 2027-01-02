import { describe, expect, it } from 'vitest';
import { openxr63ToArkit52, OPENXR63_COUNT } from '@foundry-3d/avatar-mocap-sdk';
import {
  Bone, Float32BufferAttribute, Matrix4, PlaneGeometry, Skeleton, SkinnedMesh, Uint16BufferAttribute,
} from 'three/webgpu';
import {
  ARKIT_COUNT, ARKIT_NAMES, CANONICAL_TRAIT_IDS, PoseCorrectNormalsUpdater, bakeAvatar,
  beginGaitTransition, createGaitTransitionState, createGaitTransitionStepResult,
  parseTraitBasis, progressIntegral, serializeTraitBasis, stepGaitTransition, type AvatarTraitEntry,
} from '../index.ts';

function percentile(values: number[], fraction: number): number {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length * fraction)]!;
}

// Strict microbenchmark ceilings run serially via `pnpm test:perf` (FOUNDRY_STRICT_PERF=1);
// parallel multi-worker workspace test runs use contention-tolerant ceilings that still catch regressions.
const STRICT_PERF = process.env.FOUNDRY_STRICT_PERF === '1';

describe('Master Plan Section 3 hard CPU performance budgets', () => {
  it('runs openxr63ToArkit52 under 0.005 ms average over 5,000 iterations', () => {
    const openxr = new Float32Array(OPENXR63_COUNT);
    for (let i = 0; i < OPENXR63_COUNT; i++) openxr[i] = (i % 7) * 0.14;
    const out = new Float32Array(ARKIT_COUNT);

    // Warm up JIT before timing.
    for (let i = 0; i < 1000; i++) {
      openxr[i % OPENXR63_COUNT] = (i & 15) * 0.06;
      openxr63ToArkit52(openxr, 0.25, out);
    }

    const iterations = 5000;
    const start = performance.now();
    for (let i = 0; i < iterations; i++) {
      openxr[0] = (i & 31) * 0.03;
      openxr63ToArkit52(openxr, 0.25, out);
    }
    const avgMs = (performance.now() - start) / iterations;
    expect(out.length).toBe(ARKIT_COUNT);
    expect(avgMs).toBeLessThan(STRICT_PERF ? 0.005 : 0.05);
  });

  it('keeps PoseCorrectNormalsUpdater <= 0.5 ms changed and < 0.05 ms (0 ms) idle on a ~4,800-vert split Head', () => {
    // 70 * 69 = 4,830 vertices matching a realistic canonical quad split Head mesh.
    const geo = new PlaneGeometry(0.24, 0.26, 69, 68);
    geo.computeTangents();
    const vertexCount = geo.getAttribute('position').count;
    expect(vertexCount).toBe(4830);

    // Realistic sparse facial ARKit-52 morphs covering ~40% of the head (~1,900 facial vertices;
    // scalp/cranium/neck remain stationary just like canonical split-Head assets).
    const faceVertexBudget = 1900;
    geo.morphTargetsRelative = true;
    geo.morphAttributes.position = ARKIT_NAMES.map((name, m) => {
      const delta = new Float32BufferAttribute(vertexCount * 3, 3);
      delta.name = name;
      const sparseCount = 320;
      for (let j = 0; j < sparseCount; j++) {
        const v = (j * 5 + m * 173) % faceVertexBudget;
        delta.setXYZ(
          v,
          0.00012 * Math.cos((j + m) * 0.13),
          0.00018 * Math.sin(j * 0.07 + m),
          0.00024 * Math.sin((j + m) * 0.09),
        );
      }
      return delta;
    });

    const head = new SkinnedMesh(geo);
    const updater = new PoseCorrectNormalsUpdater(head);
    const poses = Array.from({ length: 128 }, (_, i) =>
      Array.from({ length: ARKIT_COUNT }, (_, m) => 0.4 + 0.45 * Math.sin(i * 0.15 + m * 0.7)),
    );

    const changedSamples: number[] = [];
    for (let i = -200; i < 400; i++) {
      head.morphTargetInfluences = poses[i & 127]!;
      const t0 = performance.now();
      const updated = updater.updateIfChanged();
      const elapsed = performance.now() - t0;
      if (i >= 0) {
        expect(updated).toBe(true);
        changedSamples.push(elapsed);
      }
    }

    const medianChangedMs = percentile(changedSamples, 0.5);
    expect(medianChangedMs).toBeLessThanOrEqual(STRICT_PERF ? 0.5 : 3.0);

    // Steady-state idle frames (unchanged morph influences): must short-circuit at ~0 ms.
    const idleIterations = 1000;
    const idleStart = performance.now();
    for (let i = 0; i < idleIterations; i++) {
      expect(updater.updateIfChanged()).toBe(false);
    }
    const avgIdleMs = (performance.now() - idleStart) / idleIterations;
    expect(updater.lastUpdateMs).toBe(0);
    expect(avgIdleMs).toBeLessThan(STRICT_PERF ? 0.05 : 0.25);

    updater.dispose();
    geo.dispose();
  });

  it('guarantees 0 active trait morph targets and 0 ms per-frame trait cost post-Commit', () => {
    const skeleton = new Skeleton([Object.assign(new Bone(), { name: 'hips' })]);
    const makeSkinned = (name: string, withArkit: boolean) => {
      const geo = new PlaneGeometry(0.4, 0.6, 8, 8);
      const count = geo.getAttribute('position').count;
      const skinWeight = new Float32BufferAttribute(count * 4, 4);
      for (let i = 0; i < count; i++) skinWeight.setX(i, 1);
      geo.setAttribute('skinIndex', new Uint16BufferAttribute(count * 4, 4));
      geo.setAttribute('skinWeight', skinWeight);
      if (withArkit) {
        geo.morphTargetsRelative = true;
        geo.morphAttributes.position = ARKIT_NAMES.map(m => Object.assign(new Float32BufferAttribute(count * 3, 3), { name: m }));
      }
      const mesh = new SkinnedMesh(geo);
      mesh.name = name;
      mesh.bind(skeleton, new Matrix4());
      return mesh;
    };

    const body = makeSkinned('Body', false);
    const head = makeSkinned('Head', true);
    const bodyCount = body.geometry.getAttribute('position').count;
    const headCount = head.geometry.getAttribute('position').count;

    const traits: AvatarTraitEntry[] = CANONICAL_TRAIT_IDS.map((name, i): AvatarTraitEntry => ({
      name,
      scope: i < 6 ? 'body' : 'face',
      meshes: i < 6
        ? { Body: { count: 4, scale: 0.02, indices: new Uint32Array([0, 1, 2, 3]), deltas: new Float32Array(12).fill(0.005) } }
        : { Head: { count: 4, scale: 0.01, indices: new Uint32Array([0, 1, 2, 3]), deltas: new Float32Array(12).fill(0.003) } },
      jointDeltas: {},
      socketDeltas: {},
    }));
    const basis = parseTraitBasis(serializeTraitBasis({
      version: 1,
      assetId: 'protagonist-human',
      tier: 'desktop',
      quantization: 'int16_scale',
      meshes: { Body: { vertexCount: bodyCount }, Head: { vertexCount: headCount } },
      traits,
    }));

    const baked = bakeAvatar({
      body,
      head,
      skeleton,
      traitBasis: basis,
      proportions: {
        muscle: 1.0, weight: 0.85, shoulderVolume: 0.8, hipVolume: -0.4, chestBuild: 0.6, agePosture: 0.3,
        jawWidth: 0.7, chinLength: -0.3, cheekFullness: 0.5, noseBridge: 0.4, noseWidth: -0.2,
        browHeight: 0.5, eyeTilt: -0.3, lipFullness: 0.6,
      },
    });

    expect(baked.traitBake?.postCommitTraitMorphCount).toBe(0);
    expect(Object.keys(baked.bodyWearables.geometry.morphAttributes)).toHaveLength(0);
    expect(baked.head.geometry.morphAttributes.position).toHaveLength(ARKIT_COUNT);
    expect(Object.keys(baked.head.morphTargetDictionary ?? {})).toHaveLength(ARKIT_COUNT);
    for (const traitId of CANONICAL_TRAIT_IDS) {
      expect(baked.head.morphTargetDictionary?.[traitId]).toBeUndefined();
    }

    baked.dispose();
    body.geometry.dispose();
    head.geometry.dispose();
  });

  it('keeps pure-TS staggered gait transition + progressIntegral strictly under 0.05 ms/frame', () => {
    const state = createGaitTransitionState();
    const out = createGaitTransitionStepResult();
    let phase = 0.08;

    // Warm up JIT.
    for (let i = 0; i < 2000; i++) {
      if (i % 40 === 0) beginGaitTransition(state, { target: i % 80 === 0 ? 'run' : 'walk', phase });
      stepGaitTransition(state, {
        dt: 1 / 60,
        speed: i % 80 < 40 ? 3.6 : 2.3,
        phase,
        walkStrideM: 1.525,
        runStrideM: 3.06,
      }, undefined, out);
      phase = out.nextPhase;
    }

    const iterations = 10000;
    const start = performance.now();
    let checksum = 0;
    for (let i = 0; i < iterations; i++) {
      if (i % 40 === 0) beginGaitTransition(state, { target: i % 80 === 0 ? 'run' : 'walk', phase });
      stepGaitTransition(state, {
        dt: 1 / 60,
        speed: i % 80 < 40 ? 3.6 : 2.3,
        phase,
        walkStrideM: 1.525,
        runStrideM: 3.06,
      }, undefined, out);
      phase = out.nextPhase;
      checksum += out.walkWeight + out.runWeight + progressIntegral((i & 63) / 64, 0.867, 0.6);
    }
    const avgMs = (performance.now() - start) / iterations;
    expect(Number.isFinite(checksum)).toBe(true);
    expect(avgMs).toBeLessThan(STRICT_PERF ? 0.05 : 0.25);
  });
});
