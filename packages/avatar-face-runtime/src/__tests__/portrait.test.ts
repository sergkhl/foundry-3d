import { describe, expect, it, vi } from 'vitest';
import {
  AgXToneMapping, AnimationClip, BasicShadowMap, Bone, BufferAttribute, BufferGeometry, Color, CubeRenderTarget, CustomToneMapping, DirectionalLight, DoubleSide,
  DataUtils, EquirectangularReflectionMapping, Float32BufferAttribute, FrontSide, Group, HalfFloatType,
  Int16BufferAttribute, InterleavedBuffer, InterleavedBufferAttribute,
  LinearSRGBColorSpace, Mesh, MeshPhysicalNodeMaterial, MeshStandardMaterial, MeshStandardNodeMaterial,
  Matrix4, NoColorSpace, NodeFrame, PMREMGenerator, PerspectiveCamera, PlaneGeometry, Quaternion,
  QuaternionKeyframeTrack, RGBAFormat, RGFormat, RenderTarget, RepeatWrapping, SRGBColorSpace, Scene, ShadowNode,
  Skeleton, SkinnedMesh, Texture, Uint8BufferAttribute, UnsignedByteType, Vector2, Vector3, WGSLNodeBuilder, WebGPURenderer,
  type Camera,
} from 'three/webgpu';
import { lights, materialEnvRotation } from 'three/tsl';
import {
  ARKIT_COUNT, ARKIT_INDEX, ARKIT_NAMES, AvatarHairMaterial, AvatarMaterial,
  DEFAULT_MAX_ORBIT_PITCH_RAD, DEFAULT_MAX_ORBIT_YAW_RAD, DEFAULT_MICRO_STRAND_COLORS,
  DEFAULT_PORTRAIT_APPEARANCE, DEFAULT_PORTRAIT_EYE_PALETTE, DEFAULT_PORTRAIT_HEADROOM_RATIO,
  DEFAULT_PORTRAIT_STUDIO_FOV_DEG, DEFAULT_REALISTIC_SPEECH_THRESHOLDS, DEFAULT_STYLIZED_SPEECH_THRESHOLDS,
  PortraitBustBinding, PortraitBustController, PortraitGpuTimings,
  PortraitOrbit, PortraitStudioRig, PortraitStudyMotion, RealisticEyeMaterial, RealisticSkinMaterial,
  VrmCoreSolver, WARM_STUDIO_LIGHTING_PRESET, agxMediumHighContrastToneMapping, bindPortraitBust,
  calibrateSpeechFrame, computeStudioCameraFrame, configurePortraitRenderer,
  createEmptyAudioFaceFrame, createVisemeFrame,
  createPortraitHairMaterial, createPortraitStudioBackdrop, createPortraitUltraPass,
  extractPortraitAppearance, loadPortraitEmbeddedAssets, parsePortraitSpeechCalibration,
  portraitFrame, readPortraitBindingHints, resolvePortraitQualitySettings, resolveSpeechCalibration,
  type GpuTimerLike, type GpuTimerSample, type PortraitBindingHints, type PortraitFraming, type PortraitGltfSource,
} from '../index.ts';
import * as portraitEntry from '../portrait/index.ts';
import * as driverEntry from '../tutorFaceDriver.ts';
import * as recipeEntry from '../avatarRecipe.ts';
import * as speechEntry from '../speech.ts';

function portraitShader(
  renderer: WebGPURenderer, scene: Scene, camera: Camera, object: Mesh, light?: DirectionalLight,
) {
  const builder = new WGSLNodeBuilder(object, renderer) as WGSLNodeBuilder & {
    build(): void; fragmentShader: string; uniforms: { fragment: { node: unknown }[] };
    updateBeforeNodes: { renderTarget?: RenderTarget }[];
  };
  Object.assign(builder, { getUniformBufferLimit: () => 65536, scene, lightsNode: lights(light ? [light] : []), camera });
  builder.build();
  expect(builder.fragmentShader).not.toMatch(/NaN|Infinity|undefined/);
  return builder;
}

function makeLinearRgbaTexture(): Texture {
  const tex = new Texture();
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.colorSpace = LinearSRGBColorSpace;
  tex.premultiplyAlpha = false;
  return tex;
}

function makeAlbedoTexture(): Texture {
  const tex = new Texture();
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

function makeCanonicalArkitDictionary(): Record<string, number> {
  return Object.fromEntries(ARKIT_NAMES.map((name, i) => [name, i]));
}

function makeRigBones(): {
  root: Group;
  bones: Record<'hips' | 'neck' | 'head' | 'leftEye' | 'rightEye', Bone>;
  skeleton: Skeleton;
  nodes: Bone[];
  vrmExtension: Record<string, unknown>;
} {
  const root = new Group();
  const hips = new Bone();
  hips.name = 'hips';
  const neck = new Bone();
  neck.name = 'neck';
  const head = new Bone();
  head.name = 'head';
  const leftEye = new Bone();
  leftEye.name = 'leftEye';
  const rightEye = new Bone();
  rightEye.name = 'rightEye';
  hips.add(neck);
  neck.add(head);
  head.add(leftEye, rightEye);
  root.add(hips);
  const nodes = [hips, neck, head, leftEye, rightEye];
  const skeleton = new Skeleton(nodes);
  const vrmExtension = {
    VRMC_vrm: {
      specVersion: '1.0',
      humanoid: {
        humanBones: {
          hips: { node: 0 },
          neck: { node: 1 },
          head: { node: 2 },
          leftEye: { node: 3 },
          rightEye: { node: 4 },
        },
      },
    },
  };
  return { root, bones: { hips, neck, head, leftEye, rightEye }, skeleton, nodes, vrmExtension };
}

function makeSkinnedMesh(
  name: string,
  material: MeshStandardMaterial,
  skeleton: Skeleton,
  options: {
    arkit52?: boolean;
    extraMorphs?: readonly string[];
    proxyNormalAttr?: string;
    rgbaColor?: boolean;
  } = {},
): SkinnedMesh {
  const geo = new BufferGeometry();
  geo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  geo.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  geo.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
  if (options.proxyNormalAttr) {
    geo.setAttribute(options.proxyNormalAttr, new Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
  }
  if (options.rgbaColor) {
    geo.setAttribute('color', new Float32BufferAttribute([1, 1, 1, 0.8, 1, 1, 1, 0.5, 1, 1, 1, 0.2], 4));
  }
  const mesh = new SkinnedMesh(geo, material);
  mesh.name = name;
  mesh.bind(skeleton);
  if (options.arkit52) {
    mesh.morphTargetDictionary = makeCanonicalArkitDictionary();
    mesh.morphTargetInfluences = new Array<number>(ARKIT_COUNT).fill(0);
  } else if (options.extraMorphs) {
    mesh.morphTargetDictionary = Object.fromEntries(options.extraMorphs.map((k, i) => [k, i]));
    mesh.morphTargetInfluences = new Array<number>(options.extraMorphs.length).fill(0);
  }
  return mesh;
}

function makeRealisticHints(id = 'realistic-female'): PortraitBindingHints {
  return {
    id,
    skin: { material: 'Skin' },
    eyes: {
      interior: ['Eye_Interior_L', 'Eye_Interior_R'],
      cornea: ['Eye_Cornea_L', 'Eye_Cornea_R'],
      tearLine: 'Eye_TearLine',
      caruncle: 'Eye_Caruncle',
      lining: 'Eye_Conjunctiva',
      irisUvCenter: [0.5, 0.5],
      irisUvRadius: 0.19,
    },
    hair: {
      materials: ['HairScalp', 'HairCombed', 'HairFlyaways'],
      threeAttribute: '_proxy_normal',
      bindAs: 'proxyNormal',
      shadowCasters: ['HairCombed', 'HairFlyaways'],
    },
  };
}

function buildRealisticGltf(overrides: {
  id?: string;
  omitHints?: boolean;
  omitProxyNormal?: boolean;
  omitScalpRgba?: boolean;
  omitRightEye?: boolean;
  corruptArkit?: boolean;
} = {}): PortraitGltfSource {
  const { root, skeleton, nodes, vrmExtension } = makeRigBones();
  const hints = makeRealisticHints(overrides.id);

  const skinMat = new MeshStandardMaterial({
    name: 'Skin',
    color: new Color(0xffffff),
    roughness: 0.5,
    metalness: 0,
    map: makeAlbedoTexture(),
    normalMap: makeLinearRgbaTexture(),
    roughnessMap: makeLinearRgbaTexture(),
    aoMapIntensity: 0.8,
  });
  const headSkin = makeSkinnedMesh('Head_Skin', skinMat, skeleton, { arkit52: true });
  if (overrides.corruptArkit && headSkin.morphTargetDictionary) {
    delete headSkin.morphTargetDictionary.jawOpen;
  }
  const bodySkin = makeSkinnedMesh('Body_Skin', skinMat.clone(), skeleton);

  const eyeLMat = new MeshStandardMaterial({ name: 'Eye_Interior_L', roughness: 0.18, map: makeAlbedoTexture() });
  eyeLMat.userData = { gazeBone: 'leftEye' };
  const eyeL = makeSkinnedMesh('Eye_Interior_L', eyeLMat, skeleton, { arkit52: true });

  const eyeRMat = new MeshStandardMaterial({ name: 'Eye_Interior_R', roughness: 0.18, map: makeAlbedoTexture() });
  eyeRMat.userData = overrides.omitRightEye ? {} : { gazeBone: 'rightEye' };
  const eyeR = makeSkinnedMesh('Eye_Interior_R', eyeRMat, skeleton, { arkit52: true });

  const corneaLMat = new MeshStandardMaterial({ name: 'Eye_Cornea_L', opacity: 0.06, transparent: true, roughness: 0.02 });
  corneaLMat.userData = { ior: 1.376, clearcoat: 1, clearcoatRoughness: 0.015 };
  const corneaL = makeSkinnedMesh('Eye_Cornea_L', corneaLMat, skeleton);

  const tearMat = new MeshStandardMaterial({ name: 'Eye_TearLine', opacity: 0.15, transparent: true, roughness: 0.03 });
  tearMat.userData = { ior: 1.336, clearcoat: 1 };
  const tearLine = makeSkinnedMesh('Eye_TearLine', tearMat, skeleton);

  const caruncle = makeSkinnedMesh('Eye_Caruncle', new MeshStandardMaterial({
    name: 'Eye_Caruncle', color: new Color(0.455, 0.247, 0.232), roughness: 0.24,
  }), skeleton);
  const conjunctiva = makeSkinnedMesh('Eye_Conjunctiva', new MeshStandardMaterial({
    name: 'Eye_Conjunctiva', color: new Color(0.54, 0.515, 0.555), roughness: 0.45,
  }), skeleton);

  const hairScalpMat = new MeshStandardMaterial({
    name: 'HairScalp',
    map: makeAlbedoTexture(),
    normalMap: makeLinearRgbaTexture(),
    aoMap: makeLinearRgbaTexture(),
    alphaTest: 0.38,
    vertexColors: !overrides.omitScalpRgba,
    side: DoubleSide,
  });
  const hairScalp = makeSkinnedMesh('HairScalp', hairScalpMat, skeleton, {
    proxyNormalAttr: overrides.omitProxyNormal ? undefined : '_proxy_normal',
    rgbaColor: !overrides.omitScalpRgba,
  });

  const hairCombedMat = new MeshStandardMaterial({
    name: 'HairCombed',
    map: makeAlbedoTexture(),
    normalMap: makeLinearRgbaTexture(),
    aoMap: makeLinearRgbaTexture(),
    alphaTest: 0.25,
    side: DoubleSide,
  });
  const hairCombed = makeSkinnedMesh('HairCombed', hairCombedMat, skeleton, {
    proxyNormalAttr: '_proxy_normal',
  });

  const hairFlyawaysMat = new MeshStandardMaterial({
    name: 'HairFlyaways',
    map: makeAlbedoTexture(),
    normalMap: makeLinearRgbaTexture(),
    aoMap: makeLinearRgbaTexture(),
    alphaTest: 0.25,
    side: DoubleSide,
  });
  const hairFlyaways = makeSkinnedMesh('HairFlyaways', hairFlyawaysMat, skeleton, {
    proxyNormalAttr: '_proxy_normal',
  });

  const eyelashMat = new MeshStandardMaterial({ name: 'Eyelash_Upper_L', transparent: true, side: DoubleSide });
  const eyelash = makeSkinnedMesh('Eyelash_Upper_L', eyelashMat, skeleton, { arkit52: true });
  const eyebrow = makeSkinnedMesh('Eyebrow_L', new MeshStandardMaterial({ name: 'Eyebrow_L', transparent: true }), skeleton);

  root.add(headSkin, bodySkin, eyeL, eyeR, corneaL, tearLine, caruncle, conjunctiva, hairScalp, hairCombed, hairFlyaways, eyelash, eyebrow);

  return {
    scene: root,
    nodes,
    userData: { gltfExtensions: vrmExtension },
    parser: {
      json: {
        scenes: overrides.omitHints ? [{}] : [{ extras: { foundryTutorBust: hints } }],
        extensions: vrmExtension,
      },
    },
  };
}

describe('subpath and barrel exports', () => {
  it('exposes clean root, recipe, portrait and driver entrypoints', () => {
    expect(portraitEntry.PortraitStudioRig).toBe(PortraitStudioRig);
    expect(portraitEntry.WARM_STUDIO_LIGHTING_PRESET).toBe(WARM_STUDIO_LIGHTING_PRESET);
    expect(portraitEntry.configurePortraitRenderer).toBe(configurePortraitRenderer);
    expect(portraitEntry.createPortraitStudioBackdrop).toBe(createPortraitStudioBackdrop);
    expect(portraitEntry.PortraitBustBinding).toBe(PortraitBustBinding);
    expect(portraitEntry.PortraitBustController).toBe(PortraitBustController);
    expect(portraitEntry.PortraitStudyMotion).toBe(PortraitStudyMotion);
    expect(portraitEntry.PortraitGpuTimings).toBe(PortraitGpuTimings);
    expect(portraitEntry.createPortraitUltraPass).toBe(createPortraitUltraPass);
    expect(portraitEntry.resolvePortraitQualitySettings).toBe(resolvePortraitQualitySettings);
    expect(portraitEntry.DEFAULT_PORTRAIT_HEADROOM_RATIO).toBe(DEFAULT_PORTRAIT_HEADROOM_RATIO);
    expect(portraitEntry.DEFAULT_MICRO_STRAND_COLORS).toBe(DEFAULT_MICRO_STRAND_COLORS);
    expect(portraitEntry.DEFAULT_PORTRAIT_APPEARANCE).toBe(DEFAULT_PORTRAIT_APPEARANCE);
    expect(portraitEntry.DEFAULT_PORTRAIT_EYE_PALETTE).toBe(DEFAULT_PORTRAIT_EYE_PALETTE);
    expect(portraitEntry.extractPortraitAppearance).toBe(extractPortraitAppearance);
    expect(portraitEntry.parsePortraitSpeechCalibration).toBe(parsePortraitSpeechCalibration);
    expect(portraitEntry.resolveSpeechCalibration).toBe(resolveSpeechCalibration);
    expect(speechEntry.DEFAULT_REALISTIC_SPEECH_THRESHOLDS).toBe(DEFAULT_REALISTIC_SPEECH_THRESHOLDS);
    expect(speechEntry.DEFAULT_STYLIZED_SPEECH_THRESHOLDS).toBe(DEFAULT_STYLIZED_SPEECH_THRESHOLDS);
    expect(speechEntry.parsePortraitSpeechCalibration).toBe(parsePortraitSpeechCalibration);
    expect(speechEntry.resolveSpeechCalibration).toBe(resolveSpeechCalibration);
    expect(portraitEntry.bindPortraitBust).toBe(bindPortraitBust);
    expect(portraitEntry.loadPortraitEmbeddedAssets).toBe(loadPortraitEmbeddedAssets);
    expect(portraitEntry.portraitFrame).toBe(portraitFrame);
    expect(portraitEntry.computeStudioCameraFrame).toBe(computeStudioCameraFrame);
    expect(portraitEntry.PortraitOrbit).toBe(PortraitOrbit);
    expect(typeof driverEntry.TutorFaceDriver).toBe('function');
    expect(typeof driverEntry.AudioFaceDsp).toBe('function');
    expect(driverEntry.ARKIT_NAMES).toBe(ARKIT_NAMES);
    expect(typeof recipeEntry.parseAvatarRecipe).toBe('function');
    expect(typeof recipeEntry.parseAvatarRecipeOrDefault).toBe('function');
    expect(recipeEntry.CANONICAL_AVATAR_ARCHETYPE).toBe('hero_tripo_p2');
    expect(RealisticSkinMaterial).toBeDefined();
    expect(RealisticEyeMaterial).toBeDefined();
    expect(AvatarHairMaterial).toBeDefined();
    expect(VrmCoreSolver).toBeDefined();
  });

  it('computes consistent Avatar Studio full, torso and face camera framing across desktop and narrow stages', () => {
    const base = {
      referenceHeightM: 1.74,
      headWorldY: 1.52,
      chestWorldY: 1.25,
      stageWidth: 760,
      stageHeight: 820,
      canvasWidth: 1280,
      canvasHeight: 820,
    };
    const full = computeStudioCameraFrame({ ...base, zone: 'full' });
    const torso = computeStudioCameraFrame({ ...base, zone: 'torso' });
    const face = computeStudioCameraFrame({ ...base, zone: 'face' });

    expect(full.fov).toBe(38);
    expect(torso.fov).toBe(32);
    expect(face.fov).toBe(26);
    expect(full.targetY).toBeLessThan(torso.targetY);
    expect(torso.targetY).toBeLessThan(face.targetY);
    expect(face.distance).toBeLessThan(torso.distance);
    expect(torso.distance).toBeLessThan(full.distance);

    // Narrow stage pulls back so shoulders/hair stay inside the horizontal bounds.
    const narrowTorso = computeStudioCameraFrame({ ...base, zone: 'torso', stageWidth: 320, stageHeight: 820 });
    expect(narrowTorso.distance).toBeGreaterThan(torso.distance);

    // Partial-height stage (e.g. controls docked at bottom) pulls back cleanly to fit inside stageHeight.
    const splitFull = computeStudioCameraFrame({ ...base, zone: 'full', stageHeight: 410, canvasHeight: 820 });
    expect(splitFull.distance).toBeGreaterThan(full.distance * 1.5);

    // Desktop Full stays locked across 1.45 m..2.00 m (~3.45..3.60 m, targetY ~ 1.04 m),
    // and smoothly expands for max combined proportions (~2.35 m) so crown and boots never clip.
    const desktopFullDefault = computeStudioCameraFrame({
      zone: 'full', referenceHeightM: 1.74, headWorldY: 1.56, chestWorldY: 1.24, subjectTopY: 1.78,
      stageWidth: 840, stageHeight: 720, canvasWidth: 1280, canvasHeight: 720,
    });
    const desktopFullTall = computeStudioCameraFrame({
      zone: 'full', referenceHeightM: 1.74, headWorldY: 1.79, chestWorldY: 1.43, subjectTopY: 2.05,
      stageWidth: 840, stageHeight: 720, canvasWidth: 1280, canvasHeight: 720,
    });
    const desktopFullExtreme = computeStudioCameraFrame({
      zone: 'full', referenceHeightM: 1.74, headWorldY: 2.02, chestWorldY: 1.62, subjectTopY: 2.35,
      stageWidth: 840, stageHeight: 720, canvasWidth: 1280, canvasHeight: 720,
    });
    expect(desktopFullDefault.targetY).toBeCloseTo(1.04, 2);
    expect(desktopFullDefault.distance).toBeGreaterThanOrEqual(3.45);
    expect(desktopFullDefault.distance).toBeLessThanOrEqual(3.60);
    expect(desktopFullTall.distance).toBeCloseTo(desktopFullDefault.distance, 6);
    expect(desktopFullTall.targetY).toBeCloseTo(desktopFullDefault.targetY, 6);
    expect(desktopFullExtreme.distance).toBeGreaterThan(desktopFullTall.distance);
    const extremeVisH = 2 * desktopFullExtreme.distance * Math.tan((desktopFullExtreme.fov * Math.PI) / 360);
    expect(desktopFullExtreme.targetY - extremeVisH * 0.5).toBeLessThan(-0.08);
    expect(desktopFullExtreme.targetY + extremeVisH * 0.5).toBeGreaterThan(2.35 + 0.08);

    // Desktop Torso frames cuffs/hands through collar cleanly (~1.92..2.06 m, targetY ~ 1.24 m).
    const desktopTorso = computeStudioCameraFrame({
      zone: 'torso', referenceHeightM: 1.74, headWorldY: 1.56, chestWorldY: 1.24, subjectTopY: 1.78,
      stageWidth: 840, stageHeight: 720, canvasWidth: 1280, canvasHeight: 720,
    });
    expect(desktopTorso.targetY).toBeGreaterThanOrEqual(1.20);
    expect(desktopTorso.targetY).toBeLessThanOrEqual(1.27);
    expect(desktopTorso.distance).toBeGreaterThanOrEqual(1.90);
    expect(desktopTorso.distance).toBeLessThanOrEqual(2.08);
  });
});

describe('portraitStudioRig', () => {
  const realisticFraming: PortraitFraming = {
    eyeHeightM: 1.585,
    bustCenterY: 1.494,
    defaultCameraDistM: 0.916,
    cameraFovDeg: 29.5,
    supportsCatExtras: false,
  };
  const nekoFraming: PortraitFraming = {
    eyeHeightM: 1.55,
    bustCenterY: 1.44,
    defaultCameraDistM: 0.88,
    cameraFovDeg: 28,
    supportsCatExtras: true,
  };

  it('computes consistent responsive framing across desktop, mobile and safeTop insets', () => {
    const desktop = portraitFrame(realisticFraming, 486, 720, 0);
    const mobile = portraitFrame(realisticFraming, 390, 287, 47);
    const neko = portraitFrame(nekoFraming, 390, 287, 0);
    expect(desktop.aspect).toBeCloseTo(486 / 720);
    expect(desktop.fov).toBe(29.5);
    expect(2 * desktop.distance * Math.tan((desktop.fov * Math.PI) / 360)).toBeCloseTo(desktop.heightM);
    expect(2 * mobile.distance * Math.tan((mobile.fov * Math.PI) / 360)).toBeCloseTo(mobile.heightM);
    expect(mobile.distance).toBeGreaterThan(desktop.distance * 0.5);
    expect(mobile.focusY).toBeGreaterThan(desktop.focusY);
    expect(neko.aspect * neko.heightM).toBeGreaterThan(0.28);

    // Narrowing to a true portrait FOV override preserves vertical span, focusY, and headroom.
    const tele = portraitFrame(realisticFraming, 486, 720, 0, DEFAULT_PORTRAIT_HEADROOM_RATIO, DEFAULT_PORTRAIT_STUDIO_FOV_DEG);
    expect(tele.fov).toBe(18);
    expect(tele.heightM).toBeCloseTo(desktop.heightM);
    expect(tele.focusY).toBeCloseTo(desktop.focusY);
    expect(tele.distance).toBeGreaterThan(desktop.distance);
    expect(2 * tele.distance * Math.tan((tele.fov * Math.PI) / 360)).toBeCloseTo(tele.heightM);
  });

  it('frames all three tutor busts tightly at topInsetPx = 0 while keeping torso cut edges below frame', () => {
    const busts: readonly { name: string; minY: number; crownY: number; framing: PortraitFraming }[] = [
      {
        name: 'realistic-female',
        minY: 1.215,
        crownY: 1.720,
        framing: { ...realisticFraming, crownHeightM: 1.720 },
      },
      {
        name: 'stylized-human-bust',
        minY: 1.132,
        crownY: 1.765,
        framing: {
          eyeHeightM: 1.61578,
          bustCenterY: 1.56891,
          crownHeightM: 1.765,
          defaultCameraDistM: 1.18128,
          cameraFovDeg: 22,
          supportsCatExtras: false,
        },
      },
      {
        name: 'neko-scholar-bust',
        minY: 0.997,
        crownY: 1.600,
        framing: {
          eyeHeightM: 1.3733,
          bustCenterY: 1.40014,
          crownHeightM: 1.600,
          defaultCameraDistM: 1.24938,
          cameraFovDeg: 22,
          supportsCatExtras: true,
        },
      },
    ];

    // Desktop bounded portrait card (~340x400), desktop strip (486x720), and compact mobile 24dvh strips (390x200, 390x287).
    const viewports = [
      [340, 400],
      [486, 720],
      [390, 200],
      [390, 287],
      [320, 193],
    ] as const;

    for (const bust of busts) {
      for (const [width, height] of viewports) {
        const frame = portraitFrame(bust.framing, width, height, 0);
        const topRatio = 0.5 - (bust.crownY - frame.focusY) / frame.heightM;
        const bottomY = frame.focusY - frame.heightM * 0.5;
        expect(topRatio, `${bust.name} ${width}x${height} topRatio`).toBeCloseTo(DEFAULT_PORTRAIT_HEADROOM_RATIO, 3);
        expect(topRatio).toBeGreaterThanOrEqual(0.03);
        expect(topRatio).toBeLessThanOrEqual(0.045);
        expect(bottomY, `${bust.name} ${width}x${height} cut torso`).toBeGreaterThan(bust.minY + 0.05);

        // Omitting crownHeightM still stays tight (< 5% headroom) via accurate fallback crown estimation.
        const legacyFraming: PortraitFraming = { ...bust.framing };
        delete legacyFraming.crownHeightM;
        const legacy = portraitFrame(legacyFraming, width, height, 0);
        const legacyTopRatio = 0.5 - (bust.crownY - legacy.focusY) / legacy.heightM;
        expect(legacyTopRatio, `${bust.name} legacy ${width}x${height}`).toBeGreaterThanOrEqual(0.03);
        expect(legacyTopRatio, `${bust.name} legacy ${width}x${height}`).toBeLessThanOrEqual(0.05);
      }

      // Tall narrow panes keep the cut torso edge below the frame floor.
      const tall = portraitFrame(bust.framing, 365, 1050, 0);
      expect(tall.focusY - tall.heightM * 0.5, `${bust.name} tall cut torso`).toBeGreaterThan(bust.minY);
    }
  });

  it('reserves explicit topInsetPx and custom headroomRatio cleanly when requested', () => {
    const crownY = 1.720;
    const framing: PortraitFraming = { ...realisticFraming, crownHeightM: crownY };
    for (const [width, height, topInsetPx] of [[485, 720, 46], [390, 287, 46], [390, 287, 85]] as const) {
      const frame = portraitFrame(framing, width, height, topInsetPx);
      const topPx = height * (0.5 - (crownY - frame.focusY) / frame.heightM);
      expect(topPx).toBeGreaterThan(topInsetPx + 5);
      expect(topPx).toBeLessThan(topInsetPx + 30);
    }
    const tight = portraitFrame(framing, 340, 400, 0, 0.02);
    expect(0.5 - (crownY - tight.focusY) / tight.heightM).toBeCloseTo(0.02, 4);
  });

  it('clamps orbit angles, decays critically without overshoot, and honors reduced motion', () => {
    const orbit = new PortraitOrbit();
    expect(orbit.maxYawRad).toBeCloseTo(DEFAULT_MAX_ORBIT_YAW_RAD);
    expect(orbit.maxPitchRad).toBeCloseTo(DEFAULT_MAX_ORBIT_PITCH_RAD);

    orbit.set(Number.NaN, Number.POSITIVE_INFINITY);
    expect([orbit.yaw, orbit.pitch]).toEqual([0, 0]);

    orbit.set(3, -3);
    expect(orbit.yaw).toBeCloseTo(DEFAULT_MAX_ORBIT_YAW_RAD);
    expect(orbit.pitch).toBeCloseTo(-DEFAULT_MAX_ORBIT_PITCH_RAD);
    expect(orbit.isReturning).toBe(false);

    orbit.release();
    expect(orbit.isReturning).toBe(true);
    for (let i = 0; i < 120; i++) {
      const prevYaw = orbit.yaw;
      const prevPitch = orbit.pitch;
      orbit.step(1 / 60);
      expect(orbit.yaw).toBeLessThanOrEqual(prevYaw);
      expect(orbit.pitch).toBeGreaterThanOrEqual(prevPitch);
      expect(orbit.yaw).toBeGreaterThanOrEqual(0);
      expect(orbit.pitch).toBeLessThanOrEqual(0);
    }
    expect([orbit.yaw, orbit.pitch]).toEqual([0, 0]);
    expect(orbit.isReturning).toBe(false);

    orbit.set(0.25, -0.1);
    orbit.release();
    orbit.step(0.01, true);
    expect([orbit.yaw, orbit.pitch]).toEqual([0, 0]);
  });

  it('configures warm editorial 3-point lighting, AgX helper, PMREM reflection, camera orbit update and disposal', () => {
    const disposeTarget = vi.fn();
    const fakeTargets: CubeRenderTarget[] = [];
    const pmremSpy = vi.spyOn(PMREMGenerator.prototype, 'fromEquirectangular').mockImplementation((_, target) => {
      const rt = target!;
      expect(rt.texture.name).toBe('PMREM_Studio');
      expect(rt.texture.isPMREMTexture).toBe(true);
      expect(rt.texture.mipmaps.map(mip => mip.width)).toEqual([256, 128, 64, 32, 16, 8]);
      expect(rt.depthBuffer).toBe(false);
      vi.spyOn(rt, 'dispose').mockImplementation(disposeTarget);
      fakeTargets.push(rt);
      return rt;
    });

    const backdrop = createPortraitStudioBackdrop();
    expect(backdrop).toBeDefined();
    backdrop.dispose();

    // Warm editorial preset guarantees warm R > G > B backdrop, warm ambient, aligned stylized key/PMREM, and physical eye softboxes.
    const preset = WARM_STUDIO_LIGHTING_PRESET;
    expect(preset.backdrop.edge[0]).toBeGreaterThan(preset.backdrop.edge[2]);
    expect(preset.backdrop.center[0]).toBeGreaterThan(preset.backdrop.center[2]);
    expect(preset.pmremAmbientBase[0]).toBeGreaterThan(preset.pmremAmbientBase[2]);
    expect(Math.sign(preset.stylized.key.position[0])).toBe(Math.sign(preset.stylized.softboxes[0]!.position[0]));
    expect(Math.max(...preset.eyeSoftboxes.map(b => b.power))).toBeGreaterThanOrEqual(200);
    expect(Math.max(...preset.eyeSoftboxes.map(b => b.power))).toBeLessThanOrEqual(400);
    expect(preset.eyeSoftboxes[0]!.position[0]).toBeGreaterThan(0);

    const renderer = configurePortraitRenderer(
      new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement }),
    );
    expect(renderer.toneMapping).toBe(CustomToneMapping);
    expect(renderer.toneMappingExposure).toBe(0.98);
    expect(renderer.library.getToneMappingFunction(CustomToneMapping)).toBe(agxMediumHighContrastToneMapping);
    const baseRenderer = configurePortraitRenderer(
      new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement }),
      { look: 'base' },
    );
    expect(baseRenderer.toneMapping).toBe(AgXToneMapping);
    expect(preset.eyeSoftboxes[0]!.shape).toBe('octabox');
    expect(preset.realistic.negativeFill?.strength).toBeGreaterThan(0.5);

    const rig = new PortraitStudioRig(renderer);
    try {
      expect(rig.scene.environment).toBeNull();
      expect(rig.keyLight.castShadow).toBe(true);
      expect(rig.fillLight.name).toBe('fill');
      expect(rig.rimLight.name).toBe('rim');
      expect(rig.hairRimLight.name).toBe('hairRim');
      expect(rig.hairRimLight.castShadow).toBe(false);
      expect(rig.camera.near).toBeCloseTo(0.20);
      expect(rig.hemiLight.color.r).toBeGreaterThan(rig.hemiLight.color.b);

      rig.configure({ style: 'realistic', framing: realisticFraming }, 640, 720);
      expect(rig.scene.environment).toBe(fakeTargets[0]?.texture);
      rig.configure({ style: 'realistic', framing: realisticFraming }, 640, 720);
      expect(fakeTargets).toHaveLength(1);
      expect(rig.currentFrame?.aspect).toBeCloseTo(640 / 720);
      expect(rig.currentFrame?.fov).toBeCloseTo(18);
      expect(rig.keyLight.intensity).toBeGreaterThan(3 * rig.fillLight.intensity);
      expect(rig.keyLight.color.r).toBeGreaterThan(rig.keyLight.color.b);
      expect(rig.fillLight.color.r).toBeGreaterThan(rig.fillLight.color.b);
      expect(rig.keyLight.shadow.mapSize.toArray()).toEqual([1024, 1024]);
      expect(rig.keyLight.shadow.bias).toBe(-0.000061);
      expect(rig.keyLight.shadow.normalBias).toBe(0.00042);
      expect(rig.keyLight.shadow.radius).toBe(6.5);
      rig.setQualityMode('standard');
      expect(rig.keyLight.shadow.radius).toBeCloseTo(4.75);
      rig.setQualityMode('desktop-ultra');
      expect(rig.keyLight.shadow.radius).toBe(6.5);
      rig.keyLight.shadow.mapSize.set(2048, 2048);
      rig.setQualityMode('desktop-ultra');
      expect(rig.keyLight.shadow.radius).toBe(13);
      rig.keyLight.shadow.mapSize.set(1024, 1024);
      expect(rig.rimLight.position.z).toBeLessThan(0);
      expect(rig.rimLight.position.y).toBeLessThan(0);
      expect(rig.hairRimLight.position.z).toBeLessThan(0);
      expect(rig.hairRimLight.position.y).toBeGreaterThan(0);
      expect(rig.hairRimLight.intensity).toBeGreaterThan(0);
      expect(rig.hemiLight.intensity).toBeCloseTo(preset.realistic.hemiIntensity);
      expect(rig.scene.environmentIntensity).toBeCloseTo(preset.realistic.environmentIntensity);

      rig.orbit.set(0.2, 0.05);
      rig.update(0.016, 1.5, true);
      expect(rig.lightGroup.rotation.y).toBeCloseTo(0.56 * 0.2);
      expect(rig.scene.environmentRotation.y).toBeCloseTo(0.56 * 0.2);

      rig.configure({ style: 'stylized', framing: nekoFraming }, 400, 500);
      expect(rig.scene.environment).toBe(fakeTargets[1]?.texture);
      expect(disposeTarget).toHaveBeenCalledTimes(1);
      expect(rig.keyLight.position.x).toBeGreaterThan(0);
      expect(rig.keyLight.intensity).toBeCloseTo(preset.stylized.key.intensity * 0.82);
      expect(rig.keyLight.shadow.radius).toBe(3.75);
      expect(rig.fillLight.intensity).toBeCloseTo(preset.stylized.fill.intensity * 0.82);
      expect(rig.rimLight.intensity).toBeCloseTo(preset.stylized.rim.intensity * 0.82);
      expect(rig.hairRimLight.intensity).toBe(0);
      expect(rig.hemiLight.intensity).toBeCloseTo(preset.stylized.hemiIntensity);
      expect(rig.scene.environmentIntensity).toBeCloseTo(preset.stylized.environmentIntensity);

      const eyeRef = rig.createEyeReflection();
      expect(pmremSpy).toHaveBeenCalledTimes(2);
      expect(eyeRef.texture).toMatchObject({
        name: 'EyeReflection_Equirect', isDataTexture: true, mapping: EquirectangularReflectionMapping,
        wrapS: RepeatWrapping, type: HalfFloatType, colorSpace: LinearSRGBColorSpace, generateMipmaps: false,
      });
      const levels = eyeRef.texture.mipmaps as { data: Uint16Array; width: number; height: number }[];
      expect(levels.map(m => [m.width, m.height])).toEqual([[256, 128], [128, 64], [64, 32], [32, 16], [16, 8]]);
      expect(levels.reduce((bytes, m) => bytes + m.data.byteLength, 0)).toBe(349184);
      for (const { data } of levels) expect(data.every(v => Number.isFinite(DataUtils.fromHalfFloat(v)))).toBe(true);
      const peak = (i: number) => DataUtils.fromHalfFloat(levels[i]!.data.reduce((max, v) => Math.max(max, v), 0));
      expect(peak(0)).toBeGreaterThan(300);
      expect(peak(4)).toBeLessThan(10);
      const releaseEyeMap = vi.spyOn(eyeRef.texture, 'dispose');
      const nextBust = rig.createEyeReflection();
      expect(nextBust.texture).toBe(eyeRef.texture);
      eyeRef.dispose();
      eyeRef.dispose();
      expect(releaseEyeMap).not.toHaveBeenCalled();
      nextBust.dispose();
      expect(releaseEyeMap).toHaveBeenCalledOnce();
    } finally {
      rig.dispose();
      pmremSpy.mockRestore();
    }

    expect(rig.scene.environment).toBeNull();
    expect(rig.scene.backgroundNode).toBeNull();
    expect(disposeTarget).toHaveBeenCalledTimes(2);
  });

  it('samples the same rotating eye texture for each wet surface without generating a PMREM', () => {
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const generate = vi.fn(() => { throw new Error('Unexpected eye PMREM conversion'); });
    Object.assign(renderer, {
      hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g }, getPMREMGenerator: generate,
    });
    const rig = new PortraitStudioRig(renderer), eye = rig.createEyeReflection();
    const release = vi.spyOn(eye.texture, 'dispose');
    const binding = bindPortraitBust(buildRealisticGltf(), {
      id: 'realistic-female', style: 'realistic', hairAlphaMode: 'mask', createEyeReflection: () => eye,
    });
    const geometry = new PlaneGeometry();
    try {
      binding.setEyeEnvMapRotationY(0.27);
      for (const name of ['Eye_Cornea_L', 'Eye_TearLine', 'Eye_Caruncle']) {
        const material = binding.eyeMeshes.find(mesh => mesh.name === name)!.material as MeshPhysicalNodeMaterial;
        expect(material.envMap).toBe(eye.texture);
        expect(material.envMapRotation.y).toBe(0.27);
        const object = new Mesh(geometry, material);
        const { camera, scene } = rig;
        const builder = portraitShader(renderer, scene, camera, object, rig.keyLight);
        const fragment = builder.fragmentShader;
        expect(fragment).not.toContain('texture_cube');
        expect(fragment).toContain('texture_2d<f32>');
        expect(fragment.match(/atan2\(/g)).toHaveLength(material.clearcoat > 0 ? 3 : 2);
        expect(fragment).toContain('vec4<f32>( normalWorld, 0.0 )');
        expect(fragment).toContain('clamp( Roughness, 0.0, 1.0 )');
        if (material.clearcoat > 0) {
          expect(fragment).toContain('reflect( ( - positionViewDirection ), clearcoatNormalView )');
          expect(fragment).toContain('clamp( ClearcoatRoughness, 0.0, 1.0 )');
        }
        expect(builder.uniforms.fragment.some(u => u.node === materialEnvRotation)).toBe(true);
        const frame = Object.assign(new NodeFrame(), { renderer, camera, scene, object, material });
        frame.updateNode(materialEnvRotation);
        expect(materialEnvRotation).toHaveProperty('value', new Matrix4().makeRotationFromEuler(material.envMapRotation).transpose());
      }
      expect(generate).not.toHaveBeenCalled();
    } finally {
      geometry.dispose();
      binding.dispose();
      rig.dispose();
    }
    expect(release).toHaveBeenCalledOnce();
  });

  it('also names the explicit wet PMREM before upload and releases both textures if conversion fails', () => {
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const releaseSource = vi.fn(), releaseTarget = vi.fn();
    const spy = vi.spyOn(PMREMGenerator.prototype, 'fromEquirectangular').mockImplementation((source, target) => {
      expect(target!.texture.name).toBe('PMREM_Eye');
      source.addEventListener('dispose', releaseSource);
      target!.addEventListener('dispose', releaseTarget);
      throw new Error('Conversion failed');
    });
    try {
      expect(() => portraitEntry.createStudioReflection(renderer, true)).toThrow('Conversion failed');
      expect(releaseSource).toHaveBeenCalledOnce();
      expect(releaseTarget).toHaveBeenCalledOnce();
    } finally {
      spy.mockRestore();
    }
  });

  it('rotates the five hardware PCF samples together and honors the Basic filter', () => {
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    Object.assign(renderer, {
      hasFeature: () => false, hasCompatibility: (name: string) => name === 'depthTextureCompare',
      _bindings: { getSharedBindGroup: (g: unknown) => g },
    });
    Object.assign(renderer.backend, { renderer });
    renderer.shadowMap.enabled = true;
    const rig = new PortraitStudioRig(renderer), mesh = new Mesh(new PlaneGeometry(), new MeshStandardNodeMaterial());
    mesh.receiveShadow = true;
    const build = () => portraitShader(renderer, rig.scene, rig.camera, mesh, rig.keyLight).fragmentShader;
    try {
      const pcf = build();
      expect(pcf.match(/textureSampleCompare\(/g)).toHaveLength(5);
      expect(pcf.match(/\bstep\(/g)?.length).toBeGreaterThanOrEqual(5);
      expect(pcf.match(/cos\(/g)).toHaveLength(1);
      expect(pcf.match(/sin\(/g)).toHaveLength(1);
      renderer.shadowMap.type = BasicShadowMap;
      expect(build().match(/textureSampleCompare\(/g)).toHaveLength(1);
    } finally {
      mesh.material.dispose();
      mesh.geometry.dispose();
      rig.dispose();
    }
  });

  it('emits RG motion and a depthless RCAS input and skips seven taps over smooth backgrounds', () => {
    const renderer = new WebGPURenderer({ canvas: { width: 720, height: 900 } as HTMLCanvasElement });
    Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
    Object.assign(renderer.backend, { renderer });
    const rig = new PortraitStudioRig(renderer), pass = createPortraitUltraPass(renderer, rig);
    const mesh = new Mesh(new PlaneGeometry(), new MeshStandardNodeMaterial());
    const render = vi.spyOn(renderer, 'render').mockImplementation((quad, camera) => {
      const builder = portraitShader(renderer, rig.scene, camera, quad as Mesh);
      const input = builder.updateBeforeNodes.find(n => n.renderTarget?.texture.name === 'Sharpen / Input');
      expect(input?.renderTarget?.depthBuffer).toBe(false);
      const code = builder.fragmentShader;
      const guard = code.indexOf('||');
      expect(guard).toBeGreaterThan(code.indexOf('fwidth('));
      expect(code.slice(0, guard).match(/textureLoad\(/g)).toHaveLength(2); // Scene depth and one neighbor.
      expect(code.slice(guard).match(/textureLoad\(/g)).toHaveLength(7);
    });
    try {
      renderer.setRenderTarget(pass.forward.scenePass.renderTarget);
      renderer.setMRT(pass.forward.scenePass.getMRT());
      const { fragmentShader } = portraitShader(renderer, rig.scene, rig.camera, mesh, rig.keyLight);
      expect(fragmentShader).toContain('@location( 1 ) m1 : vec2<f32>');
      renderer.setMRT(null);
      renderer.setRenderTarget(null);
      pass.realistic.value = true;
      pass.pipeline.render();
      expect(render).toHaveBeenCalledOnce();
    } finally {
      render.mockRestore();
      mesh.material.dispose();
      mesh.geometry.dispose();
      pass.dispose();
      rig.dispose();
    }
  });
});

function embeddedBust() {
  const gltf = buildRealisticGltf();
  const hints = readPortraitBindingHints(gltf)!;
  const skeleton = (gltf.scene.getObjectByName('Head_Skin') as SkinnedMesh).skeleton;
  hints.hair.materials.push('HairBaby');
  gltf.scene.add(
    makeSkinnedMesh('HairBaby', new MeshStandardMaterial({
      name: 'HairBaby', map: makeAlbedoTexture(), side: DoubleSide, alphaTest: 0.25,
    }), skeleton, { proxyNormalAttr: '_proxy_normal' }),
    makeSkinnedMesh('Eyelash_Lower_L', new MeshStandardMaterial({
      name: 'Eyelash_Lower_L', transparent: true, side: DoubleSide,
    }), skeleton),
  );
  // Zero is a valid glTF index. These tiles are absent from the material slots.
  hints.skin.wrinkleTextureIndex = 0;
  hints.skin.microPoreTextureIndex = 1;
  hints.microStrands = {
    attachmentsBufferView: 158, pointsBufferView: 159,
    standardCount: 256, ultraCount: 1024, pointCountPerStrand: 9,
  };
  const tiles = [makeAlbedoTexture(), makeAlbedoTexture()];
  for (const tile of tiles) {
    tile.image = { width: 128, height: 128 };
    tile.premultiplyAlpha = true;
  }
  const attachments = new DataView(new ArrayBuffer(1024 * 16));
  const points = new Uint8Array(1024 * 9 * 8);
  for (let i = 0; i < 1024; i++) {
    attachments.setUint16(i * 16 + 2, 1, true);
    attachments.setUint16(i * 16 + 4, 2, true);
    attachments.setUint8(i * 16 + 6, i % 5);
    attachments.setUint8(i * 16 + 7, 9);
    attachments.setUint32(i * 16 + 12, i * 9, true);
  }
  const getDependency = vi.fn(async (kind: string, i: number): Promise<unknown> => {
    if (kind === 'texture') return tiles[i];
    if (i === 158) return attachments.buffer;
    if (i === 159) return points;
    throw new Error('Missing dependency');
  });
  gltf.parser!.getDependency = getDependency;
  return { gltf, tiles, hints, getDependency };
}

describe('embedded portrait assets', () => {
  it('records current moving-light uniforms and times the actual rim and key draws before beauty submission', async () => {
    const { gltf, tiles } = embeddedBust(), assets = await loadPortraitEmbeddedAssets(gltf);
    const manifest = {
      id: 'realistic-female', style: 'realistic' as const, geometry: { hasHairCards: true },
      framing: { eyeHeightM: 1.585, bustCenterY: 1.494, crownHeightM: 1.720, defaultCameraDistM: 0.916, cameraFovDeg: 29.5 },
    };
    const binding = bindPortraitBust(gltf, {
      ...manifest, ...assets, hairAlphaMode: 'mask',
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
      prepareMesh(mesh) {
        if (mesh.name !== 'Head_Skin') return;
        mesh.geometry.setAttribute('skinIndex', new Float32BufferAttribute(12, 4));
        mesh.geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
      },
    });
    const renderer = new WebGPURenderer({ canvas: { width: 720, height: 900 } as HTMLCanvasElement });
    Object.assign(renderer, { hasFeature: () => true });
    const rig = new PortraitStudioRig(renderer), post = createPortraitUltraPass(renderer, rig);
    const bust = new PortraitBustController(gltf, manifest, binding);
    const ribbons = binding.microStrandRibbons!.mesh, original = ribbons.onAfterRender;
    const events: string[] = [];
    let index = 0;
    const timings = new PortraitGpuTimings(renderer, { createTimer: () => {
      const id = index++ ? 'rim' : 'frame';
      return {
        begin() { events.push(id + ' begin'); },
        async end() {
          events.push(id + ' end');
          return { start: 0, end: id === 'rim' ? 0.1 : 4, delta: id === 'rim' ? 0.1 : 4 };
        },
      };
    } });
    const map = new RenderTarget(1024, 1024);
    rig.keyLight.shadow.map = map;
    rig.rimLight.position.set(0.6, 0, -1.2);
    rig.scene.add(bust.root);
    const render = vi.spyOn(renderer, 'render').mockImplementation(() => { events.push('rim draw'); });
    const shadow = vi.spyOn(ShadowNode.prototype, 'updateShadow').mockImplementation(frame => {
      events.push(frame.camera === rig.camera ? 'key draw' : 'alternate draw');
    });
    const complete = () => Reflect.apply(ribbons.onAfterRender, ribbons,
      [renderer, rig.scene, rig.camera, ribbons.geometry, ribbons.material, null]);
    const frame: NodeFrame = Object.assign(new NodeFrame(), { renderer, scene: rig.scene, camera: rig.camera });
    try {
      bust.applyQuality(resolvePortraitQualitySettings('desktop-ultra', manifest), rig);
      expect(bust.renderRim(renderer, rig)).toBe(true); // allocation
      expect(bust.renderRim(renderer, rig)).toBe(false); // held pose
      expect(render).toHaveBeenCalledOnce();
      events.length = 0;
      rig.lightGroup.rotation.y = 0.26;
      rig.scene.updateMatrixWorld();
      timings.startFrame();
      timings.startRimPass();
      const drawn = bust.renderRim(renderer, rig);
      timings.finishRimPass();
      const skin = binding.skinMaterials[0]!;
      const staged = skin.uRimLightViewProj.value.clone();
      expect(staged.equals(bust.rimPass!.getShaderUniforms().rimLightViewProj)).toBe(false);
      rig.keyShadow.updateShadow(frame);
      expect(events).toEqual(['frame begin']);
      // A nested pass can reuse the renderer's live NodeFrame.
      frame.camera = bust.rimPass!.camera;
      complete();
      events.push('beauty submit');
      timings.finishFrame(drawn);
      await timings.pending;
      expect(events).toEqual(['frame begin', 'rim begin', 'rim draw', 'rim end', 'key draw', 'beauty submit', 'frame end']);
      expect(staged.equals(bust.rimPass!.getShaderUniforms().rimLightViewProj)).toBe(true);
      expect(timings.metrics()).toMatchObject({ gpuFrameAvgMs: 4, gpuFrameSamples: 1, rimDepthPassLastMs: 0.1 });
      expect(bust.renderRim(renderer, rig)).toBe(false);
      rig.keyShadow.updateShadow(frame);
      expect(events.at(-1)).toBe('alternate draw');
      frame.camera = rig.camera;
      ribbons.visible = false;
      rig.keyShadow.updateShadow(frame);
      expect(events.at(-1)).toBe('key draw');
      ribbons.visible = true;
      map.setSize(512, 512);
      rig.keyShadow.updateShadow(frame);
      expect(shadow).toHaveBeenCalledTimes(4);
      complete();
      expect(shadow).toHaveBeenCalledTimes(4);
    } finally {
      render.mockRestore();
      shadow.mockRestore();
      bust.dispose();
      post.dispose();
      rig.dispose();
      for (const tile of tiles) tile.dispose();
    }
    expect(ribbons.onAfterRender).toBe(original);
  });

  it('does no dependency work for stylized and legacy busts and can skip the pore tile', async () => {
    await expect(loadPortraitEmbeddedAssets({ scene: new Group() })).resolves.toEqual({});
    await expect(loadPortraitEmbeddedAssets(buildRealisticGltf())).resolves.toEqual({});
    const { gltf, getDependency, tiles } = embeddedBust();
    const result = await loadPortraitEmbeddedAssets(gltf, { loadMicroPores: false });
    expect(getDependency.mock.calls).toEqual([['texture', 0], ['bufferView', 158], ['bufferView', 159]]);
    expect(result.wrinkleMap).toBe(tiles[0]);
    expect(result.microPoreMap).toBeUndefined();
    expect(result.microStrandData?.kinds).toHaveLength(1024);
  });

  it('loads linear unpremultiplied tiles, parses the groom and switches both skins and hair in place', async () => {
    const { gltf, getDependency, tiles } = embeddedBust();
    const assets = await loadPortraitEmbeddedAssets(gltf);
    expect(getDependency).toHaveBeenCalledTimes(4);
    expect(assets.wrinkleMap).toBe(tiles[0]);
    expect(assets.microPoreMap).toBe(tiles[1]);
    for (const texture of tiles) {
      expect(texture.colorSpace).toBe(NoColorSpace);
      expect(texture.premultiplyAlpha).toBe(false);
    }
    expect(tiles[1]!.wrapS).toBe(RepeatWrapping);
    expect(tiles[1]!.wrapT).toBe(RepeatWrapping);
    expect(assets.microStrandData?.points).toHaveLength(1024 * 9 * 4);
    const binding = bindPortraitBust(gltf, {
      id: 'realistic-female', style: 'realistic', hairAlphaMode: 'mask', hairAlphaToCoverage: true,
      microStrandTier: 'standard', ...assets,
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
      prepareMesh(mesh) {
        if (mesh.name !== 'Head_Skin') return;
        mesh.geometry.setAttribute('skinIndex', new Float32BufferAttribute(12, 4));
        mesh.geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
      },
      onSkinMaterial(skin, _, mesh) {
        if (mesh.name === 'Body_Skin') skin.uMicroPoreStrength.value = 0.25;
      },
    });
    const uniforms = {
      rimDepthMap: new Texture(), rimLightViewProj: new Matrix4(), rimLightPos: new Vector3(0, 1, -1),
      rimLightColor: new Color(0xffdd77), rimDepthNearFar: new Vector2(0.1, 2), isOrthographic: true,
    };
    const strengths = () => binding.skinMaterials.map(s => s.uMicroPoreStrength.value);
    const ribbons = binding.microStrandRibbons!;
    const lash = binding.meshes.find(m => m.name === 'Eyelash_Upper_L')!;
    const lower = binding.meshes.find(m => m.name === 'Eyelash_Lower_L')!;
    const brow = binding.meshes.find(m => m.name === 'Eyebrow_L')!;
    const card = (name: string) => binding.hairCardMeshes.find(m => m.name === name)!;
    const checkLayers = () => {
      for (const [name, order] of [['HairScalp', -3], ['HairBaby', -2], ['HairFlyaways', -1]] as const) {
        expect(card(name).material).toMatchObject({
          alphaMode: 'blend', transparent: true, depthWrite: false, depthTest: true, alphaHash: false,
          alphaTest: 0, premultipliedAlpha: true, forceSinglePass: true, alphaToCoverage: false,
        });
        expect(card(name).renderOrder).toBe(order);
        expect(card(name).castShadow).toBe(false);
      }
      expect(card('HairCombed').material).toMatchObject({ transparent: false, depthWrite: true, depthTest: true });
      expect(card('HairCombed').renderOrder).toBe(0);
      expect(card('HairCombed').castShadow).toBe(true);
    };
    try {
      expect(strengths()).toEqual([0, 0]);
      expect(binding.skinMaterials[0]!.wrinkleMap).toBe(tiles[0]);
      expect(binding.skinMaterials[1]!.wrinkleMap).toBeNull();
      expect(ribbons.activeStrands).toBe(256);
      expect(ribbons.mesh.castShadow || ribbons.mesh.receiveShadow).toBe(false);
      expect(lash.visible).toBe(true);
      expect(lash.material.opacity).toBeCloseTo(0.925);
      expect(lower.material.opacity).toBeCloseTo(0.835);
      expect((lash.material as MeshStandardMaterial).color).toEqual(new Color('#1b120e'));
      expect((lower.material as MeshStandardMaterial).color).toEqual(new Color('#32241d'));
      expect(lash.renderOrder).toBeLessThan(ribbons.mesh.renderOrder);
      expect(brow.visible).toBe(false);
      expect(binding.alphaToCoverage).toBe(true);
      checkLayers();
      const combed = card('HairCombed').material as AvatarHairMaterial;
      expect(combed).toMatchObject({ alphaMode: 'mask', alphaToCoverage: true, alphaHash: false, alphaTest: 0 });
      expect(combed.maskNode).toBeTruthy();
      expect(combed.maskShadowNode).toBeTruthy();
      binding.setHairAlphaMode('mask', false);
      checkLayers();
      expect(card('HairCombed').material).toMatchObject({ alphaToCoverage: false, alphaTest: 0.25 });
      binding.setHairAlphaMode('mask', true);
      checkLayers();
      expect(card('HairCombed').material.alphaToCoverage).toBe(true);
      binding.setHairAlphaMode('alphaHash', false);
      binding.setMicroPoreEnabled(true);
      binding.setMicroStrandTier('ultra');
      binding.setRimDepthTransmission(uniforms);
      expect(binding.alphaToCoverage).toBe(false);
      checkLayers();
      expect(card('HairCombed').material).toMatchObject({
        alphaMode: 'alphaHash', alphaHash: true, alphaToCoverage: false, transparent: false, depthWrite: true,
      });
      expect(card('HairScalp').material.vertexColors).toBe(true);
      expect((card('HairScalp').material as AvatarHairMaterial).uRootAO.value)
        .toBeLessThan((card('HairCombed').material as AvatarHairMaterial).uRootAO.value);
      expect(ribbons.activeStrands).toBe(1024);
      expect(ribbons.mesh.castShadow || ribbons.mesh.receiveShadow).toBe(false);
      expect(lash.visible && lower.visible).toBe(true);
      expect(lash.material.opacity).toBeCloseTo(0.70);
      expect(lower.material.opacity).toBeCloseTo(0.58);
      expect(brow.visible).toBe(false);
      expect(strengths()).toEqual([0.45, 0.25]);
      uniforms.rimLightPos.x = 1.2;
      binding.setRimDepthTransmission(uniforms);
      for (const skin of binding.skinMaterials) {
        expect(skin.rimDepthMap).toBe(uniforms.rimDepthMap);
        expect(skin.uRimLightPos.value.x).toBe(1.2);
      }
      binding.setRimDepthTransmission(null);
      binding.setHairAlphaMode('blend');
      expect(card('HairCombed').castShadow).toBe(false);
      binding.setHairAlphaMode('mask', true);
      binding.setMicroPoreEnabled(false);
      binding.setMicroStrandTier('standard');
      expect(binding.skinMaterials.every(s => !s.rimDepthMap)).toBe(true);
      checkLayers();
      expect(ribbons.activeStrands).toBe(256);
      expect(lash.visible).toBe(true);
      expect(lash.material.opacity).toBeCloseTo(0.925);
      expect(strengths()).toEqual([0, 0]);
      expect(binding.alphaToCoverage).toBe(true);
    } finally {
      binding.dispose();
      for (const texture of tiles) texture.dispose();
      uniforms.rimDepthMap.dispose();
    }
    expect(ribbons.mesh.parent).toBeNull();
  });

  it('releases late KTX2 results on cancellation and invalid strand layouts', async () => {
    const { gltf, hints, getDependency, tiles } = embeddedBust();
    const abort = new AbortController();
    abort.abort();
    await expect(loadPortraitEmbeddedAssets(gltf, { signal: abort.signal })).rejects.toMatchObject({ name: 'AbortError' });
    expect(getDependency).not.toHaveBeenCalled();
    const release = tiles.map(t => vi.spyOn(t, 'dispose'));
    const midLoad = new AbortController();
    const pending = loadPortraitEmbeddedAssets(gltf, { signal: midLoad.signal });
    midLoad.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    for (const fn of release) expect(fn).toHaveBeenCalledOnce();
    hints.microStrands!.pointCountPerStrand = 8;
    await expect(loadPortraitEmbeddedAssets(gltf)).rejects.toThrow(/layout/);
    for (const fn of release) expect(fn).toHaveBeenCalledTimes(2);
    delete gltf.parser!.getDependency;
    await expect(loadPortraitEmbeddedAssets(gltf)).rejects.toThrow(/dependency loader/);
  });

  it('rejects malformed indices before passing them to GLTFLoader and releases sibling results', async () => {
    const { gltf, hints, tiles, getDependency } = embeddedBust();
    const release = vi.spyOn(tiles[1]!, 'dispose');
    hints.skin.wrinkleTextureIndex = -1;
    await expect(loadPortraitEmbeddedAssets(gltf)).rejects.toThrow(/texture index/);
    expect(getDependency).not.toHaveBeenCalledWith('texture', -1);
    expect(release).toHaveBeenCalledOnce();
    hints.skin.wrinkleTextureIndex = 0;
    hints.microStrands!.attachmentsBufferView = 0.5;
    await expect(loadPortraitEmbeddedAssets(gltf)).rejects.toThrow(/bufferView index/);
    expect(getDependency).not.toHaveBeenCalledWith('bufferView', 0.5);
    expect(release).toHaveBeenCalledTimes(2);
  });
});

describe('portraitBustBinder', () => {
  it('starts with satin lips and preserves live wetness changes across speech and hair mode switches', () => {
    const binding = bindPortraitBust(buildRealisticGltf(), {
      id: 'realistic-female', style: 'realistic', hairAlphaMode: 'mask',
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
    });
    const finish = () => binding.skinMaterials.map(s => [s.uLipWetStrength.value, s.uLipWetRoughness.value]);
    const versions = binding.skinMaterials.map(s => s.version);
    try {
      expect(finish()).toEqual([[0.14, 0.36], [0.14, 0.36]]);
      binding.skinMaterials[1]!.uLipWetRoughness.value = 0.34;
      binding.setLipWetness(0);
      expect(finish()).toEqual([[0, 0.36], [0, 0.34]]);
      binding.setLipWetness(0.70, 0.18);
      binding.primaryFaceMesh.morphTargetInfluences![ARKIT_NAMES.indexOf('jawOpen')] = 0.62;
      binding.updateDynamicFace();
      binding.setHairAlphaMode('alphaHash');
      expect(finish()).toEqual([[0.70, 0.18], [0.70, 0.18]]);
      binding.setLipWetness(NaN, 2);
      expect(finish()).toEqual([[0, 1], [0, 1]]);
      expect(binding.skinMaterials.map(s => s.version)).toEqual(versions);
    } finally {
      binding.dispose();
    }
  });

  it('uses positive-up gaze pitch and character-left gaze yaw for interior, cornea, caruncle and conjunctiva lids', () => {
    const binding = bindPortraitBust(buildRealisticGltf(), {
      id: 'realistic-female', style: 'realistic', hairAlphaMode: 'mask',
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
    });
    try {
      const { left, right, leftCornea, caruncle, conjunctiva } = binding.eyeMaterials;
      const { leftEye, rightEye } = binding.solver.humanoidBones;
      leftEye!.rotation.x = -0.21;
      leftEye!.rotation.y = 0.15;
      rightEye!.rotation.x = 0.17;
      rightEye!.rotation.y = -0.11;
      binding.primaryFaceMesh.morphTargetInfluences![ARKIT_INDEX.eyeBlinkLeft] = 0.4;
      binding.primaryFaceMesh.morphTargetInfluences![ARKIT_INDEX.eyeBlinkRight] = 0.15;
      binding.updateDynamicFace();
      expect(left!.uGazePitch.value).toBeCloseTo(0.21);
      expect(left!.uGazeYaw.value).toBeCloseTo(0.15);
      expect(right!.uGazePitch.value).toBeCloseTo(-0.17);
      expect(right!.uGazeYaw.value).toBeCloseTo(-0.11);
      expect(leftCornea!.uGazePitch.value).toBeCloseTo(0.21);
      expect(leftCornea!.uGazeYaw.value).toBeCloseTo(0.15);
      expect(leftCornea!.uBlinkAmount.value).toBeCloseTo(0.4);
      expect(caruncle!.uBlinkAmount.value).toBeCloseTo(0.4);
      expect(caruncle!.uBlinkAmountRight.value).toBeCloseTo(0.15);
      expect(conjunctiva!.uBlinkAmount.value).toBeCloseTo(0.4);
      expect(conjunctiva!.uBlinkAmountRight.value).toBeCloseTo(0.15);
      binding.updateDynamicFace({
        pose: { leftEyePitchRad: -0.12, rightEyePitchRad: 0.19, leftEyeYawRad: 0.25, rightEyeYawRad: 0.22, pupilScale: 1.04 },
      });
      expect(left!.uGazePitch.value).toBeCloseTo(-0.12);
      expect(right!.uGazePitch.value).toBeCloseTo(0.19);
      expect(left!.uGazeYaw.value).toBeCloseTo(0.25);
      expect(right!.uGazeYaw.value).toBeCloseTo(0.22);
      expect(left!.uPupilScale.value).toBe(1.04);
      expect(right!.uPupilScale.value).toBe(1.04);
    } finally {
      binding.dispose();
    }
  });

  it('occludes the mouth wall on the face alone and updates all oral surfaces from the same jaw pose', () => {
    const gltf = buildRealisticGltf();
    const head = gltf.scene.getObjectByName('Head_Skin') as SkinnedMesh;
    const tongue = makeSkinnedMesh('Tongue', new MeshStandardMaterial({ name: 'Tongue' }), head.skeleton);
    tongue.geometry.getAttribute('position').setZ(2, 0.5);
    const teeth = makeSkinnedMesh('Teeth', new MeshStandardMaterial({ name: 'Teeth_Gums_Upper' }), head.skeleton);
    gltf.scene.add(tongue, teeth);
    const baseColors = new Map<string, unknown>();
    const binding = bindPortraitBust(gltf, {
      id: 'realistic-female', style: 'realistic', hairAlphaMode: 'mask',
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
      onSkinMaterial(skin, _, mesh) { baseColors.set(mesh.name, skin.colorNode); },
    });
    try {
      expect(binding.skinMaterials[0]!.colorNode).not.toBe(baseColors.get('Head_Skin'));
      expect(binding.skinMaterials[1]!.colorNode).toBe(baseColors.get('Body_Skin'));
      // Verify UV-space oral lining mask [0.866, 0.0, 1.0, 0.063] compiles into Head_Skin without any 3D sphere distance.
      const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
      Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
      const builder = new WGSLNodeBuilder(new Mesh(new PlaneGeometry(), binding.skinMaterials[0]!), renderer) as WGSLNodeBuilder & {
        getUniformBufferLimit(): number; build(): void; scene: Scene;
        lightsNode: ReturnType<typeof lights>; fragmentShader: string;
      };
      builder.getUniformBufferLimit = () => 65536;
      builder.camera = new PerspectiveCamera();
      builder.scene = new Scene();
      builder.lightsNode = lights([new DirectionalLight()]);
      builder.build();
      expect(builder.fragmentShader).toContain('0.866');
      expect(builder.fragmentShader).toContain('0.063');
      expect(builder.fragmentShader).not.toContain('distance(');
      expect(binding.oralMaterials.map(m => m.part)).toEqual(['tongue', 'teethGums']);
      expect(binding.oralMaterials.map(m => m.upperArch)).toEqual([false, true]);
      for (const jaw of [0.35, 0.9, 0]) {
        head.morphTargetInfluences![ARKIT_NAMES.indexOf('jawOpen')] = jaw;
        binding.updateDynamicFace();
        expect(binding.skinMaterials[0]!.uJawOpen.value).toBeCloseTo(jaw);
        for (const oral of binding.oralMaterials) expect(oral.uJawOpen.value).toBeCloseTo(jaw);
      }
      for (const id of ['SS', 'ih', 'FF', 'oh', 'ou', 'TH'] as const) {
        const sample = createVisemeFrame(id);
        head.morphTargetInfluences = Array.from(sample.weights);
        const jaw = binding.updateDynamicFace().jawOpen;
        const aperture = binding.skinMaterials[0]!.uJawOpen.value;
        expect(aperture).toBeGreaterThan(jaw + 0.08);
        if (id === 'FF') expect(aperture).toBeGreaterThan(0.1);
        else if (id === 'ou') expect(aperture).toBeGreaterThan(0.14);
        else expect(aperture).toBeGreaterThan(0.18);
        for (const oral of binding.oralMaterials) expect(oral.uJawOpen.value).toBe(aperture);
        head.morphTargetInfluences[ARKIT_INDEX.mouthClose] = 0.88;
        binding.updateDynamicFace();
        for (const oral of binding.oralMaterials) expect(oral.uJawOpen.value).toBe(0);
      }
    } finally {
      binding.dispose();
    }
  });

  it('builds scalp shell and card hair materials with matching modes and attributes', () => {
    const scalpRaw = new MeshStandardMaterial({
      name: 'Scalp',
      map: makeAlbedoTexture(),
      normalMap: makeLinearRgbaTexture(),
      roughnessMap: makeLinearRgbaTexture(),
      aoMap: makeLinearRgbaTexture(),
      side: FrontSide,
    });
    const scalp = createPortraitHairMaterial(scalpRaw, { realistic: false, alphaMode: 'alphaHash' });
    expect(scalp).toBeInstanceOf(AvatarHairMaterial);
    expect(scalp.alphaMode).toBe('opaque');
    expect(scalp.rootMode).toBe('height');
    expect(scalp.tangentMode).toBe('cranial');

    const cardRaw = new MeshStandardMaterial({
      name: 'HairCombed',
      map: makeAlbedoTexture(),
      normalMap: makeLinearRgbaTexture(),
      aoMap: makeLinearRgbaTexture(),
      alphaTest: 0.25,
      vertexColors: true,
      side: DoubleSide,
    });
    const card = createPortraitHairMaterial(cardRaw, { realistic: true, alphaMode: 'alphaHash' });
    expect(card.alphaMode).toBe('alphaHash');
    expect(card.vertexColors).toBe(true);
    expect(card.side).toBe(DoubleSide);
    scalp.dispose();
    card.dispose();
  });

  it('binds a stylized bust with AvatarMaterial, Scalp/Cards hair, VRM bones and hair alpha toggle', () => {
    const { root, bones, skeleton, nodes, vrmExtension } = makeRigBones();
    const headRaw = new MeshStandardMaterial({
      name: 'Avatar',
      map: makeAlbedoTexture(),
      normalMap: makeLinearRgbaTexture(),
      roughnessMap: makeLinearRgbaTexture(),
    });
    const head = makeSkinnedMesh('Head', headRaw, skeleton, { arkit52: true });
    const ears = makeSkinnedMesh('Ears_Tail', headRaw.clone(), skeleton, {
      extraMorphs: ['earTwitchLeft', 'earTwitchRight', 'earFlatten', 'tailWagLeft', 'tailWagRight'],
    });
    const scalpMat = new MeshStandardMaterial({
      name: 'Scalp',
      map: makeAlbedoTexture(),
      normalMap: makeLinearRgbaTexture(),
      roughnessMap: makeLinearRgbaTexture(),
    });
    const scalp = makeSkinnedMesh('Scalp', scalpMat, skeleton);
    const cardsMat = new MeshStandardMaterial({
      name: 'Cards',
      map: makeAlbedoTexture(),
      normalMap: makeLinearRgbaTexture(),
      roughnessMap: makeLinearRgbaTexture(),
      alphaTest: 0.4,
      side: DoubleSide,
    });
    const cards = makeSkinnedMesh('Cards', cardsMat, skeleton, { proxyNormalAttr: '_proxy_normal' });
    root.add(head, ears, scalp, cards);

    const gltf: PortraitGltfSource = {
      scene: root,
      nodes,
      userData: { gltfExtensions: vrmExtension },
    };

    const binding = bindPortraitBust(gltf, {
      id: 'stylized-human-bust',
      style: 'stylized',
      hairAlphaMode: 'mask',
    });

    expect(binding.alphaMode).toBe('mask');
    expect(head.material).toBeInstanceOf(AvatarMaterial);
    expect(scalp.material).toBeInstanceOf(AvatarHairMaterial);
    expect(cards.material).toBeInstanceOf(AvatarHairMaterial);
    expect(cards.geometry.getAttribute('proxyNormal')).toBe(cards.geometry.getAttribute('_proxy_normal'));
    expect(binding.faceMeshes).toEqual([head]);
    expect(binding.morphMeshes).toEqual([head, ears]);
    expect(binding.primaryFaceMesh).toBe(head);
    expect(binding.targets.head).toBe(bones.head);
    expect(binding.targets.neck).toBe(bones.neck);
    expect(binding.targets.leftEye).toBe(bones.leftEye);
    expect(binding.targets.rightEye).toBe(bones.rightEye);
    expect(binding.hairCardMeshes).toEqual([cards]);
    expect(binding.hairMaterials).toHaveLength(2);

    const oldCardMat = cards.material as AvatarHairMaterial;
    const oldDispose = vi.spyOn(oldCardMat, 'dispose');
    binding.setHairAlphaMode('alphaHash');
    expect(binding.alphaMode).toBe('alphaHash');
    const hashedCardMat = cards.material as AvatarHairMaterial;
    expect(hashedCardMat.alphaMode).toBe('alphaHash');
    expect(hashedCardMat.alphaHash).toBe(true);
    expect(hashedCardMat.map).toBe(oldCardMat.map);
    expect(oldDispose).not.toHaveBeenCalled();
    // Returning to mask reuses the exact cached original material with zero disposal.
    binding.setHairAlphaMode('mask');
    expect(cards.material).toBe(oldCardMat);
    expect(oldDispose).not.toHaveBeenCalled();

    binding.dispose();
  });

  it('binds a realistic bust, wires Wave 1 hooks/seams, and cleans up attached resources', () => {
    const gltf = buildRealisticGltf();
    expect(readPortraitBindingHints(gltf)?.id).toBe('realistic-female');

    const eyeReflection = { texture: makeAlbedoTexture(), dispose: vi.fn() };
    const skinHook = vi.fn();
    const hairHook = vi.fn();
    const extraResource = { dispose: vi.fn() };

    const binding = bindPortraitBust(gltf, {
      id: 'realistic-female',
      style: 'realistic',
      hairAlphaMode: 'mask',
      createEyeReflection: () => eyeReflection,
      prepareMesh: (mesh, raw) => {
        // Wave 1-B zero-delta morph decoupling seam: strip morphs from eye interior before discovery.
        if (raw.name.startsWith('Eye_Interior')) {
          mesh.morphTargetDictionary = undefined;
          mesh.morphTargetInfluences = undefined;
        }
      },
      onSkinMaterial: skinHook,
      onHairMaterial: hairHook,
    });

    expect(binding.skinMeshes).toHaveLength(2);
    expect(binding.skinMaterials).toHaveLength(2);
    expect(binding.skinMaterials.every(m => m instanceof RealisticSkinMaterial)).toBe(true);
    expect(skinHook).toHaveBeenCalledTimes(2);
    expect(hairHook).toHaveBeenCalledTimes(3);

    // Stripped Eye_Interior meshes are excluded from morph discovery while Head_Skin + Eyelash remain.
    expect(binding.faceMeshes.map(m => m.name)).toEqual(['Head_Skin', 'Eyelash_Upper_L']);
    expect(binding.primaryFaceMesh.name).toBe('Head_Skin');

    expect(binding.eyeMaterials.left).toBeInstanceOf(RealisticEyeMaterial);
    expect(binding.eyeMaterials.right).toBeInstanceOf(RealisticEyeMaterial);
    expect(binding.targets.leftEyeMaterial).toBe(binding.eyeMaterials.left);
    expect(binding.targets.rightEyeMaterial).toBe(binding.eyeMaterials.right);

    const cornea = binding.meshes.find(m => m.name === 'Eye_Cornea_L')!;
    const tearLine = binding.meshes.find(m => m.name === 'Eye_TearLine')!;
    const caruncle = binding.meshes.find(m => m.name === 'Eye_Caruncle')!;
    const conjunctiva = binding.meshes.find(m => m.name === 'Eye_Conjunctiva')!;
    const eyelash = binding.meshes.find(m => m.name === 'Eyelash_Upper_L')!;
    const hairCombed = binding.meshes.find(m => m.name === 'HairCombed')!;
    const hairFlyaways = binding.meshes.find(m => m.name === 'HairFlyaways')!;

    expect(cornea.material).toBeInstanceOf(MeshPhysicalNodeMaterial);
    expect((cornea.material as MeshPhysicalNodeMaterial).premultipliedAlpha).toBe(false);
    expect((cornea.material as MeshPhysicalNodeMaterial).clearcoat).toBe(0);
    expect((cornea.material as MeshPhysicalNodeMaterial).envMap).toBe(eyeReflection.texture);
    expect(caruncle.material).toBeInstanceOf(MeshPhysicalNodeMaterial);
    expect((caruncle.material as MeshPhysicalNodeMaterial).envMap).toBe(eyeReflection.texture);
    expect(conjunctiva.material).toBeInstanceOf(MeshStandardNodeMaterial);
    expect(binding.eyeMeshes.map(m => m.name)).toEqual(
      expect.arrayContaining(['Eye_Interior_L', 'Eye_Interior_R', 'Eye_Cornea_L', 'Eye_TearLine', 'Eye_Caruncle', 'Eye_Conjunctiva']),
    );
    expect(binding.eyeMeshes.every(m => !m.castShadow)).toBe(true);
    expect(cornea.renderOrder).toBe(1);
    expect(tearLine.renderOrder).toBe(2);
    expect(eyelash.renderOrder).toBe(3);
    expect(eyelash.visible).toBe(true);
    expect(eyelash.material.opacity).toBe(1);
    expect(eyelash.material.depthWrite).toBe(false);
    expect(eyelash.material.forceSinglePass).toBe(true);
    expect(hairCombed.castShadow).toBe(true);
    expect(hairFlyaways.castShadow).toBe(false);

    // Hair hook re-fires on hair alpha mode toggle across all 3 card primitives.
    hairHook.mockClear();
    binding.setHairAlphaMode('alphaHash');
    expect(hairHook).toHaveBeenCalledTimes(3);
    expect(binding.alphaMode).toBe('alphaHash');

    binding.attachResource(extraResource);
    binding.dispose();
    expect(eyeReflection.dispose).toHaveBeenCalledOnce();
    expect(extraResource.dispose).toHaveBeenCalledOnce();
  });

  it('rejects malformed busts or aborted signals and disposes all loaded GPU resources', () => {
    const cases: Array<{ label: string; gltf: () => PortraitGltfSource; match: RegExp; abort?: boolean }> = [
      { label: 'missing hints', gltf: () => buildRealisticGltf({ omitHints: true }), match: /Missing realistic tutor bindings/ },
      { label: 'corrupt arkit', gltf: () => buildRealisticGltf({ corruptArkit: true }), match: /Missing canonical tutor face channels/ },
      { label: 'missing proxy normal', gltf: () => buildRealisticGltf({ omitProxyNormal: true }), match: /Missing hair proxy normal/ },
      { label: 'missing scalp RGBA', gltf: () => buildRealisticGltf({ omitScalpRgba: true }), match: /Missing RGBA scalp coverage/ },
      { label: 'incomplete eye bindings', gltf: () => buildRealisticGltf({ omitRightEye: true }), match: /Incomplete tutor eye bindings/ },
      { label: 'aborted signal', gltf: () => buildRealisticGltf(), match: /aborted/i, abort: true },
    ];

    for (const testCase of cases) {
      const gltf = testCase.gltf();
      const firstMesh = gltf.scene.children.find(c => (c as SkinnedMesh).isSkinnedMesh) as SkinnedMesh;
      const geoDispose = vi.spyOn(firstMesh.geometry, 'dispose');
      const controller = new AbortController();
      if (testCase.abort) controller.abort(new Error('Load aborted'));

      expect(() => bindPortraitBust(gltf, {
        id: 'realistic-female',
        style: 'realistic',
        hairAlphaMode: 'mask',
        createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
        signal: controller.signal,
      }), testCase.label).toThrow(testCase.match);

      expect(geoDispose, testCase.label).toHaveBeenCalled();
    }
  });
});

describe('lifted portrait engine helpers', () => {
  it('resolves portrait quality settings across sculpted, stylized cards, and realistic cards', () => {
    const neko = { style: 'stylized' as const, geometry: { hasHairCards: false } };
    const explorer = { style: 'stylized' as const, geometry: { hasHairCards: true } };
    const realistic = { style: 'realistic' as const, geometry: { hasHairCards: true } };

    expect(resolvePortraitQualitySettings('standard', neko)).toMatchObject({
      alphaMode: 'opaque', useTraa: false, realisticUltra: false, microStrandTier: 'standard', alphaToCoverage: false,
    });
    expect(resolvePortraitQualitySettings('desktop-ultra', neko)).toMatchObject({
      alphaMode: 'opaque', useTraa: false, realisticUltra: false, microStrandTier: 'standard', alphaToCoverage: false,
    });
    expect(resolvePortraitQualitySettings('standard', explorer)).toMatchObject({
      alphaMode: 'mask', useTraa: false, realisticUltra: false, microStrandTier: 'standard', alphaToCoverage: false,
    });
    expect(resolvePortraitQualitySettings('desktop-ultra', explorer)).toMatchObject({
      alphaMode: 'alphaHash', useTraa: true, realisticUltra: false, microStrandTier: 'standard', alphaToCoverage: false,
    });
    expect(resolvePortraitQualitySettings('standard', realistic)).toMatchObject({
      alphaMode: 'mask', useTraa: false, realisticUltra: false, microStrandTier: 'standard', alphaToCoverage: true,
    });
    expect(resolvePortraitQualitySettings('desktop-ultra', realistic)).toMatchObject({
      alphaMode: 'alphaHash', useTraa: true, realisticUltra: true, microStrandTier: 'ultra', alphaToCoverage: false,
    });
  });

  it('calibrates stylized lam-int8 speech frames without mutating input buffers', () => {
    const raw = createEmptyAudioFaceFrame();
    raw.source = 'neural';
    raw.speaking = true;
    raw.energy = 0.6;
    raw.weights[ARKIT_INDEX.jawOpen] = 0.2;
    raw.weights[ARKIT_INDEX.mouthPucker] = 0.2;
    raw.weights[ARKIT_INDEX.mouthFunnel] = 0.2;
    raw.weights[ARKIT_INDEX.mouthClose] = 0.1;
    raw.weights[ARKIT_INDEX.mouthShrugUpper] = 0.3;
    raw.weights[ARKIT_INDEX.mouthLowerDownLeft] = 0.4;
    raw.weights[ARKIT_INDEX.mouthUpperUpRight] = 0.4;
    const snapshot = raw.weights.slice();

    const neko = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, 'stylized-neko/lam-int8');
    const explorer = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, 'stylized-explorer/lam-int8');

    expect(raw.weights).toEqual(snapshot);
    expect(neko.weights[ARKIT_INDEX.jawOpen]).toBeGreaterThan(0.25);
    expect(explorer.weights[ARKIT_INDEX.jawOpen]).toBeGreaterThan(0.24);
    expect(explorer.weights[ARKIT_INDEX.mouthPucker]).toBeGreaterThan(neko.weights[ARKIT_INDEX.mouthPucker]!);
    expect(explorer.weights[ARKIT_INDEX.mouthClose]).toBeCloseTo((0.1 - 0.008) * 1.55, 5);
    expect(neko.weights[ARKIT_INDEX.mouthClose]).toBeCloseTo((0.1 - 0.008) * 1.65, 5);
  });

  it('layers PortraitStudyMotion loops and one-shot gestures without stripping gesture head tracks', () => {
    const { root, bones } = makeRigBones();
    const q = (angle: number) => new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), angle).toArray();
    const idleClip = new AnimationClip('idle', 1, [
      new QuaternionKeyframeTrack('head.quaternion', [0, 1], [...q(0), ...q(0.5)]),
      new QuaternionKeyframeTrack('leftEye.quaternion', [0, 1], [...q(0), ...q(0.3)]),
    ]);
    const talkClip = new AnimationClip('talk', 1, [
      new QuaternionKeyframeTrack('neck.quaternion', [0, 1], [...q(0), ...q(0.4)]),
    ]);
    const nodClip = new AnimationClip('nod', 0.8, [
      new QuaternionKeyframeTrack('head.quaternion', [0, 0.4, 0.8], [...q(0), ...q(0.25), ...q(0)]),
      new QuaternionKeyframeTrack('rightEye.quaternion', [0, 0.8], [...q(0), ...q(0.2)]),
    ]);
    const gltf = { scene: root, animations: [idleClip, talkClip, nodClip] };
    const motion = new PortraitStudyMotion(gltf, bones.head, bones.neck, { realistic: false });
    try {
      // Input AnimationClip tracks are never mutated in place.
      expect(idleClip.tracks).toHaveLength(2);
      expect(nodClip.tracks).toHaveLength(2);

      expect(motion.current).toBe('idle');
      motion.step(0.1, 'idle', true, false);
      expect(motion.current).toBe('talk');
      motion.step(0.5, 'idle', false, false);
      expect(motion.current).toBe('idle');
      motion.step(0.1, 'listen', false, false);
      expect(motion.current).toBe('listen_think');

      motion.play('nod');
      expect(motion.current).toBe('nod');
      motion.step(0.4, 'idle', false, false);
      bones.head.quaternion.identity();
      bones.leftEye.quaternion.identity();
      bones.rightEye.quaternion.identity();
      const vorOut = { pitchRad: 0, yawRad: 0 };
      motion.layerGesture({ leftEye: bones.leftEye, rightEye: bones.rightEye, out: vorOut });
      expect(bones.head.quaternion.angleTo(new Quaternion())).toBeGreaterThan(0.15);
      // VOR gently counter-rotates eyeballs opposite to the head nod pitch to keep gaze anchored.
      expect(bones.leftEye.quaternion.angleTo(new Quaternion())).toBeGreaterThan(0.08);
      expect(bones.rightEye.quaternion.angleTo(new Quaternion())).toBeGreaterThan(0.08);
      expect(vorOut.pitchRad).toBeGreaterThan(0.08);

      motion.step(0.4, 'idle', false, false);
      motion.step(0.1, 'idle', false, false);
      expect(motion.current).toBe('idle');
    } finally {
      motion.dispose();
    }
  });

  it('drives PortraitBustController for stylized resting lip seal and realistic rim-depth quality', () => {
    const pmremSpy = vi.spyOn(PMREMGenerator.prototype, 'fromEquirectangular')
      .mockImplementation((_, target) => target!);
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const rig = new PortraitStudioRig(renderer);
    try {
      // Stylized Neko bust preserves baked 0.20 mouthClose in silence and releases during speech.
      const { root, skeleton, nodes, vrmExtension } = makeRigBones();
      const head = makeSkinnedMesh('Head', new MeshStandardMaterial({ name: 'Avatar', map: makeAlbedoTexture() }), skeleton, { arkit52: true });
      head.morphTargetInfluences![ARKIT_INDEX.mouthClose] = 0.20;
      root.add(head);
      const nekoGltf: PortraitGltfSource = {
        scene: root,
        nodes,
        animations: [new AnimationClip('idle', 1, [])],
        userData: { gltfExtensions: vrmExtension },
      };
      const nekoManifest = {
        id: 'neko-scholar-bust',
        style: 'stylized' as const,
        framing: {
          eyeHeightM: 1.3733, bustCenterY: 1.40014, crownHeightM: 1.600,
          defaultCameraDistM: 1.24938, cameraFovDeg: 22, supportsCatExtras: true,
        },
        geometry: { hasHairCards: false },
      };
      rig.configure(nekoManifest, 340, 400);
      const nekoBinding = bindPortraitBust(nekoGltf, { id: nekoManifest.id, style: 'stylized', hairAlphaMode: 'opaque' });
      const neko = new PortraitBustController(nekoGltf, nekoManifest, nekoBinding);
      try {
        neko.update({ dt: 0, time: 0.5, rig, activity: 'idle', reducedMotion: true, stress: 0, speech: null });
        expect(neko.face.morphTargetInfluences![ARKIT_INDEX.mouthClose]).toBeCloseTo(0.20, 5);

        const spoken = createEmptyAudioFaceFrame();
        spoken.source = 'neural';
        spoken.speaking = true;
        spoken.energy = 0.6;
        spoken.weights[ARKIT_INDEX.jawOpen] = 0.22;
        neko.update({ dt: 0, time: 0.6, rig, activity: 'talk', reducedMotion: true, stress: 0, speech: spoken });
        expect(neko.face.morphTargetInfluences![ARKIT_INDEX.jawOpen]).toBeGreaterThan(0.30);
        expect(neko.face.morphTargetInfluences![ARKIT_INDEX.mouthClose]).toBe(0);
        neko.update({ dt: 1 / 60, time: 0.62, rig, reducedMotion: true, speech: null });
        const closing = neko.face.morphTargetInfluences![ARKIT_INDEX.mouthClose]!;
        expect(closing).toBeGreaterThan(0);
        expect(closing).toBeLessThan(0.2);
        neko.update({ dt: 0.25, time: 0.87, rig, reducedMotion: true, speech: null });
        expect(neko.face.morphTargetInfluences![ARKIT_INDEX.mouthClose]).toBeCloseTo(0.2, 6);
        const aligned = neko.update({ dt: 0, time: 0.8, rig, speech: createVisemeFrame('FF') });
        expect(aligned.weights.jawOpen).toBeCloseTo(0.025, 3);
        expect(aligned.weights.mouthRollLower).toBeCloseTo(0.88);
      } finally {
        neko.dispose();
      }

      // Realistic bust enables speechProfile, rim depth pass in desktop-ultra, and disposes cleanly.
      const realGltf = buildRealisticGltf();
      realGltf.animations = [new AnimationClip('idle', 1, [])];
      const realManifest = {
        id: 'realistic-female',
        style: 'realistic' as const,
        framing: {
          eyeHeightM: 1.585, bustCenterY: 1.494, crownHeightM: 1.720,
          defaultCameraDistM: 0.916, cameraFovDeg: 29.5, supportsCatExtras: false,
        },
        geometry: { hasHairCards: true },
      };
      rig.configure(realManifest, 340, 400);
      const realBinding = bindPortraitBust(realGltf, {
        id: realManifest.id,
        style: 'realistic',
        hairAlphaMode: 'mask',
        createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
      });
      const real = new PortraitBustController(realGltf, realManifest, realBinding);
      try {
        expect(real.real).toBe(true);
        expect(real.speechProfile).toBe('realistic-female/lam-int8');
        const ultraSettings = resolvePortraitQualitySettings('desktop-ultra', realManifest);
        real.applyQuality(ultraSettings, rig);
        expect(real.rimPass?.enabled).toBe(true);
        expect(real.rimPass!.renderTarget.width).toBe(256);
        expect(real.rimPass!.renderTarget.height).toBe(256);
        expect(real.rimPass!.getShaderUniforms().rimDepthMap.image).toMatchObject({ width: 256, height: 256 });
        expect(real.binding.alphaMode).toBe('alphaHash');
        // Include an unrelated opaque object as well as the eyes, lashes and combed shell.
        rig.scene.add(real.root);
        const unrelated = makeSkinnedMesh('Unrelated', new MeshStandardMaterial(), real.face.skeleton);
        rig.scene.add(unrelated);
        const renderedObjects: string[] = [];
        const origRender = renderer.render.bind(renderer);
        let customRenderObj: ((...args: unknown[]) => void) | null = null;
        const setRenderObjSpy = vi.spyOn(renderer, 'setRenderObjectFunction').mockImplementation(fn => {
          customRenderObj = fn as typeof customRenderObj;
        });
        const renderSpy = vi.spyOn(renderer, 'render').mockImplementation(sceneObj => {
          sceneObj.traverse(obj => {
            if ((obj as SkinnedMesh).isSkinnedMesh && customRenderObj) {
              const mesh = obj as SkinnedMesh;
              const renderObjectSpy = vi.spyOn(renderer, 'renderObject').mockImplementation(o => {
                renderedObjects.push(o.name);
              });
              customRenderObj(mesh, sceneObj, real.rimPass!.camera, mesh.geometry, mesh.material, null, null, null, 0);
              renderObjectSpy.mockRestore();
            }
          });
        });
        const getClearDepthSpy = vi.spyOn(renderer, 'getClearDepth').mockReturnValue(1);
        const setClearDepthSpy = vi.spyOn(renderer, 'setClearDepth').mockImplementation(() => {});
        const setRtSpy = vi.spyOn(renderer, 'setRenderTarget').mockImplementation(() => {});
        try {
          expect(real.renderRim(renderer, rig)).toBe(true);
          expect(renderedObjects).toEqual(['Head_Skin', 'Body_Skin']);
          unrelated.position.x += 0.5;
          real.binding.hairCardMeshes[0]!.position.x += 0.01;
          expect(real.renderRim(renderer, rig)).toBe(false);
          expect(renderSpy).toHaveBeenCalledOnce();
          real.face.morphTargetInfluences![ARKIT_INDEX.jawOpen] = 0.2;
          expect(real.renderRim(renderer, rig)).toBe(true);
          expect(renderSpy).toHaveBeenCalledTimes(2);
        } finally {
          unrelated.removeFromParent();
          unrelated.geometry.dispose();
          (unrelated.material as MeshStandardMaterial).dispose();
          setRenderObjSpy.mockRestore();
          renderSpy.mockRestore();
          getClearDepthSpy.mockRestore();
          setClearDepthSpy.mockRestore();
          setRtSpy.mockRestore();
          void origRender;
        }
        const pose = real.update({ dt: 0, time: 0.2, rig, activity: 'idle', reducedMotion: true, stress: 0, speech: null });
        expect(pose.weights.mouthSmileLeft).toBeCloseTo(0.045, 5);
        rig.orbit.set(0.24, 0);
        rig.update(0.016, 0.25, true);
        const live = real.update({ dt: 0, time: 1.1, rig, speech: createVisemeFrame('ih') });
        expect(live.weights.mouthStretchRight).toBeCloseTo(0.26);
        expect(live.weights.mouthSmileRight).toBeCloseTo(0.38);
        expect(live.pupilScale).not.toBe(1);
        expect(real.binding.eyeMaterials.left!.uPupilScale.value).toBe(live.pupilScale);
        expect(real.binding.eyeMaterials.right!.uPupilScale.value).toBe(live.pupilScale);
        expect(real.binding.eyeMaterials.left!.uGazePitch.value).toBe(live.leftEyePitchRad);
        expect(real.binding.eyeMaterials.left!.uGazeYaw.value).toBe(live.leftEyeYawRad);
        // Eye envMapRotation tracks studio orbit rotation so corneal catchlights stay anchored to lights.
        expect(real.binding.eyeMaterials.leftCornea!.envMapRotation.y).toBeCloseTo(rig.scene.environmentRotation.y);
        expect(real.binding.eyeMaterials.caruncle!.envMapRotation.y).toBeCloseTo(rig.scene.environmentRotation.y);
        real.update({ dt: 0.1, time: 1.2, rig, paused: true });
        expect(real.binding.eyeMaterials.left!.uPupilScale.value).toBe(1);
        const firstRimPass = real.rimPass!;
        const stdSettings = resolvePortraitQualitySettings('standard', realManifest);
        real.applyQuality(stdSettings, rig);
        expect(real.rimPass).toBeUndefined();
        expect(firstRimPass.disposed).toBe(false);
        expect(firstRimPass.renderTarget.width).toBe(1);
        expect(firstRimPass.renderTarget.height).toBe(1);
        expect(real.binding.alphaToCoverage).toBe(true);
        // Returning to desktop-ultra reuses the parked rim pass and restores 256x256 with identical TextureNode cache key.
        const skinKeyAfterStd = real.binding.skinMaterials[0]!.customProgramCacheKey();
        real.applyQuality(ultraSettings, rig);
        expect(real.rimPass).toBe(firstRimPass);
        expect(firstRimPass.renderTarget.width).toBe(256);
        expect(firstRimPass.renderTarget.height).toBe(256);
        const skinKeyUltra1 = real.binding.skinMaterials[0]!.customProgramCacheKey();
        expect(skinKeyUltra1).not.toBe(skinKeyAfterStd);
        real.applyQuality(stdSettings, rig);
        expect(real.binding.skinMaterials[0]!.customProgramCacheKey()).toBe(skinKeyAfterStd);
        const cardMesh = real.binding.hairCardMeshes.find(m => m.name === 'HairCombed')!;
        const stdHairMat = cardMesh.material as AvatarHairMaterial;
        const stdHairVersion = stdHairMat.version;
        real.applyQuality(ultraSettings, rig);
        expect(real.binding.skinMaterials[0]!.customProgramCacheKey()).toBe(skinKeyUltra1);
        const ultraHairMat = cardMesh.material as AvatarHairMaterial;
        const ultraHairVersion = ultraHairMat.version;
        expect(ultraHairMat).not.toBe(stdHairMat);
        expect(ultraHairMat.map).toBe(stdHairMat.map);
        // Subsequent warm toggles swap between cached lean mask and alphaHash materials (0 version bumps).
        real.applyQuality(stdSettings, rig);
        expect(cardMesh.material).toBe(stdHairMat);
        expect(stdHairMat.version).toBe(stdHairVersion);
        real.applyQuality(ultraSettings, rig);
        expect(cardMesh.material).toBe(ultraHairMat);
        expect(ultraHairMat.version).toBe(ultraHairVersion);
      } finally {
        real.dispose();
      }

      // createPortraitUltraPass runs tone mapping before RCAS (outputColorTransform = false) and disposes cleanly.
      const ultraPass = createPortraitUltraPass(renderer, rig);
      expect(ultraPass.forward.hasVelocity).toBe(true);
      expect(ultraPass.forward.velocityNode!.value).toMatchObject({ format: RGFormat, type: HalfFloatType });
      expect(ultraPass.pipeline.outputColorTransform).toBe(false);
      expect(ultraPass.realistic.value).toBe(false);
      expect('activate' in ultraPass).toBe(false);
      ultraPass.realistic.value = true;
      expect(ultraPass.realistic.value).toBe(true);
      ultraPass.setActive(false);
      ultraPass.setActive(true);
      ultraPass.reset();
      expect(ultraPass.forward.scenePass.renderTarget.width).toBe(1);
      expect(ultraPass.forward.scenePass.renderTarget.height).toBe(1);
      ultraPass.setActive(true);
      ultraPass.dispose();
    } finally {
      rig.dispose();
      pmremSpy.mockRestore();
    }
  });

  it('reads Three.js r188 GPUTimer frame/rim timings, supports overlapping async readbacks, and degrades cleanly on failure', async () => {
    const noTimestampRenderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    Object.assign(noTimestampRenderer, { hasFeature: () => false });
    const disabled = new PortraitGpuTimings(noTimestampRenderer);
    expect(disabled.metrics()).toEqual({
      gpuFrameTimingAvailable: false,
      gpuFrameSamples: 0,
      gpuFrameLastMs: null,
      gpuFrameAvgMs: null,
      gpuFrameMedianMs: null,
      gpuFrameP95Ms: null,
      rimDepthPassLastMs: null,
    });

    type PendingTimer = { resolve: (sample: GpuTimerSample | null) => void; reject: (err: Error) => void };
    const createdTimers: Array<{ begin: ReturnType<typeof vi.fn>; queue: PendingTimer[] }> = [];
    const createTimer = (): GpuTimerLike => {
      const queue: PendingTimer[] = [];
      let active = false;
      const begin = vi.fn(() => {
        if (active) throw new Error('already active');
        active = true;
      });
      createdTimers.push({ begin, queue });
      return {
        begin,
        end: () => {
          if (!active) throw new Error('not active');
          active = false;
          return new Promise<GpuTimerSample | null>((resolve, reject) => {
            queue.push({ resolve, reject });
          });
        },
      };
    };

    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    Object.assign(renderer, {
      hasFeature: (name: string) => name === 'timestamp-query',
    });

    const timings = new PortraitGpuTimings(renderer, { createTimer });
    expect(createdTimers).toHaveLength(2);
    const frameStub = createdTimers[0]!;
    const rimStub = createdTimers[1]!;

    // Frame 1 with explicit rim pass timing + Frame 2 overlapping before Frame 1 resolves.
    timings.startFrame();
    timings.startRimPass();
    timings.finishRimPass();
    timings.finishFrame(true);

    timings.startFrame();
    timings.finishFrame(false);

    expect(frameStub.queue).toHaveLength(2);
    expect(rimStub.queue).toHaveLength(1);

    rimStub.queue.shift()!.resolve({ start: 1.0, end: 1.5, delta: 0.5 });
    frameStub.queue.shift()!.resolve({ start: 1.0, end: 3.5, delta: 2.5 });
    await Promise.resolve();
    frameStub.queue.shift()!.resolve({ start: 10.0, end: 14.5, delta: 4.5 });
    await timings.pending;

    expect(timings.metrics()).toEqual({
      gpuFrameTimingAvailable: true,
      gpuFrameSamples: 2,
      gpuFrameLastMs: 4.5,
      gpuFrameAvgMs: 3.5,
      gpuFrameMedianMs: 3.5,
      gpuFrameP95Ms: 4.5,
      rimDepthPassLastMs: 0,
    });

    // Rim pass measurement is recorded cleanly when rimDrawn is true.
    timings.startFrame();
    timings.startRimPass();
    timings.finishRimPass();
    timings.finishFrame(true);
    rimStub.queue.shift()!.resolve({ start: 20.0, end: 20.6, delta: 0.6 });
    frameStub.queue.shift()!.resolve({ start: 20.0, end: 23.0, delta: 3.0 });
    await timings.pending;
    expect(timings.metrics().rimDepthPassLastMs).toBeCloseTo(0.6, 6);

    // reset() discards stale in-flight readbacks from before an avatar/quality switch.
    timings.startFrame();
    timings.finishFrame(false);
    timings.reset();
    frameStub.queue.shift()!.resolve({ start: 30.0, end: 39.0, delta: 9.0 });
    await timings.pending;
    expect(timings.metrics().gpuFrameSamples).toBe(0);
    expect(timings.metrics().gpuFrameLastMs).toBeNull();

    // Readback rejection disables timing instead of reporting stale values.
    timings.startFrame();
    timings.finishFrame(false);
    frameStub.queue.shift()!.reject(new Error('device lost'));
    await timings.pending;
    expect(timings.metrics()).toMatchObject({
      gpuFrameTimingAvailable: false,
      gpuFrameSamples: 0,
      gpuFrameLastMs: null,
      gpuFrameAvgMs: null,
      rimDepthPassLastMs: null,
    });
  });

  it('pre-widens unnormalized 8/16-bit integer vertex attributes at bind time for stable WebGPU cache keys', () => {
    const gltf = buildRealisticGltf();
    const head = gltf.scene.getObjectByName('Head_Skin') as SkinnedMesh;
    head.geometry.setAttribute('skinIndex', new Uint8BufferAttribute([0, 1, 2, 3, 1, 0, 0, 0, 2, 0, 0, 0], 4));
    head.geometry.setAttribute('skinWeight', new BufferAttribute(new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0]), 4, true));
    head.geometry.setAttribute('customSigned', new Int16BufferAttribute([-2, 3, 4], 1));
    const interleaved = new InterleavedBuffer(new Uint16Array([1, 2, 3, 4, 5, 6]), 2);
    head.geometry.setAttribute('customInterleaved', new InterleavedBufferAttribute(interleaved, 2, 0));

    const eyeTex = new Texture();
    const binding = bindPortraitBust(gltf, {
      id: 'realistic-female',
      style: 'realistic',
      hairAlphaMode: 'mask',
      createEyeReflection: () => ({ texture: eyeTex, dispose: () => {} }),
    });
    try {
      const skinIndex = head.geometry.getAttribute('skinIndex') as BufferAttribute;
      expect(skinIndex.array).toBeInstanceOf(Uint32Array);
      expect(Array.from(skinIndex.array)).toEqual([0, 1, 2, 3, 1, 0, 0, 0, 2, 0, 0, 0]);
      // Normalized attributes (e.g. UNORM8 skinWeight) and interleaved attributes stay untouched.
      const skinWeight = head.geometry.getAttribute('skinWeight') as BufferAttribute;
      expect(skinWeight.array).toBeInstanceOf(Uint8Array);
      expect(skinWeight.normalized).toBe(true);
      const signed = head.geometry.getAttribute('customSigned') as BufferAttribute;
      expect(signed.array).toBeInstanceOf(Int32Array);
      expect(Array.from(signed.array)).toEqual([-2, 3, 4]);
      const interleavedAttr = head.geometry.getAttribute('customInterleaved') as InterleavedBufferAttribute;
      expect(interleavedAttr.data.array).toBeInstanceOf(Uint16Array);
    } finally {
      binding.dispose();
      eyeTex.dispose();
    }
  });

  it('exposes the Three-free ./speech subpath entry cleanly', () => {
    expect(typeof speechEntry.AudioFaceDsp).toBe('function');
    expect(typeof speechEntry.NeuralFaceClient).toBe('function');
    expect(typeof speechEntry.createEmptyAudioFaceFrame).toBe('function');
    expect(typeof speechEntry.blendAudioFaceFrames).toBe('function');
    expect(speechEntry.ARKIT_COUNT).toBe(52);
  });
});
