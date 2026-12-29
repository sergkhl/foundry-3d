import { describe, expect, it, vi } from 'vitest';
import {
  AmbientLight, AnimationClip, Bone, BufferGeometry, Color, DirectionalLight, DoubleSide,
  Float32BufferAttribute, Group, HemisphereLight, LinearSRGBColorSpace, Mesh, MeshStandardMaterial,
  PMREMGenerator, PerspectiveCamera, PlaneGeometry, RGBAFormat, SRGBColorSpace, Scene, Skeleton,
  SkinnedMesh, Texture, Uint16BufferAttribute, UnsignedByteType, Vector3, WGSLNodeBuilder, WebGPURenderer,
  type Material, type Node,
} from 'three/webgpu';
import { lights } from 'three/tsl';
import {
  ARKIT_COUNT, ARKIT_INDEX as I, ARKIT_NAMES, AvatarHairMaterial,
  DEFAULT_MICRO_STRAND_COLORS, DEFAULT_PORTRAIT_APPEARANCE, DEFAULT_PORTRAIT_EYE_PALETTE,
  DEFAULT_REALISTIC_SPEECH_THRESHOLDS, DEFAULT_STYLIZED_SPEECH_THRESHOLDS,
  MicroStrandRibbons, PortraitBustController, PortraitStudioRig,
  RealisticEyeMaterial, SPEECH_CALIBRATION_PROFILES,
  bindPortraitBust, calibrateSpeechFrame, compressSpeechAperture, constrainMouth,
  createEmptyAudioFaceFrame, createRealisticCaruncleMaterial, createRealisticConjunctivaMaterial,
  createRealisticCorneaMaterial, createRealisticEyeInteriorMaterial, createTestMicroStrandData,
  effectiveMouthAperture, extractPortraitAppearance, parsePortraitSpeechCalibration,
  resolveSpeechCalibration,
  type MicroStrandColorPalette, type PortraitAppearanceConfig, type PortraitBindingHints,
  type PortraitGltfSource, type SpeechCalibrationProfile,
} from '../index.ts';

function compileShader(input: Material | Mesh) {
  const mesh = input instanceof Mesh ? input : new Mesh(new PlaneGeometry(), input);
  const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
  Object.assign(renderer, { hasFeature: () => false, _bindings: { getSharedBindGroup: (g: unknown) => g } });
  Object.assign(renderer.backend, { renderer });
  const camera = new PerspectiveCamera();
  const scene = new Scene();
  const lightsNode = lights([new DirectionalLight(), new AmbientLight(), new HemisphereLight()]);
  const builder = new WGSLNodeBuilder(mesh, renderer) as WGSLNodeBuilder & {
    getUniformBufferLimit(): number;
    build(): void;
    vertexShader: string;
    fragmentShader: string;
    uniforms: { fragment: { name: string; node: Node }[] };
  };
  Object.assign(builder, { getUniformBufferLimit: () => 65536, scene, lightsNode, camera });
  builder.build();
  expect(builder.vertexShader + builder.fragmentShader).not.toMatch(/NaN|Infinity|undefined/);
  return {
    vertex: builder.vertexShader,
    fragment: builder.fragmentShader,
    binding: (name: string) => builder.uniforms.fragment.find(u => u.name === name)?.node,
  };
}

function makeAlbedoTexture(): Texture {
  const tex = new Texture();
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.colorSpace = SRGBColorSpace;
  return tex;
}

function makeLinearTexture(): Texture {
  const tex = new Texture();
  tex.format = RGBAFormat;
  tex.type = UnsignedByteType;
  tex.colorSpace = LinearSRGBColorSpace;
  tex.premultiplyAlpha = false;
  return tex;
}

function makeSkinnedHead(): SkinnedMesh {
  const geometry = new BufferGeometry();
  geometry.setIndex([0, 1, 2]);
  geometry.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  geometry.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  geometry.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
  const head = new SkinnedMesh(geometry);
  const bones = [new Bone(), new Bone()];
  head.add(...bones);
  head.bind(new Skeleton(bones));
  return head;
}

function makeRealisticPortraitGltf(options: {
  id?: string;
  sceneExtras?: Record<string, unknown>;
  hintOverrides?: Partial<PortraitBindingHints>;
  rootUserData?: Record<string, unknown>;
} = {}): { gltf: PortraitGltfSource; textures: Texture[] } {
  const textures: Texture[] = [];
  const trackTex = (tex: Texture) => {
    textures.push(tex);
    return tex;
  };
  const root = new Group();
  if (options.rootUserData) Object.assign(root.userData, options.rootUserData);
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

  const makeMesh = (
    name: string,
    material: MeshStandardMaterial,
    opts: { arkit52?: boolean; proxyNormal?: boolean; rgbaColor?: boolean; skinWeights?: boolean } = {},
  ) => {
    const geo = new BufferGeometry();
    geo.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
    geo.setAttribute('normal', new Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    geo.setAttribute('uv', new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
    if (opts.skinWeights) {
      geo.setAttribute('skinIndex', new Uint16BufferAttribute([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
      geo.setAttribute('skinWeight', new Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], 4));
    }
    if (opts.proxyNormal) {
      geo.setAttribute('_proxy_normal', new Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
    }
    if (opts.rgbaColor) {
      geo.setAttribute('color', new Float32BufferAttribute([1, 1, 1, 0.8, 1, 1, 1, 0.5, 1, 1, 1, 0.2], 4));
    }
    const mesh = new SkinnedMesh(geo, material);
    mesh.name = name;
    mesh.bind(skeleton);
    if (opts.arkit52) {
      mesh.morphTargetDictionary = Object.fromEntries(ARKIT_NAMES.map((k, idx) => [k, idx]));
      mesh.morphTargetInfluences = new Array<number>(ARKIT_COUNT).fill(0);
    }
    return mesh;
  };

  const headSkin = makeMesh('Head_Skin', new MeshStandardMaterial({
    name: 'Skin',
    color: new Color(0xffffff),
    roughness: 0.5,
    metalness: 0,
    map: trackTex(makeAlbedoTexture()),
    normalMap: trackTex(makeLinearTexture()),
    roughnessMap: trackTex(makeLinearTexture()),
    aoMapIntensity: 0.8,
  }), { arkit52: true, skinWeights: true });

  const eyeLMat = new MeshStandardMaterial({ name: 'Eye_Interior_L', roughness: 0.18, map: trackTex(makeAlbedoTexture()) });
  eyeLMat.userData = { gazeBone: 'leftEye' };
  const eyeL = makeMesh('Eye_Interior_L', eyeLMat);

  const eyeRMat = new MeshStandardMaterial({ name: 'Eye_Interior_R', roughness: 0.18, map: trackTex(makeAlbedoTexture()) });
  eyeRMat.userData = { gazeBone: 'rightEye' };
  const eyeR = makeMesh('Eye_Interior_R', eyeRMat);

  const corneaLMat = new MeshStandardMaterial({ name: 'Eye_Cornea_L', opacity: 0.06, transparent: true, roughness: 0.02 });
  corneaLMat.userData = { gazeBone: 'leftEye', ior: 1.376 };
  const corneaL = makeMesh('Eye_Cornea_L', corneaLMat);

  const corneaRMat = new MeshStandardMaterial({ name: 'Eye_Cornea_R', opacity: 0.06, transparent: true, roughness: 0.02 });
  corneaRMat.userData = { gazeBone: 'rightEye', ior: 1.376 };
  const corneaR = makeMesh('Eye_Cornea_R', corneaRMat);

  const tearMat = new MeshStandardMaterial({ name: 'Eye_TearLine', opacity: 0.15, transparent: true, roughness: 0.03 });
  tearMat.userData = { ior: 1.336 };
  const tearLine = makeMesh('Eye_TearLine', tearMat);

  const caruncle = makeMesh('Eye_Caruncle', new MeshStandardMaterial({
    name: 'Eye_Caruncle', color: new Color(0.455, 0.247, 0.232), roughness: 0.24,
  }));
  const conjunctiva = makeMesh('Eye_Conjunctiva', new MeshStandardMaterial({
    name: 'Eye_Conjunctiva', color: new Color(0.54, 0.515, 0.555), roughness: 0.45,
  }));

  const hairScalp = makeMesh('HairScalp', new MeshStandardMaterial({
    name: 'HairScalp',
    color: new Color(0xffffff),
    map: trackTex(makeAlbedoTexture()),
    normalMap: trackTex(makeLinearTexture()),
    aoMap: trackTex(makeLinearTexture()),
    alphaTest: 0.38,
    vertexColors: true,
    side: DoubleSide,
  }), { proxyNormal: true, rgbaColor: true });

  const hairCombed = makeMesh('HairCombed', new MeshStandardMaterial({
    name: 'HairCombed',
    color: new Color(0xffffff),
    map: trackTex(makeAlbedoTexture()),
    normalMap: trackTex(makeLinearTexture()),
    aoMap: trackTex(makeLinearTexture()),
    alphaTest: 0.25,
    side: DoubleSide,
  }), { proxyNormal: true });

  const hairBaby = makeMesh('HairBaby', new MeshStandardMaterial({
    name: 'HairBaby',
    color: new Color(0xffffff),
    map: trackTex(makeAlbedoTexture()),
    normalMap: trackTex(makeLinearTexture()),
    aoMap: trackTex(makeLinearTexture()),
    alphaTest: 0.25,
    side: DoubleSide,
  }), { proxyNormal: true });

  const hairFlyaways = makeMesh('HairFlyaways', new MeshStandardMaterial({
    name: 'HairFlyaways',
    color: new Color(0xffffff),
    map: trackTex(makeAlbedoTexture()),
    normalMap: trackTex(makeLinearTexture()),
    aoMap: trackTex(makeLinearTexture()),
    alphaTest: 0.25,
    side: DoubleSide,
  }), { proxyNormal: true });

  const upperLash = makeMesh('Eyelash_Upper_L', new MeshStandardMaterial({
    name: 'Eyelash_Upper_L', transparent: true, side: DoubleSide,
  }));
  const lowerLash = makeMesh('Eyelash_Lower_L', new MeshStandardMaterial({
    name: 'Eyelash_Lower_L', transparent: true, side: DoubleSide,
  }));
  const eyebrow = makeMesh('Eyebrow_L', new MeshStandardMaterial({
    name: 'Eyebrow_L', color: new Color('#776655'), transparent: true, side: DoubleSide,
  }));

  root.add(
    headSkin, eyeL, eyeR, corneaL, corneaR, tearLine, caruncle, conjunctiva,
    hairScalp, hairCombed, hairBaby, hairFlyaways, upperLash, lowerLash, eyebrow,
  );

  const hints: PortraitBindingHints = {
    id: options.id ?? 'realistic-female',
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
      materials: ['HairScalp', 'HairCombed', 'HairBaby', 'HairFlyaways'],
      threeAttribute: '_proxy_normal',
      bindAs: 'proxyNormal',
      shadowCasters: ['HairCombed'],
    },
    ...options.hintOverrides,
  };

  return {
    gltf: {
      scene: root,
      nodes,
      animations: [new AnimationClip('idle', 1, [])],
      userData: { gltfExtensions: vrmExtension },
      parser: {
        json: {
          scenes: [{ extras: { foundryTutorBust: hints, ...(options.sceneExtras ?? {}) } }],
          extensions: vrmExtension,
        },
      },
    },
    textures,
  };
}

const ESPRESSO_MICRO_STRANDS: MicroStrandColorPalette = {
  upperLashHex: '#0b0807',
  lowerLashHex: '#18110e',
  browHex: '#281b15',
  hairlineHex: '#2e1d16',
  flyawayHex: '#3d281f',
  transmittedTint: [0.68, 0.39, 0.25],
};

const AUBURN_MICRO_STRANDS: MicroStrandColorPalette = {
  upperLashHex: '#120b09',
  lowerLashHex: '#211511',
  browHex: '#4f291c',
  hairlineHex: '#6c321f',
  flyawayHex: '#8a432a',
  transmittedTint: [1.35, 0.62, 0.34],
};

describe('MicroStrandRibbons live color uniforms', () => {
  it('initializes exact shipping blonde defaults and binds all six GPU uniforms without shader recompiles', () => {
    expect(DEFAULT_MICRO_STRAND_COLORS).toEqual({
      upperLashHex: '#140E0C',
      lowerLashHex: '#221915',
      browHex: '#68594B',
      hairlineHex: '#bc9466',
      flyawayHex: '#d7b788',
      transmittedTint: [1.25, 0.83, 0.53],
    });

    const source = makeSkinnedHead();
    const ribbons = new MicroStrandRibbons({ source, data: createTestMicroStrandData(32) });
    try {
      expect(ribbons.colors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
      expect(ribbons.colorUniforms.uUpperLashColor.value).toEqual(new Color('#140E0C'));
      expect(ribbons.colorUniforms.uLowerLashColor.value).toEqual(new Color('#221915'));
      expect(ribbons.colorUniforms.uBrowColor.value).toEqual(new Color('#68594B'));
      expect(ribbons.colorUniforms.uHairlineColor.value).toEqual(new Color('#bc9466'));
      expect(ribbons.colorUniforms.uFlyawayColor.value).toEqual(new Color('#d7b788'));
      expect(ribbons.colorUniforms.uTransmittedTint.value).toEqual(new Vector3(1.25, 0.83, 0.53));

      const compiled = compileShader(ribbons.mesh);
      for (const key of [
        'uUpperLashColor', 'uLowerLashColor', 'uBrowColor',
        'uHairlineColor', 'uFlyawayColor', 'uTransmittedTint',
      ] as const) {
        expect(compiled.binding(key)).toBe(ribbons.colorUniforms[key]);
      }

      const initialVersion = ribbons.mesh.material.version;
      ribbons.setColors(ESPRESSO_MICRO_STRANDS);
      expect(ribbons.colors).toEqual(ESPRESSO_MICRO_STRANDS);
      expect(ribbons.colorUniforms.uUpperLashColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.upperLashHex));
      expect(ribbons.colorUniforms.uLowerLashColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.lowerLashHex));
      expect(ribbons.colorUniforms.uBrowColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.browHex));
      expect(ribbons.colorUniforms.uHairlineColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.hairlineHex));
      expect(ribbons.colorUniforms.uFlyawayColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.flyawayHex));
      expect(ribbons.colorUniforms.uTransmittedTint.value).toEqual(new Vector3(0.68, 0.39, 0.25));
      expect(ribbons.mesh.material.version).toBe(initialVersion);

      ribbons.setColors(AUBURN_MICRO_STRANDS);
      expect(ribbons.colors).toEqual(AUBURN_MICRO_STRANDS);
      expect(ribbons.colorUniforms.uHairlineColor.value).toEqual(new Color(AUBURN_MICRO_STRANDS.hairlineHex));
      expect(ribbons.colorUniforms.uFlyawayColor.value).toEqual(new Color(AUBURN_MICRO_STRANDS.flyawayHex));
      expect(ribbons.colorUniforms.uTransmittedTint.value).toEqual(new Vector3(1.35, 0.62, 0.34));
      expect(ribbons.mesh.material.version).toBe(initialVersion);

      // Invalid values are ignored cleanly without corrupting live GPU state.
      ribbons.setColors({ browHex: 'not-a-hex', transmittedTint: [-1, Number.NaN, 0.5] });
      expect(ribbons.colors.browHex).toBe(AUBURN_MICRO_STRANDS.browHex);
      expect(ribbons.colors.transmittedTint).toEqual(AUBURN_MICRO_STRANDS.transmittedTint);

      ribbons.resetColors();
      expect(ribbons.colors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
      expect(ribbons.colorUniforms.uUpperLashColor.value).toEqual(new Color('#140E0C'));
      expect(ribbons.colorUniforms.uHairlineColor.value).toEqual(new Color('#bc9466'));
      expect(ribbons.colorUniforms.uFlyawayColor.value).toEqual(new Color('#d7b788'));
      expect(ribbons.colorUniforms.uTransmittedTint.value).toEqual(new Vector3(1.25, 0.83, 0.53));
      expect(ribbons.mesh.material.version).toBe(initialVersion);
    } finally {
      ribbons.dispose();
    }
  });

  it('accepts initial partial colors in MicroStrandRibbonOptions', () => {
    const source = makeSkinnedHead();
    const ribbons = new MicroStrandRibbons({
      source,
      data: createTestMicroStrandData(16),
      colors: { browHex: '#2f1f18', hairlineHex: '#35221a' },
    });
    try {
      expect(ribbons.colors.browHex).toBe('#2f1f18');
      expect(ribbons.colors.hairlineHex).toBe('#35221a');
      expect(ribbons.colors.upperLashHex).toBe(DEFAULT_MICRO_STRAND_COLORS.upperLashHex);
      expect(ribbons.colors.flyawayHex).toBe(DEFAULT_MICRO_STRAND_COLORS.flyawayHex);
    } finally {
      ribbons.dispose();
    }
  });
});

describe('extractPortraitAppearance parser', () => {
  it('falls back to exact shipping defaults when manifest, gltfJson and root omit appearance fields', () => {
    const extracted = extractPortraitAppearance({});
    expect(extracted.microStrandColors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
    expect(extracted.eyePalette).toEqual(DEFAULT_PORTRAIT_APPEARANCE.eyePalette);
    expect(extracted.lipWetStrength).toBe(0.14);
    expect(extracted.lipWetRoughness).toBe(0.36);
    expect(extracted.hairTintHex).toBeUndefined();
    expect(extracted.hairCalibration).toBeUndefined();
    expect(extracted.speechCalibration).toBeUndefined();
  });

  it('merges root userData, GLB extras and manifest appearance with deterministic precedence and sanitization', () => {
    const root = new Group();
    root.userData = {
      appearance: {
        hairTintHex: '#111111',
        microStrandColors: { browHex: '#222222', flyawayHex: '#333333' },
        eyePalette: { irisTintHex: '#445566', limbalDarken: 0.5 },
        speechCalibration: { gains: { jawOpen: 2.1, mouthPucker: 3.5 }, aperture: { maxJaw: 0.42 } },
      },
    };
    const gltfJson = {
      scenes: [{
        extras: {
          foundryTutorBust: {
            hair: { tintHex: '#261812', calibration: { specSharpness: 140 } },
            microStrands: { colors: { hairlineHex: '#2e1d16' } },
            eyes: { palette: { scleraTintHex: '#f1e7dd' } },
          },
          portraitAppearance: {
            eyePalette: { irisTintHex: '#7a5230', irisSssStrength: 0.62 },
            lipWetStrength: 0.22,
          },
        },
      }],
    };
    const manifest = {
      id: 'brunette-tutor',
      style: 'realistic',
      appearance: {
        hairTintHex: '#5c2818',
        microStrandColors: { flyawayHex: '#8a432a', browHex: 'invalid-color' },
        speechCalibration: { aperture: { maxJaw: 0.39 } },
      },
      portraitAppearance: {
        lipWetRoughness: 0.28,
      },
    };

    const parsed = extractPortraitAppearance({ manifest, gltfJson, root });
    expect(parsed.hairTintHex).toBe('#5c2818');
    expect(parsed.hairCalibration).toEqual({ specSharpness: 140 });
    expect(parsed.microStrandColors).toEqual({
      ...DEFAULT_MICRO_STRAND_COLORS,
      browHex: '#222222',
      hairlineHex: '#2e1d16',
      flyawayHex: '#8a432a',
    });
    expect(parsed.eyePalette).toMatchObject({
      irisTintHex: '#7a5230',
      scleraTintHex: '#f1e7dd',
      limbalDarken: 0.5,
      irisSssStrength: 0.62,
    });
    expect(parsed.speechCalibration).toEqual({
      gains: { jawOpen: 2.1, mouthPucker: 3.5 },
      aperture: { maxJaw: 0.39 },
    });
    expect(parsed.lipWetStrength).toBe(0.22);
    expect(parsed.lipWetRoughness).toBe(0.28);
  });
});

describe('RealisticEyeMaterial and wet eye uniforms', () => {
  it('exposes live iris tint, caustic tint, cornea specular, caruncle and conjunctiva uniforms with zero texture cloning', () => {
    const map = makeAlbedoTexture();
    const cloneSpy = vi.spyOn(map, 'clone');
    const eye = createRealisticEyeInteriorMaterial({ map });
    const cornea = createRealisticCorneaMaterial();
    const caruncle = createRealisticCaruncleMaterial();
    const conjunctiva = createRealisticConjunctivaMaterial();
    try {
      expect(eye.uIrisTint.value).toEqual(new Color('#ffffff'));
      expect(eye.uIrisCausticTint.value).toEqual(new Vector3(1.16, 1.01, 0.84));
      expect(cornea.uSpecularIntensity.value).toBe(1.0);
      expect(caruncle.uCaruncleColor.value).toBe(caruncle.color);
      expect(conjunctiva.uIvoryColor.value).toEqual(new Color(DEFAULT_PORTRAIT_EYE_PALETTE.conjunctivaIvoryHex));
      expect(conjunctiva.uRecessColor.value).toEqual(new Color(DEFAULT_PORTRAIT_EYE_PALETTE.conjunctivaRecessHex));

      const eyeCode = compileShader(eye);
      expect(eyeCode.binding('uIrisTint')).toBe(eye.uIrisTint);
      expect(eyeCode.binding('uIrisCausticTint')).toBe(eye.uIrisCausticTint);
      const corneaCode = compileShader(cornea);
      expect(corneaCode.binding('uSpecularIntensity')).toBe(cornea.uSpecularIntensity);
      const caruncleCode = compileShader(caruncle);
      expect(caruncleCode.binding('uCaruncleColor')).toBe(caruncle.uCaruncleColor);
      const conjCode = compileShader(conjunctiva);
      expect(conjCode.binding('uIvoryColor')).toBe(conjunctiva.uIvoryColor);
      expect(conjCode.binding('uRecessColor')).toBe(conjunctiva.uRecessColor);
      expect(conjCode.binding('uConjunctivaRoughness')).toBe(conjunctiva.uConjunctivaRoughness);

      const eyeVer = eye.version;
      eye.applyEyePalette({
        irisTintHex: '#8a5c38',
        scleraTintHex: '#f5ece4',
        limbalDarken: 0.52,
        irisSssStrength: 0.64,
        irisCausticTint: [1.3, 0.92, 0.62],
        scleraRoughness: 0.14,
        upperLidShadow: 0.72,
        lowerLidShadow: 0.19,
      });
      expect(eye.uIrisTint.value).toEqual(new Color('#8a5c38'));
      expect(eye.uScleraTint.value).toEqual(new Color('#f5ece4'));
      expect(eye.uLimbalDarken.value).toBeCloseTo(0.52);
      expect(eye.uIrisSssStrength.value).toBeCloseTo(0.64);
      expect(eye.uIrisCausticTint.value).toEqual(new Vector3(1.3, 0.92, 0.62));
      expect(eye.uEyeRoughness.value).toBeCloseTo(0.14);
      expect(eye.version).toBe(eyeVer);

      const cloned = eye.clone();
      expect(cloned.map).toBe(map);
      expect(cloned.uIrisTint.value).toEqual(new Color('#8a5c38'));
      cloned.uIrisTint.value.set('#336699');
      expect(eye.uIrisTint.value).toEqual(new Color('#8a5c38'));
      cloned.dispose();
      expect(cloneSpy).not.toHaveBeenCalled();
    } finally {
      eye.dispose();
      cornea.dispose();
      caruncle.dispose();
      conjunctiva.dispose();
      map.dispose();
    }
  });
});

describe('data-driven speechCalibration', () => {
  it('preserves exact built-in profiles and drives custom gains, apertures and thresholds from extras', () => {
    for (const profile of Object.keys(SPEECH_CALIBRATION_PROFILES) as SpeechCalibrationProfile[]) {
      const resolved = resolveSpeechCalibration(profile);
      const spec = SPEECH_CALIBRATION_PROFILES[profile];
      expect(resolved.archetype).toBe(spec.archetype);
      expect(resolved.gains).toEqual(spec.gains);
      expect(resolved.aperture).toEqual(spec.aperture);
      expect(resolved.thresholds).toEqual(
        spec.archetype === 'realistic' ? DEFAULT_REALISTIC_SPEECH_THRESHOLDS : DEFAULT_STYLIZED_SPEECH_THRESHOLDS,
      );
    }

    const parsed = parsePortraitSpeechCalibration({
      profile: 'realistic-female/lam-int8',
      gains: { jawOpen: 1.5, mouthPucker: 2.0 },
      aperture: { maxJaw: 0.30, maxFunnel: 0.22, maxAperture: 0.38 },
      thresholds: { energyFloor: 0.8, jawNoiseFloor: 0.01 },
    });
    expect(parsed).toBeDefined();
    const custom = resolveSpeechCalibration(parsed);
    expect(custom.gains?.jawOpen).toBe(1.5);
    expect(custom.aperture.maxJaw).toBe(0.30);
    expect(custom.aperture.maxFunnel).toBe(0.22);
    expect(custom.thresholds.energyFloor).toBe(0.8);

    const raw = createEmptyAudioFaceFrame();
    raw.source = 'neural';
    raw.calibration = 'raw-lam-int8';
    raw.speaking = true;
    raw.energy = 0.05;
    raw.weights[I.jawOpen] = 0.14;
    raw.weights[I.mouthFunnel] = 0.20;

    const calibratedDefault = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, 'realistic-female/lam-int8');
    const calibratedCustom = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, custom);
    expect(calibratedCustom.calibration).toBe('full-scale');
    expect(calibratedCustom.weights[I.jawOpen]).toBeLessThanOrEqual(0.30 + 1e-6);
    expect(calibratedCustom.weights[I.mouthFunnel]).toBeLessThanOrEqual(0.22 + 1e-6);
    expect(calibratedCustom.weights[I.jawOpen]).not.toBeCloseTo(calibratedDefault.weights[I.jawOpen]!, 3);
    expect(effectiveMouthAperture(calibratedCustom.weights, custom)).toBeLessThanOrEqual(0.38 + 1e-6);

    const over = new Float32Array(ARKIT_COUNT);
    over[I.jawOpen] = 0.65;
    over[I.mouthFunnel] = 0.40;
    compressSpeechAperture(over, custom);
    expect(effectiveMouthAperture(over, custom)).toBeLessThanOrEqual(0.38 + 1e-6);
    constrainMouth(over, true, custom);
    expect(over[I.mouthFunnel]).toBeLessThanOrEqual(0.22 + 1e-6);

    // Explicitly passing gains: null disables raw-LAM gain amplification cleanly.
    const noGains = resolveSpeechCalibration({ gains: null, aperture: { maxAperture: 0.45 } });
    expect(noGains.gains).toBeNull();
    const unscaled = calibrateSpeechFrame(createEmptyAudioFaceFrame(), raw, noGains);
    expect(unscaled.weights[I.jawOpen]).toBeCloseTo(0.14, 6);
  });
});

describe('PortraitBustBinding and PortraitBustController data-driven appearance', () => {
  it('applies manifest/GLB extras on bind, switches blonde to espresso/auburn live without recompiles or texture clones, and resets cleanly', () => {
    const pmremSpy = vi.spyOn(PMREMGenerator.prototype, 'fromEquirectangular')
      .mockImplementation((_, target) => target!);
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const rig = new PortraitStudioRig(renderer);
    const { gltf, textures } = makeRealisticPortraitGltf();
    const cloneSpies = textures.map(tex => vi.spyOn(tex, 'clone'));
    const microStrandData = createTestMicroStrandData(256);
    const manifest = {
      id: 'realistic-female',
      style: 'realistic' as const,
      geometry: { hasHairCards: true },
      framing: {
        eyeHeightM: 1.585, bustCenterY: 1.494, crownHeightM: 1.720,
        defaultCameraDistM: 0.916, cameraFovDeg: 29.5, supportsCatExtras: false,
      },
    };
    rig.configure(manifest, 486, 720);

    const binding = bindPortraitBust(gltf, {
      id: manifest.id,
      style: 'realistic',
      hairAlphaMode: 'mask',
      microStrandData,
      microStrandTier: 'standard',
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
    });
    const controller = new PortraitBustController(gltf, manifest, binding);

    try {
      const ribbons = binding.microStrandRibbons!;
      const hairMats = binding.hairMaterials;
      const eyeL = binding.eyeMaterials.left!;
      const eyeR = binding.eyeMaterials.right!;
      const corneaL = binding.eyeMaterials.leftCornea!;
      const tearLine = binding.eyeMaterials.tearLine!;
      const caruncle = binding.eyeMaterials.caruncle!;
      const conjunctiva = binding.eyeMaterials.conjunctiva!;
      const upperLashCard = binding.meshes.find(m => m.name === 'Eyelash_Upper_L')!.material as MeshStandardMaterial;
      const lowerLashCard = binding.meshes.find(m => m.name === 'Eyelash_Lower_L')!.material as MeshStandardMaterial;
      const browCard = binding.meshes.find(m => m.name === 'Eyebrow_L')!.material as MeshStandardMaterial;

      // Exact shipping defaults before overrides.
      expect(ribbons.colors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
      expect(hairMats.every(m => m.color.equals(new Color(0xffffff)))).toBe(true);
      expect(eyeL.uIrisTint.value).toEqual(new Color('#ffffff'));
      expect(eyeL.uScleraTint.value).toEqual(new Color('#ebe0d6'));
      expect(upperLashCard.color).toEqual(new Color('#1b120e'));
      expect(lowerLashCard.color).toEqual(new Color('#32241d'));
      expect(browCard.color).toEqual(new Color('#776655'));

      const versionsBefore = {
        ribbons: ribbons.mesh.material.version,
        hair: hairMats.map(m => m.version),
        eyeL: eyeL.version,
        eyeR: eyeR.version,
        corneaL: corneaL.version,
        tearLine: tearLine.version,
        caruncle: caruncle.version,
        conjunctiva: conjunctiva.version,
      };

      // Switch realistic-female from blonde to deep espresso brunette + warm brown eyes + tighter speech jaw.
      const espressoOverride: PortraitAppearanceConfig = {
        hairTintHex: '#261812',
        hairCalibration: { specSharpness: 145, rootAO: 0.34, rimTransmission: 0.32 },
        microStrandColors: ESPRESSO_MICRO_STRANDS,
        eyePalette: {
          irisTintHex: '#7a5230',
          scleraTintHex: '#f2e8df',
          limbalDarken: 0.48,
          corneaSpecularIntensity: 1.12,
          tearLineMeniscusStrength: 0.72,
          caruncleHex: '#a8645e',
        },
        speechCalibration: {
          gains: { jawOpen: 1.2 },
          aperture: { maxJaw: 0.24, maxAperture: 0.35 },
        },
      };
      controller.applyAppearanceOverrides(espressoOverride);

      expect(ribbons.colors).toEqual(ESPRESSO_MICRO_STRANDS);
      expect(ribbons.colorUniforms.uHairlineColor.value).toEqual(new Color(ESPRESSO_MICRO_STRANDS.hairlineHex));
      expect(upperLashCard.color).toEqual(new Color(ESPRESSO_MICRO_STRANDS.upperLashHex));
      expect(lowerLashCard.color).toEqual(new Color(ESPRESSO_MICRO_STRANDS.lowerLashHex));
      expect(browCard.color).toEqual(new Color(ESPRESSO_MICRO_STRANDS.browHex));
      for (const mat of hairMats) {
        expect(mat).toBeInstanceOf(AvatarHairMaterial);
        expect(mat.color).toEqual(new Color('#261812'));
        expect(mat.uSpecSharpness.value).toBe(145);
        expect(mat.uRootAO.value).toBeCloseTo(0.34);
        expect(mat.uRimTransmission.value).toBeCloseTo(0.32);
      }
      expect(eyeL.uIrisTint.value).toEqual(new Color('#7a5230'));
      expect(eyeR.uIrisTint.value).toEqual(new Color('#7a5230'));
      expect(eyeL.uScleraTint.value).toEqual(new Color('#f2e8df'));
      expect(eyeL.uLimbalDarken.value).toBeCloseTo(0.48);
      expect(corneaL.uSpecularIntensity.value).toBeCloseTo(1.12);
      expect(tearLine.uMeniscusStrength.value).toBeCloseTo(0.72);
      expect(caruncle.color).toEqual(new Color('#a8645e'));
      expect(conjunctiva.uIvoryColor.value).toEqual(new Color(0.54, 0.515, 0.555).multiply(new Color('#f2e8df')));

      // Zero shader recompiles across every surface!
      expect(ribbons.mesh.material.version).toBe(versionsBefore.ribbons);
      expect(hairMats.map(m => m.version)).toEqual(versionsBefore.hair);
      expect(eyeL.version).toBe(versionsBefore.eyeL);
      expect(eyeR.version).toBe(versionsBefore.eyeR);
      expect(corneaL.version).toBe(versionsBefore.corneaL);
      expect(tearLine.version).toBe(versionsBefore.tearLine);
      expect(caruncle.version).toBe(versionsBefore.caruncle);
      expect(conjunctiva.version).toBe(versionsBefore.conjunctiva);

      // Hair alpha mode switch preserves hairTintHex and custom rootAO!
      binding.setHairAlphaMode('alphaHash');
      for (const mat of hairMats) {
        expect(mat.color).toEqual(new Color('#261812'));
        expect(mat.uRootAO.value).toBeCloseTo(0.34);
      }
      binding.setHairAlphaMode('mask');

      // Custom speech calibration drives PortraitBustController.update() cleanly.
      const rawSpeech = createEmptyAudioFaceFrame();
      rawSpeech.source = 'neural';
      rawSpeech.calibration = 'raw-lam-int8';
      rawSpeech.speaking = true;
      rawSpeech.energy = 0.85;
      rawSpeech.weights[I.jawOpen] = 0.25;
      const espressoPose = controller.update({
        dt: 0, time: 0.2, rig, activity: 'talk', reducedMotion: true, speech: rawSpeech,
      });
      expect(controller.calibrated.weights[I.jawOpen]).toBeLessThanOrEqual(0.24 + 1e-6);
      expect(espressoPose.weights.jawOpen).toBeLessThanOrEqual(0.24 + 1e-6);

      // Focused setMicroStrandColors switches to auburn fibers while preserving espresso hairTintHex.
      controller.setMicroStrandColors(AUBURN_MICRO_STRANDS);
      expect(ribbons.colors).toEqual(AUBURN_MICRO_STRANDS);
      expect(hairMats[0]!.color).toEqual(new Color('#261812'));

      // setMicroStrandColors(null) resets ONLY micro-strands while preserving hairTintHex.
      controller.setMicroStrandColors(null);
      expect(ribbons.colors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
      expect(upperLashCard.color).toEqual(new Color('#1b120e'));
      expect(hairMats[0]!.color).toEqual(new Color('#261812'));

      // Full reset via applyAppearanceOverrides(null) restores exact shipping defaults!
      controller.applyAppearanceOverrides(null);
      expect(ribbons.colors).toEqual(DEFAULT_MICRO_STRAND_COLORS);
      expect(upperLashCard.color).toEqual(new Color('#1b120e'));
      expect(lowerLashCard.color).toEqual(new Color('#32241d'));
      expect(browCard.color).toEqual(new Color('#776655'));
      expect(hairMats.every(m => m.color.equals(new Color(0xffffff)))).toBe(true);
      expect(eyeL.uIrisTint.value).toEqual(new Color('#ffffff'));
      expect(eyeL.uScleraTint.value).toEqual(new Color('#ebe0d6'));
      expect(eyeL.uLimbalDarken.value).toBeCloseTo(0.38);
      expect(corneaL.uSpecularIntensity.value).toBeCloseTo(1.0);
      expect(tearLine.uMeniscusStrength.value).toBeCloseTo(0.65);
      expect(caruncle.color).toEqual(new Color(0.455, 0.247, 0.232));
      expect(conjunctiva.uIvoryColor.value).toEqual(new Color(0.54, 0.515, 0.555).multiply(new Color('#ebe0d6')));

      const defaultPose = controller.update({
        dt: 0, time: 0.3, rig, activity: 'talk', reducedMotion: true, speech: rawSpeech,
      });
      expect(defaultPose.weights.jawOpen).toBeGreaterThan(0.35);

      for (const spy of cloneSpies) expect(spy).not.toHaveBeenCalled();
    } finally {
      controller.dispose();
      rig.dispose();
      pmremSpy.mockRestore();
    }
  });

  it('auto-applies GLB extras and manifest baseline appearance and resets overrides back to that baseline', () => {
    const pmremSpy = vi.spyOn(PMREMGenerator.prototype, 'fromEquirectangular')
      .mockImplementation((_, target) => target!);
    const renderer = new WebGPURenderer({ canvas: { width: 1, height: 1 } as HTMLCanvasElement });
    const rig = new PortraitStudioRig(renderer);
    const { gltf } = makeRealisticPortraitGltf({
      id: 'auburn-tutor',
      sceneExtras: {
        portraitAppearance: {
          hairTintHex: '#5c2818',
          microStrandColors: AUBURN_MICRO_STRANDS,
          eyePalette: { irisTintHex: '#5b7a52', limbalDarken: 0.44 },
        },
      },
    });
    const manifest = {
      id: 'auburn-tutor',
      style: 'realistic' as const,
      geometry: { hasHairCards: true },
      framing: {
        eyeHeightM: 1.585, bustCenterY: 1.494, crownHeightM: 1.720,
        defaultCameraDistM: 0.916, cameraFovDeg: 29.5, supportsCatExtras: false,
      },
      appearance: {
        speechCalibration: {
          gains: { jawOpen: 1.6 },
          aperture: { maxJaw: 0.32 },
        },
      },
    };
    rig.configure(manifest, 486, 720);

    const binding = bindPortraitBust(gltf, {
      id: manifest.id,
      style: 'realistic',
      hairAlphaMode: 'mask',
      microStrandData: createTestMicroStrandData(64),
      createEyeReflection: () => ({ texture: makeAlbedoTexture(), dispose: vi.fn() }),
    });
    const controller = new PortraitBustController(gltf, manifest, binding);

    try {
      // Bound baseline already reflects GLB extras + manifest speechCalibration!
      expect(binding.hairMaterials.every(m => m.color.equals(new Color('#5c2818')))).toBe(true);
      expect(binding.microStrandRibbons!.colors).toEqual(AUBURN_MICRO_STRANDS);
      expect(binding.eyeMaterials.left!.uIrisTint.value).toEqual(new Color('#5b7a52'));
      expect(controller.resolvedSpeechCalibration.gains?.jawOpen).toBe(1.6);
      expect(controller.resolvedSpeechCalibration.aperture.maxJaw).toBe(0.32);

      // Temporary espresso override merges cleanly over baseline.
      controller.applyAppearanceOverrides({
        hairTintHex: '#1f1410',
        speechCalibration: { aperture: { maxJaw: 0.22 } },
      });
      expect(binding.hairMaterials[0]!.color).toEqual(new Color('#1f1410'));
      expect(binding.microStrandRibbons!.colors).toEqual(AUBURN_MICRO_STRANDS);
      expect(controller.resolvedSpeechCalibration.gains?.jawOpen).toBe(1.6);
      expect(controller.resolvedSpeechCalibration.aperture.maxJaw).toBe(0.22);

      // Reset restores the GLB/manifest auburn baseline (not hardcoded blonde)!
      controller.applyAppearanceOverrides(null);
      expect(binding.hairMaterials.every(m => m.color.equals(new Color('#5c2818')))).toBe(true);
      expect(binding.microStrandRibbons!.colors).toEqual(AUBURN_MICRO_STRANDS);
      expect(binding.eyeMaterials.left!.uIrisTint.value).toEqual(new Color('#5b7a52'));
      expect(controller.resolvedSpeechCalibration.gains?.jawOpen).toBe(1.6);
      expect(controller.resolvedSpeechCalibration.aperture.maxJaw).toBe(0.32);
    } finally {
      controller.dispose();
      rig.dispose();
      pmremSpy.mockRestore();
    }
  });
});
