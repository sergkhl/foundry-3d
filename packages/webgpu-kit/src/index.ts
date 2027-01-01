export {
  compileFor,
  getGpuQueue,
  GpuDone,
  isActualWebGPU,
  quickYields,
  waitForGpuDone,
  type CompileForOptions,
  type GpuDoneOptions,
  type GpuDoneWaitResult,
  type GpuQueueLike,
  type WaitForGpuDoneOptions,
  type WebGpuBackendLike,
  type WebGpuRendererLike,
  type YieldScheduler,
  type YieldScope,
} from './safariCompile.ts';

export {
  createGpuTroubleTracker,
  GPU_TROUBLE_PATTERN,
  GpuTroubleAssertionError,
  isGpuTroubleText,
  type ConsoleMessageLike,
  type ConsolePageLike,
  type GpuTroubleEntry,
  type GpuTroubleKind,
  type GpuTroubleLevel,
  type GpuTroubleTracker,
  type GpuTroubleTrackerOptions,
  type RendererErrorTargetLike,
} from './gpuTrouble.ts';

export {
  createForwardScenePass,
  type ForwardScenePassCompileOptions,
  type ForwardScenePassHandle,
  type ForwardScenePassOptions,
} from './forwardScenePass.ts';

export {
  createRimDepthTransmissionPass,
  type RimDepthShaderUniforms,
  type RimDepthTransmissionFrame,
  type RimDepthTransmissionOptions,
  type RimDepthTransmissionPass,
} from './rimDepthTransmission.ts';

export {
  createDesktopUltraRcasNode,
  createDesktopUltraTraaNode,
  DEFAULT_DESKTOP_ULTRA_RCAS_DENOISE,
  DEFAULT_DESKTOP_ULTRA_RCAS_SHARPNESS,
  DEFAULT_DESKTOP_ULTRA_TRAA_TUNING,
  DEFAULT_HAIR_ALPHA_CUTOFF,
  HAIR_QUALITY_TIERS,
  hasVelocityMrt,
  releaseTraaDepthHistory,
  resolveHairAlphaMode,
  type DesktopUltraRcasNode,
  type DesktopUltraRcasOptions,
  type DesktopUltraTraaNode,
  type DesktopUltraTraaOptions,
  type HairAlphaMode,
  type HairAlphaResolution,
  type HairGeometryStyle,
  type HairQualityTier,
  type ResolveHairAlphaModeOptions,
  type TraaScenePassSource,
} from './hairQuality.ts';
