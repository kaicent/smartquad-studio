export type RemeshMethod =
  | "smart_auto"
  | "intrinsic_flow"
  | "minimum_auto"
  | "adaptive_3to1"
  | "ribbon_first"
  | "normal_patch";
export type SolverEngine =
  | "auto"
  | "intrinsic_field"
  | "field_aligned"
  | "direct_exact"
  | "solid_wrap";
export type ShadingMode = "clay" | "flat" | "normal" | "textured";
export type ViewTarget = "source" | "result" | "overlay";
export type TextureMode = "reuse" | "bake" | "none";

export interface MeshHealth {
  vertexCount: number;
  faceCount: number;
  triCount: number;
  quadCount: number;
  ngonCount: number;
  quadPercent: number;
  openEdges: number;
  nonManifoldEdges: number;
  islands: number;
  isWatertight: boolean;
  pole3Count: number;
  pole5Count: number;
  pole6plusCount: number;
  bboxDiag: number;
}

export interface PoleData {
  pole3Positions: Float32Array;
  pole5Positions: Float32Array;
  pole6Positions: Float32Array;
}

export interface RenderMeshPayload {
  name: string;
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array | null;
  indices: Uint32Array;
  wirePositions: Float32Array;
  colors: Float32Array | null;
  health: MeshHealth;
  poles: PoleData;
  center: [number, number, number];
  radius: number;
  isProxyPreview?: boolean;
}

export interface HeatmapPayload {
  vertexColors: Float32Array;
  primaryLines: Float32Array;
  supportLines: Float32Array;
  primaryEdgeCount: number;
  supportEdgeCount: number;
  patchCount: number;
}

export interface ProgressEvent {
  progress: number;
  stepNum: number;
  totalSteps: number;
  detail: string;
  elapsedSecs: number;
}

export interface RemeshParams {
  method: RemeshMethod;
  solver: SolverEngine;
  targetFaces: number;
  minDetailLevel: number;
  minMaxFaces?: number;
  detailThreshold: number;
  textureMode: TextureMode;
  bakeResolution: number;
  bakeNormal: boolean;
  bakeAo: boolean;
  aoSamples: number;
  multiplyAoIntoAlbedo: boolean;
  draftMode: boolean;
  useSymmetry: boolean;
  pinchAngle: number;
  steepAngle: number;
  organicSensitivity: number;
  adaptivePasses: number;
  adaptiveDensityCap: number;
  ribbonWidth: number;
  patchAngle: number;
  patchAdaptiveRefine: boolean;
  healScanMesh: boolean;
  singleSolidOnly: boolean;
  closeScanHoles: boolean;
  lockSharpLoops: boolean;
  preserveBoundary: boolean;
  guideStrokes: [number, number, number][][];
  guideSnapStrength: number;
  relaxIterations: number;
  relaxFactor: number;
  pinRelaxBoundaries: boolean;
  detailProjection: boolean;
  microDetailLevels: number;
}

export interface RemeshResponse {
  mesh: RenderMeshPayload;
  elapsedSecs: number;
  solverUsed: string;
  refinedCount: number;
  patchCount: number;
}

export interface LivePolishParams {
  relaxIterations: number;
  relaxFactor: number;
  pinRelaxBoundaries: boolean;
  detailProjection: boolean;
  microDetailLevels: number;
}

export interface HardwareInfo {
  gpuAvailable: boolean;
  gpuEnabled: boolean;
  gpuName: string;
  gpuBackend: string;
  gpuDeviceType: string;
  cpuThreads: number;
}

export interface ShapeSummary {
  style: "hardSurface" | "hybrid" | "organic" | "openShell";
  styleLabel: string;
  planeCount: number;
  cylinderCount: number;
  sphereCount: number;
  circleCount: number;
  curveCount: number;
  autoGuideCount: number;
  primitiveCoverage: number;
  alignedFrame: boolean;
}

export interface PbrUrlSet {
  albedo: string | null;
  normal: string | null;
  ao: string | null;
  roughness: string | null;
  metallic: string | null;
}

export interface TextureStatus {
  hasSourceUvs: boolean;
  hasSourceTexture: boolean;
  hasSourceNormal: boolean;
  hasSourceAo: boolean;
  hasSourceRoughness: boolean;
  hasSourceMetallic: boolean;
  sourceWidth: number;
  sourceHeight: number;
  hasResultUvs: boolean;
  hasResultTexture: boolean;
  hasResultNormal: boolean;
  hasResultAo: boolean;
  hasResultRoughness: boolean;
  hasResultMetallic: boolean;
  resultWidth: number;
  resultHeight: number;
  resultIsBaked: boolean;
}

export interface WorkingBaseInfo {
  active: boolean;
  passNumber: number;
  baseFaces: number;
  baseIsWatertight: boolean;
  highResName: string;
  highResFaces: number;
}
