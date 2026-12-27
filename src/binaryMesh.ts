import { HeatmapPayload, MeshHealth, RenderMeshPayload } from "./types";

interface BinaryMeshHeader {
  name: string;
  health: MeshHealth;
  center: [number, number, number];
  radius: number;
  isProxyPreview: boolean;
  posLen: number;
  normLen: number;
  uvLen?: number;
  idxLen: number;
  wireLen: number;
  colLen: number;
  pole3Len: number;
  pole5Len: number;
  pole6Len: number;
  elapsedSecs?: number | null;
  solverUsed?: string | null;
  refinedCount?: number | null;
  patchCount?: number | null;
}

export interface DecodedRemeshResult {
  mesh: RenderMeshPayload;
  elapsedSecs: number;
  solverUsed: string;
  refinedCount: number;
  patchCount: number;
}

function toArrayBuffer(raw: unknown): ArrayBuffer {
  if (raw instanceof ArrayBuffer) {
    return raw;
  }
  if (ArrayBuffer.isView(raw)) {
    return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
  }
  if (Array.isArray(raw)) {
    return new Uint8Array(raw as number[]).buffer;
  }
  throw new Error("Unexpected binary IPC payload from Rust backend.");
}

export function decodeBinaryMesh(raw: unknown): DecodedRemeshResult {
  const buf = toArrayBuffer(raw);
  const dv = new DataView(buf);
  const headerLen = dv.getUint32(0, true);
  const headerBytes = new Uint8Array(buf, 4, headerLen);
  const header: BinaryMeshHeader = JSON.parse(new TextDecoder().decode(headerBytes));

  let off = 4 + headerLen;

  const takeF32 = (len: number): Float32Array => {
    const arr = new Float32Array(buf, off, len);
    off += len * 4;
    return arr;
  };
  const takeU32 = (len: number): Uint32Array => {
    const arr = new Uint32Array(buf, off, len);
    off += len * 4;
    return arr;
  };

  const positions = takeF32(header.posLen);
  const normals = takeF32(header.normLen);
  const uvs = (header.uvLen ?? 0) > 0 ? takeF32(header.uvLen!) : null;
  const indices = takeU32(header.idxLen);
  const wirePositions = takeF32(header.wireLen);
  const colors = header.colLen > 0 ? takeF32(header.colLen) : null;
  const pole3Positions = takeF32(header.pole3Len);
  const pole5Positions = takeF32(header.pole5Len);
  const pole6Positions = takeF32(header.pole6Len);

  const mesh: RenderMeshPayload = {
    name: header.name,
    positions,
    normals,
    uvs,
    indices,
    wirePositions,
    colors,
    health: header.health,
    poles: {
      pole3Positions,
      pole5Positions,
      pole6Positions,
    },
    center: header.center,
    radius: header.radius,
    isProxyPreview: header.isProxyPreview,
  };

  return {
    mesh,
    elapsedSecs: header.elapsedSecs ?? 0,
    solverUsed: header.solverUsed ?? "SmartQuad",
    refinedCount: header.refinedCount ?? 0,
    patchCount: header.patchCount ?? 0,
  };
}

interface HeatmapBinaryHeader {
  colLen: number;
  primaryLen: number;
  supportLen: number;
  primaryEdgeCount: number;
  supportEdgeCount: number;
  patchCount: number;
}

export function decodeBinaryHeatmap(raw: unknown): HeatmapPayload {
  const buf = toArrayBuffer(raw);
  const dv = new DataView(buf);
  const headerLen = dv.getUint32(0, true);
  const headerBytes = new Uint8Array(buf, 4, headerLen);
  const header: HeatmapBinaryHeader = JSON.parse(new TextDecoder().decode(headerBytes));

  let off = 4 + headerLen;
  const vertexColors = new Float32Array(buf, off, header.colLen);
  off += header.colLen * 4;
  const primaryLines = new Float32Array(buf, off, header.primaryLen);
  off += header.primaryLen * 4;
  const supportLines = new Float32Array(buf, off, header.supportLen);

  return {
    vertexColors,
    primaryLines,
    supportLines,
    primaryEdgeCount: header.primaryEdgeCount,
    supportEdgeCount: header.supportEdgeCount,
    patchCount: header.patchCount,
  };
}
