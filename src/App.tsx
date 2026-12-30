import React, { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  Box,
  ChevronDown,
  ChevronRight,
  CircleDot,
  Cpu,
  Download,
  Flame,
  FolderOpen,
  Grid3X3,
  Image as ImageIcon,
  Layers,
  Lock,
  Paintbrush,
  Pin,
  Play,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Sparkles,
  Trash2,
  Unlock,
  Upload,
  Wand2,
  X,
  Zap,
} from "lucide-react";
import { Viewport3D } from "./components/Viewport3D";
import { decodeBinaryHeatmap, decodeBinaryMesh } from "./binaryMesh";
import {
  HardwareInfo,
  HeatmapPayload,
  LivePolishParams,
  PbrUrlSet,
  ProgressEvent,
  RemeshMethod,
  RemeshParams,
  RenderMeshPayload,
  ShadingMode,
  ShapeSummary,
  SolverEngine,
  TextureMode,
  TextureStatus,
  ViewTarget,
  WorkingBaseInfo,
} from "./types";

const EMPTY_PBR_URLS: PbrUrlSet = {
  albedo: null,
  normal: null,
  ao: null,
  roughness: null,
  metallic: null,
};

const METHOD_META: Record<RemeshMethod, { title: string; subtitle: string }> = {
  smart_auto: {
    title: "✦ Smart Auto (Shape-Guided)",
    subtitle: "Auto-fits planes, cylinders, spheres & guides — zero tuning",
  },
  intrinsic_flow: {
    title: "✦ Intrinsic Flow (SubD Cross-Field)",
    subtitle: "Artist-style edge flow for barrels, holes, spokes & organic loops",
  },
  minimum_auto: {
    title: "✦ Minimum Auto (Zero-Waste)",
    subtitle: "Auto-decides lowest quads without losing detail (4-vert flats)",
  },
  adaptive_3to1: {
    title: "1. Adaptive 3-to-1",
    subtitle: "Coarse flat areas, dense curved detail (pure quads)",
  },
  ribbon_first: {
    title: "2. Ribbon-First",
    subtitle: "Uniform quads aligned to creases & drifted poles",
  },
  normal_patch: {
    title: "3. Normal Patches",
    subtitle: "Smooth plane clusters with structural border loops",
  },
};

export function App() {
  const [sourceMesh, setSourceMesh] = useState<RenderMeshPayload | null>(null);
  const [resultMesh, setResultMesh] = useState<RenderMeshPayload | null>(null);
  const [workingBase, setWorkingBase] = useState<WorkingBaseInfo | null>(null);
  const [viewTarget, setViewTarget] = useState<ViewTarget>("source");
  const [shadingMode, setShadingMode] = useState<ShadingMode>("clay");
  const [showWireframe, setShowWireframe] = useState(true);
  const [showPoles, setShowPoles] = useState(false);
  const [heatmap, setHeatmap] = useState<HeatmapPayload | null>(null);
  const [reframeNonce, setReframeNonce] = useState(0);

  // Paint custom guide strokes
  const [paintMode, setPaintMode] = useState(false);
  const [guideStrokes, setGuideStrokes] = useState<[number, number, number][][]>([]);
  const [guideSnapStrength, setGuideSnapStrength] = useState(0.65);
  const [autoRemeshOnPaint, setAutoRemeshOnPaint] = useState(false);

  // Remesh method & density settings
  const [method, setMethod] = useState<RemeshMethod>("smart_auto");
  const [shapeSummary, setShapeSummary] = useState<ShapeSummary | null>(null);
  const [targetFaces, setTargetFaces] = useState(4000);
  const [minDetailLevel, setMinDetailLevel] = useState(0.5);
  const [minMaxFaces, setMinMaxFaces] = useState(150000);
  const [detailThreshold, setDetailThreshold] = useState(0);
  const [useSymmetry, setUseSymmetry] = useState(false);
  const [pinchAngle, setPinchAngle] = useState(24);
  const [steepAngle, setSteepAngle] = useState(10);
  const [organicSensitivity, setOrganicSensitivity] = useState(0.25);
  const [adaptivePasses, setAdaptivePasses] = useState(1);
  const [adaptiveDensityCap, setAdaptiveDensityCap] = useState(0.52);
  const [ribbonWidth, setRibbonWidth] = useState(2.2);
  const [patchAngle, setPatchAngle] = useState(24);
  const [patchAdaptiveRefine, setPatchAdaptiveRefine] = useState(true);

  // Solver & Scan Prep
  const [solver, setSolver] = useState<SolverEngine>("auto");
  const [healScanMesh, setHealScanMesh] = useState(true);
  const [singleSolidOnly, setSingleSolidOnly] = useState(true);
  const [closeScanHoles, setCloseScanHoles] = useState(true);
  const [lockSharpLoops, setLockSharpLoops] = useState(true);
  const [preserveBoundary, setPreserveBoundary] = useState(true);

  // Live non-destructive polish
  const [detailProjection, setDetailProjection] = useState(true);
  const [relaxIterations, setRelaxIterations] = useState(3);
  const [relaxFactor, setRelaxFactor] = useState(0.42);
  const [pinRelaxBoundaries, setPinRelaxBoundaries] = useState(true);
  const [microDetailLevels, setMicroDetailLevels] = useState(0);

  // Texture & PBR Baking state ("none" = fastest on untextured scans; auto-switches to "reuse" if mesh has textures!)
  const [textureMode, setTextureMode] = useState<TextureMode>("none");
  const [bakeResolution, setBakeResolution] = useState<number>(2048);
  const [bakeNormal, setBakeNormal] = useState<boolean>(true);
  const [bakeAo, setBakeAo] = useState<boolean>(false);
  const [aoSamples, setAoSamples] = useState<number>(16);
  const [multiplyAoIntoAlbedo, setMultiplyAoIntoAlbedo] = useState<boolean>(false);
  const [texStatus, setTexStatus] = useState<TextureStatus | null>(null);
  const [sourcePbrUrls, setSourcePbrUrls] = useState<PbrUrlSet>(EMPTY_PBR_URLS);
  const [resultPbrUrls, setResultPbrUrls] = useState<PbrUrlSet>(EMPTY_PBR_URLS);
  const [showTextureSec, setShowTextureSec] = useState(true);

  // Collapsible sections
  const [showSolverSec, setShowSolverSec] = useState(true);
  const [showGuidesSec, setShowGuidesSec] = useState(false);
  const [showLiveSec, setShowLiveSec] = useState(true);

  // Hardware GPU acceleration state
  const [hwInfo, setHwInfo] = useState<HardwareInfo | null>(null);

  // Busy, Progress, Drag & Status
  const [isBusy, setIsBusy] = useState(false);
  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>(
    "Drop an OBJ / GLB / PLY / STL file or click Open Mesh to start."
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const refreshTextures = useCallback(
    async (autoSwitchTextured = false) => {
      const fetchMapUrl = async (
        target: "source" | "result",
        mapKind: "albedo" | "normal" | "ao" | "roughness" | "metallic",
        available: boolean
      ): Promise<string | null> => {
        if (!available) return null;
        try {
          const raw = await invoke<ArrayBuffer>("get_texture_png", { target, mapKind });
          const blob = new Blob([raw], { type: "image/png" });
          return URL.createObjectURL(blob);
        } catch {
          return null;
        }
      };

      const revokeSet = (set: PbrUrlSet) => {
        if (set.albedo) URL.revokeObjectURL(set.albedo);
        if (set.normal) URL.revokeObjectURL(set.normal);
        if (set.ao) URL.revokeObjectURL(set.ao);
        if (set.roughness) URL.revokeObjectURL(set.roughness);
        if (set.metallic) URL.revokeObjectURL(set.metallic);
      };

      try {
        const info = await invoke<TextureStatus>("get_texture_info");
        setTexStatus(info);

        const [sAlb, sNrm, sAo, sRough, sMetal, rAlb, rNrm, rAo, rRough, rMetal] =
          await Promise.all([
            fetchMapUrl("source", "albedo", info.hasSourceTexture),
            fetchMapUrl("source", "normal", info.hasSourceNormal),
            fetchMapUrl("source", "ao", info.hasSourceAo),
            fetchMapUrl("source", "roughness", info.hasSourceRoughness),
            fetchMapUrl("source", "metallic", info.hasSourceMetallic),
            fetchMapUrl("result", "albedo", info.hasResultTexture),
            fetchMapUrl("result", "normal", info.hasResultNormal),
            fetchMapUrl("result", "ao", info.hasResultAo),
            fetchMapUrl("result", "roughness", info.hasResultRoughness),
            fetchMapUrl("result", "metallic", info.hasResultMetallic),
          ]);

        setSourcePbrUrls((prev) => {
          revokeSet(prev);
          return { albedo: sAlb, normal: sNrm, ao: sAo, roughness: sRough, metallic: sMetal };
        });
        setResultPbrUrls((prev) => {
          revokeSet(prev);
          return { albedo: rAlb, normal: rNrm, ao: rAo, roughness: rRough, metallic: rMetal };
        });

        if (autoSwitchTextured) {
          if (info.hasSourceUvs && (info.hasSourceTexture || info.hasSourceNormal)) {
            setTextureMode("reuse");
            setShadingMode("textured");
          } else {
            // Untextured scan/sculpt -> default to Off (Fastest) so remeshing never pays CPU UV overhead!
            setTextureMode("none");
          }
        }
      } catch {
        // ignore if no texture present
      }
    },
    []
  );

  const loadFileByPath = useCallback(async (filePath: string) => {
    setErrorMsg(null);
    setIsBusy(true);
    setProgress({
      progress: 0.2,
      stepNum: 1,
      totalSteps: 3,
      detail: "Loading mesh & building BVH...",
      elapsedSecs: 0,
    });
    try {
      const raw = await invoke<ArrayBuffer>("load_mesh_file", { path: filePath });
      const { mesh: payload } = decodeBinaryMesh(raw);
      setSourceMesh(payload);
      setResultMesh(null);
      setWorkingBase(null);
      setHeatmap(null);
      setShapeSummary(null);
      setGuideStrokes([]);
      setPaintMode(false);
      setViewTarget("source");
      await refreshTextures(true);
      setStatusMsg(
        `Loaded ${payload.name} — ${payload.health.faceCount.toLocaleString()} faces (100% Full Detail)` +
          (payload.uvs ? " • UVs Loaded" : "")
      );
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsBusy(false);
      setProgress(null);
    }
  }, [refreshTextures]);

  const handleLoadTextureDialog = async () => {
    if (!sourceMesh || isBusy) return;
    const selected = await open({
      multiple: false,
      filters: [{ name: "Texture Images", extensions: ["png", "jpg", "jpeg"] }],
    });
    if (typeof selected === "string") {
      try {
        setErrorMsg(null);
        await invoke<TextureStatus>("load_texture_file", { path: selected });
        await refreshTextures(true);
        setStatusMsg("Attached texture image.");
      } catch (err) {
        setErrorMsg(String(err));
      }
    }
  };

  const handleBakeNow = async () => {
    if (!resultMesh || isBusy) return;
    setErrorMsg(null);
    setIsBusy(true);
    const mapList = ["Albedo", ...(bakeNormal ? ["Normal"] : []), ...(bakeAo ? ["AO"] : [])];
    setProgress({
      progress: 0.35,
      stepNum: 1,
      totalSteps: 1,
      detail: `Auto-unwrapping UVs & baking ${bakeResolution}×${bakeResolution} PBR (${mapList.join(" + ")})...`,
      elapsedSecs: 0,
    });
    try {
      const raw = await invoke<ArrayBuffer>("bake_result_texture", {
        resolution: bakeResolution,
        bakeNormal,
        bakeAo,
        aoSamples,
        multiplyAoIntoAlbedo,
      });
      const { mesh: updated } = decodeBinaryMesh(raw);
      setResultMesh(updated);
      await refreshTextures(false);
      setShadingMode("textured");
      setViewTarget("result");
      setStatusMsg(
        `Baked ${bakeResolution}×${bakeResolution} PBR maps (${mapList.join(" + ")}) with fresh UV unwrap!`
      );
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setIsBusy(false);
      setProgress(null);
    }
  };

  const handleSaveTextureDialog = async () => {
    if (
      !texStatus?.hasResultTexture &&
      !texStatus?.hasResultNormal &&
      !texStatus?.hasResultAo &&
      !texStatus?.hasSourceTexture
    ) {
      return;
    }
    const defaultName = `${(resultMesh ?? sourceMesh)?.name ?? "SmartQuad"}_pbr.png`;
    const filePath = await save({
      defaultPath: defaultName,
      filters: [{ name: "PNG Texture Prefix", extensions: ["png"] }],
    });
    if (filePath) {
      try {
        const saved = await invoke<string>("save_result_texture", { path: filePath });
        setStatusMsg(`Saved PBR maps: ${saved}`);
      } catch (err) {
        setErrorMsg(String(err));
      }
    }
  };

  // Query detected GPU hardware acceleration on startup
  useEffect(() => {
    invoke<HardwareInfo>("get_hardware_info")
      .then((info) => setHwInfo(info))
      .catch(() => {});
  }, []);

  const handleToggleGpu = async () => {
    if (!hwInfo?.gpuAvailable || isBusy) return;
    try {
      const updated = await invoke<HardwareInfo>("set_gpu_acceleration", {
        enabled: !hwInfo.gpuEnabled,
      });
      setHwInfo(updated);
      setStatusMsg(
        updated.gpuEnabled
          ? `GPU Compute ON (${updated.gpuName} · ${updated.gpuBackend})`
          : `GPU Compute OFF — using ${updated.cpuThreads}-thread CPU mode`
      );
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  // Subscribe to Tauri progress, shape-analysis & native drag-drop events
  useEffect(() => {
    const unlistenProgress = listen<ProgressEvent>("remesh-progress", (ev) => {
      setProgress(ev.payload);
    });
    const unlistenShapes = listen<ShapeSummary>("shape-analysis-ready", (ev) => {
      setShapeSummary(ev.payload);
    });

    let unlistenDrop: (() => void) | null = null;
    getCurrentWebview()
      .onDragDropEvent((event) => {
        if (event.payload.type === "over" || event.payload.type === "enter") {
          setIsDraggingFile(true);
        } else if (event.payload.type === "leave") {
          setIsDraggingFile(false);
        } else if (event.payload.type === "drop") {
          setIsDraggingFile(false);
          const first = event.payload.paths?.[0];
          if (first) {
            loadFileByPath(first);
          }
        }
      })
      .then((fn) => {
        unlistenDrop = fn;
      })
      .catch(() => {});

    return () => {
      unlistenProgress.then((fn) => fn());
      unlistenShapes.then((fn) => fn());
      if (unlistenDrop) unlistenDrop();
    };
  }, [loadFileByPath]);

  // Keyboard shortcuts: F = reframe, P = paint toggle, Z = undo stroke, Esc = exit paint or cancel
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === "f" || e.key === "F") {
        setReframeNonce((n) => n + 1);
      } else if (e.key === "p" || e.key === "P") {
        if (sourceMesh) setPaintMode((v) => !v);
      } else if ((e.key === "z" || e.key === "Z") && paintMode) {
        setGuideStrokes((prev) => prev.slice(0, -1));
      } else if (e.key === "Escape") {
        if (isBusy) {
          invoke("cancel_remesh").catch(() => {});
        } else if (paintMode) {
          setPaintMode(false);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isBusy, paintMode, sourceMesh]);

  const handleOpenDialog = async () => {
    const selected = await open({
      multiple: false,
      filters: [{ name: "3D Meshes", extensions: ["obj", "glb", "gltf", "ply", "stl"] }],
    });
    if (typeof selected === "string") {
      await loadFileByPath(selected);
    }
  };

  const handleExportDialog = async () => {
    if (!resultMesh && !sourceMesh) return;
    const defaultName = `${(resultMesh ?? sourceMesh)!.name}.obj`;
    const filePath = await save({
      defaultPath: defaultName,
      filters: [
        { name: "Wavefront OBJ (Quads)", extensions: ["obj"] },
        { name: "Stanford PLY (Quads)", extensions: ["ply"] },
        { name: "glTF Binary GLB", extensions: ["glb"] },
      ],
    });
    if (filePath) {
      try {
        await invoke("export_result_mesh", { path: filePath });
        setStatusMsg(`Exported mesh to ${filePath}`);
      } catch (err) {
        setErrorMsg(String(err));
      }
    }
  };

  const handleToggleHeatmap = async () => {
    if (!sourceMesh) return;
    if (heatmap) {
      setHeatmap(null);
      return;
    }
    setErrorMsg(null);
    try {
      const raw = await invoke<ArrayBuffer>("compute_heatmap_preview", {
        params: {
          method,
          pinchAngle,
          steepAngle,
          organicSensitivity,
          ribbonWidth,
          patchAngle,
          detailThreshold,
        },
      });
      const payload = decodeBinaryHeatmap(raw);
      setHeatmap(payload);
      setViewTarget("source");
      setStatusMsg(
        method === "smart_auto" || method === "minimum_auto"
          ? `Shape Fit Map ON: ${payload.patchCount} fitted primitives • ${payload.primaryEdgeCount.toLocaleString()} seam edges` +
              (payload.supportEdgeCount > 0 ? ` • ${payload.supportEdgeCount} ring segments` : "")
          : method === "normal_patch"
            ? `Heatmap ON: ${payload.patchCount} Normal Patches (${payload.primaryEdgeCount.toLocaleString()} border edges)`
            : `Heatmap ON: ${payload.primaryEdgeCount.toLocaleString()} pinch edges` +
                (payload.supportEdgeCount > 0
                  ? `, ${payload.supportEdgeCount.toLocaleString()} ribbon edges`
                  : "")
      );
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleRunRemesh = async (
    draftMode: boolean,
    strokesOverride?: [number, number, number][][]
  ) => {
    if (!sourceMesh || isBusy) return;
    setErrorMsg(null);
    setHeatmap(null);
    setPaintMode(false);
    setIsBusy(true);
    setProgress({
      progress: 0.04,
      stepNum: 1,
      totalSteps: 6,
      detail: "Starting Pure-Rust Remesher...",
      elapsedSecs: 0,
    });

    const params: RemeshParams = {
      method,
      solver,
      targetFaces,
      minDetailLevel,
      minMaxFaces,
      detailThreshold,
      textureMode,
      bakeResolution,
      bakeNormal,
      bakeAo,
      aoSamples,
      multiplyAoIntoAlbedo,
      draftMode,
      useSymmetry,
      pinchAngle,
      steepAngle,
      organicSensitivity,
      adaptivePasses,
      adaptiveDensityCap,
      ribbonWidth,
      patchAngle,
      patchAdaptiveRefine,
      healScanMesh,
      singleSolidOnly,
      closeScanHoles,
      lockSharpLoops,
      preserveBoundary,
      guideStrokes: strokesOverride ?? guideStrokes,
      guideSnapStrength,
      relaxIterations,
      relaxFactor,
      pinRelaxBoundaries,
      detailProjection,
      microDetailLevels,
    };

    try {
      const raw = await invoke<ArrayBuffer>("run_remesh", { params });
      const res = decodeBinaryMesh(raw);
      setResultMesh(res.mesh);
      setViewTarget("result");
      setShowWireframe(true);
      await refreshTextures(false);
      const extra =
        res.refinedCount > 0
          ? ` • Refined ${res.refinedCount} steep quads`
          : res.patchCount > 0
            ? ` • ${res.patchCount} patches`
            : "";
      setStatusMsg(
        `${res.solverUsed} (${res.elapsedSecs.toFixed(2)}s) — ${res.mesh.health.faceCount.toLocaleString()} faces (${res.mesh.health.quadPercent.toFixed(1)}% Quads)${extra}`
      );
    } catch (err) {
      const msg = String(err);
      if (msg.toLowerCase().includes("cancel")) {
        setStatusMsg("Remesh cancelled.");
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setIsBusy(false);
      setProgress(null);
    }
  };

  const handleCancelRemesh = () => {
    invoke("cancel_remesh").catch(() => {});
  };

  const handlePromoteWorkingBase = async () => {
    if (!resultMesh || isBusy) return;
    setErrorMsg(null);
    setHeatmap(null);
    try {
      const info = await invoke<WorkingBaseInfo>("promote_result_to_working_base");
      setWorkingBase(info);
      setStatusMsg(
        `Pass ${info.passNumber} Base Active (${info.baseFaces.toLocaleString()} faces${
          info.baseIsWatertight ? ", Watertight" : ""
        }) — High-Res ${info.highResName} (${info.highResFaces.toLocaleString()} faces) locked for PBR baking!`
      );
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleResetWorkingBase = async () => {
    if (isBusy) return;
    setErrorMsg(null);
    setHeatmap(null);
    try {
      const info = await invoke<WorkingBaseInfo>("reset_working_base");
      setWorkingBase(null);
      setStatusMsg(
        `Working base reset — remeshing directly from High-Res ${info.highResName} (${info.highResFaces.toLocaleString()} faces).`
      );
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleApplyLivePolish = async (overrides?: Partial<LivePolishParams>) => {
    if (!resultMesh || isBusy) return;
    const params: LivePolishParams = {
      relaxIterations: overrides?.relaxIterations ?? relaxIterations,
      relaxFactor: overrides?.relaxFactor ?? relaxFactor,
      pinRelaxBoundaries: overrides?.pinRelaxBoundaries ?? pinRelaxBoundaries,
      detailProjection: overrides?.detailProjection ?? detailProjection,
      microDetailLevels: overrides?.microDetailLevels ?? microDetailLevels,
    };
    try {
      const raw = await invoke<ArrayBuffer>("apply_live_polish", { params });
      const { mesh: updated } = decodeBinaryMesh(raw);
      setResultMesh(updated);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleAddStroke = useCallback(
    (stroke: [number, number, number][], mirrored?: [number, number, number][]) => {
      setGuideStrokes((prev) => {
        const next = mirrored ? [...prev, stroke, mirrored] : [...prev, stroke];
        if (autoRemeshOnPaint) {
          setTimeout(() => {
            handleRunRemesh(false, next);
          }, 0);
        }
        return next;
      });
    },
    [autoRemeshOnPaint]
  );

  const handleEraseNearestStroke = useCallback((hit: [number, number, number]) => {
    setGuideStrokes((prev) => {
      if (prev.length === 0) return prev;
      let bestIdx = -1;
      let bestD2 = Infinity;
      prev.forEach((stroke, idx) => {
        for (const p of stroke) {
          const d2 =
            (p[0] - hit[0]) ** 2 + (p[1] - hit[1]) ** 2 + (p[2] - hit[2]) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestIdx = idx;
          }
        }
      });
      if (bestIdx >= 0) {
        return prev.filter((_, i) => i !== bestIdx);
      }
      return prev;
    });
  }, []);

  const activeHealth = (viewTarget === "result" && resultMesh ? resultMesh : sourceMesh)?.health;

  return (
    <div className="app-shell">
      {/* TOP TOOLBAR */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Grid3X3 size={16} />
          </div>
          <div>
            <span className="brand-title">SmartQuad Studio</span>
            <span className="brand-tag">Pure Rust</span>
          </div>
        </div>

        <div className="topbar-group">
          {hwInfo && (
            <button
              className={`hw-badge ${hwInfo.gpuAvailable && hwInfo.gpuEnabled ? "hw-gpu-on" : ""}`}
              onClick={handleToggleGpu}
              disabled={!hwInfo.gpuAvailable || isBusy}
              title={
                hwInfo.gpuAvailable
                  ? hwInfo.gpuEnabled
                    ? `Hardware GPU Compute Active: ${hwInfo.gpuName} (${hwInfo.gpuBackend}, ${hwInfo.gpuDeviceType}). Click to switch to CPU.`
                    : `GPU detected (${hwInfo.gpuName}) but paused. Click to enable GPU Compute.`
                  : `No hardware GPU detected — running multi-core CPU (${hwInfo.cpuThreads} threads).`
              }
            >
              {hwInfo.gpuAvailable && hwInfo.gpuEnabled ? (
                <>
                  <Zap size={12} />
                  <span>
                    GPU · {hwInfo.gpuName} ({hwInfo.gpuBackend})
                  </span>
                </>
              ) : (
                <>
                  <Cpu size={12} />
                  <span>
                    {hwInfo.gpuAvailable
                      ? `CPU Mode (${hwInfo.cpuThreads}T · Click for GPU)`
                      : `CPU · ${hwInfo.cpuThreads} Threads`}
                  </span>
                </>
              )}
            </button>
          )}
          <button className="btn btn-secondary" onClick={handleOpenDialog} disabled={isBusy}>
            <FolderOpen size={14} /> Open Mesh
          </button>
          <button
            className="btn btn-primary"
            onClick={handleExportDialog}
            disabled={isBusy || (!resultMesh && !sourceMesh)}
          >
            <Download size={14} /> Export
          </button>
        </div>
      </header>

      {/* MAIN STAGE */}
      <div className="workspace">
        {/* 3D VIEWPORT */}
        <main className="viewport-stage">
          <Viewport3D
            sourceMesh={sourceMesh}
            resultMesh={resultMesh}
            sourcePbrUrls={sourcePbrUrls}
            resultPbrUrls={resultPbrUrls}
            viewTarget={viewTarget}
            shadingMode={shadingMode}
            showWireframe={showWireframe}
            showPoles={showPoles}
            heatmap={heatmap}
            paintMode={paintMode}
            useSymmetry={useSymmetry}
            guideStrokes={guideStrokes}
            onAddStroke={handleAddStroke}
            onEraseNearestStroke={handleEraseNearestStroke}
            reframeNonce={reframeNonce}
          />

          {/* Clean Empty-State Welcome Card when no mesh is loaded */}
          {!sourceMesh && !isBusy && !isDraggingFile && (
            <div className="empty-state-card">
              <Upload size={34} />
              <h3>Drop a 3D Mesh Here</h3>
              <p>Supports OBJ, GLB / glTF, PLY &amp; STL (even multi-million poly scans)</p>
              <button className="btn btn-hero" onClick={handleOpenDialog}>
                <FolderOpen size={15} /> Open 3D Mesh
              </button>
            </div>
          )}

          {/* Floating Viewport Controls (Top-Left) */}
          <div className="vp-toolbar">
            <div className="seg-group">
              <button
                className={`seg-btn ${viewTarget === "source" ? "active" : ""}`}
                onClick={() => setViewTarget("source")}
                disabled={!sourceMesh}
              >
                Source
              </button>
              <button
                className={`seg-btn ${viewTarget === "result" ? "active" : ""}`}
                onClick={() => setViewTarget("result")}
                disabled={!resultMesh}
              >
                Result
              </button>
              <button
                className={`seg-btn ${viewTarget === "overlay" ? "active" : ""}`}
                onClick={() => setViewTarget("overlay")}
                disabled={!resultMesh}
                title="Compare Result over translucent Source"
              >
                Ghost
              </button>
            </div>

            <div className="seg-group">
              {(["clay", "flat", "normal", "textured"] as ShadingMode[]).map((m) => (
                <button
                  key={m}
                  className={`seg-btn ${shadingMode === m ? "active" : ""}`}
                  onClick={() => setShadingMode(m)}
                  disabled={
                    m === "textured" &&
                    !texStatus?.hasSourceTexture &&
                    !texStatus?.hasResultTexture &&
                    !texStatus?.hasResultNormal &&
                    !texStatus?.hasResultAo
                  }
                  title={
                    m === "textured"
                      ? "Display PBR Material (Albedo + Normal + AO + Roughness/Metallic)"
                      : undefined
                  }
                >
                  {m === "clay"
                    ? "Clay"
                    : m === "flat"
                      ? "Flat"
                      : m === "normal"
                        ? "Normal"
                        : "Textured"}
                </button>
              ))}
            </div>

            <button
              className={`icon-pill ${showWireframe ? "active" : ""}`}
              onClick={() => setShowWireframe((v) => !v)}
              title="Toggle True Quad Wireframe"
            >
              <Grid3X3 size={14} /> Wire
            </button>

            <button
              className={`icon-pill ${showPoles ? "active-amber" : ""}`}
              onClick={() => setShowPoles((v) => !v)}
              title="Highlight Irregular Poles (3 / 5 / 6+)"
            >
              <CircleDot size={14} /> Poles
            </button>

            <button
              className={`icon-pill ${paintMode ? "active-cyan" : ""}`}
              onClick={() => {
                setPaintMode((v) => !v);
                if (!paintMode) setViewTarget("source");
              }}
              disabled={!sourceMesh}
              title="Paint Custom Edge-Flow Loops (P)"
            >
              <Paintbrush size={14} /> {paintMode ? "Painting..." : "Paint"}
            </button>

            <button
              className="icon-pill"
              onClick={() => setReframeNonce((n) => n + 1)}
              title="Reframe Camera (F)"
            >
              <RotateCcw size={14} />
            </button>
          </div>

          {/* Paint Mode Hint Banner */}
          {paintMode && (
            <div className="paint-banner">
              <Paintbrush size={14} />
              <span>
                <strong>Loop Painter Active:</strong> Left-drag to draw flow guides · Alt+Click to
                erase · Z to undo · ESC to finish
              </span>
              <button
                className="btn-xs"
                onClick={() => {
                  setPaintMode(false);
                  if (autoRemeshOnPaint && guideStrokes.length > 0) {
                    handleRunRemesh(false);
                  }
                }}
              >
                Done
              </button>
            </div>
          )}

          {/* Pole Legend */}
          {showPoles && activeHealth && (
            <div className="pole-legend">
              <span className="dot dot-amber" /> 3-Poles: {activeHealth.pole3Count}
              <span className="dot dot-pink" /> 5-Poles: {activeHealth.pole5Count}
              <span className="dot dot-red" /> 6+ Poles: {activeHealth.pole6plusCount}
            </div>
          )}

          {/* Drag & Drop Overlay */}
          {isDraggingFile && (
            <div className="drop-overlay">
              <Upload size={42} />
              <h3>Drop 3D Mesh to Load</h3>
              <p>OBJ • GLB / glTF • PLY • STL</p>
            </div>
          )}

          {/* Live Progress HUD (Bottom-Center) */}
          {progress && (
            <div className="progress-hud">
              <div className="progress-hud-top">
                <span className="progress-title">
                  SmartQuad Engine [{progress.stepNum}/{progress.totalSteps}]
                </span>
                <span className="progress-meta">
                  {Math.round(progress.progress * 100)}% • {progress.elapsedSecs.toFixed(1)}s
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.max(4, Math.round(progress.progress * 100))}%` }}
                />
              </div>
              <div className="progress-hud-bottom">
                <span className="progress-detail">{progress.detail}</span>
                <button className="btn-cancel" onClick={handleCancelRemesh}>
                  <X size={12} /> Cancel
                </button>
              </div>
            </div>
          )}

          {/* Status Bar (Bottom-Left) */}
          <div className={`status-pill ${errorMsg ? "is-error" : ""}`}>
            <span>{errorMsg ?? statusMsg}</span>
            {errorMsg && (
              <button className="status-close" onClick={() => setErrorMsg(null)}>
                <X size={12} />
              </button>
            )}
          </div>
        </main>

        {/* RIGHT INSPECTOR SIDEBAR */}
        <aside className="sidebar">
          {/* 1. MESH STATUS CARD */}
          <section className="card">
            <div className="card-header">
              <Box size={14} />
              <span>{sourceMesh ? sourceMesh.name : "No Mesh Loaded"}</span>
            </div>
            {sourceMesh && (
              <>
                <div className="stat-grid">
                  <div className="stat-box">
                    <span className="stat-label">Source</span>
                    <span className="stat-val">
                      {sourceMesh.health.faceCount.toLocaleString()}
                    </span>
                  </div>
                  <div className="stat-box">
                    <span className="stat-label">Health</span>
                    <span
                      className={`stat-badge ${
                        sourceMesh.health.isWatertight ? "badge-ok" : "badge-warn"
                      }`}
                    >
                      {sourceMesh.health.isWatertight
                        ? "Watertight"
                        : `${sourceMesh.health.openEdges} open / ${sourceMesh.health.nonManifoldEdges} NM`}
                    </span>
                  </div>
                </div>

                {shapeSummary && (
                  <div className="shape-profile-bar">
                    <div className="shape-profile-top">
                      <span>✦ {shapeSummary.styleLabel}</span>
                      <span>
                        {shapeSummary.alignedFrame
                          ? "OBB Aligned"
                          : `${Math.round(shapeSummary.primitiveCoverage * 100)}% Primitives`}
                      </span>
                    </div>
                    <div className="shape-profile-meta">
                      {shapeSummary.planeCount} planes • {shapeSummary.cylinderCount} cyls •{" "}
                      {shapeSummary.circleCount ?? 0} circles • {shapeSummary.curveCount ?? 0}{" "}
                      curves
                    </div>
                  </div>
                )}

                {resultMesh && (
                  <>
                    <div className="stat-grid" style={{ marginTop: 8 }}>
                      <div className="stat-box accent-box">
                        <span className="stat-label">Result Faces</span>
                        <span className="stat-val">
                          {resultMesh.health.faceCount.toLocaleString()}
                        </span>
                      </div>
                      <div className="stat-box accent-box">
                        <span className="stat-label">Quad Quality</span>
                        <span className="stat-val cyan-text">
                          {resultMesh.health.quadPercent.toFixed(1)}% Quads
                        </span>
                      </div>
                    </div>

                    <button
                      className="btn-multipass"
                      disabled={isBusy}
                      onClick={handlePromoteWorkingBase}
                      title="Use this clean remeshed result as the input base for a 2nd pass (e.g. Minimum Auto Zero-Waste) while keeping the original highest-res scan locked in the background for 4K PBR baking."
                    >
                      <Layers size={13} />
                      <span>
                        {workingBase?.active
                          ? `Use Result as Pass ${workingBase.passNumber + 1} Base`
                          : "Use Result as Pass 2 Base (Keep High-Res Bake)"}
                      </span>
                    </button>
                  </>
                )}

                {workingBase?.active && (
                  <div className="multipass-banner">
                    <div className="multipass-banner-top">
                      <span>✦ Pass {workingBase.passNumber} Base Active</span>
                      <button
                        className="multipass-reset-btn"
                        disabled={isBusy}
                        onClick={handleResetWorkingBase}
                        title="Switch back to remeshing directly from the original high-res source mesh"
                      >
                        <RotateCcw size={11} /> Reset
                      </button>
                    </div>
                    <div className="multipass-banner-meta">
                      Remesh Base: <strong>{workingBase.baseFaces.toLocaleString()}</strong> faces
                      {workingBase.baseIsWatertight ? " • Watertight" : ""}
                    </div>
                    <div className="multipass-banner-meta bake-lock-line">
                      <Lock size={10} /> Bake Lock: {workingBase.highResName} (
                      {workingBase.highResFaces.toLocaleString()} High-Res)
                    </div>
                  </div>
                )}
              </>
            )}
          </section>

          {/* 2. REMESH METHOD & PRIMARY ACTIONS */}
          <section className="card">
            <div className="card-header">
              <Sparkles size={14} />
              <span>Remesh Method & Density</span>
            </div>

            <div className="method-list">
              {(
                [
                  "smart_auto",
                  "intrinsic_flow",
                  "minimum_auto",
                  "adaptive_3to1",
                  "ribbon_first",
                  "normal_patch",
                ] as RemeshMethod[]
              ).map((m) => (
                <button
                  key={m}
                  className={`method-item ${method === m ? "selected" : ""}`}
                  onClick={() => {
                    setMethod(m);
                    setHeatmap(null);
                  }}
                >
                  <div className="method-title">{METHOD_META[m].title}</div>
                  <div className="method-sub">{METHOD_META[m].subtitle}</div>
                </button>
              ))}
            </div>

            <div className="control-row" style={{ marginTop: 10 }}>
              <label className="control-label">
                <span>{method === "minimum_auto" ? "Target Faces (Curved)" : "Target Faces"}</span>
                <input
                  type="number"
                  className="target-faces-input"
                  min={150}
                  max={1500000}
                  step={500}
                  value={targetFaces || ""}
                  onChange={(e) => {
                    const raw = e.target.value;
                    if (raw === "") {
                      setTargetFaces(0);
                      return;
                    }
                    const v = parseInt(raw, 10);
                    if (!Number.isNaN(v)) {
                      setTargetFaces(Math.min(1500000, Math.max(0, v)));
                    }
                  }}
                  onBlur={() => {
                    if (targetFaces < 150) setTargetFaces(150);
                  }}
                />
              </label>
              <input
                type="range"
                min={300}
                max={150000}
                step={500}
                value={Math.min(150000, targetFaces)}
                onChange={(e) => setTargetFaces(Number(e.target.value))}
              />
            </div>

            {method === "minimum_auto" && (
              <>
                <div className="control-row" style={{ marginTop: 6 }}>
                  <label className="control-label">
                    <span>Max Face Cap</span>
                    <input
                      type="number"
                      className="target-faces-input"
                      min={500}
                      max={1500000}
                      step={5000}
                      value={minMaxFaces || ""}
                      onChange={(e) => {
                        const raw = e.target.value;
                        if (raw === "") {
                          setMinMaxFaces(0);
                          return;
                        }
                        const v = parseInt(raw, 10);
                        if (!Number.isNaN(v)) {
                          setMinMaxFaces(Math.min(1500000, Math.max(0, v)));
                        }
                      }}
                      onBlur={() => {
                        if (minMaxFaces < 500) setMinMaxFaces(150000);
                      }}
                      title="Strict ceiling on maximum quads output by Minimum Auto"
                    />
                  </label>
                  <input
                    type="range"
                    min={1000}
                    max={500000}
                    step={2000}
                    value={Math.min(500000, minMaxFaces)}
                    onChange={(e) => setMinMaxFaces(Number(e.target.value))}
                  />
                </div>

                <div className="control-row" style={{ marginTop: 6 }}>
                  <label className="control-label">
                    <span>Visual Detail Fidelity</span>
                    <span className="cyan-text" style={{ fontWeight: 700, fontSize: 12 }}>
                      {minDetailLevel < 0.3
                        ? "Ultra-Low"
                        : minDetailLevel < 0.72
                          ? "Balanced Auto"
                          : "Crisp High"}
                    </span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={minDetailLevel}
                    onChange={(e) => setMinDetailLevel(Number(e.target.value))}
                  />
                </div>
              </>
            )}

            <div className="control-row" style={{ marginTop: 6 }}>
              <label className="control-label">
                <span>Ignore Small Bumps (Detail Filter)</span>
                <span className="val-pill">
                  {detailThreshold <= 0.01
                    ? "Off (All Detail)"
                    : `${Math.round(detailThreshold * 100)}%`}
                </span>
              </label>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={detailThreshold}
                onChange={(e) => setDetailThreshold(Number(e.target.value))}
                title="Flattens small surface bumps, embossed cast lettering, and scan speckles onto smooth macro shapes (planes, cylinders & organic surfaces) while preserving sharp structural corners and 4K Normal baking."
              />
            </div>

            <div className="toggle-row">
              <button
                className={`toggle-btn ${useSymmetry ? "on" : ""}`}
                onClick={() => setUseSymmetry((v) => !v)}
              >
                Symmetry X
              </button>
              <button
                className={`toggle-btn ${heatmap ? "on-amber" : ""}`}
                onClick={handleToggleHeatmap}
                disabled={!sourceMesh || isBusy}
              >
                <Flame size={13} />{" "}
                {heatmap
                  ? "Hide Map"
                  : method === "smart_auto" ||
                      method === "intrinsic_flow" ||
                      method === "minimum_auto"
                    ? "Preview Shapes"
                    : "Preview Map"}
              </button>
            </div>

            {/* Method-Specific Tuning Sliders */}
            <div className="tuning-group">
              {method === "smart_auto" && (
                <div className="auto-hint-box">
                  Automatically classifies hard-surface, hybrid, organic &amp; open shells, fits
                  planes, cylinders, 3D circles &amp; smooth flowing curves, aligns principal axes,
                  and locks concentric quad loops.
                  <div className="auto-hint-legend">
                    <span className="leg-plane">■ Planes</span>
                    <span className="leg-cyl">■ Cylinders</span>
                    <span className="leg-sphere">○ Circles</span>
                    <span className="leg-seam">━ Curves</span>
                  </div>
                </div>
              )}

              {method === "intrinsic_flow" && (
                <div className="auto-hint-box">
                  Solves a <strong>surface-intrinsic 4-RoSy cross-field &amp; quad lattice</strong>{" "}
                  guided by fitted barrels, analytical 3D circles, smooth curves &amp; principal
                  curvature — producing clean concentric rings, radial spoke flows &amp; organic
                  loops with <strong>zero voxel holes</strong>.
                  <div className="auto-hint-legend">
                    <span className="leg-plane">■ Planes</span>
                    <span className="leg-cyl">■ Cylinders</span>
                    <span className="leg-sphere">○ Circles</span>
                    <span className="leg-seam">━ Curves</span>
                  </div>
                </div>
              )}

              {method === "minimum_auto" && (
                <div className="auto-hint-box">
                  Automatically picks the <strong>lowest possible vertex &amp; quad count</strong>{" "}
                  without losing visual detail: snaps sharp plane corners, refines only curved
                  regions exceeding visual tolerance, and collapses flat faces down to{" "}
                  <strong>4 vertices</strong>.
                </div>
              )}

              {method === "adaptive_3to1" && (
                <>
                  <div className="slider-pair">
                    <div className="mini-slider">
                      <label>
                        <span>Pinch°</span>
                        <span>{pinchAngle}°</span>
                      </label>
                      <input
                        type="range"
                        min={6}
                        max={75}
                        value={pinchAngle}
                        onChange={(e) => setPinchAngle(Number(e.target.value))}
                      />
                    </div>
                    <div className="mini-slider">
                      <label>
                        <span>Steep°</span>
                        <span>{steepAngle}°</span>
                      </label>
                      <input
                        type="range"
                        min={3}
                        max={40}
                        value={steepAngle}
                        onChange={(e) => setSteepAngle(Number(e.target.value))}
                      />
                    </div>
                  </div>
                  <div className="slider-pair">
                    <div className="mini-slider">
                      <label>
                        <span>Passes</span>
                        <span>{adaptivePasses}</span>
                      </label>
                      <input
                        type="range"
                        min={1}
                        max={2}
                        step={1}
                        value={adaptivePasses}
                        onChange={(e) => setAdaptivePasses(Number(e.target.value))}
                      />
                    </div>
                    <div className="mini-slider">
                      <label>
                        <span>Steep Cap</span>
                        <span>{Math.round(adaptiveDensityCap * 100)}%</span>
                      </label>
                      <input
                        type="range"
                        min={0.15}
                        max={0.85}
                        step={0.05}
                        value={adaptiveDensityCap}
                        onChange={(e) => setAdaptiveDensityCap(Number(e.target.value))}
                      />
                    </div>
                  </div>
                </>
              )}

              {method === "ribbon_first" && (
                <div className="slider-pair">
                  <div className="mini-slider">
                    <label>
                      <span>Pinch°</span>
                      <span>{pinchAngle}°</span>
                    </label>
                    <input
                      type="range"
                      min={6}
                      max={75}
                      value={pinchAngle}
                      onChange={(e) => setPinchAngle(Number(e.target.value))}
                    />
                  </div>
                  <div className="mini-slider">
                    <label>
                      <span>Ribbon W</span>
                      <span>{ribbonWidth.toFixed(1)}</span>
                    </label>
                    <input
                      type="range"
                      min={1}
                      max={5}
                      step={0.2}
                      value={ribbonWidth}
                      onChange={(e) => setRibbonWidth(Number(e.target.value))}
                    />
                  </div>
                </div>
              )}

              {method === "normal_patch" && (
                <div className="slider-pair">
                  <div className="mini-slider">
                    <label>
                      <span>Patch Angle°</span>
                      <span>{patchAngle}°</span>
                    </label>
                    <input
                      type="range"
                      min={8}
                      max={65}
                      value={patchAngle}
                      onChange={(e) => setPatchAngle(Number(e.target.value))}
                    />
                  </div>
                  <button
                    className={`toggle-btn ${patchAdaptiveRefine ? "on" : ""}`}
                    style={{ alignSelf: "end", height: 30 }}
                    onClick={() => setPatchAdaptiveRefine((v) => !v)}
                  >
                    Refine Curves
                  </button>
                </div>
              )}

              {method !== "normal_patch" &&
                method !== "smart_auto" &&
                method !== "intrinsic_flow" &&
                method !== "minimum_auto" && (
                <div className="mini-slider" style={{ marginTop: 6 }}>
                  <label>
                    <span>Organic Ridge Sensitivity</span>
                    <span>{Math.round(organicSensitivity * 100)}%</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={0.8}
                    step={0.05}
                    value={organicSensitivity}
                    onChange={(e) => setOrganicSensitivity(Number(e.target.value))}
                  />
                </div>
              )}
            </div>

            <div className="cta-stack">
              <button
                className="btn btn-hero"
                onClick={() => handleRunRemesh(false)}
                disabled={!sourceMesh || isBusy}
              >
                <Wand2 size={15} /> Smart Quad Remesh
              </button>
              <button
                className="btn btn-secondary"
                onClick={() => handleRunRemesh(true)}
                disabled={!sourceMesh || isBusy}
                title="50% target faces for quick flow preview"
              >
                <Play size={14} /> Fast Draft
              </button>
            </div>
          </section>

          {/* 3. SOLVER & SCAN PREP (COLLAPSIBLE) */}
          <section className="card">
            <button
              className="collapse-header"
              onClick={() => setShowSolverSec((v) => !v)}
            >
              {showSolverSec ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <ShieldCheck size={14} />
              <span>Solver & Scan Prep</span>
            </button>

            {showSolverSec && (
              <div className="collapse-body">
                <select
                  className="select-input"
                  value={solver}
                  onChange={(e) => setSolver(e.target.value as SolverEngine)}
                >
                  <option value="auto">Smart Auto (Fresh Quads + CAD Exact)</option>
                  <option value="intrinsic_field">Intrinsic Flow Quads (SubD Cross-Field)</option>
                  <option value="field_aligned">Parallel Surface Nets (Fresh Orthogonal Quads)</option>
                  <option value="direct_exact">Direct Feature-Exact (Zero Gap Bridging)</option>
                  <option value="solid_wrap">Solid-Wrap (100% Blob-Proof)</option>
                </select>

                {solver !== "solid_wrap" && (
                  <div className="toggle-row">
                    <button
                      className={`toggle-btn ${healScanMesh ? "on" : ""}`}
                      onClick={() => setHealScanMesh((v) => !v)}
                    >
                      Heal Scan
                    </button>
                    <button
                      className={`toggle-btn ${closeScanHoles ? "on" : ""}`}
                      disabled={!healScanMesh}
                      onClick={() => setCloseScanHoles((v) => !v)}
                    >
                      Close Holes
                    </button>
                  </div>
                )}

                <div className="toggle-row">
                  <button
                    className={`toggle-btn ${singleSolidOnly ? "on" : ""}`}
                    onClick={() => setSingleSolidOnly((v) => !v)}
                  >
                    1 Solid Object
                  </button>
                  <button
                    className={`toggle-btn ${lockSharpLoops ? "on" : ""}`}
                    onClick={() => setLockSharpLoops((v) => !v)}
                  >
                    {lockSharpLoops ? <Lock size={12} /> : <Unlock size={12} />} Lock Loops
                  </button>
                </div>

                {solver !== "solid_wrap" && (
                  <button
                    className={`toggle-btn full-w ${preserveBoundary ? "on" : ""}`}
                    disabled={healScanMesh && closeScanHoles}
                    onClick={() => setPreserveBoundary((v) => !v)}
                  >
                    Preserve Open Borders
                  </button>
                )}
              </div>
            )}
          </section>

          {/* 4. TEXTURE & PBR HIGH-TO-LOW BAKER (COLLAPSIBLE) */}
          <section className="card">
            <button
              className="collapse-header"
              onClick={() => setShowTextureSec((v) => !v)}
            >
              {showTextureSec ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <ImageIcon size={14} />
              <span>Textures &amp; PBR Baker</span>
            </button>

            {showTextureSec && (
              <div className="collapse-body">
                <div className="auto-hint-box" style={{ padding: "6px 8px" }}>
                  {texStatus?.hasSourceTexture || texStatus?.hasSourceNormal ? (
                    <>
                      <strong>Source PBR:</strong> {texStatus.sourceWidth}×
                      {texStatus.sourceHeight} •{" "}
                      {[
                        texStatus.hasSourceTexture ? "Albedo" : null,
                        texStatus.hasSourceNormal ? "Normal" : null,
                        texStatus.hasSourceAo ? "AO" : null,
                        texStatus.hasSourceRoughness ? "Rough" : null,
                        texStatus.hasSourceMetallic ? "Metal" : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </>
                  ) : texStatus?.hasSourceUvs ? (
                    <>Source has UVs (bake High→Low Normal/AO or load a diffuse texture)</>
                  ) : (
                    <>Untextured mesh — use Bake PBR to capture High→Low Normal &amp; AO detail</>
                  )}
                  {(texStatus?.hasResultTexture ||
                    texStatus?.hasResultNormal ||
                    texStatus?.hasResultAo) && (
                    <div style={{ marginTop: 3, color: "var(--cyan)" }}>
                      Result ({texStatus.resultWidth}×{texStatus.resultHeight}):{" "}
                      {[
                        texStatus.hasResultTexture ? "Albedo" : null,
                        texStatus.hasResultNormal ? "Normal" : null,
                        texStatus.hasResultAo ? "AO" : null,
                        texStatus.hasResultRoughness ? "Rough" : null,
                        texStatus.hasResultMetallic ? "Metal" : null,
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                      {texStatus.resultIsBaked ? " (Baked)" : " (Reused)"}
                    </div>
                  )}
                </div>

                <div className="toggle-row">
                  <button
                    className={`toggle-btn ${textureMode === "none" ? "on" : ""}`}
                    onClick={() => setTextureMode("none")}
                    title="Skip UV transfer & baking during remesh for maximum speed (you can still click Bake PBR Now afterwards)"
                  >
                    Off (Fast)
                  </button>
                  <button
                    className={`toggle-btn ${textureMode === "reuse" ? "on" : ""}`}
                    onClick={() => setTextureMode("reuse")}
                    title="Transfer seam-safe UVs so remeshed quads reuse the original texture"
                  >
                    Reuse
                  </button>
                  <button
                    className={`toggle-btn ${textureMode === "bake" ? "on" : ""}`}
                    onClick={() => setTextureMode("bake")}
                    title="Auto-unwrap clean UV islands & bake High-to-Low PBR maps automatically"
                  >
                    Bake PBR
                  </button>
                </div>

                {(textureMode === "bake" || Boolean(resultMesh)) && (
                  <>
                    <div className="toggle-row">
                      {[1024, 2048, 4096].map((res) => (
                        <button
                          key={res}
                          className={`toggle-btn ${bakeResolution === res ? "on" : ""}`}
                          onClick={() => setBakeResolution(res)}
                        >
                          {res / 1024}K
                        </button>
                      ))}
                    </div>

                    <label
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        fontSize: 12,
                        color: "var(--text)",
                        cursor: "pointer",
                        padding: "2px 2px",
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={bakeNormal}
                        onChange={(e) => setBakeNormal(e.target.checked)}
                      />
                      <span>High → Low Normal Map (Tangent Space)</span>
                    </label>

                    <label
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 8,
                        fontSize: 12,
                        color: "var(--text)",
                        cursor: "pointer",
                        padding: "2px 2px",
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={bakeAo}
                        onChange={(e) => setBakeAo(e.target.checked)}
                      />
                      <span>Bake Ambient Occlusion (AO)</span>
                    </label>

                    {bakeAo && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingLeft: 18 }}>
                        <label
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 8,
                            fontSize: 11.5,
                            color: "var(--muted)",
                            cursor: "pointer",
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={multiplyAoIntoAlbedo}
                            onChange={(e) => setMultiplyAoIntoAlbedo(e.target.checked)}
                          />
                          <span>Multiply AO into Albedo</span>
                        </label>
                        <div className="toggle-row">
                          <button
                            className={`toggle-btn ${aoSamples === 16 ? "on" : ""}`}
                            onClick={() => setAoSamples(16)}
                          >
                            AO 16 Rays (Fast)
                          </button>
                          <button
                            className={`toggle-btn ${aoSamples === 32 ? "on" : ""}`}
                            onClick={() => setAoSamples(32)}
                          >
                            AO 32 Rays (Smooth)
                          </button>
                        </div>
                      </div>
                    )}
                  </>
                )}

                <div className="toggle-row">
                  <button
                    className="btn btn-secondary"
                    style={{ flex: 1, justifyContent: "center" }}
                    onClick={handleLoadTextureDialog}
                    disabled={!sourceMesh || isBusy}
                  >
                    <ImageIcon size={13} /> Load Albedo
                  </button>
                  {resultMesh && (
                    <button
                      className="btn btn-secondary"
                      style={{ flex: 1, justifyContent: "center" }}
                      onClick={handleBakeNow}
                      disabled={isBusy}
                      title="Auto-unwrap current result & bake High-to-Low PBR maps now"
                    >
                      <Flame size={13} /> Bake PBR Now
                    </button>
                  )}
                </div>

                {(texStatus?.hasResultTexture ||
                  texStatus?.hasResultNormal ||
                  texStatus?.hasResultAo ||
                  texStatus?.hasSourceTexture) && (
                  <button
                    className="toggle-btn full-w"
                    onClick={handleSaveTextureDialog}
                    disabled={isBusy}
                  >
                    <Download size={12} /> Save PBR Maps (PNG)
                  </button>
                )}
              </div>
            )}
          </section>

          {/* 5. CUSTOM PAINTED LOOPS (COLLAPSIBLE) */}
          <section className="card">
            <button
              className="collapse-header"
              onClick={() => setShowGuidesSec((v) => !v)}
            >
              {showGuidesSec ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <Paintbrush size={14} />
              <span>Painted Loops ({guideStrokes.length})</span>
            </button>

            {showGuidesSec && (
              <div className="collapse-body">
                <div className="toggle-row">
                  <button
                    className={`toggle-btn ${paintMode ? "on" : ""}`}
                    onClick={() => {
                      setPaintMode((v) => !v);
                      if (!paintMode) setViewTarget("source");
                    }}
                    disabled={!sourceMesh}
                  >
                    <Paintbrush size={13} /> {paintMode ? "Finish Painting" : "Paint on Surface"}
                  </button>
                  <button
                    className="btn-icon-sq"
                    onClick={() => setGuideStrokes((prev) => prev.slice(0, -1))}
                    disabled={guideStrokes.length === 0}
                    title="Undo Last Stroke"
                  >
                    <RotateCcw size={13} />
                  </button>
                  <button
                    className="btn-icon-sq"
                    onClick={() => setGuideStrokes([])}
                    disabled={guideStrokes.length === 0}
                    title="Clear All Painted Loops"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>

                <div className="mini-slider">
                  <label>
                    <span>Loop Snap Strength</span>
                    <span>{Math.round(guideSnapStrength * 100)}%</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={guideSnapStrength}
                    onChange={(e) => setGuideSnapStrength(Number(e.target.value))}
                  />
                </div>
                <button
                  className={`toggle-btn full-w ${autoRemeshOnPaint ? "on" : ""}`}
                  onClick={() => setAutoRemeshOnPaint((v) => !v)}
                >
                  Auto-Remesh on Paint Finish
                </button>
              </div>
            )}
          </section>

          {/* 5. LIVE NON-DESTRUCTIVE DETAIL & RELAX */}
          {resultMesh && (
            <section className="card">
              <button
                className="collapse-header"
                onClick={() => setShowLiveSec((v) => !v)}
              >
                {showLiveSec ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <Sliders size={14} />
                <span>Live Detail & Relax</span>
              </button>

              {showLiveSec && (
                <div className="collapse-body">
                  <div className="toggle-row">
                    <button
                      className={`toggle-btn ${detailProjection ? "on" : ""}`}
                      onClick={() => {
                        const next = !detailProjection;
                        setDetailProjection(next);
                        handleApplyLivePolish({ detailProjection: next });
                      }}
                    >
                      <Layers size={12} /> Detail Snap
                    </button>
                    <button
                      className={`toggle-btn ${pinRelaxBoundaries ? "on" : ""}`}
                      onClick={() => {
                        const next = !pinRelaxBoundaries;
                        setPinRelaxBoundaries(next);
                        handleApplyLivePolish({ pinRelaxBoundaries: next });
                      }}
                    >
                      <Pin size={12} /> Pin Borders
                    </button>
                  </div>

                  <div className="slider-pair">
                    <div className="mini-slider">
                      <label>
                        <span>Relax</span>
                        <span>{relaxIterations}</span>
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={15}
                        value={relaxIterations}
                        onChange={(e) => setRelaxIterations(Number(e.target.value))}
                        onMouseUp={() => handleApplyLivePolish()}
                        onTouchEnd={() => handleApplyLivePolish()}
                      />
                    </div>
                    <div className="mini-slider">
                      <label>
                        <span>Strength</span>
                        <span>{Math.round(relaxFactor * 100)}%</span>
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={0.9}
                        step={0.05}
                        value={relaxFactor}
                        onChange={(e) => setRelaxFactor(Number(e.target.value))}
                        onMouseUp={() => handleApplyLivePolish()}
                        onTouchEnd={() => handleApplyLivePolish()}
                      />
                    </div>
                  </div>
                  <div className="mini-slider" style={{ marginTop: 4 }}>
                    <label>
                      <span>Micro-Detail Subdiv</span>
                      <span>Level {microDetailLevels}</span>
                    </label>
                    <input
                      type="range"
                      min={0}
                      max={2}
                      step={1}
                      value={microDetailLevels}
                      onChange={(e) => {
                        const lvl = Number(e.target.value);
                        setMicroDetailLevels(lvl);
                        handleApplyLivePolish({ microDetailLevels: lvl });
                      }}
                    />
                  </div>
                </div>
              )}
            </section>
          )}
        </aside>
      </div>
    </div>
  );
}

export default App;
