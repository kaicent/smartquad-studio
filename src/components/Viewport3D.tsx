import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { invoke } from "@tauri-apps/api/core";
import {
  HeatmapPayload,
  PbrUrlSet,
  RenderMeshPayload,
  ShadingMode,
  ViewTarget,
} from "../types";

interface Viewport3DProps {
  sourceMesh: RenderMeshPayload | null;
  resultMesh: RenderMeshPayload | null;
  sourcePbrUrls: PbrUrlSet;
  resultPbrUrls: PbrUrlSet;
  viewTarget: ViewTarget;
  shadingMode: ShadingMode;
  showWireframe: boolean;
  showPoles: boolean;
  heatmap: HeatmapPayload | null;
  paintMode: boolean;
  useSymmetry: boolean;
  guideStrokes: [number, number, number][][];
  onAddStroke: (stroke: [number, number, number][], mirrored?: [number, number, number][]) => void;
  onEraseNearestStroke: (hit: [number, number, number]) => void;
  reframeNonce: number;
}

interface LoadedPbrTextures {
  albedo: THREE.Texture | null;
  normal: THREE.Texture | null;
  ao: THREE.Texture | null;
  roughness: THREE.Texture | null;
  metallic: THREE.Texture | null;
}

const EMPTY_PBR_TEX: LoadedPbrTextures = {
  albedo: null,
  normal: null,
  ao: null,
  roughness: null,
  metallic: null,
};

function useLoadedPbrTextures(urls: PbrUrlSet): LoadedPbrTextures {
  const [loaded, setLoaded] = useState<LoadedPbrTextures>(EMPTY_PBR_TEX);

  useEffect(() => {
    let cancelled = false;
    const created: THREE.Texture[] = [];
    const loader = new THREE.TextureLoader();

    const loadOne = (url: string | null, srgb: boolean): Promise<THREE.Texture | null> =>
      new Promise((resolve) => {
        if (!url) {
          resolve(null);
          return;
        }
        loader.load(
          url,
          (tex) => {
            if (cancelled) {
              tex.dispose();
              resolve(null);
              return;
            }
            tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
            tex.wrapS = THREE.RepeatWrapping;
            tex.wrapT = THREE.RepeatWrapping;
            tex.flipY = true;
            tex.anisotropy = 8;
            tex.needsUpdate = true;
            created.push(tex);
            resolve(tex);
          },
          undefined,
          () => resolve(null)
        );
      });

    Promise.all([
      loadOne(urls.albedo, true),
      loadOne(urls.normal, false),
      loadOne(urls.ao, false),
      loadOne(urls.roughness, false),
      loadOne(urls.metallic, false),
    ]).then(([albedo, normal, ao, roughness, metallic]) => {
      if (!cancelled) {
        setLoaded({ albedo, normal, ao, roughness, metallic });
      }
    });

    return () => {
      cancelled = true;
      for (const t of created) t.dispose();
    };
  }, [urls.albedo, urls.normal, urls.ao, urls.roughness, urls.metallic]);

  return loaded;
}

function createSolidGeometry(
  payload: RenderMeshPayload,
  overrideColors?: Float32Array | number[] | null
) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(payload.positions, 3));
  geo.setAttribute("normal", new THREE.BufferAttribute(payload.normals, 3));
  if (payload.uvs && payload.uvs.length > 0) {
    geo.setAttribute("uv", new THREE.BufferAttribute(payload.uvs, 2));
  }
  geo.setIndex(new THREE.BufferAttribute(payload.indices, 1));

  if (overrideColors && overrideColors.length === payload.positions.length) {
    if (overrideColors instanceof Float32Array) {
      geo.setAttribute("color", new THREE.BufferAttribute(overrideColors, 3));
    } else {
      geo.setAttribute("color", new THREE.Float32BufferAttribute(overrideColors, 3));
    }
  } else if (payload.colors && payload.colors.length === payload.positions.length) {
    geo.setAttribute("color", new THREE.BufferAttribute(payload.colors, 3));
  }
  geo.computeBoundingSphere();
  return geo;
}

function createWireGeometry(wirePositions: Float32Array | number[]) {
  const geo = new THREE.BufferGeometry();
  if (wirePositions instanceof Float32Array) {
    geo.setAttribute("position", new THREE.BufferAttribute(wirePositions, 3));
  } else {
    geo.setAttribute("position", new THREE.Float32BufferAttribute(wirePositions, 3));
  }
  return geo;
}

function createPointsObject(positions: Float32Array, color: number, size: number) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.PointsMaterial({
    color,
    size,
    sizeAttenuation: false,
    depthTest: true,
    transparent: true,
    opacity: 0.95,
  });
  return new THREE.Points(geo, mat);
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  sourceMesh,
  resultMesh,
  sourcePbrUrls,
  resultPbrUrls,
  viewTarget,
  shadingMode,
  showWireframe,
  showPoles,
  heatmap,
  paintMode,
  useSymmetry,
  guideStrokes,
  onAddStroke,
  onEraseNearestStroke,
  reframeNonce,
}) => {
  const srcPbr = useLoadedPbrTextures(sourcePbrUrls);
  const resPbr = useLoadedPbrTextures(resultPbrUrls);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshGroupRef = useRef<THREE.Group | null>(null);
  const overlayGroupRef = useRef<THREE.Group | null>(null);
  const guidesGroupRef = useRef<THREE.Group | null>(null);
  const pickTargetRef = useRef<THREE.Mesh | null>(null);

  // Live paint state refs
  const isDrawingRef = useRef(false);
  const activePtsRef = useRef<[number, number, number][]>([]);
  const activeLineRef = useRef<THREE.Line | null>(null);
  const paintPropsRef = useRef({
    paintMode,
    useSymmetry,
    bboxDiag: sourceMesh?.health.bboxDiag ?? 1.0,
    onAddStroke,
    onEraseNearestStroke,
  });

  paintPropsRef.current = {
    paintMode,
    useSymmetry,
    bboxDiag: sourceMesh?.health.bboxDiag ?? 1.0,
    onAddStroke,
    onEraseNearestStroke,
  };

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f17);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(
      42,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.01,
      5000
    );
    camera.position.set(2.4, 1.8, 3.2);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.75;
    controlsRef.current = controls;

    // Studio 3-point + hemisphere lighting
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.85);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.45);
    key.position.set(5, 8, 6);
    scene.add(key);

    const fill = new THREE.DirectionalLight(0x7dd3fc, 0.55);
    fill.position.set(-6, 3, -4);
    scene.add(fill);

    const rim = new THREE.DirectionalLight(0xc084fc, 0.45);
    rim.position.set(0, -5, -7);
    scene.add(rim);

    // Subtle ground grid
    const grid = new THREE.GridHelper(12, 24, 0x263248, 0x151d2b);
    grid.position.y = -1.2;
    scene.add(grid);

    const meshGroup = new THREE.Group();
    const overlayGroup = new THREE.Group();
    const guidesGroup = new THREE.Group();
    scene.add(meshGroup, overlayGroup, guidesGroup);
    meshGroupRef.current = meshGroup;
    overlayGroupRef.current = overlayGroup;
    guidesGroupRef.current = guidesGroup;

    // Pointer events for silky-smooth native BVH 3D surface loop painting
    // (Uses Rust SurfaceBvh raycast -> ~0.03ms per ray even on 5,000,000-face scans!)
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    // Live 3D cursor dot that hugs the exact surface while painting
    const cursorGeo = new THREE.SphereGeometry(1, 14, 14);
    const cursorMat = new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      depthTest: true,
    });
    const cursorDot = new THREE.Mesh(cursorGeo, cursorMat);
    cursorDot.visible = false;
    cursorDot.renderOrder = 25;
    scene.add(cursorDot);

    const screenToRay = (clientX: number, clientY: number): [[number, number, number], [number, number, number]] => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const o = raycaster.ray.origin;
      const d = raycaster.ray.direction;
      return [
        [o.x, o.y, o.z],
        [d.x, d.y, d.z],
      ];
    };

    const castBatchRust = async (
      rays: [[number, number, number], [number, number, number]][]
    ): Promise<THREE.Vector3[]> => {
      try {
        const res = await invoke<([[number, number, number], [number, number, number]] | null)[]>(
          "raycast_surface_rays",
          { rays }
        );
        const out: THREE.Vector3[] = [];
        const off = paintPropsRef.current.bboxDiag * 0.0012;
        for (const item of res) {
          if (!item) continue;
          const [pt, norm] = item;
          out.push(new THREE.Vector3(pt[0] + norm[0] * off, pt[1] + norm[1] * off, pt[2] + norm[2] * off));
        }
        return out;
      } catch {
        return [];
      }
    };

    let lastClientX = 0;
    let lastClientY = 0;
    let dragInFlight = false;
    let hoverInFlight = false;
    let queuedCoords: [number, number][] = [];

    const updateActiveLineGeometry = () => {
      const pts = activePtsRef.current;
      if (!activeLineRef.current || pts.length < 1) return;
      activeLineRef.current.geometry.dispose();
      activeLineRef.current.geometry = new THREE.BufferGeometry().setFromPoints(
        pts.map(([x, y, z]) => new THREE.Vector3(x, y, z))
      );
    };

    const flushDragQueue = async () => {
      if (dragInFlight || queuedCoords.length === 0) return;
      dragInFlight = true;
      const batchCoords = queuedCoords;
      queuedCoords = [];

      // Build dense interpolated rays along every mouse segment so fast sweeps never leave gaps!
      const rays: [[number, number, number], [number, number, number]][] = [];
      let prevX = lastClientX;
      let prevY = lastClientY;
      for (const [cx, cy] of batchCoords) {
        const distPx = Math.hypot(cx - prevX, cy - prevY);
        const steps = Math.min(12, Math.max(1, Math.ceil(distPx / 4)));
        for (let s = 1; s <= steps; s++) {
          const t = s / steps;
          rays.push(screenToRay(prevX + (cx - prevX) * t, prevY + (cy - prevY) * t));
        }
        prevX = cx;
        prevY = cy;
      }
      lastClientX = prevX;
      lastClientY = prevY;

      const hits = await castBatchRust(rays);
      dragInFlight = false;

      if (isDrawingRef.current && hits.length > 0) {
        const pts = activePtsRef.current;
        const minStep = paintPropsRef.current.bboxDiag * 0.0022;
        const minStepSq = minStep * minStep;
        let added = false;
        for (const h of hits) {
          if (pts.length > 0) {
            const last = pts[pts.length - 1];
            const dx = h.x - last[0];
            const dy = h.y - last[1];
            const dz = h.z - last[2];
            if (dx * dx + dy * dy + dz * dz < minStepSq) continue;
          }
          pts.push([h.x, h.y, h.z]);
          added = true;
        }
        if (added) {
          const lastHit = hits[hits.length - 1];
          cursorDot.position.copy(lastHit);
          const r = paintPropsRef.current.bboxDiag * 0.004;
          cursorDot.scale.setScalar(r);
          cursorDot.visible = true;
          updateActiveLineGeometry();
        }
      }

      if (isDrawingRef.current && queuedCoords.length > 0) {
        flushDragQueue();
      }
    };

    const onPointerDown = async (ev: PointerEvent) => {
      if (!paintPropsRef.current.paintMode || ev.button !== 0) return;
      if (!pickTargetRef.current) return;

      const rays = [screenToRay(ev.clientX, ev.clientY)];
      const hits = await castBatchRust(rays);
      if (hits.length === 0) return;
      const hit = hits[0];

      if (ev.altKey) {
        paintPropsRef.current.onEraseNearestStroke([hit.x, hit.y, hit.z]);
        return;
      }

      controls.enabled = false;
      isDrawingRef.current = true;
      lastClientX = ev.clientX;
      lastClientY = ev.clientY;
      queuedCoords = [];
      activePtsRef.current = [[hit.x, hit.y, hit.z]];

      const geo = new THREE.BufferGeometry().setFromPoints([hit]);
      const mat = new THREE.LineBasicMaterial({ color: 0xfbbf24, depthTest: true });
      const line = new THREE.Line(geo, mat);
      line.renderOrder = 20;
      guidesGroup.add(line);
      activeLineRef.current = line;
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (!paintPropsRef.current.paintMode) {
        cursorDot.visible = false;
        return;
      }

      if (isDrawingRef.current) {
        queuedCoords.push([ev.clientX, ev.clientY]);
        flushDragQueue();
        return;
      }

      // Lightweight surface hover cursor dot when Paint Mode is ON
      if (!hoverInFlight && pickTargetRef.current) {
        hoverInFlight = true;
        const ray = screenToRay(ev.clientX, ev.clientY);
        castBatchRust([ray]).then((hits) => {
          hoverInFlight = false;
          if (!paintPropsRef.current.paintMode || hits.length === 0) {
            cursorDot.visible = false;
            return;
          }
          cursorDot.position.copy(hits[0]);
          cursorDot.scale.setScalar(paintPropsRef.current.bboxDiag * 0.004);
          cursorDot.visible = true;
        });
      }
    };

    const finishStroke = async () => {
      if (!isDrawingRef.current) return;
      isDrawingRef.current = false;
      queuedCoords = [];
      controls.enabled = true;

      if (activeLineRef.current) {
        guidesGroup.remove(activeLineRef.current);
        activeLineRef.current.geometry.dispose();
        (activeLineRef.current.material as THREE.Material).dispose();
        activeLineRef.current = null;
      }

      const rawPts = activePtsRef.current;
      activePtsRef.current = [];
      if (rawPts.length >= 2) {
        // Resample, smooth & glue tightly onto the exact high-res Rust BVH surface!
        let pts = rawPts;
        try {
          const smoothed = await invoke<[number, number, number][]>("smooth_guide_stroke", {
            points: rawPts,
          });
          if (smoothed && smoothed.length >= 2) {
            pts = smoothed;
          }
        } catch {
          // fallback to raw surface hits
        }

        let mirrored: [number, number, number][] | undefined;
        if (paintPropsRef.current.useSymmetry) {
          const avgX = pts.reduce((s, p) => s + Math.abs(p[0]), 0) / pts.length;
          if (avgX > paintPropsRef.current.bboxDiag * 0.012) {
            const rawMirrored = pts.map<[number, number, number]>(([x, y, z]) => [-x, y, z]);
            try {
              const smM = await invoke<[number, number, number][]>("smooth_guide_stroke", {
                points: rawMirrored,
              });
              mirrored = smM && smM.length >= 2 ? smM : rawMirrored;
            } catch {
              mirrored = rawMirrored;
            }
          }
        }
        paintPropsRef.current.onAddStroke(pts, mirrored);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", finishStroke);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (!paintPropsRef.current.paintMode && cursorDot.visible) {
        cursorDot.visible = false;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", finishStroke);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Sync mesh & wireframe & poles
  useEffect(() => {
    const group = meshGroupRef.current;
    const overlays = overlayGroupRef.current;
    if (!group || !overlays) return;

    const clearGroup = (g: THREE.Group) => {
      while (g.children.length > 0) {
        const child = g.children[0];
        g.remove(child);
        if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
        const mat = (child as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      }
    };

    clearGroup(group);
    clearGroup(overlays);
    pickTargetRef.current = null;

    const activePayload =
      viewTarget === "result" && resultMesh
        ? resultMesh
        : viewTarget === "overlay" && resultMesh
          ? resultMesh
          : sourceMesh;

    if (!activePayload) return;

    const showingHeatmap = Boolean(heatmap && (viewTarget === "source" || !resultMesh));
    const solidGeo = createSolidGeometry(
      activePayload,
      showingHeatmap ? heatmap!.vertexColors : null
    );
    const hasColors = Boolean(solidGeo.getAttribute("color"));
    const hasUvs = Boolean(solidGeo.getAttribute("uv"));
    const showingResult = (viewTarget === "result" || viewTarget === "overlay") && Boolean(resultMesh);
    const activePbr: LoadedPbrTextures = showingResult
      ? {
          albedo: resPbr.albedo ?? srcPbr.albedo,
          normal: resPbr.normal ?? srcPbr.normal,
          ao: resPbr.ao ?? srcPbr.ao,
          roughness: resPbr.roughness ?? srcPbr.roughness,
          metallic: resPbr.metallic ?? srcPbr.metallic,
        }
      : srcPbr;
    const hasAnyPbrMap = Boolean(
      activePbr.albedo || activePbr.normal || activePbr.ao || activePbr.roughness || activePbr.metallic
    );

    let mat: THREE.Material;
    if (shadingMode === "normal" && !showingHeatmap) {
      mat = new THREE.MeshNormalMaterial({
        flatShading: false,
        normalMap: hasUvs && activePbr.normal ? activePbr.normal : null,
        normalScale: new THREE.Vector2(1, 1),
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
    } else if (shadingMode === "textured" && !showingHeatmap && hasUvs && hasAnyPbrMap) {
      mat = new THREE.MeshStandardMaterial({
        color: activePbr.albedo ? 0xffffff : 0xdbe7f5,
        map: activePbr.albedo ?? null,
        normalMap: activePbr.normal ?? null,
        normalScale: new THREE.Vector2(1, 1),
        aoMap: activePbr.ao ?? null,
        aoMapIntensity: activePbr.ao ? 0.9 : 0.0,
        roughnessMap: activePbr.roughness ?? null,
        roughness: activePbr.roughness ? 1.0 : 0.58,
        metalnessMap: activePbr.metallic ?? null,
        metalness: activePbr.metallic ? 1.0 : 0.05,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
    } else {
      const showBakedDetailInClay =
        shadingMode === "clay" && !showingHeatmap && hasUvs && showingResult && Boolean(resPbr.normal || resPbr.ao);
      mat = new THREE.MeshStandardMaterial({
        color: hasColors ? 0xffffff : viewTarget === "result" && resultMesh ? 0xdbe7f5 : 0xcbd5e1,
        vertexColors: hasColors,
        normalMap: showBakedDetailInClay ? (resPbr.normal ?? null) : null,
        normalScale: new THREE.Vector2(1, 1),
        aoMap: showBakedDetailInClay ? (resPbr.ao ?? null) : null,
        aoMapIntensity: showBakedDetailInClay && resPbr.ao ? 0.85 : 0.0,
        roughness: shadingMode === "flat" ? 0.55 : 0.42,
        metalness: 0.08,
        flatShading: shadingMode === "flat",
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
    }

    const solidMesh = new THREE.Mesh(solidGeo, mat);
    group.add(solidMesh);
    pickTargetRef.current = solidMesh;

    // Ghost source mesh in "overlay" comparison mode
    if (viewTarget === "overlay" && sourceMesh && resultMesh) {
      const ghostGeo = createSolidGeometry(sourceMesh, null);
      const ghostMat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.22,
        roughness: 0.6,
        depthWrite: false,
      });
      group.add(new THREE.Mesh(ghostGeo, ghostMat));
    }

    // True Quad Wireframe (exact polygon edges — zero triangle diagonals!)
    if (showWireframe && activePayload.wirePositions.length > 0) {
      const wireGeo = createWireGeometry(activePayload.wirePositions);
      const wireMat = new THREE.LineBasicMaterial({
        color: viewTarget === "result" && resultMesh ? 0x0ea5e9 : 0x1e293b,
        transparent: true,
        opacity: viewTarget === "result" && resultMesh ? 0.68 : 0.35,
      });
      group.add(new THREE.LineSegments(wireGeo, wireMat));
    }

    // Heatmap Pinch / Patch & Ribbon Loop Overlays
    if (showingHeatmap && heatmap) {
      if (heatmap.primaryLines.length > 0) {
        const g = createWireGeometry(heatmap.primaryLines);
        const m = new THREE.LineBasicMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.95,
        });
        overlays.add(new THREE.LineSegments(g, m));
      }
      if (heatmap.supportLines.length > 0) {
        const g = createWireGeometry(heatmap.supportLines);
        const m = new THREE.LineBasicMaterial({
          color: 0xe879f9,
          transparent: true,
          opacity: 0.85,
        });
        overlays.add(new THREE.LineSegments(g, m));
      }
    }

    // Pole Inspector Overlay (Valence 3 = Amber, Valence 5 = Magenta, Valence 6+ = Red)
    if (showPoles && activePayload.poles) {
      const { pole3Positions, pole5Positions, pole6Positions } = activePayload.poles;
      if (pole3Positions.length > 0) {
        overlays.add(createPointsObject(pole3Positions, 0xf59e0b, 7));
      }
      if (pole5Positions.length > 0) {
        overlays.add(createPointsObject(pole5Positions, 0xec4899, 7));
      }
      if (pole6Positions.length > 0) {
        overlays.add(createPointsObject(pole6Positions, 0xef4444, 8.5));
      }
    }
  }, [
    sourceMesh,
    resultMesh,
    srcPbr,
    resPbr,
    viewTarget,
    shadingMode,
    showWireframe,
    showPoles,
    heatmap,
  ]);

  // Sync painted 3D guide strokes (sleek thin glowing surface lines — no chunky tubes!)
  useEffect(() => {
    const group = guidesGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const c = group.children[0];
      group.remove(c);
      if ((c as THREE.Line).geometry) (c as THREE.Line).geometry.dispose();
      if ((c as THREE.Line).material) ((c as THREE.Line).material as THREE.Material).dispose();
    }

    for (const stroke of guideStrokes) {
      if (stroke.length < 2) continue;
      const vecs = stroke.map(([x, y, z]) => new THREE.Vector3(x, y, z));

      // Front surface-hugging bright cyan stroke (depth-tested so it sits cleanly ON the mesh!)
      const frontGeo = new THREE.BufferGeometry().setFromPoints(vecs);
      const frontMat = new THREE.LineBasicMaterial({
        color: 0x06f6ff,
        transparent: true,
        opacity: 0.98,
        depthTest: true,
      });
      const frontLine = new THREE.Line(frontGeo, frontMat);
      frontLine.renderOrder = 16;
      group.add(frontLine);

      // Subtle faint wrap-around x-ray hint so you can see where loops continue behind the mesh
      const backGeo = new THREE.BufferGeometry().setFromPoints(vecs);
      const backMat = new THREE.LineBasicMaterial({
        color: 0x06f6ff,
        transparent: true,
        opacity: 0.16,
        depthTest: false,
      });
      const backLine = new THREE.Line(backGeo, backMat);
      backLine.renderOrder = 14;
      group.add(backLine);
    }
  }, [guideStrokes]);

  // Reframe camera when a new source mesh loads or user hits Reframe (F)
  useEffect(() => {
    const payload = sourceMesh ?? resultMesh;
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!payload || !camera || !controls) return;

    const center = new THREE.Vector3(...payload.center);
    const r = Math.max(payload.radius, 0.05);
    const dist = r * 2.7;

    controls.target.copy(center);
    camera.position.set(center.x + dist * 0.65, center.y + dist * 0.45, center.z + dist * 0.85);
    camera.near = Math.max(0.001, r * 0.01);
    camera.far = Math.max(500, r * 120);
    camera.updateProjectionMatrix();
    controls.update();
  }, [sourceMesh?.name, reframeNonce]);

  return (
    <div
      ref={containerRef}
      className={`viewport-canvas ${paintMode ? "paint-cursor" : ""}`}
    />
  );
};
