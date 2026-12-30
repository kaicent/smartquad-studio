# SmartQuad Studio

Standalone **Tauri v2 + Pure Native Rust** adaptive quad remesher desktop application.

## Features
- **100% Pure Native Rust Engine** — zero external binaries or Blender dependency.
- **3 Remesh Methods:**
  1. **Adaptive 3-to-1** — Schneiders 3-to-1 pure-quad refinement (coarse flat areas, dense curved detail, zero triangles or T-junctions).
  2. **Ribbon-First** — 4-RoSy field-aligned uniform quads + crease-pinned pole-drift relaxation.
  3. **Normal-Cluster Patches** — Smooth plane segmentation with structural border loops and optional curved-patch 3-to-1 refinement.
- **Fast Scan Prep & Guardrails:** Optional QEM Pre-Decimation, fast clean-mesh early-out Scan Healer, and watertight pure-quad **Solid-Wrap** rescue.
- **Interactive 3D Viewport (Three.js):**
  - Drag-and-drop import (`OBJ`, `GLB / glTF`, `PLY`, `STL`) + 3 built-in procedural demo meshes.
  - Export true quad meshes (`OBJ`, `PLY`, `GLB`).
  - True quad wireframe (no triangle diagonal clutter), Clay / Flat / Normal shading, Ghost before/after overlay.
  - Live **Curvature & Normal-Patch Heatmap**, **3 / 5 / 6+ Pole Inspector**, and thin-line **3D Surface Loop Painter** (`P`, Alt+Click erase, `Z` undo).
  - Non-blocking background threading (`rayon`) with live progress HUD and instant **Cancel** (`Esc`).
  - Non-destructive **Live Detail Snap & Boundary-Pinned Relax** sliders.

## Prerequisites (Windows)
1. **Rust toolchain:** https://rustup.rs (`winget install Rustlang.Rustup`)
2. **Node.js (LTS):** https://nodejs.org (`winget install OpenJS.NodeJS.LTS`)
3. **Visual Studio C++ Build Tools** (Desktop development with C++) & WebView2 (preinstalled on Windows 11).

## Run in Development
```powershell
npm install
npm run tauri dev
```

## Build Standalone Executable
```powershell
npm run tauri build
```
The compiled installer & standalone `.exe` will be created in `src-tauri/target/release/`.

## License
Dual-licensed under **GNU AGPL v3.0** ([LICENSE](./LICENSE)) and a **Commercial License** for closed-source studio/vendor integration. See [LICENSING.md](./LICENSING.md) for details. Artwork (meshes, UVs, and textures) exported with the application belongs 100% to the user.
