# Cross-Platform Build Guide (Windows, macOS & Linux)

SmartQuad Studio is 100% pure Rust + Tauri v2 + `wgpu` (DirectX 12 / Vulkan / Metal), so the exact same codebase compiles natively on all three desktop platforms.

> **Why macOS & Linux installers cannot be linked directly on a Windows PC:**
> Tauri v2 links directly against native OS WebView/GUI SDKs (`WKWebView`/`AppKit` + Metal on macOS; `WebKitGTK 4.1` + GTK3 on Linux). The easiest way to produce all 3 installers automatically is the included GitHub Actions workflow, or building locally on macOS / Linux (or WSL2).

---

## Option 1 — Automatic Cloud Build for All 3 OSes (Recommended, Free on GitHub)

The workflow at `.github/workflows/release.yml` builds **Windows (`.msi`/`.exe`)**, **macOS Universal (`.dmg` for Apple Silicon + Intel)**, and **Linux (`.AppImage` & `.deb`)** in parallel:

```bash
git init
git add .
git commit -m "SmartQuad Studio v1.0.0"
git tag v1.0.0
git push origin main --tags
```

Or open your repository on GitHub → **Actions** → **Build & Release SmartQuad Studio** → **Run workflow**.
All installers are attached automatically to a Draft Release.

---

## Option 2 — Build Locally on macOS (Apple Silicon & Intel)

Requires Xcode Command Line Tools (`xcode-select --install`), Rust (`rustup`), and Node.js 20+:

```bash
npm ci
rustup target add aarch64-apple-darwin x86_64-apple-darwin
npm run tauri build -- --target universal-apple-darwin
```

Output: `src-tauri/target/universal-apple-darwin/release/bundle/dmg/SmartQuad Studio_1.0.0_universal.dmg`

---

## Option 3 — Build Locally on Linux (or Windows WSL2 Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf libssl-dev libvulkan-dev build-essential
npm ci
npm run tauri build
```

Outputs:
- `src-tauri/target/release/bundle/appimage/SmartQuad Studio_1.0.0_amd64.AppImage`
- `src-tauri/target/release/bundle/deb/smartquad-studio_1.0.0_amd64.deb`
