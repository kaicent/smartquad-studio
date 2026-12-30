# Licensing & Commercial Terms

SmartQuad Studio is **dual-licensed** to stay genuinely open source for artists, researchers, and indie creators while protecting the project from closed-source cloning or proprietary redistribution by studios and software vendors.

---

## 1. Open-Source License — GNU AGPL v3.0 (`AGPL-3.0-only`)

Unless you hold a separate written **Commercial License** from the copyright holder, SmartQuad Studio is licensed under the **GNU Affero General Public License, Version 3.0** (see the full text in [LICENSE](./LICENSE)).

Under GNU AGPLv3:
- **Free to use, study, and share:** Anyone may run the desktop application for personal, educational, or commercial 3D art creation (note: **3D meshes, UVs, and baked PBR textures you export using SmartQuad Studio belong 100% to you** — AGPLv3 applies to the software code, *not* to the artwork you create with it).
- **Strict Strong Copyleft (Anti-Cloning Protection):**
  - If any company, studio, or vendor **copies, embeds, links, modifies, or redistributes** SmartQuad Studio (or any part of its Rust remeshing/baking engine) inside another application, DCC plugin (Blender/Maya/3ds Max/Houdini/Cinema 4D), game engine, or toolchain, they **must release the complete source code of the entire combined work under GNU AGPLv3**.
  - **Network / Cloud Protection (Affero Clause):** If any studio or SaaS platform modifies SmartQuad Studio and runs it on internal servers or as a cloud/web remeshing service for users over a network, they **must still publish the complete modified source code under GNU AGPLv3**.

---

## 2. Commercial License (For Closed-Source Studios & Vendors)

If you are a game studio, VFX/CAD vendor, SaaS platform, or enterprise that wants to:
- Embed SmartQuad Studio's Rust remeshing or PBR baking engine inside a **closed-source / proprietary** product, plugin, or game engine,
- Build private proprietary extensions or cloud services **without** releasing your source code under GNU AGPLv3, or
- Obtain dedicated commercial support, indemnification, or custom solver integration,

you must obtain a separate **Commercial License** directly from the copyright holder.

---

## 3. Trademark & Branding Notice

The GNU AGPLv3 license grants rights to the **source code only**. It does **not** grant permission to use the project name, logo, app icons, or brand identity to market or distribute modified or third-party builds as official releases. Forks or derivative works must be clearly rebranded so users are not misled about their origin.

---

## 4. Contributions (Dual-Licensing Preservation)

To keep both the open-source AGPLv3 edition and commercial dual-licensing viable, external pull requests and code contributions require the contributor to agree that their contributions may be distributed under both **GNU AGPLv3** and the project's **Commercial License**.

---

## 5. Third-Party Dependencies

SmartQuad Studio is built in clean-room native Rust and TypeScript on top of permissively licensed open-source libraries (Tauri, wgpu, Three.js, React, glam, rayon, serde, image, gltf — primarily MIT / Apache-2.0 / ISC). No third-party GPL or proprietary remesher code is included.
