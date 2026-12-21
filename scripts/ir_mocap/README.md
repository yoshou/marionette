# Offline IR Mocap VRM Retargeting and Video Rendering

Generic offline tools for turning 3D IR marker clouds (`MK3D`) into tracked 15-bone poses (`IRTR`), baked glTF 2.0 animations (`.glb`) for any VRM 0.x avatar, and headless studio / comparison MP4 videos.

## Workflow

1. **Reconstruct 3D IR markers (Stargazer)**

   ```bash
   ./build/stargazer_ir_reconstruct \
     --db <capture.db> \
     --calib <parameters_ir.json> \
     --output <out_dir>/markers3d.bin
   ```

2. **Track 15-bone IR skeleton (Marionette)**

   ```bash
   ./marionette/build/marionette_ir_cli \
     --markers <out_dir>/markers3d.bin \
     --model marionette/data/TrackingModel.json \
     --default-pose marionette/data/DefaultPose.json \
     --output-poses <out_dir>/ir_poses.bin
   ```

3. **Retarget to any VRM 0.x avatar and bake `.glb`**

   ```bash
   cd marionette
   python -m scripts.ir_mocap.retarget_ir \
     --irtr <out_dir>/ir_poses.bin \
     --vrm <path/to/avatar.vrm> \
     --output-glb <out_dir>/motion.glb \
     --output-npz <out_dir>/motion.npz \
     --output-quality <out_dir>/quality.json
   ```

4. **Render studio full-body MP4 (and optional IR camera review MP4)**

   ```bash
   cd marionette
   python -m scripts.ir_mocap.render_video studio \
     --glb <out_dir>/motion.glb \
     --npz <out_dir>/motion.npz \
     --studio-mp4 <out_dir>/studio.mp4

   python -m scripts.ir_mocap.render_video review \
     --glb <out_dir>/motion.glb \
     --npz <out_dir>/motion.npz \
     --db <capture.db> \
     --calib <parameters_ir.json> \
     --mk3d <out_dir>/markers3d.bin \
     --review-mp4 <out_dir>/review.mp4
   ```

## Modules

- `vrm_rig.py`: Generic VRM 0.x / glTF 2.0 rig loader, FK, animation baker, and reader.
- `retarget_ir.py`: SO(3) smoothing, resampling, spine/neck/clavicle distribution, floor grounding, secondary bone chains, and blink baking.
- `render_vrm.py`: Headless EGL studio renderer using GLSL 430 SSBO skinning (supports arbitrary mesh and joint counts, MToon shade textures, and alpha cutouts).
- `render_video.py`: Full-body studio video and two-view IR camera overlay comparison renderer.
