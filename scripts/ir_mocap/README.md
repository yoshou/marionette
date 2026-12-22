# IR marker playback, VRM retargeting and video rendering

Marionette can track a Stargazer marker stream or a saved 3D marker cloud (`MK3D`). Both paths can write tracked 15-bone poses (`IRTR`) and an animated VRM 0.x avatar (`.glb`).

## IR20 playback over gRPC

From the Stargazer build directory, start the epipolar reconstruction pipeline with the IR calibration.

```bash
./stargazer_pose_stream --config ../config/reconstruction_point.json --calib ../config/parameters_ir.json
```

From the Marionette root, connect while playback is running. The default tracking model and reference pose are read from `data/`.

```bash
./build/marionette_ir_cli --endpoint 127.0.0.1:50051 \
  --vrm /path/to/avatar.vrm --output-glb motion.glb --output-poses ir_poses.bin
```

After playback ends, stop the server with Ctrl+C. The client writes the files when the stream closes. You can also stop the client with Ctrl+C or pass `--max-frames N` to finish after N valid poses.

Use a Stargazer build that forwards the capture time in milliseconds on `SubscribeSphere`. The CLI skips repeated or out-of-order timestamps. During detection it takes the newest available frame. During tracking it consumes frames in order and buffers up to 180 frames. The final log reports the skipped and rejected counts.

Poses with a median marker residual above `--redetect-err` (default 0.08 m) are marked invalid in IRTR and omitted from the animation. Ten consecutive failed estimates trigger a new search. GLB keys use elapsed capture time from the first valid pose, including gaps.

## File workflow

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
