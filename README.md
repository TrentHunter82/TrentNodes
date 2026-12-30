# Trent Nodes

Professional video processing, scene detection, and utility nodes for ComfyUI.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Nodes-orange)](https://github.com/comfyanonymous/ComfyUI)

---

## Canvas Tools in action

Keyboard and mouse tools for the ComfyUI canvas. Details for each tool are in [Canvas Tools](#canvas-tools-frontend-extensions).

<table>
<tr><td width="50%" valign="top"><b>Wire Tie</b><br><sub>Shift + right-drag across wires or nodes</sub><br><img src="assets/demos/wire_tie.gif" alt="Wire Tie demo"></td><td width="50%" valign="top"><b>Wire Tie: Pivots</b><br><sub>Left-click mid-drag to bend, Backspace to undo a pivot</sub><br><img src="assets/demos/wire_tie_pivots.gif" alt="Wire Tie: Pivots demo"></td></tr>
<tr><td width="50%" valign="top"><b>Canvas Text</b><br><sub>T</sub><br><img src="assets/demos/canvas_text.gif" alt="Canvas Text demo"></td><td width="50%" valign="top"><b>Grid Paste</b><br><sub>Ctrl + Shift + ; (add Alt to keep inputs wired)</sub><br><img src="assets/demos/grid_paste.gif" alt="Grid Paste demo"></td></tr>
<tr><td width="50%" valign="top"><b>Organize Group</b><br><sub>0, or Shift + Alt + O for compact</sub><br><img src="assets/demos/organize_group.gif" alt="Organize Group demo"></td><td width="50%" valign="top"><b>Noodle Wrangler</b><br><sub>Hover links and smart align, in the Trent Tools panel</sub><br><img src="assets/demos/noodle_wrangler.gif" alt="Noodle Wrangler demo"></td></tr>
<tr><td width="50%" valign="top"><b>Trent Tools</b><br><sub>Shift + Alt + C</sub><br><img src="assets/demos/trent_tools.gif" alt="Trent Tools demo"></td><td width="50%" valign="top"><b>Create Subgraph with Settings</b><br><sub>Shift + J</sub><br><img src="assets/demos/settings_subgraph.gif" alt="Create Subgraph with Settings demo"></td></tr>
<tr><td width="50%" valign="top"><b>VHS Swap</b><br><sub>Shift + V</sub><br><img src="assets/demos/vhs_swap.gif" alt="VHS Swap demo"></td><td width="50%" valign="top"><b>Reroute Roundup</b><br><sub>Shift + Alt + R</sub><br><img src="assets/demos/reroute_roundup.gif" alt="Reroute Roundup demo"></td></tr>
<tr><td width="50%" valign="top"><b>First Frame Grab</b><br><sub>Shift + Alt + F</sub><br><img src="assets/demos/first_frame_grab.gif" alt="First Frame Grab demo"></td><td width="50%" valign="top"><b>Queue Selected Output Nodes</b><br><sub>Shift + Alt + Q</sub><br><img src="assets/demos/queue_selected.gif" alt="Queue Selected Output Nodes demo"></td></tr>
<tr><td width="50%" valign="top"><b>Go To Executing Node</b><br><sub>E</sub><br><img src="assets/demos/go_to_executing.gif" alt="Go To Executing Node demo"></td><td width="50%" valign="top"><b>Group Fold</b><br><sub>Shift + Alt + Left / Right, or the arrow on a group title bar</sub><br><img src="assets/demos/group_fold.gif" alt="Group Fold demo"></td></tr>
</table>

---

## Installation

### Via ComfyUI Manager (Recommended)
Search for "Trent Nodes" in ComfyUI Manager and click Install.

### Via Comfy CLI
```bash
comfy node registry-install trentnodes
```

### Manual Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/TrentHunter82/TrentNodes.git
cd TrentNodes
pip install -r requirements.txt
```

## File and Server Access

ComfyUI has no login, so a path in a workflow can come from anyone who can
reach the server. Nodes and routes that take a file or folder path only read
and write inside the ComfyUI `input`, `output` and `temp` folders. A path
outside them fails with an "outside the allowed folders" error.

To use other folders, list them in the `TRENT_ALLOWED_PATHS` environment
variable before ComfyUI starts. Separate the folders with `:` on Linux and
macOS, and with `;` on Windows.

```bash
export TRENT_ALLOWED_PATHS="/data/footage:/home/me/projects"
```

```bat
set TRENT_ALLOWED_PATHS=D:\footage;E:\projects
```

A symlink inside an allowed folder that points outside it is refused. Add the
target folder to the list instead.

Nodes that take a server address (Ask Local LLM, H3 Skill Promptor, H3 Audio
Soundscaper, Molmo3 Ground) only contact this computer (`127.0.0.1`,
`localhost`). To use a server on another machine, list its host name or IP
address in `TRENT_ALLOWED_HOSTS`, separated by commas.

```bash
export TRENT_ALLOWED_HOSTS="192.168.1.20,llm-box"
```

The folder dialogs and the node buttons (Browse, Clear slot, First Frame Grab,
Text Holdup, the dial Save, Codex sign-in) call routes on the ComfyUI server.
Each route answers only a request that comes from the ComfyUI page on this
computer and that carries a session token, which changes at each ComfyUI
start. A request from another web site, from another computer, or through a
proxy is refused. To use the dialogs and buttons from another address (a LAN
address, a reverse proxy, a tunnel), list each name or IP address that you
type in the browser in `TRENT_SERVER_NAMES`, separated by commas.

```bash
export TRENT_SERVER_NAMES="192.168.1.5,comfy.example.com"
```

Every person who can reach a listed address can use the dialogs and buttons,
so list an address only on a network that you trust. A reverse proxy must
keep the `Host` header or send `X-Forwarded-Host`. A tunnel that forwards raw
TCP (`ssh -R`, `ngrok tcp`) or a proxy that adds no forwarding header looks
like a local program to the server, so the routes cannot refuse it. Do not
publish the ComfyUI port in that way.

The models that ship their own code on Hugging Face (BiRefNet, Mage-VL,
MiniCPM-V) load at one fixed commit, so a later change in those repos is
never run.

## Contents

- [Trent/Video](#trentvideo) (18)
- [Trent/Image](#trentimage) (26)
- [Trent/Compositing](#trentcompositing) (1)
- [Trent/Animation](#trentanimation) (2)
- [Trent/Keyframes](#trentkeyframes) (4)
- [Trent/Masks](#trentmasks) (6)
- [Trent/PSD](#trentpsd) (8)
- [Trent/Audio](#trentaudio) (6)
- [Trent/LipSync](#trentlipsync) (11)
- [Trent/MiniMax](#trentminimax) (25)
- [Trent/VLM](#trentvlm) (15)
- [Trent/Prompt](#trentprompt) (1)
- [Trent/Text](#trenttext) (9)
- [Trent/Utilities](#trentutilities) (14)
- [Trent/Utils](#trentutils) (5)
- [Trent/Flow](#trentflow) (2)
- [Trent/Optimization](#trentoptimization) (1)
- [Trent/Segmentation](#trentsegmentation) (1)
- [Trent/API](#trentapi) (1)
- [Trent/Testing](#trenttesting) (1)
- [Canvas Tools](#canvas-tools-frontend-extensions)

## Nodes

157 nodes, all under the `Trent/` category. Each clip shows the node in a small workflow.

### Trent/Video

<table>
<tr>
<td width="50%" valign="top">

**Batch Slowdown**

Slows a batch down or speeds it up with frame duplication or sampling.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/BatchSlowdown.gif" alt="Batch Slowdown clip">

<details><summary>Details</summary>

GPU-accelerated frame duplication to slow down image, mask, or latent batches. Supports multiple input modes: direct multiplier (2x, 3x, 1.5x), target frame count, or FPS conversion (24fps to 60fps). Features smart decimal distribution for non-integer slowdowns and optional speedup mode for sampling every Nth frame.

</details>

</td>
<td width="50%" valign="top">

**Chop Cuts**

Finds the scene cuts in a video and saves each scene as an MP4 file.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ChopCuts.gif" alt="Chop Cuts clip">

<details><summary>Details</summary>

Accurate scene detection and video splitting. Automatically detects cuts, fades, and transitions using multi-metric analysis, then exports each scene as a separate MP4 file with a detailed report of cut locations and timestamps. For cut *detection* alone, Cut Detective above is substantially more accurate; Chop Cuts remains the node that splits a clip into per-scene MP4 files.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Control Overlay Rodeo**

Plays a video with its control maps on top, and mixes the layers live.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ControlOverlayRodeo.gif" alt="Control Overlay Rodeo clip">

<details><summary>Details</summary>

In-node player that overlays control maps on an image or frame batch. Optional `depth`, `hed`, `canny` and `pose` IMAGE inputs take the outputs of any preprocessor nodes (lineart works in `hed`, OpenPose in `pose`). Each layer gets an on/off toggle, an opacity slider and a blend mode (edge and pose layers default to screen, so their black background drops out). Presets switch common combinations, and play/pause, ±1 frame, a scrubber, loop and a full-screen Expand view (Space, arrow keys, Esc) handle playback at the `fps` you set. A layer with fewer frames holds its last frame, so one image pairs with a full control batch. `max_preview_size` caps the preview frames (0 = full resolution). The `images` output is the same mix at the source resolution, one frame per frame of the longest layer; layer changes preview at once and reach the output on the next queue. Layer settings save with the workflow.

*Control Overlay Rodeo (control-map overlay player)*

> Play an image or frame batch with its control maps overlaid, right
> inside the node. Connect any of `depth`, `hed`, `canny` and `pose`
> from your preprocessor nodes, then toggle each layer, set its
> opacity and blend mode, use presets like Pose + Canny, scrub, step
> frames, loop, and expand to full screen. The preview updates live
> in the browser, and the `images` output carries the same mix at
> full resolution. Find it under **Trent/Video**.

</details>

</td>
<td width="50%" valign="top">

**CorridorKey Green Screen Keyer**

Neural green screen keying using CorridorKey (Corridor Digital).

<sub>No clip: the node cannot download its model weights: the Hugging Face repository nikopueringer/CorridorKey returns 401, and the node then passes the frames through with an empty matte</sub>

<details><summary>Details</summary>

Neural green screen keying using CorridorKey (Corridor Digital). Instead of producing binary masks, it unmixes true foreground color from the green background, preserving semi-transparent details like hair, motion blur, and out-of-focus edges. Outputs clean straight foreground color, a linear alpha matte, and a composited preview. Uses BiRefNet for automatic alpha hint generation when no mask is provided. Features CNN refiner control, green spill removal, auto-despeckle for tracking markers, edge feathering, and mask expansion. Supports custom background images, transparent RGBA output, and multiple chroma key colors (green, blue, aqua, white, black).

*CorridorKey Green Screen Keyer*

> Neural green screen keying using **CorridorKey** (Corridor Digital).
> Instead of producing binary masks, it **unmixes true foreground color**
> from the green background, preserving semi-transparent details like
> hair, motion blur, and out-of-focus edges. Outputs clean foreground,
> alpha matte, and composite preview. Uses **BiRefNet** for automatic
> alpha hint generation when no mask is provided.
> Find it under **Trent/Video**.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Cross Dissolve with Overlap**

Cross-dissolves two clips over a set number of frames.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CrossDissolveOverlap.gif" alt="Cross Dissolve with Overlap clip">

<details><summary>Details</summary>

Creates smooth frame transitions with configurable overlap duration. Blends adjacent frames for professional video effects.

</details>

</td>
<td width="50%" valign="top">

**Cut Detective**

Finds every shot boundary and makes a film strip and a shot table.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentCutDetective.gif" alt="Cut Detective clip">

<details><summary>Details</summary>

Neural shot-boundary detection with a film-strip preview. Finds every cut in a clip, says what kind of cut each one is, and hands the cut list to the H3 Auto Prompt Generator.

- **Detectors.** The `detector` widget defaults to `auto`, which tries [OmniShotCut](https://github.com/UVA-Computer-Vision-Lab/OmniShotCut) first: a 2026 shot-query video Transformer from the UVA Computer Vision Lab, range F1 0.883 against 0.814 for both TransNetV2 and AutoShot, and the only one of the three that labels a boundary as a dissolve, wipe, fade, whip-pan or sudden jump instead of just flagging it. `transnetv2` is the proven baseline, ships its weights in the wheel, runs on CPU, and reports hard cuts only. `classic` is the frame-difference detector Chop Cuts uses — no model, no download, and a safety net rather than a peer.
- **Knowing which detector ran.** A cascade that quietly slides down to `classic` would hand H3 a worse cut list with nothing to show for it. The `detector_used` output names what actually ran, the report headlines a fallback, the film-strip subtitle flags it, and the console logs it as a warning. `fallback_policy` sets how far `auto` may fall: `cascade` (all three), `neural_only` (never `classic`), or `strict` (OmniShotCut or an error).
- **Tuning.** `sensitivity` drives TransNetV2's threshold and the classic detector's, and OmniShotCut ignores it — it predicts shot ranges directly. Its real knob is `omnishotcut_overlap`, the overlap between 100-frame inference windows; raise it when a boundary near a window edge looks wrong. Move `sensitivity` on the OmniShotCut path and the report says it did nothing.
- **Outputs.** `cut_times` (comma-separated seconds), `shot_table` (one readable line per shot), `film_strip` (a labelled contact sheet with a colour-coded cut marker per shot and a proportional timeline ribbon), `report`, `cuts_json`, `num_shots`, `detector_used`.
- **Film strip.** One thumbnail per shot by default; `thumbs_per_shot` samples further into long shots. The first card of a shot is always the frame right after the cut, and only it carries the coloured edge, so a boundary stays legible when a shot wraps across rows. Shots are never dropped to fit the sheet — the thumb count degrades instead, and the subtitle says so.
- **Feeding H3.** Wire `cut_times` into the H3 Auto Prompt Generator's `cut_times` input. The VLM is then told to write exactly those shots, and the assembler forces the `[Shot N]` times onto the measured cuts instead of rescaling them proportionally. Any of the three string outputs works — the parser also reads timecodes, `[Shot N] At MM:SS.mmm` labels, and hand-typed lists across several lines.

OmniShotCut is not on PyPI and is not installed automatically. Install it with `--no-deps`, which matters: its `requirements.txt` pins `transformers==4.57.3` and its `pyproject` lists torch, so a plain install can downgrade a working ComfyUI environment.

```bash
pip install --no-deps git+https://github.com/UVA-Computer-Vision-Lab/OmniShotCut.git
```

It needs CUDA, and downloads a 164 MB checkpoint from HuggingFace on first use. Without it, Cut Detective falls back to TransNetV2.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Frame Ramp Boogie**

Adds blended frames with an easing curve for smooth slow motion.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FrameRampBoogie.gif" alt="Frame Ramp Boogie clip">

<details><summary>Details</summary>

GPU-accelerated frame interpolation that inserts blended intermediate frames between consecutive frame pairs. Features configurable easing curves (linear, ease in/out, cubic bezier with presets) and region targeting (full batch, start, middle, end). Creates smooth slow-motion with actual frame blending instead of simple duplication.

</details>

</td>
<td width="50%" valign="top">

**Get Latest Image From Folder**

Loads the newest image in a folder.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/GetLatestImageFromFolder.gif" alt="Get Latest Image From Folder clip">

<details><summary>Details</summary>

Read the most recent image from a folder. Designed for iterative auto-queue workflows: wire the output folder of SaveImage back to this node to feed the previous frame into the next iteration. Handles empty folders via a fallback mode. Returns frame_count to drive the next video frame index.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Kandinsky Video SR Upscale (Trent)**

Upscales a video with Kandinsky Video SR, with a speed setting for its attention.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/KandinskyVideoSRUpscaleTrent.gif" alt="Kandinsky Video SR Upscale (Trent) clip">

<details><summary>Details</summary>

Kandinsky Video SR Upscale with the NABLA attention keep threshold (nabla_P) exposed for speed. Needs the ComfyUI-KandinskySR pack.

</details>

</td>
<td width="50%" valign="top">

**Latest Video Final Frame**

Finds the newest video in a folder and returns its last frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatestVideoFinalFrameNode.gif" alt="Latest Video Final Frame clip">

<details><summary>Details</summary>

Retrieves the last frame from the newest video file in a folder. Streamlines iterative video generation workflows.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Latest Video Last N Frames**

Finds the newest video in a folder and returns its last frames.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatestVideoLastFramesNode.gif" alt="Latest Video Last N Frames clip">

<details><summary>Details</summary>

Extracts the final N frames from the most recently modified video in a specified directory. Useful for monitoring render outputs.

</details>

</td>
<td width="50%" valign="top">

**MatAnyone Video Matte**

Makes a stable matte of a person or character through a whole video.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MatAnyoneMatte.gif" alt="MatAnyone Video Matte clip">

<details><summary>Details</summary>

Temporally-consistent video matting using MatAnyone (CVPR 2025). Given a single initial mask (or auto-generated via BiRefNet), propagates it across all video frames with memory-based temporal consistency. Produces flicker-free alpha mattes for compositing over chroma key or custom backgrounds. All compositing is GPU-accelerated via torch.lerp.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Save Transparent Video**

Saves frames and masks as a video with transparency.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/SaveTransparentVideo.gif" alt="Save Transparent Video clip">

<details><summary>Details</summary>

Export image batches as video with alpha channel transparency. Three output formats: Animated WebP (good compression, browser-ready), ProRes 4444 MOV (lossless for DaVinci Resolve / After Effects), and PNG image sequence (universal lossless fallback). Alpha is sourced from an optional MASK input, the 4th channel of RGBA images, or defaults to fully opaque. Supports mask auto-resize, single-mask-to-batch broadcast, and configurable quality/FPS. All alpha compositing is GPU-accelerated.

</details>

</td>
<td width="50%" valign="top">

**Sawed-off Shot Load**

Loads a video, finds its cuts, and gives you one shot at a time.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentLoadVideoShots.gif" alt="Sawed-off Shot Load clip">

<details><summary>Details</summary>

Upload or drag in a video and get its frames and audio. With `split_into_shots` on, click **Analyze** to find every cut (same detectors as Cut Detective). The node then outputs one shot at a time, with its slice of the audio, a zero-padded `shot_number` for file names (`digits` sets the length) and the `start_frame` / `end_frame` of the shot in the source video.

- The preview on the node shows exactly the frames that go out. After an analysis it follows the `shot` number by itself. `add_frames_start` / `add_frames_end` move the cut when it looks wrong; negative numbers trim.
- The status line shows the shot, the shot count and the frame range, for example `shot 00002 of 45 | frames 104-186 (83) | 3.46 s`.
- Analyze and the preview run this node alone. They do not queue the workflow and do not change seeds.
- The video is analyzed once at thumbnail size and only the selected shot is decoded at full size, so long films work. The cut list is saved in `user/default/trentnodes/shot_cache`, so a shot number means the same frames in every session.
- To process every shot, set `shot` to increment and queue a batch. A shot number past the last shot is not an error: `shot_count` and `fps` still come out, and everything connected to the shot outputs is skipped.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Video Align To Stylized Frame**

Shifts a whole video so that its first frame fits a stylized reference.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VideoAlignToStylizedFrame.gif" alt="Video Align To Stylized Frame clip">

<details><summary>Details</summary>

Shifts a whole video batch on X and Y so its first frame lines up with a stylized reference image. Use it to fix drift after style transfer before compositing or blending.

</details>

</td>
<td width="50%" valign="top">

**Video Degradation (TrentNodes)**

Adds blur, noise and compression damage to make training pairs.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VideoDegradation.gif" alt="Video Degradation (TrentNodes) clip">

<details><summary>Details</summary>

Apply configurable, temporally coherent degradation to video frame batches for generating synthetic training pairs. 15 built-in presets (mild, moderate, severe, phone_indoor, social_media_reupload, zoom_call, dashcam, night_handheld, old_youtube, old_vhs, shaky_handheld, security_cam, livestream, old_film, underwater) or full custom control. Supports motion blur (directional with angle modes), defocus blur (uniform, breathing, rack focus, edge softness), noise (gaussian, poisson, film grain, sensor, mixed), compression artifacts (JPEG, H.264, blockiness), chromatic aberration, temporal flicker, resolution degradation, color degradation, interlacing, rolling shutter, vignette, and lens distortion. Outputs degraded frames plus a JSON degradation map. All operations GPU-accelerated.

*Video Degradation*

> Apply configurable, **temporally coherent degradation** to video frames
> for generating synthetic training pairs. 15 built-in presets (VHS,
> dashcam, security cam, old film, underwater, and more) plus full custom
> control over motion blur, defocus, noise, compression artifacts,
> chromatic aberration, interlacing, rolling shutter, and lens distortion.
> Find it under **Trent/Video**.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Video Folder Analyzer**

Reports resolution, frame rate, length and codec for each video in a folder.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VideoFolderAnalyzer.gif" alt="Video Folder Analyzer clip">

<details><summary>Details</summary>

Scans directories for video files and generates detailed reports including resolution, frame rate, codec, duration, and file size. Outputs as text, JSON, or markdown.

</details>

</td>
<td width="50%" valign="top">

**Video Folder Cowboy**

Loads the videos of a folder one at a time, in natural sort order.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VideoFolderCowboy.gif" alt="Video Folder Cowboy clip">

<details><summary>Details</summary>

Directory iterator for video files with natural sorting (vid1 < vid2 < vid10). Browse folders with a built-in file browser dialog, load frames via OpenCV with configurable frame skipping, max frame limits, and start frame offset. Supports glob patterns, sorted subdirectory processing, and configurable index overflow handling (wrap, clamp, error). Returns frames as IMAGE batch plus filename, total video count, file path, frame count, and FPS.

</details>

</td>
</tr>
</table>

### Trent/Image

<table>
<tr>
<td width="50%" valign="top">

**Align Stylized Frame**

Lines a stylized frame up with its original frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AlignStylizedFrame.gif" alt="Align Stylized Frame clip">

<details><summary>Details</summary>

Aligns AI-stylized images (Flux img2img restyles etc.) back to their original source frame. Global alignment uses differentiable affine estimation — FFT phase-correlation seeding plus Adam refinement on contrast-normalized edge maps — recovering translation, scale, and optionally rotation and anisotropic scale to sub-pixel precision, with an ECC fallback that guarantees the output is never worse than the input. Subject-preserving mode uses BiRefNet for segmentation, DWPose shoulder matching (centroid/area fallback for non-person subjects), and pastes the untouched stylized subject at the corrected position. Ghost removal and border-gap fills use **big-lama** by default (purpose-built removal model, Apache-2.0, ~196MB auto-download from GitHub, single forward pass) with **Netflix VOID** (Apache-2.0, via ComfyUI core, weights in standard model folders) selectable as a diffusion option — note VOID is a video model run on a replicated 5-frame clip for stills, is much slower, and in testing LaMa matched or beat it on single frames; VOID is the intended engine for future video-batch fills. The old `sd_inpaint` option maps to `lama` automatically (SD 1.5 backend removed). The `score_map` visualization shows per-pixel alignment residual before/after. Notes: the difference_map output is a 2x-wide side-by-side diagnostic image, not a same-size frame; with `inpaint_method=none` the inpaint_mask output excludes the pasted subject so it is safe for an external inpainting pass; batches use frame-0 geometry for all frames.

</details>

</td>
<td width="50%" valign="top">

**Bevel/Emboss Effect**

Adds a Photoshop-style bevel or emboss effect on the GPU.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/BevelEmboss.gif" alt="Bevel/Emboss Effect clip">

<details><summary>Details</summary>

Applies depth and dimensionality to images through configurable bevel and emboss filters. Includes adjustable angle, depth, and smoothing parameters.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Black Bar Cinema Scope**

Black bars turn wide footage into a 16:9 frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/BlackBarCinemaScope.gif" alt="Black Bar Cinema Scope clip">

<details><summary>Details</summary>

Adds cinematic black bars (letterbox/pillarbox) to images for widescreen aspect ratios. Supports standard presets (16:9, 2.35:1 Cinemascope, 2.39:1 Anamorphic, 2.76:1 Ultra Panavision, etc.) plus custom ratio override. GPU-accelerated.

</details>

</td>
<td width="50%" valign="top">

**Black Bar Crop**

Finds black bars and crops them off.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/BlackBarCrop.gif" alt="Black Bar Crop clip">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Browser Download**

Saves images and downloads them through the browser.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/BrowserDownload.gif" alt="Browser Download clip">

<details><summary>Details</summary>

Saves images and automatically triggers a browser download to your local machine. Perfect for remote or headless ComfyUI setups.

</details>

</td>
<td width="50%" valign="top">

**Cherry Pick Frames**

Picks frames from a batch: first, last, by index, or every Nth.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CherryPickFrames.gif" alt="Cherry Pick Frames clip">

<details><summary>Details</summary>

Flexible frame selector with multiple modes for extracting specific frames from image batches. Supports first N frames, last N frames, specific indices (comma-separated like "0,5,10,75"), or every Nth frame. Dynamic outputs adjust based on your selection. Perfect for grabbing keyframes, endpoints, or evenly-spaced samples from video batches.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Chroma Strip Overlay**

Adds a green strip with an overlay image to the side of a video.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ChromaStripOverlay.gif" alt="Chroma Strip Overlay clip">

<details><summary>Details</summary>

Places a chroma key green strip on the side of a video frame with an overlay image composited on top. Designed for keying in NLEs like Premiere Pro.

</details>

</td>
<td width="50%" valign="top">

**Deep Denoise**

Removes noise from images and frame batches with a neural denoiser.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/DeepDenoise.gif" alt="Deep Denoise clip">

<details><summary>Details</summary>

Neural denoising for images and frame batches. SCUNet handles real camera / compression noise blind; DRUNet gives a tunable noise level. Optional self-ensemble and temporal smoothing.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Easiest Green Screen**

One node cuts out the subject and puts it on green.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/EasiestGreenScreen.gif" alt="Easiest Green Screen clip">

<details><summary>Details</summary>

One-click background removal and chroma key replacement using BiRefNet AI segmentation. Composites foreground over a solid color background (green, blue, aqua, white). Features edge refinement with dilate/erode/feather controls, temporal smoothing for flicker-free video batches, optional custom background images, and resolution presets (512/768/1024). All operations GPU-accelerated.

</details>

</td>
<td width="50%" valign="top">

**Grab First Frame**

Returns the first frame of a batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/GrabFirstFrame.gif" alt="Grab First Frame clip">

<details><summary>Details</summary>

Returns the first frame from a batch of images. One input, one output, zero settings.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Grab Last Multiple Frames**

Returns the last frames of a batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/GrabLastFrames.gif" alt="Grab Last Multiple Frames clip">

</td>
<td width="50%" valign="top">

**Image Batch Analyzer**

Measures bit depth, color entropy and channel statistics of a batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ImageBatchAnalyzer.gif" alt="Image Batch Analyzer clip">

<details><summary>Details</summary>

Comprehensive statistical analysis of image batches. Generates histograms, color distribution charts, and detailed reports on brightness, contrast, and color composition.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Image Color Word**

Names the overall color of an image in one word.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ImageColorWord.gif" alt="Image Color Word clip">

<details><summary>Details</summary>

Returns one color word (red, orange, yellow, green, cyan, blue, purple, pink, brown, black, white, or gray) for the overall color of an image. Useful for building prompts or file names from image content.

</details>

</td>
<td width="50%" valign="top">

**Image Folder Cowboy**

Loads images from a folder in natural sort order.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ImageFolderCowboy.gif" alt="Image Folder Cowboy clip">

<details><summary>Details</summary>

Directory iterator that loads images with proper natural sorting (img1 < img2 < img10). Fixes common issues with filename ordering by splitting text and numeric chunks. Features configurable index overflow handling (wrap, clamp, error) and sorted subdirectory processing.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Image Slice Cowboy**

Cuts an image or a batch into two halves.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ImageSliceCowboy.gif" alt="Image Slice Cowboy clip">

<details><summary>Details</summary>

Image Slice Cowboy — split an image or batch in half.

Cuts every frame with one straight line and outputs the two halves separately:
  * vertical   -> left_or_top = left half,  right_or_bottom = right half
  * horizontal -> left_or_top = top half,   right_or_bottom = bottom half

A batch of N frames in produces two batches of N frames out (each half keeps
the full batch). split_position lets you slice anywhere from 1%..99% across the
chosen axis, so it works as a "chop at X%" tool too, not just a 50/50 halver.

size_a / size_b report the pixel width (vertical) or height (horizontal) of
each half — handy for re-joining or sanity checks. Use force_even to round the
cut to an even pixel so both halves stay model-friendly (divisible by 2).

</details>

</td>
<td width="50%" valign="top">

**Image+Text Grid**

Builds a captioned grid from up to nine images.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ImageTextGrid.gif" alt="Image+Text Grid clip">

<details><summary>Details</summary>

Creates a grid layout of images with text captions below each. Features auto-grid layout (set images_per_row to 0) that picks optimal columns via ceil(sqrt(n)), aspect-aware cell sizing based on median batch aspect ratio, and automatic centering of the last row when it has fewer images. Configure grid layout with images per row, image size, caption height, font size, padding, and background color. Note: when receiving images from a list-based node (e.g. StringListCowboy), use an ImageListToImageBatch node upstream to collect all images into a single batch before the grid. Perfect for contact sheets, comparison grids, or captioned image galleries.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Just Mask Those Pads**

Makes a mask of the padded areas only, ready for inpainting.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/JustMaskThosePads.gif" alt="Just Mask Those Pads clip">

<details><summary>Details</summary>

Generate a mask highlighting only the padded regions from a pad-or-crop operation. 1.0 where pads are, 0.0 where real pixels are. Feed into inpainting.

</details>

</td>
<td width="50%" valign="top">

**Just Pad or Crop It**

Pads or crops an image to the size of a reference image.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/JustPadOrCropIt.gif" alt="Just Pad or Crop It clip">

<details><summary>Details</summary>

Pad or crop an image to match a reference image's dimensions. Each axis is handled independently: axes smaller than the target are padded with configurable gray fill, axes larger are center-cropped. Outputs a binary mask (1.0 = real pixel, 0.0 = padded region). Supports center or top-left alignment.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**MiniMax H3 Resize**

Resizes an image to a MiniMax H3 size.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MiniMaxH3Resize.gif" alt="MiniMax H3 Resize clip">

<details><summary>Details</summary>

Resize an image to a MiniMax H3 output size (16:9 or 9:16, multiple of 32). Outputs the resized image plus the width and height.

</details>

</td>
<td width="50%" valign="top">

**Multi-Batch Combine**

Joins up to eight image batches into one batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MultiBatchCombine.gif" alt="Multi-Batch Combine clip">

<details><summary>Details</summary>

Concatenates multiple image batches into a single output batch. Accepts up to 8 optional inputs - unconnected inputs are simply skipped. Handles dimension mismatches automatically with configurable resize modes: largest (resize all to max dimensions), first (match first batch), or custom (specify target width/height). GPU-accelerated resizing via bilinear, nearest, bicubic, or area interpolation.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Multi-Load Cowboy**

Loads up to six images and resizes them all to one size.

<sub>No clip: the slot grid of the node has zero height in Nodes 2.0 with frontend 1.61.17 (probable bug in the node script); the clip waits for a fix</sub>

<details><summary>Details</summary>

Six image loaders in one node, with one shared resize. The node face is a grid of slots sitting beside the output column, so eleven outputs cost no extra height: click a slot to browse the input folder or upload, drop files straight onto a slot, drag one slot onto another to swap, and clear a slot with the X in its corner. Dropping several files at once fills the empty slots in order. Empty slots are skipped instead of raising, so a half-filled grid is a valid graph and an all-empty grid still returns a black frame plus a count of 0. Resizing follows the same fit modes as KJ's Resize Image V2 - stretch, resize, pad, pad_edge, crop and total_pixels - with crop position, pad colour and a divisible_by rounding. Outputs the filled slots as one batch (padded up to a common size when a fit mode leaves them uneven), the alpha masks with padding marked as 1.0, the count, the batch width and height, and each slot on its own IMAGE output for wiring to separate branches.

</details>

</td>
<td width="50%" valign="top">

**Preview JPEG**

Previews a batch as JPEG files and saves nothing.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PreviewJPEG.gif" alt="Preview JPEG clip">

<details><summary>Details</summary>

See **Save JPEG**.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Ref Folder Cowboy**

Loads up to six reference images from a folder onto six fixed outputs.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/RefFolderCowboy.gif" alt="Ref Folder Cowboy clip">

<details><summary>Details</summary>

Loads up to six reference images from a folder (or folder/<filename_key>/) onto six fixed IMAGE outputs in natural-sort order. Empty slots output None, which optional inputs - like the MiniMax H3 ref_image sockets - treat as not connected, so all six outputs stay wired and nothing needs muting. An empty or missing folder is not an error: every slot passes None and the run continues ref-less. Also outputs the image count and the slot-order filenames. Replaced ref files bust the cache via mtime.

</details>

</td>
<td width="50%" valign="top">

**Ref Preview Cowboy**

Previews up to six images and skips the empty inputs.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/RefPreviewCowboy.gif" alt="Ref Preview Cowboy clip">

<details><summary>Details</summary>

None-tolerant multi-image preview, the companion to Ref Folder Cowboy. Six optional IMAGE inputs; previews whichever slots hold images, in slot order, and silently skips None or unconnected inputs - so an empty or partial ref folder never aborts the run. Each slot is saved separately, so mixed image sizes are fine.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Save JPEG**

Saves every image of a batch as a .jpg file.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/SaveJPEG.gif" alt="Save JPEG clip">

<details><summary>Details</summary>

*Save JPEG / Preview JPEG*

Save JPEG writes every image of a batch straight to `.jpg` in the output folder and shows them in the node. Preview JPEG does the same from the temp folder, so nothing lands in the output folder. Both have a `quality` setting (1-100, default 95) and keep colour at full resolution (4:4:4). No PNG is written, alpha is dropped, and no workflow is embedded in the file. From [AIWarper's ComfyUI-WarperNodes](https://github.com/AIWarper/ComfyUI-WarperNodes).

</details>

</td>
<td width="50%" valign="top">

**White To Whatever**

Replaces white pixels with a color that you choose.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/WhiteToWhatever.gif" alt="White To Whatever clip">

<details><summary>Details</summary>

Find white pixels in an image or batch and replace them with any color. Includes a built-in color picker popup.

</details>

</td>
</tr>
</table>

### Trent/Compositing

<table>
<tr>
<td width="50%" valign="top">

**Video Layer Ho Down**

Puts layers on a background: drag each layer into place on the canvas.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VideoLayerHoDown.gif" alt="Video Layer Ho Down clip">

<details><summary>Details</summary>

Multi-layer compositing node with interactive drag-to-position canvas preview. Place up to 5 transparent foreground layers onto a background image or video batch. Dynamic layer inputs -- connect one and the next appears automatically (up to 5). Each layer has independent scale, opacity, and blend mode (normal, multiply, screen, overlay, add). Supports RGBA 4-channel images for transparency, automatic batch size alignment (single frame layers repeat across entire video), and partial off-screen placement. All compositing is GPU-accelerated via PyTorch. Features a live canvas with checkerboard transparency indicator, click-to-select layers, drag-to-position, crosshair alignment guides, coordinate display, and a center-reset button.

</details>

</td>
</tr>
</table>

### Trent/Animation

<table>
<tr>
<td width="50%" valign="top">

**Animation Frame Remover**

Removes the frames at the given indices from a batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AnimationFrameRemover.gif" alt="Animation Frame Remover clip">

<details><summary>Details</summary>

Removes padding frames inserted by the Enhanced Animation Timing Processor. Connect the `removal_indices` output from the processor to automatically strip the temporary padding frames after video generation, returning to the original frame count while preserving the generated content.

</details>

</td>
<td width="50%" valign="top">

**Enhanced Animation Timing Processor**

Finds held frames in an animation and replaces the repeats with gray frames and a mask.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AnimationDuplicateFrameProcessor.gif" alt="Enhanced Animation Timing Processor clip">

<details><summary>Details</summary>

Analyzes animation sequences to detect duplicate frames and replaces them with gray frames for video generation workflows. Features multiple similarity detection methods (hybrid, SSIM, histogram, perceptual), configurable preservation options for sequence first/last frames, and **keyframe alignment** that automatically inserts padding frames to ensure keyframes land on multiples of 4 (or any configurable multiple) for glitch-free video generation. Outputs include processed frames, duplicate mask, timing report, and removal indices for the companion Frame Remover node. Enable `pad_to_4n_plus_1` to append gray, masked tail frames up to the next 4n+1 count (WAN/Hunyuan; set `frame_multiple` to 8 for LTX) so no separate frame adjuster is needed; the tail frames are included in `removal_indices`.

</details>

</td>
</tr>
</table>

### Trent/Keyframes

<table>
<tr>
<td width="50%" valign="top">

**Gray Paint Tracker**

Paint a gray area on the first frame: it follows the motion through the clip.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/GrayPaintTracker.gif" alt="Gray Paint Tracker clip">

<details><summary>Details</summary>

Paint a gray region on the first frame of a video and have it follow a tracked point across the whole clip. Outputs the gray-composited video plus a matching white binary mask for Wan VACE inpaint. Run once to load the first frame onto the node, paint, then run again.

</details>

</td>
<td width="50%" valign="top">

**Vace Mask AutoComping**

Puts solid gray over the masked area for Wan VACE.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VaceMaskAutoComping.gif" alt="Vace Mask AutoComping clip">

<details><summary>Details</summary>

Composites solid gray over masked areas of input images for Wan VACE inpainting workflows. Feed in an image batch and a mask batch (e.g. from SAM3), and it outputs the original video with gray overlaid on the masked regions plus a matching clean binary mask -- saving you from manually compositing the gray-over-original setup that VACE expects. Features adjustable mask expansion (hard edge, no feather) to grow the inpaint region, and a configurable gray level (default 0.5 matches VACE filler). Handles single-mask-to-batch broadcast, automatic spatial resizing, and GPU-accelerated dilation.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Wan Vace Gray Gap Joiner**

Joins two clips with gray filler frames and VACE masks between them.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/WanVaceGrayGapJoiner.gif" alt="Wan Vace Gray Gap Joiner clip">

</td>
<td width="50%" valign="top">

**Wan Vace Keyframe Builder**

Builds a keyframe sequence with masks for Wan VACE.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/WanVaceKeyframeBuilder.gif" alt="Wan Vace Keyframe Builder clip">

<details><summary>Details</summary>

Dynamic keyframe sequencing for Wan Vace video generation. Features interactive UI with drag-and-drop image inputs, frame-accurate positioning, automatic resizing, and synchronized mask generation. Supports up to 256 frames with customizable filler frames.

</details>

</td>
</tr>
</table>

### Trent/Masks

<table>
<tr>
<td width="50%" valign="top">

**Draw Gray BBox**

Fills each bounding box with neutral gray and outputs a matching mask.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/DrawGrayBBox.gif" alt="Draw Gray BBox clip">

<details><summary>Details</summary>

Fills each bbox region with neutral gray (0.5) and outputs a matching binary mask. Consumes the BOUNDING_BOX type from comfy-core's RT-DETR Detect / Draw BBoxes nodes.

</details>

</td>
<td width="50%" valign="top">

**Latent-Aligned Mask (Auto)**

Makes a latent-safe mask from one preset mode, with no sliders.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatentAlignedMaskAdvanced.gif" alt="Latent-Aligned Mask (Auto) clip">

<details><summary>Details</summary>

Extended version with additional parameters for fine-tuned mask generation including feathering, inversion, and composite operations.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Latent-Aligned Mask (No VAE)**

Snaps a mask to the latent grid, with a compression factor that you set.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatentAlignedMaskSimple.gif" alt="Latent-Aligned Mask (No VAE) clip">

<details><summary>Details</summary>

Streamlined mask creation with minimal inputs for quick latent-aligned masks in simple workflows.

</details>

</td>
<td width="50%" valign="top">

**Latent-Aligned Mask (Wan 2.1)**

Snaps a mask to the 8x latent grid of the Wan 2.1 VAE.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatentAlignedMaskWan.gif" alt="Latent-Aligned Mask (Wan 2.1) clip">

<details><summary>Details</summary>

Specialized variant optimized for Wan video model requirements with automatic 4x+1 frame alignment.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Latent-Aligned Mask (with VAE)**

Snaps a mask to the latent grid of the VAE that you connect.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LatentAlignedMask.gif" alt="Latent-Aligned Mask (with VAE) clip">

<details><summary>Details</summary>

Creates precision masks aligned to latent space dimensions. Ensures proper mask scaling for latent-based video and image processing.

</details>

</td>
<td width="50%" valign="top">

**Mask to BBox Mask**

Turns a mask into a bounding box mask, frame by frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MaskToBBoxMask.gif" alt="Mask to BBox Mask clip">

<details><summary>Details</summary>

Per frame, finds the bounding box of the input mask (pixels above threshold) and outputs a rectangular bbox mask that tracks each frame's mask area. Frames with no mask present yield an empty bbox for that frame. Optionally draws the bbox over an input image or batch of images (outline unless 'fill' is on). Also emits a BOUNDING_BOX (x/y/width/height dicts per frame) compatible with Draw Gray BBox and comfy-core bbox nodes.

</details>

</td>
</tr>
</table>

### Trent/PSD

<table>
<tr>
<td width="50%" valign="top">

**PSD Background Detect**

Finds which layers of a PSD are the background.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDBackgroundDetect.gif" alt="PSD Background Detect clip">

<details><summary>Details</summary>

Scores layers from a `_manifest.json` and recommends a contiguous index range that's likely the background. Signals: name regex match (`bg|background|backdrop|sky|wall|floor` by default), full-canvas coverage, opacity + normal blend mode, bbox area ratio, bottom-bias; penalises text and adjustment layers. Outputs `bg_start`, `bg_end`, `confidence`, and a human-readable `rationale` you can wire to `easy showAnything` to see exactly which layers were picked and why. Wire `bg_start`/`bg_end` into the compositor's `replacement_index`/`replacement_end_index` and switch the compositor to `replace_range` mode for a fully-automated background swap.

</details>

</td>
<td width="50%" valign="top">

**PSD Layer Compositor**

Puts PSD layers back together, and can replace one layer with a new image.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerCompositor.gif" alt="PSD Layer Compositor clip">

<details><summary>Details</summary>

Recomposites layers from a splitter folder back into a single image, reading positions/opacity/visibility from `_manifest.json`. Three replacement modes for swapping out a background: **single** (swap one layer by index), **replace_range** (swap a contiguous index range with one image — for messy PSDs where the "background" is multiple stacked layers), and **underlay** (paste replacement under all originals as an escape hatch). `replacement_fit` (stretch/fit/cover/center) and `range_fit` (canvas/union_bbox) control sizing. Optionally re-exports a modified `.psd` via `output_psd_path` (single mode only in v1).

*PSD Background Replacement (3 modes + auto-detect)*

> Swap backgrounds in messy PSDs where there's no clean single
> "background" layer. **PSDLayerCompositor** now supports three
> replacement modes:
>
> - **single** — swap one layer by index (original behavior).
> - **replace_range** — swap a contiguous range of layers
>   `[replacement_index..replacement_end_index]` with one image,
>   sized to the canvas or the layers' union bbox.
> - **underlay** — paste the replacement under all original layers
>   (escape hatch when you can't pin down the background range).
>
> **PSDBackgroundDetect** scores layers from the splitter manifest
> using name regex, full-canvas coverage, opacity, blend mode, and
> bottom-bias, and outputs a recommended `bg_start` / `bg_end` range
> to wire into the compositor. Use the detect → range → underlay
> ladder when one mode doesn't quite fit.
>
> v1 limitation: PSD re-export (`output_psd_path`) only works in
> `single` mode. Find them under **Trent/PSD**.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**PSD Layer Flatten**

Merges a range of PSD layers into one image.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerFlatten.gif" alt="PSD Layer Flatten clip">

<details><summary>Details</summary>

Flatten a contiguous index range of PSD layers into a single rasterized image. Reads layer PNGs and positioning from a PSDLayerSplitter folder. Useful for merging multi-layer backgrounds into one image before further processing.

</details>

</td>
<td width="50%" valign="top">

**PSD Layer Flatten (RGBA)**

Merges a range of PSD layers into one image and keeps the alpha channel.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerFlattenRGBA.gif" alt="PSD Layer Flatten (RGBA) clip">

<details><summary>Details</summary>

Flatten a contiguous index range of PSD layers into a single RGBA composite. Returns a 4-channel image tensor with alpha preserved and a mask where white = opaque. Use this variant when downstream nodes need the alpha channel.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**PSD Layer Loader**

Loads the layer PNGs from a PSD Layer Splitter folder.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerLoader.gif" alt="PSD Layer Loader clip">

<details><summary>Details</summary>

Loads previously-split layers from a folder (the splitter's output) without re-rasterizing. Use this when iterating on downstream nodes — skips the slow PSD parse. Range-selects via `start_index` / `end_index`, optionally loads alpha as a separate mask.

</details>

</td>
<td width="50%" valign="top">

**PSD Layer Names**

Lists the layer names of a .psd file.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerNames.gif" alt="PSD Layer Names clip">

<details><summary>Details</summary>

Lists every layer name in a `.psd` file — no rasterization, no manifest side-effects, just walks the layer tree. Use this to find the exact `target_layer_name` to feed `PSDLayerSaveAsPSD`. Optional group inclusion and group-path display.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**PSD Layer Save As PSD**

Replaces one layer of a .psd file and saves a new .psd.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerSaveAsPSD.gif" alt="PSD Layer Save As PSD clip">

<details><summary>Details</summary>

Replaces one layer's pixels in an existing `.psd` with a provided image and saves to a new path (the original is never overwritten). Locates the layer by name (recursively walks groups), preserves the original layer's name, opacity, blend mode, and visibility, and respects non-Latin layer names through the proper Unicode tagged block.

</details>

</td>
<td width="50%" valign="top">

**PSD Layer Splitter**

Saves each layer of a .psd file as a PNG, with a manifest.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PSDLayerSplitter.gif" alt="PSD Layer Splitter clip">

<details><summary>Details</summary>

Rasterizes a `.psd` into per-layer PNGs and writes a `_manifest.json` capturing index, position, size, opacity, blend mode, visibility, group path, and (v2) `bbox_area_ratio`, `covers_canvas`, `is_fully_opaque` for downstream tools. Supports `canvas` or `cropped` layer sizing, optional group extraction, hidden-layer inclusion, and per-kind filters (pixel, type, shape, smartobject, fill, group, adjustment).

</details>

</td>
</tr>
</table>

<details><summary>Recommended workflow for messy PSDs</summary>

When the "background" isn't a single clean layer, ladder through the three modes:

1. **Detect → range** — wire `PSDBackgroundDetect` to the compositor's `replacement_index`/`replacement_end_index`, set mode to `replace_range`. The detector's `rationale` output (piped to `easy showAnything`) shows which layers it picked and why, so you can sanity-check the call.
2. **Manual range** — if the detector misfires, leave the mode as `replace_range` and type the indices directly. The detector is a convenience, not a dependency.
3. **Underlay** — when you genuinely can't pin down a range, switch to `underlay`. The replacement paints under all originals and you toggle visibility on the offending opaque layers in the source PSD.

</details>

### Trent/Audio

<table>
<tr>
<td width="50%" valign="top">

**Audio Length in Seconds**

Measures the length of audio in seconds.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AudioLength.gif" alt="Audio Length in Seconds clip">

<details><summary>Details</summary>

Calculates the duration of an audio input. Returns both the rounded-up integer (always ceiling to the nearest second) and the exact float duration. Handles all ComfyUI audio formats including VideoHelperSuite LazyAudioMap.

</details>

</td>
<td width="50%" valign="top">

**OmniVoice Performance Transfer**

Gives a recorded line a new voice and keeps its exact timing.

- **OmniVoice Performance Transfer**: Gives a recorded line the voice of a reference clip, with the same length and timing.
- **Load OmniVoice Model**: Loads the OmniVoice model.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentOmniVoicePerformanceTransfer.gif" alt="OmniVoice Performance Transfer clip">

<details><summary>Details: OmniVoice Performance Transfer</summary>

Re-voice a recorded line in the voice of a reference clip. The output has the exact length and timing of the performance.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**VoxMel text to speech**

Speaks a line of text with the VoxMel model.

- **VoxMel Generate Speech**: Speaks a line of text, with an optional reference voice.
- **Load VoxMel Model**: Loads a VoxMel speech model.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VoxMelGenerate.gif" alt="VoxMel text to speech clip">

</td>
<td width="50%" valign="top">

**Transcribe Lyrics (Whisper)**

Writes down the words of an audio file with Whisper, with timing.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TranscribeLyrics.gif" alt="Transcribe Lyrics (Whisper) clip">

<details><summary>Details</summary>

Transcribes any AUDIO input with OpenAI Whisper and returns four outputs: plain `text`, LRC-timed `lrc` lyrics, `segments_json` (start/end/text records), and the `duration` in seconds. Audio over 30 seconds uses transformers' sequential long-form decoding, so timestamps stay absolute and words are not cut at a chunk boundary.

Model choice covers large-v3 (most accurate), large-v3-turbo (much faster), medium, small and base, plus any folder dropped into `ComfyUI/models/whisper/` which appears as `local:<name>`. The model stays cached in VRAM between runs unless you turn off `keep_model_loaded`. `precision` defaults to fp16 on CUDA and fp32 on CPU; the features are always cast to the model dtype, which is what makes this work on transformers 5.x (a plain `from_pretrained` there loads the fp16 checkpoint and then crashes with "Input type (float) and bias type (c10::Half) should be the same"). `hint_prompt` biases Whisper toward names or spellings you supply — note that on clips under 30 seconds a prompt disables timestamps, an upstream transformers limitation. Logic is covered by `tests/test_transcribe_lyrics.py`.

**Load VoxMel Model** / **VoxMel Generate Speech**

Zero-shot text-to-speech with [VoxMel](https://github.com/VoxDance-Lab/VoxMel) (English and Chinese, 24 kHz). Connect `reference_audio` and type its exact transcript in `reference_text` to clone a voice; without `reference_audio` the voice is random and changes with the seed. `max_seconds` is an upper limit, the model stops by itself at the end of the text. The model code in `utils/voxmel` is an inference-only port of the upstream `voxcore` package (Apache-2.0), so neither that package nor `vocos` is needed.

Each model is one `.safetensors` file in `ComfyUI/models/voxmel` that holds the VoxMel weights, the Vocos vocoder and the config. Build it with `tools/voxmel_convert.py` from `model_L_final.pt` + `config.yaml` ([VoxMel-0.6B](https://huggingface.co/VoxDance-Lab/VoxMel-0.6B)) or `model_M_final.pt` + `config.yaml` ([VoxMel-0.3B](https://huggingface.co/VoxDance-Lab/VoxMel-0.3B)), `pytorch_model.bin` from [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz), and the Qwen2 `config.json` from the VoxMel repo (`examples/voxmel/qwen_tokenizer` for 0.6B, `examples/voxmel/qwen_configs/qwen2_medium_300m` for 0.3B). Example workflow: `example_workflows/voxmel_voice_clone.json`.

**Load OmniVoice Model** / **OmniVoice Performance Transfer**

Re-voices a recorded line in another voice and keeps its timing, pauses and emphasis: the output has exactly the length of the `performance` input, so it lines up with the original picture. Connect the line as `performance` and 3 to 10 s of clean speech as `voice`. `text` and `voice_text` are the words of each; leave them empty and Whisper large-v3 (local cache only) transcribes them. Method by Nathan (SanDiegoDude) from [OmniVoice Manager](https://github.com/SanDiegoDude/OmniVoice-Manager) (Apache-2.0): the performance is encoded into [OmniVoice](https://github.com/k2-fsa/OmniVoice)'s 8-codebook token grid, codebook layer 0 (timing and prosody) is pinned, and the rest is generated with the target voice's clone prompt.

- `mode` `voice`: the exact source delivery in the target timbre; layer 0 stays pinned at a token stride. `strength` 1 pins every token, 5 every 6th, 6 every 8th (6 is an extra, untuned step).
- `mode` `character`: all of layer 0 is pinned, then released partway through, so the target's own delivery takes over (`strength` 4 is the original default).
- `guidance` 2 to 5.5 and `steps` 32 to 128 work well. Unlike OmniVoice's own post-process, the output has no 0.1 s edge pad, so the line does not start late.
- `max_segment_seconds` (default 5): long lines are re-voiced in pieces of at most this length, each cut at the quietest point between words, then joined at the exact length. Short pieces keep the target voice stronger. With more than one piece, Whisper transcribes each piece and `text` is not used. 0 = one piece.
- `gate_silence` (default on): fades the output to silence where the performance has no speech, which removes the breaths, noise and "uh" sounds the model can invent in pauses. It opens 0.15 s before the original speaks and stays open 0.6 s after, because the new voice can run a little late.
- `room_tone` (optional): the background of the performance without the voice, e.g. the `instruments` output of the MelBandRoFormer node. The new voice is set to the original voice level and mixed over it, and the output takes the room tone's sample rate and channels.

The model is the `k2-fsa/OmniVoice` folder (`config.json`, `model.safetensors`, tokenizer files and `audio_tokenizer/`) in `ComfyUI/models/omnivoice/<name>`. The inference code in `utils/omnivoice` is the upstream `omnivoice` package (Apache-2.0) with relative imports. Needs transformers 5.3 or newer. The OmniVoice weights are CC-BY-NC (training-data constraint, per the model card).

</details>

</td>
</tr>
</table>

### Trent/LipSync

Complete lip sync pipeline for non-human character animation. Converts audio to mouth shapes and composites them onto tracked positions in video frames.

<table>
<tr>
<td width="50%" valign="top">

**Audio To Phonemes**

Finds the phonemes in speech audio and their times.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AudioToPhonemes.gif" alt="Audio To Phonemes clip">

<details><summary>Details</summary>

Extracts phonemes from audio using Vosk speech recognition. Returns timestamped phoneme data for mouth shape mapping. Automatically downloads the required Vosk model on first use.

</details>

</td>
<td width="50%" valign="top">

**Creature Lip Sync**

The complete lip sync chain in one node: audio, mouth shapes and frames in, animation out.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CreatureLipSync.gif" alt="Creature Lip Sync clip">

<details><summary>Details</summary>

All-in-one lip sync node combining audio analysis, mouth shape selection, and compositing in a single streamlined node. Ideal for quick character animation setups.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Mouth Shape Compositor**

Puts the mouth shapes on the video frames, in time with the speech.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MouthShapeCompositor.gif" alt="Mouth Shape Compositor clip">

<details><summary>Details</summary>

Basic compositor that places mouth shapes on frames at a fixed position. Use for static characters or simple animations.

</details>

</td>
<td width="50%" valign="top">

**Mouth Shape Compositor (Tracked)**

Puts the mouth shapes on a character that moves, with a tracked point.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MouthShapeCompositorTracked.gif" alt="Mouth Shape Compositor (Tracked) clip">

<details><summary>Details</summary>

Advanced compositor with tracking support. Places mouth shapes at positions determined by either:
- **Point tracking**: Use tracked (x,y) coordinates from Point Tracker
- **Mask tracking**: Use per-frame masks from SAM3 to find mouth centroids

Features BiRefNet background removal, scaling, offset adjustment, and optional RGBA output for further compositing.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Mouth Shape Loader**

Puts nine mouth images in the order that the lip sync nodes expect.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MouthShapeLoader.gif" alt="Mouth Shape Loader clip">

<details><summary>Details</summary>

Loads 9 mouth shape images from a folder. Expects files named A.png through H.png plus X.png (silence). Validates all shapes are present and correctly sized.

</details>

</td>
<td width="50%" valign="top">

**Mouth Shape Preview**

Shows a mouth shape sequence as text.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MouthShapePreview.gif" alt="Mouth Shape Preview clip">

<details><summary>Details</summary>

Previews mouth shapes with their corresponding phoneme labels. Useful for verifying mouth shape assets before use.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Phoneme To Mouth Shapes**

Turns phoneme timing into one mouth shape for each video frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PhonemeToMouthShapes.gif" alt="Phoneme To Mouth Shapes clip">

<details><summary>Details</summary>

Converts phoneme data to a sequence of mouth shape indices (A-H + X for silence). Maps speech sounds to the 9 standard mouth positions used in animation.

</details>

</td>
<td width="50%" valign="top">

**Point Preview**

Lets you click a point on an image and outputs its coordinates.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PointPreview.gif" alt="Point Preview clip">

<details><summary>Details</summary>

Click-to-pick interface for selecting the initial tracking point. Click anywhere on the image to set coordinates, which pass directly to Point Tracker.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Point Tracker**

Follows one point through a video with optical flow.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PointTracker.gif" alt="Point Tracker clip">

<details><summary>Details</summary>

Robust point tracking using pyramidal Lucas-Kanade optical flow. Click a point on frame 1 and track it through the entire video. Features:
- Sub-pixel accuracy with Scharr gradients
- Multi-stage recovery (adaptive template, original template, full-frame search)
- Periodic drift validation against original template
- GPU-accelerated template matching for large search areas
- Configurable window size up to 1025px for full-frame tracking

</details>

</td>
<td width="50%" valign="top">

**Points To Masks**

Turns tracked points into a mask for each frame.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PointsToMasks.gif" alt="Points To Masks clip">

<details><summary>Details</summary>

Converts point sequences to gaussian masks for use with mask-based compositing.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Remove Mouth Background**

Removes the background of mouth shape images.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/RemoveMouthBackground.gif" alt="Remove Mouth Background clip">

<details><summary>Details</summary>

Standalone background removal using BiRefNet or color keying. Returns mouth shapes with alpha channel for custom compositing workflows.

</details>

</td>
</tr>
</table>

<details><summary>LipSync Workflow</summary>

1. **Audio To Phonemes** - Extract speech from audio
2. **Phoneme To Mouth Shapes** - Convert to mouth indices
3. **Mouth Shape Loader** - Load your 9 mouth images
4. **Point Preview** - Click to select tracking point
5. **Point Tracker** - Track the point through video
6. **Mouth Shape Compositor (Tracked)** - Composite mouths onto frames

</details>

### Trent/MiniMax

<table>
<tr>
<td width="50%" valign="top">

**Context Noise**

Adds noise to the copied frames, so H3 continues them without a copy of their flaws.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3ContextNoise.gif" alt="Context Noise clip">

<details><summary>Details</summary>

Put between Continue From Last Clip and the sampler. The copied frames get some of the noise at every step, most at the start and none at the join, so H3 continues them without copying their flaws. Clip 1 passes through.

</details>

</td>
<td width="50%" valign="top">

**Continue From Last Clip**

Starts each clip with the end of the clip before it, so the video continues without a jump.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3ContinueFromLastClip.gif" alt="Continue From Last Clip clip">

<details><summary>Details</summary>

On clip 1 this does nothing. On every later clip it copies the saved end of the clip before into the start of this latent and locks it, so the video carries on without a jump.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Encode / Decode Long Video**

Encodes and decodes a long video in parts, so it never sits in memory as pictures.

- **Encode Long Video**: Reads a long video file in parts and encodes it with the H3 VAE.
- **Decode Long Video**: Decodes a long H3 latent in parts and writes the frames straight to an MP4.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3EncodeLongVideo.gif" alt="Encode / Decode Long Video clip">

<details><summary>Details: Encode Long Video</summary>

Reads a long video file in parts and encodes it with the MiniMax H3 VAE, so the whole video never sits in memory as pictures. Gives the same latent as Load Video + VAE Encode.

</details>

<details><summary>Details: Decode Long Video</summary>

Decodes a long MiniMax H3 video latent in parts and writes the frames straight into an mp4 with the sound, so the whole video never sits in memory as pictures. Each part also decodes the 5 latents before it and drops those frames, so the parts join exactly.

</details>

</td>
<td width="50%" valign="top">

**H3 test nodes**

Four experimental nodes for style control in MiniMax H3.

- **Style Context (H3, experimental)**: Adds style images as <Picture 2> onward with a sentence that gives them a job.
- **Style Tokens (H3, experimental)**: Adds style images to the conditioning as extra tokens, with no <Picture> label and no first-frame change.
- **Swap Picture Tokens (H3, experimental)**: Moves only the vision tokens of the conditioning toward another image of the same layout.
- **Dial Block Range (H3, test)**: Four experimental nodes for style control in MiniMax H3.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3StyleContext.gif" alt="H3 test nodes clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details: Style Context (H3, experimental)</summary>

Adds style images as <Picture 2> onward with a sentence that gives them a job. The conditioning's own <Picture 1> is not touched.

</details>

<details><summary>Details: Swap Picture Tokens (H3, experimental)</summary>

Moves only the vision tokens of the conditioning toward another image of the same layout. Prompt tokens and the first-frame latent stay as they are.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**H3 Batch Pictures**

Batches reference images on inputs named like the H3 prompt tags.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3BatchPictures.gif" alt="H3 Batch Pictures clip">

<details><summary>Details</summary>

Batch Images with sockets named <Picture 1>, <Picture 2>... to match the MiniMax H3 prompt tags.

</details>

</td>
<td width="50%" valign="top">

**H3 Chain Step + Chain Audio**

Runs an exact number of H3 extension clips with one VHS Meta Batch Manager, and keeps the audio of each one.

- **H3 Chain Step**: Counts the extension passes of an H3 chain and gives each pass its seed and slots.
- **H3 Chain Audio + Save Barrier**: Keeps the audio of each extension for the final video.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3ChainStep.gif" alt="H3 Chain Step + Chain Audio clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details: H3 Chain Step</summary>

Runs an exact number of MiniMax H3 extensions from one VideoHelperSuite Meta Batch Manager. VHS normally learns when to stop from a driver video wired into the manager; this node replaces that video. Connect the manager to `meta_batch`, set `chunks` (extension clips, not counting the primer), and queue once. The node reads the manager's re-queue counter out of the prompt, sets the manager's total frame count to `chunks × frames_per_batch`, and closes the batch on the last pass. Outputs `step` (0-based extension index) and `seed` (base seed plus step, wrapped at 2^64) so each pass samples different noise. `load_slot` (step + 1) and `save_slot` (step + 2) drive the `clip_index` of H3 Motion Context Load/Save Latent: the primer saves slot 1, every pass loads the previous slot and saves its own, so each queue restarts from the primer and never loads a stale or rejected tail. Turn on `primer_pass` to generate the primer as pass 0 of the same chain: the run gets one extra pass, the slots shift down by one (pass 0 saves slot 1, pass k loads slot k), and the `primer` output is true on pass 0 only, for If/Else switches that bypass the tail on that pass. On step 0 it resets the manager and re-stamps its ID, so a cached manager from an earlier run cannot leak into a new chain. It raises if another VHS loader is attached to the same manager, if the step exceeds `chunks`, or if the manager identity changed mid-chain. Runs every pass (`IS_CHANGED` is NaN).

*H3 Chain Step + Chain Audio (MiniMax H3 extension loop)*

> Run an exact number of MiniMax H3 video extensions from one VHS Meta
> Batch Manager and keep every extension's audio for the final mux.
> **H3 Chain Step** replaces the driver video VHS normally needs: set
> `chunks`, and the manager re-queues itself exactly that many times,
> with a fresh seed each pass. **H3 Chain Audio + Save Barrier** holds
> each pass's trimmed audio and hands VHS the whole track on the last
> pass; its `saved_tail` input also stops the re-queue until the next
> pass's context latent is on disk. Tested workflows live in
> `user/default/workflows/H3 Chain Tested/`. Find them under
> **Trent/MiniMax**.

</details>

<details><summary>Details: H3 Chain Audio + Save Barrier</summary>

Keeps every extension's audio for the final VHS mux. VHS Video Combine streams video across passes but only muxes the audio it receives on the last pass, so audio from earlier passes would be lost. Wire the trimmed audio, the same `meta_batch`, `step` from H3 Chain Step, and the `latent_path` string from H3 Motion Context Save Latent into `saved_tail`. Each pass stores a CPU float32 copy of its chunk; on the last pass the node returns the concatenated track, on earlier passes only the latest chunk. `saved_tail` is an execution-order barrier: ComfyUI cannot run this node until Save Latent has produced a path, so the next pass's context latent is on disk before the manager re-queues. Raises on a lost chunk, a sample-rate change, or a channel change, and refuses to resume a partial batch.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**H3 dials**

Dials that push an H3 model toward one term or picture set, or away from it.

- **H3 Dial Operator**: Several word dials on one node: each knob moves the model toward term A or term B.
- **Image Dial Operator**: Several image dials on one node: each knob moves the model toward picture set A or B.
- **Make Image Dial (H3)**: Makes a dial from images that have one look but different subjects.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3DialOperator.gif" alt="H3 dials clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details: H3 Dial Operator</summary>

Several dials on one node. Each slot is a saved dial or two terms, A and B; the knob moves toward A (negative) or B (positive). Terms need clip the first time; saved dials do not. Needs ComfyUI-Dials.

</details>

<details><summary>Details: Image Dial Operator</summary>

Image dials on one node. Each slot is a saved dial or two sets of pictures, A and B, paired by order; the knob moves toward A (negative) or B (positive). Method 'pair' is the tested one; look / content / bare read each picture through a sentence. New pictures need clip. Needs ComfyUI-Dials.

</details>

<details><summary>Details: Make Image Dial (H3)</summary>

Makes a dial from images. Use several images with one look but different subjects. Positive strength moves toward style_images, negative moves away. Needs ComfyUI-Dials for Apply Dial and Save Dial.

</details>

</td>
<td width="50%" valign="top">

**H3 Keystone Graft**

Copies one frame latent of clip 1 into the start of a chained clip and locks it.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MiniMaxH3KeystoneGraft.gif" alt="H3 Keystone Graft clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Reduces drift in long H3 chains. H3 video latents come in 17-frame blocks of 1 + 4 + 4 + 4 + 4 frames, so every fifth latent (0, 5, 10, ...) holds one frame on its own. The node copies one such latent from clip 1 (`keystone`, e.g. a Load Latent fixed on the primer's slot; a plain [video, audio] list is accepted) into slot 0 of the chained latent and sets that slot's noise mask to `mask` (0 = kept exactly, 1 = graft off). Slot 0 sits inside the locked context prefix, which the join trims, so the grafted frame never reaches the output. Put it between H3 Generated AV Masked Context and the sampler. Raises if `source_index` is not a single-frame latent or the keystone has a different channel count or resolution. Idea: roycho87's Clown Keystone.

**Video Chain**, **Continue From Last Clip**, **Remember Clip Ending**, **Join Clips**

A simpler way to build the H3 chain, with no switches and no slot numbers. One VHS Meta Batch Manager runs the graph once per clip; queue once.

- **Video Chain** takes the manager, `clips` (the first clip included), `seed`, `overlap_frames` (39, 90, 141, ...) and `song_offset`. It outputs a `chain` wire for the other three nodes, a new seed per clip, `song_start` for Trim Audio Duration, and `prompt`: `first_prompt` on clip 1, `later_prompt` after that.
- **Continue From Last Clip** does nothing on clip 1. On later clips it copies the saved end of the clip before into the start of the latent and locks it with noise mask 0. `keep_look_of_clip_1` also copies one clean frame of clip 1 into the hidden first frame, so colours and faces drift less. `start_image` gives `first_image` on clip 1 and the first copied frame later (connect the video VAE).
- **Remember Clip Ending** saves the last `overlap_frames` of the sampled latent to `output/h3_chain/<name>/`. Use one name per pass size, e.g. "low res" and "high res". Clip 1 deletes old endings, so a run never loads a stale one. Chain a second save through `after`.
- **Join Clips** cuts the copied frames off every later clip and keeps each clip's sound, cut to the exact picture length. Its `saved` input makes the next clip wait until the endings are on disk.

Logic is covered by `tests/test_h3_video_chain.py`.

**Chain workflow.** Queue `H3 Chain - Primer.json` once; it writes the first clip and a 39-frame AV latent tail under `output/h3_context/`. Load `H3 Chain - Fixed.json`, set the continuation prompt and `chunks`, and queue once. The final `-audio.mp4` from VHS Video Combine carries the accumulated soundtrack; VHS also writes a silent intermediate MP4. The primer stays a separate file, so concatenate it with the body for the full video. Rules: one batch manager, one VHS Video Combine, no VHS video loader on that manager, keep the step-to-RandomNoise and saved_tail-to-audio links. Use a separate latent prefix per independent chain, on both Load Latent and Save Latent. Cancelling mid-chain leaves the VHS video unfinalized; a fresh queue resets encoder and audio state but does not restore an earlier tail. Logic is covered by `tests/test_h3_chain_batch.py`.

**Ref2VA chain workflow.** `H3 Ref Chain - Primer.json` and `H3 Ref Chain - Extend.json` (same folder) run the chain on the ref2va checkpoint with MiniMax H3 Reference to Video, so every pass sees the same `<Picture 1>` reference. Reference to Video has no `first_frame` input; the Extend workflow pins frame 0 of the loaded tail (the 39th frame from the end of the previous clip) with Add Guide for MiniMax H3 at `frame_idx` 0. Tails use fixed slots in `output/h3_context/ref_chain/`. The Ref2V turbo LoRA ships bypassed: turbo LoRAs are reported to weaken ref mode, so test at 20 steps without it first. `H3 Ref Chain - One Queue.json` folds the primer into the chain with `primer_pass`: three lazy If/Else switches pick the primer latent, conditioning and zero trim on pass 0, so the tail loader never runs before slot 1 exists, and one queue writes one video with the full soundtrack.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**H3 Repack AV Latent**

Rewraps a saved H3 audio-video latent so that H3 tools and VAE decode accept it.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MiniMaxH3RepackAVLatent.gif" alt="H3 Repack AV Latent clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Rewraps a cross-run H3 AV latent as the NestedTensor pair the MMH3Tools nodes and VAE decodes require. H3 Motion Context Load Latent returns its video and audio streams as a plain list on purpose, so it cannot be decoded by accident; MMH3SplitAV, MMH3TrimAV and friends refuse that list. Put this node between Load Latent and any MMH3Tools node. A latent that is already a NestedTensor passes through untouched.

</details>

</td>
<td width="50%" valign="top">

**Join Clips**

Cuts the copied frames off each later clip and keeps the sound of every clip.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3JoinClips.gif" alt="Join Clips clip">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Keystone Attention (H3)**

Makes chosen model blocks read the keystone frame harder, so chained clips drift less.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3KeystoneAttention.gif" alt="Keystone Attention (H3) clip">

</td>
<td width="50%" valign="top">

**Pin First Frame From Latent**

Pins the first frame of the conditioning to the first frame of the continued latent.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3PinFirstFrameFromLatent.gif" alt="Pin First Frame From Latent clip">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Refiner One Look (H3)**

Gives a whole clip the body correction of the clip refiner, so the chain joins do not flash.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3RefinerOneLook.gif" alt="Refiner One Look (H3) clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

</td>
<td width="50%" valign="top">

**Remember Clip Ending**

Saves the end of each clip for the next clip.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3RememberClipEnding.gif" alt="Remember Clip Ending clip">

<details><summary>Details</summary>

Saves the end of this clip so the next clip can continue from it. Clip 1 also clears endings left over from an earlier run.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Story Arc**

Gives each clip of a chain its place in a five-part story arc.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3StoryArc.gif" alt="Story Arc clip">

<details><summary>Details</summary>

Gives each clip of a Video Chain its place in a five-part story arc: clip 1 is the intro, the last clip the resolution, the one before it the climax, and the clips between are rising action, then conflict.

</details>

</td>
<td width="50%" valign="top">

**Swap In Unsampled Context**

Swaps the unsampled clip before into the copied frames, for a split unsample and resample of chained clips.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3SwapUnsampledContext.gif" alt="Swap In Unsampled Context clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Split unsample/resample for chained clips. Sample the first half of the steps with the copied frames locked, then this puts the clip before, unsampled to the same sigma, into the copied frames and opens them. The second half then denoises them from their own unsampled state. The first latent and the join stay locked. On clip 1 only locked latents (e.g. a pinned sound) are put back.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Video Chain**

Makes one video from several H3 clips with one queue.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3VideoChain.gif" alt="Video Chain clip">

<details><summary>Details</summary>

Makes a video from several H3 clips with one queue. Connect a VHS Meta Batch Manager, set how many clips, and queue once. Every clip after the first continues where the clip before it ended.

</details>

</td>
<td width="50%" valign="top">

**Window Prompts**

Makes one H3 prompt for each clip, so each context window gets the prompt of its own clip.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/H3WindowPrompts.gif" alt="Window Prompts clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

One MiniMax H3 Reference to Video prompt per clip, joined in clip order. With MiniMax H3 Context Windows split_conds_to_windows on, each context window gets the prompt of its own clip.

</details>

</td>
</tr>
</table>

### Trent/VLM

<table>
<tr>
<td width="50%" valign="top">

**Ask Local LLM (GGUF)**

Asks a local GGUF language model anything, with optional images.

- **Ask Local LLM (GGUF)**: Asks a local GGUF language model anything, with optional images.
- **H3 Local LLM Stop (free VRAM)**: Stops the local llama-server to free its VRAM.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentLocalLLMChat.gif" alt="Ask Local LLM (GGUF) clip">

<details><summary>Details: Ask Local LLM (GGUF)</summary>

The H3 Skill Promptor's engine with the H3 contract removed: a general-purpose chat node over the same managed llama-server. Type a question, get an answer. Use it to write or refine prompts for any other model, describe attached images, summarize wired-in text, or brainstorm — the editable system prompt decides who the model is for that call.

**Zero-reload server sharing.** The defaults match the promptor's `ServerSpec` field for field (port 8735, ctx 32768, mmproj auto-paired), and the server manager respawns only when the spec changes — so if the promptor's Qwen3.8-27B is already resident, this node answers immediately, and vice versa. `reasoning_effort` is deliberately excluded from that comparison, so changing it never forces a reload. `base_url` attaches to any OpenAI-compatible server instead (LM Studio, vLLM, a hand-started llama-server).

**Multi-turn by wiring.** The `history_json` output carries the conversation as a readable JSON turn list; wire it into another Ask Local LLM node's `history_json` input to ask a follow-up with full context. History stays text-only — attached images become a `[N image(s) were attached]` note rather than re-sent base64, so chained turns don't balloon the context. Malformed history errors loudly instead of being silently dropped.

**Same guardrails as the promptor.** Thinking gets its own capped token allowance on top of `max_tokens` (low +2048 / medium +3072 / xhigh +7168), so a long think can never starve the visible reply; hitting the limit mid-think raises an actionable error instead of returning an empty string. A leaked `<think>` block is stripped and reported — but markdown fences are kept, since in a chat answer they're usually intentional code. The `info` output reports latency, token counts, and any warnings. Bump `seed` for a fresh answer to the same prompt (the node caches on identical inputs).

*Ask Local LLM (GGUF)*

> General-purpose chat with the same local GGUF LLM the H3 Skill
> Promptor uses — ask it anything, no H3 contract attached. Write or
> refine prompts for any model, describe attached images, brainstorm.
> Defaults mirror the promptor's server spec exactly (port 8735,
> ctx 32768, mmproj auto), so a resident Qwen3.8 server is reused with
> **zero reload** in either direction. Editable system prompt, optional
> `input_text` wire-in for "improve this prompt" flows, and a
> `history_json` output that chains node-to-node for multi-turn
> follow-ups. Find it under **Trent/VLM**.

</details>

<details><summary>Details: H3 Local LLM Stop (free VRAM)</summary>

Stops the managed llama-server (or an orphaned one a crashed session left behind). Process death releases all of its VRAM at once. Wire any upstream output into its `after` input to control when it runs — an output node with no inputs is scheduled *first* in the queue, which would kill the server before the promptor uses it.

</details>

</td>
<td width="50%" valign="top">

**H3 Audio Soundscaper (Local GGUF)**

Listens to a clip and writes the audio parts of a MiniMax H3 prompt.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentH3AudioSoundscaper.gif" alt="H3 Audio Soundscaper (Local GGUF) clip">

<details><summary>Details</summary>

Hears a clip's audio track with a local omni model (built for Qwen3-Omni-30B GGUF under llama-server) and writes the audio parts of a MiniMax H3 prompt: a skill-budgeted `overall_soundscape` (1-4 sentences, diegetic only), `non_diegetic_music` (1-3 sentences or N/A), verbatim `dialogue` lines ready for `<d>` tags, and a full timestamped sound-design log. An optional `scene_context` input tells it what is on screen, used only to sort diegetic from non-diegetic.

**Design mode** — leave `audio` unconnected and fill `video_prompt` with an H3 prompt (or any scene description) and the node flips from transcribing to inventing: same four sections, but now a sound designer's plan for the described visuals, cue sheet keyed to the prompt's shots, dialogue copied verbatim from the prompt (never invented — H3 renders `<d>` words literally). No mmproj needed in this mode, so any chat GGUF works, including attaching to the promptor's server on 8735 via `base_url`. With audio connected, `video_prompt` instead rides along as extra scene context.

Runs on its own llama-server port (8736) so it coexists with the H3 Skill Promptor's text-VLM server (8735) — the server manager is per-port. Same contract as the promptor: one corrective retry against the output rules, never a silent rewrite, everything reported. The model is told the clip's exact duration and to ignore analysis-window padding (every audio captioner tested fabricates events past the real clip end otherwise).

**Models** (put both files in `models/LLM`, from [ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF)):
- [`Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf`](https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf) (~17.3 GB, MoE — only ~3B active)
- [`mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf`](https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/blob/main/mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf) (~1.2 GB — carries the AUDIO encoder; required)

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**H3 Auto Prompt Generator**

Looks at a video and a reference image and writes a MiniMax H3 Ref2VA prompt.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentH3AutoPromptGenerator.gif" alt="H3 Auto Prompt Generator clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Reads a source video plus an identity reference image with a VLM and writes a production-ready MiniMax H3 REF2VA prompt in the official six-section format. It picks keyframes on scene cuts and motion peaks, then validates and repairs the model's output, and retries once with the validator's error list. Backends: anthropic, gemini (the only one that can hear the audio track), openai, kimi, glm, qwen_api, and three local options.

**What "official format" means here.** Every rule the assembler enforces traces to MiniMax's own [`VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) and `..._base_en.md`: the six lowercase sections in order, one line per reference label in `subject_definitions` and `retention_analysis`, the mandatory square-bracketed task-type prefix on `summary`, the fixed retention markers (`fully_preserved` / `partially_preserved` / `attribute_transfer` / `weak_reference` for visible content, `fully_copy` / `partially_copy` / `reference` / `weak_reference` for audio), `[Shot 1]` with no timestamp and `[Shot N] At MM:SS.mmm,` after it, and nothing at all after `non_diegetic_music`. `tests/test_h3_format.py` asserts each of these against the quoted rule.

Two things worth knowing:

- The trailing block of `No ...` sentences is **not** in the format — the word "exclusion" appears in none of MiniMax's guides. It is off by default and lives behind **`append_exclusions`**, because H3 has no negative-prompt field and some workflows lean on it. Run `--profile both_ab` in `tools/h3_prompt_dev_run.py` to A/B it.
- `non_diegetic_music: N/A` means "there is no non-diegetic music", so the length trimmer shortens a real score to its first sentence rather than blanking it.

Three controls decide how the references are read:

- **`cut_times`** — paste or wire any Cut Detective output here. The cut list becomes ground truth: keyframes land on the real shot starts, the VLM is told to write exactly those shots, and the assembler forces the `[Shot N]` times onto them instead of rescaling proportionally. A shot count that disagrees is a retry error, not a silent repair. Blank falls back to the node's own frame-difference guess.
- **`music_video`** — writes the prompt as a music video instead of a documentary scene. The audio balance inverts: `non_diegetic_music` becomes the lead section and can no longer be `N/A`, `overall_soundscape` thins to what is genuinely audible under the track, cuts are described as landing on the beat, and performance to camera becomes the action. Put the sung words in **`lyrics`** and the track in **`music_description`**. Lyrics are written as `<d>[Language] ...</d>` inside the shot where they are heard — the actual language of the words, not always English — and are stripped if the model repeats them in the audio sections, per the official guide. **`music_source`** decides whether the song reaches H3 itself: `auto` infers it from a connected `audio` input, `reuse_audio_1` declares it outright even with nothing wired, and `generate_score` has H3 invent the track. When it is reused the prompt declares `<Audio 1>` as the score with a `fully_copy` retention line and attributes the vocal to the track rather than a new `(Sx)` speaker ID. Leaving `lyrics` blank tells the model to say the mouth moves in time without intelligible words — H3 invents nonsense syllables if you ask for singing without giving it words. The mode overrides `enable_audio_prompt` when they clash, since a silent music video is a contradiction.
- **`first_frame_alignment`** — the I2V hook. H3 expects the picture-to-timeline relationship declared as the prompt's first line, and the guide fixes two sentences for it. At `alignment_time_seconds` `0.00` the node emits the I2VA form verbatim: `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` Any other moment uses the L2VA form, `How the reference pictures align with the target video - <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.`, which is the one the guide writes with a variable shot and mark. Because that sentence declares `<Picture 1>` to *be* the target frame, the node reverses its usual stance: the task context tells the model to use the reference's framing, background and lighting, and the assembler strips any prose still saying to ignore them. Alignment also makes the aligned picture a genuine frame anchor, which is exactly when the guide wants it to have its own `subject_definitions` line and its own `([Shot N] first frame)` retention entry — so the node asks for both, instead of the usual rule of citing an identity-only image inside `<Subject 1>`.
- **`first_frame_image`** — for a **hybrid graph** that feeds H3 a character reference *and* an injected opening frame. Connect it and it becomes `<Picture 2>`: the alignment sentence pins *that* image to the timeline and Shot 1 opens on it, while `<Picture 1>` keeps its identity-only role and no shot ever opens on it. Wire the same image your H3 encoder gets in slot 2. This matters because a character reference is often a multi-angle sheet — without this input, turning on `first_frame_alignment` tells H3 that the contact sheet *is* the opening frame. The prose repair follows the aligned tag too, so `<Picture 1> supplies identity only` stays intact in a hybrid run and is stripped in a single-picture one, which is correct in both cases.

Leave `first_frame_alignment` **off** for REF2VA character replacement, where `<Picture 1>` supplies identity only and its background must not leak into the video.

</details>

</td>
<td width="50%" valign="top">

**H3 Codex Promptor (Trent)**

Writes and refines MiniMax H3 prompts with your Codex login.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentH3CodexPromptor.gif" alt="H3 Codex Promptor (Trent) clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Writes and refines local MiniMax H3 prompts through your Codex ChatGPT subscription,
using MiniMax's official prompting skill and guides. Connect first/last frames,
reference images, sampled video frames and Soundscaper context; generate, edit,
refine and lock the result inside the node. Generate queues only the prompt branch.
Successful requests are cached so video seed variations do not spend more Codex
usage. No API key or local LLM required. [Setup and reference wiring](docs/H3_CODEX_PROMPTOR.md).
Start with `example_workflows/H3_Codex_Promptor.json`.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**H3 Hermes Prompt Director**

Uses Hermes Agent to research, draft and check a MiniMax H3 prompt.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentH3HermesPromptDirector.gif" alt="H3 Hermes Prompt Director clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Uses Hermes Agent to research, draft, critique, and select a MiniMax H3 prompt while TrentNodes keeps timing and format validation local. Supports secure Ref2VA video/frames with optional audio and all Base modes with untouched reference pass-throughs.

</details>

</td>
<td width="50%" valign="top">

**H3 Skill Promptor (Local GGUF)**

Writes an official MiniMax H3 prompt with a local GGUF vision model.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentH3SkillPromptor.gif" alt="H3 Skill Promptor (Local GGUF) clip">

<details><summary>Details</summary>

Writes an official MiniMax H3 prompt (Ref2VA six-section or any of the four base three-field modes) with a local GGUF vision LLM - built for Qwen3.8-27B + its mmproj, served by a managed `llama-server` process. Fully offline: no API keys, no cloud.

**The skill is the system prompt.** Instead of a hand-maintained prompt, the node loads the `h3-prompting` skill document itself (live from `~/.claude/skills/h3-prompting/SKILL.md`, falling back to a vendored snapshot) and sends it as the spec, together with exactly one of MiniMax's own worked examples for the selected mode. Update the skill and the node follows.

**No silent rewrites.** Output is checked against the skill's review checklist by a deterministic validator (`utils/h3_skill/checklist.py`). Violations go back to the model once, with the numbered error list; whatever comes back is returned as-is with a full `validation_report`. The only pipeline-side additions are the transport cleanups it reports (a stripped code fence or leaked `<think>` block) and the base-mode alignment line, which per the guide is rendered after the body exists.

**The server is managed for you.** Pick a `.gguf` from `models/LLM` in the dropdown; the mmproj pairs by filename. The node spawns `llama-server` on port 8735 with the right flags for this family (`--jinja`, Unsloth instruct sampling, `reasoning_effort` via chat_template_kwargs), health-checks it, reuses it across runs, and refuses to spawn when free VRAM is too low. `base_url` attaches to any OpenAI-compatible server instead (LM Studio, vLLM, a llama-server you started by hand). Needs a current CUDA build of llama.cpp — see the comment block in `requirements.txt`.

**Models** (put both files in `models/LLM`, from [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) — grab the current "UD V3.0" upload):
- [`Qwen3.8-27B-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-UD-Q4_K_XL.gguf) (~16.4 GB)
- [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/mmproj-F16.gguf) (~0.9 GB — the vision encoder for image inputs; rename it next to the model, e.g. `Qwen3.8-27B-mmproj-F16.gguf`, or let auto-pairing pick it as the only mmproj in the folder)

Any current vision GGUF that llama.cpp serves works here; these are the pair the node was built and tested against (arch `qwen35` needs llama.cpp ≥ b10450).

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Molmo3 Ground (Mask + Points)**

Makes a mask and points from a text prompt with the Molmo3 model.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentMolmo3Ground.gif" alt="Molmo3 Ground (Mask + Points) clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Makes a mask and points from a text prompt with Molmo3 (Ai2). The model runs in a separate vLLM server, started with tools/molmo3_server.sh. Each frame is one request, so a batch gives one mask per frame. points_json holds one list of points per frame, in pixels of the input picture.

</details>

</td>
<td width="50%" valign="top">

**Ultimate H3 Cowboy Promptor**

Writes a MiniMax H3 prompt for any kind of shot, with up to six subjects.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentUltimateH3CowboyPromptor.gif" alt="Ultimate H3 Cowboy Promptor clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Writes a MiniMax H3 prompt for any kind of shot, not just character replacement, and hands the assets straight on to the sampler. Where H3 Auto Prompt Generator does one job well (replace the performer in a video with the person in a reference image), this writes any job the H3 spec describes — and both are installed on purpose.

**Subjects are rows, not syntax.** Each row is a kind, an optional name, and a description. `character` and `environment` sit at the top of the kind list and become the guide's own `person` and `scene`; animal, object, wardrobe, interface, effect, style, action, expression and pose are all there too. Rows appear as you use them: fill the last one and the next arrives, wire `subject_4_image` and rows 1–4 are waiting. One rule runs the whole way through — **row N is `<Subject N>` is `subject_N_image` is `<Picture N>`** — so a skipped row leaves a hole rather than closing it, and says so. A row needs no image, which is how you ask for a style or an action. The typed `subjects` field is still there behind **Show advanced**, for the seventh subject or one citing two pictures at once.

**Two formats, one node.** `h3_mode` picks the skeleton. `ref` writes the six-section Ref2VA format from reference assets. The four `base_*` modes write the three-field base format — T2VA from text alone, I2VA from a first frame, FL2VA between a first and a last frame, L2VA onto a last frame — and need a different H3 checkpoint, which `h3_checkpoint_hint` names. All six of the guides' own worked examples pass this node with zero errors.

**`music_video`** is the same mode the older node has, rewritten for several subjects: the singer is whichever subject can actually sing, not an assumed `<Subject 1>`. `non_diegetic_music` becomes the lead audio section and can no longer be `N/A`, `overall_soundscape` thins to what is audible under the track, cuts land on the beat, and performance to camera becomes the action. `lyrics` reach a `<d>[Language] ...</d>` block in the shot where they are heard or the run retries; `music_source` decides whether the song is declared to H3 as `<Audio 1>`, which is what adds `audio reuse` to the task type.

**Nothing is wired twice.** The images, video and audio you plug in come back out as `ref_image_1..6`, `ref_video` (as IMAGE frames, which is what the sampler takes), `ref_video_audio` and `ref_audio`, with the `width`, `height` and `length` MiniMaxH3ReferenceToVideo wants and a `label_map` you can read against the prompt. The old five outputs never move. `length` sits on H3's 17k+5 frame grid, and `snap_duration_to_h3_grid` (on by default) makes the prompt state the duration that grid really produces — ask for 2.00 seconds and H3 renders 2.33.

Wire Cut Detective into `cut_times` to pin the shot timeline. Backends are the same seven as the older node.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**VidScribe MiniCPM Beta**

Describes images and video frames with a local vision model.

- **VidScribe MiniCPM Beta**: Describes images and video frames with a local vision model.
- **Unload MiniCPM**: Unloads the MiniCPM model to free VRAM now.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VidScribeMiniCPMBeta.gif" alt="VidScribe MiniCPM Beta clip">

<details><summary>Details: VidScribe MiniCPM Beta</summary>

GPU-accelerated vision-language model for describing images and video frames. Two selectable backends: MiniCPM-V 4.5 int4 (default) and Microsoft Mage-VL 4B (Jul 2026, stronger on video; ~10GB bf16, auto-downloads to models/magevl; thinking_mode is MiniCPM-only). Features:
- int4 quantization (~6-8GB VRAM)
- Smart frame sampling (auto-selects ~32 frames from longer videos)
- Auto-unload after 60s idle to free VRAM
- System prompt presets (default, detailed, concise, narrator, technical, accessible, creative)
- Three modes: single image, multi-image comparison, video frame sequence with temporal understanding
- Deep thinking mode for more thorough analysis

</details>

<details><summary>Details: Unload MiniCPM</summary>

Manually unload MiniCPM model to immediately free VRAM. Connect any output to trigger. Useful when you need GPU memory for other operations without waiting for the 60-second auto-unload timeout.

</details>

</td>
<td width="50%" valign="top">

**VRAM Gated Loaders**

Four loaders that wait until VidScribe has cleared its VRAM.

- **VRAM Gated Checkpoint Loader**: Loads checkpoint after VidScribe clears VRAM.
- **VRAM Gated Diffusion Model Loader**: Load Diffusion Model after VidScribe clears VRAM.
- **VRAM Gated LoRA Loader (Model Only)**: Load LoRA after VidScribe clears VRAM.
- **VRAM Gated VAE Loader**: Load VAE after VidScribe clears VRAM.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/VRAMGatedCheckpointLoader.gif" alt="VRAM Gated Loaders clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details: VRAM Gated Checkpoint Loader</summary>

Loads a checkpoint only after receiving a VRAM-cleared signal from VidScribe MiniCPM. Ensures the large VLM model is fully unloaded before loading diffusion models.

</details>

<details><summary>Details: VRAM Gated Diffusion Model Loader</summary>

Loads a UNET model only after receiving a VRAM-cleared signal. Use with FLUX or other UNET-based architectures.

</details>

<details><summary>Details: VRAM Gated LoRA Loader (Model Only)</summary>

Loads a LoRA (model-only) after receiving a VRAM-cleared signal. Applies LoRA weights to a model with configurable strength.

</details>

<details><summary>Details: VRAM Gated VAE Loader</summary>

Loads a VAE only after receiving a VRAM-cleared signal. Same sequencing pattern as the gated checkpoint loader.

</details>

</td>
</tr>
</table>

### Trent/Prompt

<table>
<tr>
<td width="50%" valign="top">

**🤠 Composition Cowboy**

Builds layout prompts for covers and posters from design presets.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CompositionCowboy.gif" alt="Composition Cowboy clip">

<details><summary>Details</summary>

Build print/cover layout prompts from curated, design-best-practice templates (magazine, comic, book, poster). Pick a preset or set select_by=index + the preset_index 'increment' control + Auto Queue to iterate styles automatically. Fill the role slots or pipe descriptions in from any VLM node via overrides_json (use the vlm_brief output to instruct it). Outputs Ideogram-4 JSON (wire into KJ's Ideogram 4 Prompt Builder import_json) and a plain-language layout prompt. Toggle include_bboxes off for models without a region grid. For full control pick 'Custom / User Defined' and supply your own regions via elements_json / the bboxes socket / import_json, plus the KJ-parity style fields (high_level_description, background, style + aesthetics/lighting/medium/style_palette) which are available on every preset.

</details>

</td>
</tr>
</table>

### Trent/Text

<table>
<tr>
<td width="50%" valign="top">

**Auto Style Dataset**

Outputs 35 prompts for a style dataset, with your own text before or after.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/AutoStyleDataset.gif" alt="Auto Style Dataset clip">

<details><summary>Details</summary>

Generates 35 prompt strings for synthetic dataset creation. Reads prompts from an external config file and applies optional prepend/append text to each output. Perfect for batch generation of training data with consistent formatting.

</details>

</td>
<td width="50%" valign="top">

**Cowboy Multi-Line String Concatenate**

Joins up to ten strings into one text, one line for each string.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CowboyMultiLineStringConcatenate.gif" alt="Cowboy Multi-Line String Concatenate clip">

<details><summary>Details</summary>

Joins up to ten strings into one string.
Each filled slot becomes one line.
Type into a slot, or connect a string to it.
An empty slot is skipped when skip_empty is on.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Cowboy Multi-Line String Concatenate (Dynamic)**

Joins any number of connected strings into one text.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CowboyMultiLineStringConcatenateDynamic.gif" alt="Cowboy Multi-Line String Concatenate (Dynamic) clip">

<details><summary>Details</summary>

Joins the connected inputs into one string.
Each input becomes one line.
Connect the last input and a new one appears.
A list input becomes one line per item.

</details>

</td>
<td width="50%" valign="top">

**Cowboy Node Title**

Gives you the title of the node that you connect.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CowboyNodeTitle.gif" alt="Cowboy Node Title clip">

<details><summary>Details</summary>

Connect any node output and get that node's title as a
string. Uses the custom title if one is set, otherwise the
node's display name.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Cowboy Widget Roundup**

Collects the titles and widget values of connected nodes into one text.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CowboyWidgetRoundup.gif" alt="Cowboy Widget Roundup clip">

<details><summary>Details</summary>

Connect nodes to the node_N inputs and type widget names into
the fields. Outputs each node's title and widget values as one
multiline string. node_count and widgets_per_node grow and
shrink the inputs and fields. Leave a name field empty to skip
it. Works through real links only - no id lookup.

</details>

</td>
<td width="50%" valign="top">

**Prompt Deck Cowboy**

Holds one prompt for each clip, behind numbered buttons.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PromptDeckCowboy.gif" alt="Prompt Deck Cowboy clip">

<details><summary>Details</summary>

Holds one prompt per clip. Click a numbered button to edit that prompt in a window, or switch to Text to write them all in one box, split by lines of =====.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**String List Cowboy**

Collects connected values into a list of strings, with a prefix and a suffix.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/StringListCowboy.gif" alt="String List Cowboy clip">

<details><summary>Details</summary>

Lassos strings together into a list with optional prefix/suffix branding. Works like Impact Pack's MakeAnyList but specialized for strings - connect any inputs and they get collected into a string list. Each string gets the prefix prepended and suffix appended. Dynamic inputs expand as you connect more values.

</details>

</td>
<td width="50%" valign="top">

**Text File Cowboy**

Loads one text file from a folder, by index or by file name.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TextFileCowboy.gif" alt="Text File Cowboy clip">

<details><summary>Details</summary>

Directory iterator for text files - the prompt-side companion to Video/Image Folder Cowboy. Loads one file selected by index (natural-sorted, with wrap/clamp/error overflow modes) or by a filename_key input: wire VideoFolderCowboy's filename output in and clip 000.mp4 loads prompts/000.txt. Outputs the file text, the bare filename, and the total file count. Edits to the file bust the cache automatically via mtime.

*Batch Loader Cowboys (Text File / Ref Folder / Ref Preview)*

> Filename-keyed batch loading for per-clip render pipelines. Wire
> **VideoFolderCowboy**'s `filename` output into the new
> **TextFileCowboy** and **RefFolderCowboy**, and clip `000.mp4`
> automatically pairs with `prompts/000.txt` and `refs/000/`.
> TextFileCowboy loads one prompt file per clip (natural sort,
> wrap/clamp/error index modes, mtime cache-busting).
> RefFolderCowboy loads up to six reference images onto six fixed
> IMAGE outputs — empty slots emit None, which optional inputs like
> the MiniMax H3 `ref_image` sockets silently skip, so all six stay
> wired and empty folders run ref-less instead of erroring.
> **RefPreviewCowboy** previews whichever slots actually hold images
> (None-tolerant, mixed sizes OK).
> Find them under **Trent/Text** and **Trent/Image**.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Text Holdup Cowboy**

Stops the run so that you can read and edit a text, then continues.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TextHoldupCowboy.gif" alt="Text Holdup Cowboy clip">

<details><summary>Details</summary>

Pauses the run and shows the incoming text in an editable dialog. Edit and send it on, or let the timeout pass it through unchanged.

</details>

</td>
</tr>
</table>

### Trent/Utilities

<table>
<tr>
<td width="50%" valign="top">

**Create Text File**

Writes text to a file and makes the folders that it needs.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FileCollisionTestNode.gif" alt="Create Text File clip">

<details><summary>Details</summary>

Creates text files with custom content. Specify a file path and content to write. Automatically adds .txt extension if none provided. Creates parent directories as needed.

</details>

</td>
<td width="50%" valign="top">

**Custom Filename Generator**

Builds a pipeline-style file name from its parts.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CustomFilenameGenerator.gif" alt="Custom Filename Generator clip">

<details><summary>Details</summary>

Creates structured filenames using templates with support for timestamps, counters, and metadata variables. Ensures consistent file naming across workflows.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Filename Extractor**

Cuts a file name down to its shot code.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FilenameExtractor.gif" alt="Filename Extractor clip">

<details><summary>Details</summary>

Parses filenames to extract embedded metadata, timestamps, and structured information. Converts filenames into usable workflow data.

</details>

</td>
<td width="50%" valign="top">

**JSON Params Extractor**

Reads generation settings from JSON and lists them one per line.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/JSONParamsExtractorNode.gif" alt="JSON Params Extractor clip">

<details><summary>Details</summary>

Extracts specific values from JSON objects using path notation. Simplifies working with structured data in workflows.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**JSON to Multi-Line Summary**

Turns selected keys of a JSON object into a multi-line key: value summary string.

<sub>No clip: the json_in input socket is declared as a combo of two type names; a STRING or JSON output cannot connect to it in frontend 1.61 (probable bug in the node)</sub>

<details><summary>Details</summary>

Converts complex JSON data into human-readable multi-line summaries. Formats nested structures for display and logging.

</details>

</td>
<td width="50%" valign="top">

**List Directory Files**

Lists the files in a folder as text, with a file count.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FileListNode.gif" alt="List Directory Files clip">

<details><summary>Details</summary>

Lists files in a directory with filtering options. Returns file paths for batch processing workflows.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**MiniH3 Magic (Frame Adjuster)**

Pads a clip to the next frame count that MiniMax H3 accepts.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MiniH3FrameAdjusterNode.gif" alt="MiniH3 Magic (Frame Adjuster) clip">

<details><summary>Details</summary>

MiniMax H3 counterpart of the Wan2.1 Frame Adjuster. Rounds a batch up to the next valid H3 frame count (17n+5: 5, 22, 39, 56, ...) by adding gray frames to the end, and also outputs the resulting duration in seconds at H3's native 24 fps. H3 can pad up to 16 frames (~0.67 s), so trim back to the original frame count after generation.

</details>

</td>
<td width="50%" valign="top">

**Number Counter**

A counter that changes by one step on each run.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CUN_NumberCounter.gif" alt="Number Counter clip">

<details><summary>Details</summary>

Generates sequential numbers with configurable start, step, and padding. Essential for batch processing and frame numbering.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Save for Next Time**

Saves data in a named slot for a later run.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/SaveForNextTime.gif" alt="Save for Next Time clip">

<details><summary>Details</summary>

Stashes data in a named slot so a *later* queue run can pick it up. Connect any mix of IMAGE, MASK, STRING, AUDIO, VIDEO and LATENT — whatever arrives together becomes one entry under `output/for_next_time/<slot_name>/`. Keeps the newest `max_entries` saves (default 10) and deletes the rest. A LATENT keeps its noise mask, and a MiniMax H3 AV latent keeps both its video and audio streams, so a later run can continue from an exact chain tail.

Entries are published by an atomic folder rename, so a run killed mid-save never leaves a half-written entry. Rename an entry folder by hand to something without the `00000001-` prefix and it becomes a permanent pin: still reachable by name, never pruned.

Has no outputs on purpose — wire your data to this node *and* to whatever else needs it.

</details>

</td>
<td width="50%" valign="top">

**Smart File Transfer (Auto-Rename)**

Copies or moves a file, and renames it when the name is in use.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/SmartFileTransferNode.gif" alt="Smart File Transfer (Auto-Rename) clip">

<details><summary>Details</summary>

Intelligent file management with automatic conflict resolution, checksums, and organized directory structures. Safely transfers files with duplicate detection.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Take from Last Time**

Reads back the data that Save for Next Time saved in an earlier run.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TakeFromLastTime.gif" alt="Take from Last Time clip">

<details><summary>Details</summary>

Reads back what Save for Next Time stashed on an earlier run. Defaults to the most recent entry; set `steps_back` to reach further back (1 = the one before newest), or type an `entry_name` (a unique prefix is enough) to pin an exact entry.

Sockets the chosen entry holds no data for are *blocked*, so only the branches that need a missing member get skipped — the rest of the graph runs normally. `found`, `entry_name` and `entry_count` always report, so you can branch on them. `fallback_mode` decides what happens when the slot is empty or `steps_back` overruns: `block` (default), `empty` (blank values), or `error`.

Save and Take on the same slot in the *same* prompt is not supported — ComfyUI does not order two unconnected nodes. The pair is for consecutive runs.

</details>

</td>
<td width="50%" valign="top">

**Text File Line Loader**

Loads one line of a text file, and the next line on the next run.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/CUN_TextFileLineLoader.gif" alt="Text File Line Loader clip">

<details><summary>Details</summary>

Loads individual lines from text files by index. Useful for iterating through prompt lists or configuration files.

</details>

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Wan2.1 Frame Adjuster**

Pads a frame batch to the next length that Wan 2.1 accepts.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/Wan21FrameAdjusterNode.gif" alt="Wan2.1 Frame Adjuster clip">

<details><summary>Details</summary>

Adjusts frame amount to always satisfy Wan 4x+1 requirements by adding gray frames to the end of a batch; use a Get Frame Range from Batch node before combining video with the original amount of frames for less headaches when using Wan.

</details>

</td>
<td width="50%" valign="top">

**WSL Path Converter**

Converts a Windows path to the Linux path that ComfyUI can open in WSL, and back.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/WSLPathConverter.gif" alt="WSL Path Converter clip">

<details><summary>Details</summary>

Turns a Windows path into the Linux path a ComfyUI running under WSL can actually open, so pasted paths work in Load Video (Path), Load Image From Path and friends. Handles `\\wsl.localhost\<distro>\...` and legacy `\\wsl$\...` UNC paths, drive letters (`C:\Users\...` → `/mnt/c/Users/...`, honouring a custom `[automount] root` in `/etc/wsl.conf`), `file://` URIs, and quotes from Explorer's "Copy as path". Set `direction` to `to_windows` to go the other way, or leave it on `auto` to always get the host's native form. The optional `append` input joins a file name onto a folder, and the `exists`/`kind` outputs report whether the target is a file, a dir, or missing. For a target outside the allowed folders (see File and Server Access) the path is still converted, but `kind` is `outside` and `exists` is false.

</details>

</td>
</tr>
</table>

### Trent/Utils

<table>
<tr>
<td width="50%" valign="top">

**Number helpers**

Small number helpers: round up, add an offset with a minimum, get the last frame index.

- **Round Up**: Always round up to the nearest whole number.
- **Int Offset Clamp**: Add offset to value and clamp to a minimum.
- **Get Effing Last Index Number**: Reports the last frame index (count - 1) and the frame count for an IMAGE batch.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/RoundUp.gif" alt="Number helpers clip">

<details><summary>Details: Round Up</summary>

Always round up to the nearest whole number. Outputs the same value as both INT and FLOAT.

</details>

<details><summary>Details: Int Offset Clamp</summary>

Add offset to value and clamp to a minimum. Default (offset=-1, min=0) computes the previous frame index safely for frame 0.

</details>

</td>
<td width="50%" valign="top">

**Meta Batch Timer**

Measures the total time of a VHS Meta Batch run, across all its batches.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/MetaBatchTimer.gif" alt="Meta Batch Timer clip">

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Workflow Timer**

Shows the time that the workflow run took.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/WorkflowTimer.gif" alt="Workflow Timer clip">

<details><summary>Details</summary>

Shows the time elapsed since the current workflow run started, measured when this node executes. Route the slow work through passthrough so it is included.

</details>

</td>
</tr>
</table>

### Trent/Flow

<table>
<tr>
<td width="50%" valign="top">

**First Valid**

Returns the first input that has a value.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FirstValid.gif" alt="First Valid clip">

<details><summary>Details</summary>

Fallback chain node that outputs the FIRST truthy value. Checks inputs in priority order: first → second → third. Returns the first truthy value found, or blocks if all are falsy. Uses lazy evaluation to skip evaluating later inputs once a truthy value is found. Perfect for providing fallback values like default images, prompts, or parameters.

</details>

</td>
<td width="50%" valign="top">

**This, That, or The Other**

A gate with three channels: only an input with a value goes through.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/ThisThatOrTheOther.gif" alt="This, That, or The Other clip">

<details><summary>Details</summary>

Parallel gating node with 3 independent input/output channels. Each input passes to its corresponding output ONLY if truthy (non-None, non-zero, non-empty). Falsy inputs block their downstream path via ExecutionBlocker. Uses lazy evaluation to avoid evaluating inputs until needed. Dynamic inputs expand as you connect (1-3 slots).

</details>

</td>
</tr>
</table>

### Trent/Optimization

<table>
<tr>
<td width="50%" valign="top">

**Patch Sol-Attention - Trent**

Patches the model with Sol-Attention, a sparse attention for long video sequences.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/PatchSolAttention.gif" alt="Patch Sol-Attention - Trent clip">

<details><summary>Details</summary>

Patches model self-attention with NVIDIA Sol-Attn (arXiv:2607.24027), training-free sparse attention for long video sequences (Wan, Hunyuan, LTX...). Uses the portable Triton reference kernel; needs an sm90+ GPU (H100 / Blackwell) and head_dim 128. Cross attention, masked attention and short sequences automatically stay dense. Bypass the node to remove the patch.

</details>

</td>
</tr>
</table>

### Trent/Segmentation

<table>
<tr>
<td width="50%" valign="top">

**Eneas Segment & Track (Trent)**

Finds and follows one object in a video from a text prompt or from points.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/TrentEneasSegment.gif" alt="Eneas Segment & Track (Trent) clip">

<details><summary>Details</summary>

[Eneas Segment & Track](docs/eneas.md) supports text and point-guided tracking, plus category masks, using an isolated Eneas runtime with automatic model downloads. [Example workflow](example_workflows/eneas_segment.json).

Track one object using text or points, or mask all objects in a category. White is foreground. Models download on first use.

</details>

</td>
</tr>
</table>

### Trent/API

<table>
<tr>
<td width="50%" valign="top">

**FAL Kling V2V (O3 Pro)**

Sends a video to the FAL Kling O3 Pro video-to-video API and returns the new frames.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/FalKlingV2V.gif" alt="FAL Kling V2V (O3 Pro) clip">

<sub>This clip shows the wiring only. The node was not run.</sub>

<details><summary>Details</summary>

Calls the FAL AI Kling O3 Pro video-to-video reference API to generate new video from a reference video and text prompt. Encodes input IMAGE batch frames to mp4, uploads to FAL CDN, and returns the generated video as frames. Supports optional style reference images (@Image1, @Image2) and character/element injection (@Element1, @Element2) with frontal face + reference image pairs. Optional AUDIO input embeds audio into the uploaded video via ffmpeg muxing -- use with keep_audio=True to preserve it in the generated output. Features auto-appending of @tags for connected inputs so you can write natural prompts, plus a built-in @ autocomplete dropdown in the prompt widget that shows available tags based on which inputs are connected. Images are auto-compressed to JPEG and downscaled if needed to stay within FAL's 10 MB upload limit. Costs $0.336 per second of generated video.

</details>

</td>
</tr>
</table>

### Trent/Testing

<table>
<tr>
<td width="50%" valign="top">

**LoRA Test Prompt Generator**

Makes ten test prompts to check a LoRA in different scenes.

<img src="https://raw.githubusercontent.com/TrentHunter82/TrentNodes/media/nodes/LoRATestPromptGenerator.gif" alt="LoRA Test Prompt Generator clip">

<details><summary>Details</summary>

Generates 10 test prompts specifically designed to validate different types of LoRA models. Supports four LoRA categories:
- **subject_person**: Portrait/character LoRAs with varied lighting, poses, and environments
- **style**: Artistic style LoRAs across diverse subjects and scenes
- **product**: Object/product LoRAs with studio and lifestyle contexts
- **vehicle**: Car/vehicle LoRAs covering angles, lighting, and motion

Outputs 10 individual prompt strings plus a combined `all_prompts` output for easy batch processing. Includes optional quality suffix to append tags like "8k, detailed" to all prompts.

</details>

</td>
</tr>
</table>

### Canvas Tools (Frontend Extensions)

These are canvas-level tools that operate on the ComfyUI graph directly -- no Python backend nodes required. They register as commands with keybindings, menu entries, and selection toolbox buttons. Toolbox buttons show their command name as a tooltip; the labels come from `locales/en/commands.json`, which the server reads at startup.

Demos of each tool are at the [top of this page](#canvas-tools-in-action).

**Grid Paste**
Duplicate any selection of nodes, groups, reroutes, or subgraphs into an automatically-arranged grid. Select your nodes, hit **Ctrl+Shift+;**, type how many copies you want, and they appear in a clean grid at your cursor position. The grid auto-calculates a roughly-square layout (e.g. 9 copies = 3x3) with 50px padding, sizes each cell to the bounding box of your selection, and preserves all internal connections between copied nodes. Widget values, node colors, group rectangles -- everything comes along for the ride.

**Grid Paste Connected**
Same grid layout, but every copy's external inputs are wired back to the original source nodes -- the same behavior as Ctrl+Shift+V but applied in bulk. Hit **Ctrl+Shift+Alt+;** to use this mode. Perfect for scenarios like pasting 6 KSamplers that all need to connect to the same checkpoint loader, or duplicating a ControlNet processing chain where every copy should read from the same source image.

Both modes wrap the entire operation in a single undo transaction, so one Ctrl+Z reverts everything. Maximum 100 copies per operation.

**VHS Swap**
One-hotkey swap of native ComfyUI video nodes to VHS (Video Helper Suite) equivalents. Replaces LoadVideo with VHS_LoadVideo and SaveVideo with VHS_VideoCombine, automatically collapsing intermediate GetVideoComponents and CreateVideo nodes and rewiring all connections. Works on selected nodes or the entire graph. Transfers widget values (filename, fps) and reconnects IMAGE/AUDIO outputs. Requires VHS to be installed. Hotkey: **Shift+V**, also available in the TrentNodes menu.

**Wire VHS Combine**
Companion to VHS Swap that finishes the wiring. Drops in (or reuses) a `VHS_VideoInfo` node off the Load Video's `video_info` output, converts the `VHS_VideoCombine` `frame_rate` widget to an input and connects the source's `loaded_fps` into it, and sets the Combine's format to `video/h264-mp4` with `crf=13`. Selection-aware: with one VHS Load Video + one VHS Video Combine selected, those are used; otherwise it falls back to the single matching pair in the graph. Whole operation is one undo. Requires VHS to be installed. Hotkey: **Shift+Alt+V**, also available in the TrentNodes menu.

**Organize Group as Grid**
The original layout tool organizes selected groups left-to-right by dependency depth, orders feeders by their downstream target and input slot, and fits each group around its contents. Uses uniform spacing and right-aligns collapsed nodes. Hotkey: **0** (top-row number key). Creates no subgraphs.

**Organize Group Compact**
Organizes selected nodes or groups left-to-right by dependency depth, using actual socket positions for row order and alignment. Shared providers follow the middle of their targets. Compaction fills available space around measured node bounds; candidate layouts favor fewer estimated straight-wire crossings, then shorter wires and smaller area. Choose **Compact** (default) or **Relaxed** spacing under **TrentNodes → Group Organizer**. By default, consumers and their direct input nodes in the same group become subgraphs with unconnected sockets and socket-backed controls exposed. Further upstream connections, values, and outputs are preserved. Providers stack above their consumer in input order. Packing uses the smallest containing group; ungrouped nodes receive layout only. Works inside subgraphs, respects pins, and supports one undo. Disable **Auto-create subgraphs** for layout only. Hotkey: **Shift+Alt+O**.

Checks: `node tests/organize_group_grid/run.mjs`. The isolated browser check is `node tests/organize_group_grid/browser.mjs` with Playwright available; it blocks workflow writes and queued jobs.

**Create Subgraph with Settings**
Creates a subgraph from the selected nodes or group and exposes editable settings on its face, without reorganizing the nodes. Socketless helper controls remain linked to their inner widgets instead of becoming execution inputs. Existing connections and values are preserved; unused inputs and outputs are exposed. Selecting an existing subgraph adds any missing exposures without nesting it again. Works in the active graph, supports undo and reload, and skips pinned selections. Hotkey: **Shift+J**.

Browser check: `node tests/subgraph_settings/browser.mjs` with Playwright available. It blocks workflow writes and queued jobs.

**Queue Selected Output Nodes**
Queues only the output nodes you have selected, plus everything upstream that feeds them, instead of the whole graph. Handy when a workflow has several save/preview branches and you only want to re-run one. Selecting a group contributes that group's output nodes, and selecting a subgraph node contributes the output nodes inside it. Muted and bypassed nodes are ignored. Honors the batch count. Hotkey: **Shift+Alt+Q**, also available in the TrentNodes menu and in the selection toolbox whenever the selection holds an active output node.

The prompt is pruned on the client, the same approach rgthree uses: everything outside the selected branch is stripped before the request is sent. That matters because core's own `Comfy.QueueSelectedOutputNodes` instead sends the whole prompt with `partial_execution_targets`, so a broken or half-wired branch somewhere else in the graph can still fail validation and block the run. Queueing still goes through `app.queuePrompt`, so `control_after_generate` seeds keep advancing. Logic is covered by `node tests/queue_selected_outputs/run.mjs`.

**Group Fold**
Folds a group down to its title bar and closes the gap, like a ripple delete on a timeline: everything to the right of the group slides left into the freed space. Unfold opens the group again and gives the space back, so every node returns to where it was. Point at a group, or select several, and press **Shift+Alt+Left** to fold and **Shift+Alt+Right** to unfold, or click the arrow at the right end of a group title bar. The bar shows the node count, drags like a group, and keeps its wires. The contents stay in the graph, so a folded workflow runs the same. Folds survive save, load, undo and redo. Any number of groups can fold and unfold in any order: the layout depends only on which groups are folded. Nested groups, reroutes, Canvas Text and Wire Tie combs inside the group fold with it. The ripple is horizontal. Hide the arrow under **TrentNodes → Group Fold** in Settings. Also in the **TrentNodes** menu and the selection toolbox.

**Organize Group Compact**

> The original **Organize Group as Grid** remains on **0** (top row).
> Select nodes or groups and press **Shift+Alt+O** to organize them by
> connection order. Each consumer and its direct input nodes in the same group become
> one subgraph, with unconnected sockets and socket-backed controls exposed
> on its face. Sources stack above the consumer in input-slot order;
> existing external wires and control values are preserved. Further upstream
> nodes stay outside. Selected consumers sharing a provider are packed together.
> Packing stays within each node's smallest containing group, even when several
> groups are selected. Ungrouped nodes receive layout only.
> Socket-aware alignment and compaction respect measured titles and previews.
> Choose **Compact** (default) or **Relaxed** layout spacing in Settings.
> Pinned nodes and groups containing pinned nodes are skipped.
> Disable **TrentNodes → Group Organizer → Auto-create subgraphs** in
> Settings for layout only. One Ctrl+Z reverts the operation.
> Find it under the **TrentNodes** menu or selection toolbox.

**Create Subgraph with Settings**

> Select nodes or a group and press **Shift+J** to create one subgraph
> with editable settings and unconnected inputs exposed automatically.
> Sliders, dropdowns, toggles, and text fields use native input links;
> socketless controls such as **control after generate** stay linked to their
> inner settings. Existing wires and values are preserved. Unused outputs are
> exposed too. Works on existing subgraphs, supports undo and reload, and skips
> pinned selections. Find it under **TrentNodes** or the selection toolbox.

**VHS Swap**

> One-hotkey swap of native ComfyUI video nodes to **VHS equivalents**.
> Replaces LoadVideo with VHS_LoadVideo and SaveVideo with VHS_VideoCombine,
> automatically collapsing intermediate GetVideoComponents and CreateVideo
> nodes. Works on selected nodes or the entire graph. **Shift+V**
> Find it under **TrentNodes** menu.

**Wire VHS Combine**

> Pairs with VHS Swap. Once you have a VHS Load Video and a
> VHS_VideoCombine in the graph, hit **Shift+Alt+V** to: add (or
> reuse) a `VHS_VideoInfo` off the Load's `video_info` output,
> convert the Combine's `frame_rate` widget to an input and wire
> the source `loaded_fps` into it, and set the Combine to
> `video/h264-mp4` with `crf=13`. Selection-aware (uses selected
> nodes when present, otherwise falls back to the single matching
> pair in the graph). Single Ctrl+Z reverts everything.
> Find it under **TrentNodes** menu.

## Requirements

- ComfyUI (latest version recommended)
- Python 3.10+
- opencv-python >= 4.8.0
- numpy >= 1.24.0
- pillow >= 10.0.0
- matplotlib >= 3.7.0
- colorama >= 0.4.6
- vosk >= 0.3.45 (for lip sync speech recognition)
- transformers >= 4.40.0 (for BiRefNet and MiniCPM-V)
- accelerate (for MiniCPM-V model loading)
- fal-client >= 0.4.0 (for FAL AI API nodes)
- requests >= 2.28.0 (for FAL video download)
- timm >= 1.0.0 (for CorridorKey Hiera backbone)
- einops >= 0.8.0 (for CorridorKey tensor operations)

<details><summary>Features, Development, Contributing</summary>

**Features**

✅ **157 nodes** for video, image, audio, API, VLM, flow control, and lip sync workflows
✅ **Canvas tools** - Grid Paste, VHS Swap, Wire VHS Combine, Organize Group as Grid, Organize Group Compact, and Create Subgraph with Settings
✅ **Organized categories** - all nodes under `Trent/` namespace
✅ **Auto-discovery** - drop nodes in `nodes/` folder and restart
✅ **Colorful startup banner** with load validation
✅ **Comprehensive error checking** on initialization
✅ **Registry published** - semantic versioning support  

**Development**

```bash
# Clone the repository
git clone https://github.com/TrentHunter82/TrentNodes.git
cd TrentNodes

# Install dependencies
pip install -r requirements.txt

# Add new nodes
# Just drop .py files in nodes/ folder - they auto-register!
```

**Contributing**

Pull requests welcome! Please:
- Follow existing code style
- Add docstrings to new nodes
- Test thoroughly before submitting
- Update this README with new nodes

</details>

## Credits

Some TrentNodes features build on, or were inspired by, other people's work:

- **Wire Tie** (Shift + right-drag): the idea comes from Dan Fessler's wire-tie demo. The combs it makes come from [comfyui-cable-management](https://github.com/vtokic/comfyui-cable-management) by Vedran Aberle Tokić (MIT), vendored in `js/cable/`.
- **Wire Tie node stacks**: the weld and the collapse pull come from [ComfyUI-NKD-Reroutes](https://github.com/Nekodificador/ComfyUI-NKD-Reroutes) by Nekodificador. The stack gap fits its default Stack Gap.
- **Noodle Wrangler circuit noodles**: the routing core is adapted from [quick-connections](https://github.com/niknah/quick-connections) by niknah (MIT).
- **Queue Selected Output Nodes**: prunes the prompt on the client, the same approach as [rgthree-comfy](https://github.com/rgthree/rgthree-comfy).
- **Save JPEG / Preview JPEG**: from [AIWarper's ComfyUI-WarperNodes](https://github.com/AIWarper/ComfyUI-WarperNodes).
- **OmniVoice Performance Transfer**: method by Nathan (SanDiegoDude) from [OmniVoice Manager](https://github.com/SanDiegoDude/OmniVoice-Manager) (Apache-2.0).
- **VoxMel TTS**: inference-only port of the [VoxMel](https://github.com/VoxDance-Lab/VoxMel) `voxcore` package (Apache-2.0).

## Support

- **Issues**: [GitHub Issues](https://github.com/TrentHunter82/TrentNodes/issues)
- **Registry**: [Comfy Registry](https://registry.comfy.org/publishers/flippingsigmas)
- **ComfyUI Discord**: [Join Server](https://discord.com/invite/comfyorg)

## License

MIT License - see [LICENSE](LICENSE) for details.

**Trent** - [Trent Films](https://github.com/TrentHunter82)

---

*Made with ❤️ for the ComfyUI community*
