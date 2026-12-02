# H3 voice swap + long-context handoff (15 to 21 November 2026)

Read this first in the next session. Older history: `docs/H3_CLIP_REFINER_CHAIN_HANDOFF.md` (the chain colour-drift work up to
run 16) and the artifacts "Long Video Colour Hold" (https://claude.ai/artifact/DrU8tCy4nCNhF9Ez8pRbwC) and
"H3 Dance Chain Findings" (https://claude.ai/artifact/JCEdpADCNT7yUw79FduUrf).
Plain-English review of everything to 24 Nov: artifact "Long Video Notebook" (https://claude.ai/artifact/DtUeWKoGgdZb9PLHFjdbdK).
Goal prompt for the next session: `docs/H3_LONG_VIDEO_GOAL_PROMPT.md`.

## 0. LONG-VIDEO STATE, 25 Nov 2026 (read this section first; the dated log in 2.2 onward is the detail)

### 0.1 The goal
One continuous long video from chained ~6 s H3 clips, on ANY clip/scene: invisible seams, no perceivable flashes, no colour drop or
drift, natural motion across every join. Judged by Trent's eye; frame metrics are only a first filter (see 0.5).

### 0.2 How the chain works (facts verified in code)
- Video Chain (TrentNodes `nodes/h3_video_chain.py`) re-queues itself once per clip. 141-frame clips, `overlap_frames` 39 = 12 video
  latents held (noise mask 0, locked) at the start of each new clip. Latent 0 of each new clip is replaced by the keystone
  (`keep_look_of_clip_1`) and read by Pin First Frame From Latent as the frame-0 keyframe.
- Two sampler passes: pass 1 = 960x544 Pika ref2va LoRA 6 steps er_sde (sigmas 1, .973, .923, .8, .571, .333, 0); pass 2 =
  MiniMaxH3LatentUpscaleWithModel to 1920x1088 + resample. Colour is decided in pass 1 (Keystone Attention on pass 2 changed nothing).
- The seed comes from PrimitiveInt node 64 (linked into Video Chain `seed` and the prompt-index math). Editing the Video Chain seed
  widget does nothing. Chain tags must stay <= ~30 chars (SaveForNextTime slot names max 64).
- Per-clip joined parts are written to `ComfyUI/temp/h3_chain/*_clip_000NN-audio.mp4` during a run; ffmpeg concat `-c copy` gives a
  partial preview for Trent mid-run.

### 0.3a FINAL RECIPE (26 Nov): passes all checks on 2 scenes x 30 clips, full res
Ref2VA + pin both passes; prompts: own small action per clip, style line "Live-action 1970s film look, fine natural film grain on a clean,
undamaged print"; Trent's real unsample E on pass 1; Remember Clip Ending keystone "last frame" + `refresh_keystone_every` 6 (both passes);
keystone clean-up on refreshed keystones (node, uncommitted: right-edge decoder tint removed with one smooth profile x per-row strength,
+ 16 px mirror refill on all four sides); Clip Refiner tail reference only on the hand-over; pass 2 without its own 2K chain
(make_pass2_free.py); Join Clips end of previous, cut_frame 30, match_colour_frames 48; no Keystone Attention.
Workflows: H3-Context-Noise-Test/'H3 Pika Video Chain Ref2VA hill_border_30clip (test).json' (hillside, v4 dialogue) and
'... desert_border_30clip (test).json' (desert). Builders in projects/h3_clip_refiner_chain/ (extend_prompts_30, make_prompt_variant,
apply_dialogue, make_pass2_free, make_scene2_desert, make_lowres). Full story: docs/H3_OVERNIGHT_REPORT.md + results page.

### 0.3 Previous best recipe (`noka_tail_20clip`, 20 clips; Trent: "only one jump at 1:07", motion good)
1. Reference to Video + Pin First Frame From Latent (both passes), p3-style prompts (no in-shot time stamps; "camera glides backward
   ... at the same distance").
2. Keystone = clip 1's LAST frame: Remember Clip Ending `keystone = "last frame"` (needs the video VAE). The seated first frame made
   strong pulls snap the shot back to the seated pose.
3. Clip Refiner (noEmbryo, statistical, strength 1) on both passes, reference = LAST 12 latents of clip 1 (`make_tailref.py`). The
   Clip Refiner and the keystone must aim at the same look: with reference = all of clip 1, new frames jumped warm at every held/new
   change (sat +15, R-B +17, x15-x42).
4. Split wiring: refined latents go ONLY to Remember Clip Ending (the hand-over). VAE Decode reads the raw pass-2 sampler output, the
   pass-2 upscaler reads the raw pass-1 output. (Refined latents on screen = one-frame flashes at the Clip Refiner region edges.)
   The refined hand-over is essential: raw hand-over = sat +28.9, brightness -19.5, sky 53.
5. Join Clips: `cut = "end of previous"`, `cut_frame = 30`, `match_colour_frames = 48`, `hold_clip_1_look` off. Cutting at frame 5
   showed camera-framing pops (the new clip re-imagines the overlap); the pop fades steadily (x10 @5, x7 @20, none @30).
6. NO Keystone Attention. Bias 2.5-3.0 held colour best (sat flat to +1..+4) but made the people wobble left/right/in/out every 3-4
   frames (one latent) and Trent called the cuts "really bad" (13-14 s, 32 s, 47-48 s, 1:00, 1:15 of `roy25_tail_20clip`).
Numbers (seed 20261107): sat 100 -> 108 (104-113 every clip end), sky 88-99, white R-B +17 -> +19, grain 0.77 -> 0.88, seams 1.3.
Remaining faults: one jump at 1:07 (frame 1608, mid clip 16, not a cut); slight sky banding that builds into a pattern before it.
Workflow: `user/default/workflows/H3-Context-Noise-Test/H3 Pika Video Chain Ref2VA noka_tail_20clip (test).json`.

### 0.4 What we learned (tested, keep)
- Every drift control must aim at ONE target. Clip Refiner, keystone and Keystone Attention each worked alone and clashed together.
- A strong attention pull toward a still picture (Keystone Attention) trades motion for colour. It also copies the keystone's pose
  and layout, not only its colour.
- A post-decode colour fix (`hold_clip_1_look`) cannot stop drift: the next clip starts from the uncorrected latents. It also made
  whites warm when combined with an in-model pull.
- Crossfades do not hide geometry pops; only a later cut does.
- A reference picture (`<Picture 2>` background plate) transfers its colour to the whole video and did not stop the jumps. Discarded.
- Split unsample E2 (hand over the first-half output at sigma 0.8): no colour gain on the 20-clip chain, grain 0.88 -> 0.79.
- Dropped / no gain: Seam Ramp, One Look refiner, raw hand-over, Keystone Attention on pass 2, crossfade, look hold, standing
  keystone without the tail reference, background plate, warmth blocks (30, 40, 47) in Keystone Attention (white R-B -23).
- Older (7-12 Nov): camera words change drift a lot ("pulls out" 4x worse than "glides backward at the same distance"); in-shot time
  stamps cause hard cuts; VAE round trips add saturation and remove grain; 8 steps / euler on pass 1 not better.
- Community: roycho (NerdNotes, Keystone Attention "balance 20" ≈ our bias 3.0 on 31-33,36-44,47; capstone = clip 1 last frame
  appended only while sampling); matlowai (keystone+capstone every 3rd clip held 2 min; the audio carry grows a drone; Late Lock /
  context noise / LoRA added nothing); NikoDemon80 (seed noise is larger than many fixes; colour/contrast set in the first steps).

### 0.5 Measuring (important)
- Our pipeline is deterministic: an exact repeat matched within 1 point. Differences > ~1 point on one seed are real; confirm wins
  on a second seed (change PrimitiveInt 64).
- Scripts in `projects/h3_clip_refiner_chain/`: `measure_full.py` (10 clips; 20-clip copy = replace `range(10)` with `range(20)`),
  `measure_joins.py` (colour/luma step at 140+102k = the held/new change), `measure_flash.py`.
- Colour/flash metrics work. MOTION METRICS DO NOT: edge correlation, phase-correlation shift/size, optical-flow jerk and global
  wobble all rated Trent's bad cuts as normal. For motion: ask Trent for times, then look at labelled frame strips (every 3 frames).
- Held/new change in the output = frame 141+102k; cuts (end of previous, cut_frame 30) = 132+102k.

### 0.6 Running / queued at handoff
- `ctxattn_20clip`: best recipe + H3KeystoneAttention mode "held frames" (NEW, uncommitted: bias on the carried-frame keys, so every
  token reads the held frames more; roycho test 23 idea, own code) bias 0.7 (~2x) on blocks 31-42,44,47, both passes. Running.
- `noka_unsE_20clip`: best recipe + Trent's REAL unsample E on pass 1 (`make_split_unsample.py <base> <tag> real`): pass 1 to 0.8,
  Swap In Unsampled Context, finish 0.8 -> 0, then unsample the finished clip 0 -> 0.8 (FlipSigmas, euler, DisableNoise) and save
  that for the next clip. Built + validated, NOT queued yet: queue it when ctxattn finishes.
- Then `noka_roll3_20clip` (rolling keystone: NEW Remember Clip Ending input `refresh_keystone_every`, uncommitted, every 3rd clip's
  last frame becomes the keystone; Continue From Last Clip uses the newest one; test `test_rolling_keystone`), then the rest of the
  queue in `docs/H3_LONG_VIDEO_GOAL_PROMPT.md`.
- 1:07 jump in noka_tail = the picture decays inside clip 16 (66.25-66.75 s: hazy, washed sky, banding, yellow edges) and snaps
  back to the clean hillside at 66.88 s.

### 0.7 Uncommitted files (commit only when Trent asks)
TrentNodes: `nodes/h3_video_chain.py` (hold_clip_1_look, cut, cut_frame, crossfade_frames, keystone "last frame"),
`nodes/h3_keystone_attention.py` (+ "held frames" mode) + test, `nodes/h3_refiner_one_look.py` + test (not recommended),
`tests/test_h3_video_chain.py` (crossfade test). Builders in `projects/h3_clip_refiner_chain/`: make_split.py, make_keystone.py,
make_tailref.py, make_split_unsample.py, set_standing_keystone.py, extend_prompts_20.py.

## Rules from Trent (keep)

- You may start ComfyUI when needed (Trent, 25 Nov): check port 8188 / comfy-mcp `server_info` first, never run a second instance.
- Queue GPU runs without asking (state what runs and the expected time); ask only if a ComfyUI job is already running or pending.
  Queue chain runs one at a time (each re-queues its own clips). After queuing, watch `/history` for errors, not only for the file.
- Use exact technical terms, no private abbreviations (CR, KA, b15 ...) in chat or reports.
- Ask before deleting anything and before installing a node pack. Check free disk space before long runs (WSL disk, ~170 GB free).
- Workflows I build: keep the default node titles. Instructions go in rgthree `Label (rgthree)` nodes (white 12 px Helvetica on
  black). Memory `workflow-node-titles-labels`.
- `comfy run` (CLI) rejects rgthree Labels as unknown nodes: queue a copy with the Labels removed. The browser ignores them.
- Commit or push only when Trent asks. Never add the uncommitted `nodes/h3_style_tokens.py` (separate dial work).
- New node files need a ComfyUI restart. Hot reload did NOT pick up input changes of the OmniVoice node either.

## 1. Chain colour hold: state of the art in our tests

Best recipe (run 16, 12 Nov): Ref2VA + Pika ref2va LoRA 6 steps er_sde + Clip Refiner (statistical, reference = clip 1) + Pin First
Frame From Latent (both passes) + p3 prompts + Join Clips `match_colour_frames 48`. Walk test, 10 clips: saturation +3.5, sky 92 %.

New this week (15 Nov, `projects/h3_clip_refiner_chain/make_nocr_refbias.py`):

| Run | Sat rise | Bright | Sky |
|---|---|---|---|
| Run 16 (with Clip Refiner) | +3.5 | +4.2 | 92 |
| Run 16 without Clip Refiner (`pika_chain_ref2va_nocr`) | +26.4 | -14.5 | 64 |
| No CR + MMH3CarryAttention reference_bias 1.0 on blocks 31-33,36-44,47, pass 1 | +26.9 | -15.7 | 65 |

- The Clip Refiner is the core of the recipe (+26 -> +3.5).
- The reference-bias test was NOT roycho's method: he biases the keystone (clean frame 0 of clip 1), we biased the Ref2VA picture tokens.
- `p-h3-image_vae_bf16` has the same encoder as `minimax_h3_video_vae_fp16` (max weight diff 3e-8). Encoding conditioning with it
  changes nothing. Its decoder keeps more grain (round trip grain -0.18 vs LynnReal -0.49); untested as a final decoder.
- ckinpdx ComfyUI-MMH3Tools pulled 82ea5fa -> e11c05e (Carry Attention node). `carry_bias` only works with his Looping Sampler.

## 2. Long-context news (Banodoco, 15 to 21 November) and what to implement

1. **Keystone Attention (roycho, geiru_context_suite, GPL-3, not installed).** Positive attention bias toward the keystone frame
   (clean frame 0 of clip 1) in chosen blocks only. Block map (roycho, 18 Nov): brightness 31-33, 36-38, 40-41, 44, 47; saturation
   30-32, 34-37, 39, 42, 44. Reported: 6-9 % brightness loss over 30 clips, 50-clip chains. MATLOWAI repeated it
   (https://gist.github.com/matlowai/755f1b19ddc8b04dd4cceae8b026ea21): blocks 30-39 give +12-16 %, 40-49 ~+3 %, 0-29 nothing;
   contrast, sharpness and tint go through the same blocks. roycho: "keystone alone doesn't do it; keystone attention + keystone keeps
   ~95 % of degradation away" and it pulls brightness toward the source clip, so switch the keystone at a scene change.
   **Implement (top priority):** our own small TrentNodes node (MIT, own code; read his for the idea only) that adds a bias to the
   attention scores of the pinned frame-0 keyframe tokens. In core, those rows are the `cond` segment in
   `transformer_options["minimax_h3_layout"].segments` (see `comfy/ldm/minimax/model.py` ~L405-426), and `block_index` is set per block.
   Use `optimized_attention_override` and chain any previous override, like MMH3CarryAttention does. Inputs: model, bias, blocks
   string. Test: run 16 graph WITHOUT the Clip Refiner + this node (bias on `cond`, blocks 30-39), against `pika_chain_ref2va_nocr`
   (+26.4) and run 16 (+3.5); then with the refiner. ~17 min per 10-clip run.
2. **Hybrid windows (roycho):** native context windows + `switch_step` (windows sample in sequence with locked overlap before the
   step, then all blend). Claims 2-3 min videos with motion and no burn. Worth one A/B against our chain after item 1.
3. **Temporal latent upscaler / de-rope** (Al Bashar, https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler; weights George0667
   v2 temporal, CC BY-NC; needs MATLOWAI MAINodes, GPL). Flags fast-motion 17-frame blocks, inserts 2-3x latent frames, redraws only
   those, exact-recovers the frame count. Trent wants a single-clip dance test first (ask before installing MAINodes + pack + weights).
   Chain risk: the pass-2 latent becomes longer, so exact recover must run before Remember Clip Ending. Also: Alex240z autoregressive
   temporal resampler, crinklypaper H3-FastDerope (anime-tuned).
4. Watch: NikoDemon H3-Disk-Upscale (decode to disk, renoise the blend when chaining upscaled clips; unreleased); ckinpdx LongCat-style
   continuation; Chandler note: core context-window fuse accumulators sit full-length on GPU (CPU hosting is identical output).

### 2.1 result (22 Nov): Keystone Attention built, test A = no gain

- Node `nodes/h3_keystone_attention.py` (`H3KeystoneAttention`, "Keystone Attention (H3)", V3, own MIT code; roycho/MATLOWAI code
  not read). Adds `bias` to the attention scores of the `cond` key rows (the pinned frame-0 keyframe) in `blocks` only; chains
  any previous `optimized_attention_override`. CPU test `tests/test_h3_keystone_attention.py` (5 tests pass). UNCOMMITTED.
- On pass 1 only: pass 2 runs Block Sparse Attention (sol-attn), which also uses the override hook and may drop a mask.
- Our "keystone" is the pin = frame 0 of each clip (from the copied overlap), not clean frame 0 of clip 1 as roycho does.
  Clip 1 has no pin, so the node does nothing there.
- Test A (run 16 graph, Clip Refiners bypassed, bias 1.0, blocks 30-39; builder `projects/h3_clip_refiner_chain/make_keystone.py`,
  workflow `H3-Context-Noise-Test/H3 Pika Video Chain Ref2VA nocr_keystone (test).json`, output `pika_chain_ref2va_nocr_keystone`):

| Run | Sat rise | Bright | Sky |
|---|---|---|---|
| No CR (`nocr`) | +26.4 | -14.5 | 64 |
| No CR + Keystone Attention 1.0, 30-39 | +29.0 | -16.5 | 66 |
| Run 16 (with CR) | +3.5 | +4.2 | 92 |

  Join steps stay small (mean sat step 1.3). Grid: `Downloads/keystone_A_grid_titled.mp4` (with the 15 Nov ref-bias run).
- Test B (with CR) NOT run, because A did not help. `cr_keystone` workflow is built and ready.
- Correction: run 16 has keep_look_of_clip_1 ON, so held latent 0 and the pin ARE clip 1's real frame 0 (roycho's keystone).
- v2 (22 Nov): node now also biases held latent 0, and a `mode` input: `context slice` (own log-sum-exp math, 3 attention
  passes: only the carried latents give up attention, keystone weight e^bias) or `whole sequence` (v1). Held latents found from
  the real denoise_mask in a DIFFUSION_MODEL wrapper. 7 CPU tests + CUDA lse check. Run `nocr_keystone_v2` (no CR, context slice,
  bias 3.0 = x20, roycho lighting blocks 31-33, 36-44, 47, pass 1; ~1:40/clip, about +10 s/clip): WORSE, sat +32.9, bright -18.5,
  white R-B +37. The frames show why: the x20 pull drags framing toward the keystone (the seated close-up) - clip 4 jumps to a
  close-up, warmer faces. Keystone pull fights a moving camera; roycho's chains are mostly static scenes. Grid
  `Downloads/keystone_v2_grid_titled.mp4`.
- Verdict: two attention-bias variants, no colour gain on the walk test. Clip Refiner stays the fix.
- Run C (22 Nov, `cr_keystone_lightblocks`): run 16 WITH Clip Refiner + context slice bias 1.0 on lighting blocks, pass 1: sat +6.4
  (run 16 +3.5), sky 87, grain 0.77->0.92, whites cooler (R-B -9). No gain. Grid `Downloads/keystone_C_grid_titled.mp4`.
- REFINER FLASHES (Trent saw them; `projects/h3_clip_refiner_chain/measure_flash.py`): refiner runs have one-frame colour pulses
  at +2..+4 frames after the joins (7 of 9 joins; run 16 join 1 luma 93.5 -> 88.3 -> 92.1) AND at -34..-39 frames before the joins.
  Those are the refiner's head/body and body/tail region edges (noEmbryo minimax.py:924-938, separate per-channel affine per region,
  hard edge at 12 latents); the VAE decodes the latent step as a one-frame pulse. No-refiner runs show no join pattern (15-27
  scattered flashes vs 35-37). Join Clips match_colour_frames cannot remove a one-frame pulse. Next: ramp the correction across
  the region edges (own TrentNodes step after the refiner, or local noEmbryo patch).
- Old note: bias on clip 1's real frame 0 (roycho's keystone) as an extra keyframe; stronger bias (2-3); MMH3CarryAttention
  `guide_bias` does the same as this node.

## 3. OmniVoice Performance Transfer node (new, pushed)

TrentNodes `nodes/omnivoice_perform.py` + `utils/omnivoice/`. Commits 345892f (nodes), 3a60340 (segments, gate, room tone),
d37d64a (gate fix). Model folder `models/omnivoice/OmniVoice` (3.1 GB copy of k2-fsa/OmniVoice; weights CC-BY-NC).
Method by Nathan (SanDiegoDude), OmniVoice Manager (F:\OmniVoice-Manager, Apache-2.0): pin codebook layer 0 of the performance's
token grid (timing) at a stride, generate the rest with the target voice clone prompt.

- `strength` = pin stride in voice mode: 3 -> every 3rd token, 5 -> 6th, 6 -> 8th (6 is mine, untuned). 25 tokens/s, so stride 8 =
  one anchor per 0.32 s: the voice is freest but fast speech drifts late (up to 0.7 s).
- `max_segment_seconds` (5): cuts at the quietest point between words, Whisper per piece, exact-length join. Short pieces hold the
  target voice better.
- `gate_silence`: mutes the output where the performance is silent (threshold max(10 % of p99, 3x p10 noise floor), opens 0.15 s
  before speech, holds 0.6 s after).
- `room_tone`: the MelBandRoFormer `instruments` stem; voice is set to the original vocal level (performance minus room).
- My fix vs Nathan: no 0.1 s edge pad, so the output has the exact input length.
- Trent's best: strength 6, guidance 5.5, 128 steps, 5 s segments. Where lip timing matters, use strength 3 for that piece.

Key lesson: H3 Ref2VA audio references cannot separate words from timbre (v1-v3 failed). With a real guide video H3 copies the mouth
from the guide frames; locked audio barely moves the lips (re-render diff 2-3/255). So the **audio** must match the original timing:
OmniVoice strength is the sync control.

## 4. Character swap project (goggins-lotus.mp4, frames 1379-1927 at 24 fps)

- Shot 1 (segment frames 0-457): Jensen (`jenson.webp` sheet, first-frame swap `edit_00005_.png`), voice `jenson.wav` 4.46 s + 4.5 s.
- Cut at segment 19.083 s (frame 458). Shot 2 (458-548): long-haired character (`input/longhair_character_sheet.png`), voice
  `RAM_Altman.wav` 16:35 + 10 s. Next source cut 116 frames after 1837, so shot 2 runs are 107 frames.
- **Final:** `Downloads/character_swap_FINAL_v3_girls_comp.mp4` = v4 run frames 0-344 + clips 4-5 re-render (345-457, audio with
  "girls" at strength 3) + shot 2 run (458-548). Audio: comp voice `input/jensen_revoice_comp.wav` + shot 2 mix, -18 LUFS.
- Workflows (`user/default/workflows/H3-Context-Noise-Test/` + Downloads): v4 `H3 Character Swap Chain + OmniVoice Audio Guide v4 (test).json`
  (chain, OmniVoice runs once and is cached, per-clip trim at Video Chain song_start, Add Guide audio both passes, Join Clips gets
  the same audio); v5 `H3 Character Swap Shot 2 + OmniVoice Audio Guide v5 (test).json` (1 clip). Builders in
  `projects/h3_clip_refiner_chain/make_character_swap_voice_v4.py`, `make_shot2_swap_v5.py`.
- Resume trick: H3VideoChain `clips_already_made = N` + `clips = extra clips` re-renders from the saved ending of clip N
  (`clips` counts NEW clips). Backups of the overwritten clip 4/5 endings are in the old session scratchpad (gone after reboot).
- Shot 2 is a little softer than the 2K render; no colour match across the shot cut yet.

## 5. Open items (offer, do not start without Trent's OK)

1. Keystone Attention node (section 2.1) + walk-chain A/B. Top priority.
2. Temporal latent upscaler single-clip dance test (installs needed).
3. OmniVoice per-segment strength (auto: tighter stride where speech is fast), and a node that does the room-tone split itself.
4. H3 partial audio pin (designed, not built): pin the target audio latent by step range / time stride / strength via the audio
   noise mask, as Continue From Last Clip does for the overlap.
5. Shot-aware chain: detect cuts in the guide video (Cut Detective) and split runs at them automatically.
6. Hybrid windows A/B; second scene and seed for the run 16 recipe (still one scene, one seed).

### 2.2 Refiner Seam Ramp (23 Nov, uncommitted)
- Node `nodes/h3_refiner_seam_ramp.py` (H3RefinerSeamRamp, Trent/MiniMax) + `tests/test_h3_refiner_seam_ramp.py` (2 CPU tests pass). Fits refined = a*original + b per latent/channel, box-smooths a, b over 2*ramp+1 latents, keeps the residual.
- Run `pika_chain_ref2va_cr_seamramp` = run 16 + ramp 3 after both refiners (builder `projects/h3_clip_refiner_chain/make_seamramp.py`). Grid: Downloads/seamramp_vs_run16.mp4.
- Colour: sat +4.8 (run 16 +3.5), sky 93 (92), grain 0.82 (0.74). Flashes 37 (35).
- Join pulses (+1..+4): run 16 at 8 of 9 joins; ramp at joins 1, 3, 9 only (+ join 6 at +5). Joins 2, 4, 5, 7, 8 now clean. Tail-edge pulses (-34..-39): 3 in both.
- BUT join 1 got much worse (frames 141-144, x27 vs x8). Not yet explained. Tail-edge pulses unchanged, so they likely come from the detail/band residual, not the affine.
- Join-1 diagnosis (2-clip run `cr_seamramp_diag` + latent dumps + VAE decode):
  - Clip 1: refiner is identity (own reference). Clip 2 = 42 latents; refiner head = latents 0-11 (frames 0-44), held overlap = 39 frames, so the head/body step (latent 11->12) lies just after the join, and join frame 141 = clip-2 frame 39 = inside latent 10.
  - Per-latent fits are clean on real latents (pooled = unpooled). The median/pooled fit fix (now in the node, 3 tests) is safer but does not change join 1.
  - Raw decode of clip 2 frames 39/40: refiner only 95/91 sat, -22/-24 R-B; with ramp 98/89, -20/-33. The VAE renders the ramp's small change to latents 10-11 (0.04-0.06) unevenly across that latent's 4 frames. Join Clips' colour matrix is mild (eig 0.9-1.15) and only carries the step into frames 141/142.
  - Next idea: ramp the head edge only on the body side (latents >= edge), leaving the join latents as the refiner made them.
- One-sided (trailing) ramp, 2-clip diag `cr_seamramp_diag_00002`: latents 0-11 unchanged (<=0.002), ramp starts at latent 12 (step 0.118). Join 1 frames 141/142 sat 108.6/96.9 (run 16 100.6/98.1, old ramp 111.3/88.7): half the old flash, still worse than run 16.
  - So latent 10 decodes differently although it is unchanged: the ViT VAE decodes over 5-latent temporal windows, so a change at latent 12 leaks into the join frames. Any ramp that starts within ~2 latents of the join will flash there.
  - Options: start the ramp >= 3 latents after the edge, or move the refiner head edge onto the join (noEmbryo uses 12 latents for a 39-frame overlap; the join is in latent 10).
- Correction: `_steps_for_frames(39)` = 12, so latents 0-11 are exactly the held overlap and latent 12 decodes to output frame 141. The refiner head/body edge IS the join; a noEmbryo edge patch has nothing to move.
- `delay` input added (default 3; latents after an edge keep the earlier correction; 4 tests pass). 2-clip diag `cr_seamramp_delay3_diag`: frame 141 sat/R-B 108.7/+3.7, same as the one-sided ramp (108.6/+3.8); run 16 100.6/-0.4. Frames 144-160 run ~4 R-B bluer (head look kept). Max frame step 140-190 sat/RB/luma: run 16 5.0/2.1/5.0, one-sided 11.8/7.0/6.4, delay3 8.3/5.6/4.7.
- Verdict: any change that gives latent 12 the head's correction flashes frame 141; run 16's latent step 11->12 decodes clean there. The ramp does not fix join 1 in any form. Run 16 stays the best method; Seam Ramp node not recommended (uncommitted).
- Join Clips fit window test: JOIN_LOOK_FRAMES 4 -> 12, 2-clip run 16 copy `join12_diag` (ramp 0). Join 1 almost identical: max frame step 140-200 sat/RB/luma 6.0/1.8/5.7 (run 16: 5.0/2.1/5.0); the luma dip 93.8 -> 88.8 at frames 142-143 stays. So the residual join pulse is in the decoded frames, not the colour match. Reverted to 4.
- Cause confirmed: luma step after each join, run 16 5.0/5.4/3.1/1.8/3.6/1.7/2.4/2.2/2.2 vs nocr 2.2/1.1/1.4/1.5/1.1/0.8/1.9/1.4/0.6 (and same pattern 33-40 frames before joins). The refiner's separate head/body/tail corrections make the seam flashes; roycho-style no-refiner runs have none.
- Seam Ramp renamed/rewritten as `nodes/h3_refiner_one_look.py` (H3RefinerOneLook, body correction on every latent; 2 tests). 2-clip diag `cr_onelook_diag`: tail edge better (max luma step frames 195-215: 1.3 vs run 16 1.8, nocr 1.0) but join 1 MUCH worse (frames 141-143 luma 92.6/100.1/85.3, sat step 37). Full run NOT started.
  - Reading: the refiner's head correction matches the held head's stats to the body; that match is what keeps the decode at the join sane. Giving the head the body's affine brings back the raw held/new stat gap. Next test: one look on the tail only (head as the refiner made it).
- NEW DIRECTION: colour hold after decode. Join Clips `hold_clip_1_look` (default off; uncommitted): clip 1 saves the look (mean+cov) of its last overlap_frames (standing frames, not the seated opening: R-B +3.1 seated vs -5.7 standing); later clips get a full-matrix match to it, faded in after the join match. Builder `projects/h3_clip_refiner_chain/make_anchor.py` (refiners bypassed).
  - 2-clip `nocr_anchorend_diag`: join 1 step 3.0/0.9/2.2 (nocr 2.9/0.8/2.2, run 16 5.0/2.1/5.0), tail edge = nocr. End of clip 2 sat/R-B 107.5/-6.2 (anchor 103.1/-5.8; nocr 109.8/-2.2; run 16 100.4/-24.0). Tint held, saturation partly.
- 20-clip run `nocr_anchorend_20` (no refiner + hold_clip_1_look from standing frames; prompts extended by `extend_prompts_20.py`, ending moved to clip 20). 2079 frames.
  - Joins clean: luma step after all 19 joins 0.7-2.1 (nocr 0.7-2.1; run 16 1.7-5.5). Flash finder 40 over 2079 frames (run 16: 35 over 1059).
  - Colour: R-B per clip end -2..-6 (anchor -5.8) = tint held for 20 clips. Saturation rises to ~116 by clip 6 then stays flat (anchor 103; nocr reached 128 by clip 10). Sky R-B drifts -64 -> -54 (less blue).
  - Run 16 re-measured the same way: R-B -24 and sky R-B -89..-99 from clip 2 on = the refiner holds saturation but pushes everything blue.
  - Grids: Downloads/anchor_10clip_compare.mp4 (run 16 | nocr | anchor), Downloads/anchor_20clip.mp4.
  - Next: a saturation trim in the same pass (scale chroma to the anchor's mean saturation).
- `cr_split` 10 clips (refined latents -> endings + pass 2, VAE decode reads raw pass-2 output, hold_clip_1_look): grain 0.77->0.80 (best; run 16 0.74), but sat +15.5, white-RB +23, join 1 luma step 9.8 (raw clip 2 held/new edge on the cut). Builder make_split.py.
- Join Clips `cut` option (uncommitted): "start of next" (default) / "end of previous" (roycho's way: cut the overlap off the clip before, keep the new clip whole). With keep_look_of_clip_1, frames 0-4 of a continued clip show clip 1's keystone + a ghost blend, so the cut goes KEYSTONE_FRAMES = 5 into the new clip and overlap-5 off the clip before. Builder make_cut.py.
  - `cr_cutprev5_diag` (run 16 + end of previous, 2 clips): cut at 107 clean (luma step 1.3, frames continuous by eye); refiner head/body edge at 141 unchanged (5.1 vs run 16 5.0).
  - Next: cr_split + end of previous (raw decode has no refiner edge; its held/new edge is then inside one decode).
- `cr_split_cutprev` 10 clips (split + end of previous + clip 1 look): grain 0.79->0.80, sat +12.7, white-RB +17->+23, 36 flashes. Cuts at 107+102k clean (0.3-1.8). Held/new change at 141+102k still 9.9/3.6/3.0 at joins 1-3, then <=2. Cause: the pass-1 refined latent feeds pass 2 (upscale + resample), so the pass-1 refiner's head/body step is baked into the raw pass-2 output. Next: also feed pass 2 from the raw pass-1 output (refined pass 1 -> low-res ending only). Grid: Downloads/combined_grid.mp4.
- `cr_split2_cutprev` (refiners feed ONLY the chain endings; upscaler reads raw pass 1, decode reads raw pass 2; end of previous; clip 1 look): held/new 1.3/1.7/4.0/1.2/1.1/0.9/1.4/1.1/2.3 (join 1 fixed: 9.9 -> 1.3), cuts 0.3-1.8, 27 flashes (lowest), grain 0.79->0.82 (best). Colour still drifts: sat +17.5, white-sat 15->30, white-RB +5->+24. Best seams + detail so far; colour is the open item (saturation/white trim). Grid: Downloads/split2_grid.mp4. Builder: make_split.py <tag> 10 'end of previous' pass1.
- Remember Clip Ending `keystone` option (uncommitted): "first frame" (default) / "last frame" (decode clip 1, re-encode its last frame as the frame-0 keystone; needs vae). Script set_standing_keystone.py.
  - `cr_split2_standkey` (split2 + end of previous + clip 1 look + standing keystone): sat +14.9 (seated 17.5), sky 92 (87), held/new 0.9-2.8, cuts 0.6-2.5, 37 flashes, grain 0.79->0.93. BUT whites much warmer: white-sat 16->44, white-RB +8->+39 (seated 30 / +24). Suspect: the keystone went through decode + encode with the light lynnreal VAE (encode quality unknown).
- roycho block chart (NerdNotes #4, 19 Nov): sat 30-32,34-37,39,42,44; warmth 30,34,36-37,39-40,44,47; sharpness AGAINST 31,38,41,45,48,49 (in his lighting set). Proposed colour set without anti-sharp blocks: 30,32,34-37,39-40,42,44,47.
- Standing-keystone VAE check (2026-11-23): light-VAE encode->decode of the standing frame changes white R-B by 0.2 (+13.5 -> +13.3); the keystone itself was cooler than the seated one (+11.9 vs +14.6). The VAE is NOT the cause of standkey's warm whites.
- Keystone Attention colour set on split2_cutprev (bias, blocks 30,32,34-37,39-40,42,44,47, context slice; builder `make_keystone.py <tag> <bias> <blocks> <mode> <base tag>`):
  - `cr_split2_colourkey` (bias 3.0 + clip 1 look): sat +2.9 (first run to hold it), sky 100, but white-RB +5->+33, 40 flashes (new ones at the cuts, 107+102k).
  - `..._nohold` (bias 3.0, hold_clip_1_look off): whites fixed (+10->+3, white-sat 18->22), sat -8.6 (over-pull), cut flashes unchanged (39) = not from the colour match. Join 5->6 R-B +8.5.
  - `..._b15` (bias 1.5, hold off): sat -1.4 (98-104 all clips), white-RB +11->-6, sky 91, joins mean R-B 0.69 (5->6 fixed), grain 0.78->0.70 (softer), 35 flashes; cut flashes (311 x8, 515 x10) unchanged.
- Join Clips `crossfade_frames` (default 0, end of previous only; uncommitted): fades from the frames cut off the clip before (saved as cut_fade.safetensors) into the same moment of the new clip. `..._b15_xfade` (6 frames): no gain (37 flashes, 514->515 step 11.5 both). Frames show a CAMERA FRAMING jump at the cut, not a time slip or a colour step: the context-noised overlap is re-imagined, so geometry differs a few px. Fades cannot hide that.
- Join Clips `cut_frame` (default 5 = KEYSTONE_FRAMES, end of previous only; uncommitted): where the cut sits in the held frames. `..._b15_cut30` (cut 30): 26 flashes (lowest of all runs), no flash left at any cut, cut step / nearby motion 1.21 -> 1.02 (= invisible); colour as b15 (sat -2.0, white-RB -6, sky 92); grain still 0.70.
- CURRENT BEST 2026-11-24: split2 wiring + end of previous + cut_frame 30 + Keystone Attention colour set bias 1.5 context slice + hold_clip_1_look OFF + match_colour_frames 48. Workflow "H3 Pika Video Chain Ref2VA cr_split2_colourkey_b15_cut30 (test).json". Open item: grain 0.70 (cutprev 0.82) -> try bias 2.0 or a light sharpen. Grids: Downloads/cut5_vs_cut30.mp4, bias30_vs_bias15.mp4, hardcut_vs_crossfade.mp4.
- 2026-11-24 sweep (all end of previous, hold off unless said, split2):
  - `colourkey_b20_cut30` (bias 2.0, colour set): grain 0.83, sat -3.4, sky 94, but white-RB -> -23 (blue), 33 flashes, cut step 1.10.
  - `colourkey_b15_cut20`: cut flashes x4-x7 at 4 cuts (step 1.16); pop fades steadily over the held frames (x10 @5, x7 @20, none @30). Keep cut_frame 30.
  - `nowarm_b20_cut30` (bias 2.0, blocks 32,34-37,39,42,44 = colour set minus warmth-only 30,40,47): grain 0.81, white-RB -10, sat +3.4, 20 flashes (lowest), cut 1.09; sky fades 100->85.
  - `nowarm_b20_cut30_20clip` (20 clips): cuts stay clean (mean 1.11), grain 0.77->0.83 held, white-RB +8, BUT drift returns after clip 10: sat +21.5 (121 at clip 20), sky 76. Old `nocr_anchorend_20` (hold on, no KA): sat +13.1 plateau, sky 77, grain 0.81. Keystone Attention alone slows drift but does not stop it. Next: same + hold_clip_1_look on (`nowarm_b20_cut30_hold_20clip`).
  - `nowarm_hold_20clip` (same + hold_clip_1_look ON; tag shortened: SaveForNextTime slot names max 64 chars, the long tag failed at once): same generation (cut steps identical), post-decode hold does NOT stop the late drift: sat +19.7 (119 @20), white-RB +16->+25 (warmer), sky 77, grain 0.92 (the matrix match adds contrast). So the clip 10-20 drift is in the generated pictures; a decode-side match cannot pull it back. Old no-refiner anchor run plateaued at +13 — different generation path.
  - Ranking for 10 clips: nowarm_b20_cut30 (hold off) best overall (grain 0.81, 20 flashes, clean cuts, sat +3.4) — sky fades to 85. For 20+ clips none is solved; next ideas: bias ramp up with clip index, or roycho Late Lock/capstone, or test whether refined endings (split2) feed drift vs nocr endings.
  - `rawend_20clip` (best 20-clip setup, but Remember Clip Ending fed the RAW sampler outputs 17/24, refiners unused): much WORSE: sat +28.9 (136 peak), brightness -19.5, white-RB +17->+45, white-sat 22->53, sky 100->53; grain 0.91, 36 flashes. The refined hand-over is a major part of the colour hold; the clip 10-20 build-up does not come from it.
  - `ka2pass_20clip` (best 20-clip setup + a second H3KeystoneAttention, same settings, on the pass-2 guider; pass 2 has Continue mask + pin, so it engages): no change: sat +21.4 (vs +21.5), sky 76, white-RB +7, grain 0.83, cuts 1.11. Per-clip values differ by <=1. Colour is set in pass 1; pass 2 (upscale refine) only adds detail. Matches NikoDemon80: contrast/colour are set at the first steps.
  - `roy3_2pass_20clip` (roycho's set: H3KeystoneAttention bias 3.0 (= his balance 20) context slice, blocks 31-33,36-44,47, on both passes; else best 20-clip setup): FIRST RUN TO HOLD 20 CLIPS. sat 100 -> 94 (-6.3; 91-98 from clip 10 on, no build-up), sky 100 -> 99 (held!), sky R-B -79 -> -77, brightness -4.1, white-RB +17 -> +19 (steady), white-sat 22 -> 26, cuts clean (1.06, max 1.4). Costs: grain 0.77 -> 0.73 (softer), flash score 1.86 (was ~1.6). Grid Downloads/ours_vs_roycho_setting_20clip.mp4. Seed-2 repeat queued (`roy3_seed2_20clip`).
  - Trent: roy3 "pulls back to the original image in the middle of the shot". Found: clip 5 frames ~533-561 (about 22 s) return to the SEATED opening pose (knees in shot) = the keystone's content (roycho saw the same: clip 1 scenery returns with a strong keystone).
  - `roy3_seed2_20clip` was NOT a second seed: the H3VideoChain `seed` input is linked from PrimitiveInt node 64 (20261107), so the widget edit was ignored. It is an exact repeat: numbers within 1, same snap frames => the pipeline is deterministic, and run-to-run measurement noise on one seed is <=1 point. For a real second seed, change node 64.
  - Queued `roy3_stand_20clip`: roy3 + Remember Clip Ending keystone = "last frame" (keystone = clip 1's last, standing frame) to stop the seated snap-back.
  - `roy3_stand_20clip` (roycho Keystone Attention set + standing keystone): NO seated snap-back (0 frames near the seated opening; contact sheet = same standing two-shot all 20 clips). Flattest colour of all runs: sat 100 -> 104 (104-110 every clip end), sky 98-101 every clip, brightness +1.2, grain 0.76 -> 0.80. Costs: white-RB +17 -> +24, white-sat 22 -> 31; one-frame steps at the held/new change of some joins (frame 1161 x4.9 = join 11, 958 x4.4, 1058 x3.8; seams max 3.9 vs 1.4), flash score 1.99. Grid Downloads/seated_vs_standing_keystone_20clip.mp4. Real seed 2 queued (`roy3_stand_s2_20clip`, PrimitiveInt node 64 = 20261108).
  - `roy3_stand_s2_20clip` (real seed 2 via PrimitiveInt 64 = 20261108): CONFIRMS. sat 104.6 -> 105.5 (+0.9; 105-112 every clip end after clip 2), sky 91-103, white-RB +21 -> +21, grain 0.73 -> 0.80, no seated snap, seams max 2.0. Held/new step again at join 9 (frame 957, x4.1). Next: `roy25_stand_20clip` (bias 2.5) to soften the held/new steps.
  - `roy25_stand_20clip` (bias 2.5, standing keystone): colour hold the same (sat +3.2, 104-110 per clip; sky 96-102), white-RB +17 -> +22, grain 0.77 -> 0.78. Held/new steps (frame 141+102k, step / nearby motion): bias 3.0 = 3.0,1.0,1.3,1.0,3.7,1.1,1.9,1.1,3.7,0.8,1.4,0.8,1.0,3.6,1.1,1.2,0.9,2.9; bias 2.5 = 2.8,1.0,1.3,1.1,3.9,1.2,1.3,1.3,3.7,1.6,1.0,1.1,1.2,1.0,1.2,1.0,1.1,1.4. The big ones sit at the SAME joins (2, 6, 10) in both: not the bias. Bias 2.5 removes the ones at joins 15 and 19. Next: what is special about joins 2/6/10 (every 4th clip).
  - CORRECTION: the "joins 2/6/10" pattern was a narrow-window artefact. Wider window (max step within +-3 frames of 141+102k / median of +-4..10): no Keystone Attention 0 big steps; seated keystone 1; standing keystone bias 3.0 8 (seed 2: 5); bias 2.5 6; split unsample 8.
  - CAUSE of the held/new steps (measure_joins on 20 clips): standing-keystone runs jump WARM where new frames start: sat +13..+15, R-B +13..+17 (x15-x42) at joins 3,7,9,11,13,16,20 (no-KA run: <=1.6). Two anchors disagree: Clip Refiner reference = all of clip 1 (mostly cooler seated frames) sets the held hand-over look; Keystone Attention pulls new frames to the standing last frame (warmer).
  - `roy3_stand_su_20clip` (split unsample E2 on pass 1, sigma 0.8, + standing keystone bias 3.0): colour hold same (sat +3.7, sky 97-101) but whites warmer (white-RB +18 -> +28, white-sat 23 -> 33), held/new steps not better (8 over 2.5). No gain from the split unsample here. Builder make_split_unsample.py.
  - Queued `roy25_tail_20clip`: bias 2.5 standing keystone + Clip Refiner reference = last 12 latents of clip 1 (make_tailref.py, from the 12 Nov tailref builder) so both anchors share the standing look.
  - `roy25_tail_20clip` = NEW BEST (seed 1): Keystone Attention bias 2.5 context slice blocks 31-33,36-44,47 (both passes) + Remember Clip Ending keystone "last frame" + Clip Refiner reference = last 12 latents of clip 1 (both passes) + refined latents only to Remember Clip Ending + Join Clips end of previous, cut_frame 30, match_colour_frames 48, hold off. Held/new steps GONE (max 1.5, 0 over 2.5; join colour steps mean sat 0.51 / R-B 0.40 vs 3.33 / 5.93 with the whole-clip reference); sat 100 -> 105 (104-109 every clip end), sky 95-102 every clip, sky R-B flat, grain 0.77 -> 0.87 (sharpest 20-clip run), seams max 1.3, no seated snap, 35 flashes (score 1.66). Whites +17 -> +23. Grids Downloads/BEST_20clip_matched_anchors.mp4, refiner_ref_all_vs_end_20clip.mp4. Seed 2 queued (`roy25_tail_s2_20clip`).
  - `roy25_tail_s2_20clip` (best recipe, seed 2): colour hold CONFIRMED: sat 104.6 -> 105.0 (105-118, flat from clip 6), sky 96-102 from clip 4, sky R-B flat, join colour steps mean sat 0.50 / R-B 0.32. Weaker than seed 1 on: 2 held/new steps over 2.5 (max 3.8), luma seam max 2.9, grain 0.74 -> 0.76, white-RB +21 -> +26.
  - Trent: "background still shifts and jumps on a few clips". Measured: the background (tree line) is REDRAWN within a few frames (e.g. clip 18 near 74 s), not a camera move. Same amount in runs without strong Keystone Attention (background change after camera alignment, median 4.2-4.5 in all three runs) => a general model habit, now visible because colour holds. Nothing anchors the layout of the background (no reference of the place, camera glides back). Next: background plate reference (clip 1 standing frame with the women removed, H3 image edit) as a second Ref2VA reference + the same background sentence in every prompt.
  - Background plate: frame 138 of roy25_tail (input/h3_hillside_standing_src.png) -> "MiniMax H3 Image Edit (Trent)" copy "H3 Hillside Plate Edit (queue).json" (prompt enhancer on, "remove both women ...") -> output/h3_image_edit/hillside_plate_00001_.png, copied to input/h3_hillside_plate.png (clean empty hillside, same light; tree row slightly re-invented).
  - Queued `plate_20clip` = best recipe + LoadImage(h3_hillside_plate.png) -> ref_image_1 on both MiniMaxH3ReferenceToVideo nodes + all 20 prompt sections: <Subject 3> = "... a row of round dark pine trees along the ridge ..., the setting of <Picture 2>", retention "as in <Picture 2>", detailed_description "Behind them, the hillside of <Picture 2> stays the same for the whole take: ... the same row of round dark pine trees along the ridge ...".
- 2026-11-25 MOTION REGRESSION (Trent, watching roy25_tail BEST_20clip_matched_anchors.mp4): "colour is much better but the cuts are really bad": 13-14 s, 32 s, 47-48 s (real bad), 1:00-1:01 (very bad), 1:15 "zooms in like it wants to jump". "The motion wasn't bad at all when we started today (no Keystone Attention), now colour is good but motion is way worse."
  - Frame strip 1128-1173 (47-49 s): the two women shift left/right/in/out every 3-4 frames (= one latent) before the cut. Strong Keystone Attention (bias 2.5-3.0, context slice) moves attention from the carried frames to the keystone; each latent is pulled toward the keystone pose by a different amount.
  - NONE of my metrics flag it: colour/luma steps, time-repeat test, edge correlation, phase-correlation shift/size, optical-flow jerk at cuts, global-flow wobble per second all rate these moments as normal. Do not trust frame metrics for motion quality; ask Trent for times and look at frame strips.
  - plate_20clip stopped at clip 16 (also bias 2.5). Queued `noka_tail_20clip` = roy25_tail with both H3KeystoneAttention nodes bypassed (Clip Refiner tail reference + standing keystone pin only): does colour still hold when the anchors agree, with the old motion?
  - `noka_tail_20clip` (Keystone Attention OFF; standing keystone pin + Clip Refiner tail reference (last 12 latents of clip 1) + split wiring + cut_frame 30): colour holds without Keystone Attention once the anchors agree: sat 100 -> 108 (+7.8; 104-113 all clips, no runaway; old no-KA whole-clip-reference run +21.5), sky 88-99, white-RB +17 -> +19 (steady), grain 0.77 -> 0.88, join colour steps mean 0.83 / 0.54, seams max 1.3. Motion for Trent to judge (Downloads/no_keystone_attention_20clip.mp4). Queued `noka_su_20clip` = same + E2 split unsample on pass 1.
  - `noka_su_20clip` (no Keystone Attention + E2 split unsample pass 1): about the same as without it: sat +5.3 (104-114, a bump to 113-114 at clips 5-7), sky 86-98, white-RB +18 -> +23, grain 0.76 -> 0.79 (softer than 0.88), join colour steps 1.10 / 0.63. No measured gain; motion for Trent to judge (Downloads/noka_vs_noka_split_unsample_20clip.mp4).
  - Queued `noka_plate_20clip` = noka_tail + hillside plate as ref_image_1 / <Picture 2> + background sentence in all 20 prompts.
  - Trent's review of `noka_tail_20clip`: only ONE jump, at 1:07 (frame 1608, mid clip 16, not a cut or held/new), plus slight sky banding that builds into a pattern before the jump. Wobble gone without Keystone Attention.
  - `noka_plate_20clip` (noka_tail + hillside plate as <Picture 2>): the plate's colour leaks into the whole video: clip 1 end sat 115 (vs 100), white-RB +23 -> +31; drift over the chain flat (+1.3), sky 77-98, grain 0.88. Background stability for Trent to judge (Downloads/noka_vs_background_plate_20clip.mp4). If it helps, ColorMatch (MKL) the plate to the real standing frame first.
  - H3KeystoneAttention new mode "held frames" (uncommitted): the whole-sequence bias goes on the carried (held) frame keys instead of the keystone, so every token reads the held frames more (roycho test 23 Context Attention idea, own code). 7 tests pass.
  - Queued `ctxattn_20clip` = noka_tail + "held frames" bias 0.7 (~2x attention) on blocks 31-42,44,47, both passes.
  - Trent: background plate run still jumped just before 1:00 => DISCARDED (plate as <Picture 2> does not stop the jumps and shifts the colour). Do not pursue.
- 2026-11-25 overnight session (unattended):
  - CAUSE of the 1:07 jump in `noka_tail_20clip`: it is a SNAP-BACK TO THE KEYSTONE. Frame 1605 matches frame 140 (clip 1's last frame = the standing keystone): same tree line, same white object at left, nearly the same pose. Frames 1560-1602 had drifted to a different layout (flat distant landscape, hazy sky). The pinned keystone holds colour, but when the scene drifts far from it the model jumps back to it in one frame. Rolling keystone (`noka_roll3_20clip`) is the direct test.
  - METHOD FIX: `measure_full.py` 'seams' = step at frame 141+102k = the held/new change, NOT the cut. Since cut_frame 30 the cuts are at 132+102k. Earlier 'seams max' numbers for cut_frame 30 runs therefore do not measure the cuts. 20-clip copy in the session scratchpad now reports both.
  - Sky texture (band-pass of luma in the blue sky, every 2 s): `noka_tail_20clip` rises from ~0.40 (20-40 s) to ~0.55 (60-66 s) before the snap; `noka_su_20clip` stays ~0.40. Trees in the sky area can confound it; a hint only.
  - Trent now allows starting ComfyUI when it is down (25 Nov).
  - NEW MEASURES (scratchpad mw20.py / snapfind.py, copy to the project before the session ends): per-clip colour = mean of 8 frames at clip frames 85-125 (output clip k>=2 starts at 132+102(k-2) with its own frame 30) because the old 'clip end' frame 140+102k is frame 38 of the next clip, inside the 48-frame Join Clips colour match. Report the LARGEST change at any clip, not clip 20 only (baseline white R-B hits +34 at clip 8 by the old measure). Jump finder = one-frame diff > 2.5x the local median and > 12 (240x136), not at 132+102k.
  - SNAP-BACK IN EVERY STANDING-KEYSTONE RUN: noka_tail 66.9 s (f1605), noka_su 68.3 s (f1639), ctxattn 69.3 s (f1664), all to the clip-1-last-frame layout (checked by eye); noka_plate 48.4 s (f1161). Colour resets at the snap (baseline sat 110 -> 106, white R-B +29 -> +12, sky 90 -> 98 %).
  - `ctxattn_20clip` (Keystone Attention mode "held frames" bias 0.7, blocks 31-42,44,47, both passes): FAIL. Clean-window colour: sat max +12 (baseline +8), white R-B max +21 (baseline +10), sky low 82 % (88), grain low 0.74. Motion 13-15 s / 47-49 s same as baseline; 59-68 s worse decay (blotchy banded sky, yellow edges, pink skin smears at 67 s), snap-back moved to 69.3 s. Downloads/held_frames_attention_20clip.mp4 + best_vs_held_frames_attention_20clip.mp4.
  - Method review (subagent, checked): pin never A/B'd at 20 clips; 8 steps / euler dropped because of the time-stamp cut, not the sampler; 'old no-KA whole-clip-reference +21.5' line above is wrong (that run had Keystone Attention 2.0); most results one seed + one scene. Pass-2 seed is NOT fixed (both RandomNoise seeds linked from Video Chain).
  - Running results page: https://claude.ai/artifact/CRNqPxfQEaPaWMXRiRw9HA (source projects/h3_clip_refiner_chain/run_log/: runs.json + history.json -> build_page.py -> index.html; previews via preview.sh).
  - Queued 02:35 `noka_unsE_20clip`.
  - `noka_unsE_20clip` (Trent's real unsample E, pass 1): DECAY GONE. 59-68 s clean (baseline hazy/banded there); sky band texture stays ~0.35-0.45 to 70 s. Snap-back still comes, later: 76.2 s (frame 1830, clip 18). Clean-window colour: sat max +11, white R-B max +10, sky low 82 %, grain low 0.67; cuts max 1.4. No wobble at 13-15 / 47-49 / 59-61 s. Downloads/real_unsample_E_20clip.mp4 + best_vs_real_unsample_E_20clip.mp4.
  - Built + validated: `noka_nokey_20clip` (keep_look_of_clip_1 off both passes, nothing else), `noka_unsE_roll3_20clip`, `noka_unsE_nokey_20clip` (make_split_unsample.py ... real).
  - Queued 03:14 `noka_roll3_20clip`.
  - `noka_roll3_20clip` (rolling keystone every 3, refresh verified: endings clip_0000 + clip_0003 carry first_video): NO SNAP (jump finder empty), colour passes (sat max +9, white R-B max +10, sky low 87 %, grain 0.67, cuts 1.4) BUT the decay is locked in: pink blotchy skin / smeared faces from 59 s (clip 14) to the end, never recovers. Snap and decay are two faults: unsample E fixes the decay, a moving keystone fixes the snap -> next `noka_unsE_roll3_20clip`. Downloads/rolling_keystone_every3_20clip.mp4 + best_vs_rolling_keystone_every3_20clip.mp4.
  - Queued 03:49 `noka_nokey_20clip`. An interrupt to swap in the combination was refused by the permission system; it runs to the end.
  - Script fix: measure_window.py in the project had overwritten itself with its JSON (my own bug in the save path); restored, output now goes to the session scratchpad.
  - `noka_nokey_20clip` (keep_look_of_clip_1 off, nothing else): FAIL. No snap, faces clean, but framing drifts wider from clip 3 (people smaller, more navy sky), sat max +18 (+8 already at clip 3), sky low 71 %, sky band texture climbs to ~1.0 (highest of all). The keystone holds colour AND framing; keep one. Downloads/no_keystone_20clip.mp4 + best_vs_no_keystone_20clip.mp4.
  - Queued 04:21 `noka_unsE_roll3_20clip` (unsample E + rolling keystone every 3).
  - `noka_unsE_roll3_20clip` (unsample E + rolling keystone every 3) = NEW BEST on seed 1: no jumps (finder empty), NO decay (59-76 s clean, sky band texture <= 0.51 all run), no wobble in any window. Colour: sat max +14 (clip 12), end +7; white R-B max +9; sky low 82 %; grain 0.66-0.78; cuts 1.4. Each fix covers the other: unsample E keeps clips clean so each new keystone is clean; the rolling keystone removes the snap target. Downloads/unsample_E_rolling_keystone_20clip.mp4 + best_vs_unsample_E_rolling_keystone_20clip.mp4.
  - Built + validated: `noka_unsE_roll3_s2_20clip` (seed 20261108), `noka_unsE_roll3_30clip` (extend_prompts_30.py: 10 new walk lines before the ending, RegexExtract 30 groups, Video Chain clips 30), `noka_unsE_roll6_20clip`.
  - Queued 05:04 `noka_unsE_roll3_s2_20clip`.
  - `noka_unsE_roll3_s2_20clip` (seed 20261108): CONFIRMS. No jumps, no decay, no wobble. Sat max +15 from clip 1 but +12 of it at clip 2 (stand-up content); clip 2 -> 20 within +3. White R-B max +11, sky low 82 %, grain 0.70-0.77, cuts 1.4. Downloads/unsample_E_rolling_keystone_seed2_20clip.mp4 + best_vs_...seed2.
  - NEW FAULT of the combination only: right frame edge turns orange late (edge 6 px R-B minus inner, every 10 s: seed 1 ... +3 +10 +19, seed 2 ... +13 +22 +32 +33; baseline, unsample E alone, rolling keystone alone all ~0). Guess: VAE edge error from each keystone re-encode, carried by the unsampled hand-over. Test = every 6 clips (`noka_unsE_roll6_20clip`).
  - Queued 05:46 `noka_unsE_roll3_30clip` (30 clips, ~51 min).
  - PROMPT SUSPECTS (Trent's idea, 06:10): extend_prompts_20.py copied clip 9 into clips 9-19 with only new dialogue, so 11 clips in a row say '<Subject 2> ... looks out at the hills' (clips 2-8 each have their own action). Decay + all snaps fall in that block. And every clip has '<Subject 3> ... fully_preserved - the hillside, grass, trees, sky ... stay exactly as in <Picture 1>' (= the seated start image) during a 90 s dolly. Built (make_prompt_variant.py): `noka_vary_20clip` (own action per clip 9-19) and `noka_loose_20clip` (Subject 3 partially_preserved, trees/hills change as they walk), both on the noka_tail recipe. projects/h3_clip_refiner_chain/run_queue.sh (nohup, log run_queue.log) queues after the 30-clip run: vary, loose, then noka_unsE_roll6_20clip.
  - `noka_unsE_roll3_30clip` (30 clips, 2:06): no jumps, no decay; sat clip 2->30 within 7, end +3; sky low 83 %; sky band flat ~0.45-0.57; faces softer after clip 20; white R-B drifts cooler late (+18 -> +6..+16). ORANGE RIGHT EDGE grows: right-edge tint every 10 s -5 ... +4 +9 +20 +29 +42 +50 +50; clearly visible from ~90 s. Working explanation: unsample E adds a small edge error to each hand-over; a fixed keystone resets it, a rolling keystone copies it into the next clips (loop). Downloads/unsample_E_rolling_keystone_30clip.mp4.
  - New dialogue (Trent): projects/h3_clip_refiner_chain/walk_dialogue_v4.json (30 pairs about tonight's work + jokes) + apply_dialogue.py; built `noka_unsE_roll3_v4_30clip` (not queued: prompt tests keep the old dialogue so they stay clean A/Bs).
  - EDGE FIX (node change, uncommitted, tests 14/14): `_clean_edges` in nodes/h3_video_chain.py, applied in Remember Clip Ending only to refreshed keystones before vae.encode: per outer column (48 px band, full weight outer 2/3), the 65-row-smoothed colour is moved to the mean of the next 48 px inward. Real frame 2640 of the 30-clip run: edge tint +65 -> 0. Test run `noka_unsE_roll3_edge_20clip` (same graph, new tag). run_queue.sh restarted: vary -> loose -> edge (roll6 dropped from the queue, still built).
  - E2 RECHECK (Trent asked about 'breaking up the sampling and continuing on the next run' = E2): `noka_su_20clip` strips at 59-68 s are CLEAN (no decay), like real unsample E; its right edge stays -2 (real E alone reached +4, E + rolling keystone +50). So the unsample step probably makes the edge error. Built `noka_su_roll3_20clip` (E2 + rolling keystone every 3, make_split_unsample.py without 'real'); queued by a second run_queue.sh after the edge test. Note: the edge clean-up is live by hot reload, so this run also has it.
  - LOW-RES SCREENING (Trent: save time): make_lowres.py <base> <new> = pass-1-only copy: VAE Decode <- raw pass-1 sampler (what the upscaler read), audio decode <- pass-1 latent, Join Clips saved <- pass-1 Remember; pass-2 Remember Clip Ending + SaveForNextTime ..._high muted (both are OUTPUT nodes, so a rewire alone kept pass 2 running); validator then prunes all 22 pass-2 nodes. Calibration queued after vary: `noka_tail_lo_20clip`, `noka_unsE_roll3_lo_20clip` (the latter has the edge fix live). Queue runners replaced; loose / edge / E2+roll3 wait for the calibration verdict.
  - `noka_vary_20clip` (prompt test 1: own action per clip 9-19, baseline recipe, same dialogue): decay mostly GONE (59-76 s no haze/blotches, slightly soft; landscape flatter), snap still comes but later: 76.1 s (f1826). Colour: sat max +9, white R-B max +12, sky low 88 %. The copied 'looks out at the hills' prompt fed the decay; the fixed keystone causes the snap. Use varied prompts in the final recipe. Downloads/prompt_vary_actions_20clip.mp4 + best_vs_....
  - LOW-RES CALIBRATION: `noka_tail_lo_20clip` = 12 min for 20 clips (full res 34 min, 2.8x). Snap at EXACTLY the same frame 1605 with the same drifted layout before it; colour pattern the same (sat max +7 vs +8). Haze/bands weaker at low res -> pass 2 amplifies the decay. Rule: screen snaps/layout/colour at low res; confirm decay + orange edge at full res. Queued after `noka_unsE_roll3_lo_20clip`: `noka_su_roll3_vary_lo_20clip`, `noka_unsE_roll3_vary_lo_20clip` (+ full-res copies built).
  - `noka_unsE_roll3_lo_20clip` (calibration 2, edge fix live): no jumps, like full res; sat max +12; white R-B ends -13 (cooler than full res); sky low 85 %. Low-res screening accepted.
  - `noka_su_roll3_vary_lo_20clip` (E2 + rolling keystone + varied prompts, low res): FAIL on motion. Jump finder: steps at 15 of 19 cuts (132+102k) AND 4 frames later (one latent); frame strip 333-342: head turns in one frame at the cut, sky hazes / faces blur at 340. E2's re-developed held frames do not match the frames before the cut (7 Nov saw x1.8-3.3 seams too). No snap; whites cooler (-15). E2 dropped; real unsample E stays.
  - `noka_unsE_roll3_vary_lo_20clip` (real unsample E + rolling keystone + varied prompts, low res): PASSES the screen: no jumps/pops/snap, sat max +10; brightest-pixel R-B cools +17 -> -1 (clothes look the same by eye at f100/1000/2000).
  - Queued 08:17 `noka_final_30clip` (built: extend_prompts_30 -> make_prompt_variant vary -> apply_dialogue v4; unsample E + rolling keystone 3 + edge fix live).
  - `noka_final_30clip` (unsample E + rolling keystone 3 + edge fix + varied prompts + v4 dialogue, full res): EDGE FIXED (right-edge tint stays -5..+2 all 30 clips; old 30-clip +50), no jumps, sat clip 2->30 within 4. FAIL on late haze: from ~80 s cyan streaks in the sky, last clips pink blotchy skin + glowing whites (brightest-pixel R-B +25 -> -9). The old 30-clip run also softens late. Low-res runs stay clean -> the haze is built in sampler pass 2, which carries its own 2K hand-over with no unsample. Downloads/final_recipe_new_dialogue_30clip.mp4.
  - Queued `noka_final_p2free_30clip` (make_pass2_free.py: pass-2 sampler + pass-2 pin read the upscaler output, pass-2 Continue From Last Clip pruned; every clip's 2K pass starts from the clean pass-1 result). Risk: texture pop at cuts.
  - `noka_final_p2free_30clip`: no jumps, cuts max 1.5; late faces cleaner (less pink blotching) than noka_final_30clip; BUT late sky haze with vertical streaks unchanged and brightest-pixel R-B still cools to -13 (max dev -31); sky band texture climbs to 0.82 at the end. CORRECTION: the haze is NOT only pass 2: low-res screens were 20 clips and the haze starts ~clip 20 (low-res 20-clip runs of this recipe also cooled -15..-18). Working explanation: each rolling-keystone refresh copies a slightly hazier/cooler clip end, so the look drifts over ~9 refreshes. Next fix: colour-matrix match (_match_look) of each refreshed keystone to clip 1's keystone before encode. Queued 10:24 `noka_final_lo_30clip` (low res, 30 clips, before-run). Downloads/final_recipe_pass2_no_chain_30clip.mp4.
  - `noka_final_lo_30clip` (before-run, low res 30 clips): late cooling reproduces (brightest R-B +17 -> -16, max dev -33; sky band rises after ~100 s); white tint steps down right after refreshes (clip 10, 17, 20, 26).
  - KEYSTONE LOOK MATCH (node change, uncommitted, tests 14/14; test_rolling_keystone rewritten with a fake VAE that separates layout (gradient direction) from look (red offset)): Remember Clip Ending, on a refresh, decodes clip 1's keystone (ending clip_0000 first_video) and _match_look's the new keystone frame to its mean/cov before encode, after _clean_edges. Queued 10:51 `noka_look_lo_30clip` (same graph as noka_final_lo_30clip, new tag).
  - `noka_look_lo_30clip`: WORSE (sat max +17 vs +13, sky low 73 % vs 83 %, cooling unchanged -32, sky band to 0.81). Verified active (clip_0003 first_video differs, clips 0-3 video identical). Whole-frame look match to clip 1 is content-confounded (more sky / other background). REVERTED; test_rolling_keystone kept (now asserts the refreshed keystone keeps the new clip's layout AND look). Tests 14/14. Queued 11:18 `noka_roll6_lo_30clip` (refresh_keystone_every 6, low res, 30 clips).
  - `noka_roll6_lo_30clip` (final recipe, refresh_keystone_every 6, low res, 30 clips): BEST 30-CLIP RESULT. No jumps; sat clip 2->30 within 3; brightest-pixel R-B within +7/-6 all 30 clips (every 3: -33); sky >= 85 %; sky band flat 0.35-0.53 to the end; strips clean to 127 s. Fewer refreshes = drifted look copied less often; 6 clips short enough for no snap. Downloads/rolling_keystone_every6_lowres_30clip.mp4.
  - Queued 11:44 `noka_final6_30clip` = noka_final_p2free_30clip (pass 2 no chain, varied prompts, v4 dialogue, unsample E, edge fix) with refresh 6, full res.
  - `noka_final6_30clip` = NEW BEST, PASSES ALL CHECKS (seed 1, full res, 30 clips, v4 dialogue): no jumps, cuts max 1.5, no wobble in any window 13-119 s; sat clip 2->30 within 3; white R-B +9/-4 (no late cooling); sky 82-86 % flat; right edge within +-2; sky band flat. Downloads/BEST_30clip_keystone_every6_new_dialogue.mp4 + every3_vs_every6_30clip.mp4. Queued 12:44 `noka_final6_s2_30clip` (seed 20261108).
  - `noka_final6_s2_30clip` (seed 20261108): motion + colour HOLD (no jumps, cuts <= 1.7, sat clip 2->30 within 3, white +4/-8 no trend, sky 82-86 %, edge ok, windows clean to 118 s). ONE FAULT: a fixed dark dust spot at the top-left sky (centre ~x 120, y 38 at 1920) grows from ~65 s (contrast +1 -> +10) + scratch lines at the top-right edge = model-drawn film damage copied forward. Seed 1: none. Suspect the style line 'grainy Kodak film texture'. Queued: `noka_f6s2_lo_30clip` (same, low res) then `noka_f6s2_clean_lo_30clip` ('fine natural film grain on a clean, undamaged print'). Downloads/BEST_recipe_seed2_30clip.mp4.
  - Low-res seed-2 A/B: old style line `noka_f6s2_lo_30clip` -> dust spot appears at low res too (+9 by the end, from ~70 s); 'fine natural film grain on a clean, undamaged print' `noka_f6s2_clean_lo_30clip` -> spot 0 all 30 clips, no scratches, no jumps, colour within ~6 of clip 2 (sky % lower = more sky in frame). ADOPT the clean-print line. Queued 14:39 `noka_clean_s2_30clip` then `noka_clean_30clip` (full res, both seeds) via run_queue.sh.
  - KIJAI PR #17993 (WIP, 25 Nov 20:12 UTC, 'Add sequential window sampling to MiniMax-H3 context window node'; fetched locally as branch `kijai-sequential-windows` = master + 1 commit, NOT checked out): new MiniMaxH3ContextWindows inputs `sequential_steps` + `carry_frames` (5..., step 17). The first sequential_steps steps run window by window, each window holding the last carry latents of the previous window's prediction (masked) and regenerating the rest of the overlap; then a joint finish over the whole latent with normal fused context windows. One sampler run, one long latent; per-window prompts via split conds. Kijai: same as 'hybrid windows'; only works because H3 can continue in latent space; no global reference beyond the window (so drift/keystone questions stay). Replaces FreeNoise when on.
  - Banodoco 23-25 Nov (minimax_h3_chatter): roycho saw Trent's rolling keystone ('I like. May steal'); roycho: the closer the clip stays to the keystone the more it steers LAYOUT, further away it only steers colour/detail (= our snap finding); H3 treats frame 0 as a detail-info frame: a damaged frame 0 can triple the degradation speed, a good one cuts it ~60% (= our dust-spot copy + edge fix). Alex240z: sequential windows let repairs propagate; per-window cond index. RuneX: PR #17989 makes context windows work with Open H3 Regenerate 2K IC (124-frame limit) -> possible pass-2 alternative. LukeG89: context windows 'crossfade' look; Geiru switch-step for continuation.
  - Kijai 25 Nov 18:23: Pika LoRA (or any distill) can make H3 skip frames; it was trained at 25 fps; 'doing the audio in 25 fps' fixed it (core comfy_extras/nodes_minimax_h3.py FPS = 24 -> audio latents = round(frames/24*40): 141 frames = 235; at 25 fps = 226). OUR RUNS: noka_final6_30clip + s2: 0 single-frame motion jumps >1.8x off the cuts, 0 frozen frames -> no skips seen. Flash finder: ~50 sensitive hits per run, NOT in a 4-frame pattern (fps mismatch would be latent-periodic), clustered at clip-local frames 37-40 = held/new change. 25-fps test needs core FPS + chain _audio_steps + Join Clips audio; only if the held/new flickers are visible.
  - spark-attn (Kijai 25 Nov 13:51): Sol-attn + one idea + kernel opts ~10 % faster sparse attention (comfy-kitchen PR #367 + ComfyUI PR #17988, testers wanted). Speed only; our chain uses sol-attn on pass 2 only (BlockSparseAttention node 5).
  - `noka_clean_s2_30clip` (clean-print line, seed 2, full res): dust spot 0 all 30 clips, no jumps, cuts <= 1.5, white +3/-9, edge ok; sat clip 2->30 within +8 (mid bump, back by the end). Remaining: faint crinkle/creased-film texture along the TOP border in the last 10-20 s; top-border high-pass vs inner sky at 120 s: final6 s1 2.3, final6 s2 2.6, clean s2 2.7, noka_tail (20 clips) up to 2.1 -> older slow fault, not from the wording. Downloads/BEST_clean_print_seed2_30clip.mp4.
  - `noka_clean_30clip` (clean-print, seed 1, full res, v4 dialogue): no jumps, cuts <= 1.6, dust 0, edge ok; sat +11 from clip 2 (old wording: within 3), whites -11 in the last 4 clips; top-border texture 2.4 at the end. By eye steady. Both seeds pass motion; colour within ~10. Downloads/BEST_clean_print_seed1_30clip.mp4.
  - KIJAI SEQUENTIAL WINDOWS TEST (Trent OK'd; ComfyUI stopped, checked out `kijai-sequential-windows`, restarted in background: nohup venv/bin/python main.py --disable-cuda-malloc, log projects/h3_clip_refiner_chain/comfy_pr17993.log). Builder projects/h3_clip_refiner_chain/seqwin/make_seqwin.py (API prompt: one Ref2VA latent at 960x544, Pika LoRA, er_sde 6 steps, MiniMaxH3ContextWindows 141/39 pyramid, sequential_steps, carry_frames 22, split per-window prompts optional). 10 windows (1059 frames, ~5 min): hand-overs <= 1.7x, no jumps (seamless) BUT drift: sat +34 (seq 2) / +20 (seq 4) / +12 plateau (seq 6 = all steps window by window); darker 22 / 12 / 10. The joint finish drives the drift. No anchor. Queued 17:36 `seqwin_s6_30w` (30 windows, seq 6, 30 split prompts). Downloads/kijai_sequential_windows_10w_lowres.mp4.
  - `seqwin_s6_30w` (30 windows, seq 6, carry 22, 30 split prompts, 3099 frames, ~15 min low res): seamless, no jumps, BUT runaway drift: sky 100 -> 36 % (night, stars appear), white R-B +16 -> +72 (warm then green clothes), grain 0.81 -> 1.27, dark rounded gate border. Needs an anchor (keystone / Clip Refiner); the PR has no hook for one. Chain recipe stays best. ComfyUI switched BACK to master (0263e4880) and restarted in background (log projects/h3_clip_refiner_chain/comfy_master_restart.log). Branch kijai-sequential-windows kept locally. Downloads/kijai_sequential_windows_30w_lowres.mp4.
  - SECOND SCENE `desert_lo_30clip` (make_scene2_desert.py from noka_clean_30clip: grindhouse desert woman image, 30 new six-section prompts, single speaker; best recipe unchanged): no jumps, windows clean, look holds 2 min; sat flat (+2/-9), sky >= 85 %; brightest-pixel R-B +45 -> -19 = more white cloud in frame (by eye no shift). Full res `desert_30clip` queued 18:19. Downloads/second_scene_desert_lowres_30clip.mp4.
  - `desert_30clip` (second scene, full res): no jumps, cuts <= 1.4, sat flat +5/-7, sky >= 83 %, look holds. Last 2-3 clips: top-edge scratch lines + right-sky streaks (right-edge tint +27 at the end, top-border texture up to 3.8) + an invented flying object. Same late border fault as the hillside. Downloads/second_scene_desert_30clip.mp4.
  - Border texture check: per-frame edge texture through the final clip shows no end spike; top-border measure spikes at 70-100 s were clouds at the edge (by eye). Real fault = faint creases along the top/right edges and spreading into the sky late (seen at clean_s2 frame 3000). NODE CHANGE 3 (uncommitted, tests 15/15): _clean_edges also softens fine detail in the 48 px band (9x9 box blur, same ramp) of each REFRESHED keystone; new test test_clean_edges_softens_edge_scratches. A/B queued: `noka_soft_s2_30clip` (= noka_clean_s2_30clip, only the node change differs).
  - `noka_soft_s2_30clip`: top creases mostly gone but a heavily damaged strip (scratches, red/white streaks) down the RIGHT edge late; upper-right sky texture 0.74 vs 0.55 at the end. NODE CHANGE 3 REVERTED (tests 14/14). Queued `noka_over_s2_30clip` (make_overscan.py: pass 1 1024x576, pass 2 2048x1152, ImageCrop 1920x1088 at x 64 y 32 before Join Clips; Resize nodes pruned).
  - `noka_over_s2_30clip` (overscan 1024x576 / 2048x1152, centre crop 1920x1088): FAIL: 2 layout jumps (29.5 s f708, 50.5 s f1211), people larger late, upper-right sky texture still rises (1.42 vs 0.55 at the end), white -27. Dropped. Best recipe = clean-print noka_clean_30clip / noka_clean_s2_30clip (+ desert_30clip). Remaining: faint late edge creases; needs Trent's eye.
  - CREASE LEAD: top-right sky crop at f3000: noka_unsE_roll3_30clip (no edge fix, refresh 3) = no creases (orange edge instead); noka_tail = none; noka_clean_s2 (edge fix) = clear creases; noka_final6 (edge fix) = faint. Suspect the edge colour fix itself. A/B queued 21:30 `noka_noedge_s2_30clip` (= noka_clean_s2_30clip with the edge fix OFF). (temporary code change restored at 22:25.)
  - `noka_noedge_s2_30clip` (edge fix OFF): creases GONE (upper-right sky texture 0.26 vs 0.55 at the end, top crop clean) but orange right edge back (+33). => the 4-side edge fix caused the creases. NODE CHANGE: _clean_edges now cleans ONLY the right edge (tests 14/14; a 15-column smoothing variant was tried and dropped: it cut the correction's column pattern only ~25 %). A/B queued 22:30 `noka_redge_s2_30clip`.
  - `noka_redge_s2_30clip` (right-edge-only fix): top creases GONE, orange edge gone (+1), but crinkles left INSIDE the right band (per-column correction copies content detail). NODE CHANGE: right-edge fix now = one column profile (tint averaged over all rows) x per-row strength (least squares, smoothed 65 rows); correction roughness 0.058 vs 0.178 (f1700) / 0.102 vs 0.214 (f3000), tint 45 -> -1; tests 14/14. A/B queued 23:28 `noka_pedge_s2_30clip`.
  - `noka_pedge_s2_30clip` (smooth-profile right-edge fix): EDGES CLEAN. Upper sky texture 0.18 at the end (lowest of all), right-band texture 0.61 (no fix 0.69, per-column fix 1.69), right-edge tint mostly within +-6 (+11 last). No jumps. FINAL edge fix. Queued final full-res 30-clip runs with the final node code: `final_hill_30clip` (= noka_clean_30clip) then `final_desert_30clip`. Downloads/edge_fix_final_seed2_30clip.mp4.
  - `final_hill_30clip` (FINAL recipe + final node code, seed 1, v4 dialogue, full res): PASSES: no jumps, cuts <= 1.7, windows clean to 119 s, edges clean (texture spikes at 100/110 s = a tree in the corner), sat clip 2->30 within ~10, white blouse slightly cooler in the last clip. Downloads/FINAL_hillside_30clip_new_dialogue.mp4.
  - `final_desert_30clip`: passes motion/colour/right edge, BUT scratchy marks along the TOP 16-20 px grow in the second half (top-12-rows detail / rows 40-52: 7.1 at the end; old 4-side-fix desert 2.2-3.1; hillside runs <= 1.6; source picture 0.8 -> model-drawn, copied by keystones). NODE CHANGE: _clean_edges also refills the outer BORDER = 16 px on all four sides with a mirror of the next 16 px (refreshed keystones only); test test_clean_edges_refills_border_marks; tests 15/15. Queued 02:15 `desert_border_30clip` then `hill_border_30clip`. Downloads/FINAL_desert_30clip.mp4.
  - `desert_border_30clip` (final node code: right-edge profile tint fix + 16 px mirror refill all sides): PASSES: top marks 1.0-1.4 (was 7.0), no jumps, right edge ok, sat +5/-3 (end -1), look holds. Downloads/FINAL2_desert_30clip.mp4.
  - `hill_border_30clip` (final node code, hillside, seed 1, v4 dialogue): PASSES: no jumps, cuts <= 1.6, top/right/sky clean, sat clip 2->30 within 10, white max -12 (was -28). FINAL STATE: both scenes pass with workflows H3-Context-Noise-Test/'H3 Pika Video Chain Ref2VA hill_border_30clip (test).json' and '... desert_border_30clip (test).json'. Downloads/FINAL2_hillside_30clip_new_dialogue.mp4 + FINAL2_desert_30clip.mp4.
  - `final_hill_s2_30clip` (final code, seed 20261108): no jumps, cuts <= 1.7, top marks 1.0, dust 0, sky flat, sat clip 2->30 within 8; ONE faint fault: thin light vertical streak ~20 px from the right edge at 60-80 s (+ slight warm tint at the edge bottom), right-edge measure +24/+38, gone by 100 s. Possible cause: the 16 px mirror refill copies cols -32..-16 outward. Downloads/FINAL2_hillside_seed2_30clip.mp4.
  - Streak check: same seed WITHOUT the refill (`noka_pedge_s2_30clip`) = clean right-edge sky; WITH the refill = streak + warm strip (brightest column near the edge vs sky +19 at 80 s vs +7). The left/right mirror refill makes a seam line 16 px in that the model draws as a streak. NODE CHANGE: refill now TOP AND BOTTOM ONLY (right edge = tint profile fix only); tests 15/15. Queued `final3_hill_s2_30clip` then `final3_desert_30clip`.
  - `final3_hill_s2_30clip` (refill top/bottom only): 60-80 s streak GONE (right streak +7..+11 like the no-refill run), right tint small all run, no jumps, top marks normal. A faint crease near the right edge in the LAST clip (f3000), seed/run-variable (no-refill run was nearly clean there). Downloads/FINAL3_hillside_seed2_30clip.mp4.
  - `final3_desert_30clip`: no in-clip jumps, sat +4.6/-3.6, white R-B +47 -> -10 (same slow cooling in ALL desert runs = recipe, not code). TOP-BORDER MARKS RETURN after 1:40 (rows 0-12 vs 40-52 detail 4.5x at end; desert_border four-sided refill stayed < 2.0). Grow after the last refresh (clip 25), so the model draws them; top/bottom refill alone does not hold on every run. Downloads/FINAL3_desert_30clip.mp4.
  - TRENT EYE CHECK 26 Nov ~06:15: background trees jump at the cuts (5.50 s, 14.00 s). METHOD FAULT: measure_jumps.py skips cut frames, so every cut-jump was invisible to the scripts. New measures (scratchpad bgcuts.py / cutshift.py): background step at the cut ~2x normal at 23/29 cuts (hillside), 8/29 (desert); ORB + estimateAffinePartial2D on side bands: extra slide 1-20 px + zoom up to 2.5 % at the cuts (worst 5.50 s dy +24, 111.75 s dx -20 zoom +2.5 %). Frame 131 vs 132: framing slide AND tree shapes re-drawn AND faces change. Crossfade alone ghosts (as on 24 Nov) because frames are misaligned.
  - Seeds: Video Chain outputs seed + clip index to BOTH RandomNoise (pass 1 and pass 2). Pass 1 overlap noise comes from the FlipSigmas unsample (seed-independent); pass 2 (no chain) re-draws the overlap detail with a fresh seed per clip -> suspected source of the tree-shape change.
  - Kijai check 26 Nov: PR #17993 unchanged since our test (head 3322128). New fork branch `h3_ref_windows` (ba387e68d, model_base.py): a reference video with latent_t == target length is sliced per context window (IC upscale draft). TEST (Trent OK'd branch switch): pass 1 only chain `p1draft_hill_s2_30clip` (seed 20261107 = same pass 1 as final3_hill_s2) queued 06:45 -> then ONE pass 2 over the whole 3099-frame video with MiniMaxH3ContextWindows (+ regenerate 2K refiner LoRA / IC draft as ref video) on `h3_ref_windows`, so no pass-2 seam sits at a cut. Planned after: Join Clips alignment at the cut (utils/alignment.py estimate_affine + ease-back) and RAFT flow morph (models/optical_flow/raft_large_C_T_SKHT_V2).
  - PASS 1 CAUSES THE CUT JUMP: `p1draft_hill_s2_30clip` (pass 1 only, same seed as final3_hill_s2) has nearly the same per-cut shifts; frame 131 vs 132 already shows re-drawn trees + faces. Long pass 2 test `longp2_hill_s2_30clip` (ComfyUI on local branch h3-ref-windows-test = master + Kijai ba387e68d as UNCOMMITTED model_base.py edit; builder seqwin/make_longp2.py, decoder seqwin/decode_longp2.py; SaveLatent cannot save an AV NestedTensor -> save video part only; VAE decodes exactly from a start on a multiple of 5 latents, 17 frames per 5 latents) running 07:33.
  - Post-process prototype projects/h3_clip_refiner_chain/cutfix/cutfix.py on FINAL3 first 300 frames: align only (estimate_affine, bg mask, 24-frame ease) made the cut step WORSE (1.6->1.9, 1.3->1.8; edge NCC only 0.50->0.60); align + RAFT morph removed the step (0.0) but ghosted both people and slowed the background for ~4 frames. => the cut fault is re-drawn content, not a camera slide; join-side fixes cannot hide it. DROPPED.
  - ROOT-CAUSE FIX (node, uncommitted): Swap In Unsampled Context `keep_join_latents` (default 1 = old behaviour). It opened copied latents 1-10 to the sigma 0.8 unsample, so the cut (copied frame 30 = latents 7-11) showed re-drawn frames. keep_join_latents 5 keeps latents 7-11 (frames 22-38) locked. Test added, 15/15 pass. Screening run `p1lock5_hill_s2_30clip` (pass 1 only, low res) queued after the long pass 2 decode (cutfix/after_longp2.sh). Risk to watch: more decay (less unsampled context).
  - `longp2_hill_s2_30clip` RESULT (one 2-step pass 2 over all 3099 frames, context windows 141/39 pyramid, split conds, 2K refiner LoRA, ~30 min): mean cut step 1.21 (FINAL3 1.90, draft 1.69), cuts over 1.6x: 2/29 (22.50 s 1.6, 65.00 s 1.7) vs 23/29. Faces continuous at 5.50/14.00 s. Colour = FINAL3 (sat +17.4, wRB +2/-14), no jumps, top border clean, grain 0.64 (vs 0.70). 6-part decode joins at 0.9-1.1. Downloads/LONGPASS2_hillside_seed2_30clip.mp4, FINAL3_vs_LONGPASS2_hillside.mp4. NOTE: this used no full-length reference video, so Kijai's ba387e68d was not exercised (latent v2v context windows work on master).
  - `p1lock5_hill_s2_30clip` (pass 1, keep_join_latents 5, low res): mean cut step 1.23 (draft 1.69), cuts over 1.6x 4/29 (draft 19); per cut 1.2 1.5 1.0 1.6 1.3 1.1 0.8 1.0 1.0 1.0 ... Cut 1 (5.50 s) unchanged 1.2 (tree + head still move; cause unknown). sat +13.2 (draft +17.3), wRB end -23 (draft -13), grain min 0.77 (0.81), no jumps. Queued 08:37 `longp2lock5_hill_s2_30clip` = long pass 2 on this draft (cutfix/after_longp2lock5.sh decodes).
  - `longp2lock5_hill_s2_30clip` (lock5 draft + long pass 2): cut steps mean 0.97, max 1.5, 0/29 over 1.6 (cut 1 now 1.0) = seamless BUT a dark rounded gate border + rainbow right-edge flare grow from 16 s (corner/sky brightness 0.90 -> 0.76; no-lock runs stay 1.00) - it is in the lock5 pass 1 already (0.77). Exact continuation copies flaws = the old decay. keep_join_latents 5 REJECTED as is. Downloads/LOCK5_LONGPASS2_hillside_seed2_30clip.mp4. New measure: scratchpad corner.py (top corners vs top-centre sky).
  - NEXT queued 09:27: `p1cut39_hill_s2_30clip` = draft with Join Clips cut_frame 39 (default lock 1): the cut moves to the end of the overlap (frames 141+102k) where only copied latent 11 is locked, re-drawn frames 30-38 hidden, no exact-copy continuation.
  - `p1cut39_hill_s2_30clip` (draft + Join Clips cut_frame 39, cuts at 141+102k): mean cut step 1.66, 13/29 over 1.6 (draft 1.69/19) -> no real gain; the locked latent 11 decodes in one 17-frame group with re-drawn 7-10. Corners clean. Queued 09:55 `longp2s8_hill_s2_30clip` = long pass 2 on the draft with sigmas 0.8, 0.55, 0 (was 0.7, 0.494, 0).
  - `longp2s8_hill_s2_30clip` = NEW BEST: long pass 2 on the no-lock draft with sigmas 0.8, 0.55, 0. Cut steps mean 1.10, max 1.5, 0/29 over 1.6; sat +16.7, wRB +3/-12, corners 1.00, top border clean, grain 0.64, no jumps. Faint blue/orange right-edge mark near 2:00. Downloads/LONGPASS2_sigma08_hillside_seed2_30clip.mp4 + FINAL3_vs_LONGPASS2_sigma08_hillside.mp4. RECIPE: chain pass 1 only (final3 node code, keep_join_latents 1) -> seqwin/make_longp2.py (edit sigmas to 0.8, 0.55, 0) -> seqwin/decode_longp2.py. Needs no Kijai branch.
  - 10:40 ComfyUI back on clean master 0263e4880 (Kijai's ba387e68d edit removed; saved as projects/h3_clip_refiner_chain/kijai_ba387e68d_model_base.patch), restarted (log comfy_master_restart2.log). Local branch h3-ref-windows-test = master (no commits) kept. TrentNodes uncommitted: keep_join_latents input (default 1, inert) + edge fixes from before.
  - RIGHT-EDGE FAULT in longp2s8 near 2:00 = a ~15 px band of BOOSTED SATURATION (bluer sky, more orange ground) + white creases. New measure scratchpad edgechroma.py (chroma of outer 0.8 % minus 2-4 % in, every 4 s): grows to +25..+34 in p1draft / final3 / longp2s8 and in noka_pedge_s2 (tint-profile fix only); flat in final_hill_s2 (4-side refill, but streak), noka_redge_s2 (per-column, crinkles), hill_border (seed 1). The tint-profile fix shifts the mean, cannot undo a saturation boost.
  - Per-frame post-process cutfix/edgeclean.py (scale outer 48 px colour strength to the band inside, 33-row smoothing, fade-in weight): edge boost -3..0 for the whole video, no added flicker (edge-band step 2.48 vs 2.59). White creases remain (texture). Downloads/LONGPASS2_sigma08_edgeclean_hillside_seed2_30clip.mp4.
  - NODE EDIT queued (cutfix/apply_edgesat.py, applied by cutfix/esat_chain.sh after the desert pass 1): _clean_edges also matches the right band's colour strength (65-row smoothing) on each keystone refresh + test. Then `p1esat_hill_s2_30clip` -> `longp2s8_esat_hill_s2_30clip`. Desert with the new method: cutfix/desert_chain.sh (`p1draft_desert_30clip` -> `longp2s8_desert_30clip`). Fallback for edge texture: 2.5 % safe-area trim.
  - TRENT 26 Nov ~11:35: long pass 2 = best result so far, keep Kijai's context windows; BUT the lip sync gets ruined by the upscale pass (roycho saw the same: "the talking may have been affected - going to try to pin the audio"; "Masking audio doesn't use tokens so it can let you keep them for tiles"). Side-edge build-up is lower priority (may be prompt). CAUSE: make_longp2.py fed an EMPTY audio latent into the AV latent, so pass 2 refined the mouths against silence/noise; the pass-1 sound was only muxed back at the end. FIX (make_longp2.py): VAEEncodeAudio of the draft's sound (H3 audio VAE) -> SetLatentNoiseMask with SolidMask 0 -> LTXVConcatAVLatent into the upscaled AV latent (fits length, builds NestedTensor (video 1, audio 0) mask -> audio_denoise_mask, sliced per window by model_base). Builder default sigmas now 0.8, 0.55, 0; optional clip limit. decode_longp2.py reads the latent length from the file, adds -shortest. Smoke test `apin_smoke_hill` (3 clips) queued 11:40; full hillside run with audio pin + node edge fix comes from cutfix/esat_chain.sh (it calls the updated builder).
  - `longp2s8_desert_30clip` (desert, pass 1 draft + long pass 2 sigma 0.8, NO audio pin): cut steps mean 1.10, 4/29 over 1.6 (final3 desert 1.44 / 8); sat +2.5/-6.7; white R-B -57 (same slow cooling as all desert runs); right edge clean; top-border marks still 3.9x at the end (pass 1 fault). No jumps. Downloads/LONGPASS2_sigma08_desert_30clip_noaudiopin.mp4.
  - `apin_smoke_hill` (3 clips, audio pin): graph runs, 345 frames; mouths follow the draft a little more closely; needs ear check. Downloads/LIPSYNC_draft_vs_nopin_vs_audiopin_14s.mp4, AUDIOPIN_smoke_hillside_3clips.mp4.
  - `longp2s8_esat_hill_s2_30clip` = NEW BEST (26 Nov 12:59): pass 1 `p1esat_hill_s2_30clip` with the node edge-saturation match (tests 16/16) + long pass 2 sigma 0.8 WITH audio pin. 3097 frames. Right-edge chroma boost +0..+2 all run (previous best grew to +34); cut steps mean 1.09, 0/29 over 1.6; corners 0.98-1.03; top border normal. Lip sync at 96-110 s: pinned pass 2 keeps the draft poses; one frame opens the mouth wider than the draft -> needs Trent's ear. NOTE: the edge fix changes later pass 1 clips (different poses after ~1 min vs p1draft). Downloads/LONGPASS2_sigma08_audiopin_edgefix_hillside_seed2_30clip.mp4, SBS_nopin_vs_audiopin_edgefix_hillside_30clip.mp4, LIPSYNC_late_96s_2x2_draft_vs_pass2_nopin_and_audiopin.mp4. Page v54.
  - Queued 13:01 (cutfix/apin_desert.sh): `longp2s8_apin_desert_30clip` = desert long pass 2 with the audio pin on `p1draft_desert_30clip` (old node code, no edge-sat match), then decode.
  - `longp2s8_apin_desert_30clip` (desert, same draft as longp2s8_desert, audio pin): picture measures identical (cuts 1.10, 4/29, top marks 4.0 at end). NEW LIP MEASURE scratchpad lipsync.py: core comfy_extras MediaPipe face landmarker (weights Comfy-Org/mediapipe detection/mediapipe_face_fp32.safetensors downloaded to models/detection 26 Nov; standalone use needs torch.set_grad_enabled(False) and calling models['short'] directly, the patcher needs a running ComfyUI) -> per-frame jawOpen, 24-frame high-pass, correlation vs draft and vs speech RMS. Desert: r(draft) no pin 0.62 -> pin 0.72; r(speech) draft 0.27, no pin 0.21, pin 0.25. Hillside (two turning faces, weak measure, draft r(speech) 0.05-0.10): r(draft) 0.17 -> 0.23. Frame offset draft vs pass 2 = 0 (checked). => pin helps, sigma 0.8 still re-draws mouths/poses. Queued 13:55 cutfix/apin7_desert.sh: `longp2s7_apin_desert_30clip` (sigmas 0.7, 0.494, 0).
  - `longp2s7_apin_desert_30clip` (sigmas 0.7, 0.494, 0 + audio pin): lips r(draft) 0.77, r(speech) 0.26 (draft 0.27); cuts mean 1.14, 4/29 over 1.6 (s0.8: 1.10/4); colour/corners/edge unchanged; top marks 4.0 at end (pass 1). Best lip/cut trade so far. Downloads/LONGPASS2_sigma07_audiopin_desert_30clip.mp4, LIPSYNC_desert_40s_4way_sigma08_vs_sigma07.mp4. Queued 14:35 cutfix/apin7_hill.sh: `longp2s7_esat_hill_s2_30clip`.
  - `longp2s7_esat_hill_s2_30clip` (hillside best draft, sigma 0.7 + pin): lips r(draft) 0.36 (s0.8 0.23), r(speech) 0.09 (draft 0.10); cuts mean 1.21, 2/29 at 1.6 (22.50 s, 94.75 s) + 8 at 1.4-1.5 (s0.8: 1.09, 0); edge +1, corners/top clean. Hillside cuts are more sigma-sensitive than desert. Downloads/LONGPASS2_sigma07_audiopin_edgefix_hillside_seed2_30clip.mp4, SBS_hillside_sigma08_vs_sigma07_audiopin.mp4. Queued 15:20 cutfix/apin75_hill.sh: `longp2s75_esat_hill_s2_30clip` (0.75, 0.52, 0).
  - `longp2s75_esat_hill_s2_30clip` (sigma 0.75, 0.52, 0 + pin) = RECOMMENDED: cuts mean 1.14, 0/29 at 1.6 (max 1.5 at 18.25/22.50/77.75 s); lips r(speech) 0.09 (= s0.7, draft 0.10, s0.8 0.06), r(draft) 0.29; edge +0..+3, corners/top clean. Downloads/LONGPASS2_sigma075_audiopin_edgefix_hillside_seed2_30clip.mp4, SBS_hillside_sigma08_vs_sigma075_audiopin.mp4. Page v58 (removed noka_plate/roll3/unsE_20clip previews for size). Queued 16:05 cutfix/apin75_desert.sh: `longp2s75_apin_desert_30clip`.
  - `longp2s75_apin_desert_30clip` (sigma 0.75 + pin): lips r(draft) 0.76, r(speech) 0.25 (s0.7 0.77/0.26, s0.8 0.72/0.25); cuts 1.12, 4/29 (same pass-1 cuts in all desert runs). sigma 0.75 confirmed on both scenes. Downloads/LONGPASS2_sigma075_audiopin_desert_30clip.mp4.
  - WORKFLOWS (Trent: "It matches to me"): user/default/workflows/Pika-H3/'Pika H3 Long Video - Both Passes (Trent).json' (shared loaders/prompts/picture in a left column; STEP 1 / STEP 2 outer groups; rgthree Fast Groups Bypasser matchTitle '^STEP \d' always one; Step 2 bypassed by default) + separate Step 1 / Step 2 files; builder projects/h3_clip_refiner_chain/build_long_video_workflows.py. New TrentNodes nodes Window Prompts (H3WindowPrompts) + Decode Long Video (H3DecodeLongVideo); all node changes pushed 6ecea28 (346aa30 = these two + edge fixes). Step 2 run unchanged (`long_video_pass2_wftest`): mean diff 0.96/255 vs longp2s75_esat_hill (encoder noise), 45.5 min sampling + decode in one queue, no OOM.
  - NerdNotes issue #7 (TrentHunter82) posted with the method + page link, CC BY-SA requested. (#6 = accidental post from trenthunter-luma, closed as pointer.)
  - Re-Time (Alex240z ComfyUI-H3-ReTime + H3-Re-Time-v1 LoRA) installed; ComfyUI restarted 17:34 (log comfy_retime_restart.log). Test `retime_hill_17s` (first 408 frames of longp2s75_esat_hill, builder seqwin/make_retime.py) queued 17:35.
  - `retime_hill_17s` (Re-Time, first 408 frames of longp2s75_esat_hill; commit 4, ctx 2+2, lcm Pika sigmas from denoise 0.6, LoRA 1.0, frozen audio): 28 min for 17 s (~3.5 h for full video); sharpness 3.06 -> 2.93 (stabilizer 2.52), flicker same, joins same, output lags 1-2 frames. Not useful after our long pass 2 on slow-motion scenes. Downloads/RETIME_test_hillside_17s_source_vs_raw_vs_stab.mp4.
  - 26 Nov ~18:05: ComfyUI master updated 0263e4880 -> 7c78b5641 (63 commits incl. #17884 context-window accumulators on the intermediate device), comfy-kitchen 0.2.42; only ComfyUI-owned pip packages installed (not -r requirements). NEXT (Trent): speed + native 1344x768 pass 1, 8-10 clips, longer clips; builders projects/h3_clip_refiner_chain/make_native.py and seqwin/make_longp2.py (now takes clip length, default sigmas 0.75).
  - SPEED SERIES (Trent 26 Nov 18:00: faster, native res, 8-10 clips, longer clips). Script cutfix/native_run.sh <tag> <w> <h> <frames> <clips> [pass-2 API edit] (times per stage in cutfix/<tag>.times). Test 1 `lp2nat_hill_8clip` (1344x768 pass 1, 141-frame clips, 8 clips): pass1 929 s, pass2 691 s, decode 110 s; sharpness 3.26 (960 start 3.06); joins 0.9-1.4. Downloads/NATIVE1344_longpass2_hillside_8clip.mp4. Queued: test 2 d960_hill_8clip (960x544 same), test 3 natsol_hill_8clip (native + sol-attn tau 1.3 start 0.2 both passes; make_native.py SPARSE=tau,start).
  - Test 2 `lp2d960_hill_8clip` (960x544 pass 1, same 8 clips): pass1 418 s, pass2 661 s, decode 110 s (19.8 min vs native 28.8 min); final sharpness 3.07 vs native 3.26; draft sharpness at 1920 1.29 vs 1.64; joins similar. Native = +45 % time for +6 % final detail. Downloads/SBS_8clip_pass1_960_vs_native1344.mp4 + _fullres_crop.mp4. Test 3 natsol queued 18:55.
  - BUG FOUND 26 Nov ~19:35: tests 1-3 (lp2nat/lp2d960/lp2natsol_hill_8clip) built the long pass 2 from ALL 30 prompts in the box for an 8-clip (855-frame) draft: R2V/EmptyAV length 3099 (pinned audio padded with generated audio past 35 s -> lips invalid) and 30 conds over 8 windows. comfy/context_windows.py split_conds_to_windows picks region = window centre ratio x len(conds), so windows got prompts ~1,5,9..28. Picture timings still valid; quality/lips not. FIX: make_longp2.py takes the clip count from the draft's H3VideoChain widget (0 = that); Window Prompts got a `clips` input (0 = all prompts; error if clips > prompts; test added, 18 pass, UNCOMMITTED); Trent's cleaned workflow (workflows root, backup Pika-H3/'... backup 1751.json') got one shared PrimitiveInt (id 420, 30) wired to Video Chain clips + Window Prompts clips, with a Label. Re-runs queued (cutfix/pass2_redo.sh): lp2d960b, lp2natb, lp2natsolb (sol pass 2), lp2natsolp1b (dense pass 2 on sol draft), then test 5 nat4s (native + sol + 4-step ref2v turbo LoRA, sigmas 1.0,0.973,0.9231,0.8,0; unsample E keeps its own Pika schedule via make_native.py P1SIGMAS).
  - pi-H3 (Kijai LoRA versions, euler 2 steps 0.99377, 0.86534, 0 / 4 steps 0.99654, 0.96445, 0.89930, 0.69565, 0) is FL2VA only and has no 0.8 hand-over point for the chain's SplitSigmas/unsample E -> not a drop-in for the Ref2VA chain.
  - CORRECTED SPEED RESULTS (26 Nov 20:25, hillside, 8 clips x 141 frames = 855 frames / 35.6 s, measure scratchpad m8.py: joins = background step at frame 132+102k / local median; sharpness = Laplacian at 960 wide; lips = lipsync.py r(draft)). Reference approved longp2s75_esat_hill_s2_30clip: joins 1.11x mean / 1.48x max, sharp 3.29, lips 0.29.
    | run | pass 1 | pass 2 | decode | total | joins mean/max | sharp | lips |
    | `lp2d960b` 960x544, 8 steps | 418 s | 601 s | 110 s | 18.8 min | 1.13 / 1.52 | 3.20 | 0.26 |
    | `lp2natb` 1344x768, 8 steps | 929 s | 630 s | 110 s | 27.8 min | 1.10 / 1.37 | 3.58 | 0.22 |
    | `lp2natsolp1b` 1344 + sol pass 1 | 721 s | 630 s | 110 s | 24.4 min | 1.12 / 1.51 | 3.39 | 0.23 |
    | `lp2natsolb` 1344 + sol both | 721 s | 390 s | 110 s | 20.4 min | 1.14 / 1.49 | 3.27 | 0.07 |
    | `lp2nat4s` 1344 + 4-step turbo + sol pass 1 | 599 s | 631 s | 110 s | 22.3 min | 1.08 / 1.24 | 3.49 | 0.25 |
    sol-attn on pass 2 loses the mouths (0.07): never on pass 2. NEW FASTEST GOOD RECIPE = `nat4s`: pass 1 1344x768, LoRA minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16, ManualSigmas 1.0, 0.973, 0.9231, 0.8, 0.0 (0.8 at index 3), BlockSparseAttention sol-attn tau 1.3 start 0.2 on the pass-1 model, unsample E keeps its own Pika ManualSigmas (make_native.py P1SIGMAS adds node 901); pass 2 unchanged (dense, Pika LoRA, 0.75/0.52/0). Colour drift first vs last 100 frames within 3 units in every run (same as drafts). Downloads: 'SBS speed 960 vs native 4-step (8 clips).mp4', 'SBS speed native 8-step vs native 4-step (8 clips).mp4', full-size pika_chain_ref2va_lp2*_hill_8clip_00001-audio.mp4. Old Downloads NATIVE1344_longpass2_hillside_8clip.mp4 and SBS_8clip_* are from the buggy pass 2 (ignore). Page v63.
  - Queued 20:28 (cutfix/long243.log): `nat4s243_hill_8clip` = nat4s recipe with 243-frame clips, 8 clips (1671 frames, 69.6 s), pass-2 windows 243 / overlap 39. Prompts were written for 141-frame clips.
  - `lp2nat4s243_hill_8clip` (nat4s recipe, 243-frame clips, 8 clips, 1667 frames / 69.6 s): pass1 1079 s, pass2 1546 s, decode 229 s = 47.6 min (41 s work per video s vs 38 s at 141 frames -> NO speed gain). Pass 1 made a HARD CAMERA CUT mid clip 4 (frame 976, 40.7 s, new shot with big tree; in the draft too). Joins (at 234+204k, m8.py C0/CS env) 1.33x mean / 1.84x max (141-frame: 1.08/1.24); sharp 3.94; lips 0.25; colour flat. VERDICT: keep 141-frame clips. Downloads/'SBS long clips 243 frames draft vs final (8 clips).mp4'. Page v64.
  - 30-CLIP CHECK OF nat4s (27 Nov 08:20): first try died 26 Nov 21:57 at the start of pass 2 (ComfyUI down, WSL restarted later, likely RAM: 3099 x 1344x768 float32 images ~38 GB + copies). Fix: seqwin/encode_longp2.py encodes the draft in parts through the API (encoder = 5 frames -> 2 latents, then 17 -> 5; parts start on frame 17k, 1 warm-up group dropped; IDENTICAL to one encode, diff 0.0000) -> input/<draft>_draft.latent + .wav; make_longp2.py ENCODED=1 uses LoadLatent + VHS_LoadAudio; cutfix/pass2_encoded.sh runs it all. `lp2nat4s_hill_30clip`: pass1 2103 s, encode 328 s, pass2 2102 s, decode 497 s = 84 min / 129 s. Joins 1.09x mean, 1.53 max, 0 over 1.6 (approved 1.14/1.50/0); BUT THE SKY DECAYS from ~frame 2000 (clip 19): darker, grain + horizontal streaks, worse to the end; in the DRAFT too (pass 1 fault). Sharpness 3.66 is partly that noise. Draft lips r(speech) 0.02 (approved draft 0.10). VERDICT: nat4s FAILS at 30 clips; approved recipe stays best for 30; nat4s only for short videos. Measure scripts now durable in projects/h3_clip_refiner_chain/measure/ (measure_long.py, lipsync.py; scratchpad was wiped by the WSL restart). Downloads/'SBS 30 clips approved vs 4-step native (sky decay).mp4'. Page v65.
  - spark-attn: Kijai 26 Nov 22:32 "vastly superior to sol ... works so much better when used on all steps"; keep 20 % still good, 3 % lowest viable; start late keeps composition. Community wheel (LacklusterOpsec pr367-spark-attn) is win_amd64 only -> built our own Linux wheel: /home/trent/build (kvenv with pip nvidia-cuda-nvcc 13.0.88, ALL nvidia-* pinned 13.0 or ptxas fails on PTX 9.5; COMFY_CUDA_ARCHS=120f) -> /home/trent/build/wheels/comfy_kitchen-0.2.42-cp312-abi3-linux_x86_64.whl from kijai:sol-reblock 0318b20. Official fallback wheel in /home/trent/build/kitchen_official. ComfyUI PR #17988 diff in /home/trent/build/pr17988.diff (applies cleanly).
  - SPARK-ATTN RESULT (27 Nov 08:45, own Linux build of comfy-kitchen PR #367 + ComfyUI PR #17988 applied as an UNCOMMITTED local diff to comfy_extras/nodes_sparse_attention.py): one 960x544 clip of the approved pass 1: dense 4.3 s/step (59 s), sol-attn tau 1.3 3.1 s/step (55 s), spark-attn keep 20 % 13 s/step (139 s) = 3x SLOWER than dense. H3 goes through the "sparse producer path" (sol_attn_chunked, 23569 tokens); the bare kernel is fast (21k tokens: dense 29.7 ms, sol 6.9, spark 10.1), so the slow part is spark's chunked producer path in this build. 30-clip spark run stopped after 4 clips. Worth a tester report to Kijai (Linux, sm_120f, CUDA 13.0 build). To undo: pip install --force-reinstall --no-deps /home/trent/build/kitchen_official/*.whl and git checkout comfy_extras/nodes_sparse_attention.py.
  - Kandinsky SR (PedroMarinhoDev/ComfyUI-KandinskySR a5ab693, GPL-3, no pip deps) installed 27 Nov + video models (bf16 2-step DiT, KVAE, x2 + x4 upscalers, ~11 GB) in models/*/kandinsky-sr. Test: x2 (stitch latent) on the approved 30-clip draft p1esat_hill_s2_30clip as a pass-2 replacement (cutfix/ksr_run.sh).
  - `ksr2x_esat_hill_30clip` (Kandinsky SR x2, stitch latent, on draft p1esat_hill_s2_30clip, cutfix/ksr_run.sh): 1763 s (29.4 min) for 3099 frames, peak 16.6 GB. Joins 1.25x mean / 2.15x max / 1 over 1.6 (draft 1.56/2.05/15; H3 pass 2 1.14/1.50/0) -> keeps the draft's join jumps (frame 1152 = 47.5 s). Lips r(draft) 0.40 (H3 pass 2 0.29). Look: glossy smooth skin, crisp hair, no freckles/film grain. Not a pass-2 replacement alone. Downloads/KANDINSKY_SR_x2_hillside_draft_30clip.mp4 + 'GRID best and newest 30-clip runs.mp4' (run_log/grid.sh). Page v66.
  - NEW TEST SCENE = desert (Trent 27 Nov). make_native.py SCENE=desert copies nodes 27/49/64 from the desert_30clip workflow. Baseline `base_desert_30clip` (approved recipe, current node code) queued via cutfix/desert_base.sh.
  - spark keep curve (one 960 clip): dense 59 s, sol 55 s; spark 95 % 200 s, 50 % 166 s, 20 % 139 s, 3 % 114 s, 0.5 % 102 s -> ~45 s fixed overhead per clip in our build (regroup on the producer path?). Report to Kijai pending Trent's OK.

- 27 Nov 10:39 lp2base_desert_30clip (new desert baseline = approved recipe, current code, desert scene/prompts/seed 20261107): 72.5 min (pass 1 1471 s, pass 2 2403 s, decode 473 s). Joins 1.17x mean / 2.00x max / 4 over 1.6x (old desert best longp2s7_apin 1.14/1.92/4; draft p1base 1.30/2.13/6). Lips r(draft) 0.74 (old 0.59), r(speech) 0.24. Colour stable. FAILS on costume change: the reference jacket is silver; early clips draw it dark grey, it turns silver near clip 20, and the bullet belt goes away at the end (old best stayed dark grey but zoomed in and grew a dune). Change is in pass 1. Next: hold the costume in pass 1 from clip 1. Downloads: SBS desert 30 clips old best vs new baseline.mp4. Page v68.

- 27 Nov: CAUSE of desert drift = FRAMING WALK, not costume. New measure measure/framing.py (MediaPipe face box per clip): desert approved draft face centre 34%->54% of height (+14.2), size +4.3; hill approved +3.5. Pass 2 copies the draft exactly. The approved workflow uses refresh_keystone_every 6 (widgets_values; widgets_values_named said 3, stale). kr6 rerun = bit-identical to p1base (chain deterministic).
- 27 Nov 12:30 lp2kr0_desert_30clip = approved recipe with refresh_keystone_every 0 (fixed clip-1 keystone): 74.1 min. Framing drift +2.2/+0.4. Joins 1.14x/1.98x/3 over 1.6x (rolling 1.17/2.00/4); worst joins checked by eye = small head moves, NO snap back. Lips r(draft) 0.71. Colour stable. REJECTED (see correction below). Make with KEYREFRESH=0 (make_native.py). Hill check kr0_hill_30clip running. Downloads: SBS desert 30 clips rolling vs fixed keystone.mp4.

- 27 Nov 13:48 lp2kr0_hill_30clip (fixed keystone on hill): 74.8 min. Joins 1.11x/1.58x/0 over 1.6x (approved 1.14/1.50/0). Framing drift -0.1/-2.0 (approved +4.1/-4.1). Lips r(draft) 0.27 (0.29). Sharp 3.20 (3.29). No sky decay. REJECTED by Trent (see correction below). Downloads: SBS hillside 30 clips rolling vs fixed keystone.mp4.

- 27 Nov 15:12 lp2kr0s777_desert_30clip (seed check, SEED=777 in make_native.py): 75.9 min. Joins 1.07x/1.72x/4 over 1.6x (all in clips 2-6, by eye small head moves; clips 7-30 all <1.4x). Framing +2.5/+0.3. Lips r(draft) 0.67. Fixed keystone holds across 2 seeds and 2 scenes. Downloads: SBS desert 30 clips fixed keystone two seeds.mp4.

- 27 Nov CORRECTION (Trent): the fixed keystone (refresh_keystone_every 0) runs lp2kr0_desert/hill/s777 are REJECTED. The rolling keystone (every 6) is better and stays the approved recipe. The fixed keystone was already ruled out in the 20-clip runs (snap back to the keystone inside clip 16/17); my join measure only checks cut frames and I did not run measure_jumps.py. Fixed-keystone workflow copies deleted.

27 Nov evening, three-pass tests (desert, 5 clips, rolling keystone 6; script cutfix/p2n_ksr.sh, cutfix/p1n_ksr.sh; make_longp2.py P2SIZE option):
- p2n_desert_5clip: p1 960x544 -> long p2 1344x768 -> Kandinsky SR x2 2688x1536. 309+180+70+912 s.
- p1n_desert_5clip: p1 1344x768 -> long p2 1920x1088 -> Kandinsky SR x2 3840x2176. 723+511+127+1963 s.
Both in Downloads with side-by-sides; waiting for Trent review. Note: do not wait with pgrep -f on a script name (it matches the waiter shells).

28 Nov, Kandinsky 4K speed (on p1n_desert_5clip pass-2 video; cutfix/ksr_ab.py): profile = NABLA attention 40%, other DiT 20%, KVAE canvas decode 35%; Triton launch tuning only 4%. A window_frames 281: 1594 s (was 1955), PSNR 43.3. B + NABLA P 0.6: 1416 s, PSNR 42.3. Crops look the same; waiting for Trent review.

28 Nov, Trent's 30-clip cyber alley 3-pass run: workflow matches the good tests (only Kandinsky nabla_P 0.6 / window 281 vs 0.8 / 361).
Trent saw 3-5 background changes (v1 prompts gave each clip new surroundings), lip sync good on clip 1 then off, audio degrading.
Pass-1 audio measured per clip: from clip 6 a flat -11 dB bed, spectral flatness 0.000 on clips 26/28 (tone) = NerdNotes test 18
speech degradation from the held audio (our lengths are on the audio grid: 141 = 235 steps, 39 = 65 steps).

29 Nov, audio hold A/B (pass 1 only, 10 clips, 1344x768, Trent's character picture, seed 20261108, prompts/cyber_alley_run_30_v2.txt =
one alley sentence word for word + medium shot waist up; make_audio_ab.py, cutfix/audio_ab.sh, measure/audio_ab.py):
- New Continue From Last Clip option `hold_audio` (default on = old behaviour; off = no audio copied, audio mask all 1). Uncommitted.
- holdA (held): clips 8 and 10 collapse to a tone (flatness 0.000, treble 0.0%), clip 8 join -33 dB. 1384 s.
- holdB (fresh): no collapse, flatness 0.019-0.160, treble 1.0-10.3% on all clips; join steps -17.5..+3.3 dB (speech vs ambient clips). 1322 s.
- v2 prompts: one alley in all 10 clips in both runs, biggest frame step 2.5x median (v1 30-clip run: 4.2x scene cut).
Downloads: "Audio AB - holdA (held).mp4", "Audio AB - holdB (fresh).mp4". Waiting for Trent to listen (voice match across clips, lip sync).
- Trent by ear: A repeats speech once, B cuts lines off. Whisper: A clip 5 line ran into the overlap and clip 6 said "The fixed one
  drifted" three times; B lost the start of clip 9's line (said before frame 30, which Join Clips cuts) and split clip 7's line at a join.
  Cause in both: a line that crosses a join. Only frames 30-132 of a later clip reach the video (4.25 s).
- holdC (fresh audio, prompts/cyber_alley_run_30_v3.txt: 5-7 word lines, "jogs for a moment, then says ..., then jogs on in silence"):
  every line whole inside its clip, ending 2.8-3.5 s into the 4.25 s window, no repeats; flatness 0.031-0.104, no tone. 1291 s.
  (Whisper hears "Thanks for watching!" on rain-only clips: a known Whisper invention, transcribe per clip.)
- Committed + pushed TrentNodes 7fca6c3 (Encode Long Video + hold_audio). 3-pass workflow now: hold_audio off, v3 prompts, Trent's
  picture, 30 clips, Kandinsky nabla_P 0.8 / window 361. Browser check (headless Chromium on the real front end, scratchpad pw/run.js):
  Step 1 2 clips (page requeue works) -> Step 2 pass 2 1920x1088 -> Kandinsky 3840x2176, 242 frames + audio, all jobs success.
- holdC through Step 2 + Kandinsky (29 Nov 15:29-16:37, real front end, headless Chromium, scratchpad pw/step2.js = run.js Step 2 part only, video_path = output/h3_chain/pika_chain_ref2va_p1holdC_00001-audio.mp4): pass 2 1920x1088 1058 frames done 15:48 (~19 min incl. model loads), Kandinsky SR x2 0.8/361 -> 3840x2176 1058 frames done 16:37 (~49 min), audio kept (Step 1 sound). No execution errors. Downloads/'holdC v3 - pass 2 1920x1088.mp4' + 'holdC v3 - 4K 3840x2176.mp4'. Needs Trent's eye and ear. Same day: Prompt Deck Cowboy node (555122a) replaced node 49 of the 3-pass workflow.

### 2026-11-29 19:09-19:55 - Campfire remake (one camera move, 9 clips, 2.33:1)
- For a friend's old clip (Downloads/rebuild-this-sequence-campfire-shot_v1.mp4). Builder + prompts + score mix in ~/ComfyUI/projects/campfire_remake;
  workflow workflows/Pika-H3/"Campfire Remake - 2 Passes (Trent).json" (also in Downloads).
- Against the 3-pass flow: keystone OFF, Clip Refiner removed (both pull a travelling camera back to clip 1), hold_audio off,
  MiniMaxH3AddGuide frame 0 = start frame (clip 1 frame 0 = start frame at 34.3 dB; Pin First Frame replaces the guide on later clips),
  <Picture 2> into ref_image_1 only from clip 7 (ComfyMathExpression "a - b + 1 >= 7" -> ComfySwitchNode, on_false empty),
  Window Prompts got optional ref_image_2 + ref_image_2_from_clip (TrentNodes, uncommitted). Step 1 1568x672, Step 2 2240x960, no Kandinsky.
- Result: Step 1 25 min (~2.8 min/clip), Step 2 21 min. Men appear exactly from clip 7; no early leak. Score mixed after Step 2
  (mix_score.sh: score 1.0 + H3 ambience 0.45; do not use -shortest with -c:v copy, it cut 6 frames).

### 2026-11-30 14:44-15:23 - Campfire remake generated BACKWARD (men -> aerial), then reversed
- projects/campfire_remake/{make_prompts_reverse.py, build_campfire_reverse_workflow.py}; workflow Pika-H3/"Campfire Remake REVERSE - 2 Passes (Trent).json".
- Clip 1 Add Guide frame 0 = men frame; clip 9 second Add Guide frame -1 = aerial start frame, switched in by "a - b + 1 == 9";
  <Picture 2> clips 1-4 (Window Prompts new ref_image_2_to_clip, uncommitted). Prompts: only pull out / pedestal up; horses stand, smoke near-still, no birds, pistol lowered.
- Result: motion and continuity good, men exact. FAULT: exposure drifts darker away from the men frame (meadow luma ~85 vs 120 forward/old,
  dip to ~40 at final 3-5 s during the rise over the treetops); already in Step 1. Final frame 0 vs start frame 25.3 dB (end guide weaker than a start guide).

### 2026-11-30 15:41-16:33 - Campfire REVERSE v2 (constant-speed prompts, no end guide)
- make_prompts_reverse_v2.py + build_campfire_reverse_v2.py. One identical constant-speed sentence in every moving clip, every clip ends
  "with the camera still moving" (v1 "holds to the end" slowed the camera before each join), no First/Then camera beats, one straight path
  (low backward over the grass, steady climb from clip 6 over the forest edge), no clip 9 end guide (it caused a 3.4 lurch).
- Optical flow, final order: sec-to-sec speed change mean 0.22 -> 0.05, max 1.79 -> 0.31, peak 3.4 -> 0.8. Smooth single move.
- Aerial part still darker (luma ~55-68); Trent accepted it (big scene change). Final: Downloads/"Campfire remake REVERSED v2 - 2240x960 with score.mp4".

### 30 Nov 2026: Pika H3 Flex Turbo 8-step HD LoRA, pass 1 A/B (3 clips, cyber alley)
- New LoRA: Pika-Labs/Pika-H3-Flex-Turbo-LoRA `pika_h3_flex_turbo_8step_hd_ref2va` (+ fl2va), in models/loras. It is an exact
  rank-concat of Pika Flex at 0.6 + lightx2v ref2v 8-step turbo, so it needs a base WITHOUT turbo (not the fused turbo8 mystic base).
- Builder projects/pika_hd8_ab/build_ab.py, runner scratchpad pw/abrun.js. Same prompts, picture, chain seed, noise seed 731335441666381 increment.
  A = current pass 1 (fused turbo8 mystic07 base + Pika 6-step, 6 sigmas, split 3 at 0.8). B = minimax_h3_ref2va_pruned_int8_convrot +
  HD LoRA 1.0, 8 sigmas shift 12 simple (1, .988, .973, .952, .923, .878, .8, .632, 0), split 6 / unsample split 2 (hand-over still 0.8).
- Time per clip A ~106 s, B ~118 s (+11 %). No "lora key not loaded".
- B keeps the costume: all gloss black like the reference. A grows a white chest/helmet pattern from clip 1-2 (costume drift).
  B: night look with neon, darker (luma 54 vs 57), less saturated (82-86 vs 87-90), steadier motion (speed jumps mean 0.62 vs 1.04,
  join 2 flow jump 0.41 vs 2.02), sharpness 48/54/44 vs 66/47/42 (A clip 1 sharper, A falls off more).
- Videos: Downloads/"Pika AB - A over B (A audio).mp4", "Pika AB - A current 6-step (3 clips).mp4", "Pika AB - B 8-step HD (3 clips).mp4".
- Note: B changes two things (LoRA AND no Mystic merge). Self-Refining Sampler+: its uncertainty mask is skipped for NestedTensor
  latents (H3 AV), so uncertainty_threshold does nothing on H3 video; every refine substep re-noises the audio too.
- 30 Nov - 1 Dec follow-ups (same 3 clips, seeds, 8 sigmas shift 12, split 6 / unsample split 2; Trent's eye decides):
  - C `ab_mystic8` = Mystic merge + Pika Flex 0.6 (the HD file's first rank half is exactly Pika Flex x0.6000, rest = ref2v turbo).
  - D `ab_swap8` = Mystic merge + full HD LoRA 1.0 (turbo twice). Trent: D clearly better than C.
  - The merge (MATLOWAI fused turbo int8 convrot, recipe by patientx) = pruned FL2VA + rank-1024 SVD of the (ref2va - fl2va) delta
    (xmarre r1024 base) + lightx2v FL2VA 8-step v1.0 RANK-24 RESIZE (Kijai) at 1.0 + Mystic v2.0 (Civitai 2856467) at 0.7, one INT8
    ConvRot pass. Verified in the weights (dequant + Hadamard un-rotate, merge minus fl2va pruned): fit to rank-24 turbo 0.97-1.01,
    fit to (full - rank24) -0.04 on blocks.5 out_proj (the layer where they differ by 20 %) = rank-24, not full.
  - E `ab_refturbo8` = Mystic merge + Kijai `minimax_h3_fl2v_lightx2v_turbo_8step_v1.0_resized_avg_rank_24_bf16` at -1.0 (cancels
    the merged turbo; downloaded 1 Dec) + `minimax_h3_ref2v_turbo_8step_v1.1_768p` 1.0 + Pika Flex 0.6. Model chain: UNET 1 ->
    attention backend 2 -> 900 -> 901 -> Pika 3. Trent: E BETTER THAN D = NEW PASS 1 FAVOURITE. Flashes 5 (D 11), join 2 flash gone.
  - F `ab_refturbo8pika1` = E with Pika 1.0: flashes 5, join 1 x11. Not judged yet against E.
  - G `ab_refturbo8nopika` = E without Pika: Trent: much worse, the background fully changed. Pika is needed.
  - Join 1 flash (+1 frame) is in every run = the chain cut, not the model; the long pass 2 removed it before. Not yet run on E.
  - Downloads: "Pika AB - C ... / D ... / E ... / F ... / G ..." singles + stacks "B over C", "C over D", "D over E", "E over F", "E over G".
  - Trent (1 Dec): F (Pika 1.0) = BEST so far. F Step 2 `ab_refturbo8pika1_pass2` (builder projects/pika_hd8_ab/build_f_pass2.py: long pass 2, Kandinsky off, Window Prompts clips 3, pass 1 Output group also bypassed) ~4 min: join 1 flash x11 -> gone, join 2 x5 -> x4 at +3, 6 weak scattered hits (mean 1.54). Downloads/'Pika AB - F pass 2 (1920x1088, 3 clips).mp4'.
  - Fixed H3EncodeLongVideo (uncommitted): drafts of n*340+1..n*340+16 frames (e.g. 3 clips = 345) crashed (empty read -> torch.frombuffer) and would have encoded the tail twice; now splits only with the full 17-frame look-ahead, empty read -> empty tensor.

**1 Dec - F Step 2 lip-sync sigma sweep (3 clips, same graph, only node 222 sigmas changed).** Mean abs diff to the pass 1 draft at draft size (lower = more draft kept), `scratchpad/lipdiff.py`; flash count from flash3.py:

| start sigmas | whole | centre | flashes > 4x | join 1 flash (141, x11 in draft) |
|---|---|---|---|---|
| 0.75, 0.52, 0 (as run) | 7.49 | 9.66 | 6 | gone |
| 0.6, 0.4, 0 | 6.25 | 7.78 | 3 | gone |
| 0.5, 0.33, 0 | 5.88 | 7.14 | 3 | gone |
| 0.4, 0.27, 0 | 5.64 | 6.69 | 5 | gone |

Turbo swap on/off and dense attention made no difference (earlier set). Grid: Downloads "Pika F pass 2 lip test - sigma 0.6 0.5 0.4 (pass 1 audio).mp4". Awaiting Trent's eye test.

**1 Dec decision:** Trent picked start sigma **0.5** (0.5, 0.33, 0.0) as the Step 2 default after the eye test. Set in both copies of "Pika H3 Long Video - 3 Passes 4K (Trent).json" (node 222 + sigma label) and in build_long_video_workflows.py (other workflows not rebuilt).

**1 Dec - fresh workflow "Pika-H3/Pika H3 Long Video - F Recipe (Trent).json"** (builder projects/pika_hd8_ab/build_f_recipe_workflow.py; `test` arg writes 3-clip f_wf_*.json). Run F pass 1 + Step 2 sigma 0.5, Kandinsky removed, two bypassed OPTION groups (own Fast Groups Bypasser, ^OPTION).
- Verified: API prompt from the real front end = run F / ab_fp2_s050 (only file names differ); pass 1 decoded frames and audio identical to run F (twice, also after the swap fix, once run by Trent in his tab); Step 2 mp4 byte-identical.
- OPTION - PIN AUDIO: hard pin (TrimAudioDuration at song_start, 5.875 s -> VAEEncodeAudio -> SetLatentNoiseMask SolidMask 0 -> LTXVConcatAVLatent on the Continue latent). Song vs output per second: r 0.87-0.96, loudness within 0.4 dB, all 3 clips. An Add Guide audio guide was tried first: soft, clip 1 ignored it (r 0.05).
- H3SwapUnsampledContext fix (uncommitted): reshape the audio mask (SolidMask keeps 64x64 until sampling) and put locked latents back on clip 1 too (the 0.8 split sampler returns x/(1-0.8), clip 1 pinned audio was 5x scaled).
- OPTION - CONTROL VIDEO (Add Guide skeleton + FFP LoRA + vfx_edit:): NOT following. Dancers skeleton and a DWPose skeleton of the F draft moved to 21 % width: output stays at ~45 %. Differences from the 13 Nov success: F model/8 steps, 1344x768, no picture as guide frame 0, prompts that place her centre. Next: A/B the exact 13 Nov setup on old vs F model.
- Bypass rule found by the graph check: a bypassed node passes only the input in the same slot (StringConcatenate string_b gave an empty prompt; RegexReplace used instead).

### 2026-12-01 - F Recipe, 20 clips through Step 2 (new funny dialogue)
- Files: output/h3_chain/f_run20_pass1_00001-audio.mp4 (draft), f_run20_pass2_00001_.mp4 (final, 2078 frames 1920x1088); copies in Downloads ("F Recipe 20 clips - ...").
- Graph = verified F Recipe workflow; only the <d> lines, clips 20 and prefixes differ. Same picture, same seed 20261107.
- RESULT: clip 1 did NOT make the rainy neon street. It copied the Picture 1 character-sheet layout (grey studio, 3 full-body views + 2 head panels). Every later clip continued that studio, closer framing over time, helmet off in a few clips.
- Cause: only the dialogue text changed vs the verified 3-clip run, so Ref2VA composition on this picture is seed+text fragile. The chain then locks the wrong scene for all 20 clips.
- Colour drift: none (Lab a/b flat; L 75 -> 56-67).
- Flashes: draft 40 (peak x59, almost all at joins); Step 2 40 but weaker (peak x27).
- Dialogue: Whisper finds no clear speech in draft or final (the prompts ask for rain + voice; the studio scene has neither).
- Fix to test: pin clip 1 composition (Add Guide start frame = a street frame from f_wf_p1) or pick a seed that gives the street, checked on clip 1 only before a long run.

### 2026-12-02 - correction to 1 Dec, joins fixed (detail: docs/H3_F_RECIPE_HANDOFF.md sections 3-3.5)
- The 1 Dec "Cause" above is WRONG. build_run20.py cut the Prompt Deck to 20 prompts; node 51 (Extract Text) had a fixed 30-group
  pattern, did not match, and gave every clip an EMPTY prompt, so H3 drew Picture 1 (the sheet) with no speech. Proof: the same
  clip 1 line in a 30-prompt deck gives the street. Node 51 now uses optional groups (works for 1-30 prompts).
- Joins: Swap In Unsampled Context keep_join_latents can now be 0 (redraw every copied latent) and Join Clips cut_frame 22 hides the
  clip before's last 17 frames (Roycho's layout). 10 clips: worst join step draft 3.6 -> 1.7, Step 2 mean 1.26 -> 1.01.
  Both are now in the F Recipe workflow.
