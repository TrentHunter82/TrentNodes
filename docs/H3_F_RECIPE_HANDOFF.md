# H3 F Recipe long video - handoff (2 Dec 2026)

Read this first. Detail and history: `docs/H3_VOICE_SWAP_AND_LONG_CONTEXT_HANDOFF.md` (dated log at the end).

## 1. Where we are

- **The F Recipe workflow is the current best.** File: `ComfyUI/user/default/workflows/Pika-H3/Pika H3 Long Video - F Recipe (Trent).json`.
  Builder: `ComfyUI/projects/pika_hd8_ab/build_f_recipe_workflow.py` (`test` arg writes 3-clip test copies `f_wf_*.json`).
- Verified 3 ways on 1 Dec: graph identical to run F, pass 1 frames + audio identical (3 runs), Step 2 byte-identical.
  Re-verified 2 Dec: `recheck_street` = same video MD5 as `f_wf_p1_pass1_00002` (10e9c6e3...). Output is fully deterministic.
- Trent's verdicts: F + control video is better than the old model; ours is better than roycho's Geiru Toneido (port nothing from Geiru unless a test proves a gain).

## 2. The recipe

**Step 1 (pass 1, 1344x768, 141 frames per clip):**
- UNETLoader `minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot` -> ModelAttentionBackend "comfy kitchen attention"
- LoRA `minimax_h3_fl2v_lightx2v_turbo_8step_v1.0_resized_avg_rank_24_bf16` at **-1.0** (node 900)
- LoRA `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16` at **1.0** (node 901)
- LoRA `pika_h3_flex_ref2va_comfy_bf16` at **1.0** (node 3)
- Sigmas `1.0, 0.988235, 0.972973, 0.952381, 0.923077, 0.878049, 0.8, 0.631579, 0` (sigma = 12t/(1+11t)), SplitSigmas 6 / 2, er_sde, BasicGuider
- Video Chain: seed 20261107, overlap 39, Continue hold_audio off, Clip Refiner statistical, Remember Clip Ending last frame every 6, Join Clips 48 / cut 30, unsample E (Swap In Unsampled Context)

**Step 2 (1920x1088):** 2K refiner LoRA, Context Windows 141/39 pyramid, audio pin, er_sde seed 20261108, sigmas **`0.5, 0.33, 0.0`** (0.5 won the sweep 0.75/0.6/0.5/0.4), Window Prompts `clips` = draft clip count.

**Options (bypassed groups, Fast Groups Bypasser `^OPTION`):**
- OPTION - PIN AUDIO: hard latent pin (VAEEncodeAudio -> SetLatentNoiseMask(SolidMask 0) -> LTXVConcatAVLatent). Pass 1 r 0.87-0.96.
- OPTION - CONTROL VIDEO: MiniMaxH3AddGuide + Alisson FFP LoRA + `vfx_edit:` prefix. The model follows only when the prompts describe the same motion.

Kandinsky SR 4K stage: removed, keep it off, do not suggest it.

## 3. Open problem: 20-clip run copied the reference sheet (1 Dec)

> **CORRECTED 2 Dec (later session) - the real cause is an EMPTY PROMPT, not the dialogue.**
> `build_run20.py` cut the Prompt Deck (node 49) to 20 entries. Node 51 (RegexExtract, "First Group", group_index from node 50)
> has a fixed 30-group pattern `\A(.*?)\n=====\n ... (.*)\Z`. It does not match a 20-entry deck, so it returns `""` for
> every clip: all 20 clips ran with an empty prompt + the sheet as `ref_image_0`, and H3 drew the reference picture
> (sheet layout, studio for all clips, no speech). Proof: `c1fix_base_L2` = the funny clip 1 line in the normal 30-entry
> deck, no other change -> rainy neon alley, Whisper "20 clips, one take. Keep up." (frame sheet: Downloads
> "F Recipe 20-entry deck vs 30-entry deck - proof.jpg"). The 30-clip workflow was never affected.
> The analysis below ("the dialogue text alone flips it", fixes a/b/c) is WRONG and kept only as history.
> Fix: keep 30 entries, or give node 51 a length-independent pattern: `\A(.*?)` + 29 x `(?:\n=====\n(.*?))?` + `\Z`
> (tested: correct for 30, 20, 3, 1 entries). Exact test workflows: `user/default/workflows/Pika-H3/F Recipe clip 1 tests/`.

- Run `f_run20` (build_run20.py, 20 clips, new funny dialogue, Downloads "F Recipe 20 clips - ..."): clip 1 copied the
  **layout of Picture 1** (a grey-studio turnaround sheet: 3 full-body views + 2 head panels) instead of the rainy neon alley.
  The chain then kept that studio for all 20 clips. Colour stable; flashes draft 40 (peak x59), Step 2 40 (peak x27); Whisper hears no clear speech.
- **Cause, proven 2 Dec:**
  - ComfyUI history: the executed clip 1 graphs of the street run (#120) and the studio run (#137) differ ONLY in the Prompt Deck text (and clips 3 vs 20, file names).
  - The clip 1 prompts differ only in the one `<d>` dialogue line.
  - Server state is not the cause: the street graph re-run after Toneido gives the bit-identical street video.
  - Clip 1 of `f_run20_p1.json` re-run on the same server (`recheck_run20_pass1_00001.png`) gives the sheet layout again; its first frame matches the 1 Dec run (mean abs diff 1.08, codec noise only).
  - So: same server + same graph + street text = street (bit-identical); same server + same graph + funny text = sheet copy. The dialogue text alone flips it.
- **Why so fragile (prompting + reference wiring, same in both runs):**
  1. Picture 1 (`watermarked_img_12812821147219083703.jpg`) is a turnaround sheet. Node 27 LoadImage -> `MiniMaxH3ReferenceToVideo.ref_image_0` (node 12) uncropped, also -> MiniMaxH3Resize (28) for the size and -> H3WindowPrompts `ref_image` (212, Step 2).
  2. Clip 1's summary is continuation text: "starts to jog in **the same** long, narrow rain-soaked alley". No clip ever sets up the alley as a new scene.
  3. retention_analysis has only `<Subject 1> ... fully_preserved ... as in <Picture 1>`. Nothing says the sheet layout / grey backdrop is not wanted, so "fully preserved" plus a sheet picture invites a copy.
  4. The street came from seed + text luck, not from the prompt forcing it.
- **Fixes to test (clip 1 only first, ~3 min each, then the long run):**
  a. Crop Picture 1 to the single front full-body view (or one clean character image) before `ref_image_0`.
  b. Rewrite clip 1 as a scene-setting prompt (no "the same"), and make the retention line say only her look comes from <Picture 1> (identity/wardrobe, not composition/background). Use the /h3-prompting skill rules.
  c. Optional anchor: Add Guide start frame = a street frame from `recheck_street_pass1_00001.png` / `f_wf_p1`.
  Test each with 2-3 dialogue variants: a fix is good only if the street survives text changes.

### 3.1 Clip 1 fix tests (2 Dec, done)

- Builder `projects/pika_hd8_ab/build_clip1_fix.py` (c1fix_<fix>_<line>.json), sheet `c1fix_sheet.py`, runner scratchpad `pw/c1run.js`
  (queues the 3-clip copy, keeps clip 1 from node 44 temp output, then `/queue clear` + `/interrupt`). Clips: `output/h3_chain/c1fix/`.
- a = `input/f_ref_front_view.png` (front view, crop x 16-256 of the sheet, 240x576) on a new LoadImage 940 -> `ref_image_0` only;
  node 27 still feeds the size node 28 and Step 2 (229). b = clip 1 rewritten as a scene-setting prompt ("The video opens in a long,
  narrow rain-soaked alley at night ..."), retention: "<Picture 1> gives only her appearance ...; the setting, light and framing all
  come from the rainy neon alley". ab = both.
- Lines: L2 = 1 Dec funny line (the sheet copy), L3/L4 new, L5-L7 = later 1 Dec funny lines.
- Result: no fix: L2 = sheet copy; L3, L4, L5, L6, L7 = alley (L2 is the only failing line found). a, b, ab: alley with L2, L3, L4 (9/9).
  b and ab give a darker night look; base and a look like dusk. Whisper medium hears every line in all 14 clips.
- Pass rule (alley with 3 lines incl. the funny one): a, b and ab all pass. Limit: only one line (L2) is a known failure.
- Frame sheet: Downloads "F Recipe clip 1 fix tests - frame sheet.jpg". Waiting for Trent's approval before the 20-clip run.

### 3.2 Node 51 fixed + 10-clip run (2 Dec, done)

- `build_f_recipe_workflow.py`: node 51 pattern = `\A(.*?)` + 29 x `(?:\n=====\n(.*?))?` + `\Z` (prompt k from a deck of 1-30).
  Rebuilt F Recipe workflow diffed against the old one: only node 51 widget 1 changed.
- `build_run10.py` -> `f_run10_p1/p2.json` (copies in `workflows/Pika-H3/F Recipe clip 1 tests/`): deck = prompts 1-9 + final prompt,
  funny lines on clips 1, 3, 5, 7, 9, 10. Step 1 10 x ~2.4 min, Step 2 17 min.
- Downloads: "F Recipe 10 clips - Step 1 draft 1344x768 (node 51 fixed).mp4", "... - Step 2 1920x1088 (node 51 fixed).mp4",
  "F Recipe 10 clips - draft frame per clip.jpg".
- Result: alley in all 10 clips; Whisper hears all 6 lines in draft and Step 2 (Step 2 transcript repeats the last line once - check by ear).
  Colour stable (Lab L 58.7-64.6 draft, 54.4-61.1 Step 2; a/b within 1.5).
- Flashes: flash3 hits its 40-spike cap (peak x18; 3-clip f_wf_p1 peak x11). NOTE flash3 JOINS = 140 + 102k is the
  "start of next" layout; with cut "end of previous" 30 the output joins are at 132 + 102k.
  Per-frame |dLuma| in each new clip: cut at frame 30 clean (<=0.9); steps at frame 34->35 (1.0-1.6) and 37-39 (up to 3.7).
  Cause: Swap In Unsampled Context keep_join_latents 1 -> copied latents 1-10 (frames 1-34) redrawn, latent 11 (frames 35-38)
  locked, new frames from 39: two changes of frame source right after our cut. Step 2 cuts the 37-39 step to <=1.6; 34->35 stays.
- Roycho (Geiru Context 39 / drop_last 17) is not dynamic: he locks frames 0-21, redraws the rest, and cuts at 22 (start of
  a 17-frame latent group), so his one seam is the cut. Tests proposed: (1) cut_frame 39; (2) keep_join_latents 5 + cut_frame 22;
  (3) Context Noise on the overlap if a seam stays.

### 3.3 Join flash tests (2 Dec, 3 clips, Step 1)

- `build_join_test.py` -> `jt_cut39.json`, `jt_keep5cut22.json` (copies in `workflows/Pika-H3/F Recipe clip 1 tests/`); measure with
  `join_steps.py <video> <cut_frame>` (|d mean luma| on the new clip's own frame numbers). Baseline = `f_wf_p1_pass1_00002` (cut 30, keep 1).
- | test | largest step per join | flash3 spikes > 4x |
  | baseline cut 30, keep 1 | 1.3, 1.2 | 5 |
  | cut 39, keep 1 (only the join moves) | 1.6, 1.4 | 6 - no gain, the step at 39 becomes the cut |
  | keep_join_latents 5 + cut 22 | 1.2, 1.0 | 1 - step at 34-35 and at 39 both gone (0.2-0.3); remaining step is the cut at 22 |
- keep5cut22: same alley, costume and framing as the baseline (Downloads "F Recipe join test - baseline vs keep5 cut22.jpg").
- Limit: 3 clips = 2 joins, and the baseline joins were already mild; the bad 10-clip joins were clips 6 and 9. Next: 10 clips with keep5cut22.

### 3.4 10 clips with keep 5 + cut 22 (2 Dec, through Step 2)

- `build_run10.py k5` -> `f_run10k5_p1/p2.json` (copies in the test folder). Same deck, seeds and recipe as 3.2; only node 77 = 5, node 43 cut 22.
- Largest step near each join (join_steps.py, frames 18-47 of the new clip):
  draft keep 1 cut 30: 1.2 1.4 1.4 1.5 2.9 1.7 1.9 3.6 1.9 (mean 1.94) | keep 5 cut 22: 1.3 1.1 1.3 1.7 2.3 1.9 2.3 3.3 2.3 (mean 1.94)
  Step 2 keep 1: mean 1.26 | keep 5: mean 1.22. Steps in clip middles (frames 70-99, no join): about 0.7-1.4 in both.
- So no clear gain on 10 clips: keep 5 removes the 37-39 step but adds steps at frames 24-25 (1.7-3.3, clips 5-10) and keeps
  34-35 (up to 2.3). Frames 22-38 are now the previous clip's LAST 17 frames (locked), shown after the cut. Roycho never shows
  those: his new clip locks only 0-21 and REDRAWS 22-38 (drop_last 17). Our Swap node always keeps the end of the overlap locked
  (keep_join_latents min 1), so the Roycho layout is not possible without a node change.
- Speech: all 6 lines (no repeated last line). Colour L 54.3-59.4 in Step 2 (keep 1: 54.4-61.1).
- Downloads: "F Recipe 10 clips keep5 cut22 - Step 1 draft.mp4", "... - Step 2 1920x1088.mp4",
  "F Recipe 10 clips Step 2 - top keep1 cut30, bottom keep5 cut22.mp4" (sound = keep 5).

### 3.5 keep_join_latents 0 + cut 22 = the Roycho layout (2 Dec, 10 clips through Step 2) - BEST JOINS

- Node change (TrentNodes `nodes/h3_video_chain.py`, uncommitted): Swap In Unsampled Context `keep_join_latents` min 1 -> 0
  (code already handled 0). Log line "swapped into copied latents 1-11" confirms it (keep 1 -> 1-10, keep 5 -> 1-6).
  With 0 every copied latent after the keystone is redrawn from the unsampled clip before, and Join Clips cut 22 hides the clip
  before's last 17 frames (Roycho's drop_last 17).
- `build_run10.py k0` -> `f_run10k0_p1/p2.json` (test folder). Only node 77 = 0 and node 43 cut 22 differ from 3.2.
- | 10 clips | draft worst / mean join step | Step 2 worst / mean |
  | keep 1 cut 30 | 3.6 / 1.94 | 1.6 / 1.26 |
  | keep 5 cut 22 | 3.3 / 1.94 | 1.7 / 1.22 |
  | keep 0 cut 22 | 1.7 / 1.32 | 1.3 / 1.01 |
  Clip middles (no join) 0.7-1.4, so the joins are now at the normal motion level. A small step stays at new-clip frame 33->34 (0.9-1.7).
- Picture: frames before/after every cut match (Downloads "F Recipe 10 clips keep0 cut22 - frames around each cut.jpg").
  Speech 6 of 6 lines. Colour Step 2 L 54.2-59.5 (steadiest of the three).
- Downloads: "F Recipe 10 clips keep0 cut22 - Step 1 draft.mp4", "... - Step 2 1920x1088.mp4",
  "F Recipe 10 clips Step 2 - top keep1 cut30, bottom keep0 cut22.mp4" (sound = keep 0).
- Not yet in the F Recipe workflow (waiting for Trent).

### 3.6 Join Clips crossfade_frames 12 on keep 0 + cut 22 (2 Dec, 10 clips through Step 2)

- `build_run10.py k0x12` -> `f_run10k0x12_p1/p2.json`. Sampling identical to 3.5 (frames 0-88 equal; later ~1/255 = x264 lookahead noise).
- Background step at the 9 cuts (left/right thirds, x normal frame change):
  draft no fade 1.10-1.51 -> crossfade 1.00-1.10; Step 2 no fade 1.06-1.40 (cut at 9.42 s 1.18) -> crossfade 1.00-1.11.
- No double image in the fade frames (same pose in both versions). Speech 6 of 6 lines.
- Downloads: "F Recipe 10 clips keep0 cut22 crossfade12 - Step 1 draft.mp4", "... - Step 2 1920x1088.mp4",
  "F Recipe 10 clips Step 2 - top no fade, bottom crossfade12.mp4". Not yet in the F Recipe workflow.

### 3.7 sol-attn on Step 1 A/B (2 Dec, 10 clips, keep 0 + cut 22 + crossfade 12)

- `build_run10.py k0x12sol`: core Model Sparse Attention node 950 (sol-attn, tau 1.3, start 0.2, end 1, extra_tokens 256,
  exact_kv_and_rows) between 528 and the Step 1 guider 16; Step 2 stays dense (it reads MODEL through Get node 418).
- Time: Step 1 dense 21:17 -> sol 16:10 (-24 %); Step 2 16:11 both; total 37:28 -> 32:24 (-14 %).
- Sharpness (Laplacian var, mean of clips): draft 50 -> 42 (-16 %), Step 2 57 -> 47 (-18 %). Brightness L +3 with sol.
- Joins: same (Step 2 worst 1.11 / 1.10). Speech: all lines heard, but the line timing moved (clip 9 line 31 s -> 36 s) and
  "Minus one" was heard as "One"; check by ear.
- Different seed path: the scenes differ in detail (signs, shutters), same alley and costume.
- Downloads: "F Recipe 10 clips Step 2 - top dense, bottom sol-attn Step 1.mp4" (sound = dense), "F Recipe sol-attn AB frames.jpg".

## 4. Useful files

- Builders: `projects/pika_hd8_ab/` (`build_f_recipe_workflow.py`, `build_run20.py`, `build_ctl_ab.py`, `build_f_pass2_lips.py`); Toneido: `projects/geiru_toneido/`.
- Headless runner pattern: scratchpad `pw/frun*.js` (playwright-core loads the JSON in the page and calls `app.queuePrompt`; the page does the meta-batch requeue, so a direct /prompt POST fails with "overlap_frames ... (-1 frames)"). The scratchpad may be gone; rebuild from this description.
- Measuring: flash3.py (frame-diff spikes vs joins at 140 + 102k; its join list stops near frame 1058, so read later joins by hand), Lab mean per clip, Whisper medium.
- `custom_nodes/geiru_context_suite` is still installed (no global patches found). Remove only if Trent asks.

## 5. Not done

- Run log page https://claude.ai/artifact/CRNqPxfQEaPaWMXRiRw9HA is at v85: add the 20-clip run, the cause, the control A/B correction and the Toneido comparison.
- Docs in TrentNodes/docs are uncommitted. Commit only when Trent asks.

## 6. Rules from Trent

- Chat in ASD-STE100 Simplified Technical English; exact terms, no private abbreviations.
- Queue GPU tests without asking unless a job is running. Check port 8188, never start a second ComfyUI.
- Default tests are 3 clips; long runs only when Trent asks.
- After a test: copy results to `/mnt/c/Users/Trent/Downloads`, log them here / in the long handoff, update the run log page.
- Keep default node titles; instructions go in rgthree Labels.
- Commit/push only when asked. Do not delete without asking. Use `/home/trent/ComfyUI/venv/bin/python`.

## 7. State at end of 2 Dec session

- F Recipe workflow now = node 51 fix + keep_join_latents 0 + cut 22 (builder `build_f_recipe_workflow.py`). TrentNodes commit f48cd79 (not pushed).
- 20-clip run `f_run20k0` (funny lines, new settings) STOPPED by Trent after clip 6 of Step 1; no output file, Step 2 not run.
- Open: Trent sees a slight background change at the clip 2 -> 3 cut (9.42 s, frame 226) in the 10-clip keep 0 run: the redraw from
  sigma 0.8 draws the background details again in one frame (draft 1.3x normal frame change, Step 2 1.13x).
  Prepared, NOT run: `build_run10.py k0x12` (Join Clips crossfade_frames 12, fades the clip before's cut-off frames into the new clip).
