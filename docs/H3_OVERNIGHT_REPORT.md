# H3 long video: overnight report, 25 November 2026

Running results page (each run with its video, plus the full history since 7 November):
https://claude.ai/artifact/CRNqPxfQEaPaWMXRiRw9HA

## Best now (26 November, 13:00)

The new best run is `longp2s8_esat_hill_s2_30clip`. It has two changes on the long pass 2 method:

- Pass 1: Remember Clip Ending also matches the colour strength (saturation) of the right edge. The right-edge colour boost stays at +0 to +2 for the whole video. Before, it grew to +34.
- Long pass 2: the pass 1 speech is pinned (VAE Encode Audio, SolidMask 0, Set Latent Noise Mask, LTXV Concat AV Latent). Each context window refines the mouths against the real speech.

The cuts stay smooth: the mean background step is 1.09, with no cut over 1.6. The lip sync needs Trent's ear check: `Downloads/LIPSYNC_late_96s_2x2_draft_vs_pass2_nopin_and_audiopin.mp4`. Desert with the audio pin (`longp2s8_apin_desert_30clip`, same draft as the run without the pin): a new lip-sync measure (the core MediaPipe face landmarker, jawOpen for each frame) gives a mouth match with the draft of 0.72 with the pin and 0.62 without it. The match with the speech is 0.25 with the pin, 0.21 without it, and 0.27 in the draft. So the pin helps, but sigma 0.8 still re-draws some mouths. At start sigma 0.7 with the pin (`longp2s7_apin_desert_30clip`), the mouth match with the draft is 0.77 and with the speech 0.26 (draft 0.27). The cuts get only a little worse (mean 1.14 against 1.10). On the hillside, sigma 0.7 also gives better lips (0.36 against 0.23), but the cuts get worse (mean 1.21 against 1.09, 2 cuts at 1.6). The middle value, sigma 0.75 (`longp2s75_esat_hill_s2_30clip`), is the recommended setting now: no cut at 1.6 (mean 1.14), and the mouth match with the speech is the same as at sigma 0.7. On the desert, sigma 0.75 gives nearly the lips of sigma 0.7 (0.76 / 0.25) with the cuts of sigma 0.8, so it holds on both scenes. The long pass 2 is now a normal workflow (`Pika-H3/Pika H3 Long Video - Both Passes (Trent).json`); run as it is, it gave the same video as the approved run (mean difference 0.96 of 255). Running now: Re-Time (Alex240z) on the first 17 s of the hillside, as a possible repair pass.

## New fault found by eye (26 November, 06:15)

Trent saw the trees jump at 5.50 s and 14.00 s. The fault is at every cut: the new clip starts with the camera framing a few pixels away (1-20 px slide, up to 2.5 % zoom) and the trees re-drawn in a new shape. The jump check skipped cut frames, so the scripts missed it. The desert run `final3_desert_30clip` also shows top-border marks again after 1:40. Pass 1 already makes the jumps (Swap In Unsampled Context re-draws the frames at the cut). One pass 2 over the whole video with context windows (`longp2_hill_s2_30clip`) cut them from 23 to 2 of 29 cuts (mean step 1.90 -> 1.21), with the same colour. Watch Downloads/FINAL3_vs_LONGPASS2_hillside.mp4. Next: `keep_join_latents` 5 on pass 1 (screen running), then both together.

## Best now (26 November, 10:35)

Chain pass 1 only (the final recipe without pass 2), then ONE pass 2 over the whole video: VAE Encode, latent upscale to 1920x1088, a 2-step refine from sigma 0.8 under MiniMax H3 Context Windows (141/39, pyramid, one clip prompt per window), decoded in 6 parts. No cut above 1.5 times a normal frame step (old recipe: 23 cuts above 1.6), colour held, corners and top border clean. Watch Downloads/FINAL3_vs_LONGPASS2_sigma08_hillside.mp4. Rejected on the way: keep_join_latents 5 (smooth cuts but a growing dark round border), cut_frame 39 (no gain), post-process warp/morph (worse or ghosts).

## The most important finding tonight
The jump at 1:07 in the best run (`noka_tail_20clip`) is a **snap-back to the keystone**. The keystone is clip 1's last frame.
It stays fixed for all 20 clips. Over clips 14 to 16 the scene drifts to a different layout (a flat, hazy landscape). Then, in
one frame, the model goes back to the keystone layout: the same trees and the same white object on the left. The colour also
resets at that frame.
Every run with the standing keystone has the same snap, in clip 16 or 17:
- `noka_tail_20clip` at 66.9 s (frame 1605)
- `noka_su_20clip` at 68.3 s (frame 1639)
- `ctxattn_20clip` at 69.3 s (frame 1664)
So the keystone holds the colour, but it also causes the jump. The next tests attack this directly.

## Runs
Colour is measured on frames 85-125 of each clip. These frames are outside the Join Clips colour match and the cut. "Largest
change" is the largest difference from clip 1 at any clip, not only at clip 20.

| Run | What changed | Saturation, largest change | White tint (R-B), largest change | Sky, lowest | Grain, lowest | Bad motion windows | Verdict |
|---|---|---|---|---|---|---|---|
| `noka_tail_20clip` (baseline) | none | +8 | +10 | 88 % | 0.69 | 59-67 s decay, snap at 66.9 s | baseline |
| `noka_su_20clip` | split unsample E2 on pass 1 | +10 | +8 | 84 % | 0.72 | snap at 68.3 s | no gain |
| `noka_plate_20clip` | background plate as Picture 2 | +13 | +10 | 76 % | 0.71 | jump at 48.4 s | dropped |
| `ctxattn_20clip` | Keystone Attention mode "held frames", bias 0.7, blocks 31-42, 44, 47 | +12 | +21 | 82 % | 0.74 | 59-68 s worse decay (blotchy sky, yellow edges, pink skin smears), snap at 69.3 s | **fail** |
| `noka_unsE_20clip` | Trent's real unsample E on pass 1 | +11 | +10 | 82 % | 0.67 | no decay at 59-68 s; snap at 76.2 s | **better: no decay** |
| `noka_roll3_20clip` | rolling keystone every 3 clips | +9 | +10 | 87 % | 0.67 | no snap; decay from 59 s to the end (pink blotchy skin, smeared faces) | **snap gone, decay stays** |
| `noka_nokey_20clip` | no keystone (`keep_look_of_clip_1` off) | +18 | +7 | 71 % | 0.66 | no snap; framing drifts wider, sky bands late | **fail** |
| `noka_unsE_roll3_20clip` | unsample E + rolling keystone every 3 clips | +14 | +9 | 82 % | 0.66 | none: no snap, no decay, no wobble | **new best** |
| `noka_unsE_roll3_s2_20clip` | the same, seed 20261108 | +15 (+3 from clip 2) | +11 | 82 % | 0.70 | none; thin orange line at the right edge from 66 s | **confirmed** |
| `noka_unsE_roll3_30clip` | the best recipe over 30 clips | +13 (+7 from clip 2) | -12 (cooler late) | 83 % | 0.66 | no snap, no decay; orange right edge clearly visible from ~90 s | **holds 30 clips except the edge** |
| `noka_vary_20clip` | prompts only: own action for each of clips 9-19 (was a copied "looks out at the hills") | +9 | +12 | 88 % | 0.66 | decay mostly gone; snap moved to 76.1 s | **Trent's prompt idea partly right** |
| `noka_final_30clip` | final recipe + new dialogue, 30 clips | +14 (+4 from clip 2) | -27 (late haze) | 82 % | 0.66 | edge FIXED; no jumps; haze from ~80 s, blotchy skin in last clips | **close; late haze left** |
| `noka_final6_30clip` | best recipe, keystone every 6, pass 2 without chain, new dialogue, FULL RES 30 clips | +13 (+3 from clip 2) | +9 / -4 | 82 % | 0.66 | none in any window; edge clean | **PASSES ALL CHECKS (seed 1)** |
| `noka_final6_s2_30clip` | best recipe, seed 20261108 | +14 (+3 from clip 2) | +4 / -8 | 82 % | 0.70 | motion clean; fixed dust spot top-left from ~65 s | **holds; small film-damage mark** |
| `desert_border_30clip` | FINAL node code (right-edge profile fix + 16 px border refill), desert | +5 / -3 | -63 (clouds) | 84 % | 0.86 | clean | **FINAL: passes** |
| `hill_border_30clip` | FINAL node code, hillside, new dialogue | +16 (+10 from clip 2) | +5 / -12 | 77 % | 0.65 | clean | **FINAL: passes** |
| `noka_soft_s2_30clip` | softer keystone border (node change, reverted) | +18 | +3 / -7 | 75 % | 0.70 | damaged strip at the right edge late | **worse, reverted** |
| `noka_over_s2_30clip` | overscan: larger canvas, centre crop | +13 | -27 | 84 % | 0.68 | 2 jumps; late texture still rises | **worse, dropped** |
| `desert_30clip` | SECOND SCENE, full res, 30 clips | +5 / -7 | -62 (clouds) | 83 % | 0.93 | clean except border scratches/streaks in the last 2-3 clips | **passes ~28 of 30 clips** |
| `desert_lo_30clip` (low res) | SECOND SCENE: desert woman, best recipe | +2 / -9 | -64 (clouds) | 85 % | - | clean; look holds 2 min | **passes** |
| `seqwin_s6_30w` (low res) | Kijai's sequential context windows (PR 17993), 30 windows, no anchor | +28 | +57 | 36 % (night) | 0.81-1.27 | seamless joins; day turns to night | **fail without an anchor** |
| `noka_clean_30clip` | best recipe + clean-print line, seed 1, FULL RES, new dialogue | +16 (+11 from clip 2) | +5 / -11 | 80 % | 0.65 | clean; faint top-border texture at the end | **passes; slightly less flat colour** |
| `noka_clean_s2_30clip` | best recipe + clean-print line, seed 2, FULL RES | +18 (+8 from clip 2) | +3 / -9 | 77 % (more sky) | 0.70 | dust gone; faint top-border crinkle in the last 10-20 s | **passes except a subtle border texture** |
| `noka_f6s2_clean_lo_30clip` (low res) | seed 2, style line "fine natural film grain on a clean, undamaged print" | +17 (+8 from clip 2) | 0 / -11 | 78 % (more sky) | - | dust spot and scratches gone | **adopt the clean-print line** |
| `noka_roll6_lo_30clip` (low res) | final recipe with the keystone refreshed every 6 clips | +11 (+3 from clip 2) | +7 / -6 | 85 % | - | clean to 127 s; no jumps | **best 30-clip result** |
| `noka_final_p2free_30clip` | final recipe, pass 2 without its own 2K chain | +15 (+4 from clip 2) | -31 (late haze) | 81 % | 0.66 | no jumps; faces cleaner late; sky haze from ~80 s stays | **keep the wiring; haze is from pass 1** |
| `noka_unsE_roll3_vary_lo_20clip` (low res) | real unsample E + rolling keystone + varied prompts | +10 | -18 (brightest pixels) | 84 % | - | clean: no jumps, pops or snap | **passes; final 30-clip run queued** |
| `noka_su_roll3_vary_lo_20clip` (low res) | E2 split sampling + rolling keystone + varied prompts | +12 | -15 | 85 % | - | pops at almost every cut and one latent later | **fail** |

## New fault of the best recipe
Over 30 clips (`noka_unsE_roll3_30clip`) it grows to +50 by 110 s and is easy to see from about 90 s. It is the last clear fault.
A thin orange line grows at the right frame edge after about 60 s (right-edge tint: +19 on seed 1, +33 on seed 2 by 80 s;
baseline about 0). Only the combination of unsample E and the rolling keystone shows it.

## Faults found in the earlier method (now fixed in the new scripts)
1. The "clip end" frame (140 + 102k) is frame 38 of the next clip, inside the 48-frame colour match. Since `cut_frame` 30,
   the colour numbers partly measured the colour match. New script: `projects/h3_clip_refiner_chain/measure_window.py`.
2. The "seams" number measured the held/new change (141 + 102k), not the cut (132 + 102k). The real cuts are clean (1.4 or less).
3. Only clip 1 and clip 20 were compared. That hid mid-chain changes: the baseline white tint reaches +34 at clip 8 by the old measure.
4. New `measure_jumps.py` finds one-frame layout jumps away from the cuts. It finds every snap-back that Trent saw.
Open questions from the method review: the pin was never tested over 20 clips; 8 steps and euler were dropped because of the
time-stamp cut, not because of the sampler; nearly everything is one seed and one scene.

## Best recipe now
`noka_final6_30clip` passes every check for 30 clips at full resolution (seed 1; seed 20261108 running):
1. Reference to Video + Pin First Frame From Latent (both passes); no time stamps in the shot; "glides backward ... at the same distance".
2. Style line "Live-action 1970s film look, fine natural film grain on a clean, undamaged print" (the old "grainy Kodak film
   texture" made dust and scratches that the chain copied forward).
2b. An own small action in each clip's prompt (Trent's finding: the copied "looks out at the hills" prompt fed the decay).
3. Trent's real unsample E on sampler pass 1.
4. Rolling keystone: Remember Clip Ending keystone "last frame", `refresh_keystone_every` = 6, with the keystone edge clean-up.
5. Clip Refiner (statistical, strength 1), reference = last 12 latents of clip 1, only on the hand-over (split wiring).
6. Sampler pass 2 without its own 2K chain (each clip's 2K pass starts from the upscaled pass-1 result).
7. Join Clips: end of previous, cut_frame 30, match_colour_frames 48. No Keystone Attention.
Workflow: `H3-Context-Noise-Test/H3 Pika Video Chain Ref2VA noka_final6_30clip (test).json`.

## Videos to watch first
0a. `Downloads/FINAL2_hillside_30clip_new_dialogue.mp4` and `Downloads/FINAL2_desert_30clip.mp4`: the FINAL recipe on both scenes.
0. `Downloads/BEST_30clip_keystone_every6_new_dialogue.mp4`: the best run, 30 clips with the new dialogue. Then
   `Downloads/every3_vs_every6_30clip.mp4`: watch 80 s to the end (left hazes, right stays clean).
1. `Downloads/best_vs_unsample_E_rolling_keystone_20clip.mp4`: the new candidate. Watch 59 s to the end: left decays and snaps at 1:07, right stays clean.
2. `Downloads/best_vs_held_frames_attention_20clip.mp4`: watch 59 s to 70 s. Left = best, right = held-frames attention. Both
   decay, and both snap back (left at 1:07, right at 1:09).
3. `Downloads/best_vs_real_unsample_E_20clip.mp4`: watch 59 s to 68 s (left gets hazy, right stays clean), then 76 s (right snaps back).
4. `Downloads/best_vs_rolling_keystone_every3_20clip.mp4`: watch 59 s to the end. Right: no snap, but the picture stays degraded.

## Next 3 tests (queued in this order)
1. `noka_unsE_roll3_30clip`: the best recipe over 30 clips (running since 05:46).
2. Trent's prompt idea, on the baseline recipe: `noka_vary_20clip` (clips 9-19 had the same copied action, "looks out at the hills";
   now each has its own) and `noka_loose_20clip` (background `partially_preserved` instead of "exactly as in <Picture 1>").
3. `noka_unsE_roll3_edge_20clip`: the best recipe with the keystone edge clean-up (replaces the every-6 diagnosis).
4. `noka_su_roll3_20clip`: E2 (split the pass-1 sampling at sigma 0.8, the next clip continues it) + rolling keystone. E2 alone
   also stopped the decay and showed no orange edge, and it needs no unsample steps.
These queue themselves in this order (`projects/h3_clip_refiner_chain/run_queue.sh`, log `run_queue.log`).
(`noka_unsE_nokey_20clip` is built but dropped: no keystone lets the framing drift.)

## Faster screening
Trent asked to lower the resolution to get answers faster. `make_lowres.py` makes a pass-1-only copy (960x544 output, pass 2
skipped). Two calibration runs (baseline and best recipe at low resolution) decide whether screening at low resolution shows the
same faults. Winners are always confirmed at full resolution.

## Changes made tonight
- NODE CHANGE (uncommitted, tests 14/14 in tests/test_h3_video_chain.py): `nodes/h3_video_chain.py` new `_clean_edges` /
  `_smooth_rows`; Remember Clip Ending runs it on a REFRESHED keystone (refresh_keystone_every) before the VAE encode. FINAL form
  (26 Nov): only the RIGHT edge (48 px band); the decoder tint is removed as one column profile (averaged over all rows) times a
  per-row strength smoothed over 65 rows. Earlier forms (all four sides, per-column) caused creases along the top and inside the band.
  Clip 1's keystone is unchanged. New test `test_clean_edges_removes_edge_tint`; `test_rolling_keystone` rewritten.
- Node change 2 (keystone colour match to clip 1) was tested and REVERTED: worse colour (content differs). Only the edge fix
  stays. `test_rolling_keystone` was rewritten with a fake VAE that separates layout from look; tests 14/14.
- New workflow pair `H3-Context-Noise-Test/H3 Pika Video Chain Ref2VA noka_nokey_20clip (test|queue).json`.
- New scripts in `projects/h3_clip_refiner_chain/`: measure_window.py, measure_jumps.py, frame_strips.py, measure_skyband.py,
  wait_run.sh, run_log/ (results page builder).
- Rule change from Trent: starting ComfyUI when it is down is allowed.

## Speed tests (26 Nov evening, 8 clips, corrected)
The first speed runs had a bug: the long pass 2 used all 30 prompts for an 8-clip draft. All pass 2 runs ran again.

| Pass 1 | Total time (35.6 s of video) | Joins | Detail | Lips |
|---|---|---|---|---|
| 960x544, 8 steps | 18.8 min | 1.13x | 3.20 | 0.26 |
| 1344x768, 8 steps | 27.8 min | 1.10x | 3.58 | 0.22 |
| 1344x768, sol-attn on pass 1 | 24.4 min | 1.12x | 3.39 | 0.23 |
| 1344x768, sol-attn on both passes | 20.4 min | 1.14x | 3.27 | 0.07 (bad) |
| **1344x768, 4-step turbo LoRA + sol-attn on pass 1** | **22.3 min** | **1.08x** | **3.49** | **0.25** |

- Do not use sol-attn on pass 2. It loses the mouth motion.
- The 4-step native start is the new fastest good recipe. It has the best joins and more detail than the 960x544 start.
- Next: the same recipe with 243-frame clips (running). spark-attn waits for ComfyUI PR #17988 and comfy-kitchen PR #367.
- Longer clips (243 frames, 8 clips, 69.6 s): 47.6 min. That is no faster for each second of video, the joins are weaker (1.33x), and pass 1 made a hard camera cut at 40.7 s. Keep 141-frame clips.
- 30-clip check of the 4-step native recipe (27 Nov): joins good (1.09x), but the sky decays from clip 19 (darker, grain, streaks), already in pass 1. It fails the goal. The approved recipe stays the best for 30 clips. Next: spark-attn on the approved pass 1.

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
