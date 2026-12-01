# Goal prompt: seamless long H3 video on any clip (unattended)

Paste this into a session to continue the long-video research. It is written to run for hours WITHOUT Trent: make every
decision yourself with the rules below, never wait for an answer, and leave a morning report.

---

## Goal
Make the TrentNodes H3 Video Chain produce one continuous long video (20+ clips, 90+ s) from any start picture and scene, where a
viewer cannot see where one clip ends and the next begins:
- no visible seam, cut pop, position or zoom jump, or wobble at or between joins;
- no flashes (one-frame brightness or colour steps);
- no colour drop or drift over the chain (saturation, white balance, sky, skin stay at clip 1's look);
- natural motion across every join; detail (grain) that does not soften.
The method must be a recipe that works on a new clip without per-scene tuning.

## Read first
`custom_nodes/TrentNodes/docs/H3_VOICE_SWAP_AND_LONG_CONTEXT_HANDOFF.md` section 0 (state, best recipe, failures, measuring), then
memory notes `geiru-chain-integration`, `roycho-nerdnotes`, `gpu-runs-no-ask`, `terms-not-abbreviations`.

## Current best (the baseline every test is compared with)
`noka_tail_20clip`: standing keystone (Remember Clip Ending keystone "last frame") + Clip Refiner reference = last 12 latents of
clip 1 + refined latents only on the hand-over (split wiring) + Join Clips end of previous, cut_frame 30, match_colour_frames 48 +
NO Keystone Attention. Seed 20261107 (PrimitiveInt node 64). Trent: motion good, one jump at 1:07 (frame 1608, mid clip 16), slight
sky banding that builds into a pattern before it. Frame strip: 66.25-66.75 s (frames 1590-1602) the picture decays (hazy,
washed sky, flat distant landscape, banding, yellow edges), then at 66.88 s (frame 1605) it snaps back to the clean hillside:
the "jump" is a sudden recovery from a slow decay inside clip 16.

## Run queue (in order; one chain at a time; ~34 min each; skip an item whose reason no longer holds)
All workflows are built in `user/default/workflows/H3-Context-Noise-Test/` as "H3 Pika Video Chain Ref2VA <tag> (queue).json".
1. `ctxattn_20clip` - Keystone Attention mode "held frames", bias 0.7, blocks 31-42,44,47 (may already be done).
2. `noka_unsE_20clip` - Trent's real unsample E on pass 1 (Trent: "definitely the unsampling").
3. `noka_roll3_20clip` - ROLLING KEYSTONE (Trent is interested): Remember Clip Ending `refresh_keystone_every` = 3, so every 3rd
   clip's last frame becomes the keystone for the clips after it; the Clip Refiner stays aimed at the end of clip 1 (fixed colour
   target, rolling pose/layout anchor). New input, uncommitted, test `test_rolling_keystone`.
4. `noka_tail_s2_20clip` - the baseline on seed 20261108: is the 1:07 decay-and-snap seed-specific?
5. Combine the winners of 2 and 3 (e.g. rolling keystone + unsample E): build with `make_split_unsample.py <roll tag> <new tag> real`.
6. Rolling keystone every 1 and every 6 clips (only if 3 helped): set `refresh_keystone_every` on both Remember Clip Ending nodes.
7. `noka_still_20clip` - generality: camera sentence replaced by a locked-off tripod shot (built).
8. If (1) passed the motion check: held frames bias 1.4 (~4x). Then Clip Refiner reference 6 latents (`make_tailref.py`).
Before each run: `curl localhost:8188/queue` must show nothing running/pending; check free disk (stop all GPU work if < 60 GB free).

## Read-only checks to do while a run is going
- The 1:07 jump: DONE (decay then snap-back, see above). Check whether the same decay appears in other runs.
- Sky banding: per ~2 s, the fine pattern (high-pass of the blue sky area) in `noka_tail_20clip` vs `noka_unsE` / `ctxattn`; does it
  grow steadily, and does it reset after the jump?

## How to judge each run WITHOUT Trent
Colour (trust the numbers): `measure_full.py` (20-clip copy), `measure_joins.py` (20-clip copy), `measure_flash.py`.
Motion (numbers do NOT work - all optical-flow / correlation metrics missed Trent's bad cuts): LOOK at frames yourself.
- For every run, make labelled frame strips (every 3 frames, 16 frames, 360 px wide) around these windows and view them:
  13-15 s, 31-33 s, 47-49 s, 59-62 s, 66-68 s, 74-76 s, plus the 3 joins with the largest colour step.
- Mark a window BAD if the people shift left/right/in/out back and forth, change size, change hair shape suddenly, or the background
  layout (tree line) rearranges within a few frames. Reference: `roy25_tail_20clip` frames 1128-1149 is clearly BAD (wobble);
  `noka_tail_20clip` at 13-15 s and 47-49 s is GOOD.
- PASS = no more BAD windows than the baseline AND colour no worse than: sat change within +-10, sky >= 85 at every clip end,
  white R-B within +-8 of clip 1, grain >= 0.80, seams max <= 2.
- A run that passes on both and beats the baseline on something becomes the new baseline; confirm it on seed 2 before the report
  calls it the best.

## Rules
- Queue GPU runs without asking. Starting ComfyUI when it is down (or a restart a new node file needs) is allowed (Trent, 25 Nov); check port 8188 first, never run a second instance, never restart during a running job.
- After queuing, watch `/history` for errors (not only the output file). Chain tags <= ~30 chars.
- If a run errors: read the message, fix the workflow once, re-queue once; if it fails again, skip it and log why.
- Never delete files, never install node packs, never commit or push.
- Edit only the test workflows in `H3-Context-Noise-Test/` and builders in `projects/h3_clip_refiner_chain/`. Small node changes in
  TrentNodes are allowed only with a passing test, and must be listed in the report.

## Outputs for the morning
- Copy every finished run to `C:\Users\Trent\Downloads\` with a plain name, and a titled side-by-side against the baseline.
- After every run: add a dated line to the handoff doc log and update section 0 if the best recipe changed.
- Keep the "Long Video Notebook" artifact (https://claude.ai/artifact/DtUeWKoGgdZb9PLHFjdbdK) current.
- Write `custom_nodes/TrentNodes/docs/H3_OVERNIGHT_REPORT.md`: one table row per run (what changed, colour numbers, BAD windows you
  saw, verdict), the best recipe now, the 3 videos Trent should watch first with the times to look at, and the next 3 tests.
  Plain English, exact technical names, no private abbreviations.

## Done when
Trent watches a 20+ clip video on two different scenes and says he cannot see the seams, flashes or colour change.
