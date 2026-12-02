Read `/home/trent/ComfyUI/custom_nodes/TrentNodes/docs/H3_F_RECIPE_HANDOFF.md` completely before you do anything. Section 3 is the job.

Goal: make the F Recipe workflow (`user/default/workflows/Pika-H3/Pika H3 Long Video - F Recipe (Trent).json`) give the rainy neon alley on clip 1 every time, whatever the dialogue says. Then run 20 clips through Step 2.

Background: on 1 Dec a 20-clip run with new dialogue copied the layout of the reference picture (a grey-studio turnaround sheet) instead of the alley, and the chain kept that studio for all 20 clips. The ComfyUI history proves that only the dialogue text changed. Output is deterministic (bit-identical re-runs). So the alley was seed + text luck. The prompts never set up the alley as a new scene, the retention line says Picture 1 is "fully_preserved", and the uncropped sheet goes straight into `ref_image_0`.

Do this:
1. Load the /h3-prompting skill. Read node 27 (LoadImage), node 12 (MiniMaxH3ReferenceToVideo) and node 49 (Prompt Deck) in the workflow, and confirm the wiring in the handoff is still true.
2. Build clip-1-only tests (3-clip workflow, stop after clip 1, about 3 minutes each). Test these fixes on their own and together:
   a. crop Picture 1 to one clean full-body front view before `ref_image_0`;
   b. rewrite the clip 1 prompt to set up the alley as a new scene (no "the same"), with a retention line that takes only her look (identity, helmet, hair, bodysuit, boots) from <Picture 1>, not its layout or background;
   c. optional: Add Guide start frame from `output/h3_chain/recheck_street_pass1_00001.png`.
3. A fix passes only if clip 1 gives the alley with at least 3 different dialogue lines (the 1 Dec funny lines from `projects/pika_hd8_ab/build_run20.py` are one of them).
4. Show me a frame sheet of the clip 1 tests before any long run. When I approve, put the fix into the F Recipe workflow builder, run the 20-clip version with the funny lines through Step 2, and put both videos in my Downloads.
5. Measure flashes at the joins, colour drift per clip, and whether the dialogue is audible (Whisper). Log everything in the handoff docs and update the run log page https://claude.ai/artifact/CRNqPxfQEaPaWMXRiRw9HA.

Rules: chat in ASD-STE100. Check port 8188 first and never start a second ComfyUI. Queue GPU tests without asking unless a job is running. Do not commit or push unless I ask. Do not change anything else in the recipe (models, LoRA strengths, sigmas, seeds) unless a test proves a gain.
