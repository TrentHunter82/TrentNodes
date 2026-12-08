"""
Tests for Video Chain, Continue From Last Clip, Remember Clip Ending and Join Clips.

Run:
    cd /home/trent/ComfyUI && \
        venv/bin/python custom_nodes/TrentNodes/tests/test_h3_video_chain.py

Runs a whole 3-clip chain on the CPU with H3-shaped tensors. Synthesizes the
TrentNodes package so the pack's discovery never runs, and points folder_paths
at a temp directory so the real output folder is never touched.
"""

import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

ROOT = "/home/trent/ComfyUI"
PKG = os.path.join(ROOT, "custom_nodes", "TrentNodes")
sys.path.insert(0, ROOT)

pkg = types.ModuleType("TrentNodes")
pkg.__path__ = [PKG]
sys.modules["TrentNodes"] = pkg
for _sub in ("nodes", "utils"):
    _mod = types.ModuleType("TrentNodes.{}".format(_sub))
    _mod.__path__ = [os.path.join(PKG, _sub)]
    sys.modules["TrentNodes.{}".format(_sub)] = _mod

import folder_paths  # noqa: E402
import torch  # noqa: E402
from comfy.nested_tensor import NestedTensor  # noqa: E402
from comfy_execution.graph import ExecutionBlocker  # noqa: E402

chain_mod = importlib.import_module("TrentNodes.nodes.h3_video_chain")

FRAMES = 141          # 42 video latents, 235 audio latents
OVERLAP = 39          # 12 video latents, 65 audio latents
SR = 48000


class FakeVAE:
    def decode(self, video):
        # [B, C, T, H, W] -> [B, frames, H*16, W*16, 3], frame value = latent channel 0
        b, _, t, h, w = video.shape
        frames = 1 + 4 * (t - 1)
        out = video[:, :1, :1].mean().expand(b, frames, h * 16, w * 16, 3)
        return out.clone()


class VideoChainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="h3vc_test_")
        folder_paths.output_directory = self.tmp

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def manager(self):
        m = SimpleNamespace(unique_id="7", inputs={}, frames_per_batch=FRAMES,
                            has_closed_inputs=False)
        m.reset = lambda: setattr(m, "unique_id", None)
        return m

    def chain(self, m, clip, clips=3, **kw):
        prompt = {"7": {"inputs": {"requeue": clip}},
                  "vc": {"inputs": {"meta_batch": ["7", 0]}}}
        args = dict(clips=clips, seed=10, overlap_frames=OVERLAP, song_offset=7.0,
                    first_prompt="first", later_prompt="later")
        args.update(kw)
        return chain_mod.H3VideoChain().run(m, prompt=prompt, unique_id="vc", **args)

    def empty(self):
        return {"samples": NestedTensor((torch.zeros(1, 24, 42, 4, 6), torch.zeros(1, 32, 2, 235)))}

    def sampled(self, clip):
        # Every latent step holds its clip and step number, so copies can be traced.
        video = torch.arange(42).float().view(1, 1, 42, 1, 1).expand(1, 24, 42, 4, 6) + 1000 * clip
        audio = torch.arange(235).float().view(1, 1, 1, 235).expand(1, 32, 2, 235) + 1000 * clip
        return {"samples": NestedTensor((video.clone(), audio.clone()))}

    def song_cut(self, clip):
        return {"waveform": torch.full((1, 2, round(5.88 * SR)), float(clip)), "sample_rate": SR}

    def test_full_chain(self):
        m = self.manager()
        cont = chain_mod.H3ContinueFromLastClip()
        remember = chain_mod.H3RememberClipEnding()
        image = torch.rand(1, 64, 96, 3)
        all_images = []

        for clip in range(3):
            chain, seed, start, text, first = self.chain(m, clip)
            self.assertEqual(seed, 10 + clip)
            self.assertAlmostEqual(start, 7.0 + clip * 4.25)
            self.assertEqual(text, "first" if clip == 0 else "later")
            self.assertEqual(first, clip == 0)

            latent, start_image = cont.continue_clip(chain, self.empty(), "low res", True,
                                                     first_image=image, vae=FakeVAE())
            video, audio = latent["samples"].tensors
            if clip == 0:
                self.assertIs(start_image, image)
                self.assertNotIn("noise_mask", latent)
            else:
                prev = 1000 * (clip - 1)
                # latents 1..11 = the previous clip's last 12 latents (30..41); latent 0 = clip 1's latent 0
                self.assertTrue(torch.equal(video[0, 0, 1:12, 0, 0], torch.arange(31, 42).float() + prev))
                self.assertEqual(video[0, 0, 0, 0, 0].item(), 0.0)
                self.assertTrue(torch.equal(video[0, 0, 12:], torch.zeros(30, 4, 6)))
                self.assertTrue(torch.equal(audio[0, 0, 0, :65], torch.arange(170, 235).float() + prev))
                vm, am = latent["noise_mask"].tensors
                self.assertTrue((vm[0, 0, :12] == 0).all() and (vm[0, 0, 12:] == 1).all())
                self.assertTrue((am[..., :65] == 0).all() and (am[..., 65:] == 1).all())
                self.assertEqual(start_image.shape, (1, 64, 96, 3))
                self.assertAlmostEqual(start_image.mean().item(), 0.0, places=4)

            saved = remember.remember(chain, self.sampled(clip), "low res")[0]
            frames = torch.full((FRAMES, 64, 96, 3), float(clip))
            # A new instance per clip: ComfyUI may not keep node objects between queues.
            images, sound = chain_mod.H3JoinClips().join(chain, frames, self.song_cut(clip), saved)
            self.assertEqual(images.shape[0], FRAMES if clip == 0 else FRAMES - OVERLAP)
            all_images.append(images)

        self.assertTrue(m.has_closed_inputs)
        total = sum(i.shape[0] for i in all_images)
        self.assertEqual(total, 141 + 2 * 102)
        self.assertEqual(sound["waveform"].shape[-1], round(141 / 24 * SR) + 2 * round(102 / 24 * SR))
        self.assertTrue(torch.equal(sound["waveform"][..., -1], torch.full((1, 2), 2.0)))

    def test_continue_a_finished_run(self):
        remember = chain_mod.H3RememberClipEnding()
        m = self.manager()
        for clip in range(3):
            chain = self.chain(m, clip)[0]
            saved = remember.remember(chain, self.sampled(clip), "low res")[0]
            chain_mod.H3JoinClips().join(chain, torch.zeros(FRAMES, 8, 8, 3), self.song_cut(clip), saved)

        m = self.manager()
        cont = chain_mod.H3ContinueFromLastClip()
        for step in range(2):
            chain, seed, start, text, first = self.chain(m, step, clips=2, clips_already_made=3)
            clip = 3 + step
            self.assertEqual((chain["clip"], seed, first, text), (clip, 10 + clip, False, "later"))
            self.assertAlmostEqual(start, 7.0 + clip * 4.25)
            latent = cont.continue_clip(chain, self.empty(), "low res", True)[0]
            self.assertEqual(latent["samples"].tensors[0][0, 0, 1, 0, 0].item(), 31.0 + 1000 * (clip - 1))
            saved = remember.remember(chain, self.sampled(clip), "low res")[0]
            images, sound = chain_mod.H3JoinClips().join(chain, torch.zeros(FRAMES, 8, 8, 3), self.song_cut(clip), saved)
            self.assertEqual(images.shape[0], FRAMES - OVERLAP)
        # Only the new clips' sound, so it lines up with the new video file.
        self.assertTrue(m.has_closed_inputs)
        self.assertEqual(sound["waveform"].shape[-1], 2 * round(102 / 24 * SR))
        self.assertEqual(sound["waveform"][..., 0].tolist(), [[3.0, 3.0]])

    def test_keep_look_off_and_no_vae(self):
        m = self.manager()
        cont, remember = chain_mod.H3ContinueFromLastClip(), chain_mod.H3RememberClipEnding()
        chain = self.chain(m, 0)[0]
        remember.remember(chain, self.sampled(0), "hi")
        chain = self.chain(m, 1)[0]
        latent, start = cont.continue_clip(chain, self.empty(), "hi", False)
        self.assertEqual(latent["samples"].tensors[0][0, 0, 0, 0, 0].item(), 30.0)
        self.assertIsInstance(start, ExecutionBlocker)

    def test_rolling_keystone(self):
        class VAE:
            # layout = gradient direction (rises for even clips, falls for odd), look = red offset 0.1 per clip
            def decode(self, video):
                b, _, t, h, w = video.shape
                code = video[:, :1, :1].mean().item()
                clip = int(code // 1000) if code < 9000 else int(code - 9000)
                ramp = torch.linspace(0.2, 0.6, w * 64)  # 64x so the 48 px edge bands stay at the sides
                frame = (ramp if clip % 2 == 0 else ramp.flip(0)).view(1, 1, -1, 1).expand(1, h * 64, w * 64, 3).clone()
                frame += 0.05 * torch.rand(frame.shape, generator=torch.Generator().manual_seed(0))  # the same texture, so colours are not all equal
                frame[..., 0] += 0.1 * clip
                return frame.unsqueeze(1).expand(b, 1 + 4 * (t - 1), -1, -1, -1).clone()

            def encode(self, frames):
                # layout (1 = rises left to right) in channel 0, red minus blue in channel 1
                f = frames[0]
                out = torch.zeros(1, 24, 1, 4, 6)
                q = f.shape[1] // 4
                out[:, 0] = float(f[:, -q, 1].mean() > f[:, q, 1].mean())
                out[:, 1] = (f[..., 0] - f[..., 2]).mean()
                return out
        m = self.manager()
        cont, remember = chain_mod.H3ContinueFromLastClip(), chain_mod.H3RememberClipEnding()
        keystones = []
        for clip in range(5):
            chain = self.chain(m, clip, clips=5)[0]
            if clip:
                latent = cont.continue_clip(chain, self.empty(), "roll", True)[0]
                k = latent["samples"].tensors[0][0, :2, 0, 0, 0]
                keystones.append((k[0].item(), round(k[1].item(), 3)))
            remember.remember(chain, self.sampled(clip), "roll", keystone="last frame", vae=VAE(), refresh_keystone_every=3)
        # clips 2-4 keep clip 1's keystone (rising, no red tint); clip 5 gets clip 4's own keystone (falling, red +0.3)
        self.assertEqual(keystones[:3], [(1.0, 0.0)] * 3)
        self.assertEqual(keystones[3][0], 0.0)
        self.assertAlmostEqual(keystones[3][1], 0.3, places=1)

    def test_clean_edges_removes_edge_tint(self):
        image = torch.full((1, 256, 320, 3), 0.4)
        image[..., 128:, :, :] = 0.6  # a real horizontal edge in the picture must stay
        image[:, :, -16:, 0] += 0.3  # orange-ish tint in the outer 16 columns
        out = chain_mod._clean_edges(image)
        self.assertLess((out[:, 60:100, -16:, 0] - 0.4).abs().mean().item(), 0.02)
        self.assertTrue(torch.equal(out[:, 100:156, 100:220], image[:, 100:156, 100:220]))
        self.assertAlmostEqual(out[0, 200, 160, 1].item(), 0.6, places=5)

    def test_clean_edges_matches_edge_colour_strength(self):
        image = torch.full((1, 256, 320, 3), 0.5)
        image[:, :128, :, 2] = 0.6  # blue-ish sky
        image[:, 128:, :, 0] = 0.6  # orange-ish ground
        image[:, :128, -16:, 2] += 0.2  # the edge gets bluer ...
        image[:, 128:, -16:, 0] += 0.2  # ... and more orange
        out = chain_mod._clean_edges(image)
        def chroma(x):
            return (x.max(-1).values - x.min(-1).values).mean().item()
        self.assertLess(abs(chroma(out[:, 20:100, -16:]) - chroma(image[:, 20:100, 100:200])), 0.02)
        self.assertLess(abs(chroma(out[:, 160:240, -16:]) - chroma(image[:, 160:240, 100:200])), 0.02)

    def test_clean_edges_refills_border_marks(self):
        image = torch.full((1, 256, 320, 3), 0.5)
        image[:, 3:7, 50:270, :] = 0.0  # a dark mark along the top border
        out = chain_mod._clean_edges(image)
        self.assertLess((out[:, :16, 50:270] - 0.5).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(out[:, 100:156, 100:220], image[:, 100:156, 100:220]))

    def test_clip_1_clears_old_endings(self):
        m = self.manager()
        remember = chain_mod.H3RememberClipEnding()
        for clip in range(3):
            remember.remember(self.chain(m, clip)[0], self.sampled(clip), "a")
        remember.remember(self.chain(self.manager(), 0)[0], self.sampled(0), "a")
        folder = os.path.join(self.tmp, "h3_chain", "a")
        self.assertEqual(os.listdir(folder), ["clip_0000.latent"])

    def test_after_collects_both_saves(self):
        m = self.manager()
        chain = self.chain(m, 0)[0]
        remember = chain_mod.H3RememberClipEnding()
        lo = remember.remember(chain, self.sampled(0), "low res")[0]
        both = remember.remember(chain, self.sampled(0), "high res", after=lo)[0]
        self.assertEqual(len(both), 2)

    def test_errors(self):
        m = self.manager()
        cont = chain_mod.H3ContinueFromLastClip()
        self.chain(m, 0)
        chain = self.chain(m, 1)[0]
        with self.assertRaisesRegex(ValueError, "no saved ending"):
            cont.continue_clip(chain, self.empty(), "missing", True)
        with self.assertRaisesRegex(ValueError, "overlap_frames"):
            self.chain(self.manager(), 0, overlap_frames=40)
        chain_mod.H3RememberClipEnding().remember(self.chain(self.manager(), 0)[0], self.sampled(0), "x")
        m = self.manager()
        self.chain(m, 0)
        chain = self.chain(m, 1)[0]
        bigger = {"samples": NestedTensor((torch.zeros(1, 24, 42, 8, 12), torch.zeros(1, 32, 2, 235)))}
        with self.assertRaisesRegex(ValueError, "differ in size"):
            cont.continue_clip(chain, bigger, "x", True)

    def test_one_prompt_for_all_clips(self):
        m = self.manager()
        self.chain(m, 0, later_prompt=None)
        self.assertEqual(self.chain(m, 1, later_prompt=None)[3], "first")

    def test_story_arc_stages(self):
        stages = {n: [chain_mod._arc_stage(k, n) for k in range(n)] for n in (1, 2, 3, 4, 6)}
        self.assertEqual(stages[1], ["intro"])
        self.assertEqual(stages[2], ["intro", "resolution"])
        self.assertEqual(stages[3], ["intro", "climax", "resolution"])
        self.assertEqual(stages[4], ["intro", "rising action", "climax", "resolution"])
        self.assertEqual(stages[6], ["intro", "rising action", "rising action", "conflict", "climax", "resolution"])
        m = self.manager()
        chain = self.chain(m, 1, clips=4, clips_already_made=1)[0]   # clip 3 of 5
        beat, stage = chain_mod.H3StoryArc().beat(chain, "i", "r", "c", "cl", "res")
        self.assertEqual((beat, stage), ("STORY ARC: clip 3 of 5, CONFLICT. c", "conflict"))

    def test_swap_unsampled_context(self):
        m = self.manager()
        cont, remember = chain_mod.H3ContinueFromLastClip(), chain_mod.H3RememberClipEnding()
        remember.remember(self.chain(m, 0)[0], self.sampled(0), "swap")
        chain = self.chain(m, 1)[0]
        latent = cont.continue_clip(chain, self.empty(), "swap", False)[0]
        clean_video, clean_audio = latent["samples"].tensors
        # the first half returns locked latents scaled by 1 / (1 - 0.8)
        first = {"samples": NestedTensor((clean_video * 5 + 0.5, clean_audio * 5)), "noise_mask": latent["noise_mask"]}
        unsampled = {"samples": NestedTensor((torch.full((1, 24, 42, 4, 6), 7.0), clean_audio))}
        out = chain_mod.H3SwapUnsampledContext().swap(latent, first, unsampled)[0]
        video, audio = out["samples"].tensors
        mask = out["noise_mask"].tensors[0][0, 0, :, 0, 0]
        self.assertTrue(torch.equal(video[:, :, 0], clean_video[:, :, 0]))
        self.assertTrue(torch.equal(video[:, :, 11], clean_video[:, :, 11]))
        self.assertTrue((video[:, :, 1:11] == 7.0).all())
        self.assertTrue(torch.equal(video[:, :, 12:], clean_video[:, :, 12:] * 5 + 0.5))
        self.assertTrue(torch.equal(audio[..., :65], clean_audio[..., :65]))
        self.assertEqual(mask[:13].tolist(), [0.0] + [1.0] * 10 + [0.0, 1.0])
        first_clip = self.empty()
        self.assertIs(chain_mod.H3SwapUnsampledContext().swap(first_clip, first, unsampled)[0], first)
        # keep the last 17-frame group (latents 7-11) locked for the Join Clips cut
        out = chain_mod.H3SwapUnsampledContext().swap(latent, first, unsampled, keep_join_latents=5)[0]
        video = out["samples"].tensors[0]
        self.assertTrue((video[:, :, 1:7] == 7.0).all())
        self.assertTrue(torch.equal(video[:, :, 7:12], clean_video[:, :, 7:12]))
        self.assertEqual(out["noise_mask"].tensors[0][0, 0, :13, 0, 0].tolist(), [0.0] + [1.0] * 6 + [0.0] * 5 + [1.0])

    def test_join_matches_colour_across_the_join(self):
        m = self.manager()
        gen = torch.Generator().manual_seed(0)
        first = torch.rand(FRAMES, 8, 8, 3, generator=gen) * 0.4 + 0.3
        new = torch.rand(FRAMES - OVERLAP, 8, 8, 3, generator=gen) * 0.4 + 0.3
        new[:4] = first[-4:]  # the picture holds across the join
        # Clip 2 has a colour step. Its copied frames play no part in the match.
        step = new * torch.tensor([0.8, 0.9, 0.7]) + torch.tensor([0.05, 0.0, 0.1])
        second = torch.cat((torch.zeros(OVERLAP, 8, 8, 3), step))
        for clip, frames in enumerate((first, second)):
            chain = self.chain(m, clip)[0]
            saved = chain_mod.H3RememberClipEnding().remember(chain, self.sampled(clip), "low res")[0]
            images, _ = chain_mod.H3JoinClips().join(chain, frames, self.song_cut(clip), saved, 20)
        self.assertEqual(images.shape[0], FRAMES - OVERLAP)
        self.assertTrue(torch.allclose(images[0], new[0], atol=1e-4))
        self.assertTrue(torch.equal(images[20:], step[20:]))
        self.assertTrue(torch.allclose(images[10], torch.lerp(step[10], new[10], 0.5), atol=1e-4))

    def test_crossfade_at_end_of_previous_cut(self):
        m = self.manager()
        # Frame value = time; clip 2 starts 102 frames later and is brighter by 0.5.
        first = (torch.arange(FRAMES).float() / 1000).view(-1, 1, 1, 1).expand(-1, 2, 2, 3)
        second = first + 0.102 + 0.5
        out = []
        for clip, frames in enumerate((first, second)):
            chain = self.chain(m, clip, clips=2)[0]
            saved = chain_mod.H3RememberClipEnding().remember(chain, self.sampled(clip), "low res")[0]
            out.append(chain_mod.H3JoinClips().join(chain, frames, self.song_cut(clip), saved,
                                                    cut="end of previous", crossfade_frames=6, cut_frame=30)[0])
        a, b = out
        cut = FRAMES - OVERLAP + 30
        self.assertEqual(a.shape[0], cut)
        # The fade starts from the frame cut off clip 1 at the same moment and ends on clip 2.
        before = first[cut:cut + 6]
        weight = torch.linspace(1.0, 0.0, 8)[1:-1].view(-1, 1, 1, 1)
        self.assertTrue(torch.allclose(b[:6], torch.lerp(second[30:36], before, weight), atol=1e-3))
        self.assertTrue(torch.equal(b[6:], second[36:]))

    def test_pin_first_frame_from_latent(self):
        m = self.manager()
        remember = chain_mod.H3RememberClipEnding()
        remember.remember(self.chain(m, 0)[0], self.sampled(0), "pin")
        latent = chain_mod.H3ContinueFromLastClip().continue_clip(self.chain(m, 1)[0], self.empty(), "pin", False)[0]
        guide = torch.full((1, 24, 1, 4, 6), -3.0, dtype=torch.float16)
        later = {"latent": torch.zeros(1, 24, 1, 4, 6), "resolved_frame_index": 40}
        positive = [[torch.zeros(1, 2), {"minimax_keyframes": [{"latent": guide, "resolved_frame_index": 0}, later]}]]
        out = chain_mod.H3PinFirstFrameFromLatent().pin(positive, latent)[0]
        kf = out[0][1]["minimax_keyframes"]
        self.assertTrue(torch.equal(kf[0]["latent"], latent["samples"].tensors[0][:, :, :1].half()))
        self.assertEqual(kf[0]["latent"].dtype, torch.float16)
        self.assertIs(kf[1], later)
        self.assertIs(positive[0][1]["minimax_keyframes"][0]["latent"], guide)
        # clip 1 has no locked frames, so the guide stays the start picture
        self.assertIs(chain_mod.H3PinFirstFrameFromLatent().pin(positive, self.empty())[0], positive)
        # Reference to Video conditioning has no guide: the pin adds one, and clip 1 stays as it is
        ref = [[torch.zeros(1, 2), {"minimax_refs": []}]]
        kf = chain_mod.H3PinFirstFrameFromLatent().pin(ref, latent)[0][0][1]["minimax_keyframes"]
        self.assertEqual([k["resolved_frame_index"] for k in kf], [0])
        self.assertTrue(torch.equal(kf[0]["latent"], latent["samples"].tensors[0][:, :, :1]))
        self.assertNotIn("minimax_keyframes", ref[0][1])
        self.assertIs(chain_mod.H3PinFirstFrameFromLatent().pin(ref, self.empty())[0], ref)

    def test_window_prompts_join_one_cond_per_clip(self):
        calls = []

        def execute(**kw):
            calls.append(kw)
            return SimpleNamespace(result=([[torch.zeros(1), {"text": kw["prompt"]}]], None))

        old = chain_mod.MiniMaxH3ReferenceToVideo.execute
        chain_mod.MiniMaxH3ReferenceToVideo.execute = execute
        try:
            image = torch.zeros(1, 8, 8, 3)
            out = chain_mod.H3WindowPrompts().encode("clip", "vae", image, "one\n=====\ntwo \n=====\nthree", 1920, 1088)[0]
        finally:
            chain_mod.MiniMaxH3ReferenceToVideo.execute = old
        self.assertEqual([d["text"] for _, d in out], ["one", "two", "three"])
        # only the clips the video has, so Context Windows maps window k to prompt k
        chain_mod.MiniMaxH3ReferenceToVideo.execute = execute
        try:
            two = chain_mod.H3WindowPrompts().encode("clip", "vae", image, "one\n=====\ntwo\n=====\nthree", 1920, 1088, clips=2)[0]
            with self.assertRaises(ValueError):
                chain_mod.H3WindowPrompts().encode("clip", "vae", image, "one", 1920, 1088, clips=2)
        finally:
            chain_mod.MiniMaxH3ReferenceToVideo.execute = old
        self.assertEqual([d["text"] for _, d in two], ["one", "two"])
        self.assertTrue(all(c["ref_images"]["ref_image_0"] is image and c["width"] == 1920 for c in calls))

    def test_decode_long_video_parts_join_exactly(self):
        # a fake H3 VAE: latent i decodes to 1 frame (i % 5 == 0) or 4 frames, each frame holding the value i / 40
        class VAE:
            def decode(self, latent):
                idx = latent[0, 0, :, 0, 0]
                frames = [torch.full((1, 32, 32, 3), i / 40) for i in idx.tolist() for _ in range(1 if int(i) % 5 == 0 else 4)]
                return torch.cat(frames)[None]

        total = 37
        latent = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1, 1).expand(1, 1, total, 2, 2).contiguous()
        written = []

        class Writer:
            returncode = 0

            def __init__(self, cmd, stdin):
                self.stdin = SimpleNamespace(write=written.append, close=lambda: None)

            def wait(self):
                pass

        old = chain_mod.subprocess.Popen
        chain_mod.subprocess.Popen = Writer
        try:
            ui = chain_mod.H3DecodeLongVideo().decode({"samples": latent}, VAE(), "h3_chain/t", 24.0, 10, 12)["ui"]
        finally:
            chain_mod.subprocess.Popen = old
        got = torch.frombuffer(bytearray(b"".join(written)), dtype=torch.uint8).view(-1, 32, 32, 3)[:, 0, 0, 0]
        full = VAE().decode(latent)[0][:, 0, 0, 0]
        self.assertTrue(torch.equal(got, (full * 255 + 0.5).to(torch.uint8)))
        self.assertTrue(ui["images"][0]["filename"].endswith(".mp4"))

    def test_decode_long_video_sound_shorter_than_picture(self):
        # real ffmpeg: a sound shorter than the video used to end the mp4 early and break the pipe
        class VAE:
            def decode(self, latent):
                return torch.full((1, sum(1 if k % 5 == 0 else 4 for k in range(latent.shape[2])), 32, 32, 3), 0.5)

        latent = torch.zeros(1, 1, 20, 2, 2)  # 68 frames
        audio = {"waveform": torch.zeros(1, 2, 24000), "sample_rate": 48000}  # 0.5 s = 12 frames
        ui = chain_mod.H3DecodeLongVideo().decode({"samples": latent}, VAE(), "h3_chain/t", 24.0, 10, 12, audio=audio)["ui"]
        path = os.path.join(self.tmp, "h3_chain", ui["images"][0]["filename"])
        frames = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries",
                                 "stream=nb_read_frames", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
        self.assertEqual(int(frames), 68)
        self.assertEqual(os.listdir(os.path.dirname(path)), [ui["images"][0]["filename"]])


if __name__ == "__main__":
    unittest.main()
