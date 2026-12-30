"""Plain-English MiniMax H3 chain: Video Chain, Continue From Last Clip,
Remember Clip Ending and Join Clips.

One VHS Meta Batch Manager runs the graph once per clip. Clip 1 is a normal
generation. Every later clip copies the last `overlap` frames of the clip
before it into its own start, locked with noise mask 0, so it carries on
exactly where that clip ended. Join Clips drops the copied frames again and
keeps every clip's sound for the final mux.

The `chain` wire carries the clip number and the overlap from Video Chain to
the other three nodes, so the overlap is set in one place. Endings are saved
per name under output/h3_chain/<name>/, so a two-pass graph uses one name per
pass (e.g. "low res" and "high res").
"""

import json
import logging
import os
import shutil
import subprocess

import torch
import safetensors.torch

import comfy.utils
import folder_paths
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import InputImpl
from comfy_execution.graph import ExecutionBlocker
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

from .h3_chain_batch import H3ChainStep
from .h3_keystone_graft import MiniMaxH3KeystoneGraft
from ..utils import safe_paths
from ..utils.for_next_time import sanitize_slot

FPS = 24
AUDIO_HZ = 40


def _video_steps(frames):
    # H3 video latents cover 1, 4, 4, 4, 4 frames, so a 17k+5 frame run is 5k+2 latents.
    return 2 + 5 * ((frames - 5) // 17)


def _audio_steps(frames):
    return round(frames / FPS * AUDIO_HZ)


def _ending_path(name, clip):
    return os.path.join(folder_paths.get_output_directory(), "h3_chain",
                        sanitize_slot(name), "clip_%04d.latent" % clip)


def _read_small(path):
    # Read into memory, not memory-mapped: Windows cannot overwrite a file that a live mapping still holds.
    with open(path, "rb") as f:
        return safetensors.torch.load(f.read())


def _streams(latent, who):
    samples = latent["samples"]
    if not isinstance(samples, NestedTensor):
        raise ValueError("%s: this is not a MiniMax H3 AV latent." % who)
    return samples.tensors


class H3VideoChain:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Video Chain"
    RETURN_TYPES = ("H3_CHAIN", "INT", "FLOAT", "STRING", "BOOLEAN")
    RETURN_NAMES = ("chain", "seed", "song_start", "prompt", "is_first_clip")
    OUTPUT_TOOLTIPS = (
        "Connect to Continue From Last Clip, Remember Clip Ending and Join Clips.",
        "A new seed for each clip. Connect to RandomNoise.",
        "Where this clip starts in the song, in seconds. Connect to Trim Audio Duration start_index.",
        "first_prompt on clip 1, later_prompt on every other clip.",
        "True on clip 1 only.",
    )
    FUNCTION = "run"
    DESCRIPTION = ("Makes a video from several H3 clips with one queue. Connect a VHS Meta "
                   "Batch Manager, set how many clips, and queue once. Every clip after the "
                   "first continues where the clip before it ended.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "meta_batch": ("VHS_BatchManager", {"forceInput": True,
                    "tooltip": "VHS Meta Batch Manager. Its frames_per_batch is the length of every clip."}),
                "clips": ("INT", {"default": 4, "min": 1, "max": 1000,
                    "tooltip": "How many clips this run makes."}),
                "seed": ("INT", {"default": 987654321, "min": 0, "max": 0xffffffffffffffff,
                    "tooltip": "Seed of clip 1. Each later clip adds 1."}),
                "overlap_frames": ("INT", {"default": 39, "min": 39, "max": 9999, "step": 51,
                    "tooltip": "Frames each clip copies from the end of the clip before it. "
                               "39, 90, 141, ... are the lengths where H3 video and audio line up."}),
                "song_offset": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01,
                    "tooltip": "Where clip 1 starts in the song, in seconds."}),
            },
            "optional": {
                "first_prompt": ("STRING", {"forceInput": True, "tooltip": "Prompt for clip 1."}),
                "later_prompt": ("STRING", {"forceInput": True,
                    "tooltip": "Prompt for every later clip. Leave empty to use first_prompt for all clips."}),
                "clips_already_made": ("INT", {"default": 0, "min": 0, "max": 1000,
                    "tooltip": "0 starts a new video. To add clips to the last run, set how many clips "
                               "it made; this run then continues from its last clip. Keep every "
                               "other setting the same."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, meta_batch, clips, seed, overlap_frames, song_offset, prompt, unique_id,
            first_prompt=None, later_prompt=None, clips_already_made=0):
        frames = meta_batch.frames_per_batch
        if (overlap_frames - 39) % 51 or overlap_frames >= frames:
            raise ValueError("Video Chain: overlap_frames must be 39, 90, 141, ... and shorter "
                             "than a clip (%d frames)." % frames)
        step = H3ChainStep().advance(meta_batch, clips - 1, seed, prompt, unique_id, primer_pass=True)[0]
        clip = clips_already_made + step
        first = clip == 0
        seed = (seed + clip) % (1 << 64)
        chain = {"clip": clip, "first_clip": clips_already_made, "clips": clips_already_made + clips,
                 "overlap": overlap_frames, "manager": meta_batch}
        start = song_offset + clip * (frames - overlap_frames) / FPS
        text = first_prompt if first or later_prompt is None else later_prompt
        return (chain, seed, start, ExecutionBlocker(None) if text is None else text, first)


STAGES = ("intro", "rising action", "conflict", "climax", "resolution")


def _arc_stage(clip, clips):
    # First clip is the intro, the last the resolution, the one before it the climax;
    # the clips between are split into rising action, then conflict.
    if clip == 0:
        return "intro"
    if clip == clips - 1:
        return "resolution"
    if clip == clips - 2:
        return "climax"
    middle = clips - 3
    return "rising action" if clip - 1 < (middle + 1) // 2 else "conflict"


class H3StoryArc:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Story Arc"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("beat", "stage")
    OUTPUT_TOOLTIPS = (
        "Where this clip sits in the story, with that stage's text. Add it to the Codex brief.",
        "The stage name only: intro, rising action, conflict, climax or resolution.",
    )
    FUNCTION = "beat"
    DESCRIPTION = ("Gives each clip of a Video Chain its place in a five-part story arc: clip 1 is the "
                   "intro, the last clip the resolution, the one before it the climax, and the clips "
                   "between are rising action, then conflict.")

    @classmethod
    def INPUT_TYPES(cls):
        text = lambda default, tip: ("STRING", {"default": default, "multiline": True, "tooltip": tip})
        return {
            "required": {
                "chain": ("H3_CHAIN", {"tooltip": "From Video Chain."}),
                "intro": text("Introduce the character, the place and the mood. Plant one strange detail.",
                              "Text for clip 1."),
                "rising_action": text("Something unexpected happens and the tension grows. Raise one question.",
                                      "Text for the clips after the intro."),
                "conflict": text("The threat becomes real and the character must act. Push the danger closer.",
                                 "Text for the clips between rising action and the climax."),
                "climax": text("The peak: the biggest, most intense moment of the story.",
                               "Text for the clip before the last."),
                "resolution": text("The aftermath. Show what changed, and end on a strong final image.",
                                   "Text for the last clip."),
            },
        }

    def beat(self, chain, intro, rising_action, conflict, climax, resolution):
        clip, clips = chain["clip"], chain["clips"]
        stage = _arc_stage(clip, clips)
        text = dict(zip(STAGES, (intro, rising_action, conflict, climax, resolution)))[stage]
        return ("STORY ARC: clip %d of %d, %s. %s" % (clip + 1, clips, stage.upper(), text), stage)


class H3ContinueFromLastClip:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Continue From Last Clip"
    RETURN_TYPES = ("LATENT", "IMAGE")
    RETURN_NAMES = ("latent", "start_image")
    OUTPUT_TOOLTIPS = (
        "Latent for the sampler. Clip 1: unchanged. Later clips: starts with the end of the clip before.",
        "first_image on clip 1, the first copied frame on later clips. Connect to first_frame of MiniMax H3 Image to Video.",
    )
    FUNCTION = "continue_clip"
    DESCRIPTION = ("On clip 1 this does nothing. On every later clip it copies the saved end "
                   "of the clip before into the start of this latent and locks it, so the "
                   "video carries on without a jump.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": ("H3_CHAIN", {"tooltip": "From Video Chain."}),
                "latent": ("LATENT", {"tooltip": "This clip's latent before sampling: an empty H3 "
                                                 "AV latent, or the upscaled latent in a second pass."}),
                "name": ("STRING", {"default": "low res",
                    "tooltip": "Same name as on Remember Clip Ending. Use one name per pass size."}),
                "keep_look_of_clip_1": ("BOOLEAN", {"default": True,
                    "tooltip": "Copies the first frame of clip 1 into the hidden first frame of every "
                               "clip, so colours and faces drift less over a long chain. "
                               "The frame is cut away again, so it never shows."}),
            },
            "optional": {
                "hold_audio": ("BOOLEAN", {"default": True,
                    "tooltip": "Copy and lock the sound of the overlap too. Off: every clip makes its own "
                               "sound, so nothing is copied from clip to clip and speech cannot slowly "
                               "degrade down a long chain, but the sound can change at each join."}),
                "first_image": ("IMAGE", {"tooltip": "Start image of clip 1."}),
                "vae": ("VAE", {"tooltip": "Video VAE. Needed only for start_image on later clips."}),
            },
        }

    def continue_clip(self, chain, latent, name, keep_look_of_clip_1, hold_audio=True, first_image=None, vae=None):
        if chain["clip"] == 0:
            return (latent, ExecutionBlocker(None) if first_image is None else first_image)

        who = "Continue From Last Clip"
        path = _ending_path(name, chain["clip"] - 1)
        if not os.path.isfile(path):
            raise ValueError("%s: no saved ending at %s. Use the same name on Remember Clip "
                             "Ending, and queue a fresh run." % (who, path))
        data = safetensors.torch.load_file(path, device="cpu")
        src_video, src_audio = data["video"], data["audio"]
        video, audio = _streams(latent, who)
        n = chain["overlap"]
        v_n, a_n = _video_steps(n), _audio_steps(n)
        if src_video.shape[2] < v_n or v_n >= video.shape[2] or a_n >= audio.shape[-1]:
            raise ValueError("%s: the overlap of %d frames does not fit this clip or the saved "
                             "ending." % (who, n))
        if src_video.shape[1:2] + src_video.shape[3:] != video.shape[1:2] + video.shape[3:]:
            raise ValueError("%s: saved ending %s and this latent %s differ in size. Use one "
                             "name per pass size." % (who, tuple(src_video.shape), tuple(video.shape)))

        video = video.clone()
        audio = audio.clone()
        video[:, :, :v_n] = src_video[:, :, -v_n:].to(video)
        video_mask = torch.ones((1, 1) + video.shape[2:], device=video.device)
        audio_mask = torch.ones((1, 1) + audio.shape[2:], device=audio.device)
        video_mask[:, :, :v_n] = 0.0
        if hold_audio:
            audio[..., :a_n] = src_audio[..., -a_n:].to(audio)
            audio_mask[..., :a_n] = 0.0
        out = latent.copy()
        out["samples"] = NestedTensor((video, audio))
        out["noise_mask"] = NestedTensor((video_mask, audio_mask))

        if keep_look_of_clip_1:
            # the newest keystone: clip 1's, or a later one saved by refresh_keystone_every
            for k in range(chain["clip"] - 1, -1, -1):
                first = safetensors.torch.load_file(_ending_path(name, k), device="cpu")
                if "first_video" in first:
                    break
            out = MiniMaxH3KeystoneGraft().graft(out, {"samples": [first["first_video"], first["audio"]]}, 0, 0.0)[0]

        if vae is None:
            start = ExecutionBlocker("%s: connect the video VAE to get start_image on later clips." % who)
        else:
            # The first two latents decode to five frames; the first one is the start image.
            start = vae.decode(out["samples"].tensors[0][:, :, :2])
            start = start.reshape(-1, *start.shape[-3:])[:1]
        logging.info("[Video Chain] clip %d continues from %s (%d frames)", chain["clip"] + 1, path, n)
        return (out, start)


class _HeldNoise:
    """Sampler noise with the held latents swapped for noise unsampled from the clip before."""

    def __init__(self, noise, held):
        self.seed = noise.seed
        self.noise = noise
        self.held = held

    def generate_noise(self, input_latent):
        video, audio = self.noise.generate_noise(input_latent).unbind()
        video = video.clone()
        n = self.held.shape[2]
        held = self.held.to(video)
        # Unsampling a few-step model gives weak noise (std ~0.55). Fill the missing
        # variance with the fresh noise, so H3 still reads these rows as fully noised.
        std = held.std(dim=(0, 1, 3, 4), keepdim=True).clamp(max=1.0)
        video[:, :, :n] = held + (1.0 - std * std).sqrt() * video[:, :, :n]
        return NestedTensor((video, audio))


class H3ContextNoise:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Context Noise"
    RETURN_TYPES = ("LATENT", "NOISE")
    RETURN_NAMES = ("latent", "noise")
    OUTPUT_TOOLTIPS = (
        "Latent for the sampler, with the copied frames partly open to the noise.",
        "Noise for the sampler. With unsampled connected, the copied frames start from their own unsampled noise.",
    )
    FUNCTION = "open_context"
    DESCRIPTION = ("Put between Continue From Last Clip and the sampler. The copied frames get some "
                   "of the noise at every step, most at the start and none at the join, so H3 "
                   "continues them without copying their flaws. Clip 1 passes through.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "From Continue From Last Clip."}),
                "noise": ("NOISE", {"tooltip": "The sampler's noise, e.g. Random Noise."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Noise on the second copied latent (1 = as much as the new frames). "
                               "It fades to 0 at the join. The first latent always stays locked."}),
                "fade": (["linear", "ease"], {"default": "linear",
                    "tooltip": "ease falls faster, so more of the copied frames stay close to locked."}),
            },
            "optional": {
                "unsampled": ("LATENT", {"lazy": True,
                    "tooltip": "The clip before, sampled back with unsample_sigmas (e.g. from Take from "
                               "Last Time). The copied frames then start from noise that leads back to them."}),
                "unsample_sigmas": ("SIGMAS", {
                    "tooltip": "The rising sigmas that made unsampled. Connect both or neither. "
                               "The last sigma must be below 1."}),
            },
        }

    @staticmethod
    def _held(latent):
        mask = latent.get("noise_mask")
        if mask is None:
            return 0
        video_mask = mask.tensors[0]
        held = 0
        while held < video_mask.shape[2] and video_mask[:, :, held].max() < 0.5:
            held += 1
        return held

    def check_lazy_status(self, latent, noise, strength, fade, unsampled=None, unsample_sigmas=None):
        # unsampled is read only with unsample_sigmas connected, so it can stay unconnected
        need = unsample_sigmas is not None and strength > 0 and self._held(latent) > 2
        return ["unsampled"] if need else []

    def open_context(self, latent, noise, strength, fade, unsampled=None, unsample_sigmas=None):
        held = self._held(latent)
        if held <= 2 or strength <= 0:
            return (latent, noise)

        video_mask, audio_mask = latent["noise_mask"].tensors
        video_mask = video_mask.clone()
        ramp = held - 2  # latent 0 stays locked, the last held latent is the join and stays locked
        values = []
        for i in range(ramp):
            w = 1.0 - i / ramp
            m = strength * (w if fade == "linear" else w * w)
            video_mask[:, :, i + 1] = m
            values.append(round(m, 3))
        out = latent.copy()
        out["noise_mask"] = NestedTensor((video_mask, audio_mask))

        if unsampled is not None and unsample_sigmas is not None:
            s = float(unsample_sigmas[-1])
            if not 0.0 < s < 1.0:
                raise ValueError("Context Noise: unsample_sigmas must end between 0 and 1, not %g. "
                                 "Split off the last sigma of the flipped schedule." % s)
            # The sampler returns x_s / (1 - s) with x_s = s * n + (1 - s) * x0, so n = (1 - s) / s * (out - x0).
            x0 = latent["samples"].tensors[0][:, :, :held]
            back = unsampled["samples"].tensors[0][:, :, -held:].to(x0)
            noise = _HeldNoise(noise, (1.0 - s) / s * (back - x0))
        logging.info("[Video Chain] context noise on copied latents 1-%d: %s%s", ramp, values,
                     " (unsampled)" if isinstance(noise, _HeldNoise) else "")
        return (out, noise)


class H3SwapUnsampledContext:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Swap In Unsampled Context"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Latent for the second half of the sampling (no added noise).",)
    FUNCTION = "swap"
    DESCRIPTION = ("Split unsample/resample for chained clips. Sample the first half of the steps with "
                   "the copied frames locked, then this puts the clip before, unsampled to the same "
                   "sigma, into the copied frames and opens them. The second half then denoises them "
                   "from their own unsampled state. The first latent and the join stay locked. "
                   "On clip 1 only locked latents (e.g. a pinned sound) are put back.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "From Continue From Last Clip (before sampling)."}),
                "sampled": ("LATENT", {"tooltip": "The first half: the sampler run from the top sigma to the split sigma."}),
                "unsampled": ("LATENT", {"tooltip": "The clip before, unsampled from 0 up to the same split sigma "
                                                    "(e.g. Take from Last Time). Ignored on clip 1."}),
            },
            "optional": {
                "keep_join_latents": ("INT", {"default": 1, "min": 0, "max": 11,
                    "tooltip": "How many of the last copied latents stay locked. 5 keeps the last 17-frame group "
                               "(copied frames 22-38) as the clip before made it, so a Join Clips cut there "
                               "shows no re-drawn frame. 0 re-draws every copied latent after the keystone, so "
                               "the clip before's last frames never show after a Join Clips cut at 22."}),
            },
        }

    def swap(self, latent, sampled, unsampled, keep_join_latents=1):
        if latent.get("noise_mask") is None:
            return (sampled,)
        held = H3ContextNoise._held(latent)
        clean_video, clean_audio = latent["samples"].tensors
        video_mask, audio_mask = latent["noise_mask"].tensors
        video, audio = sampled["samples"].tensors
        # a pinned audio stream (SetLatentNoiseMask + LTXVConcatAVLatent) keeps its mask's own shape until sampling
        audio_mask = comfy.utils.reshape_mask(audio_mask, audio.shape)
        # A sampler that stops above sigma 0 returns x / (1 - sigma), which also scales the locked
        # latents. The next sampler reads locked latents as clean, so put the clean ones back.
        video = torch.where(video_mask.to(video.device) == 0, clean_video.to(video), video)
        audio = torch.where(audio_mask.to(audio.device) == 0, clean_audio.to(audio), audio)
        out = sampled.copy()
        if held > keep_join_latents + 1:
            end = held - keep_join_latents
            video[:, :, 1:end] = unsampled["samples"].tensors[0][:, :, -held:][:, :, 1:end].to(video)
            video_mask = video_mask.clone()
            video_mask[:, :, 1:end] = 1.0
            logging.info("[Video Chain] unsampled context swapped into copied latents 1-%d", end - 1)
        out["samples"] = NestedTensor((video, audio))
        out["noise_mask"] = NestedTensor((video_mask, audio_mask))
        return (out,)


class H3RememberClipEnding:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Remember Clip Ending"
    RETURN_TYPES = ("H3_SAVED",)
    RETURN_NAMES = ("saved",)
    OUTPUT_TOOLTIPS = ("Connect to Join Clips, or to after on another Remember Clip Ending.",)
    FUNCTION = "remember"
    OUTPUT_NODE = True
    DESCRIPTION = ("Saves the end of this clip so the next clip can continue from it. "
                   "Clip 1 also clears endings left over from an earlier run.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": ("H3_CHAIN", {"tooltip": "From Video Chain."}),
                "latent": ("LATENT", {"tooltip": "The sampled latent of this clip."}),
                "name": ("STRING", {"default": "low res",
                    "tooltip": "Same name as on Continue From Last Clip."}),
            },
            "optional": {
                "after": ("H3_SAVED", {"tooltip": "saved from another Remember Clip Ending. "
                                                  "Join Clips then waits for both saves."}),
                "keystone": (["first frame", "last frame"], {"default": "first frame",
                    "tooltip": "The frame of clip 1 that keep_look_of_clip_1 copies into every clip. "
                               "last frame: use it when clip 1 opens on a different framing than the "
                               "rest of the video (the keystone pulls each part of the picture toward "
                               "its own part). Needs the vae."}),
                "vae": ("VAE", {"tooltip": "Video VAE. Needed for keystone = last frame and refresh_keystone_every."}),
                "refresh_keystone_every": ("INT", {"default": 0, "min": 0, "max": 100,
                    "tooltip": "Rolling keystone: every this many clips, this clip's last frame becomes the keystone for the "
                               "clips after it. 0 = clip 1's keystone for the whole video. Needs the vae."}),
            },
        }

    def remember(self, chain, latent, name, after=None, keystone="first frame", vae=None, refresh_keystone_every=0):
        video, audio = _streams(latent, "Remember Clip Ending")
        n = chain["overlap"]
        path = _ending_path(name, chain["clip"])
        folder = os.path.dirname(path)
        if chain["clip"] == 0:
            shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
        ending = {
            "video": video[:, :, -_video_steps(n):].detach().cpu().contiguous(),
            "audio": audio[..., -_audio_steps(n):].detach().cpu().contiguous(),
        }
        clip = chain["clip"]
        refresh = clip > 0 and refresh_keystone_every > 0 and clip % refresh_keystone_every == 0
        if clip == 0 or refresh:
            # The keystone for keep_look_of_clip_1: frame 0 of clip 1, or the clip's last frame encoded again as a frame-0 latent.
            if keystone == "last frame" or refresh:
                if vae is None:
                    raise ValueError("Remember Clip Ending: connect the video VAE for keystone = last frame.")
                frames = vae.decode(video)
                last = frames.reshape(-1, *frames.shape[-3:])[-1:]
                if refresh:
                    # a rolling keystone re-pins its own frame edges, so a decoder edge tint would grow clip after clip
                    last = _clean_edges(last)
                first = vae.encode(last)
            else:
                first = video[:, :, :1]
            ending["first_video"] = first.detach().cpu().contiguous()
        comfy.utils.save_torch_file(ending, path)
        return ((after or []) + [path],)


JOIN_LOOK_FRAMES = 4
KEYSTONE_FRAMES = 5
EDGE_BAND = 48
BORDER = 16


def _smooth_rows(x):
    # [N, H, B, C] -> the same, averaged over 65 rows (the slow colour of each column)
    n, h, b, c = x.shape
    y = x.permute(0, 2, 3, 1).reshape(n, b * c, h)
    y = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(y, (32, 32), mode="replicate"), 65, 1)
    return y.reshape(n, b, c, h).permute(0, 3, 1, 2)


def _clean_edges(image):
    """Remove the slow colour tint the decoder leaves in the outer EDGE_BAND columns at the right side of an [N, H, W, C] image.
    The tint is taken as one column profile (its average shape over all rows) times a per-row strength (smoothed over 65 rows),
    so the correction is smooth from column to column and copies no picture detail. Then the colour strength of the band is
    matched to the band inside it. Only the right side, where the tint grows:
    runs that cleaned all four sides grew creases along the top, and per-column corrections left creases in the band."""
    out = image.clone()
    weight = (torch.linspace(0.0, 3.0, EDGE_BAND, device=image.device, dtype=image.dtype)).clamp(max=1.0).view(1, 1, -1, 1)
    outer, inner = out[:, :, -EDGE_BAND:], out[:, :, -2 * EDGE_BAND:-EDGE_BAND]
    tint = inner.mean(2, keepdim=True) - outer                                     # [N, H, B, C]
    profile = tint.mean(1, keepdim=True)                                           # [N, 1, B, C]
    strength = (tint * profile).sum(2, keepdim=True) / (profile * profile).sum(2, keepdim=True).clamp(min=1e-8)
    outer += _smooth_rows(strength.expand_as(tint)) * profile * weight
    # the edge also gets more colourful clip after clip (bluer sky, more orange ground), which a tint shift cannot undo:
    # scale its colour strength down to that of the band inside it, row by row (smoothed)
    grey = outer.mean(-1, keepdim=True)
    colour = outer - grey
    target = _smooth_rows((inner - inner.mean(-1, keepdim=True)).abs().mean(-1, keepdim=True).mean(2, keepdim=True))
    scale = (target / _smooth_rows(colour.abs().mean(-1, keepdim=True)).clamp(min=1e-4)).clamp(max=1.0)
    outer.copy_(grey + colour * (1 + (scale - 1) * weight))
    # the outermost BORDER rows at the top and bottom get a mirror of the rows just inside them, so marks the model draws
    # along those borders (they grow late in long runs) are not copied into the next clips; a refill at the right edge made
    # a streak where the mirror meets the picture, and the tint fix above already covers that side
    out[:, :BORDER] = out[:, BORDER:2 * BORDER].flip(1)
    out[:, -BORDER:] = out[:, -2 * BORDER:-BORDER].flip(1)
    return out


def _colour_look(frames):
    px = frames.reshape(-1, 3).to(device="cpu", dtype=torch.float64)
    return px.mean(dim=0), torch.cov(px.T)


def _matrix_sqrt(m):
    values, vectors = torch.linalg.eigh(m)
    return (vectors * values.clamp(min=1e-12).sqrt()) @ vectors.T


def _match_look(frames, source, target):
    """Move frames whose colour look is `source` (mean, cov) to the `target` look with a full
    colour matrix (Monge-Kantorovich); one gain per channel cannot remove a tint."""
    mean, cov = source
    root = _matrix_sqrt(cov)
    inv = torch.linalg.inv(root)
    matrix = (inv @ _matrix_sqrt(root @ target["cov"] @ root) @ inv).to(frames)
    return ((frames - mean.to(frames)) @ matrix.T + target["mean"].to(frames)).clamp(0.0, 1.0)


class H3JoinClips:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Join Clips"
    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    OUTPUT_TOOLTIPS = (
        "This clip without the copied frames. Connect to VHS Video Combine.",
        "The whole soundtrack on the last clip. Connect to the same VHS Video Combine.",
    )
    FUNCTION = "join"
    OUTPUT_NODE = True
    DESCRIPTION = ("Cuts the copied frames off every clip after the first and keeps each "
                   "clip's sound, so VHS Video Combine gets one continuous video and song.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": ("H3_CHAIN", {"tooltip": "From Video Chain."}),
                "images": ("IMAGE", {"tooltip": "Decoded frames of this clip."}),
                "audio": ("AUDIO", {"tooltip": "Sound of this clip: the song cut or the decoded audio."}),
                "saved": ("H3_SAVED", {"tooltip": "From Remember Clip Ending. The next clip "
                                                  "starts only after the ending is saved."}),
            },
            "optional": {
                "match_colour_frames": ("INT", {"default": 0, "min": 0, "max": 9999,
                    "tooltip": "0 = off. Each clip starts in the colour the clip before ended in "
                               "and fades to its own colour over this many frames. "
                               "Hides a colour step at the join. Try 48."}),
                "hold_clip_1_look": ("BOOLEAN", {"default": False,
                    "tooltip": "Colour-match every later clip to the look of the end of clip 1 (its last "
                               "overlap_frames), after decoding. "
                               "With match_colour_frames the clip starts in the colour the clip before "
                               "ended in and fades to clip 1's look. Stops colour drift without "
                               "changing the latents."}),
                "cut": (["start of next", "end of previous"], {"default": "start of next",
                    "tooltip": "Where the copied overlap is cut. start of next: cut it off the new clip, so the "
                               "join sits where the new clip's copied frames end. end of previous: cut it off "
                               "the clip before and keep the new clip whole, so the change from copied to new "
                               "frames stays inside one decode."}),
                "cut_frame": ("INT", {"default": KEYSTONE_FRAMES, "min": KEYSTONE_FRAMES, "max": 120,
                    "tooltip": "end of previous only: the copied frame of the new clip where the cut sits. "
                               "Later cuts give the new clip more frames to settle on the motion of the clip before."}),
                "crossfade_frames": ("INT", {"default": 0, "min": 0, "max": 24,
                    "tooltip": "end of previous only: fade from the frames cut off the clip before into the "
                               "same moment of the new clip over this many frames, so the cut does not pop."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def join(self, chain, images, audio, saved, match_colour_frames=0, hold_clip_1_look=False, cut="start of next",
             crossfade_frames=0, cut_frame=KEYSTONE_FRAMES):
        clip, manager = chain["clip"], chain["manager"]
        overlap = chain["overlap"]
        if overlap >= images.shape[0]:
            raise ValueError("Join Clips: the clip has %d frames, the overlap is %d." % (images.shape[0], overlap))
        if cut == "end of previous":
            # Frames 0-4 of a continued clip decode clip 1's keystone (keep_look_of_clip_1) and its blend into the
            # copied frames, so the cut sits at least that far into the new clip and that much less off the clip before.
            cut_frame = min(cut_frame, overlap)
            n, tail = (0 if clip == 0 else cut_frame), (0 if clip == chain["clips"] - 1 else overlap - cut_frame)
        else:
            n, tail = (0 if clip == 0 else overlap), 0
        ending = images[-overlap:]
        folder = os.path.dirname(saved[-1])
        fade_path = os.path.join(folder, "cut_fade.safetensors")
        if cut == "end of previous" and crossfade_frames > 0:
            # The new clip's frame n shows the same moment as the clip before's first cut-off frame.
            if clip > 0 and os.path.isfile(fade_path):
                before = _read_small(fade_path)["frames"].to(images)
                k = min(before.shape[0], images.shape[0] - n)
                weight = torch.linspace(1.0, 0.0, k + 2, device=images.device, dtype=images.dtype)[1:-1].view(-1, 1, 1, 1)
                images = torch.cat((images[:n], torch.lerp(images[n:n + k], before[:k], weight), images[n + k:]))
            if tail:
                cut_off = images[images.shape[0] - tail:][:crossfade_frames]
                comfy.utils.save_torch_file({"frames": cut_off.to(device="cpu", dtype=torch.float16).contiguous()}, fade_path)
        images = images[n:images.shape[0] - tail]
        look_path = os.path.join(folder, "join_look.safetensors")
        anchor_path = os.path.join(folder, "clip_1_look.safetensors")
        held = images
        if hold_clip_1_look:
            if clip == 0:
                # the end of clip 1 (the frames clip 2 continues from), not its opening shot
                mean, cov = _colour_look(ending)
                comfy.utils.save_torch_file({"mean": mean, "cov": cov}, anchor_path)
            elif os.path.isfile(anchor_path):
                held = _match_look(images, _colour_look(images), _read_small(anchor_path))
        if match_colour_frames > 0:
            if clip > 0 and os.path.isfile(look_path):
                # The picture hardly changes over a few frames, so the difference between the last
                # frames of the clip before and the first new frames is the colour step of this join.
                look = _read_small(look_path)
                fade = min(match_colour_frames, images.shape[0])
                weight = torch.linspace(1.0, 0.0, fade + 1, device=images.device, dtype=images.dtype)[:fade].view(-1, 1, 1, 1)
                matched = _match_look(images[:fade], _colour_look(images[:JOIN_LOOK_FRAMES]), look)
                held = torch.cat((torch.lerp(held[:fade], matched, weight), held[fade:]))
            mean, cov = _colour_look(held[-JOIN_LOOK_FRAMES:])
            comfy.utils.save_torch_file({"mean": mean, "cov": cov}, look_path)
        images = held

        # Cut and pad to the exact picture length, so small sound offsets cannot add up down the chain.
        sr = int(audio["sample_rate"])
        start = round(n / FPS * sr)
        length = round(images.shape[0] / FPS * sr)
        wave = audio["waveform"][..., start:start + length]
        wave = torch.nn.functional.pad(wave, (0, length - wave.shape[-1]))
        wave = wave.detach().to(device="cpu", dtype=torch.float32).contiguous()

        # Each clip's sound goes to disk beside the last saved ending, which clip 1 clears.
        comfy.utils.save_torch_file({"waveform": wave, "sample_rate": torch.tensor(sr)},
                                    os.path.join(folder, "sound_%04d.safetensors" % clip))
        out = {"waveform": wave, "sample_rate": sr}
        if manager.has_closed_inputs:
            # VHS ignores audio until the last clip, then muxes the whole track.
            chunks = []
            for k in range(chain["first_clip"], clip + 1):
                path = os.path.join(folder, "sound_%04d.safetensors" % k)
                if not os.path.isfile(path):
                    raise ValueError("Join Clips: the sound of clip %d is missing (%s). Queue a fresh run." % (k + 1, path))
                part = _read_small(path)
                if int(part["sample_rate"]) != sr or part["waveform"].shape[:-1] != wave.shape[:-1]:
                    raise ValueError("Join Clips: the sample rate or the audio channels changed between clips.")
                chunks.append(part["waveform"])
            out = {"waveform": torch.cat(chunks, dim=-1), "sample_rate": sr}
        logging.info("[Video Chain] clip %d joined after %s", clip + 1, ", ".join(saved))
        return (images, out)


class H3PinFirstFrameFromLatent:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Pin First Frame From Latent"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "pin"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "latent": ("LATENT",)}}

    def pin(self, positive, latent):
        mask = latent.get("noise_mask")
        if mask is None or mask.tensors[0][:, :, :1].max() > 0:
            return (positive,)
        first = _streams(latent, "Pin First Frame From Latent")[0][:, :, :1]
        out = []
        for t, d in positive:
            d = d.copy()
            keyframes = [dict(kf, latent=first.to(kf["latent"])) if kf["resolved_frame_index"] == 0 and "latent" in kf else kf
                         for kf in d.get("minimax_keyframes", [])]
            if not any(kf["resolved_frame_index"] == 0 and "latent" in kf for kf in keyframes):
                # Reference to Video has no first frame guide, so the pin adds one.
                keyframes.append({"resolved_frame_index": 0, "latent": first.clone()})
            d["minimax_keyframes"] = keyframes
            out.append([t, d])
        return (out,)


class H3WindowPrompts:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Window Prompts"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "encode"
    DESCRIPTION = ("One MiniMax H3 Reference to Video prompt per clip, joined in clip order. With MiniMax H3 Context "
                   "Windows split_conds_to_windows on, each context window gets the prompt of its own clip.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE", {"tooltip": "Video VAE, encodes the reference picture."}),
                "ref_image": ("IMAGE", {"tooltip": "<Picture 1> of every prompt."}),
                "prompts": ("STRING", {"multiline": True, "tooltip": "The clip prompts, split by a line with =====. "
                                                                    "The same text as the Video Chain run."}),
                "width": ("INT", {"default": 1920, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 1088, "min": 32, "max": 8192, "step": 32}),
                "clips": ("INT", {"default": 0, "min": 0, "max": 9999,
                    "tooltip": "Clips in the video (the Video Chain clips). Only the first this many prompts are used, because "
                               "Context Windows picks each window's prompt by its place in the list. 0 = every prompt."}),
            },
            "optional": {
                "ref_image_2": ("IMAGE", {"tooltip": "<Picture 2>, only in the prompts of clips ref_image_2_from_clip to ref_image_2_to_clip."}),
                "ref_image_2_from_clip": ("INT", {"default": 1, "min": 1, "max": 9999,
                    "tooltip": "First clip whose prompt gets <Picture 2>. Earlier clips get only <Picture 1>."}),
                "ref_image_2_to_clip": ("INT", {"default": 0, "min": 0, "max": 9999,
                    "tooltip": "Last clip whose prompt gets <Picture 2>. 0 = up to the last clip."}),
            },
        }

    def encode(self, clip, vae, ref_image, prompts, width, height, clips=0, ref_image_2=None, ref_image_2_from_clip=1, ref_image_2_to_clip=0):
        texts = prompts.split("\n=====\n")
        if clips:
            if clips > len(texts):
                raise ValueError("Window Prompts: %d clips but only %d prompts." % (clips, len(texts)))
            texts = texts[:clips]
        out = []
        for i, text in enumerate(texts):
            refs = {"ref_image_0": ref_image}
            if ref_image_2 is not None and ref_image_2_from_clip <= i + 1 and (not ref_image_2_to_clip or i + 1 <= ref_image_2_to_clip):
                refs["ref_image_1"] = ref_image_2
            # the conditioning does not depend on the length; the latent output is not used
            out += MiniMaxH3ReferenceToVideo.execute(clip=clip, vae=vae, prompt=text.strip(), width=width, height=height,
                                                     length=5, ref_images=refs).result[0]
        return (out,)


class H3DecodeLongVideo:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Decode Long Video"
    RETURN_TYPES = ("VIDEO",)
    OUTPUT_TOOLTIPS = ("The written mp4, read from disk by the next node (for example an upscaler).",)
    FUNCTION = "decode"
    OUTPUT_NODE = True
    DESCRIPTION = ("Decodes a long MiniMax H3 video latent in parts and writes the frames straight into an mp4 with the "
                   "sound, so the whole video never sits in memory as pictures. Each part also decodes the 5 latents "
                   "before it and drops those frames, so the parts join exactly.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "Video latent (Separate AV Latent video output)."}),
                "vae": ("VAE",),
                "filename_prefix": ("STRING", {"default": "h3_chain/long_video"}),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
                "latents_per_part": ("INT", {"default": 100, "min": 5, "max": 1000, "step": 5,
                    "tooltip": "Lower uses less memory. 100 latents = 340 frames."}),
                "crf": ("INT", {"default": 12, "min": 0, "max": 51, "tooltip": "h264 quality, lower is better."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Sound of the video, cut to the picture length."}),
            },
        }

    def decode(self, samples, vae, filename_prefix, frame_rate, latents_per_part, crf, audio=None):
        latent = samples["samples"]
        total = latent.shape[2]
        height, width = latent.shape[3] * 16, latent.shape[4] * 16
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        file = "%s_%05d_.mp4" % (name, counter)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (width, height),
               "-r", str(frame_rate), "-i", "-"]
        sound = None
        if audio is not None:
            # cut the sound to the picture here: with -shortest a shorter sound made ffmpeg quit mid-video (broken pipe)
            frames = sum(1 if k % 5 == 0 else 4 for k in range(total))
            wave = audio["waveform"][0, :, :round(frames / frame_rate * audio["sample_rate"])].to(device="cpu", dtype=torch.float32)
            sound = os.path.join(folder, "%s_%05d_.f32" % (name, counter))
            wave.t().contiguous().numpy().tofile(sound)
            cmd += ["-f", "f32le", "-ar", str(int(audio["sample_rate"])), "-ac", str(wave.shape[0]), "-i", sound,
                    "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", os.path.join(folder, file)]
        writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        pbar = comfy.utils.ProgressBar(total)
        for a in range(0, total, latents_per_part):
            b = min(a + latents_per_part, total)
            start = max(0, a - 5)
            images = vae.decode(latent[:, :, start:min(total, b + 5)])
            images = images.reshape(-1, *images.shape[-3:])
            # H3 latents cover 1, 4, 4, 4, 4 frames: 17 frames per 5 latents
            images = images[17 if a else 0:]
            if b < total:
                images = images[:17 * (b - a) // 5]
            writer.stdin.write(images.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).cpu().numpy().tobytes())
            pbar.update_absolute(b)
        writer.stdin.close()
        writer.wait()
        if sound is not None:
            os.remove(sound)
        if writer.returncode:
            raise RuntimeError("Decode Long Video: ffmpeg failed with code %d." % writer.returncode)
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}], "animated": (True,)},
                "result": (InputImpl.VideoFromFile(os.path.join(folder, file)),)}


class H3EncodeLongVideo:
    CATEGORY = "Trent/MiniMax"
    DISPLAY_NAME = "Encode Long Video"
    RETURN_TYPES = ("LATENT", "AUDIO", "INT")
    RETURN_NAMES = ("samples", "audio", "frame_count")
    FUNCTION = "encode"
    DESCRIPTION = ("Reads a long video file in parts and encodes it with the MiniMax H3 VAE, so the whole video never "
                   "sits in memory as pictures. Gives the same latent as Load Video + VAE Encode.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": "", "tooltip": "Full path of the video file, for example the pass 1 mp4."}),
                "vae": ("VAE",),
                "clips_per_part": ("INT", {"default": 20, "min": 1, "max": 200,
                    "tooltip": "Lower uses less memory. One clip is 17 frames."}),
            },
        }

    def encode(self, video_path, vae, clips_per_part):
        video_path = safe_paths.confine(video_path.strip().strip('"'), "video_path")
        # "file" only: a playlist or a container that points at a network address is not followed.
        probe = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries", "stream=codec_type,width,height,sample_rate,channels",
                                "-of", "json", video_path], capture_output=True, text=True, check=True)
        streams = json.loads(probe.stdout)["streams"]
        picture = next(s for s in streams if s["codec_type"] == "video")
        width, height = picture["width"], picture["height"]
        frame_bytes = width * height * 3
        reader = subprocess.Popen(["ffmpeg", "-v", "error", "-protocol_whitelist", "file", "-i", video_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                  stdout=subprocess.PIPE)

        def read(frames):
            data = reader.stdout.read(frames * frame_bytes)
            if not data:
                return torch.empty((0, height, width, 3), dtype=torch.uint8)
            return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(-1, height, width, 3)

        # The H3 VAE encodes every 17 frames on their own into 5 latents and drops 3 latents only at the end of the
        # video, so each part also encodes the next 17 frames and keeps just its own latents.
        part = 17 * clips_per_part
        buf = read(part + 17)
        latents = []
        frames = 0
        while True:
            if buf.shape[0] >= part + 17:
                latents.append(vae.encode(buf.float() / 255)[:, :, :5 * clips_per_part])
                frames += part
                buf = torch.cat([buf[part:], read(part)])
            else:
                latents.append(vae.encode(buf.float() / 255))
                frames += buf.shape[0]
                break
        reader.stdout.close()
        if reader.wait():
            raise RuntimeError("Encode Long Video: ffmpeg failed with code %d." % reader.returncode)

        audio = None
        sound = next((s for s in streams if s["codec_type"] == "audio"), None)
        if sound is not None:
            rate, channels = int(sound["sample_rate"]), int(sound["channels"])
            data = subprocess.run(["ffmpeg", "-v", "error", "-protocol_whitelist", "file", "-i", video_path, "-vn", "-f", "f32le", "-ac", str(channels),
                                   "-ar", str(rate), "-"], capture_output=True, check=True).stdout
            wave = torch.frombuffer(bytearray(data), dtype=torch.float32).view(-1, channels).t()
            audio = {"waveform": wave[None].contiguous(), "sample_rate": rate}
        return ({"samples": torch.cat(latents, dim=2)}, audio, frames)


NODE_CLASS_MAPPINGS = {
    "H3VideoChain": H3VideoChain,
    "H3EncodeLongVideo": H3EncodeLongVideo,
    "H3WindowPrompts": H3WindowPrompts,
    "H3DecodeLongVideo": H3DecodeLongVideo,
    "H3ContinueFromLastClip": H3ContinueFromLastClip,
    "H3ContextNoise": H3ContextNoise,
    "H3StoryArc": H3StoryArc,
    "H3SwapUnsampledContext": H3SwapUnsampledContext,
    "H3RememberClipEnding": H3RememberClipEnding,
    "H3JoinClips": H3JoinClips,
    "H3PinFirstFrameFromLatent": H3PinFirstFrameFromLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {k: v.DISPLAY_NAME for k, v in NODE_CLASS_MAPPINGS.items()}
