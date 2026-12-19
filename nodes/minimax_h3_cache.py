"""
Trent MiniMax H3 Cache - TeaCache-style step caching for MiniMax H3.

Ported from lihaoyun6/ComfyUI-MiniMaxH3-Cache (GPL-3.0), with fixes:

- The block loop hook is a ModelPatcher object patch on the model's own
  _run_blocks. The core class stays untouched and core _forward runs as
  written, so core changes to masks, PDD grids, or the final layer need no
  re-sync here.
- Removed unreachable duplicated code; renamed resuse_threshold ->
  reuse_threshold.

Do not install alongside the original ComfyUI-MiniMaxH3-Cache extension: it
replaces MiniMaxH3Model._forward and _run_blocks on the class at import.
"""
import torch

import comfy.patcher_extension


# =====================================================================
# Hook: let a ("dit", "block_loop", 0) replace patch own the block loop
# =====================================================================

def _hooked_run_blocks(run_blocks, block_count):
    def hooked(h, t_emb, mod_segments, layout, transformer_options):
        block_loop = transformer_options.get("patches_replace", {}).get("dit", {}).get(("block_loop", 0))
        if block_loop is None:
            return run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        def original_block(args):
            return {"img": run_blocks(args["img"], args["t_emb"], args["mod_segments"], layout, args["transformer_options"])}
        return block_loop(
            {"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "transformer_options": transformer_options,
             "cache_ranges": [(a, b) for a, b, kind in layout.segments if kind in ("audio", "video")],
             "block_count": block_count},
            {"original_block": original_block})["img"]
    return hooked


# =====================================================================
# Cache: skip block-loop runs when hidden-state drift stays below threshold
# =====================================================================

class _MiniMaxH3CacheState:
    def __init__(self, reuse_threshold=0.1, start_percent=0.0, end_percent=1.0,
                 max_steps=2, device="auto", verbose=False):
        self.reuse_threshold = reuse_threshold
        self.start_percent = start_percent
        self.end_percent = end_percent
        self.max_steps = max_steps
        self.device = device
        self.verbose = verbose
        self.reset()

    def reset(self):
        self.cached_residual = None
        self.run_count = 0
        self.skip_count = 0
        self.consecutive_skips = 0
        self.step_counter = 0
        self.accumulated_rel_l1 = 0.0
        self.previous_feature_sig = None
        self.cached_layout_sig = None
        self.last_seen_timestep = None
        self.total_steps = 20

    def _signature(self, hidden_states, cache_ranges):
        """Energy fingerprint over the audio/video token ranges only, so text
        and reference tokens do not dilute the step-to-step drift measure."""
        signatures = []
        for start, end in cache_ranges:
            length = end - start
            if length > 0:
                stride = max(1, length // 100)
                sliced = torch.abs(hidden_states[start:end:stride, :64])
                signatures.append(sliced.mean(dim=-1))
        if not signatures:
            stride = max(1, hidden_states.shape[0] // 100)
            return torch.abs(hidden_states[::stride, :64]).mean(dim=-1).detach().clone()
        return torch.cat(signatures, dim=0).detach().clone()

    def _step_scalar(self, timestep):
        if isinstance(timestep, torch.Tensor):
            return timestep.flatten()[0].item()
        if isinstance(timestep, (int, float)):
            return float(timestep)
        return None

    def _store_residual(self, residual_tensor):
        residual = residual_tensor.detach().clone()
        try:
            if self.device == "cpu":
                residual = residual.to("cpu", non_blocking=True)
            self.cached_residual = residual
        except torch.cuda.OutOfMemoryError:
            self.cached_residual = residual.to("cpu", non_blocking=True)

    def _apply_residual(self, hidden_states):
        if self.cached_residual is None:
            return hidden_states
        residual = self.cached_residual
        if residual.device != hidden_states.device or residual.dtype != hidden_states.dtype:
            residual = residual.to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
        return hidden_states + residual

    def __call__(self, args, kwargs):
        original_block = kwargs.get("original_block")

        img = args["img"]
        timestep = args.get("t_emb") if args.get("t_emb") is not None else args.get("timestep")
        cache_ranges = args.get("cache_ranges") or []
        block_count = args.get("block_count")
        transformer_options = args.get("transformer_options", {})
        if timestep is None:
            timestep = transformer_options.get("timestep")

        # reset when the resolution, dtype, or device changes mid-session
        current_layout_sig = (img.shape, img.dtype, img.device, block_count)
        if self.cached_layout_sig != current_layout_sig:
            self.reset()
            self.cached_layout_sig = current_layout_sig

        t = self._step_scalar(timestep)
        if t is None:
            return original_block(args)

        # count a step only when the timestep changes, so CFG cond/uncond
        # passes within one step do not inflate the counter
        if self.last_seen_timestep != t:
            self.last_seen_timestep = t
            self.step_counter += 1

        progress = self.step_counter / max(1, self.total_steps)
        in_accelerate_range = (self.start_percent <= progress <= self.end_percent)

        if self.cached_residual is not None and self.previous_feature_sig is not None:
            current_feature_sig = self._signature(img.detach(), cache_ranges)

            diff = torch.abs(current_feature_sig - self.previous_feature_sig).mean().item()
            denom = torch.abs(self.previous_feature_sig).mean().item() + 1e-6
            self.accumulated_rel_l1 += diff / denom

            is_below_thresh = (self.accumulated_rel_l1 < self.reuse_threshold)
            is_under_mcs = (self.consecutive_skips < self.max_steps)

            if is_below_thresh and is_under_mcs and in_accelerate_range:
                self.skip_count += 1
                self.consecutive_skips += 1
                if self.verbose:
                    print(f"[TrentMiniMaxH3Cache] Step {self.step_counter} [SKIP] "
                          f"(rel_l1: {self.accumulated_rel_l1:.4f} < thresh: {self.reuse_threshold:.4f})")
                img_output = self._apply_residual(img)
                args["img"] = img_output
                return {"img": img_output}

            run_reason = []
            if not is_below_thresh:
                run_reason.append(f"rel_l1({self.accumulated_rel_l1:.4f}) >= thresh({self.reuse_threshold:.4f})")
            if not is_under_mcs:
                run_reason.append(f"reached max_steps({self.max_steps})")
            if not in_accelerate_range:
                run_reason.append(f"progress({progress * 100:.0f}%) outside "
                                  f"[{self.start_percent * 100:.0f}%, {self.end_percent * 100:.0f}%]")
        else:
            run_reason = ["initial step (no cache)"]

        if self.verbose:
            print(f"[TrentMiniMaxH3Cache] Step {self.step_counter} [RUN] - {', '.join(run_reason)}")

        self.run_count += 1
        self.consecutive_skips = 0
        self.cached_residual = None
        self.previous_feature_sig = self._signature(img.detach(), cache_ranges)

        start_img = img.clone()
        res = original_block(args)
        output_img = res["img"] if isinstance(res, dict) else res
        self._store_residual(output_img - start_img)
        self.accumulated_rel_l1 = 0.0
        return res

    def finish(self):
        total = self.run_count + self.skip_count
        if total > 0:
            ran = max(1, total - self.skip_count)
            print(f"[TrentMiniMaxH3Cache] Skipped {self.skip_count}/{total} steps "
                  f"({total / ran:.2f}x speedup).")
        self.reset()


class _SamplingScope:
    """OUTER_SAMPLE wrapper: grabs the sigma schedule for total_steps and
    resets/reports the cache around each sampling run."""

    def __init__(self, cache):
        self.cache = cache

    def __call__(self, sample_fn, *args, **kwargs):
        self.cache.reset()

        sigmas = kwargs.get("sigmas")
        if sigmas is None:
            for arg in args:
                if isinstance(arg, torch.Tensor) and arg.ndim == 1 and len(arg) > 1:
                    sigmas = arg
                    break

        if sigmas is not None:
            self.cache.total_steps = max(1, len(sigmas) - 1)
        else:
            print("[TrentMiniMaxH3Cache] Warning: could not find sigmas; "
                  "assuming 20 steps for start/end percent.")

        try:
            return sample_fn(*args, **kwargs)
        finally:
            self.cache.finish()


# =====================================================================
# Node
# =====================================================================

class TrentMiniMaxH3Cache:
    """TeaCache-style residual caching for MiniMax H3 (video+audio DiT)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "MiniMax H3 model to patch. Other model types raise an error."}),
                "reuse_threshold": ("FLOAT", {
                    "default": 0.10, "min": 0.00, "max": 1.00, "step": 0.01,
                    "tooltip": "Skip a step when accumulated hidden-state drift stays below this. Higher = faster but lossier."
                }),
                "start_percent": ("FLOAT", {
                    "default": 0.15, "min": 0.00, "max": 1.00, "step": 0.01,
                    "tooltip": "Do not skip before this fraction of the sampling run."
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.90, "min": 0.00, "max": 1.00, "step": 0.01,
                    "tooltip": "Do not skip after this fraction of the sampling run."
                }),
                "max_steps": ("INT", {
                    "default": 2, "min": 1, "max": 10, "step": 1,
                    "tooltip": "Maximum consecutive skipped steps before forcing a real run."
                }),
                "device": (["auto", "cpu"], {
                    "default": "auto",
                    "tooltip": "Where to keep the cached residual. auto = GPU with CPU fallback on OOM."
                }),
                "verbose": ("BOOLEAN", {"default": False, "tooltip": "Print each step's skip or run decision to the console."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "main"
    CATEGORY = "Trent/Optimization"
    DISPLAY_NAME = "Trent MiniMax H3 Cache"
    DESCRIPTION = "Speeds up MiniMax H3 sampling by reusing the cached block residual on steps where the hidden state barely changes (TeaCache-style). Raise reuse_threshold for more speed at some quality cost."

    def main(self, model, reuse_threshold, start_percent, end_percent, max_steps, device, verbose):
        m = model.clone()
        diffusion_model = m.model.diffusion_model
        if diffusion_model.__class__.__name__ != "MiniMaxH3Model":
            raise ValueError(f"Model is {diffusion_model.__class__.__name__}, not MiniMaxH3Model.")

        cache = _MiniMaxH3CacheState(
            reuse_threshold=reuse_threshold,
            start_percent=start_percent,
            end_percent=end_percent,
            max_steps=max_steps,
            device=device,
            verbose=verbose,
        )
        scope = _SamplingScope(cache)

        m.add_object_patch("diffusion_model._run_blocks",
                           _hooked_run_blocks(m.get_model_object("diffusion_model._run_blocks"), len(diffusion_model.blocks)))
        m.set_model_patch_replace(cache, "dit", "block_loop", 0)
        m.add_wrapper(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, scope)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "TrentMiniMaxH3Cache": TrentMiniMaxH3Cache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TrentMiniMaxH3Cache": "Trent MiniMax H3 Cache",
}
