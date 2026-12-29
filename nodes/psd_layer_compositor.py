"""
PSD Layer Compositor

Composite PSD layers from a PSD Layer Splitter output
folder back into a single image. Reads layer positions
and opacity from _manifest.json. Optionally replaces one
layer with a provided image (e.g. swap a background).
"""

import json
import os
import re
from typing import Any, Dict, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from psd_tools import PSDImage
from psd_tools.api.layers import (
    FillLayer,
    PixelLayer,
    ShapeLayer,
    SmartObjectLayer,
    TypeLayer,
)
from psd_tools.constants import BlendMode, Compression

import folder_paths

from ..utils import safe_paths
from .psd_utils import (
    parse_background_color,
    replace_layer_in_parent,
    replace_psd_layer_pixels,
    resize_to_bounds,
    tensor_to_pil_rgba,
)


class PSDLayerCompositor:
    """
    Composite PSD layers back into a single image using
    the manifest from PSDLayerSplitter. Optionally replace
    one layer with a new image (e.g. swap a background).
    """

    CATEGORY = "Trent/PSD"
    FUNCTION = "composite"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "image", "change_log", "summary", "psd_path",
    )
    OUTPUT_TOOLTIPS = (
        "Composited image at the original PSD canvas size",
        "Detailed summary of what changed from the input: "
        "replaced layers, text recolors (with chosen colors "
        "per layer), shadows added, skipped layers, and "
        "output PSD path.",
        "Short sentence-form description of the changes "
        "(e.g. \"Replaced 4 layers; recolored 4 text layers "
        "to white; added shadow to text.\").",
        "Absolute path of the saved PSD file (after "
        "resolution of relative paths / counter increment). "
        "Empty string when output_psd_path is blank (no "
        "PSD save was requested).",
    )
    DESCRIPTION = (
        "Composite layers from a PSD Layer Splitter folder "
        "back into a single image. Uses _manifest.json for "
        "positions, sizes, opacity, and visibility. "
        "Optionally replaces one layer with a provided "
        "image - perfect for swapping a background while "
        "keeping all other layers intact."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "folder_path": ("STRING", {
                    "default": "",
                    "placeholder": "/path/to/layer/folder",
                    "tooltip": (
                        "Folder from PSD Layer Splitter "
                        "(must contain _manifest.json)"
                    ),
                }),
                "replacement_index": ("INT", {
                    "default": 0,
                    "min": -1,
                    "max": 9999,
                    "step": 1,
                    "tooltip": (
                        "Layer index to replace (or start "
                        "of range). 0 = bottom (usually "
                        "background). -1 = no replacement. "
                        "Ignored when replacement_mode = "
                        "underlay."
                    ),
                }),
                "replacement_end_index": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 9999,
                    "step": 1,
                    "tooltip": (
                        "Inclusive end of layer range to "
                        "replace. -1 = single-layer swap "
                        "(use replacement_index alone). "
                        "Only used when replacement_mode = "
                        "replace_range."
                    ),
                }),
                "replacement_mode": (
                    ["single", "replace_range", "underlay"],
                    {
                        "default": "single",
                        "tooltip": (
                            "single = swap one layer at "
                            "replacement_index. "
                            "replace_range = swap layers "
                            "[start..end] with one image. "
                            "underlay = paste replacement "
                            "under all original layers "
                            "(escape hatch for messy PSDs)."
                        ),
                    },
                ),
                "replacement_fit": (
                    ["stretch", "fit", "cover", "center"],
                    {
                        "default": "stretch",
                        "tooltip": (
                            "How to size the replacement "
                            "image. stretch = exact fit. "
                            "fit = preserve AR, letterbox. "
                            "cover = preserve AR, crop. "
                            "center = no resize, center"
                        ),
                    },
                ),
                "range_fit": (
                    ["canvas", "union_bbox"],
                    {
                        "default": "canvas",
                        "tooltip": (
                            "Target area for replace_range "
                            "mode. canvas = full PSD canvas "
                            "(usually what you want). "
                            "union_bbox = combined bbox of "
                            "the replaced layers."
                        ),
                    },
                ),
                "background_color": ("STRING", {
                    "default": "transparent",
                    "tooltip": (
                        "Canvas backdrop: 'transparent', "
                        "'white', 'black', or hex like "
                        "'#FFFFFF'"
                    ),
                }),
                "respect_visibility": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "If True, skip layers marked "
                        "hidden in the original PSD"
                    ),
                }),
            },
            "optional": {
                "replacement_image": ("IMAGE", {
                    "tooltip": (
                        "New image to insert at "
                        "replacement_index"
                    ),
                }),
                "output_psd_path": ("STRING", {
                    "default": "PSDComp",
                    "placeholder": (
                        "PSDComp  (or subfolder/prefix, "
                        "or /abs/path.psd)"
                    ),
                    "tooltip": (
                        "Filename or path for the saved "
                        ".psd. Three modes:\n"
                        "  - bare prefix ('PSDComp', "
                        "'posters/run'): saves to ComfyUI "
                        "output folder with auto-incrementing "
                        "counter (PSDComp_00001_.psd, etc.). "
                        "Subfolders are auto-created.\n"
                        "  - absolute path "
                        "('/abs/path.psd'): saves to that "
                        "exact path; overwrites if it "
                        "exists.\n"
                        "  - empty: skip PSD save (only "
                        "produce the flat IMAGE output).\n"
                        "Original source PSD is never "
                        "overwritten. Requires "
                        "replacement_image and "
                        "replacement_index >= 0."
                    ),
                }),
                "text_recolor_mode": (
                    ["off", "manual", "auto_contrast", "complement"],
                    {
                        "default": "off",
                        "tooltip": (
                            "Recolor PSD text layers "
                            "(kind=='type') in the output. "
                            "off = leave colors alone. "
                            "manual = use text_color for "
                            "every text layer. "
                            "auto_contrast = pick black or "
                            "white per layer based on the "
                            "luminance of pixels behind it. "
                            "complement = magazine-cover "
                            "convention: white on darker bg, "
                            "black on lighter bg, decided "
                            "per text layer from the bg "
                            "luminance underneath. Combine "
                            "with text_shadow for busy bgs. "
                            "When output_psd_path "
                            "is set, recolor is also applied "
                            "to the saved PSD as clipping "
                            "PixelLayers above each text "
                            "layer (text stays editable)."
                        ),
                    },
                ),
                "text_color": ("STRING", {
                    "default": "#FFFFFF",
                    "tooltip": (
                        "Color for text layers when "
                        "text_recolor_mode=manual. Hex "
                        "(#RRGGBB), CSS name, or rgb()."
                    ),
                }),
                "auto_contrast_threshold": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "Used when "
                        "text_recolor_mode=auto_contrast. "
                        "If avg luminance under the text "
                        "(0..1) is below this, recolor to "
                        "white; otherwise to black."
                    ),
                }),
                "text_layer_pattern": ("STRING", {
                    "default": (
                        r"(?:(?<![A-Za-z])[Tt][Ee][Xx][Tt]"
                        r"(?![a-z])|文字|文本|标题|字幕)"
                    ),
                    "placeholder": (
                        r"(?:(?<![A-Za-z])[Tt][Ee][Xx][Tt]"
                        r"(?![a-z])|文字|文本|标题|字幕)"
                    ),
                    "tooltip": (
                        "Regex matched against layer names. "
                        "Any layer whose name matches is "
                        "treated as text and recolored, in "
                        "addition to real TypeLayers and "
                        "text-shaped Smart Objects. The "
                        "default catches 'Text 1', "
                        "'Layer 4 - text', 'header_text', "
                        "'TextLayer', plus Chinese 文字 / "
                        "文本 / 标题 / 字幕 (text / title / "
                        "subtitle), while excluding "
                        "'texture', 'context', 'subtext'. "
                        "(Layers covering >60% of the "
                        "canvas are also ignored as a "
                        "safety net against matched "
                        "overlays/textures.) Clear the "
                        "field to recolor TypeLayers only."
                    ),
                }),
                "text_shadow": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Add a soft drop shadow behind "
                        "each recolored text layer. Helps "
                        "text read on busy or chromatic "
                        "backgrounds. Applied to flat "
                        "IMAGE preview and (when "
                        "output_psd_path is set) inserted "
                        "as a separate raster layer below "
                        "each TypeLayer in the saved PSD. "
                        "No-op when text_recolor_mode=off."
                    ),
                }),
                "flatten_recolored_text": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Affects the saved PSD only. "
                        "OFF (default): keep TypeLayers "
                        "editable - insert a same-shaped "
                        "clipping PixelLayer above each "
                        "recolored TypeLayer to tint it. "
                        "ON: rasterize recolored TypeLayers "
                        "in place as flat PixelLayers - the "
                        "saved PSD shows clean recolored "
                        "text with no clip-layer "
                        "indirection, but the text is no "
                        "longer editable in Photoshop. "
                        "Useful for clean handoffs when the "
                        "recipient doesn't need to change "
                        "the words. Shadow/glow/box decoration "
                        "layers are unaffected. No-op when "
                        "text_recolor_mode=off."
                    ),
                }),
                "delete_replaced_layers": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Affects the saved PSD only. "
                        "Applies in replace_range mode "
                        "to the layers between "
                        "replacement_index+1 and "
                        "replacement_end_index "
                        "(the ones swallowed by the "
                        "replacement image). "
                        "OFF (default): those layers stay "
                        "in the saved PSD but are set to "
                        "visible=False (recoverable if "
                        "needed). "
                        "ON: those layers are removed from "
                        "the saved PSD entirely - cleaner "
                        "handoff, smaller file. Only "
                        "affects the saved file; the source "
                        "PSD is never modified. No-op in "
                        "single or underlay replacement_mode."
                    ),
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        # Bypass strict validation - inputs are coerced
        # inside composite() to handle ComfyUI's widget-
        # input conversion that can shift widgets_values.
        return True

    def composite(
        self,
        folder_path,
        replacement_index,
        replacement_end_index,
        replacement_mode,
        replacement_fit,
        range_fit,
        background_color,
        respect_visibility,
        replacement_image=None,
        output_psd_path="",
        text_recolor_mode="off",
        text_color="#FFFFFF",
        auto_contrast_threshold=0.5,
        text_layer_pattern="",
        text_shadow=False,
        flatten_recolored_text=False,
        delete_replaced_layers=False,
        **kwargs,
    ) -> Tuple[torch.Tensor]:
        # Coerce inputs (defensive against widget shifting)
        folder_path = str(folder_path or "").strip()
        try:
            replacement_index = int(replacement_index)
        except (TypeError, ValueError):
            replacement_index = -1
        try:
            replacement_end_index = int(replacement_end_index)
        except (TypeError, ValueError):
            replacement_end_index = -1

        # Back-compat: older workflows put a fit value
        # (stretch/fit/cover/center) in replacement_mode.
        # Treat those as single-mode + that fit.
        legacy_fits = ("stretch", "fit", "cover", "center")
        if replacement_mode in legacy_fits:
            replacement_fit = replacement_mode
            replacement_mode = "single"
        if replacement_mode not in (
            "single", "replace_range", "underlay"
        ):
            replacement_mode = "single"
        if replacement_fit not in legacy_fits:
            replacement_fit = "stretch"
        if range_fit not in ("canvas", "union_bbox"):
            range_fit = "canvas"

        background_color = str(background_color or "transparent")
        respect_visibility = bool(respect_visibility)
        output_psd_path = str(output_psd_path or "").strip()

        text_recolor_mode = str(text_recolor_mode or "off")
        if text_recolor_mode not in (
            "off", "manual", "auto_contrast", "complement"
        ):
            text_recolor_mode = "off"
        text_color = str(text_color or "#FFFFFF").strip()
        try:
            auto_contrast_threshold = float(
                auto_contrast_threshold
            )
        except (TypeError, ValueError):
            auto_contrast_threshold = 0.5
        auto_contrast_threshold = max(
            0.0, min(1.0, auto_contrast_threshold)
        )
        text_shadow = bool(text_shadow)
        flatten_recolored_text = bool(flatten_recolored_text)
        delete_replaced_layers = bool(delete_replaced_layers)

        # Pre-parse the manual color so a typo errors fast
        # rather than silently per layer.
        manual_text_rgb = None
        if text_recolor_mode == "manual":
            rgba = parse_background_color(text_color)
            manual_text_rgb = (rgba[0], rgba[1], rgba[2])

        # Compile the optional name pattern that promotes
        # non-TypeLayer layers (e.g. rasterized text named
        # consistently) into the text-recolor pass.
        text_layer_pattern = str(text_layer_pattern or "").strip()
        text_pattern_re = None
        if text_layer_pattern:
            try:
                text_pattern_re = re.compile(text_layer_pattern)
            except re.error as e:
                raise ValueError(
                    f"Invalid text_layer_pattern regex: {e}"
                )

        if not folder_path:
            raise ValueError("folder_path is required")
        folder_path = safe_paths.confine(folder_path, "folder_path")
        if not os.path.isdir(folder_path):
            raise FileNotFoundError(
                f"Folder not found: {folder_path}"
            )

        manifest_path = os.path.join(
            folder_path, "_manifest.json"
        )
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"_manifest.json not found in "
                f"{folder_path}. PSDLayerCompositor "
                f"requires the manifest saved by "
                f"PSDLayerSplitter."
            )

        with open(
            manifest_path, "r", encoding="utf-8"
        ) as f:
            manifest = json.load(f)

        canvas_w = int(manifest["canvas_width"])
        canvas_h = int(manifest["canvas_height"])
        layers = manifest.get("layers", [])
        if not layers:
            raise RuntimeError(
                "Manifest contains no layers"
            )

        # Detect cropped vs canvas-sized layer extraction
        sizing = (
            manifest.get("extraction_settings", {})
            .get("layer_sizing", "cropped")
        )

        bg_rgba = parse_background_color(background_color)
        canvas = Image.new(
            "RGBA", (canvas_w, canvas_h), bg_rgba
        )

        replacement_pil = None
        if replacement_image is not None:
            replacement_pil = tensor_to_pil_rgba(
                replacement_image
            )

        # Sort by index, bottom to top
        layers_sorted = sorted(
            layers, key=lambda lyr: lyr["index"]
        )

        # Resolve range bounds for replace_range mode
        range_start, range_end = -1, -1
        if (replacement_mode == "replace_range"
                and replacement_pil is not None
                and replacement_index >= 0):
            range_start = replacement_index
            range_end = (
                replacement_end_index
                if replacement_end_index >= 0
                else replacement_index
            )
            if range_end < range_start:
                range_start, range_end = range_end, range_start

        # Underlay: paste replacement on canvas first, then
        # all original layers composite on top.
        if (replacement_mode == "underlay"
                and replacement_pil is not None):
            underlay_img = resize_to_bounds(
                replacement_pil,
                canvas_w, canvas_h,
                replacement_fit,
            )
            canvas.paste(
                underlay_img, (0, 0), underlay_img
            )

        # Range: drop in the replacement once, sized to
        # canvas or union bbox of the replaced layers.
        if range_start >= 0:
            if range_fit == "union_bbox":
                bx0, by0, bx1, by1 = self._union_bbox(
                    layers_sorted, range_start, range_end,
                    canvas_w, canvas_h,
                )
            else:
                bx0, by0 = 0, 0
                bx1, by1 = canvas_w, canvas_h
            tgt_w = max(1, bx1 - bx0)
            tgt_h = max(1, by1 - by0)
            range_img = resize_to_bounds(
                replacement_pil,
                tgt_w, tgt_h,
                replacement_fit,
            )
            canvas.paste(range_img, (bx0, by0), range_img)

        kinds_seen: list = []
        type_count = 0
        pattern_matches = 0
        if text_recolor_mode != "off":
            kinds_seen = sorted(
                {str(l.get("kind", "")).lower()
                 for l in layers_sorted}
            )
            type_count = sum(
                1 for l in layers_sorted
                if str(l.get("kind", "")).lower() == "type"
            )
            if text_pattern_re is not None:
                pattern_matches = sum(
                    1 for l in layers_sorted
                    if text_pattern_re.search(
                        l.get("original_name", "") or ""
                    )
                )
            print(
                f"[PSDLayerCompositor] text_recolor_mode="
                f"{text_recolor_mode} | text_color="
                f"{text_color} | threshold="
                f"{auto_contrast_threshold} | "
                f"text_layer_pattern="
                f"{text_layer_pattern!r} | "
                f"layer kinds in manifest: {kinds_seen} | "
                f"text layers (kind=='type'): {type_count}"
                f" | name-pattern matches: "
                f"{pattern_matches}"
            )
            if type_count == 0 and pattern_matches == 0:
                print(
                    "[PSDLayerCompositor] WARNING: no "
                    "kind=='type' layers and no name "
                    "pattern matches. Either re-split the "
                    "PSD so TypeLayers are tagged kind="
                    "'type', or set text_layer_pattern to "
                    "a regex that matches your text layer "
                    "names (e.g. '(?i)\\btext\\b')."
                )

        composited = 0
        recolored_count = 0
        shape_matched_count = 0
        # change_log accumulators
        skipped_visibility = 0
        skipped_missing = 0
        replaced_range_count = 0
        replaced_single_name = ""
        replaced_single_index = -1
        shadow_added_count = 0
        # Maps text-layer original_name -> (r, g, b) chosen
        # during the flat composite. Reused by the PSD save
        # path to apply matching clipping overlays.
        text_color_cache: Dict[str, Tuple[int, int, int]] = {}
        # Maps text-layer original_name -> (r, g, b) of the
        # layer's dominant color BEFORE recolor. Used in the
        # sentence-form summary ("changed text from X to Y").
        text_color_orig_cache: Dict[str, Tuple[int, int, int]] = {}
        # Maps text-layer original_name -> effect tag chosen
        # during this composite ("shadow" | "glow" |
        # "white_box" | "black_box"). Used in the summary.
        text_effect_layers: Dict[str, str] = {}
        text_alpha_cache: Dict[str, Image.Image] = {}
        text_lum_std_cache: Dict[str, float] = {}
        for lyr in layers_sorted:
            idx = int(lyr["index"])
            filename = lyr["filename"]
            left = int(lyr["position"]["left"])
            top = int(lyr["position"]["top"])
            width = int(lyr["size"]["width"])
            height = int(lyr["size"]["height"])
            opacity = int(lyr.get("opacity", 255))
            visible = bool(lyr.get("visible", True))
            kind = str(lyr.get("kind", "")).lower()

            if respect_visibility and not visible:
                skipped_visibility += 1
                continue

            # Skip layers being replaced by range mode
            if (range_start >= 0
                    and range_start <= idx <= range_end):
                replaced_range_count += 1
                continue

            # Single-layer swap
            is_replacement = False
            if (replacement_mode == "single"
                    and replacement_pil is not None
                    and idx == replacement_index):
                if width <= 0 or height <= 0:
                    width, height = canvas_w, canvas_h
                    left, top = 0, 0
                layer_img = resize_to_bounds(
                    replacement_pil,
                    width, height,
                    replacement_fit,
                )
                is_replacement = True
                replaced_single_index = idx
                replaced_single_name = (
                    lyr.get("original_name", "") or filename
                )
            else:
                layer_path = safe_paths.inside(
                    folder_path, filename, "manifest filename"
                )
                if not os.path.isfile(layer_path):
                    print(
                        f"[PSDLayerCompositor] Missing "
                        f"file, skipping: {filename}"
                    )
                    skipped_missing += 1
                    continue
                layer_img = Image.open(layer_path)
                layer_img = ImageOps.exif_transpose(
                    layer_img
                )
                layer_img = layer_img.convert("RGBA")

            # If layers were saved canvas-sized, paste at
            # (0,0). If cropped, paste at the layer offset.
            if sizing == "canvas":
                paste_x, paste_y = 0, 0
            else:
                paste_x, paste_y = left, top

            # Apply layer opacity to alpha channel
            if opacity < 255:
                alpha = layer_img.getchannel("A")
                scale = opacity / 255.0
                alpha = alpha.point(
                    lambda v, s=scale: int(v * s)
                )
                layer_img.putalpha(alpha)

            # Recolor PSD text layers (kind=='type'). Done
            # before the composite so auto_contrast can
            # sample the canvas as it currently stands -
            # which is exactly what will sit behind the
            # text after this paste. Skip when this slot
            # is being replaced by an external image -
            # nobody wants their replacement turned into
            # a flat color.
            name_for_match = lyr.get("original_name", "") or ""
            matched_by_pattern = (
                kind != "type"
                and text_pattern_re is not None
                and bool(text_pattern_re.search(name_for_match))
            )
            # Promote Smart Object / Shape / Fill layers
            # whose rasterized content looks text-shaped.
            # Catches Chinese-localized PSDs that wrap text
            # in Vector Smart Objects (矢量智能对象) without
            # any "text" hint in the name. Pixel layers are
            # excluded so noisy photos don't trigger.
            matched_by_shape = (
                not matched_by_pattern
                and kind in (
                    "smartobject", "shape", "fill",
                )
                and self._alpha_looks_textlike(
                    layer_img.getchannel("A")
                )
            )
            if matched_by_pattern or matched_by_shape:
                # Safety: refuse to treat layers whose actual
                # opaque content fills most of the canvas as
                # text. Real text rarely exceeds ~60% of the
                # canvas; a layer that big is almost always a
                # vignette, overlay, or texture.
                #
                # Use Image.getbbox() on the alpha channel -
                # this is the bbox of opaque pixels in the
                # rasterized layer, regardless of whether the
                # PNG (or PSD-stored bbox) is canvas-sized
                # with transparent padding.
                content_bbox = (
                    layer_img.getchannel("A").getbbox()
                )
                if content_bbox is None:
                    matched_by_pattern = False
                    matched_by_shape = False
                else:
                    cw = content_bbox[2] - content_bbox[0]
                    ch = content_bbox[3] - content_bbox[1]
                    canvas_area = max(1, canvas_w * canvas_h)
                    if (cw * ch) > 0.6 * canvas_area:
                        matched_by_pattern = False
                        matched_by_shape = False
            is_text_layer = (
                kind == "type"
                or matched_by_pattern
                or matched_by_shape
            )
            if matched_by_shape:
                shape_matched_count += 1
            if (text_recolor_mode != "off"
                    and is_text_layer
                    and not is_replacement):
                orig_rgb = self._sample_layer_dominant_rgb(
                    layer_img
                )
                layer_img, chosen_rgb = self._recolor_text_layer(
                    layer_img=layer_img,
                    canvas=canvas,
                    paste_x=paste_x,
                    paste_y=paste_y,
                    mode=text_recolor_mode,
                    manual_rgb=manual_text_rgb,
                    threshold=auto_contrast_threshold,
                )
                cache_key = lyr.get("original_name") or ""
                if cache_key:
                    text_color_cache[cache_key] = chosen_rgb
                    if orig_rgb is not None:
                        text_color_orig_cache[cache_key] = (
                            orig_rgb
                        )
                    if text_shadow:
                        text_alpha_cache[cache_key] = (
                            layer_img.getchannel("A").copy()
                        )
                recolored_count += 1

                if text_shadow:
                    bg_lum_std = self._sample_bg_lum_std(
                        layer_img.getchannel("A"),
                        canvas, paste_x, paste_y,
                    )
                    if cache_key:
                        text_lum_std_cache[cache_key] = (
                            bg_lum_std
                        )
                    sep_img, sdx, sdy = (
                        self._build_separator_image(
                            layer_img.getchannel("A"),
                            text_rgb=chosen_rgb,
                            bg_lum_std=bg_lum_std,
                        )
                    )
                    if sep_img is not None:
                        canvas.paste(
                            sep_img,
                            (paste_x + sdx, paste_y + sdy),
                            sep_img,
                        )
                        shadow_added_count += 1
                        if cache_key:
                            text_lum = (
                                0.299 * chosen_rgb[0]
                                + 0.587 * chosen_rgb[1]
                                + 0.114 * chosen_rgb[2]
                            ) / 255.0
                            is_boxout = (
                                bg_lum_std
                                >= self.BOXOUT_LUM_STD_THRESHOLD
                            )
                            if is_boxout:
                                effect = (
                                    "white_box"
                                    if text_lum < 0.5
                                    else "black_box"
                                )
                            else:
                                effect = (
                                    "glow"
                                    if text_lum < 0.5
                                    else "shadow"
                                )
                            text_effect_layers[cache_key] = (
                                effect
                            )

            # Alpha-composite onto canvas
            canvas.paste(
                layer_img, (paste_x, paste_y), layer_img
            )
            composited += 1

        if composited == 0 and replacement_mode == "single":
            raise RuntimeError(
                "No layers were composited (all skipped "
                "or missing)"
            )

        recolor_note = ""
        if text_recolor_mode != "off":
            shape_note = (
                f", {shape_matched_count} via shape"
                if shape_matched_count else ""
            )
            recolor_note = (
                f" (recolored {recolored_count} text "
                f"layer(s) via {text_recolor_mode}"
                f"{shape_note})"
            )
        print(
            f"[PSDLayerCompositor] Composited "
            f"{composited} layer(s) into "
            f"{canvas_w}x{canvas_h} canvas"
            f"{recolor_note}"
        )

        # Optional: also write a new .psd by swapping the
        # bottom layer of the replaced range with the
        # replacement_image and hiding any layers above it
        # within the range. Original PSD is never modified.
        saved_psd_path = ""
        if output_psd_path:
            saved_psd_path = self._save_modified_psd(
                manifest=manifest,
                layers=layers,
                replacement_index=replacement_index,
                replacement_end_index=(
                    replacement_end_index
                    if replacement_mode == "replace_range"
                    else -1
                ),
                replacement_pil=replacement_pil,
                replacement_mode=replacement_fit,
                output_psd_path=output_psd_path,
                text_recolor_mode=text_recolor_mode,
                text_color_cache=text_color_cache,
                text_alpha_cache=text_alpha_cache,
                text_lum_std_cache=text_lum_std_cache,
                text_pattern_re=text_pattern_re,
                text_shadow=text_shadow,
                flatten_recolored_text=flatten_recolored_text,
                delete_replaced_layers=delete_replaced_layers,
            )

        # Convert to ComfyUI image tensor
        rgb = canvas.convert("RGB")
        arr = np.array(rgb).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr)[None, ...]

        # Build human-readable change_log
        log = []
        log.append("[PSDLayerCompositor] Change Summary")
        log.append("=" * 40)
        log.append(f"Source folder: {folder_path}")
        log.append(f"Canvas: {canvas_w}x{canvas_h}")
        log.append(f"Background: {background_color}")
        log.append(f"Layer sizing: {sizing}")
        log.append("")
        log.append(f"Layers in manifest: {len(layers_sorted)}")
        log.append(f"  composited:           {composited}")
        log.append(f"  skipped (hidden):     {skipped_visibility}")
        log.append(f"  skipped (missing):    {skipped_missing}")
        log.append(f"  in replacement range: {replaced_range_count}")
        log.append("")

        log.append("Replacement:")
        if replacement_pil is None:
            log.append("  none (no replacement_image provided)")
        else:
            log.append(f"  mode: {replacement_mode}")
            log.append(f"  fit:  {replacement_fit}")
            log.append(
                f"  input size: "
                f"{replacement_pil.width}x{replacement_pil.height}"
            )
            if replacement_mode == "single":
                if replaced_single_index >= 0:
                    log.append(
                        f"  replaced layer index: "
                        f"{replaced_single_index}"
                    )
                    log.append(
                        f'  replaced layer name:  '
                        f'"{replaced_single_name}"'
                    )
                else:
                    log.append(
                        f"  requested index {replacement_index} "
                        f"was not composited (hidden, missing, "
                        f"or out of range)"
                    )
            elif replacement_mode == "replace_range":
                if range_start >= 0:
                    log.append(
                        f"  range: layers "
                        f"{range_start}..{range_end} "
                        f"({range_end - range_start + 1} "
                        f"layer(s))"
                    )
                    log.append(f"  range_fit: {range_fit}")
                else:
                    log.append(
                        "  range not applied "
                        "(replacement_index < 0)"
                    )
            elif replacement_mode == "underlay":
                log.append(
                    "  pasted as underlay below all "
                    "original layers"
                )
        log.append("")

        log.append("Text recolor:")
        if text_recolor_mode == "off":
            log.append("  off")
        else:
            log.append(f"  mode:      {text_recolor_mode}")
            log.append(f"  text_color: {text_color}")
            log.append(
                f"  threshold:  {auto_contrast_threshold}"
            )
            log.append(
                f"  pattern:    {text_layer_pattern!r}"
            )
            log.append(
                f"  layer kinds in manifest: {kinds_seen}"
            )
            log.append(
                f"  type-tagged layers: {type_count}"
            )
            log.append(
                f"  name-pattern matches: {pattern_matches}"
            )
            log.append(
                f"  shape-detected matches: "
                f"{shape_matched_count}"
            )
            log.append(
                f"  recolored: {recolored_count} layer(s)"
            )
            for name, rgb_tuple in text_color_cache.items():
                hex_color = (
                    f"#{rgb_tuple[0]:02X}"
                    f"{rgb_tuple[1]:02X}"
                    f"{rgb_tuple[2]:02X}"
                )
                log.append(f'    - "{name}" -> {hex_color}')
        log.append("")

        log.append("Text shadow:")
        if not text_shadow:
            log.append("  disabled")
        elif text_recolor_mode == "off":
            log.append(
                "  enabled but inactive "
                "(text_recolor_mode is off)"
            )
        else:
            log.append(
                f"  enabled — shadows added: "
                f"{shadow_added_count}"
            )
        log.append("")

        log.append("Output PSD:")
        if saved_psd_path:
            log.append(f"  path: {saved_psd_path}")
        elif output_psd_path:
            log.append(f"  path: {output_psd_path}")
        else:
            log.append("  not written")

        change_log = "\n".join(log)

        # Build sentence-form summary: one line per
        # distinct change. Text size is positional within
        # this workflow: top-most recolored text = large,
        # bottom-most = small, middle = medium.
        sentences = []

        if replacement_pil is not None:
            if replacement_mode == "underlay":
                sentences.append("Added background image.")
            elif (
                (replacement_mode == "single"
                 and replaced_single_index >= 0)
                or (replacement_mode == "replace_range"
                    and range_start >= 0)
            ):
                sentences.append("Changed background.")

        # Map recolored text layer name -> position.top from
        # manifest so we can sort by vertical position.
        text_layer_top: Dict[str, int] = {}
        for lyr in layers_sorted:
            name = lyr.get("original_name", "") or ""
            if name and name in text_color_cache:
                text_layer_top[name] = int(
                    lyr.get("position", {}).get("top", 0)
                )

        # Sort recolored text layers by vertical position
        # (top of canvas first, bottom last).
        sorted_text_names = sorted(
            text_color_cache.keys(),
            key=lambda n: text_layer_top.get(n, 0),
        )

        # Assign size class by position.
        text_layer_size: Dict[str, str] = {}
        n_text = len(sorted_text_names)
        for i, name in enumerate(sorted_text_names):
            if n_text == 1:
                text_layer_size[name] = "large"
            elif n_text == 2:
                text_layer_size[name] = (
                    "large" if i == 0 else "small"
                )
            else:
                if i == 0:
                    text_layer_size[name] = "large"
                elif i == n_text - 1:
                    text_layer_size[name] = "small"
                else:
                    text_layer_size[name] = "medium"

        # Map positional size class to a "where" phrase
        # that follows the word "text".
        position_phrase = {
            "large":  "at the top",
            "medium": "in the middle",
            "small":  "at the bottom",
        }

        def _text_with_position(size: str) -> str:
            where = position_phrase.get(size, "")
            return f"text {where}" if where else "text"

        # Per-(size, orig, new) recolor lines, deduped.
        seen_recolors: set = set()
        for name in sorted_text_names:
            new_rgb = text_color_cache[name]
            new_name = self._color_name(new_rgb)
            orig_rgb = text_color_orig_cache.get(name)
            orig_name = (
                self._color_name(orig_rgb)
                if orig_rgb is not None else None
            )
            size = text_layer_size.get(name, "")
            text_phrase = _text_with_position(size)
            if (orig_name and new_name
                    and orig_name != new_name):
                key = (size, orig_name, new_name)
                if key in seen_recolors:
                    continue
                seen_recolors.add(key)
                sentences.append(
                    f"Changed {text_phrase} from "
                    f"{orig_name} to {new_name}."
                )
            elif new_name and not orig_name:
                key = (size, None, new_name)
                if key in seen_recolors:
                    continue
                seen_recolors.add(key)
                sentences.append(
                    f"Changed {text_phrase} to {new_name}."
                )

        # Per-(size, effect) effect lines, deduped.
        # _build_separator_image picks one of four effects
        # per layer based on text luminance and bg variance.
        effect_phrases = {
            "shadow":    "shadow to",
            "glow":      "glow to",
            "white_box": "white box behind",
            "black_box": "black box behind",
        }
        seen_effects: set = set()
        for name in sorted_text_names:
            effect = text_effect_layers.get(name)
            if not effect:
                continue
            size = text_layer_size.get(name, "")
            key = (size, effect)
            if key in seen_effects:
                continue
            seen_effects.add(key)
            text_phrase = _text_with_position(size)
            phrase = effect_phrases.get(
                effect, "shadow to"
            )
            sentences.append(
                f"Added {phrase} {text_phrase}."
            )

        if not sentences:
            summary = "No changes."
        else:
            summary = " ".join(sentences)

        return (tensor, change_log, summary, saved_psd_path)

    @staticmethod
    def _recolor_text_layer(
        layer_img,
        canvas,
        paste_x,
        paste_y,
        mode,
        manual_rgb,
        threshold,
    ):
        """Return (recolored_rgba_image, chosen_rgb).

        Alpha is preserved so the text's anti-aliased edges
        stay intact. The chosen RGB is also returned so the
        caller can cache it for the PSD-side recolor pass.
        """
        alpha = layer_img.getchannel("A")

        if mode == "manual" and manual_rgb is not None:
            new_rgb = manual_rgb
        elif mode == "complement":
            new_rgb = PSDLayerCompositor._complement_rgb(
                alpha=alpha,
                canvas=canvas,
                paste_x=paste_x,
                paste_y=paste_y,
            )
        else:  # auto_contrast
            new_rgb = PSDLayerCompositor._auto_contrast_rgb(
                alpha=alpha,
                canvas=canvas,
                paste_x=paste_x,
                paste_y=paste_y,
                threshold=threshold,
            )

        recolored = Image.new(
            "RGB", layer_img.size, new_rgb
        )
        recolored.putalpha(alpha)
        return recolored, new_rgb

    @staticmethod
    def _sample_layer_dominant_rgb(layer_img):
        """Alpha-weighted mean RGB of the layer's own
        opaque pixels. Returns None if the layer has no
        opaque content. For solid-color text layers this
        is a good approximation of 'the text color'."""
        arr = np.array(layer_img)
        if arr.ndim != 3 or arr.shape[-1] < 4:
            return None
        a = arr[..., 3].astype(np.float32)
        w = float(a.sum())
        if w == 0.0:
            return None
        rgb = arr[..., :3].astype(np.float32)
        mean_r = (rgb[..., 0] * a).sum() / w
        mean_g = (rgb[..., 1] * a).sum() / w
        mean_b = (rgb[..., 2] * a).sum() / w
        return (
            int(round(mean_r)),
            int(round(mean_g)),
            int(round(mean_b)),
        )

    @staticmethod
    def _color_name(rgb):
        """Map an (r, g, b) tuple to a human-friendly
        name for the sentence-form summary. Falls back to
        '#RRGGBB' for off-palette colors."""
        r, g, b = rgb
        if r >= 240 and g >= 240 and b >= 240:
            return "white"
        if r <= 15 and g <= 15 and b <= 15:
            return "black"
        spread = max(r, g, b) - min(r, g, b)
        if spread <= 15:
            avg = (r + g + b) // 3
            if avg > 192:
                return "light gray"
            if avg < 64:
                return "dark gray"
            return "gray"
        rh, gh, bh = r > 128, g > 128, b > 128
        if rh and gh and not bh:
            return "yellow"
        if rh and bh and not gh:
            return "magenta"
        if gh and bh and not rh:
            return "cyan"
        if rh and not gh and not bh:
            return "red"
        if gh and not rh and not bh:
            return "green"
        if bh and not rh and not gh:
            return "blue"
        return f"#{r:02X}{g:02X}{b:02X}"

    @staticmethod
    def _sample_bg_rgb(alpha, canvas, paste_x, paste_y):
        """Alpha-weighted mean RGB of the canvas region
        beneath the layer. Returns (mean_rgb, weight_sum).
        weight_sum == 0 when the layer is entirely off-
        canvas or has no opaque pixels in the overlap."""
        layer_w, layer_h = alpha.size
        canvas_w, canvas_h = canvas.size

        x0 = max(0, paste_x)
        y0 = max(0, paste_y)
        x1 = min(canvas_w, paste_x + layer_w)
        y1 = min(canvas_h, paste_y + layer_h)
        if x1 <= x0 or y1 <= y0:
            return (0.0, 0.0, 0.0), 0.0

        canvas_crop = canvas.crop((x0, y0, x1, y1))
        layer_x0 = x0 - paste_x
        layer_y0 = y0 - paste_y
        layer_x1 = layer_x0 + (x1 - x0)
        layer_y1 = layer_y0 + (y1 - y0)
        alpha_crop = alpha.crop(
            (layer_x0, layer_y0, layer_x1, layer_y1)
        )

        canvas_arr = np.asarray(
            canvas_crop.convert("RGB"),
            dtype=np.float32,
        )
        alpha_arr = np.asarray(
            alpha_crop, dtype=np.float32
        )
        weight_sum = float(alpha_arr.sum())
        if weight_sum <= 0.0:
            return (0.0, 0.0, 0.0), 0.0

        weighted = canvas_arr * alpha_arr[..., None]
        mean_rgb = (
            weighted.reshape(-1, 3).sum(axis=0) / weight_sum
        )
        return (
            float(mean_rgb[0]),
            float(mean_rgb[1]),
            float(mean_rgb[2]),
        ), weight_sum

    @staticmethod
    def _alpha_looks_textlike(alpha):
        """Returns True if the alpha mask resembles text
        glyphs (thin strokes) rather than a filled shape.

        Method: crop alpha to its content bbox, estimate
        single-line glyph height from contiguous opaque-row
        runs, erode the cropped alpha by ~8% of glyph height,
        and compare opaque-pixel count before vs after. Text
        loses 50%+ of opaque pixels (glyph strokes are mostly
        within one stroke-width of the edge); filled graphics
        keep most pixels.

        Cropping to the bbox first is critical for perf -
        splitters that export every layer at canvas size
        with transparent padding would otherwise force the
        MinFilter to run over millions of zero pixels and
        lock the UI for seconds per layer.

        Used to promote Smart Object / Shape / Fill layers
        into the text-recolor pass when the rasterized
        content actually contains text, common in Chinese
        Photoshop where TypeLayers are auto-wrapped as
        Vector Smart Objects.
        """
        bbox = alpha.getbbox()
        if bbox is None:
            return False
        cl, ct, cr, cb = bbox
        content_h = cb - ct
        content_w = cr - cl
        if content_h <= 0 or content_w <= 0:
            return False

        cropped = alpha.crop(bbox)
        arr = np.asarray(cropped, dtype=np.uint8) > 32
        total = int(arr.sum())
        if total < 100:
            return False

        opaque_rows = arr.any(axis=1)
        edges = np.diff(opaque_rows.astype(np.int8))
        n_lines = int(max(1, (edges == 1).sum()))
        glyph_h = max(8, content_h / n_lines)

        # Cap erosion at 8px (kernel 17) so even huge
        # display headlines don't trigger an O(n*k^2)
        # filter that takes seconds. 8% of glyph height is
        # the natural target; the cap only kicks in for
        # glyphs >= ~100px tall.
        erosion_size = max(1, min(8, int(round(glyph_h * 0.08))))
        kernel = 2 * erosion_size + 1
        eroded = cropped.filter(
            ImageFilter.MinFilter(kernel)
        )
        eroded_arr = (
            np.asarray(eroded, dtype=np.uint8) > 32
        )
        loss_ratio = (
            1.0 - (eroded_arr.sum() / max(1, total))
        )
        return loss_ratio > 0.5

    @staticmethod
    def _sample_bg_lum_std(alpha, canvas, paste_x, paste_y):
        """Alpha-weighted standard deviation of BT.601
        luminance under the glyph (returned in 0..1 range).
        Used to detect cluttered/bimodal bgs that need a
        boxout instead of a halo. Returns 0.0 when the
        layer is entirely off-canvas or fully transparent.
        """
        layer_w, layer_h = alpha.size
        canvas_w, canvas_h = canvas.size

        x0 = max(0, paste_x)
        y0 = max(0, paste_y)
        x1 = min(canvas_w, paste_x + layer_w)
        y1 = min(canvas_h, paste_y + layer_h)
        if x1 <= x0 or y1 <= y0:
            return 0.0

        canvas_crop = canvas.crop((x0, y0, x1, y1))
        layer_x0 = x0 - paste_x
        layer_y0 = y0 - paste_y
        layer_x1 = layer_x0 + (x1 - x0)
        layer_y1 = layer_y0 + (y1 - y0)
        alpha_crop = alpha.crop(
            (layer_x0, layer_y0, layer_x1, layer_y1)
        )

        canvas_arr = np.asarray(
            canvas_crop.convert("RGB"),
            dtype=np.float32,
        )
        alpha_arr = np.asarray(
            alpha_crop, dtype=np.float32
        )
        weight_sum = float(alpha_arr.sum())
        if weight_sum <= 0.0:
            return 0.0

        lum_arr = (
            0.299 * canvas_arr[..., 0]
            + 0.587 * canvas_arr[..., 1]
            + 0.114 * canvas_arr[..., 2]
        ) / 255.0
        weighted_lum_mean = float(
            (lum_arr * alpha_arr).sum() / weight_sum
        )
        var = float(
            (alpha_arr * (lum_arr - weighted_lum_mean) ** 2).sum()
            / weight_sum
        )
        return float(np.sqrt(max(0.0, var)))

    @staticmethod
    def _auto_contrast_rgb(
        alpha,
        canvas,
        paste_x,
        paste_y,
        threshold,
    ):
        """Pick (255,255,255) or (0,0,0) based on the
        alpha-weighted luminance of the canvas region
        beneath the layer."""
        mean_rgb, weight_sum = PSDLayerCompositor._sample_bg_rgb(
            alpha, canvas, paste_x, paste_y
        )
        if weight_sum <= 0.0:
            return (255, 255, 255)

        # ITU-R BT.601 luminance, normalized to 0..1
        avg_lum = (
            0.299 * mean_rgb[0]
            + 0.587 * mean_rgb[1]
            + 0.114 * mean_rgb[2]
        ) / 255.0
        if avg_lum < threshold:
            return (255, 255, 255)
        return (0, 0, 0)

    @staticmethod
    def _complement_rgb(
        alpha,
        canvas,
        paste_x,
        paste_y,
    ):
        """Magazine-cover convention. Picks white, black,
        or one of two iconic magazine accent colors per
        text layer from alpha-weighted bg stats:

        Accent rule (only triggers on clean paper, matte
        black, or plain gray bgs):
          if mean bg saturation < 0.15 AND lum_std < 0.08:
              light neutral (lum >= 0.5) -> magazine red
              dark  neutral (lum <  0.5) -> magazine yellow

        Otherwise default to neutral text:
          white when bg lum < 0.4, black when >= 0.4

        The 0.4 cutoff (not 0.5) biases borderline mid-tones
        toward black - dark text on mid-tone reads more
        cleanly than light text on mid-tone for the same
        contrast delta.

        Bimodal and cluttered bgs are handled separately by
        the separator stage (it picks boxout vs halo from
        bg_lum_std), not here.
        """
        mean_rgb, weight_sum = PSDLayerCompositor._sample_bg_rgb(
            alpha, canvas, paste_x, paste_y
        )
        if weight_sum <= 0.0:
            return (255, 255, 255)

        bg_lum = (
            0.299 * mean_rgb[0]
            + 0.587 * mean_rgb[1]
            + 0.114 * mean_rgb[2]
        ) / 255.0

        # HSV saturation of the mean bg color: 0 = gray,
        # 1 = pure hue. Computed without colorsys so we
        # don't reintroduce the import for one line.
        mx = max(mean_rgb[0], mean_rgb[1], mean_rgb[2])
        mn = min(mean_rgb[0], mean_rgb[1], mean_rgb[2])
        bg_sat = (mx - mn) / mx if mx > 0 else 0.0

        bg_lum_std = PSDLayerCompositor._sample_bg_lum_std(
            alpha, canvas, paste_x, paste_y
        )

        # Neutral + uniform -> magazine accent
        if bg_sat < 0.15 and bg_lum_std < 0.08:
            if bg_lum >= 0.5:
                # Time/Cosmo/Vogue red on light paper
                return (200, 16, 46)
            # National Geographic-esque yellow on dark
            return (255, 213, 0)

        return (255, 255, 255) if bg_lum < 0.4 else (0, 0, 0)

    # Threshold above which a glyph's bg is considered
    # too bimodal/cluttered for a halo and warrants a
    # boxout panel. Magazine convention: any time the bg
    # has both light and dark content under the glyph, a
    # panel is the right call. Empirical bands:
    #   <0.13  uniform / mildly textured    -> halo
    #   >=0.13 bimodal / cluttered / busy   -> boxout
    # (Smooth gradient ~0.05, vintage paper ~0.08,
    # photographic shading ~0.12-0.16, tile mosaic /
    # halftone ~0.18+, heavy line-art clutter 0.25+.)
    BOXOUT_LUM_STD_THRESHOLD = 0.13

    @staticmethod
    def _build_boxout_image(alpha, text_rgb=(0, 0, 0)):
        """Build a magazine-style boxout: a semi-opaque
        rectangular panel sized to the actual opaque
        content of the alpha, plus padding, color-flipped
        to oppose the text fill. Returns (boxout_pil, dx,
        dy) with offsets relative to the alpha's top-left
        - so the caller still pastes at (paste_x + dx,
        paste_y + dy). Returns (None, 0, 0) when the layer
        has no opaque pixels.

        Cropping to alpha.getbbox() (not alpha.size) is
        critical: some splitters export every layer at
        full canvas size with transparent padding, which
        would otherwise produce a canvas-sized solid panel.
        """
        content_bbox = alpha.getbbox()
        if content_bbox is None:
            return None, 0, 0

        text_lum = (
            0.299 * text_rgb[0]
            + 0.587 * text_rgb[1]
            + 0.114 * text_rgb[2]
        ) / 255.0
        if text_lum < 0.5:
            box_color = (255, 255, 255, 220)
        else:
            box_color = (0, 0, 0, 220)

        cl, ct, cr, cb = content_bbox
        cw = cr - cl
        ch = cb - ct

        # Pad scales with single-line glyph height (line
        # count from runs of opaque rows in the cropped
        # content area).
        cropped = alpha.crop(content_bbox)
        arr = np.asarray(cropped, dtype=np.uint8)
        if arr.ndim == 2 and arr.shape[0] > 0:
            opaque_rows = (arr > 32).any(axis=1)
            edges = np.diff(opaque_rows.astype(np.int8))
            n_lines = int(max(1, (edges == 1).sum()))
            glyph_h = max(8, ch / n_lines)
        else:
            glyph_h = max(8, ch)
        # Generous padding around the text - magazine
        # boxouts need breathing room, not a tight crop.
        # 25% of glyph height with min 12 / max 40 px gives
        # editorial-feeling margins at every text size.
        pad = max(12, min(40, int(round(glyph_h * 0.25))))

        out = Image.new(
            "RGBA",
            (cw + 2 * pad, ch + 2 * pad),
            box_color,
        )
        return out, cl - pad, ct - pad

    @staticmethod
    def _build_separator_image(
        alpha, text_rgb, bg_lum_std,
    ):
        """Auto-pick halo (low bg variance) vs boxout
        (high variance) per-layer based on alpha-weighted
        bg luminance std dev. Returns (pil, dx, dy)."""
        if bg_lum_std >= PSDLayerCompositor.BOXOUT_LUM_STD_THRESHOLD:
            return PSDLayerCompositor._build_boxout_image(
                alpha, text_rgb=text_rgb
            )
        return PSDLayerCompositor._build_shadow_image(
            alpha, text_rgb=text_rgb
        )

    @staticmethod
    def _build_shadow_image(alpha, text_rgb=(0, 0, 0)):
        """Build a soft shadow RGBA image from a glyph
        alpha mask. Returns (shadow_pil, dx, dy) where
        (dx, dy) is the offset to apply to the original
        layer's paste_x/paste_y. The shadow pil is padded
        by blur_radius*2 px so the blur isn't clipped at
        the original alpha bounds.

        Color auto-flips by text luminance (BT.601):
          dark text  (lum < 0.5) -> dense white halo,
            no offset, alpha 240 (almost solid - magazine
            outline trick that masks busy textures).
          light text (lum >= 0.5) -> softer black drop,
            offset proportional to glyph height, alpha 180.

        Blur and offset scale with estimated single-line
        glyph height (alpha bbox height divided by line
        count, where line count comes from runs of opaque
        rows in the mask). Caps at sensible bounds so a
        100-line block doesn't ask for a 1px blur.
        """
        text_lum = (
            0.299 * text_rgb[0]
            + 0.587 * text_rgb[1]
            + 0.114 * text_rgb[2]
        ) / 255.0
        is_halo = text_lum < 0.5

        # Estimate single-line glyph height from row density.
        arr = np.asarray(alpha, dtype=np.uint8)
        if arr.ndim == 2 and arr.shape[0] > 0:
            opaque_rows = (arr > 32).any(axis=1)
            edges = np.diff(opaque_rows.astype(np.int8))
            n_lines = int(max(1, (edges == 1).sum()))
            glyph_h = max(8, alpha.size[1] / n_lines)
        else:
            glyph_h = max(8, alpha.size[1])

        # Halo wants chunky blur to mask textured bgs;
        # drop wants a tighter, offset shadow.
        if is_halo:
            blur_radius = max(3, min(16, int(round(glyph_h * 0.07))))
            offset_x = 0
            offset_y = 0
            shadow_color = (255, 255, 255, 240)
        else:
            blur_radius = max(2, min(12, int(round(glyph_h * 0.04))))
            offset = max(2, min(8, int(round(glyph_h * 0.03))))
            offset_x = offset
            offset_y = offset
            shadow_color = (0, 0, 0, 180)
        pad = blur_radius * 2

        aw, ah = alpha.size
        out_w = aw + 2 * pad
        out_h = ah + 2 * pad

        # Init canvas with the shadow's own RGB at alpha 0
        # so GaussianBlur doesn't bleed dark RGB from the
        # transparent border into the visible halo edge
        # (PIL blurs all channels, including RGB, even
        # where alpha is 0 - causes a dark fringe outside
        # the glow if the canvas starts at (0,0,0,0)).
        canvas = Image.new(
            "RGBA",
            (out_w, out_h),
            (shadow_color[0], shadow_color[1], shadow_color[2], 0),
        )
        fill = Image.new(
            "RGBA", (out_w, out_h), shadow_color
        )
        mask = Image.new("L", (out_w, out_h), 0)
        mask.paste(alpha, (pad, pad))
        canvas.paste(fill, (0, 0), mask)
        canvas = canvas.filter(
            ImageFilter.GaussianBlur(radius=blur_radius)
        )
        return canvas, offset_x - pad, offset_y - pad

    @staticmethod
    def _union_bbox(
        layers_sorted,
        start_idx,
        end_idx,
        canvas_w,
        canvas_h,
    ):
        """Union bbox of layers in [start_idx..end_idx],
        clamped to canvas. Falls back to full canvas if no
        layers in range have positive size."""
        x0, y0 = canvas_w, canvas_h
        x1, y1 = 0, 0
        found = False
        for lyr in layers_sorted:
            idx = int(lyr["index"])
            if not (start_idx <= idx <= end_idx):
                continue
            w = int(lyr["size"]["width"])
            h = int(lyr["size"]["height"])
            if w <= 0 or h <= 0:
                continue
            l = int(lyr["position"]["left"])
            t = int(lyr["position"]["top"])
            x0 = min(x0, l)
            y0 = min(y0, t)
            x1 = max(x1, l + w)
            y1 = max(y1, t + h)
            found = True
        if not found:
            return (0, 0, canvas_w, canvas_h)
        # Clamp to canvas
        x0 = max(0, min(x0, canvas_w))
        y0 = max(0, min(y0, canvas_h))
        x1 = max(0, min(x1, canvas_w))
        y1 = max(0, min(y1, canvas_h))
        return (x0, y0, x1, y1)

    @staticmethod
    def _resolve_output_psd_path(user_path):
        """Resolve the user's output_psd_path widget value
        into a concrete filesystem path.

        - Absolute path that ends with a slash OR names an
          existing directory: treated as a destination
          folder. Drops 'PSDComp_NNNNN_.psd' inside it with
          an auto-incrementing counter so successive queues
          don't collide.
        - Absolute file path (with .psd extension or
          otherwise): returned verbatim. Will overwrite if
          the file already exists.
        - Relative / bare prefix: resolved against ComfyUI's
          output folder with an auto-incrementing counter,
          matching the SaveImage convention. e.g.
          'PSDComp' -> '<output>/PSDComp_00001_.psd' on
          first run, '_00002_' on the next, etc.
          'posters/run' -> '<output>/posters/run_00001_.psd';
          subfolders are auto-created.
        """
        path = (user_path or "").strip()
        if not path:
            return path

        if os.path.isabs(path):
            safe_paths.confine(path, "output_psd_path")
            # Directory-style absolute path - autonumber
            # inside it.
            if (
                path.endswith(("/", "\\"))
                or os.path.isdir(path)
            ):
                target_dir = path.rstrip("/\\")
                os.makedirs(target_dir, exist_ok=True)
                counter = 1
                while True:
                    candidate = os.path.join(
                        target_dir,
                        f"PSDComp_{counter:05}_.psd",
                    )
                    if not os.path.exists(candidate):
                        return candidate
                    counter += 1
            # Plain absolute file path - use verbatim.
            return path

        # Strip a trailing .psd if the user typed one - the
        # counter goes between the prefix and the extension.
        if path.lower().endswith(".psd"):
            path = path[: -len(".psd")]
        if not path:
            path = "PSDComp"

        output_dir = folder_paths.get_output_directory()
        full_folder, fname, counter, _, _ = (
            folder_paths.get_save_image_path(path, output_dir)
        )
        os.makedirs(full_folder, exist_ok=True)
        return os.path.join(
            full_folder, f"{fname}_{counter:05}_.psd"
        )

    @staticmethod
    def _flatten_nonraster_layers(psd):
        """Replace SmartObjectLayer / ShapeLayer / FillLayer
        instances with plain PixelLayers built from their
        rasterized preview. psd_tools reads these layer
        types but its rewrite of their descriptor blocks
        doesn't always survive Photoshop's stricter parser
        ('unexpected end-of-file'). Flattening sacrifices
        vector / smart-object editability on those layers
        but produces a Photoshop-readable file.

        TypeLayers are intentionally left alone - text
        recolor relies on them staying editable underneath
        the clip layers we add.

        Returns the number of layers flattened (for logging).
        """
        targets = [
            layer for layer in psd.descendants()
            if isinstance(
                layer,
                (SmartObjectLayer, ShapeLayer, FillLayer),
            )
        ]

        flattened = 0
        for layer in targets:
            parent = layer.parent
            if parent is None:
                continue
            idx = None
            for i, child in enumerate(parent):
                if child is layer:
                    idx = i
                    break
            if idx is None:
                continue

            try:
                pil = layer.composite()
            except Exception:
                continue
            if pil is None:
                continue
            if pil.mode != "RGBA":
                pil = pil.convert("RGBA")

            old_name = layer.name
            old_top = int(layer.top)
            old_left = int(layer.left)
            old_opacity = int(layer.opacity)
            old_visible = bool(layer.visible)
            old_blend = layer.blend_mode
            old_clipping = bool(
                getattr(layer, "clipping", False)
            )

            # ASCII placeholder name + Unicode-safe setter,
            # mirroring replace_psd_layer_pixels' pattern.
            new_layer = PixelLayer.frompil(
                pil,
                parent,
                name="Layer",
                top=old_top,
                left=old_left,
                compression=Compression.RLE,
            )
            new_layer.name = old_name
            new_layer.opacity = old_opacity
            new_layer.visible = old_visible
            new_layer.blend_mode = old_blend
            new_layer.clipping = old_clipping

            replace_layer_in_parent(parent, idx, new_layer)
            flattened += 1

        return flattened

    def _save_modified_psd(
        self,
        manifest,
        layers,
        replacement_index,
        replacement_pil,
        replacement_mode,
        output_psd_path,
        replacement_end_index=-1,
        text_recolor_mode="off",
        text_color_cache=None,
        text_alpha_cache=None,
        text_lum_std_cache=None,
        text_pattern_re=None,
        text_shadow=False,
        flatten_recolored_text=False,
        delete_replaced_layers=False,
    ):
        """Open the source PSD, swap one layer, save anew.

        Source PSD path comes from the manifest. The target
        layer name is resolved from the manifest using
        replacement_index. The original PSD is never
        overwritten - output_psd_path must differ.

        When replacement_end_index > replacement_index, this
        operates in range mode: the bottom layer of the
        range gets the replacement pixels, and every layer
        above it within the range is hidden (visible=False)
        in the saved PSD. Mirrors the flat composite where
        those layers were collectively replaced by one
        image.

        When text_recolor_mode is set and text_color_cache
        is non-empty, also insert a clipping PixelLayer
        above each TypeLayer whose name appears in the
        cache, filled with that layer's chosen color. The
        TypeLayers themselves are untouched - text stays
        editable in Photoshop.
        """
        if replacement_pil is None:
            raise ValueError(
                "output_psd_path is set but no "
                "replacement_image was provided - "
                "nothing to swap"
            )
        if replacement_index < 0:
            raise ValueError(
                "output_psd_path is set but "
                "replacement_index is -1 (no replacement)"
            )

        source_psd_path = manifest.get("source_psd", "")
        if not source_psd_path:
            raise RuntimeError(
                "Manifest has no source_psd - cannot save "
                "modified PSD"
            )
        source_psd_path = safe_paths.confine(source_psd_path, "source_psd")
        if not os.path.isfile(source_psd_path):
            raise FileNotFoundError(
                f"Original PSD not found at "
                f"{source_psd_path}"
            )

        # Resolve output path. Bare prefix or relative path
        # routes through ComfyUI's output folder with an
        # auto-incrementing counter (matches SaveImage
        # convention). Absolute path is used verbatim.
        output_psd_path = (
            PSDLayerCompositor._resolve_output_psd_path(
                output_psd_path
            )
        )

        if (
            os.path.abspath(output_psd_path)
            == os.path.abspath(source_psd_path)
        ):
            raise ValueError(
                "output_psd_path must differ from the "
                "original PSD path - refusing to overwrite "
                f"the source: {source_psd_path}"
            )

        target = next(
            (
                lyr for lyr in layers
                if int(lyr["index"]) == replacement_index
            ),
            None,
        )
        if target is None:
            raise ValueError(
                f"replacement_index {replacement_index} "
                f"not found in manifest"
            )
        target_name = target.get("original_name", "")
        if not target_name:
            raise ValueError(
                f"Manifest layer at index "
                f"{replacement_index} has no original_name"
            )

        out_dir = os.path.dirname(
            os.path.abspath(output_psd_path)
        )
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        psd = PSDImage.open(source_psd_path)
        old_name = replace_psd_layer_pixels(
            psd,
            target_name,
            replacement_pil,
            replacement_mode,
        )

        # Range mode: hide every layer above the bottom of
        # the replaced range. Mirrors the flat composite,
        # where those layers were swallowed by the single
        # replacement image. When delete_replaced_layers is
        # True, those layers are removed from the saved PSD
        # entirely instead of just hidden.
        hidden_count = 0
        deleted_count = 0
        if replacement_end_index > replacement_index:
            from .psd_utils import find_layer_by_name
            for idx in range(
                replacement_index + 1,
                replacement_end_index + 1,
            ):
                hide_target = next(
                    (
                        lyr for lyr in layers
                        if int(lyr["index"]) == idx
                    ),
                    None,
                )
                if hide_target is None:
                    continue
                hide_name = hide_target.get(
                    "original_name", ""
                )
                if not hide_name:
                    continue
                hit = find_layer_by_name(psd, hide_name)
                if hit is None:
                    continue
                hide_parent, hide_idx, layer_obj = hit
                if delete_replaced_layers:
                    del hide_parent[hide_idx]
                    deleted_count += 1
                else:
                    layer_obj.visible = False
                    hidden_count += 1

        clip_count = 0
        if text_recolor_mode != "off" and text_color_cache:
            clip_count = self._apply_text_clipping_overlays(
                psd,
                text_color_cache,
                text_pattern_re,
                alpha_cache=text_alpha_cache,
                lum_std_cache=text_lum_std_cache,
                text_shadow=text_shadow,
                flatten_recolored_text=flatten_recolored_text,
            )

        # psd_tools' rewrite of Smart Object / Shape / Fill
        # descriptor blocks doesn't always survive
        # Photoshop's stricter parser, producing files that
        # open in psd_tools but EOF in Photoshop. Flatten
        # those layer types to plain PixelLayers before
        # save. TypeLayers are left alone so text recolor
        # via clip layers keeps the underlying text
        # editable.
        flattened_count = (
            PSDLayerCompositor._flatten_nonraster_layers(psd)
        )

        # Force flush + fsync so the file is fully on disk
        # before any reader (Photoshop on a WSL /mnt/c
        # mount, etc.) tries to open it. Without fsync,
        # Photoshop on Windows can race the WSL writer and
        # see a truncated file ("unexpected end-of-file").
        with open(output_psd_path, "wb") as fp:
            psd.save(fp)
            fp.flush()
            try:
                os.fsync(fp.fileno())
            except (OSError, AttributeError):
                # fsync isn't available on every fs/fp;
                # silent failure is fine - flush already
                # happened above.
                pass

        # Sanity check: re-open the saved file with
        # psd_tools. Always log the result so the user can
        # tell at a glance whether the file is structurally
        # valid PSD bytes (and thus any "EOF in Photoshop"
        # is a Photoshop-side / smart-object quirk) vs.
        # genuinely corrupt (we wrote bad bytes).
        try:
            file_size = os.path.getsize(output_psd_path)
            reopened = PSDImage.open(output_psd_path)
            n_layers = len(list(reopened.descendants()))
            print(
                f"[PSDLayerCompositor] post-save validation:"
                f" psd_tools re-opened {file_size} bytes,"
                f" {n_layers} descendant layer(s) - OK"
            )
        except Exception as e:
            print(
                f"[PSDLayerCompositor] WARNING: saved PSD "
                f"failed re-open by psd_tools "
                f"({file_size} bytes): "
                f"{type(e).__name__}: {e}"
            )

        clip_note = ""
        if clip_count:
            clip_note = (
                f", added {clip_count} text recolor "
                f"clipping layer(s)"
            )
        hidden_note = ""
        if hidden_count:
            hidden_note = (
                f", hid {hidden_count} layer(s) in range "
                f"{replacement_index+1}-"
                f"{replacement_end_index}"
            )
        if deleted_count:
            hidden_note = (
                f", deleted {deleted_count} layer(s) in "
                f"range {replacement_index+1}-"
                f"{replacement_end_index}"
            )
        flattened_note = ""
        if flattened_count:
            flattened_note = (
                f", flattened {flattened_count} smart/"
                f"shape/fill layer(s) for Photoshop "
                f"compatibility"
            )
        print(
            f"[PSDLayerCompositor] Wrote modified PSD to "
            f"{output_psd_path} (replaced layer "
            f"'{old_name}' at index {replacement_index}"
            f"{hidden_note}{clip_note}{flattened_note})"
        )
        return output_psd_path

    @staticmethod
    def _apply_text_clipping_overlays(
        psd,
        color_cache,
        text_pattern_re=None,
        alpha_cache=None,
        lum_std_cache=None,
        text_shadow=False,
        flatten_recolored_text=False,
    ):
        """For each layer in psd that is either a TypeLayer
        OR has a name matching text_pattern_re, and whose
        name is in color_cache, apply the chosen recolor.

        Default (flatten_recolored_text=False): insert a
        same-sized solid-color PixelLayer directly above
        the original with clipping=True. TypeLayers stay
        editable; rasterized pixel layers stay as their
        original pixels with the clipping color baked over.

        flatten_recolored_text=True: rasterize each
        matched layer in place - replace it with a flat
        PixelLayer whose RGB is the chosen color and whose
        alpha is the layer's existing rasterized alpha.
        Text editability is lost for those layers, but the
        saved PSD has a clean structure with no
        clipping-layer indirection. Useful for downstream
        handoffs.

        When text_shadow is True and alpha_cache has an
        entry for the layer, also insert a soft drop-shadow
        PixelLayer directly below the text. Final z-order
        per text node (clip path): shadow, text, recolor_clip.
        Flatten path: shadow, flat_recolored_text.

        Returns the number of recolor operations applied
        (shadow layers are not counted separately).
        """
        # Snapshot first - we mutate parent layer lists
        # below.
        text_layers = [
            layer for layer in psd.descendants()
            if (
                isinstance(layer, TypeLayer)
                or (
                    text_pattern_re is not None
                    and bool(
                        text_pattern_re.search(
                            layer.name or ""
                        )
                    )
                )
            )
        ]

        added = 0
        for text_layer in text_layers:
            color = color_cache.get(text_layer.name)
            if color is None:
                continue

            left = int(text_layer.left)
            top = int(text_layer.top)
            width = int(text_layer.width)
            height = int(text_layer.height)
            if width <= 0 or height <= 0:
                continue

            parent = text_layer.parent
            if parent is None:
                continue
            # Find current idx by identity. We may have
            # inserted earlier siblings already, so the
            # idx must be re-resolved here.
            idx = None
            for i, child in enumerate(parent):
                if child is text_layer:
                    idx = i
                    break
            if idx is None:
                continue

            if text_shadow and alpha_cache:
                alpha = alpha_cache.get(text_layer.name)
                if alpha is not None and alpha.size[0] > 0:
                    bg_lum_std = 0.0
                    if lum_std_cache is not None:
                        bg_lum_std = float(
                            lum_std_cache.get(
                                text_layer.name, 0.0
                            )
                        )
                    shadow_pil, sdx, sdy = (
                        PSDLayerCompositor._build_separator_image(
                            alpha,
                            text_rgb=color,
                            bg_lum_std=bg_lum_std,
                        )
                    )
                    if shadow_pil is None:
                        continue
                    is_boxout = (
                        bg_lum_std
                        >= PSDLayerCompositor.BOXOUT_LUM_STD_THRESHOLD
                    )
                    sep_kind = "boxout" if is_boxout else "shadow"
                    shadow_layer = PixelLayer.frompil(
                        shadow_pil,
                        parent,
                        name=sep_kind,
                        top=top + sdy,
                        left=left + sdx,
                        compression=Compression.RLE,
                    )
                    shadow_layer.name = (
                        f"{text_layer.name} - {sep_kind}"
                    )
                    shadow_layer.opacity = 255
                    shadow_layer.visible = True
                    shadow_layer.blend_mode = BlendMode.NORMAL
                    shadow_layer.clipping = False
                    # Insert at idx pushes text from idx
                    # to idx+1; shadow ends up visually
                    # below the text.
                    parent.insert(idx, shadow_layer)
                    # Re-resolve text layer's new idx for
                    # the recolor clip insert below.
                    for i, child in enumerate(parent):
                        if child is text_layer:
                            idx = i
                            break

            if flatten_recolored_text:
                # Rasterize the text layer in place: take
                # its current alpha (the glyph shape) and
                # paint the chosen color through it. The
                # result is a flat PixelLayer with no
                # clipping indirection - cleaner for
                # downstream handoff, but the text is no
                # longer editable in Photoshop.
                try:
                    rasterized = text_layer.composite()
                except Exception:
                    rasterized = None
                if rasterized is None:
                    continue
                if rasterized.mode != "RGBA":
                    rasterized = rasterized.convert("RGBA")
                alpha_chan = rasterized.getchannel("A")
                flat_rgb = Image.new(
                    "RGB", rasterized.size, color
                )
                flat_rgb.putalpha(alpha_chan)

                old_name = text_layer.name
                old_opacity = int(text_layer.opacity)
                old_visible = bool(text_layer.visible)
                old_blend = text_layer.blend_mode

                new_layer = PixelLayer.frompil(
                    flat_rgb,
                    parent,
                    name="Layer",
                    top=top,
                    left=left,
                    compression=Compression.RLE,
                )
                new_layer.name = old_name
                new_layer.opacity = old_opacity
                new_layer.visible = old_visible
                new_layer.blend_mode = old_blend
                new_layer.clipping = False
                replace_layer_in_parent(parent, idx, new_layer)
                added += 1
                continue

            fill_pil = Image.new(
                "RGBA",
                (width, height),
                (color[0], color[1], color[2], 255),
            )
            clip_layer = PixelLayer.frompil(
                fill_pil,
                parent,
                name="recolor",
                top=top,
                left=left,
                compression=Compression.RLE,
            )
            # Set the human-readable name through the
            # property setter so non-ASCII glyphs route
            # through the tagged-block path.
            clip_layer.name = f"{text_layer.name} - recolor"
            clip_layer.opacity = 255
            clip_layer.visible = True
            clip_layer.blend_mode = BlendMode.NORMAL
            clip_layer.clipping = True

            # Insert at idx + 1 so the clip layer sits
            # visually above the text layer (psd_tools
            # internal lists are bottom-to-top).
            parent.insert(idx + 1, clip_layer)
            added += 1

        return added


NODE_CLASS_MAPPINGS = {
    "PSDLayerCompositor": PSDLayerCompositor,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PSDLayerCompositor": "PSD Layer Compositor",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
