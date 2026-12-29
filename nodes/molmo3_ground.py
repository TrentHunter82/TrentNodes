"""Molmo3 Ground: a mask and points from a text prompt.

The node sends each frame to a Molmo3 vLLM server (allenai/molmo3-vllm,
OpenAI-style API) and reads the grounding document that the server
returns. The model does not run in the ComfyUI process, so the node adds
no Python dependency. Start the server with tools/molmo3_server.sh.
"""
import base64
import io
import json
import urllib.error
import urllib.request

import numpy as np
import torch
from PIL import Image

from ..utils import safe_urls

try:  # ComfyUI runtime; absent in unit tests
    import comfy.model_management as mm
    import comfy.utils as comfy_utils
except Exception:  # noqa: BLE001
    mm = None
    comfy_utils = None

TASKS = {
    "segment": "Segment {prompt}.",
    "point": "Point to {prompt}.",
    "raw": "{prompt}",
}
POINT_TYPES = ("points", "points_3d", "points_normal")
START_HINT = (
    "Start the Molmo3 server first: "
    "bash custom_nodes/TrentNodes/tools/molmo3_server.sh"
)


def rle_counts(counts):
    """Return the run lengths of a COCO RLE (list or compressed string)."""
    if isinstance(counts, (list, tuple)):
        return [int(c) for c in counts]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    runs = []
    pos = 0
    while pos < len(counts):
        value = 0
        shift = 0
        more = True
        while more:
            char = ord(counts[pos]) - 48
            value |= (char & 0x1F) << (5 * shift)
            more = bool(char & 0x20)
            pos += 1
            shift += 1
            if not more and (char & 0x10):
                value |= -1 << (5 * shift)
        if len(runs) > 2:
            value += runs[-2]
        runs.append(value)
    return runs


def rle_to_mask(rle):
    """Decode one COCO RLE dict to a bool array [H, W]."""
    height, width = (int(v) for v in rle["size"])
    runs = rle_counts(rle["counts"])
    if sum(runs) != height * width or min(runs, default=0) < 0:
        raise ValueError(
            f"Molmo3 mask RLE does not match its size {height}x{width}."
        )
    flat = np.zeros(height * width, dtype=bool)
    pos = 0
    for index, run in enumerate(runs):
        if index % 2:
            flat[pos:pos + run] = True
        pos += run
    # COCO masks are column-major.
    return flat.reshape((width, height)).T


def image_to_data_url(frame):
    """Encode one IMAGE frame [H, W, C] in 0..1 as a PNG data URL."""
    array = (frame[..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy()
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG", compress_level=1)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data}"


def request_document(server_url, model, data_url, text, max_tokens, timeout):
    """Send one picture and one prompt. Return the grounding document."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": text},
        ]}],
        "max_tokens": int(max_tokens),
        "temperature": 0,
        "vllm_xargs": {"grounding": "json_objects"},
    }
    url = server_url.rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(
            f"Molmo3 server at {url} returned HTTP {error.code}: {detail}"
        ) from error
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(
            f"No answer from the Molmo3 server at {url} ({error}). "
            f"{START_HINT}"
        ) from error
    content = body["choices"][0]["message"]["content"]
    try:
        document = json.loads(content)
    except (TypeError, ValueError):
        document = None
    if not isinstance(document, dict):
        # The server gave plain text (for example, grounding mode not set).
        document = {"text": content or "", "multi_modal": []}
    document.setdefault("multi_modal", [])
    return document


def resize_mask(mask, height, width):
    """Resize a bool array to [height, width] when the sizes differ."""
    if mask.shape == (height, width):
        return torch.from_numpy(mask.astype(np.float32))
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    tensor = torch.nn.functional.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False
    )
    return (tensor[0, 0] > 0.5).float()


def read_document(document, height, width, min_confidence):
    """Return (mask [H, W], points list) for one frame's document."""
    mask = torch.zeros((height, width), dtype=torch.float32)
    points = []
    for element in document.get("multi_modal") or []:
        confidence = element.get("confidence")
        if confidence is not None and confidence < min_confidence:
            continue
        kind = element.get("type")
        if kind == "segmentation":
            for rle in element.get("masks") or []:
                decoded = resize_mask(rle_to_mask(rle), height, width)
                mask = torch.maximum(mask, decoded)
        elif kind in POINT_TYPES:
            for coordinate in element.get("coordinates") or []:
                if coordinate.get("x") is None or coordinate.get("y") is None:
                    continue
                point = {
                    "x": round(float(coordinate["x"]), 2),
                    "y": round(float(coordinate["y"]), 2),
                    "label": element.get("label", ""),
                    "confidence": confidence,
                }
                for key in ("depth", "nx", "ny", "nz"):
                    if coordinate.get(key) is not None:
                        point[key] = coordinate[key]
                points.append(point)
    return mask, points


def draw_preview(frame, mask, points):
    """Return the frame with the mask tinted and the points marked."""
    preview = frame[..., :3].clone().float()
    tint = torch.tensor([1.0, 0.2, 0.6])
    alpha = mask.unsqueeze(-1) * 0.5
    preview = preview * (1 - alpha) + tint * alpha
    height, width = mask.shape
    radius = max(2, round(min(height, width) / 150))
    for point in points:
        x, y = round(point["x"]), round(point["y"])
        y1, y2 = max(0, y - radius), min(height, y + radius + 1)
        x1, x2 = max(0, x - radius), min(width, x + radius + 1)
        preview[y1:y2, x1:x2] = torch.tensor([0.0, 1.0, 0.3])
    return preview


class TrentMolmo3Ground:
    DISPLAY_NAME = "Molmo3 Ground (Mask + Points)"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Picture or batch. The node sends each frame to the server as one request."}),
                "prompt": ("STRING", {"default": "the person", "multiline": True, "tooltip": "What to find, for example 'the red jacket'. With task 'raw', this is the full prompt."}),
                "task": (list(TASKS), {"default": "segment", "tooltip": "segment: mask from 'Segment <prompt>.' point: points from 'Point to <prompt>.' raw: send the prompt with no change."}),
                "min_confidence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Ignore results below this confidence. 0 keeps all results."}),
                "max_tokens": ("INT", {"default": 256, "min": 16, "max": 4096, "tooltip": "Maximum length of the answer. Masks and points need few tokens."}),
                "server_url": ("STRING", {"default": "http://127.0.0.1:8000/v1", "tooltip": "Address of the Molmo3 vLLM server."}),
                "model": ("STRING", {"default": "molmo3", "tooltip": "The --served-model-name of the server."}),
                "timeout_seconds": ("INT", {"default": 120, "min": 5, "max": 3600, "tooltip": "Maximum time to wait for one frame."}),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("mask", "preview", "points_json", "text", "documents_json")
    FUNCTION = "ground"
    CATEGORY = "Trent/VLM"
    DESCRIPTION = (
        "Makes a mask and points from a text prompt with Molmo3 (Ai2). "
        "The model runs in a separate vLLM server, started with "
        "tools/molmo3_server.sh. Each frame is one request, so a batch "
        "gives one mask per frame. points_json holds one list of points "
        "per frame, in pixels of the input picture."
    )

    def ground(self, images, prompt, task="segment", min_confidence=0.0,
               max_tokens=256, server_url="http://127.0.0.1:8000/v1",
               model="molmo3", timeout_seconds=120):
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Use one of {list(TASKS)}.")
        prompt = (prompt or "").strip().rstrip(".") if task != "raw" else (prompt or "").strip()
        if not prompt:
            raise ValueError("The prompt is empty. Tell Molmo3 what to find.")
        if not server_url.strip():
            raise ValueError("The server_url is empty.")
        server_url = safe_urls.confine_url(server_url.strip(), "server_url")
        if images.dim() == 3:
            images = images.unsqueeze(0)
        text = TASKS[task].format(prompt=prompt)
        batch, height, width = images.shape[0], images.shape[1], images.shape[2]

        progress = comfy_utils.ProgressBar(batch) if comfy_utils else None
        masks, previews, all_points, texts, documents = [], [], [], [], []
        for index in range(batch):
            if mm is not None:
                mm.throw_exception_if_processing_interrupted()
            document = request_document(
                server_url.strip(), model.strip(),
                image_to_data_url(images[index]), text,
                max_tokens, timeout_seconds,
            )
            mask, points = read_document(document, height, width, min_confidence)
            masks.append(mask)
            previews.append(draw_preview(images[index].cpu(), mask, points))
            all_points.append(points)
            texts.append(str(document.get("text", "")))
            documents.append(document)
            if progress:
                progress.update(1)

        return (
            torch.stack(masks),
            torch.stack(previews),
            json.dumps(all_points),
            "\n".join(texts),
            json.dumps(documents),
        )


NODE_CLASS_MAPPINGS = {"TrentMolmo3Ground": TrentMolmo3Ground}
NODE_DISPLAY_NAME_MAPPINGS = {"TrentMolmo3Ground": "Molmo3 Ground (Mask + Points)"}
