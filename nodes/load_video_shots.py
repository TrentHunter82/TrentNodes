"""
Sawed-off Shot Load - upload a video, cut it into shots, hand out one shot.

The video is analyzed once at thumbnail size, so a long film never has to
fit in memory. Only the selected shot is decoded at full size, together
with its slice of the audio. Set the shot widget to increment and queue
a batch to walk through every shot.
"""

import hashlib
import json
import os
from fractions import Fraction

import av
import numpy as np
import torch

import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl, io
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_extras.nodes_video import preview_input_video, save_video_preview

from ..utils.cut_detect import DETECTOR_CHOICES, detect_shots
from ..utils.cut_detect.detectors import OSC_PROCESS_SIZE

LOG_PREFIX = "[SawedOffShotLoad]"


def _analyze(path, detector, sensitivity, min_shot_frames):
    """Frame timestamps and shot starts of a video.

    The result is kept on disk. A shot number then means the same frames
    in every session, even if 'auto' would pick another detector later.
    """
    stat = os.stat(path)
    key = json.dumps([os.path.abspath(path), stat.st_mtime_ns, stat.st_size, detector, round(sensitivity, 3), min_shot_frames])
    cache_dir = os.path.join(folder_paths.get_user_directory(), "default", "trentnodes", "shot_cache")
    cache = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest() + ".json")
    if os.path.isfile(cache):
        with open(cache) as f:
            return json.load(f)

    width, height = OSC_PROCESS_SIZE
    pts, thumbs = [], []
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or 24)
        # Matroska and WebM do not store a frame count.
        total = stream.frames or round((container.duration or 0) / av.time_base * fps)
        pbar = comfy.utils.ProgressBar(total)
        for frame in container.decode(stream):
            # VideoFromFile drops frames before pts 0, so the count must too.
            if frame.pts < 0:
                continue
            pts.append(frame.pts)
            thumbs.append(frame.to_ndarray(width=width, height=height, format="rgb24", interpolation="AREA"))
            if len(pts) % 64 == 0:
                pbar.update_absolute(len(pts))
        time_base = stream.time_base
        pbar.update_absolute(total)

    shots = detect_shots(
        torch.from_numpy(np.stack(thumbs)), fps=fps, detector=detector,
        sensitivity=sensitivity, min_shot_frames=min_shot_frames,
    )
    if shots.fallback:
        print(f"{LOG_PREFIX} WARNING: asked for '{shots.requested}', ran '{shots.detector}'")
    print(f"{LOG_PREFIX} {shots.detector} found {len(shots.shots)} shots in {len(pts)} frames")

    # Only the starts are kept: a shot runs to the next start, so dissolve
    # frames stay on the tail of the earlier shot and every start is clean.
    result = {
        "pts": pts,
        "time_base": [time_base.numerator, time_base.denominator],
        "fps": fps,
        "starts": [s.start_frame for s in shots.shots],
        "detector": shots.detector,
    }
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache + ".tmp", "w") as f:
        json.dump(result, f)
    os.replace(cache + ".tmp", cache)
    return result


class LoadVideoShots(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["video"])
        return io.Schema(
            node_id="TrentLoadVideoShots",
            display_name="Sawed-off Shot Load",
            category="Trent/Video",
            has_intermediate_output=True,
            # Lets the Analyze button run this node alone.
            is_output_node=True,
            description="Upload a video and get its frames and audio. Turn on split_into_shots, click Analyze to find every cut, then get one shot at a time with a zero-padded shot number for file names.",
            search_aliases=["load video", "upload video", "shot", "scene split", "cut video", "shot number"],
            inputs=[
                io.Combo.Input("file", options=sorted(files), upload=io.UploadType.video),
                io.Boolean.Input("split_into_shots", default=True,
                    tooltip="On: find the cuts and output one shot. Off: output the whole video."),
                io.Int.Input("shot", default=0, min=0, max=99999, control_after_generate=io.ControlAfterGenerate.fixed,
                    tooltip="Which shot to output. The first shot is 0. Set the control to increment and queue a batch to go through every shot. A number past the last shot sends nothing out, so extra runs in a batch do no work."),
                io.Int.Input("digits", default=5, min=1, max=12,
                    tooltip="Length of the shot_number text. 5 gives 00000, 3 gives 000."),
                io.Int.Input("add_frames_start", default=0, min=-9999, max=9999,
                    tooltip="Frames to add before the shot when the cut looks late. A negative number removes frames from the start."),
                io.Int.Input("add_frames_end", default=0, min=-9999, max=9999,
                    tooltip="Frames to add after the shot when the cut looks early. A negative number removes frames from the end."),
                io.Combo.Input("detector", options=list(DETECTOR_CHOICES), default="auto", advanced=True,
                    tooltip="auto uses OmniShotCut, then TransNetV2, then the frame-difference detector. Only omnishotcut finds dissolves, wipes and fades."),
                io.Float.Input("sensitivity", default=0.5, min=0.0, max=1.0, step=0.05, advanced=True,
                    tooltip="Higher finds more cuts. omnishotcut ignores it."),
                io.Int.Input("min_shot_frames", default=4, min=1, max=240, advanced=True,
                    tooltip="Shots shorter than this join the shot before them."),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="shot_number", tooltip="The shot index as zero-padded text, for file names."),
                io.Int.Output(display_name="shot_count", tooltip="Number of shots in the video."),
                io.Float.Output(display_name="fps"),
                io.Int.Output(display_name="frame_count"),
                io.Int.Output(display_name="start_frame", tooltip="Frame of the source video where this shot starts. The first frame is 0."),
                io.Int.Output(display_name="end_frame", tooltip="Last frame of this shot in the source video."),
            ],
        )

    @classmethod
    def execute(cls, file, split_into_shots, shot, digits, add_frames_start, add_frames_end, detector, sensitivity, min_shot_frames) -> io.NodeOutput:
        path = folder_paths.get_annotated_filepath(file)
        if not split_into_shots:
            components = InputImpl.VideoFromFile(path).get_components()
            frames = components.images.shape[0]
            fps = float(components.frame_rate)
            status = f"whole video | frames 0-{frames - 1} ({frames}) | {frames / fps:.2f} s"
            return io.NodeOutput(components.images, components.audio, f"{0:0{digits}d}", 1, fps, frames, 0, frames - 1, ui={**preview_input_video(file).as_dict(), "text": (status,)})

        analysis = _analyze(path, detector, sensitivity, min_shot_frames)
        pts, starts = analysis["pts"], analysis["starts"]
        if shot >= len(starts):
            # A batch that runs past the last shot must not fail or render a
            # shot twice, so the shot outputs stop everything connected to them.
            block = ExecutionBlocker(None)
            status = f"no shot {shot} | this video has {len(starts)} shots (0 to {len(starts) - 1})"
            print(f"{LOG_PREFIX} {status}")
            return io.NodeOutput(block, block, block, len(starts), analysis["fps"], block, block, block, ui={**preview_input_video(file).as_dict(), "text": (status,), "shots": (len(starts),), "no_shot": (True,)})

        # VideoFromFile trims with int(seconds / time_base). A thousandth
        # of a tick past the frame keeps that on the frame's own pts.
        time_base = Fraction(*analysis["time_base"])

        def seconds(frame):
            return float((pts[frame] + Fraction(1, 1000)) * time_base)

        # The adjusted range stays inside the video and keeps one frame.
        start = min(max(starts[shot] - add_frames_start, 0), len(pts) - 1)
        end = (starts[shot + 1] if shot + 1 < len(starts) else len(pts)) + add_frames_end
        end = min(max(end, start + 1), len(pts))
        start_time = seconds(start) if start else 0.0
        duration = seconds(end) - start_time if end < len(pts) else 0.0
        components = InputImpl.VideoFromFile(path, start_time=start_time, duration=duration).get_components()
        frames = components.images.shape[0]
        fps = float(components.frame_rate)
        number = f"{shot:0{digits}d}"
        status = f"shot {number} of {len(starts)} | frames {start}-{end - 1} ({frames}) | {frames / fps:.2f} s | {analysis['detector']}"
        preview = save_video_preview(InputImpl.VideoFromComponents(components))
        return io.NodeOutput(components.images, components.audio, number, len(starts), fps, frames, start, end - 1, ui={**preview.as_dict(), "text": (status,), "shots": (len(starts),)})

    @classmethod
    def fingerprint_inputs(cls, file, **kwargs):
        return os.path.getmtime(folder_paths.get_annotated_filepath(file))

    @classmethod
    def validate_inputs(cls, file):
        if not folder_paths.exists_annotated_filepath(file):
            return "Invalid video file: {}".format(file)
        return True


NODE_CLASS_MAPPINGS = {"TrentLoadVideoShots": LoadVideoShots}
NODE_DISPLAY_NAME_MAPPINGS = {"TrentLoadVideoShots": "Sawed-off Shot Load"}
