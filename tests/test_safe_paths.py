"""
Path and server-address confinement: the helper, the three routes, and
the nodes that take a path or an address from a workflow. Runs in the
real comfy environment (no server) against a throwaway sandbox, so no
real ComfyUI folder is read or written. Run from the ComfyUI root:

    venv/bin/python custom_nodes/TrentNodes/tests/test_safe_paths.py
"""

import asyncio
import importlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(PKG))

sys.path.insert(0, ROOT)

pkg = types.ModuleType("TrentNodes")
pkg.__path__ = [PKG]
sys.modules["TrentNodes"] = pkg
for sub in ("nodes", "utils"):
    m = types.ModuleType(f"TrentNodes.{sub}")
    m.__path__ = [os.path.join(PKG, sub)]
    sys.modules[f"TrentNodes.{sub}"] = m

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import folder_paths  # noqa: E402

BOX = os.path.realpath(tempfile.mkdtemp(prefix="trent_safe_paths_"))
INPUT, OUTPUT, TEMP, OUTSIDE, EXTRA = (
    os.path.join(BOX, name)
    for name in ("input", "output", "temp", "outside", "extra")
)
for folder in (INPUT, OUTPUT, TEMP, OUTSIDE, EXTRA):
    os.makedirs(folder)
folder_paths.set_input_directory(INPUT)
folder_paths.set_output_directory(OUTPUT)
folder_paths.set_temp_directory(TEMP)
os.environ.pop("TRENT_ALLOWED_PATHS", None)
os.environ.pop("TRENT_ALLOWED_HOSTS", None)

safe_paths = importlib.import_module("TrentNodes.utils.safe_paths")
safe_urls = importlib.import_module("TrentNodes.utils.safe_urls")

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")


def raised(fn, *args, **kwargs):
    """Name of the exception class `fn` raised, or None."""
    try:
        fn(*args, **kwargs)
    except Exception as err:  # noqa: BLE001 - the class name is the result
        return type(err).__name__
    return None


def refused(name, fn, *args, **kwargs):
    got = raised(fn, *args, **kwargs)
    check(name, got == "PermissionError", f"(got {got})")


def node(module, cls):
    return getattr(importlib.import_module(f"TrentNodes.nodes.{module}"), cls)


def call(obj, **given):
    """Run a node with its widget defaults for every input not given."""
    kwargs = {}
    spec = obj.INPUT_TYPES()
    for group in ("required", "optional"):
        for name, conf in spec.get(group, {}).items():
            opts = conf[1] if len(conf) > 1 and isinstance(conf[1], dict) else {}
            if isinstance(conf[0], (list, tuple)):
                kwargs[name] = opts.get("default", conf[0][0] if conf[0] else None)
            else:
                kwargs[name] = opts.get("default")
    kwargs.update(given)
    fn = getattr(obj, obj.FUNCTION)
    params = inspect.signature(fn).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(**kwargs)


def write(path, text="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def picture(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(path)
    return path


def tree(folder):
    return sorted(
        os.path.join(base, name)
        for base, dirs, files in os.walk(folder) for name in dirs + files
    )


secret = write(os.path.join(OUTSIDE, "secret.txt"), "top secret\n")
secret_json = write(os.path.join(OUTSIDE, "secret.json"), '{"steps": 4}')
outside_pic = picture(os.path.join(OUTSIDE, "pic.png"))
decoy = picture(os.path.join(OUTSIDE, "1_of_1__pixel__a.png"))
write(os.path.join(INPUT, "notes", "a.txt"), "line a\nline b\n")
write(os.path.join(INPUT, "notes", "b.txt"), "second file\n")
write(os.path.join(INPUT, "params.json"), '{"steps": 8}')
picture(os.path.join(INPUT, "pics", "1.png"))
picture(os.path.join(INPUT, "pics", "2.png"))
os.symlink(OUTSIDE, os.path.join(INPUT, "link"))
os.symlink(secret, os.path.join(INPUT, "link.txt"))
before = tree(OUTSIDE)

print("\n== helper: paths ==")
confine, inside = safe_paths.confine, safe_paths.inside
check("input file is allowed", confine(os.path.join(INPUT, "notes", "a.txt")) == os.path.join(INPUT, "notes", "a.txt"))
check("output root is allowed", confine(OUTPUT) == OUTPUT)
check("temp path that does not exist yet is allowed", confine(os.path.join(TEMP, "new", "x.png")) == os.path.join(TEMP, "new", "x.png"))
refused("outside file", confine, secret)
refused("system file", confine, "/etc/hostname")
refused("ComfyUI folder itself", confine, ROOT)
refused("node pack folder", confine, PKG)
refused("parent traversal", confine, os.path.join(INPUT, "..", "outside", "secret.txt"))
refused("sibling with the same prefix", confine, INPUT + "_evil")
refused("symlinked folder that leaves the root", confine, os.path.join(INPUT, "link", "secret.txt"))
refused("symlinked file that leaves the root", confine, os.path.join(INPUT, "link.txt"))
check("empty path raises ValueError", raised(confine, "  ") == "ValueError")

os.environ["TRENT_ALLOWED_PATHS"] = os.pathsep.join([EXTRA, OUTSIDE])
check("allowlist admits a listed folder", confine(secret) == secret)
refused("allowlist admits nothing else", confine, "/etc/hostname")
check("allowlist shows in allowed_roots", OUTSIDE in safe_paths.allowed_roots() and len(safe_paths.allowed_roots()) == 5)
del os.environ["TRENT_ALLOWED_PATHS"]
refused("allowlist is gone when the variable is gone", confine, secret)

check("inside joins a plain name", inside(INPUT, "a.txt") == os.path.join(INPUT, "a.txt"))
check("inside keeps a recursive pattern", inside(INPUT, "**/*.png") == os.path.join(INPUT, "**/*.png"))
refused("inside rejects ..", inside, INPUT, "../outside/*.png")
refused("inside rejects .. after a folder", inside, INPUT, "pics/../../outside/pic.png")
refused("inside rejects a backslash ..", inside, INPUT, "..\\outside")
refused("inside rejects an absolute pattern", inside, INPUT, "/etc/*")

print("\n== helper: server addresses ==")
url = safe_urls.confine_url
for good in ("http://127.0.0.1:8735", "http://127.0.0.1:8735/v1", "http://localhost:1234/v1", "https://[::1]:8000", "http://127.0.0.2:9"):
    check(f"local address {good}", url(good) == good)
for bad in ("http://example.com:8000/v1", "http://192.168.1.20:8735", "http://127.0.0.1@example.com/", "http://localhost.example.com/", "http://2130706433/", "http://0.0.0.0:8000"):
    refused(f"remote address {bad}", url, bad)
for odd in ("127.0.0.1:8735", "ftp://127.0.0.1/x", "file:///etc/hostname", ""):
    check(f"not http: {odd!r}", raised(url, odd) == "ValueError")
os.environ["TRENT_ALLOWED_HOSTS"] = "gpu-box, 192.168.1.20"
check("host allowlist admits a listed host", url("http://192.168.1.20:8735") and url("http://GPU-BOX:8000/v1"))
refused("host allowlist admits nothing else", url, "http://example.com/")
del os.environ["TRENT_ALLOWED_HOSTS"]

print("\n== text and JSON nodes ==")
Loader = node("Custom_Utility_Nodes", "CUN_TextFileLineLoader")
refused("Text File Line Loader: outside file", Loader().load_file_line, secret, "t", "index", 0)
refused("Text File Line Loader: symlink to outside", Loader().load_file_line, os.path.join(INPUT, "link.txt"), "t", "index", 0)
changed = Loader.IS_CHANGED(secret, "index")
check("Text File Line Loader: IS_CHANGED does not hash an outside file", isinstance(changed, float) and math.isnan(changed))
check("Text File Line Loader: IS_CHANGED hashes an input file", isinstance(Loader.IS_CHANGED(os.path.join(INPUT, "notes", "a.txt"), "index"), str))

Cowboy = node("text_file_cowboy", "TextFileCowboy")
refused("Text File Cowboy: outside folder", call, Cowboy(), directory=OUTSIDE)
refused("Text File Cowboy: key leaves the folder", call, Cowboy(), directory=os.path.join(INPUT, "notes"), filename_key="../../outside/secret")
refused("Text File Cowboy: absolute key", call, Cowboy(), directory=os.path.join(INPUT, "notes"), filename_key=os.path.join(OUTSIDE, "secret"))
out = call(Cowboy(), directory=os.path.join(INPUT, "notes"), filename_key="b")
check("Text File Cowboy: reads a keyed input file", out[0] == "second file\n", f"(got {out[0]!r})")
out = call(Cowboy(), directory=os.path.join(INPUT, "notes"), index=0)
check("Text File Cowboy: reads by index", out[0] == "line a\nline b\n")

Extract = node("json_extractor", "JSONParamsExtractorNode")
refused("JSON Params Extractor: outside file", Extract().extract_and_format, "{}", secret_json, "")
check("JSON Params Extractor: reads an input file", "8" in Extract().extract_and_format("{}", os.path.join(INPUT, "params.json"), "")[0])
check("JSON Params Extractor: text input still works", "6" in Extract().extract_and_format('{"steps": 6}', "", "")[0])

print("\n== file transfer nodes ==")
Transfer = node("smart_file_transfer", "SmartFileTransferNode")
src = write(os.path.join(INPUT, "move_me.txt"), "payload")
msg, final, ok = call(Transfer(), source_path=secret, destination_path=OUTPUT, operation="copy")
check("Smart File Transfer: outside source", not ok and msg.startswith("Permission error"), f"({msg[:60]})")
msg, final, ok = call(Transfer(), source_path=src, destination_path=os.path.join(OUTSIDE, "drop"), operation="move")
check("Smart File Transfer: outside destination", not ok and msg.startswith("Permission error") and os.path.isfile(src))
msg, final, ok = call(Transfer(), source_path=src, destination_path=OUTPUT, operation="copy", custom_filename="../outside/evil.txt")
check("Smart File Transfer: custom name leaves the folder", not ok and msg.startswith("Permission error"))
msg, final, ok = call(Transfer(), source_path=src, destination_path=os.path.join(OUTPUT, "kept"), operation="copy")
check("Smart File Transfer: copy inside the roots", ok and os.path.isfile(os.path.join(OUTPUT, "kept", "move_me.txt")), f"({msg[:60]})")

Create = node("smart_file_transfer", "FileCollisionTestNode")
msg, ok = Create().create_test_file(os.path.join(OUTSIDE, "made"), "x")
check("Create Text File: outside path", not ok and "outside the allowed folders" in msg)
msg, ok = Create().create_test_file(os.path.join(OUTPUT, "made"), "x")
check("Create Text File: output path", ok and os.path.isfile(os.path.join(OUTPUT, "made.txt")))

Listing = node("smart_file_transfer", "FileListNode")
check("List Directory Files: outside folder", "secret.txt" not in Listing().list_directory_files(OUTSIDE, False)[0])
check("List Directory Files: input folder", "a.txt" in Listing().list_directory_files(os.path.join(INPUT, "notes"), False)[0])

print("\n== folder nodes ==")
Images = node("image_folder_cowboy", "ImageFolderCowboy")
refused("Image Folder Cowboy: outside folder", Images().discover_files, OUTSIDE, "*.png")
refused("Image Folder Cowboy: pattern with ..", Images().discover_files, os.path.join(INPUT, "pics"), "../../outside/*.png")
refused("Image Folder Cowboy: absolute pattern", Images().discover_files, os.path.join(INPUT, "pics"), os.path.join(OUTSIDE, "*.png"))
check("Image Folder Cowboy: finds input pictures", len(Images().discover_files(os.path.join(INPUT, "pics"), "*.png")) == 2)
found = Images().discover_files(INPUT, "pics/**/*.png, **/*.png")
check("Image Folder Cowboy: recursive pattern skips a linked folder that leaves the root", sorted(os.path.basename(f) for f in found) == ["1.png", "2.png"], f"({found})")

Videos = node("video_folder_cowboy", "VideoFolderCowboy")
refused("Video Folder Cowboy: outside folder", Videos().discover_files, OUTSIDE, "*.mp4")
refused("Video Folder Cowboy: pattern with ..", Videos().discover_files, INPUT, "../outside/*.mp4")

Refs = node("ref_folder_cowboy", "RefFolderCowboy")
refused("Ref Folder Cowboy: outside folder", Refs().load_refs, OUTSIDE)
refused("Ref Folder Cowboy: key leaves the folder", Refs().load_refs, os.path.join(INPUT, "pics"), "../../outside")
check("Ref Folder Cowboy: IS_CHANGED lists input pictures", "1.png" in Refs.IS_CHANGED(os.path.join(INPUT, "pics")))

Latest = node("get_latest_image_from_folder", "GetLatestImageFromFolder")
refused("Get Latest Image: outside folder", call, Latest(), folder_path=os.path.join(OUTSIDE, "watch"))
check("Get Latest Image: outside folder is not created", not os.path.exists(os.path.join(OUTSIDE, "watch")))
check("Get Latest Image: input folder", call(Latest(), folder_path=os.path.join(INPUT, "pics"))[0].shape[-1] == 3)

for module, cls, label in (
    ("LatestVideoFinalFrameFromDirNode", "LatestVideoFinalFrameNode", "Latest Video Final Frame"),
    ("latest_video_last_frames_node", "LatestVideoLastFramesNode", "Latest Video Last N Frames"),
):
    finder = node(module, cls)()._find_video_files
    refused(f"{label}: outside folder", finder, OUTSIDE, True, "mp4")
    refused(f"{label}: extension with ..", finder, INPUT, False, "mp4/../../outside/pic.png")
    check(f"{label}: input folder", finder(INPUT, True, "mp4") == [])

Analyzer = node("video_folderanalyzer_node", "VideoFolderAnalyzer")
refused("Video Folder Analyzer: outside folder", call, Analyzer(), folder_path=OUTSIDE)
refused("Video Folder Analyzer: extension with ..", call, Analyzer(), folder_path=INPUT, file_extensions="mp4/../../outside/x")
check("Video Folder Analyzer: input folder", "No video files" in call(Analyzer(), folder_path=INPUT)[0])

print("\n== PSD nodes ==")
layers = os.path.join(INPUT, "layers")
picture(os.path.join(layers, "0.png"))
manifest = {"canvas_width": 8, "canvas_height": 8, "layers": [
    {"index": 0, "filename": "0.png", "visible": True, "position": {"left": 0, "top": 0}},
]}
write(os.path.join(layers, "_manifest.json"), json.dumps(manifest))
bad_layers = os.path.join(INPUT, "bad_layers")
manifest["layers"][0]["filename"] = "../../outside/pic.png"
write(os.path.join(bad_layers, "_manifest.json"), json.dumps(manifest))

for module, cls, label in (
    ("psd_layer_flatten", "PSDLayerFlatten", "PSD Layer Flatten"),
    ("psd_layer_flatten_rgba", "PSDLayerFlattenRGBA", "PSD Layer Flatten (RGBA)"),
):
    obj = node(module, cls)()
    refused(f"{label}: outside folder", call, obj, folder_path=OUTSIDE)
    refused(f"{label}: manifest file name leaves the folder", call, obj, folder_path=bad_layers)
    check(f"{label}: input folder", call(obj, folder_path=layers)[0].shape[1:3] == (8, 8))

refused("PSD Layer Loader: outside folder", call, node("psd_layer_loader", "PSDLayerLoader")(), folder_path=OUTSIDE)
refused("PSD Background Detect: outside folder", call, node("psd_background_detect", "PSDBackgroundDetect")(), folder_path=OUTSIDE)
refused("PSD Layer Names: outside file", call, node("psd_layer_names", "PSDLayerNames")(), psd_path=os.path.join(OUTSIDE, "a.psd"))
refused("PSD Layer Compositor: outside folder", call, node("psd_layer_compositor", "PSDLayerCompositor")(), folder_path=OUTSIDE)

fake_psd = write(os.path.join(INPUT, "fake.psd"), "not a psd")
Save = node("psd_layer_save_as_psd", "PSDLayerSaveAsPSD")
refused("PSD Layer Save As PSD: outside source", call, Save(), original_psd_path=os.path.join(OUTSIDE, "a.psd"), output_psd_path=os.path.join(OUTPUT, "b.psd"))
refused("PSD Layer Save As PSD: outside output", call, Save(), original_psd_path=fake_psd, target_layer_name="a", output_psd_path=os.path.join(OUTSIDE, "new", "b.psd"))
check("PSD Layer Save As PSD: outside output folder is not created", not os.path.exists(os.path.join(OUTSIDE, "new")))

Split = node("psd_layer_splitter", "PSDLayerSplitter")
refused("PSD Layer Splitter: outside source", call, Split(), psd_path=os.path.join(OUTSIDE, "a.psd"), output_dir=os.path.join(OUTPUT, "split"))
refused("PSD Layer Splitter: outside output folder", call, Split(), psd_path=fake_psd, output_dir=OUTSIDE)
check("PSD Layer Splitter: old layer file outside is not deleted", os.path.isfile(decoy))

resolve = node("psd_layer_compositor", "PSDLayerCompositor")._resolve_output_psd_path
refused("PSD Layer Compositor: outside output folder", resolve, os.path.join(OUTSIDE, "comp") + "/")
refused("PSD Layer Compositor: outside output file", resolve, os.path.join(OUTSIDE, "comp.psd"))
check("PSD Layer Compositor: bare prefix lands in output", resolve("PSDComp").startswith(OUTPUT + os.sep))
check("PSD Layer Compositor: output folder form", resolve(OUTPUT + "/").startswith(OUTPUT + os.sep))

print("\n== writers and long video ==")
Chop = node("chop_cuts", "ChopCuts")
refused("Chop Cuts: outside output folder", call, Chop(), images=torch.zeros(2, 8, 8, 3), output_folder=os.path.join(OUTSIDE, "cuts"))
check("Chop Cuts: outside folder is not created", not os.path.exists(os.path.join(OUTSIDE, "cuts")))

Encode = node("h3_video_chain", "H3EncodeLongVideo")
refused("H3 Encode Long Video: outside file", Encode().encode, os.path.join(OUTSIDE, "clip.mp4"), None, 20)

print("\n== input-folder loaders (the core resolver confines these) ==")
multi = importlib.import_module("TrentNodes.nodes.multi_load_cowboy")
slot = multi.slot_names()[0]
answer = multi.MultiLoadCowboy.VALIDATE_INPUTS(**{slot: outside_pic})
check("Multi Load Cowboy: absolute outside path is not found", isinstance(answer, str) and "not found" in answer)
answer = multi.MultiLoadCowboy.VALIDATE_INPUTS(**{slot: "../outside/pic.png"})
check("Multi Load Cowboy: traversal is not found", isinstance(answer, str) and "not found" in answer)
check("Multi Load Cowboy: input picture is accepted", multi.MultiLoadCowboy.VALIDATE_INPUTS(**{slot: "pics/1.png"}) is True)

Shots = node("load_video_shots", "LoadVideoShots")
check("Load Video Shots: outside path is invalid", Shots.validate_inputs(outside_pic) is not True)
check("Load Video Shots: input file is valid", Shots.validate_inputs("pics/1.png") is True)

print("\n== server address nodes ==")
llama = importlib.import_module("TrentNodes.utils.llamacpp_server")
reached = []
llama.attach = lambda *args, **kwargs: reached.append(args) or (_ for _ in ()).throw(RuntimeError("attach reached"))
remote = "http://203.0.113.9:8080"
for module, cls, label, extra in (
    ("local_llm_chat", "LocalLLMChat", "Ask Local LLM", {"prompt": "hello", "input_text": "", "history_json": ""}),
    ("h3_skill_promptor", "H3SkillPromptor", "H3 Skill Promptor", {}),
    ("h3_audio_soundscaper", "H3AudioSoundscaper", "H3 Audio Soundscaper", {"video_prompt": "rain", "scene_context": ""}),
):
    refused(f"{label}: remote base_url", call, node(module, cls)(), base_url=remote, **extra)
    count = len(reached)
    raised(call, node(module, cls)(), base_url="http://127.0.0.1:9", **extra)
    check(f"{label}: local base_url reaches the server code", len(reached) == count + 1 and reached[-1][0] == "http://127.0.0.1:9")
check("no remote address reached attach", all(a[0] != remote for a in reached) and len(reached) == 3)

Molmo = node("molmo3_ground", "TrentMolmo3Ground")
refused("Molmo3 Ground: remote server_url", call, Molmo(), images=torch.zeros(1, 8, 8, 3), prompt="cat", server_url="http://203.0.113.9:8000/v1")

print("\n== routes ==")
import aiohttp.web as web  # noqa: E402

fake = types.ModuleType("server")
fake.web = web
fake.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=web.RouteTableDef()))
real_server = sys.modules.get("server")
sys.modules["server"] = fake
routes = importlib.import_module("TrentNodes.server")
if real_server is not None:
    sys.modules["server"] = real_server
else:
    del sys.modules["server"]


# A local request with the session token; test_safe_routes.py covers the guard.
safe_routes = importlib.import_module("TrentNodes.utils.safe_routes")
LOCAL = {"remote": "127.0.0.1", "headers": {"Host": "127.0.0.1:8188", "X-Trent-Session": safe_routes._token}}


def get(handler, **query):
    request = types.SimpleNamespace(rel_url=types.SimpleNamespace(query=query), **LOCAL)
    response = asyncio.run(handler(request))
    return response.status, json.loads(response.text)


def post(handler, body):
    async def body_json():
        return body
    response = asyncio.run(handler(types.SimpleNamespace(json=body_json, **LOCAL)))
    return response.status, json.loads(response.text)


status, items = get(routes.browse_folder, path="")
check("browse: empty path lists only the allowed roots", status == 200 and sorted(items) == sorted(r + os.sep for r in (INPUT, OUTPUT, TEMP)), f"({items})")
status, items = get(routes.browse_folder, path=INPUT)
check("browse: input folder", status == 200 and "notes" + os.sep in items and "params.json" in items)
for target in (OUTSIDE, "/", "/etc", os.path.expanduser("~"), os.path.join(INPUT, ".."), os.path.join(INPUT, "link")):
    status, items = get(routes.browse_folder, path=target)
    check(f"browse: {target} is refused", status == 403 and items == [])

status, result = get(routes.validate_path, path=os.path.join(INPUT, "pics"), type="dir")
check("validate_path: input folder", status == 200 and result["valid"] and result["count"] == 2)
there = get(routes.validate_path, path=OUTSIDE)
gone = get(routes.validate_path, path=os.path.join(OUTSIDE, "no_such_folder"))
check("validate_path: outside folder is refused", there[0] == 403 and not there[1]["valid"] and "TRENT_ALLOWED_PATHS" in there[1]["error"])
check("validate_path: the answer does not show whether an outside path exists", there == gone)

there = post(routes.extract_first_frame, {"video": outside_pic})
gone = post(routes.extract_first_frame, {"video": os.path.join(OUTSIDE, "no_such.mp4")})
check("first_frame: outside file is refused", there[0] == 403 and not there[1]["ok"])
check("first_frame: same status for an outside path that does not exist", gone[0] == 403)
check("first_frame: traversal from the input folder is refused", post(routes.extract_first_frame, {"video": "../outside/pic.png"})[0] == 403)
check("first_frame: missing input file is 404", post(routes.extract_first_frame, {"video": "no_such.mp4"})[0] == 404)
if shutil.which("ffmpeg"):
    clip = os.path.join(INPUT, "clip.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=0.2", clip], check=True)
    status, result = post(routes.extract_first_frame, {"video": "clip.mp4"})
    check("first_frame: input video gives a picture in the input folder", status == 200 and os.path.isfile(os.path.join(INPUT, result.get("filename", "-"))), f"({result})")
    status, result = post(routes.extract_first_frame, {"video": clip})
    check("first_frame: full path inside the input folder", status == 200 and result["ok"])

print("\n== side effects ==")
check("nothing was written, moved or deleted outside the roots", tree(OUTSIDE) == before, f"({sorted(set(tree(OUTSIDE)) ^ set(before))})")

shutil.rmtree(BOX, ignore_errors=True)
print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
for name in FAIL:
    print(f"  FAILED: {name}")
sys.exit(1 if FAIL else 0)
