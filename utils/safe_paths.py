"""
Confinement for paths that come from a workflow or from an HTTP request.

ComfyUI has no login, so a node input or a route parameter can come
from anyone who can reach the server. A path must resolve inside the
ComfyUI input, output or temp folder, or inside a folder the machine
owner listed in TRENT_ALLOWED_PATHS (separated by os.pathsep). The
variable is read from the environment only, never from a workflow or a
request. Server addresses have the same kind of rule in safe_urls.
"""

import os

import folder_paths

PATHS_ENV = "TRENT_ALLOWED_PATHS"


def allowed_roots():
    """Real paths of the folders that workflow paths may resolve into."""
    roots = [
        folder_paths.get_input_directory(),
        folder_paths.get_output_directory(),
        folder_paths.get_temp_directory(),
    ]
    roots += os.environ.get(PATHS_ENV, "").split(os.pathsep)
    return [
        os.path.realpath(os.path.expanduser(root.strip()))
        for root in roots if root and root.strip()
    ]


def _within(key, root):
    try:
        return os.path.commonpath([key, root]) == root
    except ValueError:
        # Different drive on Windows.
        return False


def confine(path, what="path"):
    """
    Return the real path of `path` when it is inside an allowed root.

    Symlinks are resolved first, so a link inside an allowed root that
    points outside is rejected. Raises ValueError for an empty path and
    PermissionError for a path outside every root.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{what} is empty")
    real = os.path.realpath(os.path.expanduser(path.strip()))
    key = os.path.normcase(real)
    if any(_within(key, os.path.normcase(root)) for root in allowed_roots()):
        return real
    raise PermissionError(
        f"{what} is outside the allowed folders: {path}. Use the ComfyUI "
        f"input, output or temp folder, or add the folder to the "
        f"{PATHS_ENV} environment variable and restart ComfyUI."
    )


def inside(directory, name, what="name"):
    """
    Join a file name or glob pattern from a workflow onto `directory`.

    The name must be relative and without ".." parts, so every match
    stays below `directory`. Confine `directory` first; this check is
    for the many files below it, where one realpath per file is too
    slow on network and Windows drives.
    """
    parts = name.replace("\\", "/").split("/")
    if os.path.isabs(name) or os.path.splitdrive(name)[0] or ".." in parts:
        raise PermissionError(f"{what} must stay inside its folder: {name}")
    return os.path.join(directory, name)


def keep_inside(paths):
    """
    Drop the paths whose folder resolves outside the allowed roots.

    For the result of a recursive listing, where a linked subfolder can
    lead outside. It costs one realpath per folder, not per file, and
    does not resolve a link that is itself a file.
    """
    roots = [os.path.normcase(root) for root in allowed_roots()]
    verdict = {}
    kept = []
    for path in paths:
        folder = os.path.dirname(path)
        if folder not in verdict:
            key = os.path.normcase(os.path.realpath(folder))
            verdict[folder] = any(_within(key, root) for root in roots)
        if verdict[folder]:
            kept.append(path)
    return kept
