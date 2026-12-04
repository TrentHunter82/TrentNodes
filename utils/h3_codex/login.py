"""Codex ChatGPT sign-in from the node: one device-code login process at a time."""

import os
import re
import subprocess
import tempfile
import threading
import time

from .client import CodexError, CodexSession, executable

if os.name != "nt":
    import pty

LINK = re.compile(r"https://\S+")
CODE = re.compile(r"\b[A-Z0-9]{4}-[A-Z0-9]{4,6}\b")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_login = {"process": None, "text": ""}
_lock = threading.Lock()


def signed_in():
    session = CodexSession(tempfile.gettempdir(), "", timeout=60)
    try:
        return session.start().account_type() == "chatgpt"
    except CodexError:
        return False
    finally:
        session.close()


def _read(read):
    while chunk := read():
        _login["text"] += ANSI.sub("", chunk)


def _spawn():
    command = [executable(), "login", "--device-auth"]
    if os.name == "nt":
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
        read = lambda: process.stdout.readline()
    else:
        # Codex prints the device code only to a terminal.
        parent, child = pty.openpty()
        process = subprocess.Popen(command, stdin=child, stdout=child, stderr=child, start_new_session=True)
        os.close(child)

        def read():
            try:
                return os.read(parent, 1024).decode("utf-8", "replace")
            except OSError:  # the pty closes with EIO when codex exits
                return ""
    threading.Thread(target=_read, args=(read,), daemon=True).start()
    return process


def start():
    """Start `codex login --device-auth`, or reuse the running one, and return its link and one-time code."""
    with _lock:
        process = _login["process"]
        if process is None or process.poll() is not None:
            _login["text"] = ""
            process = _login["process"] = _spawn()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        link, code = LINK.search(_login["text"]), CODE.search(_login["text"])
        if link and code:
            return {"url": link.group(0), "code": code.group(0)}
        if process.poll() is not None:
            break
        time.sleep(0.1)
    raise CodexError("Codex did not print a sign-in code. Run codex login --device-auth in a terminal.")


def status():
    process = _login["process"]
    running = process is not None and process.poll() is None
    return {"running": running, "signed_in": not running and signed_in()}
