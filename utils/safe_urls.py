"""
Confinement for server addresses that come from a workflow.

A node that contacts an address from its inputs can be pointed at any
machine the ComfyUI computer can reach. The address must be loopback,
or a host the machine owner listed in TRENT_ALLOWED_HOSTS (separated by
commas, read from the environment only). No ComfyUI import here: the
local LLM nodes also load from the offline tests and dev tools.
"""

import ipaddress
import os
from urllib.parse import urlsplit

HOSTS_ENV = "TRENT_ALLOWED_HOSTS"


def confine_url(url, what="server address"):
    """
    Return `url` when its host is loopback or listed in TRENT_ALLOWED_HOSTS.

    Raises ValueError for an address that is not http(s) and
    PermissionError for any other host.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError(f"{what} must be an http or https address: {url}")
    extra = {
        entry.strip().lower()
        for entry in os.environ.get(HOSTS_ENV, "").split(",")
        if entry.strip()
    }
    if host == "localhost" or host in extra:
        return url
    try:
        if ipaddress.ip_address(host).is_loopback:
            return url
    except ValueError:
        pass
    raise PermissionError(
        f"{what} is not on this computer: {url}. Use a 127.0.0.1 address, "
        f"or add the host to the {HOSTS_ENV} environment variable and "
        f"restart ComfyUI."
    )
