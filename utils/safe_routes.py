"""
Guard for the HTTP routes that TrentNodes adds to the ComfyUI server.

ComfyUI has no login, so any program or web page that can reach the
server can call a route. A TrentNodes route answers only when all of
these are true:

- The request is local: the browser address and the connection are both
  this computer and no proxy forwarded the request. A request to any
  other address is refused unless the machine owner listed that name in
  TRENT_SERVER_NAMES (separated by commas, read from the environment
  only, never from a workflow or a request). The Host header decides
  first, because a web page cannot change it. X-Forwarded-Host is read
  only for a request that a proxy forwarded, and only after Host passed.
- The request does not come from another web site.
- The request carries the session token. The token changes at each
  ComfyUI start, and only GET /trent/session gives it, to a request
  that passes the first two checks.

No ComfyUI import here, so the offline tests can load it.
"""

import functools
import hmac
import ipaddress
import os
import secrets
from urllib.parse import urlsplit

from aiohttp import web

NAMES_ENV = "TRENT_SERVER_NAMES"
TOKEN_HEADER = "X-Trent-Session"
PROXY_HEADERS = ("Forwarded", "Via", "X-Real-IP", "CF-Connecting-IP", "True-Client-IP")
CROSS_SITE = "TrentNodes routes do not answer requests from other web sites."

_token = secrets.token_urlsafe(32)


def _loopback(host):
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _host_port(netloc):
    try:
        parts = urlsplit("//" + netloc)
        return (parts.hostname or "").lower(), parts.port
    except ValueError:
        return "", None


def _proxied(headers):
    return any(name in headers for name in PROXY_HEADERS) or any(
        name.lower().startswith("x-forwarded-") for name in headers
    )


def _elsewhere(host):
    if host and not _loopback(host):
        how = f"To use them at {host}, add that name to"
    else:
        how = ("To use them through a proxy or from another computer, add the "
               "name that you type in the browser to")
    return (
        "TrentNodes buttons and dialogs work only on the ComfyUI computer. "
        f"{how} the {NAMES_ENV} environment variable and restart ComfyUI."
    )


def refusal(request):
    """Why this request is refused, or None when it is local and same-site."""
    headers = request.headers
    # A loopback name in the list would open the routes to every proxy.
    names = {
        name.strip().lower()
        for name in os.environ.get(NAMES_ENV, "").split(",")
        if name.strip() and not _loopback(name.strip().lower())
    }
    host, port = _host_port(headers.get("Host", ""))
    local = _loopback(host) and _loopback(request.remote or "")
    if not local and host not in names:
        return _elsewhere(host)
    proxied = _proxied(headers)
    if proxied:
        # The browser used the address that the proxy reports, or Host
        # when the proxy keeps it. That address must be a listed name.
        forwarded = headers.get("X-Forwarded-Host", "").split(",")[0].strip()
        if forwarded:
            host, port = _host_port(forwarded)
        if host not in names:
            return _elsewhere(host)
    if headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
        return CROSS_SITE
    origin = headers.get("Origin")
    if origin:
        origin_host, origin_port = _host_port(urlsplit(origin).netloc)
        # A proxy can drop the port from the address, so only then is a
        # missing port not compared.
        if origin_host != host or (origin_port != port and (port or not proxied)):
            return CROSS_SITE
    return None


def _denied(reason, retry=False):
    return web.json_response({"ok": False, "error": reason, "retry": retry}, status=403)


async def session(request):
    """GET /trent/session: the token of this ComfyUI run, for the local page."""
    reason = refusal(request)
    if reason:
        return _denied(reason)
    return web.json_response(
        {"ok": True, "token": _token}, headers={"Cache-Control": "no-store"}
    )


def guard(handler):
    """Answer 403 unless the request is local, same-site and has the token."""
    @functools.wraps(handler)
    async def guarded(request):
        reason = refusal(request)
        if reason:
            return _denied(reason)
        sent = request.headers.get(TOKEN_HEADER, "")
        if not hmac.compare_digest(sent.encode(), _token.encode()):
            return _denied("The session token is missing or old.", retry=True)
        return await handler(request)
    return guarded
