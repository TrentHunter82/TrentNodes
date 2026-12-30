"""
The guard on the TrentNodes server routes: local, same-site, session token.

Runs the real route table of server.py on a throwaway aiohttp server.
The modules behind the handlers that start a program or need a model
are replaced, so no program starts and no real folder is written. Run
from the ComfyUI root:

    venv/bin/python custom_nodes/TrentNodes/tests/test_safe_routes.py
"""

import asyncio
import importlib
import os
import re
import sys
import tempfile
import types

import aiohttp.web as web
from aiohttp.test_utils import TestClient, TestServer
from multidict import CIMultiDict

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(PKG))

sys.path.insert(0, ROOT)

for name, folder in (("TrentNodes", PKG), ("TrentNodes.nodes", os.path.join(PKG, "nodes")),
                     ("TrentNodes.utils", os.path.join(PKG, "utils")),
                     ("TrentNodes.utils.h3_codex", os.path.join(PKG, "utils", "h3_codex"))):
    module = types.ModuleType(name)
    module.__path__ = [folder]
    sys.modules[name] = module

import folder_paths  # noqa: E402

BOX = os.path.realpath(tempfile.mkdtemp(prefix="trent_safe_routes_"))
for part in ("input", "output", "temp"):
    os.makedirs(os.path.join(BOX, part))
folder_paths.set_input_directory(os.path.join(BOX, "input"))
folder_paths.set_output_directory(os.path.join(BOX, "output"))
folder_paths.set_temp_directory(os.path.join(BOX, "temp"))
for variable in ("TRENT_ALLOWED_PATHS", "TRENT_SERVER_NAMES"):
    os.environ.pop(variable, None)

CALLS = []


def stand_in(name, **functions):
    module = types.ModuleType(name)
    for key, value in functions.items():
        setattr(module, key, value)
    sys.modules[name] = module


stand_in("TrentNodes.nodes.h3_dial_operator",
         list_dials=lambda: CALLS.append("list_dials") or [],
         save_now=lambda slot, subjects: CALLS.append("save_now"))
stand_in("TrentNodes.nodes.text_holdup_cowboy",
         resolve_gate=lambda gate_id, text: CALLS.append("resolve_gate") or False)
stand_in("TrentNodes.utils.h3_codex.client", CodexError=RuntimeError)
stand_in("TrentNodes.utils.h3_codex.login",
         start=lambda: CALLS.append("login.start") or {"url": "u", "code": "c"},
         status=lambda: CALLS.append("login.status") or {"running": False, "signed_in": False})
stand_in("TrentNodes.utils.for_next_time",
         clear_slot=lambda slot_name, include_pinned=False: CALLS.append("clear_slot") or ([], []))

table = web.RouteTableDef()
fake = types.ModuleType("server")
fake.web = web
fake.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=table))
sys.modules["server"] = fake
routes = importlib.import_module("TrentNodes.server")
safe_routes = importlib.import_module("TrentNodes.utils.safe_routes")

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("ok    " if cond else "FAIL  ") + name + (" " + detail if detail and not cond else ""))


def fake_request(remote="127.0.0.1", **headers):
    headers.setdefault("Host", "127.0.0.1:8188")
    return types.SimpleNamespace(remote=remote, headers=CIMultiDict({k.replace("_", "-"): v for k, v in headers.items()}))


print("== which requests are local and same-site ==")
allowed = {
    "plain local request": fake_request(),
    "localhost name": fake_request(Host="localhost:8188"),
    "IPv6 loopback": fake_request("::1", Host="[::1]:8188"),
    "IPv4 loopback seen through IPv6": fake_request("::ffff:127.0.0.1"),
    "same-origin browser request": fake_request(Sec_Fetch_Site="same-origin", Origin="http://127.0.0.1:8188"),
    "origin without a port": fake_request(Host="localhost", Origin="http://localhost"),
}
for label, request in allowed.items():
    check(f"allowed: {label}", safe_routes.refusal(request) is None, f"({safe_routes.refusal(request)})")

refused = {
    "connection from another computer": fake_request("192.168.1.9"),
    "connection from another computer to a LAN address": fake_request("192.168.1.9", Host="192.168.1.5:8188"),
    "local connection with a foreign address (DNS rebinding)": fake_request(Host="evil.example:8188"),
    "name that only starts like loopback": fake_request(Host="127.0.0.1.evil.example"),
    "request forwarded by a proxy (X-Forwarded-For)": fake_request(X_Forwarded_For="203.0.113.7"),
    "request forwarded by a proxy (Forwarded)": fake_request(Forwarded="for=203.0.113.7"),
    "request forwarded by a proxy (Via)": fake_request(Via="1.1 proxy"),
    "proxy that rewrites Host to localhost": fake_request(X_Forwarded_Host="public.example"),
    "proxy that reports only the scheme": fake_request(X_Forwarded_Proto="https"),
    "proxy that reports only its port": fake_request(X_Forwarded_Port="443"),
    "proxy that reports the client (CF-Connecting-IP)": fake_request(CF_Connecting_IP="203.0.113.7"),
    "proxy that reports the client (True-Client-IP)": fake_request(True_Client_IP="203.0.113.7"),
    "false X-Forwarded-Host that says localhost": fake_request(Host="evil.example:8188", X_Forwarded_Host="localhost:8188"),
    "another computer that says Host is localhost": fake_request("192.168.1.9", Host="localhost:8188"),
    "no Host header": fake_request(Host=""),
    "unknown connection": fake_request(None),
    "bad port in Host": fake_request(Host="127.0.0.1:notaport"),
    "cross-site browser request": fake_request(Sec_Fetch_Site="cross-site"),
    "same-site but other origin": fake_request(Sec_Fetch_Site="same-site"),
    "typed address (no page)": fake_request(Sec_Fetch_Site="none"),
    "other web site in Origin": fake_request(Origin="http://evil.example"),
    "other port on this computer in Origin": fake_request(Origin="http://127.0.0.1:3000"),
    "Origin with no port, Host with a port": fake_request(Host="localhost:8188", Origin="http://localhost"),
    "Origin with a port, Host with no port": fake_request(Host="localhost", Origin="http://localhost:3000"),
    "null Origin": fake_request(Origin="null"),
}
for label, request in refused.items():
    check(f"refused: {label}", safe_routes.refusal(request) is not None)

check("the refusal for a remote address names the variable",
      "TRENT_SERVER_NAMES" in safe_routes.refusal(fake_request("192.168.1.9", Host="192.168.1.5:8188")))

os.environ["TRENT_SERVER_NAMES"] = "comfy.example, 192.168.1.5"
check("listed name: direct request from another computer",
      safe_routes.refusal(fake_request("192.168.1.9", Host="192.168.1.5:8188")) is None)
check("listed name: through a proxy",
      safe_routes.refusal(fake_request(Host="comfy.example", X_Forwarded_For="203.0.113.7",
                                       Origin="https://comfy.example", Sec_Fetch_Site="same-origin")) is None)
check("listed name: proxy that rewrites Host",
      safe_routes.refusal(fake_request(Host="127.0.0.1:8188", X_Forwarded_Host="comfy.example",
                                       Origin="https://comfy.example")) is None)
check("listed name: another site is still refused",
      safe_routes.refusal(fake_request(Host="comfy.example", Origin="https://evil.example")) is not None)
check("a name that is not listed is still refused",
      safe_routes.refusal(fake_request("192.168.1.9", Host="other.example")) is not None)
check("listed name: a page cannot claim it with a false X-Forwarded-Host (DNS rebinding)",
      safe_routes.refusal(fake_request(Host="evil.example:8188", X_Forwarded_Host="comfy.example",
                                       Sec_Fetch_Site="same-origin")) is not None)
check("listed name: another computer cannot claim it with a false X-Forwarded-Host",
      safe_routes.refusal(fake_request("192.168.1.9", Host="127.0.0.1:8188", X_Forwarded_Host="comfy.example")) is not None)
check("listed name: a proxy that does not report the browser address is refused",
      safe_routes.refusal(fake_request(Host="127.0.0.1:8188", X_Forwarded_For="203.0.113.7")) is not None)
check("listed name: proxy on another port, address with no port",
      safe_routes.refusal(fake_request(Host="127.0.0.1:8188", X_Forwarded_Host="comfy.example",
                                       Origin="https://comfy.example:8443", Sec_Fetch_Site="same-origin")) is None)
check("listed name: proxy that keeps Host and its port",
      safe_routes.refusal(fake_request(Host="comfy.example:8443", X_Forwarded_For="203.0.113.7",
                                       Origin="https://comfy.example:8443", Sec_Fetch_Site="same-origin")) is None)
check("listed name: other port in Origin is refused",
      safe_routes.refusal(fake_request(Host="comfy.example:8443", X_Forwarded_For="203.0.113.7",
                                       Origin="https://comfy.example:9000")) is not None)
check("listed name: direct request, other port in Origin is refused",
      safe_routes.refusal(fake_request("192.168.1.9", Host="192.168.1.5:8188", Origin="http://192.168.1.5")) is not None)
os.environ["TRENT_SERVER_NAMES"] = "127.0.0.1, localhost, ::1"
check("a loopback name in the list does not open the routes to a proxy",
      safe_routes.refusal(fake_request(X_Forwarded_For="203.0.113.7")) is not None)
check("a loopback name in the list does not open the routes to another computer",
      safe_routes.refusal(fake_request("192.168.1.9", Host="127.0.0.1:8188")) is not None)
check("a loopback name in the list keeps the local page",
      safe_routes.refusal(fake_request(Sec_Fetch_Site="same-origin", Origin="http://127.0.0.1:8188")) is None)
os.environ.pop("TRENT_SERVER_NAMES")

print("\n== the route table ==")
source = open(os.path.join(PKG, "server.py")).read()
declared = re.findall(r'^@server\.PromptServer\.instance\.routes\.(get|post)\("([^"]+)"\)\n(.*)$', source, re.M)
check("server.py has nine guarded routes", len(declared) == 9, f"({len(declared)})")
for method, path, next_line in declared:
    check(f"{method.upper()} {path} is behind the guard", next_line == "@safe_routes.guard")
registered = sorted((route.method, route.path) for route in table)
check("the table has the nine routes and the session route",
      registered == sorted([(m.upper(), p) for m, p, _ in declared] + [("GET", "/trent/session")]), f"({registered})")

# A body that each handler refuses with 400 or answers without a side effect.
BODIES = {
    "/trent/for_next_time/clear": {"slot_name": ""},
    "/trent/first_frame": {},
    "/trent/text_holdup": {"gate_id": "none", "text": "t"},
    "/trent/h3_dial_operator/save": {"slot": {"a": "a", "b": "b"}, "subjects": ""},
    "/trent/h3_codex/login": None,
}


async def live():
    app = web.Application()
    app.add_routes(table)
    async with TestClient(TestServer(app)) as client:
        async def call(method, path, headers=None):
            kwargs = {"headers": headers or {}}
            if method == "POST" and BODIES.get(path) is not None:
                kwargs["json"] = BODIES[path]
            async with client.request(method, path, **kwargs) as response:
                try:
                    body = await response.json()
                except Exception:  # noqa: BLE001 - a non-JSON answer is reported as text
                    body = await response.text()
                return response.status, body, response.headers

        print("\n== the session route ==")
        status, body, headers = await call("GET", "/trent/session")
        token = body.get("token", "")
        check("a local request gets the token", status == 200 and body["ok"] and len(token) >= 32, f"({status} {body})")
        check("the token answer is not cached", headers.get("Cache-Control") == "no-store")
        for label, extra in (("another web site", {"Sec-Fetch-Site": "cross-site"}),
                             ("a foreign Origin", {"Origin": "http://evil.example"}),
                             ("a proxy", {"X-Forwarded-For": "203.0.113.7"}),
                             ("a foreign Host", {"Host": "evil.example"})):
            status, body, _ = await call("GET", "/trent/session", extra)
            check(f"no token for {label}", status == 403 and "token" not in body, f"({status} {body})")

        print("\n== every route ==")
        good = {"X-Trent-Session": token}
        for method, path in registered:
            if path == "/trent/session":
                continue
            CALLS.clear()
            status, body, _ = await call(method, path)
            check(f"{method} {path}: no token is refused", status == 403 and body.get("retry") is True, f"({status} {body})")
            status, body, _ = await call(method, path, {"X-Trent-Session": token[:-1] + ("A" if token[-1] != "A" else "B")})
            check(f"{method} {path}: wrong token is refused", status == 403 and body.get("retry") is True)
            status, body, _ = await call(method, path, {**good, "Sec-Fetch-Site": "cross-site"})
            check(f"{method} {path}: another web site is refused even with the token", status == 403 and body.get("retry") is False)
            status, body, _ = await call(method, path, {**good, "Origin": "http://evil.example"})
            check(f"{method} {path}: foreign Origin is refused even with the token", status == 403)
            status, body, _ = await call(method, path, {**good, "X-Forwarded-For": "203.0.113.7"})
            check(f"{method} {path}: proxied request is refused even with the token", status == 403)
            check(f"{method} {path}: a refused request does not reach the handler", CALLS == [], f"({CALLS})")
            status, body, _ = await call(method, path, good)
            check(f"{method} {path}: local request with the token reaches the handler", status != 403, f"({status} {body})")

        print("\n== the folder routes with the token ==")
        status, body, _ = await call("GET", "/trent/browse?path=", good)
        check("browse lists only the allowed folders", status == 200 and sorted(body) == sorted(
            os.path.join(BOX, part) + os.sep for part in ("input", "output", "temp")), f"({body})")
        status, body, _ = await call("GET", "/trent/browse?path=/etc", good)
        check("browse of /etc is refused", status == 403 and body == [])
        os.environ["TRENT_ALLOWED_PATHS"] = os.sep
        status, body, _ = await call("GET", "/trent/browse?path=", good)
        check("the root folder in the list has one separator", status == 200 and os.sep in body and os.sep * 2 not in body, f"({body})")
        os.environ.pop("TRENT_ALLOWED_PATHS")


asyncio.run(live())

print("\n== a new ComfyUI start gives a new token ==")
before = safe_routes._token
importlib.reload(safe_routes)
check("the token changes on reload", safe_routes._token != before and len(safe_routes._token) >= 32)

print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
for name in FAIL:
    print(f"  FAILED: {name}")
sys.exit(1 if FAIL else 0)
