// trentFetch: the session token is fetched once, sent on every call, and
// replaced one time when the server asks for a retry (a ComfyUI restart).
// Run: node custom_nodes/TrentNodes/tests/trent_api_js/run.mjs
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const stage = mkdtempSync(join(tmpdir(), "trent-api-js-"));
try {
    writeFileSync(join(stage, "package.json"), '{"type":"module"}');
    mkdirSync(join(stage, "scripts"));
    writeFileSync(join(stage, "scripts/app.js"), `export const app = {
        toasts: [],
        extensionManager: { toast: { add(t) { app.toasts.push(t); } } },
    };`);
    // A stand-in server: one live token, a log of every request.
    writeFileSync(join(stage, "scripts/api.js"), `export const api = {
        token: "first", refuse: null, log: [],
        async fetchApi(route, options = {}) {
            this.log.push({ route, token: options.headers?.["X-Trent-Session"], method: options.method });
            const json = (status, body) => new Response(JSON.stringify(body), { status });
            if (route === "/trent/session") {
                return this.refuse ? json(403, { ok: false, error: this.refuse, retry: false })
                                   : json(200, { ok: true, token: this.token });
            }
            if (options.headers?.["X-Trent-Session"] !== this.token) {
                return json(403, { ok: false, error: "old token", retry: true });
            }
            return route.includes("refused") ? json(403, []) : json(200, { ok: true, route });
        },
    };`);
    writeFileSync(join(stage, "trent_api.js"), readFileSync(join(root, "js/trent_api.js"), "utf8").replaceAll("../../scripts/", "./scripts/"));
    const { app } = await import(pathToFileURL(join(stage, "scripts/app.js")));
    const { api } = await import(pathToFileURL(join(stage, "scripts/api.js")));
    const { trentFetch } = await import(pathToFileURL(join(stage, "trent_api.js")));

    // First call: one session request, then the route with the token and the caller's options.
    let response = await trentFetch("/trent/first_frame", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    assert.equal(response.status, 200);
    assert.deepEqual(api.log.map((e) => e.route), ["/trent/session", "/trent/first_frame"]);
    assert.deepEqual([api.log[1].token, api.log[1].method], ["first", "POST"]);

    // Second call: the token is kept, no new session request.
    api.log.length = 0;
    await trentFetch("/trent/browse?path=");
    assert.deepEqual(api.log.map((e) => e.route), ["/trent/browse?path="]);

    // ComfyUI restarts: one refusal, one new token, one more try.
    api.token = "second";
    api.log.length = 0;
    response = await trentFetch("/trent/browse?path=");
    assert.equal(response.status, 200);
    assert.deepEqual(api.log.map((e) => [e.route, e.token]),
        [["/trent/browse?path=", "first"], ["/trent/session", undefined], ["/trent/browse?path=", "second"]]);

    // A 403 that is the route's own answer (a folder outside the allowed folders) is returned as it is.
    api.log.length = 0;
    response = await trentFetch("/trent/browse?path=refused");
    assert.equal(response.status, 403);
    assert.deepEqual(await response.json(), []);
    assert.equal(api.log.length, 1);

    // A server that never accepts the token: two tries, then the refusal goes to the caller (no loop).
    api.log.length = 0;
    const real = api.fetchApi;
    api.fetchApi = async function (route, options) {
        if (route !== "/trent/session") {
            this.log.push({ route });
            return new Response(JSON.stringify({ ok: false, retry: true }), { status: 403 });
        }
        return real.call(this, route, options);
    };
    response = await trentFetch("/trent/text_holdup", { method: "POST" });
    assert.equal(response.status, 403);
    assert.equal(api.log.filter((e) => e.route === "/trent/text_holdup").length, 2);
    api.fetchApi = real;

    // The session route refuses (page opened from another computer): the reason is thrown and shown one time.
    api.token = "third";
    api.refuse = "TrentNodes buttons and dialogs work only on the ComfyUI computer.";
    await assert.rejects(trentFetch("/trent/browse?path="), /only on the ComfyUI computer/);
    await assert.rejects(trentFetch("/trent/browse?path="), /only on the ComfyUI computer/);
    assert.equal(app.toasts.length, 1);
    assert.equal(app.toasts[0].detail, api.refuse);

    console.log("trentFetch checks passed: token fetched once, sent on each call, replaced after a restart, no retry loop, refusal shown once.");
} finally {
    rmSync(stage, { recursive: true, force: true });
}
