/**
 * Calls from the page to the TrentNodes server routes.
 *
 * Each route answers only a request that carries the session token (see
 * utils/safe_routes.py). The token comes from /trent/session and changes
 * when ComfyUI restarts, so a refusal that asks for a retry gets one new
 * token and one more try.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

let token = null;
let warned = false;

async function newToken() {
    const data = await (await api.fetchApi("/trent/session")).json();
    if (!data.ok) {
        if (!warned) {
            warned = true;
            app.extensionManager?.toast?.add({
                severity: "warn",
                summary: "TrentNodes",
                detail: data.error,
                life: 15000,
            });
        }
        throw new Error(data.error);
    }
    token = data.token;
}

export async function trentFetch(route, options = {}) {
    for (let retry = true; ; retry = false) {
        if (!token) await newToken();
        const response = await api.fetchApi(route, {
            ...options,
            headers: { ...options.headers, "X-Trent-Session": token },
        });
        if (response.status !== 403 || !retry) return response;
        const data = await response.clone().json().catch(() => null);
        if (!data?.retry) return response;
        token = null;
    }
}
