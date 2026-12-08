// Runs js/load_video_shots.js against a mock frontend: node tests/load_video_shots_js/run.mjs
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const stage = mkdtempSync(join(tmpdir(), "trent-shot-load-js-"));
try {
    writeFileSync(join(stage, "package.json"), '{"type":"module"}');
    mkdirSync(join(stage, "scripts"));
    writeFileSync(join(stage, "scripts/app.js"), `export const app = {
        registerExtension(ext) { this.ext = ext; },
        async graphToPrompt() { return { output: this.output }; },
        nodeOutputs: {},
        toasts: [],
        extensionManager: { toast: { add(t) { app.toasts.push(t); } } },
    };`);
    writeFileSync(join(stage, "scripts/api.js"), `class Api extends EventTarget {
        clientId = "client-1";
        calls = [];
        reply = { ok: true, json: async () => ({}) };
        async fetchApi(url, options) { this.calls.push({ url, body: JSON.parse(options.body) }); return this.reply; }
        emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }
    }
    export const api = new Api();`);
    writeFileSync(join(stage, "extension.js"), readFileSync(join(root, "js/load_video_shots.js"), "utf8").replaceAll("../../scripts/", "./scripts/"));
    const { app } = await import(pathToFileURL(join(stage, "scripts/app.js")));
    const { api } = await import(pathToFileURL(join(stage, "scripts/api.js")));
    await import(pathToFileURL(join(stage, "extension.js")));

    class Node {
        constructor(id) {
            this.id = id; this.comfyClass = "TrentLoadVideoShots"; this.size = [400, 300]; this.fileShown = 0;
            const make = (name, value) => ({ name, value, options: {} });
            const control = make("control_after_generate", "fixed");
            this.widgets = [
                { ...make("file", "a.mp4"), callback: () => { this.fileShown++; } },
                make("split_into_shots", true),
                { ...make("shot", 0), linkedWidgets: [control] }, control,
                make("digits", 5), make("add_frames_start", 0), make("add_frames_end", 0),
                make("detector", "auto"), make("sensitivity", 0.5), make("min_shot_frames", 4),
                make("upload", "image"),
            ];
        }
        addWidget(type, name, value, callback, options) {
            const w = { type, name, value, callback, options };
            this.widgets.push(w); return w;
        }
        computeSize() { return [400, 20 * this.widgets.filter((w) => !w.hidden).length]; }
        setSize(size) { this.size = size; }
        setDirtyCanvas() {}
    }
    class NodeType {}
    app.ext.beforeRegisterNodeDef(NodeType, { name: "TrentLoadVideoShots" });
    Object.setPrototypeOf(Node.prototype, NodeType.prototype);

    const node = new Node(913);
    app.ext.nodeCreated(node);
    const w = (name) => node.widgets.find((x) => x.name === name);
    const set = (name, value) => { w(name).value = value; w(name).callback(value); };
    const status = () => w("status").value;
    const prompts = () => api.calls.filter((c) => c.url === "/prompt");
    const SHOT = { text: ["shot 00002 of 45 | frames 104-186 (83) | 3.46 s | transnetv2"], shots: [45], images: [{ filename: "clip.mp4", type: "temp" }], animated: [true] };
    const finish = (body, output) => {
        api.emit("executed", { prompt_id: body.prompt_id, node: "913", display_node: "913", output });
        api.emit("execution_success", { prompt_id: body.prompt_id });
    };

    // The node gets a button and a status line that stay out of the saved values and the prompt.
    assert.equal(w("analyze").label, "Analyze");
    for (const name of ["analyze", "status"]) {
        assert.equal(w(name).serialize, false);
        assert.equal(w(name).options.serialize, false);
    }
    assert.equal(status(), "click Analyze to find the shots");

    // Before an analysis, a shot change does not start a run.
    set("shot", 3);
    await sleep(500);
    assert.equal(prompts().length, 0);

    // Analyze posts this node and its upstream nodes only, with its own prompt id, ahead of the queue.
    app.output = {
        1: { class_type: "PrimitiveInt", inputs: { value: 2 } },
        913: { class_type: "TrentLoadVideoShots", inputs: { file: "a.mp4", shot: ["1", 0] } },
        914: { class_type: "KSampler", inputs: { seed: 5, image: ["913", 0] } },
    };
    await w("analyze").callback();
    const first = prompts()[0].body;
    assert.deepEqual(Object.keys(first.prompt), ["1", "913"]);
    assert.match(first.prompt_id, /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/);
    assert.equal(first.client_id, "client-1");
    assert.equal(first.front, true);
    assert.equal(status(), "analyzing");

    // Progress of this run shows on the node. Progress of other runs and other nodes does not.
    api.emit("progress", { prompt_id: first.prompt_id, node: "913", value: 50, max: 200 });
    assert.equal(status(), "analyzing 25%");
    api.emit("progress", { prompt_id: "someone-else", node: "913", value: 150, max: 200 });
    api.emit("progress", { prompt_id: first.prompt_id, node: "1", value: 150, max: 200 });
    assert.equal(status(), "analyzing 25%");
    api.emit("progress", { prompt_id: first.prompt_id, node: "913", value: 200, max: 200 });
    assert.equal(status(), "finding the cuts");

    // The result sets the status and the preview.
    finish(first, SHOT);
    assert.equal(status(), SHOT.text[0]);
    assert.equal(app.nodeOutputs["913"], SHOT);

    // After the analysis, quick shot changes make one run after a short wait.
    set("shot", 4); set("shot", 5); set("add_frames_end", 2);
    assert.equal(prompts().length, 1);
    await sleep(500);
    assert.equal(prompts().length, 2);
    assert.equal(status(), "loading the shot");

    // A newer run drops the older one if it still waits in the queue.
    set("shot", 6);
    await sleep(500);
    const [, second, third] = prompts().map((c) => c.body);
    assert.deepEqual(api.calls.find((c) => c.url === "/queue").body, { delete: [second.prompt_id] });
    finish(third, SHOT);
    assert.equal(status(), SHOT.text[0]);

    // An empty queue ends a run that was deleted before it started, and keeps the status of the newest run.
    api.emit("status", { exec_info: { queue_remaining: 0 } });
    await sleep(2100);
    assert.equal(status(), SHOT.text[0]);

    // A shot past the end is not an error: the status says so and the preview shows the file.
    set("shot", 99);
    await sleep(500);
    const past = { text: ["no shot 99 | this video has 45 shots (0 to 44)"], shots: [45], no_shot: [true], images: [{ filename: "a.mp4", type: "input" }], animated: [true] };
    finish(prompts().at(-1).body, past);
    assert.equal(status(), past.text[0]);
    assert.equal(app.nodeOutputs["913"], past);
    assert.equal(app.toasts.length, 0);
    set("shot", 7);
    await sleep(500);
    assert.equal(status(), "loading the shot", "the cut list is still known after a shot past the end");
    finish(prompts().at(-1).body, SHOT);

    // An error of this run shows on the node.
    set("shot", 8);
    await sleep(500);
    api.emit("execution_error", { prompt_id: prompts().at(-1).body.prompt_id, exception_message: "boom\n" });
    assert.equal(status(), "error: boom");

    // A new file makes the cut list stale: no more automatic runs, and a late result is ignored.
    set("shot", 9);
    await sleep(500);
    const late = prompts().at(-1).body;
    const count = prompts().length;
    const shown = node.fileShown;
    set("file", "b.mp4");
    assert.equal(node.fileShown, shown + 1, "the frontend callback of the file widget still runs");
    assert.equal(status(), "click Analyze to find the shots");
    finish(late, { ...SHOT, text: ["stale"] });
    assert.equal(status(), "click Analyze to find the shots");
    set("shot", 10);
    await sleep(500);
    assert.equal(prompts().length, count);

    // A detector change does the same and puts the whole file back in the preview.
    set("detector", "transnetv2");
    assert.equal(node.fileShown, shown + 2);

    // A server refusal shows on the node.
    api.reply = { ok: false, json: async () => ({ node_errors: { 913: { errors: [{ message: "Custom validation failed for node", details: "file - Invalid video file: b.mp4" }] } } }) };
    await w("analyze").callback();
    assert.equal(status(), "could not run: Custom validation failed for node: file - Invalid video file: b.mp4");
    api.reply = { ok: true, json: async () => ({}) };

    // A muted node is not in the prompt.
    const graph = app.output;
    app.output = { 914: { class_type: "KSampler", inputs: {} } };
    await w("analyze").callback();
    assert.equal(status(), "could not run: the node is muted or bypassed");
    app.output = graph;

    // A run from the Run button arrives through onExecuted: status, and a toast for a shot past the end.
    node.onExecuted(SHOT);
    assert.equal(status(), SHOT.text[0]);
    assert.equal(app.toasts.length, 0);
    node.onExecuted(past);
    assert.equal(app.toasts.length, 1);
    assert.equal(app.toasts[0].detail, past.text[0]);
    node.onExecuted({ text: ["whole video | frames 0-121 (122) | 5.09 s"], images: [{ filename: "b.mp4", type: "input" }] });
    assert.equal(status(), "whole video | frames 0-121 (122) | 5.09 s");

    // split_into_shots off hides every shot widget, shows the file, and starts no run.
    const before = prompts().length;
    set("split_into_shots", false);
    for (const name of ["shot", "control_after_generate", "digits", "add_frames_start", "add_frames_end", "detector", "sensitivity", "min_shot_frames", "analyze", "status"]) {
        assert.equal(w(name).hidden, true, name);
        assert.equal(w(name).options.hidden, true, name);
    }
    for (const name of ["file", "split_into_shots", "upload"]) assert.ok(!w(name).hidden, name);
    assert.equal(node.fileShown, shown + 3);
    assert.equal(node.widgets.length, 13, "widgets are hidden, never removed");
    // On again with a known cut list loads the shot again.
    set("split_into_shots", true);
    assert.ok(!w("shot").hidden);
    await sleep(50);
    assert.equal(prompts().length, before + 1);

    console.log("load_video_shots.js: all checks passed");
} finally {
    rmSync(stage, { recursive: true, force: true });
}
