import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * Sawed-off Shot Load
 *
 * - Shows the shot widgets only while split_into_shots is on.
 * - The Analyze button runs this node alone: it finds the cuts and puts the
 *   selected shot in the preview. After that, a change to the shot number
 *   or the added frames refreshes the preview by itself.
 * - A status line says what the node loaded last.
 *
 * Why the runs are posted here and not through app.queuePrompt:
 * app.queuePrompt runs every control_after_generate widget in the graph, so
 * a preview would change every seed in the workflow. A run posted straight
 * to the server has no such side effect, but the frontend (1.61) only
 * applies the results of runs it queued itself. So this file listens to
 * the server events of its own runs and sets the status and the preview.
 */

const NAME = "TrentLoadVideoShots";
const IDLE = "click Analyze to find the shots";
const PREVIEW_DELAY = 400;
const JSON_POST = { method: "POST", headers: { "Content-Type": "application/json" } };

// Shown only while split_into_shots is on.
const SHOT_WIDGETS = ["shot", "digits", "add_frames_start", "add_frames_end", "detector", "sensitivity", "min_shot_frames", "analyze", "status"];
// A change to one of these makes the cut list stale.
const ANALYSIS_WIDGETS = ["file", "detector", "sensitivity", "min_shot_frames"];
// A change to one of these only selects other frames of the same cut list.
const PREVIEW_WIDGETS = ["shot", "digits", "add_frames_start", "add_frames_end"];

// Runs posted by this file that have not finished: prompt id -> { node, key, stamp }.
const runs = new Map();
let queueRemaining = 0;

const widget = (node, name) => node.widgets.find((w) => w.name === name);

// crypto.randomUUID is missing when the page is opened over plain http from another machine.
const uuid = () => crypto.randomUUID?.()
    ?? "10000000-1000-4000-8000-100000000000".replace(/[018]/g, (c) => (+c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (+c / 4)))).toString(16));

function setStatus(node, text) {
    widget(node, "status").value = text;
    node.setDirtyCanvas(true, false);
}

// Widgets are hidden, never removed: a workflow saves widget values by position.
function showShotWidgets(node) {
    const hidden = !widget(node, "split_into_shots").value;
    let changed = false;
    for (const name of SHOT_WIDGETS) {
        const target = widget(node, name);
        // linkedWidgets holds the control_after_generate combo of "shot".
        for (const w of [target, ...(target.linkedWidgets ?? [])]) {
            if (!!w.hidden !== hidden) changed = true;
            // The canvas renderer reads hidden, the Vue renderer reads options.hidden.
            w.hidden = hidden;
            w.options.hidden = hidden;
        }
    }
    if (changed) {
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }
}

// The node and everything upstream of it, so an input fed by another node still resolves.
function branch(output, key) {
    const result = {};
    const visit = (id) => {
        if (result[id] || !output[id]) return;
        result[id] = output[id];
        for (const value of Object.values(output[id].inputs ?? {})) {
            if (Array.isArray(value) && value.length === 2 && Number.isInteger(value[1])) visit(String(value[0]));
        }
    };
    visit(key);
    return result;
}

function refusal(body) {
    const error = Object.values(body.node_errors ?? {})[0]?.errors?.[0];
    return error ? `${error.message}: ${error.details}` : body.error?.message ?? "the server refused the run";
}

// Runs this node alone, ahead of the jobs that wait in the queue.
async function run(node, status) {
    const state = node.sawedOff;
    clearTimeout(state.timer);
    // Only the newest values matter: a run that still waits in the queue is dropped.
    if (runs.has(state.last)) {
        api.fetchApi("/queue", { ...JSON_POST, body: JSON.stringify({ delete: [state.last] }) });
    }
    const id = uuid();
    try {
        const { output } = await app.graphToPrompt();
        const key = Object.keys(output).find((k) => k === String(node.id) || k.endsWith(`:${node.id}`));
        if (!key) throw new Error("the node is muted or bypassed");
        // Registered before the request: the result can arrive before the reply does.
        runs.set(id, { node, key, stamp: state.stamp });
        state.last = id;
        setStatus(node, status);
        const response = await api.fetchApi("/prompt", {
            ...JSON_POST,
            body: JSON.stringify({ client_id: api.clientId, prompt_id: id, front: true, prompt: branch(output, key) }),
        });
        if (!response.ok) throw new Error(refusal(await response.json()));
    } catch (error) {
        runs.delete(id);
        setStatus(node, `could not run: ${error.message ?? error}`);
    }
}

// Applies a finished run to the node. `key` is given for the runs of this
// file: the frontend ignores them, so the preview is set here too.
function show(node, output, key) {
    const text = output?.text?.join("");
    if (!text) return;
    if (output.shots) node.sawedOff.ready = true;
    setStatus(node, text);
    if (key && output.images?.length) app.nodeOutputs[key] = output;
}

// A result from before a change to the file or the detector is stale.
function current(detail) {
    const found = runs.get(detail.prompt_id);
    return found && found.stamp === found.node.sawedOff.stamp ? found : null;
}

function end(detail, text) {
    const found = current(detail);
    runs.delete(detail.prompt_id);
    if (found) setStatus(found.node, text);
}

api.addEventListener("progress", ({ detail }) => {
    const found = current(detail);
    if (found?.key !== String(detail.node) || !detail.max) return;
    setStatus(found.node, detail.value < detail.max ? `analyzing ${Math.round(100 * detail.value / detail.max)}%` : "finding the cuts");
});
api.addEventListener("executed", ({ detail }) => {
    const found = current(detail);
    if (found?.key === String(detail.display_node ?? detail.node)) show(found.node, detail.output, found.key);
});
api.addEventListener("execution_success", ({ detail }) => runs.delete(detail.prompt_id));
api.addEventListener("execution_error", ({ detail }) => end(detail, `error: ${String(detail.exception_message).trim()}`));
api.addEventListener("execution_interrupted", ({ detail }) => end(detail, "stopped | click Analyze to try again"));
api.addEventListener("status", ({ detail }) => {
    queueRemaining = detail?.exec_info?.queue_remaining ?? 0;
    if (queueRemaining || !runs.size) return;
    // A run that is still open while the queue stays empty was deleted before it started.
    setTimeout(() => {
        if (queueRemaining) return;
        for (const [id, found] of [...runs]) {
            runs.delete(id);
            if (found.node.sawedOff.last === id && found.stamp === found.node.sawedOff.stamp) setStatus(found.node, IDLE);
        }
    }, 2000);
});

app.registerExtension({
    name: "TrentNodes.LoadVideoShots",
    nodeCreated(node) {
        if (node.comfyClass !== NAME) return;
        // ready: the cut list of the current file and detector settings is known.
        // stamp: counts the changes that made a cut list stale.
        const state = node.sawedOff = { ready: false, stamp: 0, timer: 0, last: null };
        const file = widget(node, "file");
        // The frontend's own callback: it puts the whole file back in the preview.
        const showFile = file.callback;

        const button = node.addWidget("button", "analyze", null, () => run(node, "analyzing"), { serialize: false });
        button.label = "Analyze";
        button.serialize = false;
        const status = node.addWidget("text", "status", IDLE, () => {}, { serialize: false });
        status.serialize = false;

        const after = (name, change) => {
            const target = widget(node, name);
            const original = target.callback;
            target.callback = function (...args) {
                const result = original?.apply(this, args);
                change();
                return result;
            };
        };
        after("split_into_shots", () => {
            showShotWidgets(node);
            clearTimeout(state.timer);
            if (!widget(node, "split_into_shots").value) showFile?.call(file);
            else if (state.ready) run(node, "loading the shot");
        });
        for (const name of ANALYSIS_WIDGETS) {
            after(name, () => {
                state.stamp++;
                state.ready = false;
                clearTimeout(state.timer);
                if (name !== "file") showFile?.call(file);
                setStatus(node, IDLE);
            });
        }
        for (const name of PREVIEW_WIDGETS) {
            after(name, () => {
                if (!state.ready) return;
                clearTimeout(state.timer);
                state.timer = setTimeout(() => run(node, "loading the shot"), PREVIEW_DELAY);
            });
        }
        showShotWidgets(node);
    },
    loadedGraphNode(node) {
        if (node.comfyClass === NAME) showShotWidgets(node);
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NAME) return;
        // Runs that the frontend queued itself (the Run button) arrive here.
        const original = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            original?.apply(this, arguments);
            show(this, message);
            if (message?.no_shot) {
                app.extensionManager.toast.add({ severity: "warn", summary: "Sawed-off Shot Load", detail: message.text.join(""), life: 6000 });
            }
        };
    },
});
