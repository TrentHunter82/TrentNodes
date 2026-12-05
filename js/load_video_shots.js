import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// Shows "shot 00003 of 31 | frames 225-261 (37) | 1.54 s" on Sawed-off Shot Load after each run.
const SHOT_WIDGETS = ["shot", "digits", "add_frames_start", "add_frames_end", "detector", "sensitivity", "min_shot_frames"];

// Shows the shot widgets only while split_into_shots is on. Widgets are
// hidden, never removed: a workflow saves widget values by position.
function showShotWidgets(node) {
    const hidden = !node.widgets.find((w) => w.name === "split_into_shots").value;
    let changed = false;
    for (const name of SHOT_WIDGETS) {
        const widget = node.widgets.find((w) => w.name === name);
        // linkedWidgets holds the control_after_generate combo of "shot".
        for (const w of [widget, ...(widget.linkedWidgets ?? [])]) {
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

app.registerExtension({
    name: "TrentNodes.LoadVideoShots",
    nodeCreated(node) {
        if (node.comfyClass !== "TrentLoadVideoShots") return;
        const toggle = node.widgets.find((w) => w.name === "split_into_shots");
        const original = toggle.callback;
        toggle.callback = function (...args) {
            original?.apply(this, args);
            showShotWidgets(node);
        };
        showShotWidgets(node);
    },
    loadedGraphNode(node) {
        if (node.comfyClass === "TrentLoadVideoShots") showShotWidgets(node);
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "TrentLoadVideoShots") return;

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            origOnExecuted?.apply(this, arguments);
            const text = message?.text?.join?.("") ?? "";
            let w = this.widgets?.find((w) => w.name === "loaded");
            if (!w) {
                w = ComfyWidgets.STRING(this, "loaded", ["STRING", { multiline: false }], app).widget;
                if (w.inputEl) w.inputEl.readOnly = true;
                w.serialize = false;
                w.tooltip = "What the last run loaded";
            }
            w.value = text;
            this.setDirtyCanvas(true, false);
        };
    },
});
