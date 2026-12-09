import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * Go To Executing Node
 *
 * E -- pan and zoom to the node that is running now, with the same animated jump
 * core uses for an error node. The id comes from the API "executing" event; inside
 * a subgraph it is a path ("12:34"), so the deepest id present in the graph on
 * screen wins -- the subgraph node itself when you are looking at its parent.
 */

let executing = null;

api.addEventListener("executing", ({ detail }) => {
    executing = detail == null ? null : String(detail);
});

function goToExecuting() {
    const canvas = app.canvas;
    if (!executing) {
        app.extensionManager?.toast?.add?.({ severity: "info", summary: "Nothing is running", life: 2500 });
        return;
    }
    const node = executing.split(":").reverse()
        .map((id) => canvas?.graph?.getNodeById(id))
        .find(Boolean);
    if (!node) {
        app.extensionManager?.toast?.add?.({ severity: "info", summary: "The running node is not in this graph", life: 2500 });
        return;
    }
    canvas.animateToBounds(node.boundingRect);
}

app.registerExtension({
    name: "TrentNodes.GoToExecuting",

    commands: [
        {
            id: "TrentNodes.GoToExecuting",
            label: "Go To Executing Node",
            icon: "pi pi-play",
            function: goToExecuting,
        },
    ],

    keybindings: [
        { commandId: "TrentNodes.GoToExecuting", combo: { key: "e" }, targetElementId: "graph-canvas" },
    ],

    menuCommands: [
        { path: ["TrentNodes"], commands: ["TrentNodes.GoToExecuting"] },
    ],
});
