// Prompt Deck Cowboy - one numbered button per prompt; a click opens that prompt in a window.
// The prompts widget stays the only stored value (all prompts split by =====), so a saved
// workflow, the Python side and the Text view all read the same text.
import { app } from "../../scripts/app.js";

const SPLIT = "\n=====\n";
const BUTTON_W = 38;
const ROW_H = 30;
const HEADER_H = 30;

function splitPrompts(text) {
    const parts = [[]];
    for (const line of (text || "").split(/\r?\n/)) {
        if (line.trim() === "=====") parts.push([]);
        else parts[parts.length - 1].push(line);
    }
    return parts.map((p) => p.join("\n").trim());
}

// widget.hidden for the canvas renderer, options.hidden for the Vue renderer
function setHidden(widget, hidden) {
    widget.hidden = hidden;
    widget.options = widget.options || {};
    widget.options.hidden = hidden;
}

const CSS = `
.pdc-panel { display: flex; flex-direction: column; gap: 6px; font: 12px sans-serif; color: var(--fg-color, #ddd); }
.pdc-head { display: flex; align-items: center; gap: 6px; height: 24px; }
.pdc-head input { width: 52px; background: var(--comfy-input-bg, #151515); color: inherit; border: 1px solid #555; border-radius: 4px; padding: 2px 4px; }
.pdc-head .pdc-grow { flex: 1; }
.pdc-btn { height: 24px; min-width: 32px; padding: 0 8px; border-radius: 4px; border: 1px solid #555; background: #333; color: #eee; cursor: pointer; font: 12px sans-serif; }
.pdc-btn:hover { background: #444; }
.pdc-btn.pdc-on { background: #3a6ea5; border-color: #4a7eb5; }
.pdc-btn.pdc-empty { background: transparent; border-style: dashed; color: #888; }
.pdc-grid { display: flex; flex-wrap: wrap; gap: 6px; }
.pdc-grid .pdc-btn { width: 32px; padding: 0; }
.pdc-overlay { position: fixed; inset: 0; z-index: 10000; background: rgba(0,0,0,0.55); display: flex; align-items: center; justify-content: center; }
.pdc-dialog { background: var(--comfy-menu-bg, #202020); color: var(--fg-color, #ddd); border: 1px solid #555; border-radius: 8px; padding: 16px; width: min(900px, 92vw); max-height: 88vh; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 8px 32px rgba(0,0,0,0.6); font: 13px sans-serif; }
.pdc-dialog textarea { width: 100%; height: 55vh; resize: vertical; box-sizing: border-box; background: var(--comfy-input-bg, #151515); color: var(--input-text, #ddd); border: 1px solid #444; border-radius: 4px; padding: 8px; font: 13px monospace; }
.pdc-row { display: flex; gap: 8px; align-items: center; }
`;

// Edits a working copy; nothing reaches the node until Save.
function openEditor(prompts, index, save) {
    const list = prompts.slice();
    let at = index;

    const overlay = document.createElement("div");
    overlay.className = "pdc-overlay";
    overlay.innerHTML = `
        <div class="pdc-dialog">
            <div class="pdc-row"><b class="pdc-title"></b></div>
            <textarea spellcheck="false"></textarea>
            <div class="pdc-row">
                <button class="pdc-btn" data-act="prev">&#9664; Prev</button>
                <button class="pdc-btn" data-act="next">Next &#9654;</button>
                <button class="pdc-btn" data-act="delete" title="Remove this prompt; the ones after it move up">Delete</button>
                <span class="pdc-grow" style="flex:1"></span>
                <button class="pdc-btn" data-act="cancel">Cancel (Esc)</button>
                <button class="pdc-btn pdc-on" data-act="save">Save (Ctrl+Enter)</button>
            </div>
        </div>`;
    const title = overlay.querySelector(".pdc-title");
    const area = overlay.querySelector("textarea");

    const show = () => {
        title.textContent = `Prompt ${at + 1} of ${list.length}`;
        area.value = list[at];
        area.focus();
        area.setSelectionRange(0, 0);
        area.scrollTop = 0;
    };
    const keep = () => { list[at] = area.value.trim(); };
    const close = () => {
        overlay.remove();
        document.removeEventListener("keydown", onKey, true);
    };
    const finish = () => { keep(); close(); save(list); };

    const actions = {
        prev: () => { keep(); at = (at - 1 + list.length) % list.length; show(); },
        next: () => { keep(); at = (at + 1) % list.length; show(); },
        delete: () => {
            if (list.length === 1) list[0] = "";
            else list.splice(at, 1);
            at = Math.min(at, list.length - 1);
            show();
        },
        cancel: close,
        save: finish,
    };
    overlay.addEventListener("click", (e) => actions[e.target.dataset?.act]?.());

    function onKey(e) {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
        else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); e.stopPropagation(); finish(); }
    }
    document.addEventListener("keydown", onKey, true);
    document.body.append(overlay);
    show();
}

function setupDeck(node) {
    const text = node.widgets.find((w) => w.name === "prompts");
    node.properties = node.properties || {};

    const root = document.createElement("div");
    root.className = "pdc-panel";
    const head = document.createElement("div");
    head.className = "pdc-head";
    head.innerHTML = `
        <input type="number" min="1" max="999" title="Number of prompts">
        <span>prompts</span>
        <button class="pdc-btn" data-act="add" title="Add an empty prompt at the end">+</button>
        <span class="pdc-grow"></span>
        <button class="pdc-btn" data-act="text" title="Write all prompts in one box, split by lines of =====">Text</button>`;
    const count = head.querySelector("input");
    const textBtn = head.querySelector('[data-act="text"]');
    const grid = document.createElement("div");
    grid.className = "pdc-grid";
    root.append(head, grid);

    const prompts = () => splitPrompts(text.value);
    const textMode = () => !!node.properties.deck_text;
    const store = (list) => {
        text.value = list.join(SPLIT);
        render();
        fit();
        app.graph.setDirtyCanvas(true, true);
    };

    const rows = () => {
        if (textMode()) return 0;
        const cols = Math.max(1, Math.floor((node.size[0] - 20) / BUTTON_W));
        return Math.ceil(prompts().length / cols);
    };
    const height = () => HEADER_H + rows() * ROW_H;

    function render() {
        const list = prompts();
        count.value = list.length;
        textBtn.classList.toggle("pdc-on", textMode());
        setHidden(text, !textMode());
        grid.style.display = textMode() ? "none" : "";
        grid.replaceChildren(...list.map((p, i) => {
            const b = document.createElement("button");
            b.className = "pdc-btn" + (p ? "" : " pdc-empty");
            b.textContent = i + 1;
            b.title = p ? (p.length > 300 ? p.slice(0, 300) + " ..." : p) : "(empty)";
            b.onclick = () => openEditor(prompts(), i, store);
            return b;
        }));
    }

    function fit() {
        const h = node.computeSize()[1];
        node.setSize([node.size[0], textMode() ? Math.max(h, 360) : h]);
    }

    head.querySelector('[data-act="add"]').onclick = () => {
        const list = prompts();
        list.push("");
        store(list);
        openEditor(list, list.length - 1, store);
    };
    textBtn.onclick = () => {
        node.properties.deck_text = !textMode();
        render();
        fit();
        app.graph.setDirtyCanvas(true, true);
    };
    count.onchange = () => {
        const list = prompts();
        const n = Math.max(1, Math.min(999, parseInt(count.value) || 1));
        if (n < list.length && list.slice(n).some((p) => p) &&
            !confirm(`Remove prompts ${n + 1} to ${list.length}? They have text.`)) {
            count.value = list.length;
            return;
        }
        while (list.length < n) list.push("");
        list.length = n;
        store(list);
    };

    const widget = node.addDOMWidget("deck", "prompt_deck", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: height,
        getMaxHeight: height,
    });
    widget.serialize = false;
    widget.computeSize = (width) => [width, height()];

    const onConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const out = onConfigure?.apply(this, args);
        render();
        fit();
        return out;
    };
    // a new width can change how many buttons fit in a row
    const onResize = node.onResize;
    node.onResize = function (...args) {
        onResize?.apply(this, args);
        render();
    };

    render();
    fit();
}

app.registerExtension({
    name: "TrentNodes.PromptDeckCowboy",

    setup() {
        const style = document.createElement("style");
        style.textContent = CSS;
        document.head.append(style);
    },

    nodeCreated(node) {
        if (node.comfyClass === "PromptDeckCowboy") setupDeck(node);
    },
});
