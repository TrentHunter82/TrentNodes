import { app } from "../../scripts/app.js";

/**
 * Canvas Text
 *
 * Free text on the canvas that is NOT a node. Items live in the root graph's
 * extra.trent_canvas_text (saved with the workflow, never sent to the prompt) and
 * draw in onDrawForeground. With Nodes 2.0 the DOM nodes sit above the canvas, so
 * text can never cover a node or steal its clicks -- the problem with rgthree's
 * Label, whose Vue node box is invisible and far wider than its text.
 *
 *   T                  add text at the mouse
 *   click / shift      select / add to selection
 *   drag, alt+drag     move / duplicate
 *   double-click       edit the text; the style bar and wrap handle show only while
 *                      editing (ctrl+enter or click away to finish)
 *   right-edge handle  drag to set a wrap width; 0 in Wrap = no wrap
 *   group drag         text whose centre is inside the group moves with it
 *   Fit Group To Contents includes text centred inside the group
 *   text drags snap with core Smart Guides (same settings and guide lines as nodes)
 *   delete             remove the selected text
 */

const KEY = "trent_canvas_text";
const STYLE_SETTING = "TrentNodes.CanvasText.Style";
const RECENT_SETTING = "TrentNodes.CanvasText.RecentColors";
const LABEL_TYPE = "Label (rgthree)";

const BASE_STYLE = {
    font: "Helvetica", size: 12, bold: false, italic: false, align: "left",
    color: "#ffffffff", bg: "#000000ff", padding: 4, radius: 0, angle: 0,
};
const STYLE_KEYS = Object.keys(BASE_STYLE);
// Text that never had a wrap width starts wrapping here, so a pasted paragraph stays on
// screen with its handle in reach. Wrap 0 (an explicit choice) is left alone.
const AUTO_WRAP = 600;
const PALETTE = [
    "#ffffffff", "#000000ff", "#9e9e9eff", "#ff5252ff", "#ff9800ff", "#ffeb3bff",
    "#4caf50ff", "#26c6daff", "#448affff", "#7c4dffff", "#ec407aff", "#00000000",
];
const FONTS = [
    "Helvetica", "Arial", "Inter", "Segoe UI", "Roboto", "Verdana", "Tahoma",
    "Trebuchet MS", "Georgia", "Times New Roman", "Garamond", "Courier New",
    "Consolas", "Impact", "Comic Sans MS", "system-ui", "serif", "sans-serif", "monospace",
];

const state = { selected: new Set(), bounds: new Map(), drag: null, editing: null, clipboard: null };

// Core Smart Guides for text drags. Core does not export it to extensions, so find its
// litegraph chunk among the loaded scripts and import that same URL (same module
// instance, so the same registered provider and your Smart Guides settings). Hashed file
// and minified export names change per build; the function name does not. Not found ->
// text drags simply do not snap.
let startMoveSnap = null;

async function findSmartGuides() {
    const url = performance.getEntriesByType("resource").map((e) => e.name).find((n) => /\/assets\/litegraph-[^/]+\.js$/.test(n));
    if (!url) return;
    const mod = await import(url).catch(() => null);
    startMoveSnap = Object.values(mod ?? {}).find((v) => typeof v === "function" && v.name === "startMoveSnap") ?? null;
}

// What moveSnap reads from a moving item: its box, and that it is not pinned.
function snapProxy(ids) {
    const boxes = ids.map((id) => state.bounds.get(id)).filter(Boolean);
    if (!boxes.length) return null;
    const x = Math.min(...boxes.map((b) => b.x)), y = Math.min(...boxes.map((b) => b.y));
    const r = Math.max(...boxes.map((b) => b.x + b.w)), btm = Math.max(...boxes.map((b) => b.y + b.h));
    return { boundingRect: [x, y, r - x, btm - y], pinned: false };
}

// ---------------------------------------------------------------- data

function root() {
    return app.rootGraph ?? app.graph;
}

function allItems() {
    const g = root();
    if (!g) return [];
    g.extra ??= {};
    g.extra[KEY] ??= [];
    return g.extra[KEY];
}

function graphId(graph) {
    return graph && graph !== root() ? graph.id : null;
}

// Ids of text inside a folded group (group_fold.js): out of sight and out of reach until it opens.
export const hiddenText = new Set();

// Items shown in the graph the canvas is currently displaying (root or a subgraph).
function visibleItems() {
    const gid = graphId(app.canvas?.graph);
    return allItems().filter((t) => (t.graph ?? null) === gid && !hiddenText.has(t.id));
}

function byId(id) {
    return allItems().find((t) => t.id === id);
}

function newId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
}

function getSetting(id) {
    return app.extensionManager?.setting?.get(id);
}

function setSetting(id, value) {
    app.extensionManager?.setting?.set(id, value);
}

function defaultStyle() {
    return { ...BASE_STYLE, ...(getSetting(STYLE_SETTING) ?? {}) };
}

function pickStyle(t) {
    return Object.fromEntries(STYLE_KEYS.map((k) => [k, t[k]]));
}

function addItem(x, y, text, style) {
    const t = { id: newId(), graph: graphId(app.canvas.graph), x, y, text, ...style };
    allItems().push(t);
    return t;
}

function removeItems(ids) {
    const g = root();
    g.extra[KEY] = allItems().filter((t) => !ids.has(t.id));
}

function capture() {
    const t = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
    if (!t) return;
    (t.captureCanvasState ?? t.checkState)?.call(t);
}

function redraw() {
    app.canvas?.setDirty(true, true);
}

function toast(severity, summary, detail) {
    app.extensionManager?.toast?.add?.({ severity, summary, detail, life: 3000 });
}

// ---------------------------------------------------------------- colour

const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });

/** Any CSS colour -> #rrggbbaa, or null when the browser cannot parse it. */
function toHex8(css) {
    if (typeof css !== "string" || !css.trim()) return null;
    if (css.trim() === "transparent") return "#00000000";
    probe.canvas.width = probe.canvas.height = 1;
    probe.clearRect(0, 0, 1, 1);
    probe.fillStyle = "#010203";
    probe.fillStyle = css;
    // An unparseable value leaves the sentinel in place.
    if (probe.fillStyle === "#010203" && css.trim().toLowerCase() !== "#010203") return null;
    probe.fillRect(0, 0, 1, 1);
    const [r, g, b, a] = probe.getImageData(0, 0, 1, 1).data;
    return "#" + [r, g, b, a].map((v) => v.toString(16).padStart(2, "0")).join("");
}

function rememberColour(hex) {
    if (!hex || hex.endsWith("00")) return;
    const recent = (getSetting(RECENT_SETTING) ?? []).filter((c) => c !== hex);
    recent.unshift(hex);
    setSetting(RECENT_SETTING, recent.slice(0, 10));
}

// ---------------------------------------------------------------- drawing

function fontOf(t, size = t.size) {
    const family = /^(serif|sans-serif|monospace|system-ui|cursive)$/.test(t.font) ? t.font : `"${t.font}"`;
    return `${t.italic ? "italic " : ""}${t.bold ? "bold " : ""}${size}px ${family}, sans-serif`;
}

function lineHeight(t) {
    return Math.round(t.size * 1.25);
}

// Greedy word wrap to `max` px; a word longer than a whole line breaks between letters.
function wrapLines(ctx, text, max) {
    const out = [];
    for (const para of text.split("\n")) {
        if (!max) {
            out.push(para);
            continue;
        }
        let line = "";
        for (const word of para.split(/(\s+)/)) {
            if (!word) continue;
            if (ctx.measureText(line + word).width <= max) {
                line += word;
            } else if (/^\s+$/.test(word)) {
                out.push(line);
                line = "";
            } else {
                if (line.trim()) out.push(line.trimEnd());
                line = "";
                for (const ch of word) {
                    if (line && ctx.measureText(line + ch).width > max) {
                        out.push(line);
                        line = "";
                    }
                    line += ch;
                }
            }
        }
        out.push(line.trimEnd());
    }
    return out;
}

function measure(ctx, t) {
    ctx.font = fontOf(t);
    const wrap = t.width ? Math.max(1, t.width - t.padding * 2) : 0;
    const lines = wrapLines(ctx, t.text || " ", wrap);
    const w = t.width || Math.max(...lines.map((s) => ctx.measureText(s).width)) + t.padding * 2;
    return { lines, w, h: lineHeight(t) * lines.length + t.padding * 2 };
}

function drawItem(ctx, t, scale) {
    const { lines, w, h } = measure(ctx, t);
    state.bounds.set(t.id, { x: t.x, y: t.y, w, h, angle: t.angle });
    ctx.save();
    if (t.angle) {
        ctx.translate(t.x + w / 2, t.y + h / 2);
        ctx.rotate((t.angle * Math.PI) / 180);
        ctx.translate(-(t.x + w / 2), -(t.y + h / 2));
    }
    if (!t.bg.endsWith("00")) {
        ctx.beginPath();
        ctx.roundRect(t.x, t.y, w, h, t.radius);
        ctx.fillStyle = t.bg;
        ctx.fill();
    }
    if (state.editing?.id !== t.id) {
        ctx.fillStyle = t.color;
        ctx.textBaseline = "top";
        ctx.textAlign = t.align;
        const lx = t.align === "center" ? t.x + w / 2 : t.align === "right" ? t.x + w - t.padding : t.x + t.padding;
        const lh = lineHeight(t);
        lines.forEach((s, i) => ctx.fillText(s, lx, t.y + t.padding + i * lh + (lh - t.size) / 2));
    }
    if (state.selected.has(t.id)) {
        ctx.strokeStyle = "rgba(69, 182, 224, 0.95)";
        ctx.lineWidth = 1.5 / scale;
        ctx.setLineDash([5 / scale, 3 / scale]);
        ctx.strokeRect(t.x - 3 / scale, t.y - 3 / scale, w + 6 / scale, h + 6 / scale);
    }
    ctx.restore();
}

function drawAll(canvas, ctx) {
    if (canvas !== app.canvas) return;
    const scale = canvas.ds?.scale || 1;
    followGroups(canvas.graph); // before bounds reset: it needs last frame's text boxes
    // Text inside a folded group keeps its last box, so it has one the moment the group opens.
    for (const id of [...state.bounds.keys()]) if (!hiddenText.has(id)) state.bounds.delete(id);
    for (const t of visibleItems()) drawItem(ctx, t, scale);
    // Undo, a workflow switch, entering a subgraph or a fold can take selected text away.
    const gone = [...state.selected].filter((id) => !state.bounds.has(id) || hiddenText.has(id));
    if (gone.length) {
        gone.forEach((id) => state.selected.delete(id));
        renderBar();
    }
    placeBar();
    placeEditor();
    placeHandle();
}

// ---------------------------------------------------------------- hit testing

function toGraph(e) {
    const c = app.canvas;
    const r = c.canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / c.ds.scale - c.ds.offset[0], (e.clientY - r.top) / c.ds.scale - c.ds.offset[1]];
}

function toScreen(x, y) {
    const c = app.canvas;
    const r = c.canvas.getBoundingClientRect();
    return [(x + c.ds.offset[0]) * c.ds.scale + r.left, (y + c.ds.offset[1]) * c.ds.scale + r.top];
}

function hitAt(x, y) {
    const items = visibleItems();
    for (let i = items.length - 1; i >= 0; i--) {
        const b = state.bounds.get(items[i].id);
        if (!b) continue;
        let px = x, py = y;
        if (b.angle) {
            // Undo the rotation about the box centre, then test the plain box.
            const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
            const a = (-b.angle * Math.PI) / 180;
            px = cx + (x - cx) * Math.cos(a) - (y - cy) * Math.sin(a);
            py = cy + (x - cx) * Math.sin(a) + (y - cy) * Math.cos(a);
        }
        if (px >= b.x && px <= b.x + b.w && py >= b.y && py <= b.y + b.h) return items[i];
    }
    return null;
}

// Legacy (canvas) nodes share the canvas element with us, so a node under the
// pointer must win. In Nodes 2.0 a node's DOM box takes the event before we see it.
function nodeUnder(x, y) {
    if (window.LiteGraph?.vueNodesMode) return null;
    return app.canvas.graph?.getNodeOnPos(x, y) ?? null;
}

function select(ids, add = false) {
    if (!add) state.selected.clear();
    for (const id of ids) state.selected.add(id);
    if (state.selected.size) app.canvas.deselectAll?.();
    renderBar();
    redraw();
}

function clearSelection() {
    if (!state.selected.size) return;
    state.selected.clear();
    renderBar();
    redraw();
}

function onPointerDown(e) {
    const c = app.canvas;
    if (!c) return;
    if (e.target !== c.canvas) {
        // A click on a node, a panel or a menu hands Delete and Escape back to core.
        if (!e.target.closest?.(".trent-ctext-bar, .trent-ctext-editor, .trent-ctext-handle")) {
            finishEdit();
            clearSelection();
        }
        return;
    }
    if (state.editing) finishEdit();
    if (e.button !== 0) return;
    const [x, y] = toGraph(e);
    const hit = nodeUnder(x, y) ? null : hitAt(x, y);
    if (!hit) {
        if (!e.shiftKey) clearSelection();
        return;
    }
    e.stopPropagation();
    e.preventDefault();
    if (e.shiftKey) {
        if (state.selected.has(hit.id)) state.selected.delete(hit.id);
        else state.selected.add(hit.id);
        select([], true);
        return;
    }
    if (!state.selected.has(hit.id)) select([hit.id]);
    let ids = [...state.selected];
    if (e.altKey) {
        ids = ids.map((id) => {
            const src = byId(id);
            return addItem(src.x, src.y, src.text, { ...pickStyle(src), width: src.width ?? 0 }).id;
        });
        select(ids);
    }
    const proxy = startMoveSnap && snapProxy(ids);
    state.drag = {
        start: [x, y], from: ids.map((id) => [id, byId(id).x, byId(id).y]), moved: e.altKey,
        snap: proxy ? startMoveSnap(app.canvas, [proxy]) : null,
    };
    window.addEventListener("pointermove", onPointerMove, true);
    window.addEventListener("pointerup", onPointerUp, true);
}

function onPointerMove(e) {
    const d = state.drag;
    if (!d) return;
    const [x, y] = toGraph(e);
    let dx = x - d.start[0], dy = y - d.start[1];
    if (Math.abs(dx) + Math.abs(dy) > 0.5) d.moved = true;
    if (d.snap) ({ x: dx, y: dy } = d.snap.offset({ x: dx, y: dy }, { snapToGrid: false }));
    for (const [id, ox, oy] of d.from) {
        const t = byId(id);
        if (t) { t.x = ox + dx; t.y = oy + dy; }
    }
    redraw();
}

function onPointerUp() {
    window.removeEventListener("pointermove", onPointerMove, true);
    window.removeEventListener("pointerup", onPointerUp, true);
    state.drag?.snap?.stop();
    if (state.drag?.moved) capture();
    state.drag = null;
}

function onDblClick(e) {
    const c = app.canvas;
    if (!c || e.target !== c.canvas) return;
    const [x, y] = toGraph(e);
    const hit = nodeUnder(x, y) ? null : hitAt(x, y);
    if (!hit) return;
    e.stopPropagation();
    e.preventDefault();
    startEdit(hit);
}

function typing() {
    const a = document.activeElement;
    return a && (a.tagName === "INPUT" || a.tagName === "TEXTAREA" || a.tagName === "SELECT" || a.isContentEditable);
}

function onKeyDown(e) {
    if (!state.selected.size || typing()) return;
    if (e.key === "Delete" || e.key === "Backspace") {
        removeItems(state.selected);
        clearSelection();
        capture();
    } else if (e.key === "Escape") {
        clearSelection();
    } else if (e.key === "Enter" && state.selected.size === 1) {
        startEdit(byId([...state.selected][0]));
    } else {
        return;
    }
    e.stopPropagation();
    e.preventDefault();
}

// ---------------------------------------------------------------- editing

let editor = null;

function startEdit(t) {
    if (!t) return;
    select([t.id]);
    state.editing = { id: t.id, before: t.text };
    renderBar();
    editor ??= makeEditor();
    editor.value = t.text;
    editor.style.display = "block";
    placeEditor();
    editor.focus();
    editor.select();
    redraw();
}

function finishEdit(cancel = false) {
    const ed = state.editing;
    if (!ed) return;
    // A style field still holding focus commits its value while the text is still the target.
    if (bar?.contains(document.activeElement)) document.activeElement.blur();
    state.editing = null;
    editor.style.display = "none";
    const t = byId(ed.id);
    if (t) {
        if (cancel) t.text = ed.before;
        else t.text = editor.value.replace(/\s+$/, "");
        if (!t.text) {
            removeItems(new Set([t.id]));
            state.selected.delete(t.id);
        }
        if (t.text !== ed.before) capture();
    }
    renderBar();
    redraw();
}

function makeEditor() {
    const ta = document.createElement("textarea");
    ta.className = "trent-ctext-editor";
    ta.spellcheck = false;
    // Live text, so the box and the wrap handle grow while typing; Esc restores `before`.
    ta.addEventListener("input", () => {
        const t = state.editing && byId(state.editing.id);
        if (t) {
            t.text = ta.value;
            if (t.width === undefined && measure(probe, { ...t, width: 0 }).w > AUTO_WRAP) t.width = AUTO_WRAP;
        }
        placeEditor();
        redraw();
    });
    ta.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Escape") finishEdit(true);
        else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) finishEdit();
    });
    // Focus moving into the style bar keeps the edit open.
    ta.addEventListener("blur", (e) => {
        if (!e.relatedTarget?.closest?.(".trent-ctext-bar")) finishEdit();
    });
    document.body.appendChild(ta);
    return ta;
}

function placeEditor() {
    if (!state.editing || !editor) return;
    const t = byId(state.editing.id);
    if (!t) return;
    const scale = app.canvas.ds.scale;
    const [sx, sy] = toScreen(t.x, t.y);
    const m = measure(probe, { ...t, text: editor.value });
    // Auto width gets a little slack so the caret never forces a premature wrap.
    const w = t.width ? m.w * scale : Math.max(40, m.w * scale + 12);
    Object.assign(editor.style, {
        left: `${sx}px`, top: `${sy}px`, width: `${w}px`,
        whiteSpace: t.width ? "pre-wrap" : "pre", overflowWrap: t.width ? "anywhere" : "normal",
        font: fontOf(t, t.size * scale), lineHeight: `${lineHeight(t) * scale}px`,
        padding: `${t.padding * scale}px`, color: t.color, textAlign: t.align,
        background: t.bg.endsWith("00") ? "rgba(0,0,0,0.35)" : t.bg,
        borderRadius: `${t.radius * scale}px`,
    });
    // The browser's own wrap decides the height, so the caret line is never clipped.
    editor.style.height = "0px";
    editor.style.height = `${Math.max(editor.scrollHeight, m.h * scale) + 2}px`;
}

// ---------------------------------------------------------------- wrap handle

let handle = null;

// The unrotated text being edited.
function handleTarget() {
    const t = state.editing && byId(state.editing.id);
    return t && !t.angle ? t : null;
}

function placeHandle() {
    handle ??= makeHandle();
    const t = handleTarget();
    const b = t && state.bounds.get(t.id);
    if (!b) {
        handle.style.display = "none";
        return;
    }
    // While typing, follow the editor: its height can run ahead of the last canvas frame.
    const [sx, sy] = toScreen(b.x + b.w, b.y);
    const h = editor.offsetHeight;
    Object.assign(handle.style, { display: "block", left: `${sx + 2}px`, top: `${sy}px`, height: `${Math.max(14, h)}px` });
}

function makeHandle() {
    const el = document.createElement("div");
    el.className = "trent-ctext-handle";
    el.title = "Drag to set the wrap width. Wrap 0 in the style bar turns wrapping off.";
    el.addEventListener("pointerdown", (e) => {
        const t = handleTarget();
        if (!t || e.button !== 0) return;
        // preventDefault keeps the editor focused, so wrapping can be set mid-typing.
        e.preventDefault();
        e.stopPropagation();
        const before = t.width ?? 0;
        const move = (ev) => {
            const [x] = toGraph(ev);
            t.width = Math.max(t.size + t.padding * 2, Math.round(x - t.x));
            renderBarField("width", t.width);
            redraw();
            placeEditor();
        };
        const up = () => {
            window.removeEventListener("pointermove", move, true);
            window.removeEventListener("pointerup", up, true);
            if ((t.width ?? 0) !== before) capture();
        };
        window.addEventListener("pointermove", move, true);
        window.addEventListener("pointerup", up, true);
    });
    document.body.appendChild(el);
    return el;
}

// ---------------------------------------------------------------- style bar

let bar = null;
let colourTarget = "color";

function selectedItems() {
    return [...state.selected].map(byId).filter(Boolean);
}

function applyStyle(patch, commit = true) {
    const items = selectedItems();
    for (const t of items) Object.assign(t, patch);
    redraw();
    if (commit && items.length) capture();
}

function el(tag, attrs = {}, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
        else if (k === "class") e.className = v;
        else e.setAttribute(k, v);
    }
    e.append(...kids);
    return e;
}

function colourRow(key, label) {
    const t = selectedItems()[0];
    const hex = t[key];
    const picker = el("input", { type: "color", value: hex.slice(0, 7), title: `${label} colour` });
    const alpha = el("input", { type: "range", min: 0, max: 255, value: parseInt(hex.slice(7, 9), 16), title: `${label} opacity` });
    const text = el("input", { type: "text", value: hex, class: "trent-ctext-hex", title: "Any CSS colour: #hex, rgb(), hsl() or a name" });
    const combined = () => picker.value + Number(alpha.value).toString(16).padStart(2, "0");
    const live = () => {
        const v = combined();
        text.value = v;
        applyStyle({ [key]: v }, false);
    };
    const commit = () => {
        rememberColour(combined());
        capture();
    };
    picker.addEventListener("input", live);
    alpha.addEventListener("input", live);
    picker.addEventListener("change", commit);
    alpha.addEventListener("change", commit);
    text.addEventListener("change", () => {
        const v = toHex8(text.value);
        if (!v) {
            text.value = selectedItems()[0]?.[key] ?? hex;
            toast("warn", "Unknown colour", "Use #hex, rgb(), hsl() or a CSS colour name.");
            return;
        }
        applyStyle({ [key]: v });
        rememberColour(v);
        renderBar();
    });
    const row = el("div", { class: `trent-ctext-row${colourTarget === key ? " active" : ""}`, onpointerdown: () => {
        colourTarget = key;
        bar.querySelectorAll(".trent-ctext-row").forEach((r) => r.classList.toggle("active", r === row));
    } }, el("span", { class: "trent-ctext-lbl" }, label), picker, alpha, text);
    if (window.EyeDropper) {
        row.append(el("button", { title: "Pick a colour from the screen", onclick: async () => {
            const res = await new window.EyeDropper().open().catch(() => null);
            if (!res) return;
            const v = toHex8(res.sRGBHex);
            applyStyle({ [key]: v });
            rememberColour(v);
            renderBar();
        } }, "\u{1F4A7}"));
    }
    return row;
}

function swatches(list, title) {
    return el("div", { class: "trent-ctext-swatches", title },
        ...list.map((c) => el("button", {
            class: "trent-ctext-swatch",
            style: `--sw:${c}`,
            title: `${c} (to ${colourTarget === "bg" ? "background" : "text"})`,
            onclick: () => {
                applyStyle({ [colourTarget]: c });
                rememberColour(c);
                renderBar();
            },
        })));
}

function renderBarField(key, value) {
    const input = bar?.querySelector(`input[data-key="${key}"]`);
    if (input && document.activeElement !== input) input.value = value;
}

function numberField(key, label, min, max, title = label) {
    const t = selectedItems()[0];
    const input = el("input", { type: "number", min, max, value: t[key] ?? 0, title, class: "trent-ctext-num", "data-key": key });
    input.addEventListener("input", () => {
        const v = Number(input.value);
        if (Number.isFinite(v)) applyStyle({ [key]: v }, false);
    });
    input.addEventListener("change", () => capture());
    return el("label", { class: "trent-ctext-field" }, label, input);
}

function toggle(key, label, title) {
    const t = selectedItems()[0];
    return el("button", { class: t[key] ? "on" : "", title, onclick: () => {
        applyStyle({ [key]: !t[key] });
        renderBar();
    } }, label);
}

async function loadSystemFonts(list) {
    const fonts = await window.queryLocalFonts().catch(() => null);
    if (!fonts) {
        toast("warn", "No font access", "The browser did not allow reading the system fonts.");
        return;
    }
    const names = [...new Set(fonts.map((f) => f.family))].sort();
    list.replaceChildren(...names.map((n) => el("option", { value: n })));
    toast("success", "Fonts loaded", `${names.length} system fonts in the font list.`);
}

function renderBar() {
    bar ??= document.body.appendChild(el("div", { class: "trent-ctext-bar", onpointerdown: (e) => {
        e.stopPropagation();
        // Buttons and empty bar space keep the editor focused; only fields take focus.
        if (!e.target.closest("input, select, textarea")) e.preventDefault();
    } }));
    const items = state.editing ? selectedItems() : [];
    if (!items.length) {
        bar.style.display = "none";
        return;
    }
    const t = items[0];
    const fontList = el("datalist", { id: "trent-ctext-fonts" }, ...FONTS.map((f) => el("option", { value: f })));
    const font = el("input", { type: "text", list: "trent-ctext-fonts", value: t.font, class: "trent-ctext-font", title: "Font family" });
    font.addEventListener("change", () => applyStyle({ font: font.value.trim() || BASE_STYLE.font }));
    const align = el("div", { class: "trent-ctext-group" }, ...["left", "center", "right"].map((a) =>
        el("button", { class: t.align === a ? "on" : "", title: `Align ${a}`, onclick: () => {
            applyStyle({ align: a });
            renderBar();
        } }, a[0].toUpperCase())));

    bar.replaceChildren(
        el("div", { class: "trent-ctext-line" },
            font, fontList,
            window.queryLocalFonts ? el("button", { title: "Add every font installed on this computer to the list", onclick: () => loadSystemFonts(fontList) }, "Aa+") : "",
            numberField("size", "Size", 4, 400),
            el("div", { class: "trent-ctext-group" }, toggle("bold", "B", "Bold"), toggle("italic", "I", "Italic")),
            align),
        colourRow("color", "Text"),
        colourRow("bg", "Back"),
        swatches(PALETTE, "Palette: click to set the active colour row"),
        swatches(getSetting(RECENT_SETTING) ?? [], "Recent colours"),
        el("div", { class: "trent-ctext-line" },
            numberField("padding", "Pad", 0, 200),
            numberField("radius", "Round", 0, 200),
            numberField("angle", "Angle", -360, 360),
            numberField("width", "Wrap", 0, 8000, "Wrap width in px (0 = no wrap). Or drag the handle on the right edge.")),
        el("div", { class: "trent-ctext-line" },
            el("button", { title: "Copy this text's style", onclick: () => { state.clipboard = pickStyle(t); toast("info", "Style copied", ""); } }, "Copy style"),
            el("button", { title: "Apply the copied style to the selected text", onclick: () => {
                if (!state.clipboard) return toast("info", "No style copied", "Use Copy style first.");
                applyStyle({ ...state.clipboard });
                renderBar();
            } }, "Paste style"),
            el("button", { title: "New text uses this style", onclick: () => { setSetting(STYLE_SETTING, pickStyle(t)); toast("success", "Default style saved", "New text uses this style."); } }, "Set default"),
            el("button", { class: "danger", title: "Delete the selected text", onclick: () => { finishEdit(true); removeItems(state.selected); clearSelection(); capture(); } }, "Delete")),
    );
    bar.style.display = "flex";
    placeBar();
}

function placeBar() {
    if (!bar || bar.style.display === "none") return;
    const b = state.bounds.get([...state.selected][0]);
    if (!b) return;
    const [sx, sy] = toScreen(b.x, b.y + b.h);
    const h = bar.offsetHeight;
    const top = sy + 10 + h > window.innerHeight ? toScreen(b.x, b.y)[1] - h - 10 : sy + 10;
    bar.style.left = `${Math.max(8, Math.min(sx, window.innerWidth - bar.offsetWidth - 8))}px`;
    bar.style.top = `${Math.max(8, top)}px`;
}

// ---------------------------------------------------------------- stack gesture

// For the Shift + right-drag stack (cable/wiretie.js): text boxes drawn last frame, and a mover.
export function textBoxes() {
    return visibleItems().flatMap((t) => {
        const b = state.bounds.get(t.id);
        return b ? [{ id: t.id, rect: [b.x, b.y, b.w, b.h] }] : [];
    });
}

// Text that moveText() placed since the last frame. followGroups() leaves it alone, so a
// command that moves a group and the text inside it does not move the text twice.
const placed = new Set();

export function moveText(id, dx, dy) {
    const t = byId(id);
    if (!t) return;
    t.x += dx;
    t.y += dy;
    const b = state.bounds.get(id);
    if (b) {
        b.x += dx;
        b.y += dy;
    }
    placed.add(id);
    redraw();
}

// ---------------------------------------------------------------- groups

// Core moves a dragged group's children through its layout store, and text is not a
// child. So follow groups by watching them: a group whose position changed and whose size
// did not was moved, and text centred inside its OLD rect moves by the same delta. Keyed
// by group object, so undo and workflow loads (new group objects) never move text.
const groupPrev = new WeakMap(); // group -> [x, y, w, h] last frame

function textCentre(t) {
    const b = state.bounds.get(t.id);
    return b ? [b.x + b.w / 2, b.y + b.h / 2] : [t.x, t.y];
}

function followGroups(graph) {
    const moved = new Set(placed); // nested groups move together: each text moves once
    placed.clear();
    for (const g of graph?.groups ?? []) {
        const now = [g.pos[0], g.pos[1], g.size[0], g.size[1]];
        const prev = groupPrev.get(g);
        groupPrev.set(g, now);
        if (!prev) continue;
        const dx = now[0] - prev[0], dy = now[1] - prev[1];
        if ((!dx && !dy) || now[2] !== prev[2] || now[3] !== prev[3]) continue;
        for (const t of visibleItems()) {
            if (moved.has(t.id)) continue;
            const [cx, cy] = textCentre(t);
            if (cx < prev[0] || cx > prev[0] + prev[2] || cy < prev[1] || cy > prev[1] + prev[3]) continue;
            t.x += dx;
            t.y += dy;
            moved.add(t.id);
        }
    }
}

// "Fit Group To Contents" (and grouping selected nodes) sizes a group with resizeTo(),
// which only reads each object's boundingRect. Text centred inside the group joins in.
function installGroupFit() {
    const proto = window.LiteGraph?.LGraphGroup?.prototype;
    if (!proto || proto.__trentCanvasTextFit) return;
    const orig = proto.resizeTo;
    proto.resizeTo = function (objects, padding) {
        const [gx, gy] = this.pos, [gw, gh] = this.size;
        const texts = visibleItems().flatMap((t) => {
            const b = state.bounds.get(t.id);
            if (!b) return [];
            const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
            return cx < gx || cx > gx + gw || cy < gy || cy > gy + gh ? [] : [{ boundingRect: [b.x, b.y, b.w, b.h] }];
        });
        return orig.call(this, texts.length ? [...objects, ...texts] : objects, padding);
    };
    proto.__trentCanvasTextFit = true;
}

// ---------------------------------------------------------------- commands

function addAtMouse() {
    const c = app.canvas;
    if (!c?.graph) return;
    const [x, y] = c.graph_mouse ?? [0, 0];
    startEdit(addItem(x, y, "Text", defaultStyle()));
    capture();
}

function rgthreeLabels(graph) {
    return (graph?.nodes ?? []).filter((n) => n.type === LABEL_TYPE);
}

function convertLabels() {
    const graph = app.canvas?.graph;
    const labels = rgthreeLabels(graph);
    if (!labels.length) return toast("info", "No labels", "This graph has no rgthree Labels.");
    for (const n of labels) {
        const p = n.properties ?? {};
        addItem(n.pos[0], n.pos[1], String(n.title ?? "").replace(/\\n/g, "\n").replace(/\n+$/, ""), {
            ...BASE_STYLE,
            font: p.fontFamily || BASE_STYLE.font,
            size: Number(p.fontSize) || BASE_STYLE.size,
            color: toHex8(p.fontColor) ?? BASE_STYLE.color,
            bg: toHex8(p.backgroundColor) ?? "#00000000",
            align: ["left", "center", "right"].includes(p.textAlign) ? p.textAlign : "left",
            padding: Number(p.padding) || 0,
            radius: Number(p.borderRadius) || 0,
            angle: Number(p.angle) || 0,
        });
        graph.remove(n);
    }
    redraw();
    capture();
    toast("success", "Labels converted", `${labels.length} rgthree Label${labels.length === 1 ? "" : "s"} now Canvas Text.`);
}

function installStyles() {
    document.head.appendChild(el("style", {}, `
.trent-ctext-editor { position: fixed; z-index: 1000; display: none; resize: none; overflow: hidden;
  border: 1px dashed rgba(69,182,224,.95); outline: none; white-space: pre; box-sizing: border-box; margin: 0; }
.trent-ctext-bar { position: fixed; z-index: 1000; display: none; flex-direction: column; gap: 6px; padding: 8px;
  background: var(--comfy-menu-bg, #202020); color: var(--input-text, #ddd); border: 1px solid var(--border-color, #444);
  border-radius: 8px; font: 12px sans-serif; box-shadow: 0 4px 16px rgba(0,0,0,.4); max-width: 430px; }
.trent-ctext-bar input, .trent-ctext-bar button { background: var(--comfy-input-bg, #2a2a2a); color: inherit;
  border: 1px solid var(--border-color, #444); border-radius: 4px; font: inherit; padding: 2px 6px; }
.trent-ctext-bar button { cursor: pointer; min-width: 24px; }
.trent-ctext-bar button.on { background: rgba(69,182,224,.35); border-color: rgba(69,182,224,.95); }
.trent-ctext-bar button.danger:hover { background: #a33; }
.trent-ctext-line, .trent-ctext-row, .trent-ctext-group { display: flex; gap: 4px; align-items: center; flex-wrap: wrap; }
.trent-ctext-row { padding: 2px 4px; border-radius: 4px; border: 1px solid transparent; }
.trent-ctext-row.active { border-color: rgba(69,182,224,.6); }
.trent-ctext-lbl { width: 32px; opacity: .8; }
.trent-ctext-row input[type=color] { width: 28px; height: 22px; padding: 0 2px; }
.trent-ctext-row input[type=range] { width: 90px; }
.trent-ctext-hex { width: 92px; font-family: monospace !important; }
.trent-ctext-font { width: 140px; }
.trent-ctext-num { width: 52px; }
.trent-ctext-field { display: flex; gap: 3px; align-items: center; }
.trent-ctext-swatches { display: flex; gap: 3px; flex-wrap: wrap; min-height: 0; }
.trent-ctext-bar .trent-ctext-swatch { width: 18px; min-width: 18px; height: 18px; padding: 0; border-radius: 3px;
  background: linear-gradient(var(--sw), var(--sw)), repeating-conic-gradient(#888 0 25%, #555 0 50%) 0 0 / 8px 8px; }
.trent-ctext-note { opacity: .75; }
.trent-ctext-handle { position: fixed; z-index: 1001; display: none; width: 6px; cursor: ew-resize;
  border-radius: 3px; background: rgba(69,182,224,.85); box-shadow: 0 0 0 1px rgba(0,0,0,.4); }
.trent-ctext-handle:hover { background: rgba(120,210,245,1); }
`));
}

app.registerExtension({
    name: "TrentNodes.CanvasText",

    settings: [
        { id: STYLE_SETTING, name: "Canvas Text default style", type: "hidden", defaultValue: BASE_STYLE },
        { id: RECENT_SETTING, name: "Canvas Text recent colours", type: "hidden", defaultValue: [] },
    ],

    commands: [
        { id: "TrentNodes.CanvasText.Add", label: "Add Canvas Text", icon: "pi pi-pencil", function: addAtMouse },
        { id: "TrentNodes.CanvasText.ConvertLabels", label: "Convert rgthree Labels to Canvas Text", function: convertLabels },
    ],

    keybindings: [
        { commandId: "TrentNodes.CanvasText.Add", combo: { key: "t" }, targetElementId: "graph-canvas" },
    ],

    menuCommands: [
        { path: ["TrentNodes"], commands: ["TrentNodes.CanvasText.Add", "TrentNodes.CanvasText.ConvertLabels"] },
    ],

    getCanvasMenuItems(canvas) {
        const items = [{ content: "Add Canvas Text", callback: addAtMouse }];
        if (rgthreeLabels(canvas.graph).length) {
            items.push({ content: "Convert rgthree Labels to Canvas Text", callback: convertLabels });
        }
        return items;
    },

    async setup() {
        installStyles();
        findSmartGuides();
        installGroupFit();
        window.addEventListener("pointerdown", onPointerDown, true);
        window.addEventListener("dblclick", onDblClick, true);
        window.addEventListener("keydown", onKeyDown, true);
        const c = app.canvas;
        const prev = c.onDrawForeground;
        c.onDrawForeground = function (ctx, area) {
            prev?.call(this, ctx, area);
            try { drawAll(this, ctx); } catch (e) { console.error("[CanvasText]", e); }
        };
    },
});
