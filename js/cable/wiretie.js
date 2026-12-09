// WIRE TIE -- Shift + right-drag a line across wires; on release every wire it cut is
// gathered into a comb sitting on the cut. Inspired by Dan Fessler's wire-tie demo.
//
// NODE STACK -- the same line drawn through 2+ nodes stacks them instead: left edges
// aligned under the top node, a STACK_GAP between each, every node as wide as the widest.
// The gap fits NKD-Reroutes' default Stack Gap (30), so linked neighbours get its weld,
// and NKD pulls them together when one collapses (its growPushes; not repeated here).
//
// Not upstream comfyui-cable-management code. Like groupcomb.js it only builds an
// ORDINARY comb, so everything after the tie -- drag, collapse, sort, flip, clipboard --
// is the pack's own behaviour. Unlike groupcomb it cannot use the public API: api.add
// always inserts the teeth in a link's LAST segment, and a cut can land on any segment
// of a rerouted wire. So it mints the teeth itself, ahead of the exact segment that was
// cut, through the helpers combs.js exports for the clipboard.

import { app } from "../../../scripts/app.js";
import { activeGraph, nodeById } from "./graph.js";
import { isEnabled } from "./enabled.js";
import { combCrossing, combRecords, layoutComb, mintTooth } from "./pathing/combs.js";
import { getCircuit } from "../noodle_wrangler.js";
import { moveText, textBoxes } from "../canvas_text.js";

// Mirrors the private geometry in pathing/combs.js (same as groupcomb.js).
const GATE_W = 24;
const PIN_PITCH = 20;
const PAD = 12;

const gateH = (n) => PAD * 2 + Math.max(2, Math.max(0, n - 1)) * PIN_PITCH;

const STACK_GAP = 16;
// A collapsed Vue card sizes to its title (w-max, capped) and ignores size[0], so the
// stack width is kept here and applied as a CSS min-width while the node is collapsed.
const STACK_WIDTH = "trent.stackWidth";

// Identity-transform context for hit tests: segment paths are built in graph space.
const hitCtx = document.createElement("canvas").getContext("2d");

// { pts, b, hits, nodes, combs } in graph space while the drag is live. pts are the start
// and every pivot (left click mid-drag); the line runs pts[0] -> ... -> pts[n-1] -> b.
let cut = null;
let leftHeld = false;
let hitsFrame = 0;

function toast(severity, summary, detail) {
  app.extensionManager?.toast?.add?.({ severity, summary, detail, life: 4000 });
}

// Same commit collapse.js uses: snapshot, mark modified, make it undoable.
function commit() {
  const t = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  if (!t) return;
  (t.captureCanvasState ?? t.checkState)?.call(t);
}

// canvas.renderedPaths holds every segment drawn last frame: an LLink is the segment
// ending at its target input, a Reroute the segment ending at that reroute. Either one
// is exactly the `before` createReroute wants, so the teeth land on the cut segment.
function segmentLinks(graph, seg) {
  if (seg instanceof window.LiteGraph.Reroute) return [...(seg.linkIds ?? [])];
  return graph.links.has(seg.id) ? [seg.id] : []; // floating links are not tieable
}

// The cut as straight legs: start -> pivots -> pointer.
function legsOf(c) {
  const pts = [...c.pts, c.b];
  const legs = [];
  for (let i = 0; i + 1 < pts.length; i++) {
    if (Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) >= 1) legs.push([pts[i], pts[i + 1]]);
  }
  return legs;
}

const cutLength = (legs) => legs.reduce((s, [a, b]) => s + Math.hypot(b[0] - a[0], b[1] - a[1]), 0);

function findHits(canvas, graph, legs) {
  if (cutLength(legs) < 4) return [];
  // Sample no farther apart than the stroke is wide, or a wire crossing square-on
  // can slip between two samples.
  hitCtx.lineWidth = (canvas.connections_width ?? 3) + 4;
  const found = [];
  for (const seg of canvas.renderedPaths ?? []) {
    if (!seg.path) continue;
    // The ribbon run inside an existing comb is not a wire you can tie.
    if (seg instanceof window.LiteGraph.Reroute && combCrossing(seg.parentId, seg.id)) continue;
    const links = segmentLinks(graph, seg);
    if (!links.length) continue;
    // t runs along the whole polyline (leg k covers k..k+1), so "first hit" still means
    // nearest the drag start.
    hit: for (let k = 0; k < legs.length; k++) {
      const [a, b] = legs[k];
      const steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (hitCtx.lineWidth * 0.8));
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = a[0] + (b[0] - a[0]) * t;
        const y = a[1] + (b[1] - a[1]) * t;
        if (hitCtx.isPointInStroke(seg.path, x, y)) {
          found.push({ seg, links, t: k + t, x, y });
          break hit;
        }
      }
    }
  }
  // One lane per wire: a wire that crosses the cut twice, or a junction reroute whose
  // branches were cut again further down, keeps only the hit nearest the drag start.
  found.sort((p, q) => p.t - q.t);
  const taken = new Set();
  const hits = found.filter((h) => {
    if (h.links.some((id) => taken.has(id))) return false;
    for (const id of h.links) taken.add(id);
    return true;
  });
  // Lane order is top pin first, so order along the gate's vertical axis.
  return hits.sort((p, q) => p.y - q.y || p.x - q.x);
}

// Most wires run left to right; a bundle that mostly flows the other way gets its
// gates mirrored so the pins still face their own ends.
function flowsLeft(graph, hits) {
  let left = 0;
  for (const h of hits) {
    const link = graph.links.get(h.links[0]);
    const src = link && nodeById(graph, link.origin_id);
    const dst = link && nodeById(graph, link.target_id);
    if (src?.pos && dst?.pos && dst.pos[0] < src.pos[0]) left++;
  }
  return left * 2 > hits.length;
}

function tie(graph, hits) {
  const n = hits.length;
  const cx = hits.reduce((s, h) => s + h.x, 0) / n;
  const cy = hits.reduce((s, h) => s + h.y, 0) / n;
  const y = cy - gateH(n) / 2;
  const recs = combRecords(graph, true);
  const id = recs.reduce((m, c) => Math.max(m, c.id), 0) + 1;
  const comb = flowsLeft(graph, hits)
    ? { id, in: { pos: [cx, y], pins: "right" }, out: { pos: [cx - GATE_W, y], pins: "left" }, lanes: [] }
    : { id, in: { pos: [cx - GATE_W, y], pins: "left" }, out: { pos: [cx, y], pins: "right" }, lanes: [] };
  recs.push(comb);
  for (const h of hits) {
    // Both teeth go in ahead of the same segment end, so the chain reads
    // ... -> in -> out -> end, which is the order every lane must have.
    const tIn = mintTooth(graph, h.seg);
    const tOut = mintTooth(graph, h.seg);
    if (tIn && tOut) comb.lanes.push({ in: tIn.id, out: tOut.id });
  }
  layoutComb(graph, comb);
  graph.setDirtyCanvas(true, true);
  commit();
}

function cardOf(node) {
  return window.LiteGraph?.vueNodesMode ? document.querySelector(`.lg-node[data-node-id="${node.id}"]`) : null;
}

// The box the user SEES, in graph space. A Nodes 2.0 card can be taller than node.size
// and a collapsed one narrower, so measure the card like NKD-Reroutes does.
function visibleRect(node) {
  const el = cardOf(node);
  if (el?.offsetHeight) {
    const c = app.canvas, r = c.canvas.getBoundingClientRect(), b = el.getBoundingClientRect();
    return [(b.left - r.left) / c.ds.scale - c.ds.offset[0], (b.top - r.top) / c.ds.scale - c.ds.offset[1], el.offsetWidth, el.offsetHeight];
  }
  const br = node.boundingRect;
  return br ? [br[0], br[1], br[2], br[3]] : null;
}

// Liang-Barsky: does segment a-b touch rect [x, y, w, h]?
function segmentHitsRect(a, b, [x, y, w, h]) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  let t0 = 0, t1 = 1;
  for (const [p, q] of [[-dx, a[0] - x], [dx, x + w - a[0]], [-dy, a[1] - y], [dy, y + h - a[1]]]) {
    if (p === 0) {
      if (q < 0) return false;
    } else {
      const t = q / p;
      if (p < 0) t0 = Math.max(t0, t);
      else t1 = Math.min(t1, t);
      if (t0 > t1) return false;
    }
  }
  return true;
}

// Nodes and Canvas Text the line crosses, top to bottom: { node, rect } or { text, rect }.
function findStackItems(graph, legs) {
  if (cutLength(legs) < 4) return [];
  const hit = (rect) => legs.some(([a, b]) => segmentHitsRect(a, b, rect));
  const out = textBoxes().filter((t) => hit(t.rect)).map((t) => ({ text: t.id, rect: t.rect }));
  for (const node of graph.nodes ?? []) {
    if (node.flags?.pinned) continue;
    const el = cardOf(node);
    // Hidden cable machinery (pass-through primitives) is not a node you can see.
    if (el && (el.style.visibility === "hidden" || el.dataset.cablemanagementHidden === "1")) continue;
    const rect = visibleRect(node);
    if (rect && hit(rect)) out.push({ node, rect });
  }
  return out.sort((p, q) => p.rect[1] - q.rect[1] || p.rect[0] - q.rect[0]);
}

function moveBy(node, dx, dy) {
  if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) return;
  node.setPos(node.pos[0] + dx, node.pos[1] + dy);
}

function nextFrames() {
  return new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
}

async function stack(graph, hits) {
  // Resize and move are one undo step: no capture may land between them.
  const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
  tracker?.beforeChange?.();
  try {
    await placeStack(graph, hits);
  } finally {
    tracker?.afterChange?.();
  }
}

async function placeStack(graph, hits) {
  // Text keeps its own width; only nodes are widened to the widest node.
  const nodes = hits.filter((h) => h.node);
  const open = nodes.filter((h) => !h.node.flags?.collapsed);
  const width = Math.max(...(open.length ? open : nodes).map((h) => h.rect[2]));
  for (const { node } of nodes) {
    // Every member, so one collapsed later keeps the stack width too.
    if (window.LiteGraph?.vueNodesMode) node.properties[STACK_WIDTH] = width;
    if (!node.flags?.collapsed && node.size[0] < width) {
      // Card width tracks size[0] 1:1 in Nodes 2.0 (and is the node width in legacy).
      node.setSize([width, node.size[1]]);
    }
  }
  graph.setDirtyCanvas(true, true);
  // Wider widgets can re-wrap and change heights: measure only after layout settles.
  await nextFrames();
  const [x0, y0] = hits[0].rect;
  let y = y0;
  const boxes = new Map(textBoxes().map((t) => [t.id, t.rect]));
  for (const h of hits) {
    const r = h.node ? visibleRect(h.node) : boxes.get(h.text) ?? h.rect;
    if (h.node) moveBy(h.node, x0 - r[0], y - r[1]);
    else moveText(h.text, x0 - r[0], y - r[1]);
    y += r[3] + STACK_GAP;
  }
  graph.setDirtyCanvas(true, true);
  await nextFrames();
}

// Per frame: a collapsed stack member gets the stored stack width as a CSS min-width.
// Every card that got one is marked, so the width also comes off when the node opens or
// when the stored width is gone (undo of the stack) -- never a leftover that blocks a
// resize or keeps an un-stacked node wide.
function applyStackWidths(graph) {
  if (!window.LiteGraph?.vueNodesMode) return;
  const want = new Map();
  for (const node of graph?.nodes ?? []) {
    const w = node.properties?.[STACK_WIDTH];
    if (w != null && node.flags?.collapsed) want.set(String(node.id), w);
  }
  for (const el of document.querySelectorAll(".lg-node[data-trent-stack-width]")) {
    if (want.has(el.dataset.nodeId)) continue;
    el.style.minWidth = "";
    delete el.dataset.trentStackWidth;
  }
  for (const [id, w] of want) {
    const el = document.querySelector(`.lg-node[data-node-id="${id}"]`);
    if (!el || el.style.minWidth === `${w}px`) continue;
    el.style.minWidth = `${w}px`;
    el.dataset.trentStackWidth = "1";
  }
}

function drawCut(canvas, ctx) {
  if (!cut) return;
  const s = canvas.ds.scale;
  const stacking = cut.nodes.length >= 2;
  ctx.save();
  if (stacking) {
    ctx.fillStyle = "rgba(255,255,255,0.08)";
    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 2 / s;
    for (const { rect } of cut.nodes) {
      ctx.beginPath();
      ctx.roundRect(rect[0] - 4 / s, rect[1] - 4 / s, rect[2] + 8 / s, rect[3] + 8 / s, 10 / s);
      ctx.fill();
      ctx.stroke();
    }
  } else {
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.lineWidth = (canvas.connections_width ?? 3) + 4;
    for (const h of cut.hits) ctx.stroke(h.seg.path);
  }
  ctx.setLineDash([6 / s, 4 / s]);
  ctx.lineWidth = 1.5 / s;
  ctx.strokeStyle = "#fff";
  ctx.beginPath();
  ctx.moveTo(cut.pts[0][0], cut.pts[0][1]);
  for (const p of cut.pts.slice(1)) ctx.lineTo(p[0], p[1]);
  ctx.lineTo(cut.b[0], cut.b[1]);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#fff";
  for (const p of cut.pts.slice(1)) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], 4 / s, 0, Math.PI * 2);
    ctx.fill();
  }
  const n = stacking ? cut.nodes.length : cut.hits.length;
  if (n) {
    const what = cut.nodes.some((h) => h.text) ? "items" : "nodes";
    const text = stacking ? `Stack ${n} ${what}` : n === 1 ? "Tie needs 2+ wires" : `Tie ${n} wires`;
    ctx.font = `${12 / s}px Arial`;
    const w = ctx.measureText(text).width + 12 / s;
    const x = cut.b[0] + 12 / s, y = cut.b[1] + 10 / s;
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(20,20,24,0.9)";
    ctx.beginPath();
    ctx.roundRect(x, y, w, 20 / s, 4 / s);
    ctx.fill();
    ctx.fillStyle = "#ddd";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + 6 / s, y + 10 / s);
  }
  ctx.restore();
}

function refreshHits() {
  hitsFrame = 0;
  const canvas = app.canvas, graph = activeGraph(app);
  if (!cut || !canvas || !graph) return;
  const legs = legsOf(cut);
  cut.nodes = findStackItems(graph, legs);
  cut.hits = cut.combs && cut.nodes.length < 2 ? findHits(canvas, graph, legs) : [];
  canvas.setDirty(true, false);
}

function finish() {
  const canvas = app.canvas, graph = activeGraph(app);
  const done = cut;
  cut = null;
  cancelAnimationFrame(hitsFrame);
  hitsFrame = 0;
  canvas?.setDirty(true, false);
  if (!done || !canvas || !graph) return;
  const legs = legsOf(done);
  if (cutLength(legs) < 4) return;
  const nodes = findStackItems(graph, legs);
  if (nodes.length >= 2) {
    stack(graph, nodes);
    return;
  }
  if (!done.combs) {
    // Combs do not draw while the pack is off, so there is nothing to tie into.
    toast("info", "Wire tie is off", "Turn on Cable Management (combs, ribbons, wire tie) in Settings > LiteGraph > Graph. Stacking nodes works without it.");
    return;
  }
  const hits = findHits(canvas, graph, legs);
  if (hits.length >= 2) {
    tie(graph, hits);
  } else if (getCircuit() && !window.LiteGraph?.vueNodesMode) {
    toast("info", "Nothing to tie", "Circuit noodles hide the wires from hit tests. Turn them off in Trent Tools.");
  } else if (hits.length === 1) {
    toast("info", "Nothing to tie", "A tie needs at least two wires.");
  }
}

// Shift ALONE: Ripple Edit owns Ctrl / Ctrl+Shift / Ctrl+Alt + right-drag.
const ours = (e) => e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey;

function install() {
  const canvasEl = () => app.canvas?.canvas;
  const graphPt = (e) => {
    const p = app.canvas.convertEventToCanvasOffset(e);
    return [p[0], p[1]];
  };

  const swallow = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  // A left click mid-drag pins a pivot; the line carries on from there.
  const pivot = (e) => {
    leftHeld = true;
    const p = graphPt(e);
    cut.pts.push(p);
    cut.b = p;
    refreshHits();
  };

  // Window CAPTURE listeners: litegraph binds its pointer handlers at construction, so
  // prototype patches never see real events (see noodle_wrangler.js).
  window.addEventListener("pointerdown", (e) => {
    if (cut) {
      // Only reached if the browser reports the left press as its own pointerdown.
      if (e.button === 0 && !leftHeld) pivot(e);
      swallow(e);
      return;
    }
    if (e.button !== 2 || !ours(e) || e.target !== canvasEl()) return;
    const p = graphPt(e);
    // Stacking needs no combs, so the gesture runs with cable management off too.
    cut = { pts: [p], b: p, hits: [], nodes: [], combs: isEnabled() };
    leftHeld = false;
    swallow(e);
  }, true);

  window.addEventListener("pointermove", (e) => {
    if (!cut) return;
    // A second button pressed while the right one is down arrives as a pointermove
    // with button 0 (a chorded press), not a pointerdown.
    if (e.button === 0 && e.buttons & 1 && !leftHeld) {
      pivot(e);
      swallow(e);
      return;
    }
    if (!(e.buttons & 1)) leftHeld = false;
    // Right button gone, whichever button came up last: the gesture is over.
    if (!(e.buttons & 2)) {
      cut.b = graphPt(e);
      swallow(e);
      finish();
      return;
    }
    cut.b = graphPt(e);
    if (!hitsFrame) hitsFrame = requestAnimationFrame(refreshHits);
    app.canvas.setDirty(true, false);
  }, true);

  window.addEventListener("pointerup", (e) => {
    if (!cut) return;
    swallow(e);
    if (e.button !== 2 && e.buttons & 2) {
      leftHeld = false;
      return;
    }
    cut.b = graphPt(e);
    finish();
  }, true);
  // Compat mouse events and the click from a pivot must not select or open anything.
  for (const type of ["mousedown", "mouseup", "click", "dblclick"]) {
    window.addEventListener(type, (e) => {
      if (cut && e.button === 0) swallow(e);
    }, true);
  }

  // Windows raises contextmenu AFTER the button comes up, so the gesture is over by
  // then; a Shift + right-click on the canvas is ours either way.
  window.addEventListener("contextmenu", (e) => {
    if (!cut && !(ours(e) && e.target === canvasEl())) return;
    e.preventDefault();
    e.stopPropagation();
  }, true);

  window.addEventListener("keydown", (e) => {
    if (!cut) return;
    if (e.key === "Escape") {
      cut = null;
      app.canvas?.setDirty(true, false);
      e.stopPropagation();
    } else if (e.key === "Backspace" && cut.pts.length > 1) {
      cut.pts.pop();
      refreshHits();
      swallow(e);
    }
  }, true);
  window.addEventListener("blur", () => {
    cut = null;
  });

  const canvas = app.canvas;
  const prev = canvas.onDrawForeground;
  canvas.onDrawForeground = function (ctx, area) {
    if (prev) prev.call(this, ctx, area);
    try {
      applyStackWidths(activeGraph(app));
      drawCut(this, ctx);
    } catch (e) { /* never break drawing */ }
  };
}

app.registerExtension({
  name: "TrentNodes.WireTie",
  setup: install
});
