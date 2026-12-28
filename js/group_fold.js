import { app } from "../../scripts/app.js";
import { hiddenText, moveText, textBoxes } from "./canvas_text.js";

/**
 * Group Fold
 *
 * Folds a group down to its title bar and closes the gap, like a ripple delete on a
 * timeline: what sits to the right of the group slides left into the space it gave up.
 * Unfolding opens the group again and pushes those items back out of the way.
 *
 *   Shift + Alt + Left    fold the selected groups (or the group under the pointer)
 *   Shift + Alt + Right   unfold them
 *   the arrow at the right end of a group's title bar toggles that group
 *
 * The contents stay in the graph, so a folded workflow still runs. They are collapsed,
 * parked under the bar and left out of drawing and hit testing; their wires end on the
 * bar's edges. The record lives in group.flags, which core saves with the group, so
 * save/load and undo/redo carry it for free.
 *
 * The ripple moves the "shadow" of the group: every item to its right that shares its
 * rows, plus whatever sits to the right of those in their rows, so a moved item never
 * runs into one that stays. A fold stops short of anything that would be hit on the
 * left. Each fold records what it moved and how far. Every fold or unfold takes all of
 * those moves back first and ripples the folds that remain again, so the layout depends
 * only on which groups are folded: any number of folds can open in any order and the
 * layout comes back exactly. Items made in a group's space while it was folded are
 * pushed out of it when it opens.
 */

const FLAG = "trent_fold";
const COMBS = "cablemanagement_combs";
const ARROWS = "TrentNodes.GroupFold.Arrows";
const EPS = 1;
const KEEP = 20; // clearance a pulled item keeps from what it slides toward
const GAP = 30; // clearance for a push when the fold had nothing to its right
const GATE_W = 24, GATE_PAD = 12, PIN_PITCH = 20; // gate body, as cable/pathing/combs.js lays it out

// Hidden node | group | reroute -> the folded group that hides it. Rebuilt from the fold
// records at the start of every frame.
let owner = new Map();
let arrows = true;
let rendering = false;
let style;

const LG = () => window.LiteGraph;
const titleH = () => LG().NODE_TITLE_HEIGHT;
const rec = (g) => g.flags[FLAG];

const right = (r) => r[0] + r[2];
const rows = (a, b) => a[1] < b[1] + b[3] && a[1] + a[3] > b[1];
const holds = (a, b) => b[0] >= a[0] && b[1] >= a[1] && right(b) <= right(a) && b[1] + b[3] <= a[1] + a[3];
const centred = (a, b) => {
    const x = b[0] + b[2] / 2, y = b[1] + b[3] / 2;
    return x >= a[0] && x <= right(a) && y >= a[1] && y <= a[1] + a[3];
};

// The visible bar that stands in for a hidden item. A fold inside a fold resolves to the outer one.
function bar(item) {
    let g = owner.get(item);
    for (let i = 0; i < 32 && owner.has(g); i++) g = owner.get(g);
    return g;
}

function combs(graph) {
    const list = graph.extra?.[COMBS];
    if (!Array.isArray(list)) return [];
    return list.filter((c) => c?.in?.pos && c?.out?.pos && c.lanes?.length
        && c.lanes.every((l) => graph.reroutes.has(l.in) && graph.reroutes.has(l.out)));
}

function gateRect(comb, which) {
    const [x, y] = comb[which].pos;
    return [x, y, GATE_W, comb.collapsed ? GATE_W : GATE_PAD * 2 + Math.max(2, comb.lanes.length - 1) * PIN_PITCH];
}

// A stashed ribbon leaves the gate outside its fold as loose teeth. Gives that gate's rect
// and its teeth that are in sight, for each stash entry.
function looseGates(graph, entries) {
    const out = [];
    for (const { comb, ...at } of entries) {
        for (const which of ["in", "out"]) {
            const teeth = comb.lanes.map((l) => graph.reroutes.get(l[which])).filter((p) => p && !owner.has(p));
            if (!teeth.length || !at[which][0]) continue;
            const pos = [teeth[0].pos[0] + at[which][1], teeth[0].pos[1] + at[which][2]];
            out.push({ teeth, rect: gateRect({ ...comb, [which]: { pos } }, which) });
        }
    }
    return out;
}

const stashes = (graph) => graph._groups.flatMap((g) => rec(g)?.combs ?? []);

// A node's boundingRect is only refreshed by the draw pass, and positions change inside one command.
function measure(graph) {
    for (const n of graph._nodes) n.updateArea(app.canvas.ctx);
}

// Everything the ripple of `self` can move, as { keys, kind, id, rect, move(dx), group? }.
// Hidden items ride their bar. kind indexes the id counters in graph.state (see `last`
// in hide).
function movables(graph, self) {
    const items = [];
    for (const n of graph._nodes) {
        if (owner.has(n)) continue;
        const b = n.boundingRect;
        items.push({ keys: [`n${n.id}`], kind: 0, id: n.id, rect: [b[0], b[1], b[2], b[3]], move: (dx) => { n.pos = [n.pos[0] + dx, n.pos[1]]; } });
    }
    for (const g of graph._groups) {
        if (owner.has(g) || g === self) continue;
        items.push({
            keys: [`g${g.id}`], kind: 1, id: g.id, rect: [g.pos[0], g.pos[1], g.size[0], g.size[1]], group: g,
            move: (dx) => {
                const follow = rec(g) && settled(g);
                g.setBounds(g.pos[0] + dx, g.pos[1], g.size[0], g.size[1]);
                if (follow) rec(g).at = [g.pos[0], g.pos[1]];
            },
        });
    }
    // Teeth follow their gate: the comb API re-lays them and refreshes the cable ledger.
    // A gate goes by its teeth, which outlive the comb record when a fold stashes it.
    const teeth = new Set();
    for (const comb of combs(graph)) {
        for (const which of ["in", "out"]) {
            const ids = comb.lanes.map((l) => l[which]);
            items.push({
                keys: ids.map((id) => `r${id}`), kind: 2, id: Math.min(...ids), rect: gateRect(comb, which),
                move: (dx) => window.__cablemanagementCombs.move(comb.id, which, comb[which].pos[0] + dx, comb[which].pos[1]),
            });
            for (const id of ids) teeth.add(id);
        }
    }
    // The loose teeth of a stashed ribbon still move as one, or the gate would come back torn.
    for (const { teeth: ps, rect } of looseGates(graph, stashes(graph))) {
        const ids = ps.map((p) => p.id);
        items.push({ keys: ids.map((id) => `r${id}`), kind: 2, id: Math.min(...ids), rect, move: (dx) => ps.forEach((p) => p.move(dx, 0)) });
        for (const id of ids) teeth.add(id);
    }
    for (const p of graph.reroutes.values()) {
        if (owner.has(p) || teeth.has(p.id)) continue;
        items.push({ keys: [`r${p.id}`], kind: 2, id: p.id, rect: [p.pos[0], p.pos[1], 0, 0], move: (dx) => p.move(dx, 0) });
    }
    for (const t of textBoxes()) items.push({ keys: [`t${t.id}`], rect: t.rect, move: (dx) => moveText(t.id, dx, 0) });
    return items;
}

const among = (keys) => {
    const set = new Set(keys);
    return (it) => it.keys.some((k) => set.has(k));
};

// How far left each item has come in the ripple pass that is running, by its first key.
let pulls = new Map();
const pulled = (it) => pulls.get(it.keys[0]) ?? 0;

function shift(movers, dx) {
    if (!dx) return;
    for (const m of movers) {
        m.move(dx);
        m.rect[0] += dx;
        pulls.set(m.keys[0], pulled(m) - dx);
    }
}

// Grows a set of movers from its seeds: what a moving group holds moves with it, and so
// does every item that starts at or right of a mover in its rows. A group that stays
// keeps hold of what is inside it; `around` (the groups the fold sits in) do not. Only
// items that pass `can` may join the seeds.
function spread(items, seeds, around, can) {
    const holders = items.filter((it) => it.group && !around.includes(it));
    const out = new Set(seeds);
    const drags = (m, t) => (m.group && centred(m.rect, t.rect)) || (t.rect[0] >= m.rect[0] - EPS && rows(t.rect, m.rect));
    for (let grew = out.size > 0; grew;) {
        grew = false;
        for (const t of items) {
            if (out.has(t) || !can(t)) continue;
            for (const m of out) {
                if (!drags(m, t)) continue;
                if (holders.every((q) => q === t || out.has(q) || !centred(q.rect, t.rect))) {
                    out.add(t);
                    grew = true;
                }
                break;
            }
        }
    }
    return out;
}

// How far the movers can slide left before one of them meets something that stays.
function reach(movers, solids, limit) {
    let room = limit;
    for (const u of solids) {
        if (movers.has(u) || !u.rect[2]) continue;
        for (const m of movers) {
            if (!rows(u.rect, m.rect) || (u.group && holds(u.rect, m.rect))) continue;
            const free = m.rect[0] - right(u.rect);
            if (free > -EPS) room = Math.min(room, free - KEEP);
        }
    }
    return Math.max(0, room);
}

// A group around the fold keeps its right padding: its edge follows whatever is rightmost
// inside it. Call before the move with the fold's rect; the result takes the rect after
// the move, resizes the groups and returns [group id, change] for those that changed.
function fitter(around, items, before) {
    around.sort((a, b) => a.rect[2] * a.rect[3] - b.rect[2] * b.rect[3]); // inner first: the outer one reads its result
    const held = around.map((a) => items.filter((it) => it !== a && centred(a.rect, it.rect)));
    const edge = (i, own) => Math.max(right(own), ...held[i].map((it) => right(it.rect)));
    const was = around.map((a, i) => edge(i, before));
    return (after) => around.flatMap((a, i) => {
        const grew = edge(i, after) - was[i];
        if (!grew) return [];
        a.group.setBounds(a.rect[0], a.rect[1], a.rect[2] + grew, a.rect[3]);
        a.rect[2] += grew;
        return [[a.group.id, grew]];
    });
}

// True while the bar is where the fold or a ripple put it. A bar that was dragged since
// has new neighbours: it ripples no more and only pushes when it opens.
function settled(g) {
    const r = rec(g);
    return Math.abs(g.pos[0] - r.at[0]) < EPS && Math.abs(g.pos[1] - r.at[1]) < EPS;
}

function barWidth(g, count) {
    const ctx = app.canvas.ctx, size = LG().GROUP_TEXT_SIZE;
    ctx.save();
    ctx.font = `${size}px ${LG().GROUP_FONT}`;
    const title = ctx.measureText(g.title + (g.pinned ? "📌" : "")).width;
    ctx.font = `${Math.round(size * 0.6)}px ${LG().GROUP_FONT}`;
    const tag = ctx.measureText(String(count)).width;
    ctx.restore();
    return Math.min(g.size[0], Math.ceil(size / 2 + title + 12 + tag + titleH()));
}

// Folds the group to its bar. The ripple comes after, in apply().
function hide(g) {
    const graph = g.graph;
    const [ox, oy] = g.pos, [w, h] = g.size;
    const full = [ox, oy, w, h];

    // A ribbon that enters the group dissolves into plain reroutes for the time of the
    // fold: the comb is only a record over native reroutes, so lifting the record out is
    // enough. A gate that stays outside is found again through its first tooth.
    const stash = [];
    for (const comb of combs(graph)) {
        const inside = ["in", "out"].map((which) => centred(full, gateRect(comb, which)));
        if (!inside[0] && !inside[1]) continue;
        const entry = { comb: JSON.parse(JSON.stringify(comb)) };
        ["in", "out"].forEach((which, i) => {
            const [x, y] = comb[which].pos, tooth = graph.reroutes.get(comb.lanes[0][which]).pos;
            entry[which] = inside[i] ? [0, x - ox, y - oy] : [1, x - tooth[0], y - tooth[1]];
        });
        stash.push(entry);
    }
    for (const { comb } of stash) window.__cablemanagementCombs.decompose(comb.id);

    measure(graph);
    g.recomputeInsideNodes();
    // Teeth go where their gate goes, and the gate's centre decides that: a gate that is
    // not in the group keeps every tooth in sight, with or without its ribbon.
    const teeth = new Set(combs(graph).flatMap((c) => c.lanes.flatMap((l) => [l.in, l.out])));
    for (const gate of looseGates(graph, [...stash, ...stashes(graph)])) {
        if (!centred(full, gate.rect)) for (const p of gate.teeth) teeth.add(p.id);
    }
    const nodes = [], groups = [], reroutes = [];
    for (const item of g._children) {
        if (owner.has(item)) continue;
        if (item instanceof LG().LGraphNode) nodes.push(item);
        else if (item instanceof LG().LGraphGroup) groups.push(item);
        else if (!teeth.has(item.id)) reroutes.push(item);
    }
    const texts = textBoxes().filter((t) => centred(full, t.rect)).map((t) => t.id);
    const mine = new Set([...nodes, ...groups]);
    const within = (item) => {
        for (let i = 0; i < 32 && item; i++, item = owner.get(item)) if (mine.has(item)) return true;
        return false;
    };

    const bw = barWidth(g, nodes.length);
    g.flags[FLAG] = {
        id: g.id, o: [ox, oy], at: [ox, oy], w, h, bw,
        // Items made after this point have ids above these.
        last: [graph.state.lastNodeId, graph.state.lastGroupId, graph.state.lastRerouteId],
        nodes: nodes.map((n) => [n.id, n.pos[0] - ox, n.pos[1] - oy, n.flags.collapsed ? 1 : 0]),
        groups: groups.map((c) => [c.id, c.pos[0] - ox, c.pos[1] - oy, c.size[0], c.size[1]]),
        // 1 = the wire leaves the group here, so the reroute parks on the bar's right edge
        reroutes: reroutes.map((p) => [p.id, p.pos[0] - ox, p.pos[1] - oy,
            within(graph.getNodeById(p.firstLink?.origin_id)) ? 1 : 0]),
        texts, combs: stash,
        // The ripple, written by ripple(): `moved` went left by s, `fit` resized the groups around.
        s: 0, gap: null, moved: [], fit: [],
    };
    for (const n of nodes) if (!n.flags.collapsed) n.collapse(true);
    g.setBounds(ox, oy, bw, titleH());
    for (const item of [...nodes, ...groups, ...reroutes]) if (item.selected) app.canvas.deselect(item);
    sync(graph);
}

// Pulls what sits right of a folded group into the space the group gave up.
function ripple(g) {
    const graph = g.graph, r = rec(g);
    const [ox, oy] = g.pos;
    const full = [ox, oy, r.w, r.h];

    measure(graph);
    const items = movables(graph, g);
    // Folds that rippled before this one may have pulled an item and this bar by different
    // amounts. `left` is the item's left edge against this group with those pulls undone.
    const own = pulls.get(`g${g.id}`) ?? 0;
    const left = (it) => it.rect[0] + pulled(it) - own;
    const around = items.filter((it) => it.group && centred([left(it), it.rect[1], it.rect[2], it.rect[3]], full));
    // The ripple starts from the group's right edge and takes nothing left of it.
    const edge = { rect: [-Infinity, oy, 0, r.h] };
    const movers = spread(items, [edge], around, (t) => left(t) >= ox + r.w - EPS);
    movers.delete(edge);
    // The group gives up w - bw. A neighbour that came closer to this bar than the bar
    // itself moved (a fold above or below pulled it) has used a part of that already.
    const used = Math.max(0, ...[...movers].filter((m) => rows(m.rect, full)).map((m) => pulled(m) - own));
    r.s = reach(movers, items.filter((it) => !around.includes(it)), Math.max(0, r.w - r.bw - used));
    r.gap = movers.size ? Math.min(...[...movers].map(left)) - (ox + r.w) : null;
    r.moved = r.s ? [...movers].flatMap((m) => m.keys) : [];
    const fit = fitter(around, items, full);
    shift(movers, -r.s);
    r.fit = fit([ox, oy, r.bw, titleH()]);
}

// Takes a ripple back: the same items move right by the same amount. Moves like that add
// up in any order, so after every fold is released the layout is the one with no ripple.
function release(g) {
    const graph = g.graph, r = rec(g);
    if (r.s) {
        measure(graph);
        const items = movables(graph, g);
        // Items made since the fold ride along where a ripple would have taken them.
        shift(spread(items, items.filter(among(r.moved)),
            items.filter((it) => it.group && centred(it.rect, [g.pos[0], g.pos[1], r.w, r.h])), (it) => it.id > r.last[it.kind]), r.s);
    }
    for (const [id, grew] of r.fit) {
        const a = graph._groups.find((c) => c.id === id);
        a?.setBounds(a.pos[0], a.pos[1], a.size[0] - grew, a.size[1]);
    }
    Object.assign(r, { s: 0, moved: [], fit: [] });
}

// Opens the group again. apply() released every ripple first, so the group's space is
// free but for what was made there while it was folded: that gets pushed out. A bar that
// was dragged has all-new neighbours and pushes whatever its space holds.
function open(g) {
    const graph = g.graph, r = rec(g);
    const [ox, oy] = g.pos;
    const full = [ox, oy, r.w, r.h];
    const back = settled(g);

    measure(graph);
    const items = movables(graph, g);
    const around = items.filter((it) => it.group && centred(it.rect, full));
    const free = items.filter((it) => !around.includes(it));
    const inWay = free.filter((it) => (!back || it.id > r.last[it.kind])
        && it.rect[0] >= ox - EPS && it.rect[0] < ox + r.w - 2 * EPS && rows(it.rect, full));
    const fit = fitter(around, items, back ? full : [ox, oy, r.bw, titleH()]);
    if (inWay.length) {
        const first = Math.min(...inWay.map((it) => it.rect[0]));
        shift(spread(free, inWay, around, (t) => t.rect[0] >= first - EPS), ox + r.w + (r.gap ?? GAP) - first);
    }
    fit(full);

    delete g.flags[FLAG];
    g.setBounds(ox, oy, r.w, r.h);
    const byId = new Map(graph._groups.map((c) => [c.id, c]));
    for (const [id, x, y, collapsed] of r.nodes) {
        const n = graph.getNodeById(id);
        if (!n) continue;
        // Expand before the position write: collapse() itself shifts the node.
        if (!collapsed && n.flags.collapsed) n.collapse(true);
        n.pos = [ox + x, oy + y];
    }
    for (const [id, x, y, cw, ch] of r.groups) {
        const c = byId.get(id);
        if (!c) continue;
        c.setBounds(ox + x, oy + y, cw, ch);
        // A fold inside came along with this group, so its bar is where it belongs.
        if (rec(c)) rec(c).at = [rec(c).at[0] + ox - r.o[0], rec(c).at[1] + oy - r.o[1]];
    }
    for (const [id, x, y] of r.reroutes) {
        const p = graph.reroutes.get(id);
        p?.move(ox + x - p.pos[0], oy + y - p.pos[1]);
    }
    for (const id of r.texts) moveText(id, ox - r.o[0], oy - r.o[1]);

    for (const entry of r.combs) {
        const comb = entry.comb;
        // Teeth that were deleted while the group was folded take their lane with them.
        comb.lanes = comb.lanes.filter((l) => graph.reroutes.has(l.in) && graph.reroutes.has(l.out));
        if (comb.lanes.length < 2) continue;
        const tooth = (which) => graph.reroutes.get(comb.lanes[0][which]).pos;
        for (const which of ["in", "out"]) {
            const [byTooth, x, y] = entry[which];
            const base = byTooth ? tooth(which) : [ox, oy];
            comb[which].pos = [base[0] + x, base[1] + y];
        }
        // The other gate is still inside a folded group: that fold takes the ribbon over.
        const host = comb.lanes.flatMap((l) => [l.in, l.out])
            .map((id) => owner.get(graph.reroutes.get(id))).find((o) => o && o !== g);
        if (host) {
            for (const which of ["in", "out"]) {
                if (!entry[which][0]) entry[which] = [1, comb[which].pos[0] - tooth(which)[0], comb[which].pos[1] - tooth(which)[1]];
            }
            rec(host).combs.push(entry);
            continue;
        }
        const list = graph.extra[COMBS] ??= [];
        if (list.some((c) => c.id === comb.id)) comb.id = Math.max(...list.map((c) => c.id)) + 1;
        list.push(comb);
        window.__cablemanagementCombs.move(comb.id, "in", ...comb.in.pos);
    }
    sync(graph);
}

// One step for any number of groups: every ripple is taken back, the groups open or
// fold, and the folds that remain ripple again from left to right. The layout then
// depends only on which groups are folded, not on the order they got there, so the
// layout with nothing folded is always the one the user made.
function apply(graph, todo) {
    const rippling = () => graph._groups.filter((b) => rec(b) && !owner.has(b) && settled(b));
    // A bar that was dragged away keeps the gap it closed: its ripple is forgotten.
    for (const b of graph._groups) {
        if (rec(b) && !owner.has(b) && !settled(b)) Object.assign(rec(b), { s: 0, moved: [], fit: [] });
    }
    for (const b of rippling()) release(b);
    for (const g of todo) {
        if (owner.has(g)) continue; // folded away by a group earlier in this list
        (rec(g) ? open : hide)(g);
    }
    pulls = new Map();
    for (const b of rippling().sort((a, b) => a.pos[0] - b.pos[0] || a.pos[1] - b.pos[1] || a.id - b.id)) ripple(b);
}

// Keeps what a fold hides parked under its bar, whatever moved the bar (drag, ripple, undo).
function sync(graph) {
    owner = new Map();
    hiddenText.clear();
    const folded = graph._groups.filter(rec);
    const byId = folded.length ? new Map(graph._groups.map((g) => [g.id, g])) : null;
    for (const g of folded) {
        const r = rec(g);
        // A pasted copy carries the original's record, and those members are not its own.
        if (r.id !== g.id) {
            delete g.flags[FLAG];
            continue;
        }
        for (const [id] of r.nodes) {
            const n = graph.getNodeById(id);
            if (n) owner.set(n, g);
        }
        for (const [id] of r.groups) {
            const c = byId.get(id);
            if (c) owner.set(c, g);
        }
        for (const [id] of r.reroutes) {
            const p = graph.reroutes.get(id);
            if (p) owner.set(p, g);
        }
        for (const id of r.texts) hiddenText.add(id);
    }

    const th = titleH();
    const depth = (g) => {
        let d = 0;
        while (d < 32 && (g = owner.get(g))) d++;
        return d;
    };
    // Outer folds first: a fold hidden inside another parks on a bar that must already be in place.
    for (const g of folded.filter(rec).sort((a, b) => depth(a) - depth(b))) {
        const r = rec(g), [x, y] = g.pos;
        if (!owner.has(g) && (g.size[0] !== r.bw || g.size[1] !== th)) g.setBounds(x, y, r.bw, th);
        const edge = x + rec(bar(g) ?? g).bw;
        for (const [id] of r.nodes) {
            const n = graph.getNodeById(id);
            if (n && (n.pos[0] !== x || n.pos[1] !== y + th)) n.pos = [x, y + th];
        }
        for (const [id] of r.groups) {
            const c = byId.get(id);
            if (c && (c.pos[0] !== x || c.pos[1] !== y || c.size[0] || c.size[1])) c.setBounds(x, y, 0, 0);
        }
        for (const [id, , , out] of r.reroutes) {
            const p = graph.reroutes.get(id);
            if (!p) continue;
            const px = out ? edge : x, py = y + th / 2;
            if (p.pos[0] !== px || p.pos[1] !== py) p.move(px - p.pos[0], py - p.pos[1]);
        }
    }

    // Nodes 2.0 draws nodes as DOM elements, which no canvas patch reaches.
    const ids = LG().vueNodesMode
        ? [...owner.keys()].filter((it) => it instanceof LG().LGraphNode).map((n) => `[data-node-id="${n.id}"]`)
        : [];
    const css = ids.length ? `${ids.join(",")}{display:none!important}` : "";
    if (style.textContent !== css) style.textContent = css;
}

function targets() {
    const c = app.canvas;
    const picked = [...c.selectedItems].filter((it) => it instanceof LG().LGraphGroup);
    if (picked.length) return picked;
    const under = c.graph.getGroupOnPos(c.graph_mouse[0], c.graph_mouse[1]);
    return under ? [under] : [];
}

// want: true = fold, false = unfold, undefined = toggle each group
function run(groups, want) {
    const c = app.canvas, graph = c.graph;
    sync(graph);
    const todo = groups.filter((g) => !owner.has(g) && (want === undefined || !!rec(g) !== want));
    if (!todo.length) {
        if (!groups.length) app.extensionManager.toast.add({ severity: "info", summary: "Select a group first", life: 3000 });
        return;
    }
    c.emitBeforeChange();
    try {
        apply(graph, todo);
    } finally {
        c.emitAfterChange();
    }
    c.setDirty(true, true);
}

function onPointerDown(e) {
    const c = app.canvas;
    if (!arrows || e.button !== 0 || e.target !== c.canvas || c.read_only) return;
    const [x, y] = c.convertEventToCanvasOffset(e);
    const g = c.graph.getGroupTitlebarOnPos(x, y);
    if (!g || x < g.pos[0] + g.size[0] - titleH() || c.graph.getNodeOnPos(x, y, c.visible_nodes)) return;
    e.stopPropagation();
    e.preventDefault();
    run([g]);
}

function install() {
    const { LGraph, LGraphNode, LGraphGroup, Reroute } = LG();
    const CP = app.canvas.constructor.prototype, NP = LGraphNode.prototype, GP = LGraphGroup.prototype;

    const draw = CP.draw;
    CP.draw = function (...args) {
        // A bad record must not take core's render loop down with it.
        try {
            if (this.graph) sync(this.graph);
        } catch (e) {
            console.error("[GroupFold]", e);
        }
        return draw.apply(this, args);
    };

    // Three guards, because other packs wrap computeVisibleNodes too (KJNodes adds
    // Set/Get nodes back after the fact) and the wrap order is not ours to pick.
    const visible = CP.computeVisibleNodes;
    CP.computeVisibleNodes = function (...args) {
        const out = visible.apply(this, args);
        if (owner.size) {
            for (let i = out.length - 1; i >= 0; i--) if (owner.has(out[i])) out.splice(i, 1);
        }
        return out;
    };
    const drawNode = CP.drawNode;
    CP.drawNode = function (node, ctx) {
        if (!owner.has(node)) return drawNode.call(this, node, ctx);
    };
    // A parked node takes the bar's footprint, so a group drag carries it and Smart Guides
    // see one rectangle, not a pile of collapsed nodes of other widths.
    const measureNode = NP.measure;
    NP.measure = function (out, ctx) {
        measureNode.call(this, out, ctx);
        const b = bar(this);
        if (b) out[2] = b.size[0];
    };
    const pointInside = NP.isPointInside;
    NP.isPointInside = function (x, y) {
        return !owner.has(this) && pointInside.call(this, x, y);
    };

    // Wires of a hidden node end on its bar: inputs on the left edge, outputs on the right.
    const inputPos = NP.getInputPos, outputPos = NP.getOutputPos;
    NP.getInputPos = function (slot) {
        const b = bar(this);
        return b ? [b.pos[0], b.pos[1] + titleH() / 2] : inputPos.call(this, slot);
    };
    NP.getOutputPos = function (slot) {
        const b = bar(this);
        return b ? [b.pos[0] + b.size[0], b.pos[1] + titleH() / 2] : outputPos.call(this, slot);
    };

    // A wire with both ends under one bar is not drawn. For the rest, hidden reroutes drop
    // out of the chain while it renders, so they get no dot and no hit area.
    const segments = CP._renderAllLinkSegments;
    CP._renderAllLinkSegments = function (ctx, link, ...rest) {
        if (!owner.size) return segments.call(this, ctx, link, ...rest);
        const from = bar(this.graph.getNodeById(link.origin_id));
        if (from && from === bar(this.graph.getNodeById(link.target_id))) return;
        rendering = true;
        try {
            return segments.call(this, ctx, link, ...rest);
        } finally {
            rendering = false;
        }
    };
    const chain = Reroute.prototype.getReroutes;
    Reroute.prototype.getReroutes = function (...args) {
        const list = chain.apply(this, args);
        return rendering && list ? list.filter((p) => !owner.has(p)) : list;
    };

    const drawGroup = GP.draw;
    GP.draw = function (canvas, ctx) {
        if (owner.has(this)) return;
        drawGroup.call(this, canvas, ctx);
        if (!arrows) return;
        const r = rec(this), th = titleH(), s = th / 6;
        const cx = this.pos[0] + this.size[0] - th / 2, cy = this.pos[1] + th / 2;
        ctx.save();
        ctx.fillStyle = this._titleTextColor;
        ctx.beginPath();
        if (r) {
            ctx.moveTo(cx - s * 0.6, cy - s);
            ctx.lineTo(cx + s * 0.8, cy);
            ctx.lineTo(cx - s * 0.6, cy + s);
        } else {
            ctx.moveTo(cx - s, cy - s * 0.6);
            ctx.lineTo(cx + s, cy - s * 0.6);
            ctx.lineTo(cx, cy + s * 0.8);
        }
        ctx.fill();
        if (r) {
            ctx.globalAlpha *= 0.7;
            ctx.font = `${Math.round(LG().GROUP_TEXT_SIZE * 0.6)}px ${LG().GROUP_FONT}`;
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText(String(r.nodes.length), cx - th / 2 + 4, cy + 1);
        }
        ctx.restore();
    };

    // "Fit Group To Contents" would wrap the bar around the parked nodes.
    const resizeTo = GP.resizeTo;
    GP.resizeTo = function (...args) {
        if (!rec(this)) return resizeTo.apply(this, args);
    };

    // Deleting a folded group's frame gives its contents back first, as it does for an open group.
    const remove = LGraph.prototype.remove;
    LGraph.prototype.remove = function (item, ...rest) {
        if (item instanceof LGraphGroup && this === app.canvas.graph && this._groups.includes(item)
            && rec(item) && !owner.has(item)) apply(this, [item]);
        return remove.call(this, item, ...rest);
    };
}

app.registerExtension({
    name: "TrentNodes.GroupFold",

    settings: [
        {
            id: ARROWS,
            category: ["TrentNodes", "Group Fold", "Arrows"],
            name: "Show the fold arrow on group title bars",
            type: "boolean",
            defaultValue: true,
            tooltip: "Click the arrow to fold a group to its title bar and pull the items on its right into the gap. Shift+Alt+Left and Shift+Alt+Right do the same for the selected groups.",
            onChange: (value) => {
                arrows = value;
                app.canvas?.setDirty(true, true);
            },
        },
    ],

    commands: [
        { id: "TrentNodes.GroupFold.Fold", label: "Fold Group", icon: "pi pi-angle-double-left", function: () => run(targets(), true) },
        { id: "TrentNodes.GroupFold.Unfold", label: "Unfold Group", icon: "pi pi-angle-double-right", function: () => run(targets(), false) },
        { id: "TrentNodes.GroupFold.Toggle", label: "Fold / Unfold Group", icon: "pi pi-arrows-h", function: () => run(targets()) },
    ],

    getSelectionToolboxCommands(selectedItem) {
        return selectedItem instanceof LG().LGraphGroup ? ["TrentNodes.GroupFold.Toggle"] : [];
    },

    // Shift + Arrow alone aligns the selected nodes in Easy-Use and Ctrl + Arrow nudges them in
    // tinyterraNodes. Both listen on raw keydown, so the keybinding registry shows no conflict.
    keybindings: [
        { commandId: "TrentNodes.GroupFold.Fold", combo: { key: "ArrowLeft", shift: true, alt: true }, targetElementId: "graph-canvas" },
        { commandId: "TrentNodes.GroupFold.Unfold", combo: { key: "ArrowRight", shift: true, alt: true }, targetElementId: "graph-canvas" },
    ],

    menuCommands: [
        { path: ["TrentNodes"], commands: ["TrentNodes.GroupFold.Fold", "TrentNodes.GroupFold.Unfold"] },
    ],

    async setup() {
        style = document.head.appendChild(document.createElement("style"));
        install();
        window.addEventListener("pointerdown", onPointerDown, true);
    },
});
