"""The 對話助手's model canvas (SmartPLS-style): constructs are boxes, items
chips inside them, hypotheses arrows. Edits stay a draft until 「套用這組
模型」 sends them to /chat/model.

- drag a box: its items move with it
- drag an item into another box: reassigned (every construct keeps 2 items)
- drag from a box's right-hand dot to another box: new path
- right-click an arrow → Delete Edge: path removed

streamlit-flow returns positions only (it drops parent/child links), so the
box an item belongs to is worked out here from where it was dropped.
"""
import base64
import copy
import hashlib
import json
from typing import Dict, List, Optional, Tuple

import streamlit as st
from streamlit_flow import streamlit_flow

from i18n import sep, tr

# β-source labels from /chat/path-results (shared backend text).
_SOURCE_EN = {"R 完整版驗證": "the full R validation", "R/seminr": "R/seminr",
              "快速診斷（論文數字以 R 完整版為準）": "the quick diagnosis (report the full R validation's numbers)"}
from streamlit_flow.elements import StreamlitFlowEdge, StreamlitFlowNode
from streamlit_flow.state import StreamlitFlowState

from api_client import get, is_error, post_json, show_error

BOX_W, ITEM_W, ITEM_H, HEAD_H, GAP = 150, 126, 22, 30, 4
COL_GAP, ROW_GAP = 480, 14
CANVAS_H = 500  # fits the dialog with the buttons above it  # wide columns: the arrows (and their H labels) fan out instead of bunching
COLORS = {"exo": "#e8f0fe", "endo": "#fef3e2", "unused": "#eef0f3"}


def _item_home(k: int) -> Tuple[float, float]:
    """Where item k sits inside its box (relative to the box)."""
    return (12, HEAD_H + k * (ITEM_H + GAP))


def _box_h(n: int) -> int:
    return HEAD_H + n * (ITEM_H + GAP) + GAP


def _item_label(construct: str, item: str) -> str:
    """「COMP - 題目文字」 headers show as their code, like the upload table."""
    text = item.split(" - ", 1)[1] if item.startswith(f"{construct} - ") else item
    return text if len(text) <= 16 else text[:15] + "…"


def _layout(cd: Dict[str, List[str]], sm: Dict[str, List[str]]) -> Dict[str, Tuple[float, float]]:
    """One column per level, left to right: the constructs that only predict,
    then each outcome one column right of anything that predicts it.
    Constructs in no hypothesis get their own column on the far left. Live,
    two columns per level had arrows running behind the boxes."""
    depth: Dict[str, int] = {}

    def d(c: str, seen=()) -> int:
        if c in depth:
            return depth[c]
        if c not in sm or c in seen:
            return 0
        depth[c] = 1 + max((d(iv, seen + (c,)) for iv in sm[c] if iv in cd), default=0)
        return depth[c]

    in_model = {n for dv, ivs in sm.items() for n in [dv, *ivs]}
    columns: Dict[int, List[str]] = {}
    for c in cd:
        level = d(c) if c in in_model else -1
        columns.setdefault(level, []).append(c)
    heights = {k: sum(_box_h(len(cd[c])) + ROW_GAP for c in cs) - ROW_GAP for k, cs in columns.items()}
    tallest = max(heights.values()) if heights else 0
    pos = {}
    for k, cs in columns.items():
        y = (tallest - heights[k]) / 2  # every column centred on the tallest one
        for c in cs:
            pos[c] = ((k + (1 if -1 in columns else 0)) * COL_GAP, y)
            y += _box_h(len(cd[c])) + ROW_GAP
    return pos


def _h_numbers(cd: Dict[str, List[str]], sm: Dict[str, List[str]]) -> Dict[Tuple[str, str], int]:
    """H1, H2, … exactly as the sidebar diagram (and the report) number them."""
    out, n = {}, 0
    for dv, ivs in sm.items():
        for iv in ivs:
            if iv in cd and dv in cd and iv != dv:
                n += 1
                out[(iv, dv)] = n
    return out


def _edge_style(results: Dict[str, Dict], h: Optional[int], iv: str, dv: str) -> Tuple[str, Dict, str]:
    """Label, line style and colour -- the sidebar diagram's: blue with
    H-number, β and stars when significant; grey dashed when not."""
    if h is None:
        return tr("新增（未套用）", "New (not applied)"), {"stroke": "#d97706", "strokeWidth": 2, "strokeDasharray": "6 4"}, "#d97706"
    r = results.get(f"{iv}→{dv}")
    if not r or r.get("beta") is None or r.get("p_value") is None:
        return f"H{h}", {"stroke": "#1a56db", "strokeWidth": 2}, "#1a56db"
    p = r["p_value"]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " n.s."
    label = f"H{h}  β={r['beta']:.2f}{stars}"
    if p < 0.05:
        return label, {"stroke": "#1a56db", "strokeWidth": 2.4}, "#1a56db"
    return label, {"stroke": "#9ca3af", "strokeWidth": 1.4, "strokeDasharray": "5 4"}, "#6b7280"


def _build(cd, sm, pos, results, h_numbers) -> StreamlitFlowState:
    in_model = {n for dv, ivs in sm.items() for n in [dv, *ivs]}
    nodes, edges = [], []
    for c, items in cd.items():
        x, y = pos[c]
        kind = "endo" if c in sm else "exo" if c in in_model else "unused"
        nodes.append(StreamlitFlowNode(
            f"c::{c}", (x, y), {"content": f"**{c}**"}, "default", "right", "left",
            draggable=True, connectable=True, z_index=0,
            style={"width": BOX_W, "height": _box_h(len(items)), "background": COLORS[kind], "color": "#1f2937",
                   "border": "1.5px solid #5b6b8c", "borderRadius": 10, "padding": 4,
                   "display": "flex", "alignItems": "flex-start", "justifyContent": "center"}))
        for k, it in enumerate(items):
            # A child of its box (position relative to it), so dragging the
            # box carries its items along while it moves.
            nodes.append(StreamlitFlowNode(
                f"i::{it}", _item_home(k), {"content": _item_label(c, it)},
                "default", "right", "left", draggable=True, connectable=False, z_index=10,
                style={"width": ITEM_W, "height": ITEM_H, "padding": 0, "fontSize": 11, "lineHeight": "1", "color": "#1f2937",
                       "display": "flex", "alignItems": "center", "justifyContent": "center",
                       "background": "#ffffff", "border": "1px solid #c3cad9", "borderRadius": 6},
                parentNode=f"c::{c}", parentId=f"c::{c}"))
    for dv, ivs in sm.items():
        for iv in ivs:
            if iv in cd and dv in cd:
                label, style, colour = _edge_style(results, h_numbers.get((iv, dv)), iv, dv)
                edges.append(StreamlitFlowEdge(
                    f"e::{iv}->{dv}", f"c::{iv}", f"c::{dv}", marker_end={"type": "arrowclosed", "color": colour},
                    deletable=True, label=label, label_show_bg=True,
                    label_style={"fontSize": 11, "fill": colour, "fontWeight": 600}, style=style))
    return StreamlitFlowState(nodes, edges)


def _read_back(flow, cd, pos) -> Tuple[Dict[str, List[str]], Dict, bool]:
    """(new construct_dict, box positions, whether to redraw). Items report
    positions relative to their box: one dropped away from its slot goes to
    the box under it, or back to its slot."""
    at = {n.id: (n.position["x"], n.position["y"]) for n in flow.nodes}
    pos = dict(pos)
    for c in cd:
        p = at.get(f"c::{c}")
        if p:
            pos[c] = p
    new_cd = {c: list(items) for c, items in cd.items()}
    redraw = False
    for c, items in cd.items():
        for k, it in enumerate(items):
            p = at.get(f"i::{it}")
            home = _item_home(k)
            if not p or (abs(p[0] - home[0]) <= 2 and abs(p[1] - home[1]) <= 2):
                continue
            redraw = True
            cx, cy = pos[c][0] + p[0] + ITEM_W / 2, pos[c][1] + p[1] + ITEM_H / 2
            inside = [d for d in cd if d != c and pos[d][0] <= cx <= pos[d][0] + BOX_W
                      and pos[d][1] <= cy <= pos[d][1] + _box_h(len(cd[d]))]
            if inside and len(new_cd[c]) > 2:
                new_cd[c].remove(it)
                new_cd[inside[0]].append(it)
    return new_cd, pos, redraw


def _paths(flow) -> Dict[str, List[str]]:
    sm: Dict[str, List[str]] = {}
    for e in flow.edges:
        iv, dv = e.source.removeprefix("c::"), e.target.removeprefix("c::")
        if iv != dv and iv not in sm.get(dv, []):
            sm.setdefault(dv, []).append(iv)
    return sm


def _diff(cd0, sm0, cd, sm) -> List[str]:
    pairs = lambda m: {(iv, dv) for dv, ivs in m.items() for iv in ivs}
    at0 = {i: c for c, its in cd0.items() for i in its}
    lines = [tr(f"➕ 新增路徑 {a} → {b}", f"➕ add path {a} → {b}") for a, b in sorted(pairs(sm) - pairs(sm0))]
    lines += [tr(f"➖ 刪除路徑 {a} → {b}", f"➖ remove path {a} → {b}") for a, b in sorted(pairs(sm0) - pairs(sm))]
    lines += [tr(f"🔀 {_item_label(c, i)} 改到 {c}（原本在 {at0[i]}）", f"🔀 {_item_label(c, i)} moved to {c} (was in {at0[i]})") for c, its in cd.items() for i in its if i in at0 and at0[i] != c]
    return lines


def _png(cd, sm) -> Optional[bytes]:
    key = "_canvas_png_" + hashlib.sha256(json.dumps([cd, sm], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if key not in st.session_state:
        for k in [k for k in st.session_state if k.startswith("_canvas_png_")]:
            del st.session_state[k]
        d = post_json("/diagram", {"construct_dict": cd, "structural_model": sm or None, "include_png": True, "annotate": True})
        st.session_state[key] = None if is_error(d) or not d.get("png_base64") else base64.b64decode(d["png_base64"])
    return st.session_state[key]


def render_model_canvas(cd: Dict[str, List[str]], sm: Optional[Dict[str, List[str]]], version: int) -> Optional[Dict]:
    """Draws the canvas for the applied model (cd, sm) -- inside the page's
    st.dialog, so its own reruns are fragment-scoped and keep the dialog
    open. Returns the /chat/model result when the user applies an edit."""
    sm = sm or {}
    base = json.dumps([cd, sm, version], sort_keys=True, ensure_ascii=False)
    state = st.session_state.get("model_canvas")
    if not state or state["base"] != base:
        res = get("/chat/path-results")
        results = {} if is_error(res) else res.get("paths") or {}
        pos = _layout(cd, sm)
        state = {"base": base, "cd": copy.deepcopy(cd), "pos": pos, "results": results, "h": _h_numbers(cd, sm),
                 "source": None if is_error(res) else res.get("source"),
                 "analysed": False if is_error(res) else bool(res.get("analysed")),
                 "flow": _build(cd, sm, pos, results, _h_numbers(cd, sm))}
        st.session_state["model_canvas"] = state

    # Buttons and pending changes above a fixed-height canvas: everything fits
    # in the dialog without scrolling (zoom with + / the scroll wheel).
    top = st.container()
    flow = streamlit_flow("model_canvas_flow", state["flow"], height=CANVAS_H, fit_view=True, allow_new_edges=True,
                          enable_edge_menu=True, hide_watermark=True)
    draft_sm = _paths(flow)
    # Right after a rebuild the component still returns its previous value;
    # only a newer one is something the user just did. state["flow"] stays
    # the one built here: the returned nodes have lost their parent links.
    if flow.timestamp > state.setdefault("seen", state["flow"].timestamp):
        state["seen"] = flow.timestamp
        new_cd, new_pos, redraw = _read_back(flow, state["cd"], state["pos"])
        state["pos"] = new_pos
        if redraw:
            if new_cd != state["cd"]:
                # A box that gained an item grows: lay the columns out again
                # (live, TMS grew over RS).
                new_pos = _layout(new_cd, draft_sm)
            state.update(cd=new_cd, pos=new_pos, flow=_build(new_cd, draft_sm, new_pos, state["results"], state["h"]))
            state["seen"] = state["flow"].timestamp
            st.rerun(scope="fragment")
    draft_cd = state["cd"]

    st.caption(tr("拖構面框＝移動｜題目拖進另一個構面＝改分構面｜從構面右側的點拉到另一個構面＝新增路徑｜"
                  "箭頭上按右鍵 → Delete Edge＝刪除路徑｜＋／滾輪＝放大",
                  "Drag a construct box to move it | drag an item into another box to reassign it | "
                  "drag from a box's right-hand dot to another box to add a path | "
                  "right-click an arrow → Delete Edge to remove it | + or scroll to zoom")
               + ((tr(f"｜β 來自{state['source']}（藍色實線＝顯著，灰色虛線＝不顯著）",
                      f" | β from {_SOURCE_EN.get(state['source'], state['source'])} (solid blue = significant, dashed grey = not significant)"))
                  if state.get("source") else ""))

    changes = _diff(cd, sm, draft_cd, draft_sm)
    applied = None
    with top:
        c1, c2, c3 = st.columns(3)
        reason = ""
        if changes and state.get("analysed"):
            reason = st.text_input(tr("修改理由（看過結果後必填：理論或文獻依據、題意、設定錯誤）",
                                      "Reason for the change (required after seeing results: theory or literature, item wording, a setup error)"),
                                   key="canvas_reason",
                                   placeholder=tr("例如：文獻指出 CP 也會直接影響 AU", "e.g. prior studies show CP also affects AU directly"))
        if c1.button(tr("✅ 套用這組模型", "✅ Apply this model"), type="primary", key="canvas_apply", disabled=not changes, width="stretch"):
            applied = post_json("/chat/model", {"construct_dict": draft_cd, "structural_model": draft_sm,
                                                **({"reason": reason} if reason else {})})
            if is_error(applied):
                show_error(applied)
                applied = None
        if c2.button(tr("↩️ 還原", "↩️ Undo changes"), key="canvas_reset", disabled=not changes, width="stretch"):
            st.session_state.pop("model_canvas", None)
            st.rerun(scope="fragment")
        png = _png(draft_cd, draft_sm)
        if png:
            c3.download_button(tr("下載路徑圖（PNG）", "Download path diagram (PNG)"), data=png, file_name="model_diagram.png", mime="image/png",
                               key="canvas_png", width="stretch")
        if changes:
            st.caption(tr("**尚未套用：** ", "**Not applied yet:** ") + ("; " if sep() == ", " else "；").join(changes)
                       + tr("（新增的路徑套用後才有 H 編號）", " (new paths get an H number once applied)"))
            if state.get("analysed"):
                st.caption(tr("⚠️ 你已經看過分析結果：套用後會在稽核紀錄與報告標記為「看過結果後修改（探索性）」，"
                              "原本宣告的研究假設仍要在論文中全部報告；刪除不顯著的路徑不會被套用。",
                              "⚠️ You have already seen the results: once applied, this is marked in the audit log and the report as "
                              "\"modified after seeing results (exploratory)\". All the hypotheses you declared must still be reported "
                              "in the paper, and removing non-significant paths is not applied."))
    return applied
