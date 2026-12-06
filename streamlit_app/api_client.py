# -*- coding: utf-8 -*-
"""
Thin HTTP client shared by every Streamlit page.

Every browser tab gets its own random x-session-id, so concurrent users of
this dashboard don't collide with each other's uploaded data -- this mirrors
the same session model the FastAPI backend already uses for API callers (see
app/main.py _resolve_user_id). The id is also kept in the URL (?sid=...), so
refreshing the page reconnects to the same analysis instead of starting over.

When APP_PASSWORD is set, every page asks for it first (require_login).
"""
import hashlib
import hmac
import os
import re
import uuid
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

from i18n import is_en, sep, tr

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("API_KEY", "")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "")
_SID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def parse_line_dict(text: str) -> Dict[str, List[str]]:
    """
    Parse "key: val1, val2" lines into {key: [val1, val2, ...]}.

    If the same key appears on more than one line (e.g. a dependent
    variable with a long list of antecedents split across lines for
    readability), the values are MERGED, not overwritten -- a plain
    `result[key] = items` here would silently drop every line but the
    last for that key, which is exactly the kind of bug that produces a
    structural model with fewer paths than the user actually typed.
    """
    result: Dict[str, List[str]] = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, vals = line.split(":", 1)
        key = key.strip()
        items = [v.strip() for v in vals.split(",") if v.strip()]
        if not items:
            continue
        existing = result.setdefault(key, [])
        for item in items:
            if item not in existing:
                existing.append(item)
    return result


_WORD_CHAR = re.compile(r"[0-9A-Za-z㐀-鿿]")
_OPEN_PUNCT = "（「『【〈《“‘([{"
_CLOSE_PUNCT = "）」』】〉》”’)]}"


def fix_cjk_bold(text: str) -> str:
    """Make **bold** survive next to full-width punctuation.

    CommonMark only treats ** as a closer when it's followed by whitespace or
    punctuation if it's preceded by punctuation -- so the very common LLM
    output「**區辨效度（HTMT）**提供」renders with literal asterisks, and the
    same happens to an opener like「的**（說明）**」. Pairs ** in order per line
    and adds one space only where a closer sits between closing punctuation
    and a word character, or an opener between a word character and opening
    punctuation. Everything else is left untouched.
    """
    out_lines = []
    for line in text.split("\n"):
        parts = line.split("**")
        if len(parts) < 3:
            out_lines.append(line)
            continue
        rebuilt = parts[0]
        for i, part in enumerate(parts[1:], start=1):
            before, after = rebuilt[-1:], part[:1]
            opener = i % 2 == 1
            if opener and _WORD_CHAR.match(before or " ") and after in _OPEN_PUNCT and after:
                rebuilt += " "
            rebuilt += "**"
            if not opener and before in _CLOSE_PUNCT and before and _WORD_CHAR.match(after or " "):
                rebuilt += " "
            rebuilt += part
        out_lines.append(rebuilt)
    return "\n".join(out_lines)


def session_id() -> str:
    if "session_id" not in st.session_state:
        sid = st.query_params.get("sid", "")
        st.session_state["session_id"] = sid if _SID_RE.match(sid) else str(uuid.uuid4())
    sid = st.session_state["session_id"]
    # Switching pages drops query params; put it back on every run so a
    # refresh on any page still finds the session.
    if st.query_params.get("sid") != sid:
        st.query_params["sid"] = sid
    return sid


def _login_token(sid: str) -> str:
    """Proof of login tied to this session, kept in the URL (?k=...) so a
    refresh doesn't ask for the password again. Changing APP_PASSWORD
    invalidates every token."""
    return hmac.new(APP_PASSWORD.encode("utf-8"), sid.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def require_login() -> None:
    """Call right after st.set_page_config on every page. Without
    APP_PASSWORD (local development) it only pins the session id."""
    sid = session_id()
    if not APP_PASSWORD:
        return
    token = _login_token(sid)
    if st.session_state.get("_logged_in") or hmac.compare_digest(st.query_params.get("k", ""), token):
        st.session_state["_logged_in"] = True
        if st.query_params.get("k") != token:
            st.query_params["k"] = token
        return
    st.title("📋 Survey Co-Pilot")
    st.caption("PLS-SEM 問卷診斷與優化系統")
    with st.form("login"):
        password = st.text_input("使用密碼", type="password")
        submitted = st.form_submit_button("進入系統", type="primary")
    if submitted:
        if hmac.compare_digest(password, APP_PASSWORD):
            st.session_state["_logged_in"] = True
            st.query_params["k"] = token
            st.rerun()
        st.error("密碼不正確。")
    st.stop()


def _headers(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {"x-session-id": session_id()}
    if API_KEY:
        headers["x-api-key"] = API_KEY
    if extra:
        headers.update(extra)
    return headers


def _handle(resp: requests.Response) -> Dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        data = {"detail": resp.text}
    if resp.status_code >= 400:
        data = {**data, "__error__": True, "__status__": resp.status_code}
    return data


def get(path: str, params: Optional[Dict[str, Any]] = None, timeout: int = 60) -> Dict[str, Any]:
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", headers=_headers(), params=params, timeout=timeout)
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    return _handle(resp)


def post_json(path: str, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    try:
        resp = requests.post(
            f"{BACKEND_URL}{path}", headers=_headers({"Content-Type": "application/json"}),
            json=payload, timeout=timeout,
        )
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    return _handle(resp)


def put_json(path: str, payload: Dict[str, Any], timeout: int = 30) -> Dict[str, Any]:
    try:
        resp = requests.put(
            f"{BACKEND_URL}{path}", headers=_headers({"Content-Type": "application/json"}),
            json=payload, timeout=timeout,
        )
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    return _handle(resp)


def post_file(path: str, filename: str, file_bytes: bytes, timeout: int = 60, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        resp = requests.post(
            f"{BACKEND_URL}{path}", headers=_headers(),
            files={"file": (filename, file_bytes)}, data=data, timeout=timeout,
        )
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    return _handle(resp)


def post_json_for_bytes(path: str, payload: Dict[str, Any], timeout: int = 60):
    """POST JSON, expect a binary response body (e.g. image/png). Returns raw bytes, or an error dict."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}{path}", headers=_headers({"Content-Type": "application/json"}),
            json=payload, timeout=timeout,
        )
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    if resp.status_code >= 400:
        try:
            data = resp.json()
        except ValueError:
            data = {"detail": resp.text}
        return {**data, "__error__": True, "__status__": resp.status_code}
    return resp.content


def is_error(data) -> bool:
    return isinstance(data, dict) and bool(data.get("__error__"))


def show_error(data: Dict[str, Any]) -> None:
    st.error(data.get("detail") or data.get("message") or tr("後端回傳錯誤，請檢查伺服器狀態。", "The back end returned an error; check the server."))


def show_diagram(construct_dict: Dict[str, List[str]], structural_model: Optional[Dict[str, List[str]]] = None, key: str = "diagram",
                 annotate: bool = False, version: int = 0) -> None:
    """Render the construct/structural diagram plus a PNG download button.

    Two performance fixes on top of the plain "call the API and draw
    whatever comes back" version:
    1. One backend call (include_png=True) instead of two -- /diagram used
       to be called separately from /diagram/image just to get PNG bytes
       for the download button.
    2. Result cached in st.session_state, keyed by the actual
       construct_dict/structural_model content. Streamlit reruns this whole
       page top-to-bottom on every chat message (st.chat_input has no way
       to scope a rerun to just the widget that changed), so without this
       cache the diagram was being fetched from the backend on every single
       chat turn even when the declared model hadn't changed since the last
       draw -- st.fragment does NOT fix this specific case, since chat_input
       lives outside any fragment and its submission still triggers a full
       app rerun that re-executes every fragment anyway.

    Shared by every page that shows one, so the download wiring and the
    cache both only exist in one place.
    """
    import hashlib
    import json as _json

    cache_key_src = _json.dumps(
        # annotate/version: the chat page's diagram also shows the latest
        # results, so a new analysis has to redraw it.
        {"c": construct_dict, "s": structural_model or None, "a": annotate, "v": version}, sort_keys=True, ensure_ascii=False,
    )
    cache_key = f"_diagram_cache_{hashlib.sha256(cache_key_src.encode('utf-8')).hexdigest()}"

    diagram = st.session_state.get(cache_key)
    if diagram is None:
        payload = {"construct_dict": construct_dict, "structural_model": structural_model or None, "include_png": True}
        if annotate:
            payload["annotate"] = True
        diagram = post_json("/diagram", payload)
        if is_error(diagram):
            show_error(diagram)
            return
        # Evict older cached diagrams first -- a session that tries many
        # different construct/structural combinations shouldn't accumulate
        # an unbounded number of PNG blobs in st.session_state.
        old_keys = [k for k in st.session_state if k.startswith("_diagram_cache_") and k != cache_key]
        for k in old_keys:
            del st.session_state[k]
        st.session_state[cache_key] = diagram

    st.graphviz_chart(diagram["dot"])

    if diagram.get("png_base64"):
        import base64
        png = base64.b64decode(diagram["png_base64"])
        st.download_button(tr("下載架構圖（PNG）", "Download the diagram (PNG)"), data=png, file_name="construct_diagram.png", mime="image/png", key=key)


def has_uploaded_data() -> bool:
    info = get("/session/info")
    return bool(info.get("has_data"))


# ─── Shared result renderers ──────────────────────────────────────────
# Used by both the step-by-step "優化模擬器" page and the conversational
# "對話助手" page so a Stage A/B result (whether triggered by a form button
# or by the AI calling rerun_optimization) always renders the same way --
# widgets, not a wall of raw JSON text.

def show_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        st.caption(tr("（沒有資料）", "(no data)"))
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


_STAGE_A_FAILED = ("⚠️ 無可救藥", "❌ 計算錯誤")


def render_optimize_stage_a(stage_a: Dict) -> None:
    log = stage_a.get("log", [])
    ok = sum(1 for e in log if e["action"] not in _STAGE_A_FAILED)
    removed = [e for e in log if e.get("removed_items")]
    if stage_a.get("passed"):
        st.success(f"**Stage A 題項關卡：通過**（{ok}/{len(log)} 個構面達標"
                   + (f"，{len(removed)} 個構面刪了題" if removed else "，沒有刪除任何題項") + "）")
    else:
        st.error(f"**Stage A 題項關卡：未通過**（{ok}/{len(log)} 個構面達標），所以沒有進行 Stage B 樣本搜尋")
    with st.expander("各構面明細"):
        show_table([{
            "構面": e["construct"],
            "結果": ("🔴 " if e["action"] in _STAGE_A_FAILED else "🟢 ") + e["action"],
            "刪除的題項": "、".join(e.get("removed_items") or []) or "—",
            "說明": e.get("detail", ""),
        } for e in log])


def _group_suggestions(suggestions: List[Dict]) -> Dict[str, List[str]]:
    """Paths whose suggestion text is the same apart from the path name
    share one entry -- the engine writes the same advice for every path that
    stays non-significant, which used to print the paragraph once per path."""
    groups: Dict[str, List[str]] = {}
    for item in suggestions:
        path, text = item.get("path", ""), item.get("suggestion", "")
        if text.startswith(path):
            text = text[len(path):].lstrip(" ：:")
        groups.setdefault(text, []).append(path)
    return groups


def render_optimize_stage_b(stage_b: List[Dict], data_quality: Optional[Dict] = None, suggestions: Optional[List[Dict]] = None) -> None:
    if not stage_b:
        return
    counts = {"already_significant": 0, "success": 0, "failed": 0}
    for entry in stage_b:
        counts[entry.get("status")] = counts.get(entry.get("status"), 0) + 1
    st.markdown("**Stage B 樣本排除搜尋**（只針對原本不顯著的路徑，逐條進行）")
    c1, c2, c3 = st.columns(3)
    c1.metric("原本就顯著", counts["already_significant"])
    c2.metric("刪除樣本後顯著", counts["success"])
    c3.metric("仍不顯著", counts["failed"])

    labels = {"already_significant": "🟢 原本就顯著（未搜尋）", "success": "✨ 刪除樣本後顯著", "failed": "🔴 上限內仍不顯著"}
    show_table([{
        "路徑": e.get("path"),
        "結果": labels.get(e.get("status"), e.get("status")),
        "刪除樣本數": e.get("drop_count") if e.get("status") == "success" else "—",
        "搜尋後 β": e.get("final_beta") if e.get("status") == "success" else "—",
        "搜尋後 p": e.get("final_p") if e.get("status") == "success" else "—",
    } for e in stage_b])
    if data_quality:
        st.caption(f"可以刪除的樣本只限 L1 標記的 {data_quality['flagged_count']} / {data_quality['total_respondents']} 筆，"
                   "而且必須同時是該路徑 Cook's Distance 高的樣本。")

    for e in stage_b:
        if e.get("status") == "success" and e.get("dropped_indices"):
            cooks = e.get("dropped_cooks_d") or {}
            with st.expander(f"{e['path']}：刪除了哪些樣本"):
                show_table([{
                    "原始檔案列號": int(i) + 2 if str(i).isdigit() else "—",
                    "Cook's D": cooks.get(i, cooks.get(str(i), "—")),
                } for i in e["dropped_indices"]])

    if suggestions:
        with st.container(border=True):
            st.markdown("**🧭 後續可以考慮的方向**（需要你自己判斷，系統不會自動執行）")
            for text, paths in _group_suggestions(suggestions).items():
                head, _, options = text.partition("可考慮：")
                st.markdown(f"**{'、'.join(paths)}**：{head.strip()}")
                items = [o.strip(" 。") for o in re.split(r"\(\d+\)", options) if o.strip(" 。")]
                if items:
                    st.markdown("\n".join(f"- {o}" for o in items))


def render_optimize_result(result: Dict, show_raw: bool = True) -> None:
    """Render a full optimize_unified()-shaped result (stage_a/stage_b/...)."""
    st.caption("🔍 探索性分析：在看過資料後，透過刪題或刪除少量樣本搜尋顯著性。結果不能作為研究假設成立的證據。")
    render_optimize_stage_a(result.get("stage_a", {}))
    if result.get("stage_b"):
        render_optimize_stage_b(result["stage_b"], result.get("data_quality"), result.get("construct_review_suggestions"))
    if show_raw:
        with st.expander("原始 JSON（除錯用）"):
            st.json(result)


def render_measurement(measurement: Dict, compact: bool = False) -> None:
    """Render a run_full_pipeline()/analyze-measurement-shaped L2 result.
    compact (the chat page): figures stay visible, the table is collapsed."""
    if measurement.get("error"):
        st.error(tr("測量模型（L2）：❌ ", "Measurement model (L2): ❌ ") + str(measurement['error']))
        return
    if measurement.get("skipped"):
        st.info(tr("測量模型（L2）：", "Measurement model (L2): ") + str(measurement.get('reason')))
        _render_reverse_flags(measurement)
        return
    r_engine = measurement.get("engine") == "R/seminr"
    summary = measurement.get("summary", {})
    cols = st.columns(3)
    cols[0].metric(tr("構面數", "Constructs"), summary.get("latent_constructs"))
    cols[1].metric(tr("AVE 過關", "AVE passed"), f"{summary.get('ave_passed')}/{summary.get('latent_constructs')}")
    cols[2].metric(tr("α 過關", "α passed"), f"{summary.get('alpha_passed')}/{summary.get('latent_constructs')}")

    rows = []
    for construct, rel in measurement.get("reliability", {}).items():
        conv = measurement.get("convergent_validity", {}).get(construct, {})
        rows.append({
            "構面": construct, "α": rel.get("alpha"), "ρA": rel.get("rho_a"), "α 狀態": rel.get("status", "—"),
            "AVE": conv.get("AVE"), "AVE 狀態": conv.get("AVE_status", "—"),
            "CR": conv.get("CR"), "CR 狀態": conv.get("CR_status", "—"),
        })
    if not compact:
        show_table(rows)
        if measurement.get("low_loading_flags"):
            st.warning("低 loading 題項（<0.7）：" + "；".join(f"{f['construct']}: {', '.join(f['items'])}" for f in measurement["low_loading_flags"]))
        return
    title = (tr("各構面信效度（R/seminr：α／ρA／CR／AVE）", "Reliability and validity (R/seminr: α / ρA / CR / AVE)") if r_engine
             else tr("各構面信效度（α／AVE／CR）", "Reliability and validity (α / AVE / CR)"))
    with st.expander(title, expanded=r_engine):
        show_table([{tr("構面", "Construct"): r["構面"], "α": r["α"], **({"ρA": r["ρA"]} if r_engine else {}), "CR": r["CR"], "AVE": r["AVE"],
                     tr("判定", "Verdict"): tr("✅ 全部達標", "✅ All met") if all("通過" in str(r[k]) for k in ("α 狀態", "AVE 狀態", "CR 狀態"))
                     else tr("⚠️ 有未達標", "⚠️ Some below cutoff")}
                    for r in rows])
    flags = measurement.get("low_loading_flags") or []
    if flags:
        loads = measurement.get("convergent_validity") or {}
        items = [f"{it.split(' - ', 1)[-1]}（{(loads.get(f['construct'], {}).get('loadings') or {}).get(it)}）" if r_engine
                 else it.split(" - ", 1)[-1] for f in flags for it in f["items"]]
        st.caption((tr(f"⚠️ {len(items)} 題外部負荷量 < 0.70：", f"⚠️ {len(items)} items with outer loadings < 0.70: ") if r_engine else
                    tr(f"⚠️ {len(items)} 題負荷量 < 0.70（快速版近似值，通常比 PLS 低，建議用 R 完整版確認）：",
                       f"⚠️ {len(items)} items with loadings < 0.70 (quick approximation; confirm with the full R analysis): ")) + "; ".join(items))
    if measurement.get("htmt_at_or_above_0_85"):
        st.caption(tr("⚠️ HTMT ≥ 0.85（區辨效度需注意）：", "⚠️ HTMT ≥ 0.85 (discriminant validity at risk): ") + sep().join(measurement["htmt_at_or_above_0_85"]))
    if measurement.get("formative_note") and not is_en():
        st.caption(f"ℹ️ {measurement['formative_note']}")
    _render_reverse_flags(measurement)


def _render_reverse_flags(measurement: Dict) -> None:
    # Only the chat assistant's run_full_pipeline result carries this.
    reverse = measurement.get("reverse_item_flags") or []
    if reverse:
        st.warning(tr("🔁 可能是反向題（和同構面其他題方向相反，請對照問卷原題確認）：",
                      "🔁 Possibly reverse-worded items (opposite direction to the rest of their construct; check the questionnaire): ")
                   + sep().join(f"{f['item'].split(' - ', 1)[-1]} ({f['construct']})" for f in reverse))


def render_structural(structural: Optional[Dict], compact: bool = False) -> None:
    """Render a run_full_pipeline()-shaped L3 result (or its skip/block/error states).
    compact (the chat page): summary figures, tables collapsed."""
    if not structural:
        return
    if structural.get("skipped"):
        st.info(tr(f"結構模型（L3）：跳過（{structural.get('reason')}）", "Structural model (L3): skipped (the reply explains why)"))
        return
    if structural.get("blocked_by_l2_gate"):
        st.error(tr("結構模型（L3）：🔴 被 L2 關卡擋下，未達標構面：", "Structural model (L3): 🔴 held back by the L2 gate; constructs below cutoff: ")
                 + ', '.join(structural.get('blocked_constructs', [])))
        st.caption(tr("可以先處理這些構面（檢視題項或移除構面），或在對話中說明理由後繼續看結構結果（會標記為探索性）。",
                      "Fix these constructs first (review items or remove the construct), or give your reason in the chat to see the "
                      "structural results anyway (marked exploratory)."))
        return
    if structural.get("l2_override"):
        override = structural["l2_override"]
        st.warning(tr(f"⚠️ {'、'.join(override.get('constructs') or [])} 未通過信效度，依你的理由（{override.get('reason')}）繼續分析；這次的結構結果屬探索性。",
                      f"⚠️ {', '.join(override.get('constructs') or [])} did not pass reliability/validity; analysed anyway on your reason "
                      f"({override.get('reason')}). These structural results are exploratory."))
    if structural.get("error"):
        st.error(tr("結構模型（L3）：❌ 分析失敗：", "Structural model (L3): ❌ failed: ") + str(structural['error']))
        return

    rows = [
        {
            tr("路徑", "Path"): r.get("path"), "β": r.get("beta"), "t": r.get("t_stat"), "p": r.get("p_value"),
            tr("顯著性", "Significance"): _sig(r.get("significant")),
        }
        for r in structural.get("bootstrapping", [])
    ]
    if compact:
        paths = structural.get("bootstrapping", [])
        sig = [r for r in paths if r.get("significant")]
        neg = [r for r in sig if (r.get("beta") or 0) < 0]
        high_vif = [r for r in structural.get("vif", []) if (r.get("VIF") or 0) > 3.3]
        cols = st.columns(4)
        cols[0].metric(tr("顯著路徑", "Significant paths"), f"{len(sig)}/{len(paths)}")
        cols[1].metric(tr("顯著但為負向", "Significant but negative"), len(neg))
        cols[2].metric("VIF > 3.3", len(high_vif))
        r2 = structural.get("r_squared", [])
        cols[3].metric("R²", "、".join(f"{r.get('R2'):.2f}" for r in r2 if r.get("R2") is not None) or "—",
                       help="、".join(f"{r.get('dependent')}：{r.get('R2')}" for r in r2))
        if structural.get("engine") == "R/seminr":
            with st.expander(tr(f"路徑係數（R/seminr，bootstrap {structural.get('bootstrap')} 次）",
                                f"Path coefficients (R/seminr, {structural.get('bootstrap')} bootstrap samples)"), expanded=True):
                show_table([{**row, "95% CI": f"[{r.get('ci_2_5')}, {r.get('ci_97_5')}]"}
                            for row, r in zip(rows, structural.get("bootstrapping", []))])
        else:
            with st.expander(tr("路徑係數（快速版，論文數字以 R 完整版為準）", "Path coefficients (quick version; report the full R results)")):
                show_table(rows)
    else:
        show_table(rows)

    if structural.get("vif"):
        with st.expander(tr("VIF（共線性）／R²（解釋力）", "VIF (collinearity) / R² (explained variance)")):
            show_table([
                {tr("依變數", "Dependent"): r.get("dependent"), tr("自變數", "Predictor"): r.get("variable"), "VIF": r.get("VIF"),
                 tr("狀態", "Status"): _status(r.get("status"))}
                for r in structural.get("vif", [])
            ])
            show_table([{tr("依變數", "Dependent"): r.get("dependent"), "R²": r.get("R2"), tr("解釋力等級", "Level"): _status(r.get("level"))}
                        for r in structural.get("r_squared", [])])


def _sig(significant) -> str:
    return tr("🟢 顯著", "🟢 significant") if significant else tr("🔴 不顯著", "🔴 not significant")


_STATUS_EN = {"通過": "pass", "未達標": "below cutoff", "題數不足": "too few items", "錯誤": "error",
              "高": "high", "中": "moderate", "低": "low", "弱": "weak", "實質": "substantial", "共線性": "collinearity"}


def _status(value) -> str:
    """Back-end verdict labels (「🟢 通過」) in English when the page is."""
    if not is_en() or not isinstance(value, str):
        return value
    out = value
    for zh, en in _STATUS_EN.items():
        out = out.replace(zh, en)
    return out


def render_module_result(name: str, result: Dict) -> None:
    """Results of the analysis modules (app/analysis_modules): the report
    sentences the code wrote from the numbers, the main table, and the
    warnings. Same card for every module."""
    with st.container(border=True):
        engine = {"check_reliability": "R / psych", "run_efa": "R / psych", "run_cfa": "R / lavaan"}.get(name, "R")
        st.caption(tr(f"📐 計算：{engine}　報告句子由程式依數字產生", f"📐 Computed in {engine}; report sentences are written by code from the numbers"))
        sentences = (result.get("report") or {}).get("en" if is_en() else "zh") or []
        if sentences:
            st.markdown("\n".join(f"- {x}" for x in sentences))
        table = _module_table(name, result)
        if table:
            with st.expander(tr("詳細數字", "Detailed numbers")):
                show_table(table)
        for w in (result.get("warnings") or []) + (result.get("flags") or []):
            if is_en():
                st.warning("⚠️ " + w if w.isascii() else "⚠️ A warning applies to this result; the reply below explains it.")
            else:
                st.warning("⚠️ " + w)
        notes = [result.get(k) for k in ("method_switch_note", "same_sample_note", "mi_note", "alpha_if_deleted_note",
                                         "multiplicity_note", "causality_note") if result.get(k)]
        if notes and not is_en():
            st.caption("ℹ️ " + "　".join(notes))


def _module_table(name: str, r: Dict) -> List[Dict[str, Any]]:
    if name == "check_reliability":
        return [{tr("構面", "Construct"): c, tr("題數", "Items"): len(v["items"]), "n": v["n"], "α": v["alpha"],
                 "95% CI": f"[{v['alpha_ci95'][0]}, {v['alpha_ci95'][1]}]", "ω": v.get("omega")} for c, v in r.get("reliability", {}).items()]
    if name == "run_efa":
        return [{tr("題目", "Item"): x["item"], tr("因素", "Factor"): x["factor"], tr("負荷量", "Loading"): x["loading"],
                 tr("共同性", "Communality"): x.get("communality")} for x in r.get("item_loadings", [])]
    if name == "compare_groups":
        return [{tr("組別", "Group"): g["group"], "n": g["n"], "M": g["mean"], "SD": g["sd"]} for g in r.get("groups", [])]
    if name == "test_association":
        return [{"": row, **cells} for row, cells in (r.get("observed") or {}).items()]
    if name == "run_correlation":
        return [{tr("變數 A", "Variable A"): p["a"], tr("變數 B", "Variable B"): p["b"], "n": p["n"], "r": p["r"],
                 "95% CI": f"[{p['ci95'][0]}, {p['ci95'][1]}]", "p": round(p["p"], 4), "p (Holm)": round(p["p_holm"], 4)} for p in r.get("pairs", [])]
    if name == "run_regression":
        return [{tr("變數", "Term"): c["term"], "B": c["B"], "SE": c["SE"], "β": c["beta"], "t": c["t"], "p": round(c["p"], 4),
                 "95% CI": f"[{c['ci95'][0]}, {c['ci95'][1]}]", "VIF": c.get("vif")} for c in r.get("coefficients", [])]
    if name == "run_cfa":
        return [{tr("構面", "Construct"): l["construct"], tr("題目", "Item"): l["item"], tr("標準化負荷量", "Std. loading"): l["std_loading"],
                 "p": l.get("p")} for l in r.get("loadings", [])]
    return []


def render_r_after_stage_a(after: Optional[Dict]) -> None:
    """The 對話助手's optimization: Stage A's pruned model re-run in R."""
    if not after:
        return
    if after.get("error"):
        st.warning(f"刪題後的 R 重算沒有成功：{after['error']}")
        return
    with st.expander("Stage A 刪題後（R/seminr 重算）", expanded=True):
        show_table([{"構面": c, "α": v.get("alpha"), "ρA": v.get("rho_a"), "CR": v.get("cr"), "AVE": v.get("ave")}
                    for c, v in (after.get("reliability") or {}).items()])
        show_table([{tr("路徑", "Path"): p, "β": v.get("beta"), "p": v.get("p_value"), tr("顯著性", "Significance"): _sig(v.get("significant"))}
                    for p, v in (after.get("paths") or {}).items()])


def _show_effect_errors(effects: Dict) -> None:
    """A failed mediation/moderation request used to render only as an empty
    table ("（沒有資料）") with no reason given."""
    for path, v in effects.items():
        if isinstance(v, dict) and v.get("error"):
            st.warning(tr(f"{path}：計算失敗（{v['error']}）", f"{path}: computation failed"))


def render_seminr_validation(result: Dict) -> None:
    """Render a run_seminr_validation()-shaped result: HTMT + f-squared +
    Q2predict always present, mediation/moderation/weights/vif_items/
    higher_order_constructs only when requested/relevant (phases 2-6, 8)."""
    for note in (result.get("model_notes") or []) if not is_en() else []:
        st.info(f"ℹ️ {note}")
    if result.get("htmt_note") and not is_en():
        st.caption(result["htmt_note"])
    rel = result.get("reliability") or {}
    if rel:
        # The chat assistant's R result: the measurement table a thesis reports.
        with st.expander(tr("信效度（R/seminr 完整版：α／ρA／CR／AVE）", "Reliability and validity (full R/seminr: α / ρA / CR / AVE)"), expanded=True):
            def _ok(v, cut):
                return v is not None and v >= cut
            show_table([{
                tr("構面", "Construct"): c, "α": v.get("alpha"), "ρA": v.get("rho_a"), "CR": v.get("cr"), "AVE": v.get("ave"),
                tr("判定", "Verdict"): tr("✅ 全部達標", "✅ All met") if all((_ok(v.get("alpha"), .7), _ok(v.get("rho_a"), .7), _ok(v.get("cr"), .7), _ok(v.get("ave"), .5)))
                        else tr("⚠️ 有未達標", "⚠️ Some below cutoff"),
            } for c, v in rel.items()])
            st.caption(tr("判準：α、ρA、CR ≥ 0.70，AVE ≥ 0.50。二階構面的數值描述的是一階構面之間的關係。",
                          "Cutoffs: α, ρA, CR ≥ 0.70; AVE ≥ 0.50. For higher-order constructs the values describe the first-order dimensions."))
    matrix = result.get("htmt_matrix") or {}
    if matrix:
        with st.expander(tr("HTMT（區辨效度，完整矩陣）", "HTMT (discriminant validity, full matrix)")):
            names = list(dict.fromkeys([a for a in matrix] + [b for cols in matrix.values() for b in cols]))
            def _cell(a, b):
                v = (matrix.get(a) or {}).get(b, (matrix.get(b) or {}).get(a))
                return "" if v is None else (f"⚠️ {v:.3f}" if v >= 0.85 else f"{v:.3f}")
            show_table([{tr("構面", "Construct"): a, **{b: (_cell(a, b) if i > j else "") for j, b in enumerate(names) if j < len(names) - 1}}
                        for i, a in enumerate(names) if i > 0])
            st.caption(tr("下三角矩陣；⚠️ 表示 ≥ 0.85（嚴格門檻），≥ 0.90 為寬鬆門檻。",
                          "Lower triangle; ⚠️ marks ≥ 0.85 (strict cutoff); 0.90 is the lenient cutoff."))
    if result.get("paths"):
        with st.expander(tr("路徑係數（R/seminr 完整版，論文數字以此為準）", "Path coefficients (full R/seminr; report these)"), expanded=True):
            show_table([
                {tr("路徑", "Path"): path, "β": v.get("beta"), "t": v.get("t_stat"), "p": v.get("p_value"),
                 "95% CI": f"[{v.get('ci_2_5')}, {v.get('ci_97_5')}]",
                 tr("顯著性", "Significance"): _sig(v.get("significant"))}
                for path, v in result["paths"].items()
            ])
            st.caption(tr("PLS 演算法＋bootstrap 計算，數字會跟快速診斷（Python 近似版）略有不同。",
                          "PLS algorithm with bootstrapping; numbers differ slightly from the quick diagnosis."))
    if result.get("htmt"):
        with st.expander(tr("HTMT（區辨效度）", "HTMT (discriminant validity)"), expanded=True):
            rows = [
                {tr("構面 A", "Construct A"): a, tr("構面 B", "Construct B"): b, "HTMT": v}
                for a, cols in result["htmt"].items() for b, v in cols.items()
            ]
            show_table(rows)
            st.caption(tr("嚴格門檻 0.85／寬鬆門檻 0.90，超過代表兩個構面區辨效度不足。",
                          "Strict cutoff 0.85, lenient 0.90; above it the two constructs are not clearly distinct."))
    if result.get("htmt_flagged"):
        with st.expander(tr("HTMT（僅列出超過門檻的配對）", "HTMT (pairs above the cutoff)"), expanded=True):
            show_table([{tr("配對", "Pair"): " / ".join(f["pair"]), "HTMT": f["htmt"]} for f in result["htmt_flagged"]])
            if not is_en():
                st.caption(result.get("note", ""))

    fl = result.get("fornell_larcker") or {}
    if fl.get("matrix"):
        with st.expander(tr("Fornell-Larcker 準則（補充判準）", "Fornell-Larcker criterion (supplementary)")):
            cons = fl["constructs"]
            show_table([{tr("構面", "Construct"): a, **{b: fl["matrix"][a].get(b) for b in cons}} for a in cons])
            st.caption(tr("對角線為 √AVE，須大於同列、同欄的相關係數。"
                          + ("全部構面都通過。" if not fl.get("violations") else
                             "未通過：" + "、".join(f"{a}／{b}（r = {r}）" for a, b, r in fl["violations"]) + "。")
                          + "區別效度以 HTMT 為主，這是較舊、較寬鬆的補充判準。",
                          "The diagonal is √AVE and must exceed the correlations in its row and column. "
                          + ("All constructs pass. " if not fl.get("violations") else
                             "Not met: " + ", ".join(f"{a}/{b} (r = {r})" for a, b, r in fl["violations"]) + ". ")
                          + "HTMT is the main criterion; this older, more lenient one is supplementary."))

    if result.get("f_squared"):
        with st.expander(tr("f²（效果量）", "f² (effect size)")):
            rows = [
                {tr("前因構面", "Predictor"): a, tr("依變數構面", "Outcome"): b, "f²": v}
                for a, cols in result["f_squared"].items() for b, v in cols.items()
            ]
            show_table(rows)
            st.caption(tr("Cohen 門檻：0.02 小、0.15 中、0.35 大；低於 0.02 視為沒有效果。",
                          "Cohen's cutoffs: 0.02 small, 0.15 medium, 0.35 large; below 0.02 means no effect."))

    if result.get("predictive"):
        with st.expander(tr("Q²predict（樣本外預測力）", "Q²predict (out-of-sample prediction)")):
            summary = result.get("predictive_summary")  # only on the 對話助手's results
            show_table([
                {tr("題項", "Item"): k, "Q²predict": v.get("q2predict"), tr("贏過線性基準", "Beats LM benchmark"): "✅" if v.get("beats_lm_benchmark") else "—",
                 **({tr("比較指標", "Metric"): v.get("metric", "RMSE")} if summary else {})}
                for k, v in result["predictive"].items()
            ])
            if summary and not is_en():
                st.caption("；".join(
                    f"{c}{'（主要依變數）' if d.get('key_target') else ''}：預測力{d['level']}（{d['beats']} / {d['n']} 題 PLS 誤差較小）"
                    for c, d in summary.items())
                    + "。依 Shmueli et al.（2019）PLSpredict：10 折交叉驗證重複 10 次。")

    if result.get("mediation"):
        st.markdown(tr("**中介（間接效果）分析**", "**Mediation (indirect effects)**"))
        _show_effect_errors(result["mediation"])
        show_table([
            {tr("路徑", "Path"): path, tr("間接效果", "Indirect effect"): v.get("beta"), "p": v.get("p_value"),
             tr("顯著性", "Significance"): _sig(v.get("significant"))}
            for path, v in result["mediation"].items() if not v.get("error")
        ])

    if result.get("moderation"):
        st.markdown(tr("**調節（交互作用）分析**", "**Moderation (interaction effects)**"))
        _show_effect_errors(result["moderation"])
        show_table([
            {tr("路徑", "Path"): path, "β": v.get("beta"), "p": v.get("p_value"),
             tr("顯著性", "Significance"): _sig(v.get("significant"))}
            for path, v in result["moderation"].items() if not v.get("error")
        ])

    if result.get("weights"):
        st.markdown(tr("**形成性構面：外部權重顯著性**", "**Formative constructs: outer weight significance**"))
        st.caption(tr("形成性構面請看這裡（權重顯著性 + 題項 VIF），不要用 AVE/α 判斷。",
                      "Judge formative constructs here (weight significance and item VIF), not by AVE/α."))
        show_table([
            {tr("題項 → 構面", "Item → construct"): k, tr("權重", "Weight"): v.get("weight"), "p": v.get("p_value"),
             tr("顯著性", "Significance"): _sig(v.get("significant"))}
            for k, v in result["weights"].items()
        ])

    if result.get("vif_items"):
        with st.expander(tr("題項 VIF（共線性，形成性構面適用）", "Item VIF (collinearity, formative constructs)")):
            rows = [{tr("構面", "Construct"): c, tr("題項", "Item"): item, "VIF": v} for c, items in result["vif_items"].items() for item, v in items.items()]
            show_table(rows)
            st.caption(tr("VIF > 3.3 要留意共線性問題。", "VIF > 3.3 signals collinearity."))

    if result.get("higher_order_constructs"):
        st.markdown(tr("**二階／高階構面**", "**Higher-order constructs**"))
        for name, info in result["higher_order_constructs"].items():
            kind = tr("形成性", "formative") if info.get("formative") else tr("反映性", "reflective")
            st.caption(tr(f"🔷 {name}（{kind}）由一階構面組成：", f"🔷 {name} ({kind}) is made of: ") + ', '.join(info.get('dimensions', [])))


def render_ipma(result: Dict) -> None:
    """Render a run_ipma()-shaped result: importance/performance per antecedent construct."""
    ipma_map = result.get("map", {})
    if not ipma_map:
        st.caption(tr("（沒有可用的 IPMA 結果）", "(no IPMA result)"))
        return
    st.caption(tr(f"目標構面：{result.get('target_construct')} — 重要性=總效果，表現=題項分數用本資料觀察到的範圍換算成 0-100",
                  f"Target construct: {result.get('target_construct')}. Importance = total effect; performance = item scores rescaled to 0-100 over the observed range"))
    show_table([
        {tr("前因構面", "Predictor"): c, tr("重要性（總效果）", "Importance (total effect)"): v.get("importance"),
         tr("表現（0-100）", "Performance (0-100)"): v.get("performance")}
        for c, v in ipma_map.items()
    ])
    st.caption(tr("優先改善對象是「重要性高、表現低」的構面。", "Improve first the constructs with high importance and low performance."))


def render_reference_search(result: Dict) -> None:
    """Render a search_reference_documents()-shaped result: quoted excerpts, or an honest no-match note."""
    matches = result.get("matches", [])
    if not matches:
        st.caption(result.get("note", "沒有找到相關文獻段落。"))
        return
    for m in matches:
        with st.container(border=True):
            note = f"　（{m['user_note']}）" if m.get("user_note") else ""
            st.caption(f"📄 {m.get('filename')}{note}")
            st.write(f"「...{m.get('excerpt')}...」")


_CITATION = re.compile(r"\[(R\d+(?:\s*[,，、]\s*R\d+)*)\]")
_SUPERSCRIPT = str.maketrans("0123456789,", "⁰¹²³⁴⁵⁶⁷⁸⁹˒")


def _source_label(match: Dict) -> str:
    """「投稿0729.pdf・第 8 頁」 -- the page is the PDF's physical page, and
    only exists for PDFs uploaded after page tracking was added."""
    page = match.get("page")
    return (tr(f"{match.get('filename')}・第 {page} 頁", f"{match.get('filename')}, p. {page}") if page else str(match.get("filename")))


def collect_reference_matches(turns: List[Dict]) -> Dict[str, Dict]:
    """ref_id -> passage, over every search_reference_documents result in the
    conversation, so a reply can cite a passage found in an earlier turn."""
    refs: Dict[str, Dict] = {}
    for turn in turns:
        for tc in turn.get("tool_calls") or []:
            result = tc.get("result")
            if tc.get("name") == "search_reference_documents" and isinstance(result, dict):
                for m in result.get("matches") or []:
                    if m.get("ref_id"):
                        refs[m["ref_id"]] = m
    return refs


def render_reply_with_citations(content: str, tool_calls: Optional[List[Dict]] = None,
                                all_refs: Optional[Dict[str, Dict]] = None) -> None:
    """Render an assistant reply with literature citations as footnotes.

    The model marks what it drew from a passage with [R3] (the ref_id the
    search tool returned). Each marker becomes a blue superscript number and
    the cited passages are listed right under the reply, numbered in order of
    first mention, each expandable to the full excerpt. Passages this turn's
    searches found but the reply didn't cite go into one collapsed section --
    previously all of them were dumped as full boxes at the bottom, with no
    way to tell which sentence relied on which passage.
    """
    refs = dict(all_refs or {})
    this_turn = collect_reference_matches([{"tool_calls": tool_calls or []}])
    refs.update(this_turn)
    order: List[str] = []

    def to_footnote(match: "re.Match") -> str:
        numbers = []
        for rid in re.split(r"\s*[,，、]\s*", match.group(1)):
            if rid not in refs:
                continue
            if rid not in order:
                order.append(rid)
            numbers.append(str(order.index(rid) + 1))
        return f":blue[{','.join(numbers).translate(_SUPERSCRIPT)}]" if numbers else ""

    # [R2][R1] -> one superscript group "²˒¹" rather than two adjacent ones
    text = _CITATION.sub(to_footnote, content or "").replace("]:blue[", "˒")
    if text:
        st.markdown(fix_cjk_bold(text))

    if order:
        st.caption(tr("📚 引用文獻", "📚 Sources"))
        for i, rid in enumerate(order, start=1):
            m = refs[rid]
            excerpt = m.get("excerpt", "")
            preview = excerpt[:60] + ("…" if len(excerpt) > 60 else "")
            with st.expander(f"[{i}] {_source_label(m)}：{preview}"):
                st.write(f"「…{excerpt}…」")
                if m.get("user_note"):
                    st.caption(tr("備註：", "Note: ") + m['user_note'])

    uncited = [m for rid, m in this_turn.items() if rid not in order]
    if uncited:
        with st.expander(tr(f"其他搜尋到、但沒有被引用的文獻段落（{len(uncited)} 段）", f"Other passages found but not cited ({len(uncited)})")):
            for m in uncited:
                st.caption(f"📄 {_source_label(m)}")
                st.write(f"「…{m.get('excerpt', '')}…」")


def render_data_quality_caption(data_quality: Optional[Dict]) -> None:
    if not data_quality or data_quality.get("error"):
        return
    st.caption(f"資料品質（L1）：{data_quality.get('flagged_count', 0)} / {data_quality.get('total_respondents', 0)} 份樣本被標記需複查")


def upload_reference_document(filename: str, file_bytes: bytes, user_note: str = "") -> Dict[str, Any]:
    """Upload literature (PDF or plain text) the questionnaire was designed
    against, tied to the current session's declaration -- see
    POST /reference-documents in app/main.py."""
    return post_file("/reference-documents", filename, file_bytes, data={"user_note": user_note})


def list_reference_documents() -> Dict[str, Any]:
    return get("/reference-documents")


def get_bytes(path: str, timeout: int = 300):
    """GET a binary download (report / workbook). Returns bytes, or an error dict."""
    try:
        resp = requests.get(f"{BACKEND_URL}{path}", headers=_headers(), timeout=timeout)
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    if resp.status_code >= 400:
        return _handle(resp)
    return resp.content


def delete_reference_document(document_id: int) -> Dict[str, Any]:
    try:
        resp = requests.delete(f"{BACKEND_URL}/reference-documents/{document_id}", headers=_headers(), timeout=30)
    except requests.RequestException as e:
        return {"__error__": True, "detail": tr("連不到後端服務：", "Cannot reach the back end: ") + str(e)}
    return _handle(resp)


def render_sample_description(result: Dict) -> None:
    """describe_sample: sample profile (counts / %) and item descriptives."""
    profile = result.get("sample_profile") or {}
    if profile:
        st.markdown(tr(f"**樣本基本資料**（N = {result.get('n')}）", f"**Sample profile** (N = {result.get('n')})"))
        rows = []
        for col, cats in profile.items():
            for i, c in enumerate(cats):
                if c["value"] == "mean_sd":
                    rows.append({tr("變項", "Variable"): col, tr("類別", "Category"): tr("平均數 ± 標準差", "Mean ± SD"),
                                 tr("人數", "n"): c["n"], tr("百分比", "%"): c["label"]})
                    continue
                rows.append({tr("變項", "Variable"): col if i == 0 else "", tr("類別", "Category"): c["label"] or tr(f"代碼 {c['value']}", f"code {c['value']}"),
                             tr("人數", "n"): c["n"], tr("百分比", "%"): f"{c['pct']:.1f}%"})
        show_table(rows)
    if result.get("label_mismatch") and not is_en():
        st.warning("⚠️ " + result["label_mismatch"].replace("，請跟使用者確認", "，請確認"))
    if result.get("unlabeled_note"):
        st.caption(tr("ℹ️ 類別只有數字代碼時，直接告訴我代碼的意思（例如「性別 1=男 2=女」），表格和成果報告就會顯示名稱。",
                      "ℹ️ If categories are only numeric codes, tell me what they mean (for example \"gender 1=male 2=female\") and the tables and reports will show the names."))
    items = result.get("item_descriptives") or []
    if items:
        with st.expander(tr(f"題項描述統計（{len(items)} 題）", f"Item descriptives ({len(items)} items)")):
            show_table([{tr("構面", "Construct"): r["construct"], tr("題目", "Item"): r["item"].split(" - ", 1)[-1], tr("平均數", "Mean"): round(r["mean"], 2),
                         tr("標準差", "SD"): round(r["sd"], 2), tr("偏態", "Skewness"): round(r["skewness"], 2), tr("峰度", "Kurtosis"): round(r["kurtosis"], 2),
                         tr("非常態", "Non-normal"): "⚠️" if r["non_normal"] else ""} for r in items])
            st.caption(tr("偏態絕對值 > 2 或峰度絕對值 > 7 視為明顯非常態；PLS-SEM 不要求常態分配，僅供描述。",
                          "|Skewness| > 2 or |kurtosis| > 7 is clearly non-normal; PLS-SEM does not assume normality, so this is descriptive only."))


def render_common_method_bias(result: Dict) -> None:
    c1, c2 = st.columns(2)
    c1.metric(tr("Harman 第一因子解釋變異", "Harman's first factor variance"), f"{result.get('harman_first_factor_pct')}%",
              tr("通過（< 50%）", "pass (< 50%)") if result.get("harman_ok") else tr("未通過（≥ 50%）", "fail (≥ 50%)"),
              delta_color="normal" if result.get("harman_ok") else "inverse")
    vifs = result.get("full_collinearity_vif") or {}
    over = [c for c, v in vifs.items() if v >= 3.3]
    c2.metric(tr("完全共線性 VIF 最大值", "Highest full-collinearity VIF"), f"{max(vifs.values()):.2f}" if vifs else "—",
              tr("通過（全部 < 3.3）", "pass (all < 3.3)") if not over else tr(f"{len(over)} 個構面 ≥ 3.3", f"{len(over)} constructs ≥ 3.3"),
              delta_color="normal" if not over else "inverse")
    if vifs:
        with st.expander(tr("各構面的完全共線性 VIF", "Full-collinearity VIF per construct")):
            show_table([{tr("構面", "Construct"): c, "VIF": v, tr("結果", "Result"): tr("通過", "pass") if v < 3.3 else "⚠️ ≥ 3.3"} for c, v in vifs.items()])
    if not is_en():
        st.caption(result.get("scores_note", ""))


_DQ_SIGNAL_NAMES_ZH = {"mahalanobis": "多變量離群", "straight_lining": "直線作答", "fast_response": "作答過快",
                       "low_irv": "作答變異過低", "long_string": "連續相同答案", "reverse_inconsistent": "反向題作答不一致"}
_DQ_SIGNAL_NAMES_EN = {"mahalanobis": "Multivariate outlier", "straight_lining": "Straight-lining", "fast_response": "Too fast",
                       "low_irv": "Low response variability", "long_string": "Long string", "reverse_inconsistent": "Reverse-item inconsistency"}


class _SignalNames:
    def get(self, key, default=None):
        return (_DQ_SIGNAL_NAMES_EN if is_en() else _DQ_SIGNAL_NAMES_ZH).get(key, default)


_DQ_SIGNAL_NAMES = _SignalNames()


def render_data_quality(dq: Optional[Dict]) -> None:
    """The 對話助手's data-quality block: figures, the criteria in one line,
    and the flagged respondents (row in the file, reason, values) collapsed."""
    if not dq:
        return
    if dq.get("error"):
        st.warning(tr(f"資料品質檢測失敗：{dq['error']}", "The data-quality check failed (the reply explains why)."))
        return
    counts = dq.get("signal_counts") or {}
    cols = st.columns(2 + len(counts))
    cols[0].metric(tr("總樣本", "Respondents"), dq.get("total_respondents"))
    cols[1].metric(tr("建議複查", "To review"), dq.get("flagged_count"))
    for col, (sig, n) in zip(cols[2:], counts.items()):
        col.metric(_DQ_SIGNAL_NAMES.get(sig, sig), n, help=tr("觸發這個訊號的樣本數", "Respondents showing this signal"))
    crit = dq.get("criteria") or {}
    if crit and is_en():
        st.caption(
            ("Flagged for review: any one signal, or (nearly) all answers identical. Single-signal flags have more false "
             "positives; check each before excluding." if dq.get("min_signals_required") == 1 else
             f"Flagged for review: {dq.get('min_signals_required')} or more independent signals, or (nearly) all answers identical.")
            + f" Multivariate outlier: D² > {crit.get('mahalanobis_threshold')}; straight-lining: {crit.get('long_string_threshold')}+ identical answers in a row"
            + (f"; too fast: fastest 5% on \"{crit.get('time_column')}\"" if crit.get("time_column") else "; no response-time column given"))
    elif crit:
        st.caption(
            ("建議複查的條件：符合任一訊號（多變量離群、直線作答" + ("、作答過快" if crit.get("time_column") else "")
             + (f"、反向題作答不一致（{'、'.join(crit['reverse_items'])}）" if crit.get("reverse_items") else "") + "），或整份／幾乎整份（90% 以上題目）答案相同。"
             "只符合一個訊號的誤判較多，請逐筆檢查再決定是否排除。"
             if dq.get("min_signals_required") == 1 else
             f"建議複查的條件：同時符合 {dq.get('min_signals_required')} 個以上獨立訊號，或整份／幾乎整份（90% 以上題目）答案相同"
             + (f"（{dq.get('flagged_count', 0)} 筆中有 {dq.get('all_identical_count', 0) + dq.get('nearly_identical_count', 0)} 筆屬於後者）。"
                if dq.get("flagged_count") else "。"))
            + f"多變量離群：D² > {crit.get('mahalanobis_threshold')}；直線作答：連續 {crit.get('long_string_threshold')} 題以上相同"
            + (f"；作答過快：「{crit.get('time_column')}」最快 5%" if crit.get("time_column") else "；未指定作答時間欄位")
        )
    details = dq.get("flagged_details") or []
    if details:
        with st.expander(tr(f"建議複查的樣本（{len(details)} 筆）", f"Respondents to review ({len(details)})")):
            show_table([{
                tr("原始檔案列號", "Row in file"): d["file_row"],
                tr("原因", "Reasons"): sep().join(([tr("整份答案完全相同", "all answers identical")] if d.get("all_identical") else [])
                                  + ([tr("幾乎整份答案相同", "nearly all answers identical")] if d.get("nearly_identical") else [])
                                  + [_DQ_SIGNAL_NAMES.get(x, x) for x in d.get("signals") or []]),
                tr("離群距離 D²", "D²"): (d.get("values") or {}).get("mahalanobis_d2"),
                tr("最長連續相同題數", "Longest identical run"): (d.get("values") or {}).get("longest_run"),
                tr("作答標準差", "Response SD"): (d.get("values") or {}).get("irv"),
            } for d in details])
            st.caption(tr("要排除某些樣本，直接跟我說列號和理由（例如「排除第 34、46 列，整份答案相同」）；原始資料不會被修改。",
                          "To exclude respondents, tell me the rows and the reason (for example \"exclude rows 34 and 46, identical answers\"); the original data are not changed."))
    if dq.get("already_excluded"):
        st.caption(tr(f"目前已依作答品質排除 {len(dq['already_excluded'])} 筆，以上結果是排除後的資料。",
                      f"{len(dq['already_excluded'])} respondents are already excluded for response quality; the results above are after exclusion."))


def render_exclusion(result: Dict) -> None:
    excluded = result.get("excluded_respondents") or []
    if result.get("action") == "restore":
        st.success(tr(f"已加回第 {', '.join(map(str, result.get('restored_rows') or []))} 列；目前分析使用 {result.get('rows_now')} / {result.get('rows_original')} 筆。",
                      f"Restored rows {', '.join(map(str, result.get('restored_rows') or []))}; the analysis now uses {result.get('rows_now')} / {result.get('rows_original')} rows."))
    else:
        st.success(tr(f"已排除 {len(excluded)} 筆；目前分析使用 {result.get('rows_now')} / {result.get('rows_original')} 筆。原始資料沒有被修改。",
                      f"Excluded {len(excluded)}; the analysis now uses {result.get('rows_now')} / {result.get('rows_original')} rows. The original data are unchanged."))
    if result.get("warning") and not is_en():
        st.warning(result["warning"])
    if excluded:
        with st.expander(tr(f"已排除的樣本（{len(excluded)} 筆）", f"Excluded respondents ({len(excluded)})")):
            show_table([{tr("原始檔案列號", "Row in file"): e["file_row"], tr("理由", "Reason"): e.get("reason"),
                         tr("品質檢查是否標記", "Flagged by quality check"): tr("是", "yes") if e.get("flagged_by_quality_check") else tr("⚠️ 否", "⚠️ no")}
                        for e in excluded])


def chat_with_progress(message: str, on_progress, msg_id: Optional[str] = None, language: Optional[str] = None) -> Dict[str, Any]:
    """POST /chat while polling /chat/progress about once a second, calling
    on_progress(label, seconds_waited) so the page can say which step the
    request is on (R validation, optimization search, ...). The request runs
    in a worker thread; headers are built here, on the script thread, because
    they read st.session_state."""
    import threading
    import time

    post_headers = _headers({"Content-Type": "application/json"})
    get_headers = _headers()
    # Read on the script thread (st.session_state is not available in the worker).
    thinking_label, no_answer = tr("AI 正在分析", "Working"), tr("沒有收到回應", "No response received")
    conn_error = tr("連不到後端服務：", "Cannot reach the back end: ")
    holder: Dict[str, Any] = {}

    def worker() -> None:
        try:
            body = {"message": message, **({"client_msg_id": msg_id} if msg_id else {}), **({"language": language} if language else {})}
            resp = requests.post(f"{BACKEND_URL}/chat", headers=post_headers, json=body, timeout=300)
            holder["answer"] = _handle(resp)
        except requests.RequestException as e:
            holder["answer"] = {"__error__": True, "detail": conn_error + str(e)}

    thread = threading.Thread(target=worker, daemon=True)
    started = time.time()
    thread.start()
    while thread.is_alive():
        thread.join(1.0)
        if not thread.is_alive():
            break
        try:
            progress = requests.get(f"{BACKEND_URL}/chat/progress", headers=get_headers, timeout=5).json().get("progress")
        except (requests.RequestException, ValueError):
            progress = None
        on_progress((progress or {}).get("label") or (thinking_label), int(time.time() - started))
    return holder.get("answer") or {"__error__": True, "detail": no_answer}
