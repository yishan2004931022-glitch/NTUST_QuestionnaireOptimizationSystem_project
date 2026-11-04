# -*- coding: utf-8 -*-
"""
Phase A conversational front end: upload / declare / diagnose / re-run L4
optimization all through one chat thread, driven by the backend's existing
/chat tool-calling loop. Tool results are rendered with the same Streamlit
widgets (st.metric/st.expander/st.dataframe) the step-by-step wizard pages
use, instead of being flattened into plain chat text. Nothing about L1-L4's
calculations changes here.

L6 (post-optimization discussion) is intentionally NOT wired into this
tool loop yet -- it stays on the「優化模擬器」page for now; see
ARCHITECTURE.md for the reasoning if that changes later.
"""
import hashlib
import io
import json
import zipfile
from urllib.parse import quote
from datetime import datetime

import streamlit as st

from model_canvas import render_model_canvas
from api_client import (
    chat_with_progress, collect_reference_matches, delete_reference_document, fix_cjk_bold, get, get_bytes, is_error,
    list_reference_documents,
    post_file, post_json, put_json,
    render_common_method_bias, render_data_quality, render_exclusion, render_ipma, render_measurement, render_optimize_result,
    render_reply_with_citations, render_sample_description,
    render_r_after_stage_a, render_seminr_validation, render_structural, show_diagram, show_error, upload_reference_document,
)

from api_client import require_login
st.set_page_config(page_title="對話助手 | Survey Co-Pilot", page_icon="🗨️", layout="wide")
require_login()
st.title("🗨️ 對話助手")
st.caption(
    "上傳問卷資料後，直接用對話跟我討論構面設定、看診斷結果、決定要不要調整參數重新分析。"
    "所有回答只根據後端實際算出來的統計數字，不會自己編數字（規則見系統提示詞）。"
)

EXPORT_FILES = [
    ("分析報告.docx", "📄 分析報告（Word）", "重點結論、建議下一步、模型圖與論文用 APA 表格，可直接編輯"),
    ("分析報告.pdf", "📄 分析報告（PDF）", "給老師或口試委員閱讀"),
    ("分析成果資料.xlsx", "📊 成果資料（Excel）", "假設檢定、信效度、HTMT 等數字表，加上題項清單、樣本品質與原始資料，可重新上傳或匯入 SmartPLS"),
    ("題項定稿清單.docx", "📝 題項定稿清單（Word）", "逐題判定與理由，加上只留保留題目的下一版問卷草稿"),
    ("稽核紀錄附錄.pdf", "🧾 稽核紀錄附錄（PDF）", "時間軸與每一步分析的內容摘要（探索性步驟另外標示），論文附錄用"),
    ("對話紀錄.pdf", "💬 對話紀錄（PDF）", "完整的討論內容、每則回覆執行的分析與引用文獻，附在研究紀錄裡"),
        # The English report: chosen through the report's 語言 option.
    ("Analysis_Report_EN.docx", "📄 英文版分析報告（Word）", "投英文期刊用；構面名稱與題目維持原文"),
    ("Analysis_Report_EN.pdf", "📄 英文版分析報告（PDF）", "投英文期刊用；構面名稱與題目維持原文"),
    ("Item_List_EN.docx", "📝 英文版題項定稿清單（Word）", "構面名稱與題目維持原文"),
    ("Audit_Appendix_EN.pdf", "🧾 英文版稽核紀錄附錄（PDF）", "投英文期刊、需要附上分析過程時用"),
]
# Deliverables that also come in English (chosen with the 語言 option).
ENGLISH_VARIANT = {"題項定稿清單.docx": "Item_List_EN.docx", "稽核紀錄附錄.pdf": "Audit_Appendix_EN.pdf"}


def _unzip(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {name: z.read(name) for name in z.namelist()}


def _show_paths(structural) -> None:
    """One line per outcome: 「IA ← COMP、COMX…（H1–H10）」. A three-column
    table with an arrow column took a scrolling box for 11 paths; the H
    numbers follow the declared order, as in the results and the diagram."""
    lines, n = [], 0
    for dv, ivs in structural.items():
        first, n = n + 1, n + len(ivs)
        label = f"H{first}" if first == n else f"H{first}–H{n}"
        lines.append(f"- **{dv}** ← {'、'.join(ivs)}　<span style='opacity:.6'>（{label}）</span>")
    st.markdown("\n".join(lines), unsafe_allow_html=True)
    st.caption("左邊是結果（依變數），箭頭右邊是影響它的構面（自變數）。")


turns_key = "assistant_turns"
st.session_state.setdefault(turns_key, [])

# After a refresh the browser state is gone but the session id (in the URL)
# isn't: redraw the conversation the backend kept for this session.
if not st.session_state.get("_ui_restored"):
    st.session_state["_ui_restored"] = True
    # Live: after a couple of idle minutes the page came back with a fresh
    # state, the browser re-sent the file in the uploader, and that silent
    # re-upload reset the analysis (the hypotheses were gone). Restoring
    # which file the backend already holds lets the upload below skip it.
    info = get("/session/info")
    if not is_error(info) and info.get("has_data"):
        st.session_state.setdefault("construct_dict", info.get("construct_dict") or None)
        if info.get("structural_model"):
            st.session_state.setdefault("declared_structural_model", info["structural_model"])
        if info.get("upload_file"):
            st.session_state.setdefault("chat_last_uploaded", (info["upload_file"]["name"], info["upload_file"]["size"]))
    saved = get("/ui-state")
    if not is_error(saved) and not st.session_state[turns_key]:
        st.session_state[turns_key] = (saved.get("ui_state") or {}).get("turns") or []
        # What was just loaded is already saved; don't write it straight back.
        st.session_state["_ui_saved"] = hashlib.md5(json.dumps(st.session_state[turns_key], ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _save_turns() -> None:
    """Keep the backend's copy of the conversation in step (only when it changed)."""
    turns = st.session_state[turns_key]
    fingerprint = hashlib.md5(json.dumps(turns, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    if st.session_state.get("_ui_saved") != fingerprint:
        if not is_error(put_json("/ui-state", {"ui_state": {"turns": turns}})):
            st.session_state["_ui_saved"] = fingerprint


@st.dialog("🧩 模型畫布：拖拉修改構面、題目與研究假設", width="large")
def _model_canvas_dialog() -> None:
    """Opened from the sidebar: the sidebar is too narrow for the canvas, and
    in the chat column it moved down with every message."""
    applied = render_model_canvas(st.session_state["construct_dict"], st.session_state.get("declared_structural_model"),
                                  st.session_state.get("diagram_version", 0))
    if applied and not applied.get("unchanged"):
        st.session_state["construct_dict"] = applied["construct_dict"]
        st.session_state["declared_structural_model"] = applied["structural_model"]
        st.session_state["diagram_version"] = st.session_state.get("diagram_version", 0) + 1
        ch = applied.get("changes") or {}
        lines = ([f"新增路徑：{'、'.join(ch['added_paths'])}"] if ch.get("added_paths") else []) \
            + ([f"刪除路徑：{'、'.join(ch['removed_paths'])}"] if ch.get("removed_paths") else []) \
            + ([f"題目改分構面：{'、'.join(ch['moved_items'])}"] if ch.get("moved_items") else [])
        st.session_state[turns_key].append({"role": "assistant", "content": (
            "✅ 已套用模型畫布上的模型。\n\n" + "\n".join(f"- {x}" for x in lines)
            + ("\n\n⚠️ 這是看過分析結果後的修改，已在稽核紀錄與報告中標記為探索性；原本宣告的研究假設仍要在論文中全部報告。"
               if applied.get("after_results") else "")
            + "\n\n要看新模型的結果，請說「開始分析」。")})
        st.rerun()  # the whole page: closes the dialog, redraws the sidebar diagram


# ─── Sidebar: upload, live diagram, reset ─────────────────────────────
with st.sidebar:
    st.subheader("📤 上傳問卷資料")

    with st.expander("📋 檔案格式說明（第一次上傳請先看這裡）"):
        st.markdown(
            "**檔案格式**：CSV 或 Excel（.xlsx），每一列 = 一位受訪者，每一欄 = 一道題目或一個變數。\n\n"
            "⚠️ 題目作答有空白的受訪者會被自動排除（系統不補值），上傳後請確認筆數符合預期。\n\n"
            "題目作答要是數字；「5 非常同意」「5.非常同意」這種數字開頭的文字會自動轉成數字。"
        )
        st.markdown("---")
        st.markdown("**① 最低限度：欄位名稱用「字母 + 數字」**")
        st.code("TR1, TR2, TR3, PE1, PE2, PE3, ...", language=None)
        st.caption("系統會自動把開頭字母相同的欄位歸成同一個構面（TR1/TR2/TR3 → 構面「TR」）。可以跑全部分析，但 AI 討論題目時只能講代號。")

        st.markdown("**② 建議：欄位名稱改成「構面 - 完整題目」**")
        st.code("信任 - 我相信這個系統是可以信賴的。\n信任 - 這個系統不會誤導我。", language=None)
        st.caption("一樣會自動分組，但 AI 討論低負荷題項、建議刪改題目時，可以直接引用你寫的題目文字。")

        st.markdown("**③ 加分：Excel 檔多加一個「structural_model」工作表**")
        st.caption("兩欄，欄名固定要叫 `dependent`（依變數構面）跟 `independent`（自變數構面），一列一條路徑：")
        st.dataframe(
            {"dependent": ["態度", "態度", "使用意向"], "independent": ["信任", "效能期望", "態度"]},
            hide_index=True, width="stretch",
        )
        st.caption("上傳後系統會自動讀到這個工作表、直接建立好結構路徑宣告，不用再打字跟 AI 講一次因果關係。只有 .xlsx 支援，CSV 不行（CSV 只能有一個工作表）。")

        st.markdown("**其他可以加的欄位**")
        st.caption("性別、年齡、教育程度等人口統計欄位可以直接放（不用加數字），系統會自動判斷成「單一變數」而非構面，之後可以用在調節分析（例如「年齡會不會改變 A 對 B 的影響力」）。")

    uploaded = st.file_uploader("CSV 或 Excel", type=["csv", "xlsx"], key="chat_uploader")
    if uploaded is not None:
        fingerprint = (uploaded.name, uploaded.size)
        if st.session_state.get("chat_last_uploaded") != fingerprint:
            st.session_state["chat_last_uploaded"] = fingerprint
            with st.spinner("上傳並解析中..."):
                result = post_file("/upload", uploaded.name, uploaded.getvalue())
            if is_error(result):
                show_error(result)
            else:
                # /upload replaces the whole backend session (only
                # declaration_id carries over): anything set earlier through
                # chat -- structural paths, expected outcome, formative /
                # higher-order constructs -- and the LLM's chat history are
                # gone. Mirror that here instead of leaving the old paths on
                # the diagram and the old turns looking like they still apply.
                # Only when data was loaded before: a first upload after a
                # question or two has nothing to clear.
                if st.session_state[turns_key] and st.session_state.get("construct_dict"):
                    st.session_state[turns_key].append({
                        "role": "divider",
                        "content": (
                            f"已重新上傳「{uploaded.name}」。先前在對話中調整的構面、結構路徑、預期結果、"
                            "形成性與高階構面設定都已清除，AI 也不會記得上面的對話；"
                            "以上內容只供對照，以下是新資料的分析。"
                        ),
                    })
                st.session_state.pop("export_package", None)  # files from the previous data no longer apply
                st.session_state["construct_dict"] = result["constructs"]
                if result.get("structural_model"):
                    st.session_state["declared_structural_model"] = result["structural_model"]
                else:
                    st.session_state.pop("declared_structural_model", None)
                if result.get("declaration_id"):
                    st.session_state["declaration_id"] = result["declaration_id"]

                constructs = result["constructs"]
                n_items = sum(len(items) for items in constructs.values())
                demographics = result.get("demographic_columns") or []
                structural = result.get("structural_model") or {}
                lines = [f"✅ 已上傳「{uploaded.name}」：{result.get('rows')} 筆資料、{result.get('columns')} 個欄位。"]
                if constructs:
                    lines.append(f"自動偵測到 **{len(constructs)} 個構面、{n_items} 題**"
                                 + (f"，以及 {len(demographics)} 個人口統計欄位" if demographics else "")
                                 + "。分組與題目在下方表格，可以直接沿用，也可以跟我說要怎麼調整。")
                else:
                    # A Google Forms export: headers are question text, so
                    # nothing says which construct an item belongs to.
                    lines.append("**沒有偵測到構面**：欄位名稱是題目文字，沒有構面資訊。請告訴我每個構面包含哪些題目"
                                 "（例如「沈浸感：影片具有沈浸感、影片具沈浸感」），或把欄位名稱改成「構面 - 題目」後重新上傳。")
                text_items = result.get("text_scale_items") or []
                if text_items:
                    lines.append(f"{len(text_items)} 題的作答是「5.有點同意」這類文字，已自動轉成前面的數字。")
                blocking = [c for c in (result.get("upload_checks") or [])
                            if c.get("level") == "required" and c.get("key") != "no_paths"]
                if blocking and constructs:
                    lines.append("下方有**必須先處理**的問題，處理好並重新上傳之前，信效度和路徑都還算不出來。")
                elif structural and constructs:
                    lines.append("檔案附的結構路徑已經生效"
                                 + (f"（已自動建立宣告 #{result.get('declaration_id')}，作為驗證性分析的時間基準點）" if result.get("auto_declared") else "")
                                 + "，可以直接說「開始分析」，或先討論要不要調整。")
                elif constructs:
                    lines.append("接下來告訴我結構路徑（例如：「信任會影響態度，態度會影響使用意向」），或直接說「用這個分組開始分析」。")
                content = "\n\n".join(lines)
                st.session_state[turns_key].append({"role": "assistant", "content": content, "upload_summary": {
                    "rows": result.get("rows"),
                    "constructs": {c: [it.split(" - ", 1)[1].strip() if it.startswith(f"{c} - ") else it for it in items]
                                   for c, items in constructs.items()},
                    "structural_model": structural,
                    "demographics": demographics,
                    "checks": result.get("upload_checks"),
                }})
                st.rerun()

    if st.button("🔄 重置對話"):
        post_json("/chat/reset", {})
        st.session_state[turns_key] = []
        st.rerun()

    st.divider()
    st.subheader("構面／結構路徑圖")
    current_constructs = st.session_state.get("construct_dict")
    if current_constructs:
        show_diagram(current_constructs, st.session_state.get("declared_structural_model"), key="diagram_chat",
                     annotate=True, version=st.session_state.get("diagram_version", 0))
        if st.button("✏️ 編輯模型（拖拉畫布）", key="open_model_canvas", width="stretch"):
            _model_canvas_dialog()
    else:
        st.caption("上傳資料後會顯示在這裡。")

    st.divider()
    st.subheader("📚 上傳參考文獻")
    st.caption("上傳設計問卷時依據的理論文獻或量表來源（PDF 或純文字），AI 建議刪改/新增題項前會先在這裡查證引用依據。需要先上傳問卷資料並完成宣告。")
    ref_file = st.file_uploader("PDF 或文字檔", type=["pdf", "txt"], key="ref_doc_uploader")
    ref_note = st.text_input("備註（選填，例如：Trust 量表出處）", key="ref_doc_note")
    if ref_file is not None:
        fingerprint = (ref_file.name, ref_file.size)
        if st.session_state.get("ref_doc_last_uploaded") != fingerprint:
            if st.button("上傳這份文獻", key="ref_doc_upload_btn"):
                with st.spinner("上傳並解析中..."):
                    result = upload_reference_document(ref_file.name, ref_file.getvalue(), ref_note)
                if is_error(result):
                    show_error(result)
                else:
                    st.session_state["ref_doc_last_uploaded"] = fingerprint
                    st.session_state.pop("ref_docs_cache", None)
                    st.success(f"已上傳「{ref_file.name}」（{result.get('text_length', 0)} 字元）")
                    st.rerun()

    # Cached across reruns -- this list only ever changes right after a
    # successful upload (invalidated above), not on every chat message, so
    # there's no need to re-fetch it on every one of this page's full-script
    # reruns the way the plain call below used to.
    if "ref_docs_cache" not in st.session_state:
        st.session_state["ref_docs_cache"] = list_reference_documents()
    docs = st.session_state["ref_docs_cache"]
    if not is_error(docs) and docs.get("documents"):
        with st.expander(f"已上傳的文獻（{len(docs['documents'])} 份）", expanded=True):
            pending = st.session_state.get("ref_doc_pending_delete")
            for d in docs["documents"]:
                note = f"　備註：{d['user_note']}" if d.get("user_note") else ""
                name_col, btn_col = st.columns([6, 1], vertical_alignment="center")
                name_col.caption(f"📄 {d.get('filename')}（{d.get('text_length', 0)} 字元）{note}")
                if pending != d["id"]:
                    if btn_col.button("🗑", key=f"ref_doc_del_{d['id']}", help="刪除這份文獻", type="tertiary"):
                        st.session_state["ref_doc_pending_delete"] = d["id"]
                        st.rerun()
                    continue
                st.warning(f"確定要刪除「{d.get('filename')}」嗎？刪除後 AI 就不會再搜尋到它（稽核紀錄仍會保留）。")
                yes_col, no_col = st.columns(2)
                if yes_col.button("確定刪除", key=f"ref_doc_del_yes_{d['id']}", type="primary"):
                    result = delete_reference_document(d["id"])
                    st.session_state.pop("ref_doc_pending_delete", None)
                    if is_error(result):
                        show_error(result)
                    else:
                        # Let the same file be uploaded again later if wanted.
                        st.session_state.pop("ref_doc_last_uploaded", None)
                        st.session_state.pop("ref_docs_cache", None)
                        st.toast(f"已刪除「{d.get('filename')}」")
                        st.rerun()
                if no_col.button("取消", key=f"ref_doc_del_no_{d['id']}"):
                    st.session_state.pop("ref_doc_pending_delete", None)
                    st.rerun()

    st.divider()
    st.subheader("📦 成果下載")
    with st.container(border=True):
        if not current_constructs:
            st.caption("上傳資料並完成分析後，可以在這裡產生報告與資料檔。")
        else:
            package = st.session_state.get("export_package")
            if not package:
                st.caption("勾選要產生的文件（依目前的資料、宣告與分析紀錄產生）：")
                chosen = []
                # Nothing is ticked by default; 「產生報告」 with nothing ticked
                # makes the analysis report rather than nothing at all.
                if st.session_state.get("export_autostart") and not any(
                        v for k, v in st.session_state.items() if str(k).startswith("export_doc_")):
                    st.session_state["export_doc_report"] = True
                # The analysis report comes in two formats and two languages;
                # every other deliverable has exactly one file.
                if st.checkbox("📄 分析報告", value=False, key="export_doc_report",
                               help="重點結論、建議下一步、模型圖與論文用 APA 表格"):
                    formats = st.pills("格式", ["Word", "PDF"], selection_mode="multi", default=["Word", "PDF"],
                                       key="export_report_formats") or []
                    languages = st.pills("語言", ["中文", "English"], selection_mode="multi", default=["中文"],
                                         key="export_report_langs", help="英文版的構面名稱、題目等你輸入的內容維持原文") or []
                    for lang in languages:
                        for fmt in formats:
                            ext = "docx" if fmt == "Word" else "pdf"
                            chosen.append(f"分析報告.{ext}" if lang == "中文" else f"Analysis_Report_EN.{ext}")
                    if not (formats and languages):
                        st.caption("⚠️ 請至少選一種格式和一種語言。")
                for name, title, desc in EXPORT_FILES:
                    if name.startswith(("分析報告", "Analysis_Report")) or name in ENGLISH_VARIANT.values():
                        continue
                    if not st.checkbox(title, value=False, key=f"export_doc_{name}", help=desc):
                        continue
                    if name not in ENGLISH_VARIANT:
                        chosen.append(name)
                        continue
                    langs = st.pills("語言", ["中文", "English"], selection_mode="multi", default=["中文"],
                                     key=f"export_langs_{name}") or []
                    chosen += [name] * ("中文" in langs) + [ENGLISH_VARIANT[name]] * ("English" in langs)
                    if not langs:
                        st.caption("⚠️ 請至少選一種語言。")
                needs_r = any(n not in ("稽核紀錄附錄.pdf", "Audit_Appendix_EN.pdf", "對話紀錄.pdf") for n in chosen)
                if needs_r:
                    st.caption("含報告或資料檔時會用 R 完整版計算（資料與模型沒變時沿用上一次的結果）。")
                autostart = st.session_state.pop("export_autostart", False) and bool(chosen)
                if st.button(f"產生所選檔案（{len(chosen)} 個）", key="export_generate", type="primary", width="stretch",
                             disabled=not chosen) or autostart:
                    with st.spinner("產生中，會用 R 完整版重算一次…" if needs_r else "產生中…"):
                        data = get_bytes("/export/package?files=" + quote(",".join(chosen)))
                    if is_error(data):
                        show_error(data)
                    else:
                        st.session_state["export_package"] = {
                            "zip": data,
                            "files": _unzip(data),
                            "generated_at": datetime.now().strftime("%H:%M"),
                            "turns": len(st.session_state[turns_key]),
                        }
                        st.rerun()
            else:
                st.success(f"✅ 已產生（{package['generated_at']}）")
                if len(st.session_state[turns_key]) != package["turns"]:
                    st.warning("產生之後又做了新的分析，檔案可能不是最新的，建議重新產生。")
                st.download_button(f"⬇️ 下載全部（ZIP，{len(package['files'])} 個檔案）", data=package["zip"], file_name="分析成果.zip",
                                   mime="application/zip", key="export_dl_zip", type="primary", width="stretch")
                st.caption("或個別下載：")
                for name, title, desc in EXPORT_FILES:
                    if name in package["files"]:
                        st.download_button(f"{title}", data=package["files"][name], file_name=name,
                                           key=f"export_dl_{name}", width="stretch", help=desc)
                if st.button("重新產生", key="export_regenerate", type="tertiary"):
                    st.session_state.pop("export_package", None)
                    st.rerun()

# ─── Chat history ──────────────────────────────────────────────────────
def _render_upload_summary(summary: dict) -> None:
    """Upload result as figures plus collapsible tables, instead of every
    item's wording written out in the chat."""
    constructs = summary.get("constructs") or {}
    structural = summary.get("structural_model") or {}
    cols = st.columns(4)
    cols[0].metric("資料筆數", summary.get("rows") or "—")
    cols[1].metric("構面", len(constructs))
    cols[2].metric("題目", sum(len(v) for v in constructs.values()))
    cols[3].metric("結構路徑", sum(len(v) for v in structural.values()) if structural else "尚未設定")
    with st.expander(f"📋 構面與題目（{len(constructs)} 個構面）"):
        st.dataframe(
            [{"構面": c, "題號": f"{c}{i}", "題目": item} for c, items in constructs.items() for i, item in enumerate(items, 1)],
            hide_index=True, width="stretch",
        )
        if summary.get("demographics"):
            st.caption("人口統計欄位：" + "、".join(summary["demographics"]))
    if structural:
        with st.expander(f"🔗 結構路徑（{sum(len(v) for v in structural.values())} 條）"):
            _show_paths(structural)
    _render_upload_checks(summary.get("checks"))


def _render_upload_checks(checks) -> None:
    """What the upload is missing: required items as visible errors, the
    rest folded away. None = an upload from before the checks existed."""
    if checks is None:
        return
    required = [c for c in checks if c["level"] == "required"]
    suggested = [c for c in checks if c["level"] != "required"]
    if not required:
        st.success("✅ 資料完整，可以開始分析" + (f"（另有 {len(suggested)} 項建議，見下方）" if suggested else ""))
    for c in required:
        st.error(f"**{c['title']}**：{c['detail']}\n\n👉 {c['fix']}")
    if suggested:
        with st.expander(f"其他建議（{len(suggested)} 項）"):
            for c in suggested:
                st.warning(f"**{c['title']}**：{c['detail']}\n\n👉 {c['fix']}")


def _render_tool_call(name: str, result: dict) -> None:
    if not isinstance(result, dict):
        return
    if result.get("error"):
        st.warning(f"⚠️ 執行 `{name}` 時：{result['error']}")
        return
    # Research-integrity tiers (研究誠信分級).
    if result.get("blocked"):
        st.error(result.get("message", "🚫 沒有執行。"))
        return
    if result.get("not_applied"):
        st.warning("⚠️ 還沒套用：" + result.get("message", "需要說明理由。").split("使用者說明理由後")[0])
        return
    if (result.get("after_results") or {}).get("exploratory"):
        ar = result["after_results"]
        st.warning(f"⚠️ 已套用，並記錄為探索性（看過結果後修改）：{'、'.join(ar['exploratory'])}。理由：{ar.get('reason')}")
    if name == "search_reference_documents":
        # Found passages are shown as footnotes under the reply (see
        # render_reply_with_citations); only an empty search needs a line here.
        if not result.get("matches"):
            st.caption(f"📚 {result.get('note', '沒有找到相關文獻段落。')}")
        return

    if name == "set_declaration":
        # Every field set_declaration can update gets a line; before, an
        # update of only expected_outcome / formative / higher-order drew an
        # empty bordered box.
        lines = []
        if result.get("expected_outcome"):
            lines.append(f"已記下你的預期結果：「{result['expected_outcome']}」（只用來對照解釋結果，不會影響任何計算）")
        if result.get("formative_constructs"):
            lines.append(f"形成性構面：{'、'.join(result['formative_constructs'])}（改用外部權重與題項 VIF 判斷，不用 AVE／α）")
        for ho_name, info in (result.get("higher_order_constructs") or {}).items():
            kind = "形成性" if info.get("formative") else "反映性"
            lines.append(f"二階構面 {ho_name}（{kind}）＝ {'、'.join(info.get('dimensions', []))}")
        removed = result.get("removed") or {}
        for key, label in (("constructs", "已移除構面"), ("paths", "已移除路徑"),
                           ("higher_order_constructs", "已取消二階構面"), ("formative_constructs", "已改回反映性")):
            if removed.get(key):
                lines.append(f"{label}：{'、'.join(removed[key])}")
        # Older turns have no *_changed flags: treat them as changed.
        cd = result.get("construct_dict") if result.get("construct_dict_changed", True) else None
        sm = result.get("structural_model") if result.get("structural_model_changed", True) else None
        if not (lines or cd or sm or result.get("declaration_id")):
            return
        with st.container(border=True):
            for line in lines:
                st.caption(f"✅ {line}")
            if result.get("warning"):
                st.warning(result["warning"])
            if cd:
                n_items = sum(len(v) for v in cd.values())
                with st.expander(f"✅ 已更新構面宣告：{len(cd)} 個構面、{n_items} 題"):
                    st.dataframe([{"構面": c, "題號": f"{c}{i}", "題目": it.split(" - ", 1)[1] if it.startswith(f"{c} - ") else it}
                                  for c, items in cd.items() for i, it in enumerate(items, 1)], hide_index=True, width="stretch")
            if sm:
                with st.expander(f"✅ 已更新結構路徑：{sum(len(v) for v in sm.values())} 條"):
                    _show_paths(sm)
            if result.get("declaration_id"):
                st.info(f"已建立宣告 #{result['declaration_id']}（{result.get('declaration_created_at', '')}），作為驗證性分析的時間基準點；之後在對話中的修改不會改寫這筆宣告。")
        return

    if name == "run_full_pipeline" and result.get("not_run"):
        return  # only settings this turn; the reply asks before analysing
    with st.container(border=True):
        if result.get("fast_engine_note"):
            st.info(f"ℹ️ {result['fast_engine_note']}")
        if name == "run_full_pipeline":
            if result.get("repeat_note"):
                st.caption("ℹ️ 資料與宣告和上一次診斷相同，結果也相同。")
            if result.get("engine_note"):
                st.caption(f"ℹ️ {result['engine_note']}")
            for note in result.get("model_notes") or []:
                st.info(f"ℹ️ {note}")
            st.markdown("**資料品質（L1）**")
            render_data_quality(result.get("data_quality"))
            if result.get("measurement"):
                st.markdown("**測量模型（L2）**")
                render_measurement(result["measurement"], compact=True)
            if result.get("structural"):
                st.markdown("**結構模型（L3）**")
                render_structural(result["structural"], compact=True)
        elif name == "rerun_optimization":
            if result.get("audit_entry_id"):
                st.caption(f"審計紀錄 #{result['audit_entry_id']}")
            render_optimize_result(result)
            render_r_after_stage_a(result.get("r_after_stage_a"))
        elif name == "run_seminr_validation":
            render_seminr_validation(result)
        elif name == "run_ipma":
            render_ipma(result)
        elif name == "describe_sample":
            render_sample_description(result)
        elif name == "check_common_method_bias":
            render_common_method_bias(result)
        elif name == "check_data_quality":
            render_data_quality(result.get("data_quality"))
        elif name == "exclude_respondents":
            render_exclusion(result)


if not st.session_state[turns_key]:
    st.info("請先從左側上傳問卷資料，或直接在下面開始跟我聊（例如問我這個系統能做什麼）。")

all_refs = collect_reference_matches(st.session_state[turns_key])
for turn in st.session_state[turns_key]:
    if turn["role"] == "divider":
        st.divider()
        st.info(f"🔄 {turn['content']}")
        continue
    with st.chat_message(turn["role"]):
        if turn["role"] == "assistant":
            failed = [tc["name"] for tc in turn.get("tool_calls") or []
                      if isinstance(tc.get("result"), dict) and tc["result"].get("error")]
            if failed:
                # Live, a reply described a formative-construct setup as done
                # although set_declaration had been rejected; don't rely on the
                # model to admit it.
                st.warning(f"⚠️ 這一輪有 {len(failed)} 個步驟執行失敗（詳見下方警告）。AI 的說明如果和警告不一致，以警告為準。")
            render_reply_with_citations(turn.get("content", ""), turn.get("tool_calls"), all_refs)
        elif turn.get("content"):
            st.write(fix_cjk_bold(turn["content"]))
        if turn.get("upload_summary"):
            _render_upload_summary(turn["upload_summary"])
        shown_search_notes = set()
        for tc in turn.get("tool_calls") or []:
            result = tc.get("result", {})
            if tc["name"] == "search_reference_documents" and isinstance(result, dict) and not result.get("matches"):
                # Several empty searches in one turn used to repeat the same line.
                if result.get("note") in shown_search_notes:
                    continue
                shown_search_notes.add(result.get("note"))
            _render_tool_call(tc["name"], result)

_save_turns()  # every change above is followed by st.rerun(), so this run sees it
# Quick actions above the input: a new user otherwise faces an empty box
# with no idea what to ask. Each one sends a ready-made message.
# Analyses whose results the sidebar diagram shows (β on the arrows).
# Live, a rerun during a 75 s 「開始分析」 (the model canvas reporting its
# layout) cut the request off and the reply never showed.
prompt = st.chat_input("上傳資料後，直接在這裡跟我討論...", key="chat_assistant_prompt") or st.session_state.pop("quick_prompt", None)
_pending = st.session_state.get("pending_prompt")
if not prompt and _pending and not _pending.get("done"):
    # A rerun interrupted the last answer: ask again with the same id, the
    # backend hands back the answer it already has (or is still working on).
    prompt = _pending["text"]

DIAGRAM_RESULT_TOOLS = {"run_full_pipeline", "run_seminr_validation", "exclude_respondents", "set_declaration"}

QUICK_ACTIONS_START = [("這個系統能做什麼？", "這個系統能做什麼？可以怎麼開始？"),
                       ("資料檔案要怎麼準備？", "我的問卷資料檔案要怎麼準備才能上傳？")]
QUICK_ACTIONS = [("開始分析", "開始分析"),
                 ("檢查資料品質", "哪些樣本被標記為品質可疑？為什麼？"),
                 ("R 完整版驗證", "用 R 完整版驗證結構模型"),
                 ("樣本基本資料", "幫我做樣本基本資料表和題項描述統計"),
                 ("共同方法變異", "有沒有共同方法變異的問題？"),
                 ("產生報告", None)]
actions = QUICK_ACTIONS if st.session_state.get("construct_dict") else QUICK_ACTIONS_START
st.caption("常用動作（也可以直接在下面輸入問題）：")
for col, (i, (label, message)) in zip(st.columns(len(actions)), enumerate(actions)):
    if col.button(label, key=f"quick_action_{i}", width="stretch"):
        if message is None:  # 產生報告: generate with the sidebar's current choices
            st.session_state.pop("export_package", None)  # replace files from an earlier run
            st.session_state["export_autostart"] = True
            st.toast("正在產生成果檔案，完成後在左側「成果下載」下載。")
        else:
            st.session_state["quick_prompt"] = message
        st.rerun()

if prompt:
    # A rerun while the answer is still coming (e.g. a file picked in the
    # sidebar) can hand this run the same submission again: reuse its id so
    # the backend returns the first answer, and don't add the bubble twice.
    pending = st.session_state.get("pending_prompt")
    if pending and pending["text"] == prompt and not pending.get("done"):
        msg_id = pending["id"]
    else:
        import uuid
        msg_id = uuid.uuid4().hex
        st.session_state["pending_prompt"] = {"text": prompt, "id": msg_id}
        st.session_state[turns_key].append({"role": "user", "content": prompt})
    # Show the question right away; it used to appear only with the reply.
    with st.chat_message("user"):
        st.write(fix_cjk_bold(prompt))
    with st.chat_message("assistant"):
        status = st.status("AI 正在理解你的問題…", expanded=False)
        answer = chat_with_progress(prompt, lambda label, secs: status.update(label=f"{label}…"), msg_id=msg_id)
        status.update(label="完成", state="complete")
    st.session_state["pending_prompt"]["done"] = True
    if is_error(answer):
        st.session_state[turns_key].append({"role": "assistant", "content": f"❌ {answer.get('detail', '後端錯誤')}"})
    else:
        st.session_state[turns_key].append({
            "role": "assistant", "content": answer.get("reply", ""), "tool_calls": answer.get("tool_calls", []),
        })
        if any(t.get("name") in DIAGRAM_RESULT_TOOLS for t in answer.get("tool_calls") or []):
            st.session_state["diagram_version"] = st.session_state.get("diagram_version", 0) + 1
        if answer.get("construct_dict"):
            st.session_state["construct_dict"] = answer["construct_dict"]
        if answer.get("structural_model"):
            st.session_state["declared_structural_model"] = answer["structural_model"]
        if answer.get("declaration_id"):
            st.session_state["declaration_id"] = answer["declaration_id"]
    st.rerun()
