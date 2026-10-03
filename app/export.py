# -*- coding: utf-8 -*-
"""
Downloadable deliverables for an analysis (成果下載):

- 分析報告 (.docx + .pdf)  -- report_blocks()
- 分析成果資料 (.xlsx)      -- build_results_xlsx()
- 題項定稿清單 (.docx)      -- item_list_blocks()
- 稽核紀錄附錄 (.pdf)       -- audit_blocks()

Each document is first described as a list of blocks (headings,
paragraphs, numbered APA-style tables) and then rendered to Word or PDF,
so the two report formats can never drift apart.

Everything here is pure document assembly over an already-computed
"bundle" (build_export_bundle in app/main.py) -- no statistics are
computed in this module. Two rules carry over from the rest of the
system: the original data is never modified (optimized versions are
separate, excluded respondents are listed with their reasons), and
exploratory results (anything from the L4 optimization search) are kept
apart from confirmatory ones and labelled.
"""
import io
import re
import json
import numbers
import os
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

EXPLORATORY_NOTE = (
    "以下為探索性分析結果：是在看過資料後，透過刪除題項或少量樣本搜尋而得，"
    "不能作為研究假設成立的證據；寫入論文時需註明為探索性，並同時報告原始（未優化）結果。"
)
STATUS_TEXT = {"already_significant": "原本就顯著（未搜尋）", "success": "刪除樣本後達顯著", "failed": "上限內仍不顯著"}

Block = Tuple[str, Any]


# ─── small formatting helpers ─────────────────────────────────────────

def _num(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def _p(v: Any) -> str:
    if v is None:
        return "—"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "< .001" if v < 0.001 else f"{v:.3f}"


def _sig(p: Any) -> str:
    try:
        return "顯著" if float(p) < 0.05 else "不顯著"
    except (TypeError, ValueError):
        return "—"


def _ci(v: Dict) -> str:
    return f"[{_num(v.get('ci_2_5'))}, {_num(v.get('ci_97_5'))}]"


def _item_label(item: str) -> str:
    """「信任 - 我相信…」 -> 「我相信…」; code-style headers stay as they are."""
    return item.split(" - ", 1)[1].strip() if " - " in item else item


def _file_row(idx: Any) -> Optional[int]:
    """Row number in the uploaded file (header = row 1). load_data's dropna()
    keeps the original index labels, so label + 2 points at the same row
    even when incomplete rows were removed."""
    if isinstance(idx, numbers.Integral) or (isinstance(idx, str) and idx.isdigit()):
        return int(idx) + 2
    return None


def _short_time(iso: Optional[str]) -> str:
    """2026-10-03T06:10:46.103713+00:00 -> 2026-10-03 06:10 UTC"""
    if not iso:
        return "—"
    return iso[:16].replace("T", " ") + (" UTC" if "+00:00" in iso or iso.endswith("Z") else "")


def utc_now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class _Tables:
    """Numbers tables in order of appearance, APA style (表 1, 表 2 ...)."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self, title: str, headers: List[str], rows: List[List[Any]], note: Optional[str] = None) -> Block:
        self.n += 1
        return ("table", {"number": self.n, "title": title, "headers": headers, "rows": rows, "note": note})


# ─── content: analysis report ─────────────────────────────────────────

def _summary_lines(bundle: Dict[str, Any]) -> List[str]:
    meta, dq = bundle["meta"], bundle.get("data_quality") or {}
    lines = [f"有效樣本 {meta.get('rows')} 筆，{len(bundle['model']['constructs'])} 個構面。"]
    if dq.get("total_respondents"):
        lines.append(f"資料品質：{dq.get('flagged_count', 0)} 筆樣本同時觸發多個品質訊號，列為建議複查（未刪除）。")
    rel = (bundle.get("r_full") or {}).get("reliability") or {}
    if rel:
        ok = [c for c, v in rel.items() if (v.get("ave") or 0) >= 0.5 and (v.get("composite_reliability") or 0) >= 0.7]
        lines.append(f"測量模型：{len(ok)} / {len(rel)} 個構面的 CR ≥ 0.70 且 AVE ≥ 0.50（R/seminr）。")
    paths = bundle.get("r_paths") or {}
    if paths:
        # p can be exactly 0 (no bootstrap draw on the other side of 0): don't
        # let `or` treat it as missing -- that listed 態度 → 使用意向 as not significant.
        sig = [p for p, v in paths.items() if v.get("p_value") is not None and v["p_value"] < 0.05]
        neg = [p for p in sig if (paths[p].get("beta") or 0) < 0]
        lines.append(f"結構模型：{len(sig)} / {len(paths)} 條路徑顯著" + (f"，其中 {'、'.join(neg)} 為負向" if neg else "") + "。")
        nonsig = [p for p in paths if p not in sig]
        if nonsig:
            lines.append(f"未達顯著的路徑：{'、'.join(nonsig)}。")
    opt = bundle.get("optimization")
    if opt:
        became = [e["path"] for e in opt.get("stage_b") or [] if e.get("status") == "success"]
        lines.append(
            "優化搜尋（探索性）："
            + (f"{'、'.join(became)} 在刪除少量品質可疑樣本後達顯著" if became else "沒有路徑因刪除樣本而變顯著")
            + "；此結果不能作為假設成立的證據。"
        )
    return lines


def _r_path_table(T: _Tables, title: str, paths: Dict, bootstrap: Any) -> Block:
    return T(title, ["路徑", "β", "t", "p", "95% CI", "結果"],
             [[p, _num(v.get("beta")), _num(v.get("t_stat"), 2), _p(v.get("p_value")), _ci(v), _sig(v.get("p_value"))]
              for p, v in paths.items()],
             note=f"R/seminr（PLS 演算法），bootstrap {bootstrap} 次。論文數字請以此表為準。")


def _reliability_table(T: _Tables, title: str, rel: Dict) -> Block:
    return T(title, ["構面", "Cronbach's α", "ρA", "CR（ρC）", "AVE"],
             [[c, _num(v.get("cronbach_alpha")), _num(v.get("rho_a")), _num(v.get("composite_reliability")), _num(v.get("ave"))]
              for c, v in rel.items()],
             note="R/seminr。判準：α、CR ≥ 0.70，AVE ≥ 0.50。形成性構面不適用 AVE／α，二階構面的數值描述的是一階構面之間的關係。")


def report_blocks(bundle: Dict[str, Any]) -> List[Block]:
    T = _Tables()
    meta, model = bundle["meta"], bundle["model"]
    before = bundle.get("measurement_before") or {}
    b: List[Block] = [("cover", {
        "title": "問卷診斷與優化分析報告",
        "subtitle": "PLS-SEM 測量模型、結構模型與優化搜尋結果",
        "info": [
            ("資料檔", meta.get("filename") or "—"),
            ("有效樣本數／欄位數", f"{meta.get('rows')} ／ {meta.get('columns')}"),
            ("研究設計宣告", f"#{meta['declaration_id']}（{_short_time(meta.get('declaration_created_at'))}）" if meta.get("declaration_id") else "尚未建立宣告"),
            ("報告產生時間", meta.get("generated_at")),
            ("資料雜湊值（SHA-256）", meta.get("dataset_hash")),
        ],
        "note": "資料雜湊值可確認報告對應哪一份資料；宣告時間是驗證性分析的基準點。",
    })]

    b.append(("summary", {"title": "摘要", "lines": _summary_lines(bundle)}))

    b.append(("h1", "1. 研究模型"))
    b.append(T("構面與題項", ["構面", "題數", "題目"],
               [[c, len(items), "\n".join(_item_label(i) for i in items)] for c, items in model["constructs"].items()]))
    b.append(T("結構路徑（研究假設）", ["依變數", "自變數"], [[dv, "、".join(ivs)] for dv, ivs in model["structural"].items()]))
    extras = []
    if model.get("formative"):
        extras.append(["形成性構面", "、".join(model["formative"])])
    for name, spec in (model.get("higher_order") or {}).items():
        extras.append([f"二階構面 {name}（{'形成性' if spec.get('formative') else '反映性'}）", "、".join(spec.get("dimensions") or [])])
    if model.get("demographics"):
        extras.append(["人口統計／控制變數", "、".join(model["demographics"])])
    if model.get("expected_outcome"):
        extras.append(["研究者的預期結果（僅供對照，不影響計算）", model["expected_outcome"]])
    if extras:
        b.append(T("其他模型設定", ["設定", "內容"], extras))

    b.append(("h1", "2. 資料品質（L1）"))
    dq = bundle.get("data_quality") or {}
    b.append(("p", f"資料品質檢測失敗：{dq['error']}" if dq.get("error") else
              f"使用訊號：{'、'.join(dq.get('signals_used') or [])}；同時符合 {dq.get('min_signals_required')} 個以上訊號的樣本列為建議複查，"
              f"共 {dq.get('flagged_count', 0)} / {dq.get('total_respondents', 0)} 筆。只標記、不刪除，名單見成果資料的「樣本品質」工作表。"))

    b.append(("h1", "3. 測量模型（L2）"))
    r_rel = (bundle.get("r_full") or {}).get("reliability") or {}
    if r_rel:
        b.append(_reliability_table(T, "信度與收斂效度", r_rel))
    b.append(T("題項負荷量偏低（< 0.70）的構面", ["構面", "α", "CR", "AVE", "負荷量 < 0.70 的題項"],
               [[c, _num(v.get("alpha")), _num(v.get("CR")), _num(v.get("AVE")),
                 "；".join(f"{_item_label(i)}（{_num(l)}）" for i, l in (v.get("loadings") or {}).items() if l is not None and l < 0.7) or "—"]
                for c, v in before.items()],
               note="Python 快速版（題項平均近似）。每題負荷量見成果資料的「題項清單」。"))
    if bundle.get("htmt_rows"):
        b.append(T("區別效度（HTMT）", ["構面 A", "構面 B", "HTMT"], [[a, c, _num(v)] for a, c, v in bundle["htmt_rows"]],
                   note="判準：< 0.85（嚴格）或 < 0.90（寬鬆）。構面多時只列出超過 0.85 的配對；形成性構面不適用，已排除。"))
    weights = (bundle.get("r_full_trimmed") or {}).get("weights") or {}
    if weights:
        b.append(T("形成性構面外部權重", ["題項 → 構面", "權重", "p", "結果"],
                   [[_item_label(k.split("->")[0].strip()) + " → " + k.split("->")[-1].strip(), _num(v.get("weight")), _p(v.get("p_value")), _sig(v.get("p_value"))]
                    for k, v in weights.items()],
                   note="形成性構面以權重顯著性與題項 VIF（< 3.3）判斷；權重不顯著的題項應優先依理論定義決定是否保留。"))

    b.append(("h1", "4. 結構模型（L3）"))
    r_paths = bundle.get("r_paths") or {}
    if r_paths:
        b.append(_r_path_table(T, "路徑係數與顯著性", r_paths, bundle.get("r_bootstrap", "—")))
        for note in bundle.get("r_model_notes") or []:
            b.append(("note", note))
    else:
        b.append(("note", bundle.get("r_error") or "R 完整版未執行。"))
    r2 = (bundle.get("r_full") or {}).get("r_squared") or {}
    if r2:
        b.append(T("解釋力（R²）", ["依變數", "R²", "調整後 R²"], [[dv, _num(v.get("r_squared")), _num(v.get("adj_r_squared"))] for dv, v in r2.items()]))
    f2 = (bundle.get("r_full_trimmed") or {}).get("f_squared") or {}
    if f2:
        b.append(T("效果量（f²）", ["前因構面", "依變數", "f²"], [[iv, dv, _num(v)] for iv, cols in f2.items() for dv, v in cols.items()],
                   note="Cohen 判準：0.02 小、0.15 中、0.35 大。"))

    adv = bundle.get("advanced") or {}
    if adv.get("mediation") or adv.get("moderation") or adv.get("ipma"):
        b.append(("h1", "5. 進階分析"))
        if adv.get("mediation"):
            b.append(T("中介（間接效果）", ["路徑", "間接效果", "p", "95% CI", "結果"],
                       [[k, _num(v.get("beta")), _p(v.get("p_value")), _ci(v), _sig(v.get("p_value"))]
                        for k, v in adv["mediation"].items() if not v.get("error")]))
        if adv.get("moderation"):
            b.append(T("調節（交互作用）", ["交互作用項", "β", "p", "95% CI", "結果"],
                       [[k, _num(v.get("beta")), _p(v.get("p_value")), _ci(v), _sig(v.get("p_value"))]
                        for k, v in adv["moderation"].items() if not v.get("error")]))
        if adv.get("ipma"):
            ipma = adv["ipma"]
            b.append(T(f"重要性-表現分析（IPMA，目標：{ipma.get('target_construct')}）", ["前因構面", "重要性（總效果）", "表現（0–100）"],
                       [[c, _num(v.get("importance")), _num(v.get("performance"), 1)] for c, v in (ipma.get("map") or {}).items()],
                       note="優先改善對象為重要性高、表現低的構面；表現以資料中實際觀察到的最小、最大值換算。"))
        b.append(("note", "進階分析取自本資料最近一次的對應分析紀錄。"))

    b.append(("h1", "6. 優化搜尋（L4，探索性）"))
    opt = bundle.get("optimization")
    if not opt:
        b.append(("p", "本次沒有執行優化搜尋。"))
    else:
        b.append(("note", EXPLORATORY_NOTE))
        removed = opt.get("removed_items") or []
        if removed:
            b.append(T("Stage A：刪除的題項", ["構面", "刪除的題項", "說明"],
                       [[r["construct"], "；".join(_item_label(i) for i in r["items"]), r.get("detail", "")] for r in removed],
                       note="刪題至每個構面 AVE ≥ 0.50，每構面至少保留 2 題。"))
        else:
            b.append(("h2", "Stage A：題項刪除"))
            b.append(("p", "所有構面的 AVE 原本就達 0.50，沒有刪除任何題項。"))
        if bundle.get("r_after_reliability"):
            r_before = (bundle.get("r_full") or {}).get("reliability") or {}
            after = bundle["r_after_reliability"]
            b.append(T("刪題前後的信度與收斂效度（R/seminr）", ["構面", "CR（前 → 後）", "AVE（前 → 後）"],
                       [[c, f"{_num((r_before.get(c) or {}).get('composite_reliability'))} → {_num(v.get('composite_reliability'))}",
                         f"{_num((r_before.get(c) or {}).get('ave'))} → {_num(v.get('ave'))}"] for c, v in after.items()]))
        if bundle.get("r_after_paths"):
            b.append(T("刪題前後的路徑（R/seminr）", ["路徑", "β（前 → 後）", "p（前 → 後）"],
                       [[p, f"{_num((r_paths.get(p) or {}).get('beta'))} → {_num(v.get('beta'))}",
                         f"{_p((r_paths.get(p) or {}).get('p_value'))} → {_p(v.get('p_value'))}"] for p, v in bundle["r_after_paths"].items()]))
        b.append(T("Stage B：逐條路徑的樣本排除搜尋", ["路徑", "原始 p", "結果", "刪除樣本數", "搜尋後 β", "搜尋後 p"],
                   [[e.get("path"), _p((r_paths.get(e.get("path")) or {}).get("p_value")) if r_paths else "—",
                     STATUS_TEXT.get(e.get("status"), e.get("status")), e.get("drop_count") or 0,
                     _num(e.get("final_beta")) if e.get("status") == "success" else "—",
                     _p(e.get("final_p")) if e.get("status") == "success" else "—"]
                    for e in opt.get("stage_b") or []],
                   note=f"只刪除同時「Cook's Distance 高」且「被 L1 標記」的樣本，上限 {opt.get('max_drop_ratio', '—')}。"
                        "原始 p 為 R/seminr，搜尋後為 Python 快速版。每條路徑各自搜尋，被刪除的樣本與 Cook's D 見成果資料的「樣本排除紀錄」。"))

    cites = bundle.get("citations") or []
    docs = bundle.get("reference_documents") or []
    if cites or docs:
        b.append(("h1", "7. 文獻依據"))
        if docs:
            b.append(T("上傳的參考文獻", ["檔名", "備註"], [[d.get("filename"), d.get("user_note") or "—"] for d in docs]))
        if cites:
            b.append(T("分析過程中引用的文獻段落", ["問題", "文獻", "頁碼", "引用段落"],
                       [[c["question"], c["filename"], c.get("page") or "—", f"「…{c['excerpt'][:220]}…」"] for c in cites],
                       note="頁碼為 PDF 檔的實際頁序。引用段落取自對話助手回覆中標註的文獻。"))

    b += [("h1", "8. 說明與限制"), ("bullets", [
        "結構模型與信度以 R/seminr（PLS 演算法）結果為準；Python 快速版為近似計算，數字可能略有差異。",
        "bootstrap 的 p 值為抽樣比例，p 值接近 0.05 的路徑結論可能隨抽樣改變，報告時應保守解讀。",
        "「優化搜尋」一節屬探索性分析，不能取代原始模型的驗證性結果。",
        "各步驟的時間與參數見「稽核紀錄附錄」。本報告由系統自動產生，撰寫論文時請自行確認內容與研究脈絡一致。",
    ])]
    # Optional sections (進階分析, 文獻依據) may be absent: number what's left.
    n = 0
    for i, (kind, payload) in enumerate(b):
        if kind == "h1":
            n += 1
            b[i] = ("h1", f"{n}. " + re.sub(r"^\d+\.\s*", "", payload))
    return b


# ─── content: item list (題項定稿清單) ─────────────────────────────────

def item_rows(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    before = bundle.get("measurement_before") or {}
    opt = bundle.get("optimization") or {}
    removed = {i: r for r in opt.get("removed_items") or [] for i in r["items"]}
    rows = []
    for construct, items in bundle["model"]["constructs"].items():
        loadings = (before.get(construct) or {}).get("loadings") or {}
        for item in items:
            loading = loadings.get(item)
            if item in removed:
                status, reason = "刪除（探索性優化）", removed[item].get("detail", "")
            elif loading is not None and loading < 0.7:
                status, reason = "保留（負荷量偏低，建議檢視）", "負荷量 < 0.70，但構面整體信效度達標，未刪除"
            else:
                status, reason = "保留", ""
            rows.append({"構面": construct, "欄位名稱": item, "題目": _item_label(item), "負荷量": loading, "狀態": status, "說明": reason})
    return rows


def item_list_blocks(bundle: Dict[str, Any]) -> List[Block]:
    T = _Tables()
    meta = bundle["meta"]
    rows = item_rows(bundle)
    kept = sum(1 for r in rows if r["狀態"].startswith("保留"))
    flagged = sum(1 for r in rows if "建議檢視" in r["狀態"])
    b: List[Block] = [
        ("header", {"title": "題項定稿清單", "info": [("資料檔", meta.get("filename") or "—"), ("產生時間", meta.get("generated_at"))]}),
        ("summary", {"title": "總覽", "lines": [
            f"共 {len(bundle['model']['constructs'])} 個構面、{len(rows)} 題：保留 {kept} 題（其中 {flagged} 題負荷量偏低、建議檢視），刪除 {len(rows) - kept} 題。",
            "刪除建議來自探索性優化，改版前請確認理論定義與原量表。",
            "任何新增或改寫的題目都需要重新施測才能驗證。",
        ]}),
    ]
    for construct in bundle["model"]["constructs"]:
        sub = [r for r in rows if r["構面"] == construct]
        b.append(T(f"構面：{construct}", ["#", "題目", "負荷量", "狀態", "說明"],
                   [[i + 1, r["題目"], _num(r["負荷量"]), r["狀態"], r["說明"] or "—"] for i, r in enumerate(sub)]))
    return b


# ─── content: audit appendix (稽核紀錄附錄) ────────────────────────────

ACTION_LABELS = {
    "upload": "上傳資料", "declare": "建立研究設計宣告", "chat_message": "對話",
    "chat_run_full_pipeline": "快速診斷（L1–L3）", "chat_analyze_data_quality": "資料品質（L1）",
    "chat_analyze_measurement_structural": "測量與結構模型（L2–L3）", "chat_run_seminr_validation": "R 完整版驗證",
    "chat_run_ipma": "IPMA", "optimize_full_search": "優化搜尋（L4）", "upload_reference_document": "上傳文獻",
    "delete_reference_document": "刪除文獻", "export_report_seminr": "匯出時的 R 重算",
    "export_report_seminr_optimized": "匯出時的 R 重算（刪題後模型）",
    "export_report": "匯出分析報告", "export_results": "匯出成果資料", "export_package": "匯出全部成果",
}


def _action_label(action: str) -> str:
    label = ACTION_LABELS.get(action)
    if label:
        return f"{label}\n({action})"
    if action.endswith("_l2_override"):
        return f"略過 L2 關卡（已登記理由）\n({action})"
    return action


def _brief_params(params: Any, limit: int = 160) -> str:
    if not params:
        return "—"
    text = json.dumps(params, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


def audit_blocks(bundle: Dict[str, Any]) -> List[Block]:
    T = _Tables()
    meta = bundle["meta"]
    entries = bundle.get("audit") or []
    n_exp = sum(1 for e in entries if e["is_exploratory"])
    return [
        ("header", {"title": "稽核紀錄附錄", "info": [
            ("資料檔", meta.get("filename") or "—"),
            ("研究設計宣告", f"#{meta.get('declaration_id') or '—'}（{_short_time(meta.get('declaration_created_at'))}）"),
            ("產生時間", meta.get("generated_at")),
            ("資料雜湊值", meta.get("dataset_hash")),
        ]}),
        ("summary", {"title": "說明", "lines": [
            f"共 {len(entries)} 筆紀錄：驗證性 {len(entries) - n_exp} 筆、探索性 {n_exp} 筆。",
            "系統把每一個分析動作寫入只能新增、不能修改的稽核紀錄。",
            "宣告時間之後，凡是為了搜尋顯著性而調整資料或題項的動作都標記為「探索性」，與驗證性分析分開。",
        ]}),
        T("分析步驟紀錄", ["#", "時間（UTC）", "動作", "性質", "主要參數"],
          [[i + 1, e["created_at"][:19].replace("T", " "), _action_label(e["action"]), "探索性" if e["is_exploratory"] else "驗證性",
            _brief_params(e.get("request_params"))] for i, e in enumerate(entries)],
          note="參數過長時已截斷；完整內容保存在系統稽核紀錄中。"),
    ]


# ─── renderers ────────────────────────────────────────────────────────
# One visual language for every document: a deep-teal accent for headings
# and rules, a pale tint behind table headers and summary boxes, numbers
# right-aligned, 「顯著」 in bold and 「不顯著」 in grey.

ACCENT = "1F5A5E"        # headings, cover band, header rules
ACCENT_SOFT = "E3EEEC"   # table header / summary box fill
ZEBRA = "F6F9F8"         # alternate table rows
MUTED = "6B7775"         # notes, captions, page furniture


def _is_numeric_cell(v: Any) -> bool:
    text = str(v).strip()
    if text in ("—", ""):
        return True
    if text.startswith("< ") or text.startswith("["):
        return True
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def _numeric_columns(headers: List[str], rows: List[List[Any]]) -> List[bool]:
    """A column is numeric when every non-empty cell parses as a number,
    "< .001", a confidence interval, or "—" -- those are right-aligned."""
    out = []
    for i in range(len(headers)):
        cells = [r[i] for r in rows if i < len(r)]
        real = [c for c in cells if str(c).strip() not in ("—", "")]
        out.append(bool(real) and all(_is_numeric_cell(c) for c in cells))
    return out


def render_docx(blocks: List[Block], doc_title: str = "") -> bytes:
    from docx import Document
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    accent, muted = RGBColor.from_string(ACCENT), RGBColor.from_string(MUTED)
    doc = Document()
    section = doc.sections[0]
    section.page_height, section.page_width = Cm(29.7), Cm(21.0)
    section.orientation = WD_ORIENT.PORTRAIT
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin, section.bottom_margin = Cm(2.0), Cm(2.0)

    def set_fonts(style_or_run, size=None, bold=None, color=None) -> None:
        font = style_or_run.font
        font.name = "Calibri"
        if size:
            font.size = Pt(size)
        if bold is not None:
            font.bold = bold
        if color is not None:
            font.color.rgb = color
        el = style_or_run.element if hasattr(style_or_run, "element") else style_or_run._element
        el.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Microsoft JhengHei")

    set_fonts(doc.styles["Normal"], size=10.5)
    doc.styles["Normal"].paragraph_format.space_after = Pt(4)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.25
    for name, size in (("Heading 1", 15), ("Heading 2", 12)):
        set_fonts(doc.styles[name], size=size, bold=True, color=accent)
        doc.styles[name].paragraph_format.space_before = Pt(16 if name == "Heading 1" else 10)
        doc.styles[name].paragraph_format.space_after = Pt(6)

    def shade(cell, fill: str) -> None:
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        cell._tc.get_or_add_tcPr().append(shd)

    def borders(table, inner_header_rule: bool = True) -> None:
        """APA: rules above and below the header and below the last row."""
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            if edge in ("top", "bottom"):
                el.set(qn("w:val"), "single")
                el.set(qn("w:sz"), "10")
                el.set(qn("w:color"), ACCENT)
            else:
                el.set(qn("w:val"), "nil")
            b.append(el)
        # Schema order: tblBorders comes before tblLayout / tblLook.
        tbl_pr = table._tbl.tblPr
        anchor = next((c for c in tbl_pr if c.tag in (qn("w:shd"), qn("w:tblLayout"), qn("w:tblCellMar"), qn("w:tblLook"))), None)
        if anchor is not None:
            anchor.addprevious(b)
        else:
            tbl_pr.append(b)
        if inner_header_rule:
            for cell in table.rows[0].cells:
                tcb = OxmlElement("w:tcBorders")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "6")
                bottom.set(qn("w:color"), ACCENT)
                tcb.append(bottom)
                tc_pr = cell._tc.get_or_add_tcPr()
                # Schema order: tcBorders comes before shd.
                shd = tc_pr.find(qn("w:shd"))
                if shd is not None:
                    shd.addprevious(tcb)
                else:
                    tc_pr.append(tcb)

    def cell_text(cell, text: Any, *, bold=False, size=9.5, color=None, align=None) -> None:
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if align:
            p.alignment = align
        run = p.add_run("" if text is None else str(text))
        set_fonts(run, size=size, bold=bold, color=color)

    def fit_width(table, widths_cm: List[float]) -> None:
        """Fix the column widths. Word reads the cell widths, while LibreOffice
        and Pages read the table grid and width, so set all three."""
        table.autofit = False
        tbl_pr = table._tbl.tblPr
        tbl_w = tbl_pr.find(qn("w:tblW"))
        if tbl_w is None:
            tbl_w = OxmlElement("w:tblW")
            tbl_pr.append(tbl_w)
        tbl_w.set(qn("w:type"), "dxa")
        tbl_w.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
        for col, w in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths_cm):
            col.set(qn("w:w"), str(int(w * 567)))
        for row in table.rows:
            for cell, w in zip(row.cells, widths_cm):
                cell.width = Cm(w)

    def footer() -> None:
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lead = p.add_run(f"{doc_title}　·　第 " if doc_title else "第 ")
        set_fonts(lead, size=8.5, color=muted)
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                fld = OxmlElement("w:fldChar")
                fld.set(qn("w:fldCharType"), tag)
                run._r.append(fld)
            else:
                instr = OxmlElement("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = text
                run._r.append(instr)
        set_fonts(run, size=8.5, color=muted)
        tail = p.add_run(" 頁")
        set_fonts(tail, size=8.5, color=muted)

    def info_table(info: List[Tuple[str, Any]]) -> None:
        t = doc.add_table(rows=0, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for k, v in info:
            cells = t.add_row().cells
            cell_text(cells[0], k, bold=True, color=accent)
            cell_text(cells[1], v)
        fit_width(t, [4.5, 12.1])
        borders(t, inner_header_rule=False)

    footer()
    for kind, payload in blocks:
        if kind == "cover":
            for _ in range(5):
                doc.add_paragraph()
            band = doc.add_paragraph()
            set_fonts(band.add_run("SURVEY CO-PILOT"), size=10, bold=True, color=accent)
            title = doc.add_paragraph()
            set_fonts(title.add_run(payload["title"]), size=26, bold=True, color=accent)
            sub = doc.add_paragraph()
            set_fonts(sub.add_run(payload.get("subtitle", "")), size=12, color=muted)
            sub.paragraph_format.space_after = Pt(28)
            info_table(payload["info"])
            if payload.get("note"):
                n = doc.add_paragraph()
                n.paragraph_format.space_before = Pt(8)
                set_fonts(n.add_run(payload["note"]), size=9, color=muted)
            # A new section rather than a page-break run, which some viewers
            # draw as an empty box; the footer carries over.
            doc.add_section(WD_SECTION.NEW_PAGE)
        elif kind == "header":
            title = doc.add_paragraph()
            set_fonts(title.add_run(payload["title"]), size=22, bold=True, color=accent)
            info_table(payload.get("info") or [])
            doc.add_paragraph()
        elif kind == "summary":
            t = doc.add_table(rows=1, cols=1)
            cell = t.rows[0].cells[0]
            shade(cell, ACCENT_SOFT)
            cell_text(cell, payload.get("title", "摘要"), bold=True, size=11, color=accent)
            for line in payload["lines"]:
                p = cell.add_paragraph(style="List Bullet")
                p.paragraph_format.space_after = Pt(2)
                set_fonts(p.add_run(line), size=10)
            fit_width(t, [16.6])
            borders(t, inner_header_rule=False)
            doc.add_paragraph()
        elif kind == "title":
            set_fonts(doc.add_paragraph().add_run(payload), size=22, bold=True, color=accent)
        elif kind in ("h1", "h2"):
            doc.add_heading(payload, level=1 if kind == "h1" else 2)
        elif kind == "p":
            doc.add_paragraph(payload)
        elif kind == "note":
            set_fonts(doc.add_paragraph().add_run(payload), size=9, color=muted)
        elif kind == "bullets":
            for line in payload:
                doc.add_paragraph(line, style="List Bullet")
        elif kind == "table":
            cap = doc.add_paragraph()
            cap.paragraph_format.space_before = Pt(8)
            cap.paragraph_format.keep_with_next = True
            set_fonts(cap.add_run(f"表 {payload['number']}　"), size=10, bold=True, color=accent)
            title_run = cap.add_run(payload["title"])
            set_fonts(title_run, size=10)
            title_run.italic = True
            rows = payload["rows"]
            if not rows:
                set_fonts(doc.add_paragraph().add_run("（沒有資料）"), size=9, color=muted)
                continue
            numeric = _numeric_columns(payload["headers"], rows)
            t = doc.add_table(rows=1, cols=len(payload["headers"]))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, (cell, h) in enumerate(zip(t.rows[0].cells, payload["headers"])):
                shade(cell, ACCENT_SOFT)
                cell_text(cell, h, bold=True, color=accent, align=WD_ALIGN_PARAGRAPH.RIGHT if numeric[i] else None)
            for n_row, r in enumerate(rows):
                cells = t.add_row().cells
                for i, (cell, v) in enumerate(zip(cells, r)):
                    text = "" if v is None else str(v)
                    cell_text(cell, text,
                              bold=text == "顯著",
                              color=muted if text == "不顯著" else None,
                              align=WD_ALIGN_PARAGRAPH.RIGHT if numeric[i] else None)
                    if n_row % 2 == 1:
                        shade(cell, ZEBRA)
            fit_width(t, _column_widths(payload["headers"], rows, 16.6))
            borders(t)
            if payload.get("note"):
                note = doc.add_paragraph()
                note.paragraph_format.space_before = Pt(3)
                lead = note.add_run("註：")
                set_fonts(lead, size=8.5, color=muted)
                lead.italic = True
                set_fonts(note.add_run(payload["note"]), size=8.5, color=muted)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


_PDF_FONT: Optional[str] = None


def _pdf_font() -> str:
    """Register a CJK-capable font for reportlab. reportlab can't embed
    CFF/OpenType fonts (Noto CJK), so look for a TrueType one: PDF_FONT_PATH,
    WenQuanYi Zen Hei (installed in the Docker image), Arial Unicode (macOS).
    Fall back to Adobe's built-in CID font, which viewers substitute."""
    global _PDF_FONT
    if _PDF_FONT:
        return _PDF_FONT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [os.environ.get("PDF_FONT_PATH"), "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                  "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]
    for path in filter(None, candidates):
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont("CJK", path, subfontIndex=0) if path.endswith(".ttc") else TTFont("CJK", path))
                _PDF_FONT = "CJK"
                return _PDF_FONT
            except Exception:
                continue
    pdfmetrics.registerFont(UnicodeCIDFont("MSung-Light"))
    _PDF_FONT = "MSung-Light"
    return _PDF_FONT


def _column_widths(headers: List[str], rows: List[List[Any]], total: float) -> List[float]:
    """Share the width by each column's typical text length (longest line,
    capped), so a short 「構面」 column doesn't take as much room as the
    item wording beside it."""
    def width_units(line: str) -> int:
        # CJK glyphs are about twice as wide as Latin letters and digits.
        return sum(2 if ord(ch) >= 0x2E80 else 1 for ch in line)

    def length(v: Any) -> int:
        return max((width_units(line) for line in str(v if v is not None else "").split("\n")), default=0)
    weights = []
    for i, h in enumerate(headers):
        longest = max([length(h)] + [length(r[i]) for r in rows if i < len(r)])
        weights.append(min(max(longest, 9), 70))
    return [total * w / sum(weights) for w in weights]


def render_pdf(blocks: List[Block], landscape_page: bool = False, doc_title: str = "") -> bytes:
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, ListFlowable, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    font = _pdf_font()
    accent, soft, zebra, muted = (colors.HexColor("#" + c) for c in (ACCENT, ACCENT_SOFT, ZEBRA, MUTED))
    base = ParagraphStyle("base", fontName=font, fontSize=9.5, leading=14.5, wordWrap="CJK")
    st = {
        "cover_band": ParagraphStyle("cb", parent=base, fontSize=10, textColor=accent, spaceAfter=6),
        "cover_title": ParagraphStyle("ct", parent=base, fontSize=26, leading=34, textColor=accent, spaceAfter=8),
        "cover_sub": ParagraphStyle("cs", parent=base, fontSize=12, leading=18, textColor=muted, spaceAfter=26),
        "title": ParagraphStyle("t", parent=base, fontSize=20, leading=27, textColor=accent, spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base, fontSize=14, leading=20, textColor=accent, spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base, fontSize=11.5, leading=16, textColor=accent, spaceBefore=8, spaceAfter=4),
        "p": ParagraphStyle("p", parent=base, spaceAfter=6),
        "note": ParagraphStyle("n", parent=base, fontSize=8.5, leading=12.5, textColor=muted, spaceAfter=6),
        "cap": ParagraphStyle("cap", parent=base, fontSize=10, leading=14, spaceBefore=10, spaceAfter=4),
        "cell": ParagraphStyle("c", parent=base, fontSize=8.8, leading=12),
        "cell_r": ParagraphStyle("cr", parent=base, fontSize=8.8, leading=12, alignment=TA_RIGHT),
        "head": ParagraphStyle("h", parent=base, fontSize=8.8, leading=12, textColor=accent),
        "head_r": ParagraphStyle("hr", parent=base, fontSize=8.8, leading=12, textColor=accent, alignment=TA_RIGHT),
        "box_title": ParagraphStyle("bt", parent=base, fontSize=11, leading=16, textColor=accent, spaceAfter=4),
        "info_k": ParagraphStyle("ik", parent=base, textColor=accent),
    }
    pagesize = landscape(A4) if landscape_page else A4
    margin = 18 * mm
    width = pagesize[0] - 2 * margin

    def para(text: Any, style: str) -> Paragraph:
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), st[style])

    def info_table(info: List[Tuple[str, Any]]) -> Table:
        t = Table([[para(k, "info_k"), para(v, "p")] for k, v in info], colWidths=[width * 0.28, width * 0.72])
        t.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 1.2, accent), ("LINEBELOW", (0, -1), (-1, -1), 1.2, accent),
            ("LINEBELOW", (0, 0), (-1, -2), 0.3, soft),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    story: List[Any] = []
    for kind, payload in blocks:
        if kind == "cover":
            story += [Spacer(1, 55 * mm), para("SURVEY CO-PILOT", "cover_band"), para(payload["title"], "cover_title"),
                      para(payload.get("subtitle", ""), "cover_sub"), info_table(payload["info"])]
            if payload.get("note"):
                story += [Spacer(1, 6), para(payload["note"], "note")]
            story.append(PageBreak())
        elif kind == "header":
            story += [para(payload["title"], "title"), info_table(payload.get("info") or []), Spacer(1, 10)]
        elif kind == "summary":
            inner = [para(payload.get("title", "摘要"), "box_title"),
                     ListFlowable([para(line, "p") for line in payload["lines"]], bulletType="bullet", start="•",
                                  leftIndent=10, bulletColor=accent)]
            box = Table([[inner]], colWidths=[width])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), soft), ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]))
            story += [box, Spacer(1, 10)]
        elif kind in ("title", "h1", "h2", "p", "note"):
            story.append(para(payload, kind))
        elif kind == "bullets":
            story.append(ListFlowable([para(line, "p") for line in payload], bulletType="bullet", start="•",
                                      leftIndent=12, bulletColor=accent))
        elif kind == "table":
            caption = Paragraph(f'<font color="#{ACCENT}">表 {payload["number"]}</font>　<i>{escape(payload["title"])}</i>', st["cap"])
            rows = payload["rows"]
            if not rows:
                story += [caption, para("（沒有資料）", "note")]
                continue
            numeric = _numeric_columns(payload["headers"], rows)

            def cell(v: Any, i: int) -> Paragraph:
                text = "" if v is None else str(v)
                style = "cell_r" if numeric[i] else "cell"
                if text == "顯著":
                    return Paragraph(f"<b>{escape(text)}</b>", st[style])
                if text == "不顯著":
                    return Paragraph(f'<font color="#{MUTED}">{escape(text)}</font>', st[style])
                return para(text, style)

            data = [[para(h, "head_r" if numeric[i] else "head") for i, h in enumerate(payload["headers"])]]
            data += [[cell(v, i) for i, v in enumerate(r)] for r in rows]
            t = Table(data, colWidths=_column_widths(payload["headers"], rows, width), repeatRows=1)
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), soft),
                ("LINEABOVE", (0, 0), (-1, 0), 1.2, accent),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, accent),
                ("LINEBELOW", (0, -1), (-1, -1), 1.2, accent),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
            style += [("BACKGROUND", (0, r), (-1, r), zebra) for r in range(2, len(data), 2)]
            t.setStyle(TableStyle(style))
            parts = [caption, t]
            if payload.get("note"):
                parts.append(Paragraph(f'<i>註：</i>{escape(payload["note"])}', st["note"]))
            # Keep short tables with their caption and note; long ones may split.
            story.append(KeepTogether(parts) if len(rows) <= 15 else parts[0])
            if len(rows) > 15:
                story += parts[1:]
            story.append(Spacer(1, 4))

    def furniture(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(muted)
        canvas.setStrokeColor(soft)
        if doc.page > 1 or not any(k == "cover" for k, _ in blocks):
            canvas.line(margin, pagesize[1] - 12 * mm, pagesize[0] - margin, pagesize[1] - 12 * mm)
            canvas.drawString(margin, pagesize[1] - 10 * mm, doc_title)
        canvas.drawRightString(pagesize[0] - margin, 10 * mm, f"第 {doc.page} 頁")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=pagesize, leftMargin=margin, rightMargin=margin,
                      topMargin=18 * mm, bottomMargin=18 * mm, title=doc_title, author="Survey Co-Pilot").build(
        story, onFirstPage=furniture, onLaterPages=furniture)
    return buf.getvalue()


# ─── Excel workbook ───────────────────────────────────────────────────

def build_results_xlsx(bundle: Dict[str, Any], df: pd.DataFrame) -> bytes:
    model = bundle["model"]
    dq = bundle.get("data_quality") or {}
    opt = bundle.get("optimization") or {}

    flagged = {r["index"]: r for r in dq.get("respondents") or [] if r.get("recommend_review")}
    excluded: Dict[Any, List[str]] = {}
    for e in opt.get("stage_b") or []:
        for idx in e.get("dropped_indices") or []:
            excluded.setdefault(idx, []).append(e.get("path"))

    original = df.copy()
    original.insert(0, "原始檔案列號", [_file_row(idx) for idx in df.index])
    original["L1建議複查"] = ["是" if idx in flagged else "" for idx in df.index]
    original["優化搜尋中被排除（路徑）"] = ["；".join(excluded.get(idx, [])) for idx in df.index]

    removed_items = {i for r in opt.get("removed_items") or [] for i in r["items"]}
    quality_rows = [{
        "原始檔案列號": _file_row(r["index"]), "資料索引": r["index"],
        "觸發訊號": "、".join(r.get("signals_triggered") or []), "訊號數": r.get("signal_count"),
        "建議複查": "是" if r.get("recommend_review") else "",
    } for r in dq.get("respondents") or [] if r.get("signal_count")]

    exclusion_rows = []
    for e in opt.get("stage_b") or []:
        cooks = e.get("dropped_cooks_d") or {}
        for idx in e.get("dropped_indices") or []:
            r = flagged.get(idx) or {}
            exclusion_rows.append({
                "路徑": e.get("path"), "原始檔案列號": _file_row(idx), "資料索引": idx,
                "Cook's D（該路徑迴歸）": cooks.get(idx, cooks.get(str(idx))),
                "L1 觸發訊號": "、".join(r.get("signals_triggered") or []),
                "該路徑搜尋後 p": e.get("final_p"),
            })

    higher_order = model.get("higher_order") or {}
    construct_rows = [{
        "構面": c, "題數": len(items), "欄位名稱": "；".join(items),
        "測量方式": "形成性" if c in (model.get("formative") or []) else "反映性",
        "所屬二階構面": "、".join(n for n, s in higher_order.items() if c in (s.get("dimensions") or [])),
    } for c, items in model["constructs"].items()]
    construct_rows += [{"構面": n, "題數": 0, "欄位名稱": "（由一階構面組成）",
                        "測量方式": f"二階（{'形成性' if s.get('formative') else '反映性'}）",
                        "所屬二階構面": "一階構面：" + "、".join(s.get("dimensions") or [])} for n, s in higher_order.items()]

    sm_rows = [{"dependent": dv, "independent": iv} for dv, ivs in model["structural"].items() for iv in ivs]
    readme = pd.DataFrame({"說明": [
        f"資料檔：{bundle['meta'].get('filename')}　資料雜湊值：{bundle['meta'].get('dataset_hash')}",
        f"研究設計宣告：#{bundle['meta'].get('declaration_id')}　產生時間：{bundle['meta'].get('generated_at')}",
        "「原始資料」：上傳時的資料（已排除有缺值的列），標記 L1 建議複查與優化搜尋中被排除的樣本。原始資料沒有被修改。",
        "「優化後資料」：刪除 Stage A 移除的題項欄位（只有刪過題時才會出現）；樣本沒有刪除，因為每條路徑排除的樣本不同。",
        "「構面對照」：構面、題項欄位、反映性／形成性、所屬二階構面。",
        "「題項清單」：每一題的負荷量與保留／刪除狀態及原因。",
        "「樣本品質」：L1 多訊號偵測結果（只列出至少觸發一個訊號的樣本）。",
        "「樣本排除紀錄」：優化搜尋中每條路徑排除了哪些樣本，以及 Cook's D 與 L1 訊號（排除需同時具備兩者）。",
        "「structural_model」：結構路徑；把「優化後資料」（或「原始資料」去掉標記欄）和這個工作表另存成 .xlsx，即可重新上傳系統或匯入 SmartPLS。",
        EXPLORATORY_NOTE,
    ]})

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        readme.to_excel(w, sheet_name="說明", index=False)
        original.to_excel(w, sheet_name="原始資料", index=False)
        if removed_items:
            df.drop(columns=sorted(removed_items)).to_excel(w, sheet_name="優化後資料", index=False)
        pd.DataFrame(construct_rows).to_excel(w, sheet_name="構面對照", index=False)
        pd.DataFrame(item_rows(bundle)).to_excel(w, sheet_name="題項清單", index=False)
        pd.DataFrame(quality_rows or [{"說明": "沒有任何樣本觸發品質訊號"}]).to_excel(w, sheet_name="樣本品質", index=False)
        pd.DataFrame(exclusion_rows or [{"說明": "沒有執行優化搜尋，或沒有任何路徑透過排除樣本達到顯著"}]).to_excel(w, sheet_name="樣本排除紀錄", index=False)
        pd.DataFrame(sm_rows, columns=["dependent", "independent"]).to_excel(w, sheet_name="structural_model", index=False)
        _style_workbook(w.book)
    return buf.getvalue()


def _style_workbook(wb) -> None:
    """Make every sheet readable as-is: accent header row, frozen header and
    filter, widths from content (CJK counted double), 3-decimal numbers,
    and row tints for what needs attention (flagged / excluded / removed)."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    head_fill = PatternFill("solid", fgColor=ACCENT)
    head_font = Font(bold=True, color="FFFFFF")
    tints = {"review": PatternFill("solid", fgColor="FFF4D6"), "excluded": PatternFill("solid", fgColor="FBE3E1"),
             "removed": PatternFill("solid", fgColor="FBE3E1"), "check": PatternFill("solid", fgColor="FFF4D6")}

    def units(v) -> int:
        return sum(2 if ord(ch) >= 0x2E80 else 1 for ch in str(v if v is not None else ""))

    for ws in wb.worksheets:
        ws.sheet_properties.tabColor = ACCENT if ws.title in ("說明", "原始資料") else "9DB8B5"
        header = [c.value for c in ws[1]]
        for c in ws[1]:
            c.fill, c.font = head_fill, head_font
            c.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 22
        ws.freeze_panes = "A2"
        if ws.max_row > 1 and ws.title != "說明":
            ws.auto_filter.ref = ws.dimensions
        for idx, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 400)), start=1):
            width = max(units(c.value) for c in col) + 2
            ws.column_dimensions[get_column_letter(idx)].width = min(max(width, 8), 60 if ws.title != "說明" else 120)
            for c in col[1:]:
                if isinstance(c.value, float):
                    c.number_format = "0.000"
                if units(c.value) > 60:
                    c.alignment = Alignment(wrap_text=True, vertical="top")

        def tint_rows(column: str, test, fill) -> None:
            if column not in header:
                return
            j = header.index(column) + 1
            for r in range(2, ws.max_row + 1):
                if test(ws.cell(r, j).value):
                    for c in ws[r]:
                        c.fill = fill

        if ws.title == "原始資料":
            tint_rows("L1建議複查", lambda v: v == "是", tints["review"])
            tint_rows("優化搜尋中被排除（路徑）", lambda v: bool(v), tints["excluded"])
        elif ws.title == "題項清單":
            tint_rows("狀態", lambda v: isinstance(v, str) and v.startswith("刪除"), tints["removed"])
            tint_rows("狀態", lambda v: isinstance(v, str) and "建議檢視" in v, tints["check"])
        elif ws.title == "樣本品質":
            tint_rows("建議複查", lambda v: v == "是", tints["review"])


# ─── public builders ──────────────────────────────────────────────────

def build_report_docx(bundle: Dict[str, Any]) -> bytes:
    return render_docx(report_blocks(bundle), doc_title="問卷診斷與優化分析報告")


def build_report_pdf(bundle: Dict[str, Any]) -> bytes:
    return render_pdf(report_blocks(bundle), doc_title="問卷診斷與優化分析報告")


def build_item_list_docx(bundle: Dict[str, Any]) -> bytes:
    return render_docx(item_list_blocks(bundle), doc_title="題項定稿清單")


def build_audit_pdf(bundle: Dict[str, Any]) -> bytes:
    return render_pdf(audit_blocks(bundle), landscape_page=True, doc_title="稽核紀錄附錄")


PACKAGE_FILES = [
    ("分析報告.docx", build_report_docx),
    ("分析報告.pdf", build_report_pdf),
    ("題項定稿清單.docx", build_item_list_docx),
    ("稽核紀錄附錄.pdf", build_audit_pdf),
]


def build_package_zip(bundle: Dict[str, Any], df: pd.DataFrame) -> bytes:
    """All deliverables in one zip (one R run for all of them)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, build in PACKAGE_FILES:
            z.writestr(name, build(bundle))
        z.writestr("分析成果資料.xlsx", build_results_xlsx(bundle, df))
    return buf.getvalue()
