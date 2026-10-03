# -*- coding: utf-8 -*-
"""
Downloadable deliverables for an analysis: a Word report and an Excel
results workbook.

Everything here is pure document assembly over an already-computed
"bundle" dict (built by build_export_bundle in app/main.py) -- no
statistics are computed in this module, so every number in the files is
one the analysis endpoints produced. Two rules carry over from the rest
of the system:
- the original data is never modified: optimized versions are separate
  sheets, and excluded respondents are listed with their reasons, not
  silently dropped;
- confirmatory and exploratory results are kept apart and labelled
  (anything from the L4 optimization search is exploratory).
"""
import io
import numbers
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

EXPLORATORY_NOTE = (
    "以下為探索性分析結果：路徑是在看過資料後，透過刪除題項或少量樣本搜尋而得，"
    "不能作為研究假設成立的證據；寫入論文時需註明為探索性，並同時報告原始（未優化）結果。"
)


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


def _item_label(item: str) -> str:
    """「信任 - 我相信…」 -> 「我相信…」; code-style headers stay as they are."""
    return item.split(" - ", 1)[1].strip() if " - " in item else item


# ─── Word report ──────────────────────────────────────────────────────

def build_report_docx(bundle: Dict[str, Any]) -> bytes:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    # East Asian text needs its own font slot or Word falls back per glyph.
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")

    def heading(text: str, level: int = 1) -> None:
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.name = "Calibri"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")

    def para(text: str, italic: bool = False) -> None:
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.italic = italic

    def table(headers: List[str], rows: List[List[Any]], note: Optional[str] = None) -> None:
        if not rows:
            para("（沒有資料）", italic=True)
            return
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        for cell, h in zip(t.rows[0].cells, headers):
            cell.text = str(h)
            for run in cell.paragraphs[0].runs:
                run.bold = True
        for r in rows:
            cells = t.add_row().cells
            for cell, v in zip(cells, r):
                cell.text = "" if v is None else str(v)
        if note:
            para(note, italic=True)
        doc.add_paragraph()

    meta = bundle["meta"]
    model = bundle["model"]

    doc.add_heading("問卷診斷與優化分析報告", level=0)
    table(["項目", "內容"], [
        ["資料檔", meta.get("filename") or "—"],
        ["有效樣本數", meta.get("rows")],
        ["欄位數", meta.get("columns")],
        ["資料雜湊值（SHA-256）", meta.get("dataset_hash")],
        ["研究設計宣告", f"#{meta['declaration_id']}（{meta.get('declaration_created_at') or '—'}）" if meta.get("declaration_id") else "—（尚未建立宣告）"],
        ["報告產生時間", meta.get("generated_at")],
    ], note="資料雜湊值可用來確認報告對應的是哪一份資料；宣告時間是驗證性分析的基準點。")

    heading("1. 研究模型")
    table(
        ["構面", "題數", "題項"],
        [[c, len(items), "\n".join(_item_label(i) for i in items)] for c, items in model["constructs"].items()],
    )
    table(
        ["依變數", "自變數"],
        [[dv, "、".join(ivs)] for dv, ivs in model["structural"].items()],
    )
    extras = []
    if model.get("formative"):
        extras.append(["形成性構面", "、".join(model["formative"])])
    for name, spec in (model.get("higher_order") or {}).items():
        kind = "形成性" if spec.get("formative") else "反映性"
        extras.append([f"二階構面 {name}（{kind}）", "、".join(spec.get("dimensions") or [])])
    if model.get("demographics"):
        extras.append(["人口統計／控制變數", "、".join(model["demographics"])])
    if model.get("expected_outcome"):
        extras.append(["研究者的預期結果", model["expected_outcome"]])
    if extras:
        table(["設定", "內容"], extras)

    heading("2. 資料品質（L1）")
    dq = bundle.get("data_quality") or {}
    if dq.get("error"):
        para(f"資料品質檢測失敗：{dq['error']}", italic=True)
    else:
        para(
            f"使用訊號：{'、'.join(dq.get('signals_used') or [])}；同時符合 {dq.get('min_signals_required')} 個以上訊號的樣本列為建議複查。"
            f"共 {dq.get('flagged_count', 0)} / {dq.get('total_respondents', 0)} 筆。只標記、不刪除，完整名單見 Excel 的「樣本品質」工作表。"
        )

    heading("3. 測量模型（L2）")
    r_rel = (bundle.get("r_full") or {}).get("reliability") or {}
    if r_rel:
        table(
            ["構面", "Cronbach's α", "ρA", "CR（ρC）", "AVE"],
            [[c, _num(v.get("cronbach_alpha")), _num(v.get("rho_a")), _num(v.get("composite_reliability")), _num(v.get("ave"))]
             for c, v in r_rel.items()],
            note="來源：R/seminr（PLS 演算法）。判準：α、CR ≥ 0.70，AVE ≥ 0.50。形成性與二階構面不適用 AVE／α 判準。",
        )
    before = bundle.get("measurement_before") or {}
    table(
        ["構面", "α", "CR", "AVE", "負荷量 < 0.70 的題項"],
        [[c, _num(v.get("alpha")), _num(v.get("CR")), _num(v.get("AVE")),
          "；".join(f"{_item_label(i)}（{_num(l)}）" for i, l in (v.get("loadings") or {}).items() if l is not None and l < 0.7) or "—"]
         for c, v in before.items()],
        note="來源：Python 快速版（題項平均近似）。題項負荷量見 Excel 的「題項清單」工作表。",
    )
    htmt = bundle.get("htmt_rows") or []
    if htmt:
        heading("區別效度（HTMT）", level=2)
        table(["構面 A", "構面 B", "HTMT"], [[a, b, _num(v)] for a, b, v in htmt],
              note="判準：< 0.85（嚴格）或 < 0.90（寬鬆）。形成性構面不適用 HTMT，已排除。")

    heading("4. 結構模型（L3）")
    r_paths = bundle.get("r_paths") or {}
    if r_paths:
        table(
            ["路徑", "β", "t", "p", "95% CI", "結果"],
            [[path, _num(v.get("beta")), _num(v.get("t_stat"), 2), _p(v.get("p_value")),
              f"[{_num(v.get('ci_2_5'))}, {_num(v.get('ci_97_5'))}]", _sig(v.get("p_value"))]
             for path, v in r_paths.items()],
            note=f"來源：R/seminr，bootstrap {bundle.get('r_bootstrap', '—')} 次。論文數字請以此表為準。",
        )
        for note in bundle.get("r_model_notes") or []:
            para(note, italic=True)
    else:
        para(bundle.get("r_error") or "R 完整版未執行，以下僅有 Python 快速版結果。", italic=True)
    r2 = (bundle.get("r_full") or {}).get("r_squared") or {}
    if r2:
        table(["依變數", "R²", "調整後 R²"], [[dv, _num(v.get("r_squared")), _num(v.get("adj_r_squared"))] for dv, v in r2.items()])
    f2 = (bundle.get("r_full_trimmed") or {}).get("f_squared") or {}
    if f2:
        table(["前因構面", "依變數", "f²"], [[iv, dv, _num(v)] for iv, cols in f2.items() for dv, v in cols.items()],
              note="Cohen 判準：0.02 小、0.15 中、0.35 大。")

    adv = bundle.get("advanced") or {}
    if adv.get("mediation") or adv.get("moderation") or adv.get("ipma"):
        heading("5. 進階分析")
        if adv.get("mediation"):
            heading("中介（間接效果）", level=2)
            table(["路徑", "間接效果", "p", "95% CI", "結果"],
                  [[k, _num(v.get("beta")), _p(v.get("p_value")), f"[{_num(v.get('ci_2_5'))}, {_num(v.get('ci_97_5'))}]", _sig(v.get("p_value"))]
                   for k, v in adv["mediation"].items() if not v.get("error")])
        if adv.get("moderation"):
            heading("調節（交互作用）", level=2)
            table(["交互作用項", "β", "p", "95% CI", "結果"],
                  [[k, _num(v.get("beta")), _p(v.get("p_value")), f"[{_num(v.get('ci_2_5'))}, {_num(v.get('ci_97_5'))}]", _sig(v.get("p_value"))]
                   for k, v in adv["moderation"].items() if not v.get("error")])
        if adv.get("ipma"):
            ipma = adv["ipma"]
            heading(f"重要性-表現分析（IPMA，目標：{ipma.get('target_construct')}）", level=2)
            table(["前因構面", "重要性（總效果）", "表現（0–100）"],
                  [[c, _num(v.get("importance")), _num(v.get("performance"), 1)] for c, v in (ipma.get("map") or {}).items()],
                  note="優先改善對象為重要性高、表現低的構面；表現以資料中實際觀察到的最小、最大值換算。")
        para("進階分析取自本資料最近一次的對應分析紀錄。", italic=True)

    opt = bundle.get("optimization")
    heading("6. 優化搜尋（L4，探索性）")
    if not opt:
        para("本次沒有執行優化搜尋。")
    else:
        para(EXPLORATORY_NOTE, italic=True)
        removed = opt.get("removed_items") or []
        table(["構面", "刪除的題項", "說明"],
              [[r["construct"], "；".join(_item_label(i) for i in r["items"]), r.get("detail", "")] for r in removed],
              note="Stage A：刪題至每個構面 AVE ≥ 0.50（每構面至少保留 2 題）。")
        after = opt.get("measurement_after") or {}
        if after:
            table(["構面", "α（前 → 後）", "CR（前 → 後）", "AVE（前 → 後）"],
                  [[c, f"{_num(before.get(c, {}).get('alpha'))} → {_num(v.get('alpha'))}",
                    f"{_num(before.get(c, {}).get('CR'))} → {_num(v.get('CR'))}",
                    f"{_num(before.get(c, {}).get('AVE'))} → {_num(v.get('AVE'))}"] for c, v in after.items()])
        status_text = {"already_significant": "原本就顯著（未搜尋）", "success": "刪除樣本後達顯著", "failed": "上限內仍不顯著"}
        table(["路徑", "結果", "刪除樣本數", "最終 p"],
              [[e.get("path"), status_text.get(e.get("status"), e.get("status")), e.get("drop_count") or 0, _p(e.get("final_p"))]
               for e in opt.get("stage_b") or []],
              note=f"Stage B：只刪除同時被 L1 標記的樣本，上限 {opt.get('max_drop_ratio', '—')}。被刪除的樣本與原因見 Excel 的「樣本排除紀錄」。")

    heading("7. 分析紀錄（稽核附錄）")
    table(["時間（UTC）", "動作", "性質"],
          [[e["created_at"][:19].replace("T", " "), e["action"], "探索性" if e["is_exploratory"] else "驗證性"]
           for e in bundle.get("audit") or []],
          note="完整參數與結果保存在系統的稽核紀錄（只能新增、不能修改）。")

    heading("8. 說明與限制")
    for line in [
        "結構模型與信度以 R/seminr（PLS 演算法）結果為準；Python 快速版為近似計算，數字可能略有差異。",
        "bootstrap 的 p 值為抽樣比例，p 值接近 0.05 的路徑結論可能隨抽樣改變，報告時應保守解讀。",
        "優化搜尋（第 6 節）屬探索性分析，不能取代原始模型的驗證性結果。",
        "本報告由系統自動產生；論文撰寫時請自行確認各表格內容與研究脈絡一致。",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ─── Excel workbook ───────────────────────────────────────────────────

def _file_row(idx: Any) -> Optional[int]:
    """Row number in the uploaded file (header = row 1). load_data's dropna()
    keeps the original index labels, so label + 2 points at the same row
    even when incomplete rows were removed."""
    if isinstance(idx, numbers.Integral) or (isinstance(idx, str) and idx.isdigit()):
        return int(idx) + 2
    return None


def build_results_xlsx(bundle: Dict[str, Any], df: pd.DataFrame) -> bytes:
    model = bundle["model"]
    dq = bundle.get("data_quality") or {}
    opt = bundle.get("optimization") or {}
    before = bundle.get("measurement_before") or {}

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
    item_rows = []
    for construct, items in model["constructs"].items():
        loadings = (before.get(construct) or {}).get("loadings") or {}
        removal = next((r for r in opt.get("removed_items") or [] if r["construct"] == construct), None)
        for item in items:
            item_rows.append({
                "構面": construct,
                "欄位名稱": item,
                "題目": _item_label(item),
                "負荷量": loadings.get(item),
                "狀態": "刪除（探索性優化）" if item in removed_items else "保留",
                "說明": (removal or {}).get("detail", "") if item in removed_items else "",
            })

    quality_rows = [{
        "原始檔案列號": _file_row(r["index"]),
        "資料索引": r["index"],
        "觸發訊號": "、".join(r.get("signals_triggered") or []),
        "訊號數": r.get("signal_count"),
        "建議複查": "是" if r.get("recommend_review") else "",
    } for r in dq.get("respondents") or [] if r.get("signal_count")]

    exclusion_rows = []
    for e in opt.get("stage_b") or []:
        for idx in e.get("dropped_indices") or []:
            r = flagged.get(idx) or {}
            exclusion_rows.append({
                "路徑": e.get("path"),
                "原始檔案列號": _file_row(idx),
                "資料索引": idx,
                "L1 觸發訊號": "、".join(r.get("signals_triggered") or []),
                "該路徑最終 p": e.get("final_p"),
            })

    sm_rows = [{"dependent": dv, "independent": iv} for dv, ivs in model["structural"].items() for iv in ivs]
    readme = pd.DataFrame({"說明": [
        f"資料檔：{bundle['meta'].get('filename')}　資料雜湊值：{bundle['meta'].get('dataset_hash')}",
        f"研究設計宣告：#{bundle['meta'].get('declaration_id')}　產生時間：{bundle['meta'].get('generated_at')}",
        "「原始資料」：上傳時的資料（已排除有缺值的列），並標記 L1 建議複查與優化搜尋中被排除的樣本。原始資料沒有被修改。",
        "「優化後資料」：刪除 Stage A 移除的題項欄位；樣本沒有刪除，因為每條路徑排除的樣本不同，請見「樣本排除紀錄」。",
        "「題項清單」：每一題的負荷量與保留／刪除狀態。",
        "「樣本品質」：L1 多訊號偵測結果（只列出至少觸發一個訊號的樣本）。",
        "「樣本排除紀錄」：優化搜尋（探索性）中，每條路徑排除了哪些樣本與原因。",
        "「structural_model」：結構路徑；與「優化後資料」一起另存成 .xlsx 即可重新上傳系統重算。",
        EXPLORATORY_NOTE,
    ]})

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        readme.to_excel(w, sheet_name="說明", index=False)
        original.to_excel(w, sheet_name="原始資料", index=False)
        if removed_items:
            df.drop(columns=sorted(removed_items)).to_excel(w, sheet_name="優化後資料", index=False)
        pd.DataFrame(item_rows).to_excel(w, sheet_name="題項清單", index=False)
        pd.DataFrame(quality_rows or [{"說明": "沒有任何樣本觸發品質訊號"}]).to_excel(w, sheet_name="樣本品質", index=False)
        pd.DataFrame(exclusion_rows or [{"說明": "沒有執行優化搜尋，或沒有排除任何樣本"}]).to_excel(w, sheet_name="樣本排除紀錄", index=False)
        pd.DataFrame(sm_rows, columns=["dependent", "independent"]).to_excel(w, sheet_name="structural_model", index=False)
    return buf.getvalue()


def utc_now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
