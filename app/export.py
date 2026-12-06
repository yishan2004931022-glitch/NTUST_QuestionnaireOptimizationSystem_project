# -*- coding: utf-8 -*-
"""
Downloadable deliverables for an analysis (成果下載):

- 分析報告 (.docx + .pdf)  -- report_blocks()
- 分析成果資料 (.xlsx)      -- build_results_xlsx()
- 題項定稿清單 (.docx)      -- item_list_blocks()
- 稽核紀錄附錄 (.pdf)       -- audit_blocks()
- 對話紀錄 (.pdf)           -- transcript_blocks()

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
    """Numbers tables (表 1, 表 2 ...) or figures (圖 1 ...) in order of appearance, APA style."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self, title: str, headers: List[str], rows: List[List[Any]], note: Optional[str] = None,
                 flags: Optional[set] = None, tints: Optional[Dict[int, str]] = None,
                 width_rows: Optional[List[List[Any]]] = None) -> Block:
        """flags: {(row, col)} cells shown in the warning colour (a value
        that misses its threshold); tints: {row: hex} row backgrounds;
        width_rows: size the columns from these rows instead (so a series
        of tables lines up)."""
        self.n += 1
        return ("table", {"number": self.n, "title": title, "headers": headers, "rows": rows, "note": note,
                          "flags": flags or set(), "tints": tints or {}, "width_rows": width_rows})

    def figure(self, title: str, png: bytes, note: Optional[str] = None) -> Block:
        self.n += 1
        return ("image", {"number": self.n, "title": title, "png": png, "note": note})


# ─── shared assessments ───────────────────────────────────────────────
# What every deliverable says about an item, a construct or a path is
# decided once here, so the report, the item list and the workbook agree.

SIGNAL_LABELS = {
    "mahalanobis": "整體作答型態與多數人差異極大（Mahalanobis 距離）",
    "low_irv": "各題答案幾乎沒有變化（個人作答變異 IRV 過低）",
    "long_string": "連續多題選同一個選項（long string）",
    "fast_response": "作答時間明顯短於其他人",
    "straight_lining": "連續多題選同一個選項，或整份答案完全相同（作答變異過低與連續相同答案合併為一個訊號）",
    "reverse_inconsistent": "反向題答得跟同構面其他題一模一樣（沒注意到題意相反），且 70% 以上題目選同一個答案",
}
SIGNAL_SHORT = {"mahalanobis": "多變量離群", "low_irv": "作答變異過低", "long_string": "連續相同答案", "fast_response": "作答過快",
                "straight_lining": "直線作答", "reverse_inconsistent": "反向題作答不一致"}


def _hypotheses(bundle: Dict[str, Any]) -> List[Tuple[str, str]]:
    """[(H1, "信任 → 態度"), ...] in the R result's order (which already
    reflects higher-order substitution), else the declared order."""
    keys = list((bundle.get("r_paths") or {}).keys()) or [
        f"{iv} → {dv}" for dv, ivs in bundle["model"]["structural"].items() for iv in ivs]
    return [(f"H{i}", k) for i, k in enumerate(keys, 1)]


def _item_codes(constructs: Dict[str, List[str]]) -> Dict[str, str]:
    """Worded headers (「信任 - 我相信…」) get a short code (信任1); code-style
    headers (TRU1) are their own code."""
    return {item: (f"{c}{i}" if " - " in item else item) for c, items in constructs.items() for i, item in enumerate(items, 1)}


def _r_loadings(bundle: Dict[str, Any]) -> Dict[str, float]:
    """Outer loadings from R (one non-zero entry per item row)."""
    out = {}
    for item, row in ((bundle.get("r_full") or {}).get("measurement_loadings") or {}).items():
        vals = [v for v in (row or []) if isinstance(v, (int, float)) and v != 0]
        if vals:
            out[item] = max(vals, key=abs)
    return out


def _item_vifs(bundle: Dict[str, Any]) -> Dict[str, float]:
    vifs = (bundle.get("r_full_trimmed") or {}).get("vif_items") or {}
    return {item: v for items in vifs.values() for item, v in (items or {}).items() if v is not None}


def _rel_ok(v: Dict[str, Any]) -> bool:
    return (v.get("ave") or 0) >= 0.5 and (v.get("composite_reliability") or 0) >= 0.7


def _rel_verdict(v: Dict[str, Any], lang: str = "zh") -> str:
    """Verdict against the table's own criteria (α, ρA, CR ≥ .70; AVE ≥ .50).
    It used to read only CR/AVE, so α .689 showed 「達標」 under a note
    saying α must reach .70."""
    if not _rel_ok(v):
        return "Not met" if lang == "en" else "未達"
    low = [name for name, key in (("α", "cronbach_alpha"), ("ρA", "rho_a")) if v.get(key) is not None and v[key] < 0.7]
    if low:
        return (f"CR and AVE met; {', '.join(low)} below .70" if lang == "en" else f"CR、AVE 達標；{'、'.join(low)} 未達")
    return "Met" if lang == "en" else "達標"


def item_assessment(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per item: loading (R when available, else the fast engine),
    item VIF, and a verdict a questionnaire designer can act on."""
    model = bundle["model"]
    before = bundle.get("measurement_before") or {}
    rel = (bundle.get("r_full") or {}).get("reliability") or {}
    r_load, vifs, codes = _r_loadings(bundle), _item_vifs(bundle), _item_codes(model["constructs"])
    removed = {i: r for r in (bundle.get("optimization") or {}).get("removed_items") or [] for i in r["items"]}
    formative = set(model.get("formative") or [])
    rows = []
    for construct, items in model["constructs"].items():
        py = (before.get(construct) or {}).get("loadings") or {}
        c_rel = rel.get(construct) or {}
        construct_ok = _rel_ok(c_rel) if c_rel else ((before.get(construct) or {}).get("AVE") or 0) >= 0.5
        for item in items:
            loading = r_load.get(item, py.get(item))
            vif = vifs.get(item)
            notes, notes_en = [], []
            if item in removed:
                verdict = "已刪除（探索性優化）"
                notes.append(removed[item].get("detail") or "Stage A 為提高 AVE 而刪除")
                notes_en.append("Removed in Stage A of the optimization search to raise the construct's AVE")
            elif construct in formative:
                verdict = "保留"
                notes.append("形成性構面：依權重與理論定義判斷，不看負荷量")
                notes_en.append("Formative construct: judged by its weight and theoretical definition, not its loading")
            elif loading is None:
                verdict = "保留"
            elif loading < 0.40:
                verdict = "建議刪除"
                notes.append(f"負荷量 {loading:.3f} < 0.40，與構面的關聯很弱")
                notes_en.append(f"Loading {loading:.3f} < 0.40: weakly related to its construct")
            elif loading < 0.70:
                if construct_ok:
                    verdict = "保留・建議檢視措辭"
                    notes.append(f"負荷量 {loading:.3f} 偏低（< 0.70），但構面整體信效度達標；可檢查題意是否與其他題一致")
                    notes_en.append(f"Loading {loading:.3f} is below 0.70, but the construct meets reliability and validity; check that its meaning matches the other items")
                else:
                    verdict = "建議修改或刪除"
                    notes.append(f"負荷量 {loading:.3f} 偏低，且構面 AVE／CR 未達標；修改措辭或刪除可改善構面")
                    notes_en.append(f"Loading {loading:.3f} is low and the construct misses the AVE / CR criteria; rewording or dropping it would improve the construct")
            else:
                verdict = "保留"
            if vif is not None and vif > 5:
                notes.append(f"VIF {vif:.2f} > 5，與同構面的題目高度重疊，可考慮精簡")
                notes_en.append(f"VIF {vif:.2f} > 5: largely overlaps with other items of the construct; consider trimming")
                if verdict == "保留":
                    verdict = "保留・可考慮精簡"
            rows.append({"構面": construct, "代碼": codes[item], "題目": _item_label(item), "欄位名稱": item,
                         "負荷量": loading, "VIF": vif, "判定": verdict, "建議": "；".join(notes),
                         "判定_en": VERDICT_EN.get(verdict, verdict), "建議_en": "; ".join(notes_en)})
    return rows


VERDICT_ATTENTION = ("建議", "已刪除")
VERDICT_EN = {
    "保留": "Keep", "保留・建議檢視措辭": "Keep, review wording", "保留・可考慮精簡": "Keep, consider trimming",
    "建議修改或刪除": "Revise or drop", "建議刪除": "Drop", "已刪除（探索性優化）": "Removed (exploratory optimization)",
}


def _verdict(v: Dict[str, Any]) -> str:
    """支持 only for a significant positive path: a significant negative one
    contradicts the usual (positive) hypothesis, so it's reported as such."""
    if v.get("p_value") is None or v["p_value"] >= 0.05:
        return "不支持"
    return "支持" if (v.get("beta") or 0) > 0 else "顯著（負向）"


def _apa_p(p: Any) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "p = —"
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".", 1)


def _stars(p: Any) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _r2_label(v: Any) -> str:
    if v is None:
        return "—"
    return "強" if v >= 0.75 else "中" if v >= 0.50 else "弱" if v >= 0.25 else "很弱"


def _f2_label(v: Any) -> str:
    if v is None:
        return "—"
    return "大" if v >= 0.35 else "中" if v >= 0.15 else "小" if v >= 0.02 else "無"


def _f2(bundle: Dict[str, Any], iv: str, dv: str) -> Optional[float]:
    return (((bundle.get("r_full_trimmed") or {}).get("f_squared") or {}).get(iv) or {}).get(dv)


def _split_path(path: str) -> Tuple[str, str]:
    iv, _, dv = path.partition(" → ")
    return iv.strip(), dv.strip()


PREDICTIVE_LEVEL_EN = {"高": "High", "中": "Medium", "低": "Low", "缺乏": "None", "缺乏預測相關性": "No predictive relevance"}


def predictive_summary(predictive: Dict[str, Dict], constructs: Dict[str, List[str]],
                       structural: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    """PLSpredict per endogenous construct, judged as Shmueli et al. (2019)
    recommend: every indicator needs Q²predict > 0 (predictive relevance);
    then the share of indicators where PLS has the smaller prediction error
    than the linear-model benchmark gives the level -- all: high, majority:
    medium, minority: low, none: no predictive power. key_target marks the
    final dependent construct(s), which the guidelines focus on."""
    owner = {item: c for c, items in constructs.items() for item in items}
    ivs = {iv for v in structural.values() for iv in v}
    out: Dict[str, Dict[str, Any]] = {}
    for item, v in (predictive or {}).items():
        c = owner.get(item)
        if c is None or v.get("q2predict") is None:
            continue
        d = out.setdefault(c, {"q2": [], "beats": 0, "metrics": set()})
        d["q2"].append(v["q2predict"])
        d["beats"] += 1 if v.get("beats_lm_benchmark") else 0
        d["metrics"].add(v.get("metric") or "RMSE")
    summary = {}
    for c, d in out.items():
        n = len(d["q2"])
        if min(d["q2"]) <= 0:
            level = "缺乏預測相關性"
        elif d["beats"] == n:
            level = "高"
        elif d["beats"] > n / 2:
            level = "中"
        elif d["beats"] > 0:
            level = "低"
        else:
            level = "缺乏"
        summary[c] = {"q2": sum(d["q2"]) / n, "q2_min": min(d["q2"]), "beats": d["beats"], "n": n,
                      "metric": "/".join(sorted(d["metrics"])), "level": level, "key_target": c in structural and c not in ivs}
    return summary


def _q2_by_construct(bundle: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return predictive_summary((bundle.get("r_full_trimmed") or {}).get("predictive") or {},
                              bundle["model"]["constructs"], bundle["model"]["structural"])


def _inner_vifs(bundle: Dict[str, Any]) -> List[Tuple[str, str, float]]:
    return [(dv, iv, v) for dv, cols in ((bundle.get("r_full") or {}).get("vif") or {}).items()
            for iv, v in (cols or {}).items() if v is not None]


def _htmt_matrix(bundle: Dict[str, Any]) -> Tuple[List[str], Dict[Tuple[str, str], float]]:
    htmt = ((bundle.get("r_full") or {}).get("validity") or {}).get("htmt") or {}
    pairs = {(a, b): v for a, cols in htmt.items() for b, v in (cols or {}).items() if v is not None}
    seen: List[str] = []
    for c in list(bundle["model"]["constructs"]) + [x for pair in pairs for x in pair]:
        if c not in seen and any(c in pair for pair in pairs):
            seen.append(c)
    return seen, pairs


def _htmt_value(pairs: Dict[Tuple[str, str], float], a: str, b: str) -> Optional[float]:
    return pairs.get((a, b), pairs.get((b, a)))


def _all_htmt(bundle: Dict[str, Any]) -> List[Tuple[str, str, float]]:
    _, pairs = _htmt_matrix(bundle)
    if pairs:
        return [(a, b, v) for (a, b), v in pairs.items()]
    return [(a, b, v) for a, b, v in bundle.get("htmt_rows") or []]


def _tr(lang: str):
    """t("中文", "English") picks the report language; one code path for both,
    so the two versions can't drift apart."""
    return (lambda zh, en: en) if lang == "en" else (lambda zh, en: zh)


def _join(items, lang: str) -> str:
    return (", " if lang == "en" else "、").join(items)


# Display words for verdicts computed in Chinese (the logic compares the
# Chinese values, so they stay the internal codes).
WORDS_EN = {
    "支持": "Supported", "不支持": "Not supported", "顯著（負向）": "Significant (negative)",
    "顯著": "Significant", "不顯著": "Not significant", "達標": "Met", "未達": "Not met",
    "強": "Substantial", "中": "Moderate", "弱": "Weak", "很弱": "Very weak",
    "大": "large", "小": "small", "無": "none",
    "優先改善": "Improve first", "繼續保持": "Maintain", "次要": "Lower priority", "可能過度投入": "Possible overkill",
}
F2_EN = {"大": "large", "中": "medium", "小": "small", "無": "none"}
STATUS_TEXT_EN = {"already_significant": "Already significant (not searched)", "success": "Significant after removal",
                  "failed": "Still not significant within the cap"}
SIGNAL_SHORT_EN = {"straight_lining": "Straight-lining", "mahalanobis": "Multivariate outlier", "low_irv": "Low response variability",
                   "long_string": "Long string", "fast_response": "Speeding", "reverse_inconsistent": "Reverse-item inconsistency"}
SIGNAL_LABELS_EN = {
    "straight_lining": "The same option for many consecutive items, or the same answer to every item (low variability and long string merged into one signal)",
    "mahalanobis": "Overall response pattern far from the rest (Mahalanobis distance)",
    "low_irv": "Almost no variation across items (low intra-individual response variability)",
    "long_string": "The same option chosen for many consecutive items",
    "fast_response": "Completion time much shorter than others",
    "reverse_inconsistent": "A reverse-worded item answered exactly like the rest of its construct, with 70% or more of all items given one answer",
}
EXPLORATORY_NOTE_EN = (
    "The following results are exploratory: they were obtained after seeing the data, by removing items or a small number "
    "of respondents, and cannot be used as evidence that a hypothesis holds. Label them as exploratory in a paper and "
    "report the original (unoptimized) results alongside them."
)


def _w(word: str, lang: str) -> str:
    return WORDS_EN.get(word, word) if lang == "en" else word


def _sample_rows(bundle: Dict[str, Any], lang: str = "zh") -> Tuple[List[List[Any]], bool]:
    """[變項, 類別, 人數, 百分比] rows, and whether any category is only a code."""
    rows, unlabeled = [], False
    for col, cats in (bundle.get("sample_profile") or {}).items():
        for i, c in enumerate(cats):
            if c["value"] == "mean_sd":
                rows.append([col, "M ± SD" if lang == "en" else "平均數 ± 標準差", c["n"], c["label"]])
                continue
            if c.get("label") is None:
                unlabeled = True
            label = c.get("label") or (f"code {c['value']}" if lang == "en" else f"代碼 {c['value']}")
            rows.append([col if i == 0 else "", label, c["n"], f"{c['pct']:.1f}%"])
    return rows, unlabeled


def _flagged_rows(dq: Dict[str, Any], lang: str = "zh") -> List[List[Any]]:
    """[列號, 觸發的訊號, 離群距離, 最長連續相同, 作答標準差] for each flagged respondent."""
    short = SIGNAL_SHORT_EN if lang == "en" else SIGNAL_SHORT
    rows = []
    for r in dq.get("respondents") or []:
        if not r.get("recommend_review"):
            continue
        v = r.get("values") or {}
        sig = [short.get(x, x) for x in r.get("signals_triggered") or []]
        if r.get("all_identical"):
            sig.insert(0, "All answers identical" if lang == "en" else "整份答案完全相同")
        elif r.get("nearly_identical"):
            sig.insert(0, "Nearly all answers identical (90%+ of items)" if lang == "en" else "幾乎整份答案相同（90% 以上題目）")
        rows.append([_file_row(r["index"]), (", " if lang == "en" else "、").join(dict.fromkeys(sig)),
                     _num(v.get("mahalanobis_d2"), 1), v.get("longest_run", "—"), _num(v.get("irv"), 2)])
    return rows


def _cmv_failures(cmv: Dict[str, Any]) -> List[Tuple[str, float]]:
    return [(c, v) for c, v in (cmv.get("full_collinearity_vif") or {}).items() if v >= 3.3]


def _summary_lines(bundle: Dict[str, Any], lang: str = "zh") -> List[str]:
    t = _tr(lang)
    meta, dq = bundle["meta"], bundle.get("data_quality") or {}
    n_c = len(bundle["model"]["constructs"])
    lines = [t(f"有效樣本 {meta.get('rows')} 筆，{n_c} 個構面。", f"{meta.get('rows')} valid responses, {n_c} constructs.")]
    if dq.get("total_respondents"):
        n = dq.get("flagged_count", 0)
        lines.append(t(f"資料品質：{n} 筆樣本被列為建議複查。",
                       f"Data quality: {n} respondents are flagged for review."))
    excluded = meta.get("excluded") or []
    if excluded:
        lines.append(t(f"依作答品質排除 {len(excluded)} 筆樣本（原始 {meta.get('rows_original')} 筆，分析使用 {meta.get('rows')} 筆）；排除清單與理由見「資料品質」一節。",
                       f"{len(excluded)} respondents were excluded on response quality ({meta.get('rows_original')} uploaded, {meta.get('rows')} analysed); see the data quality section for the list and reasons."))
    rel = (bundle.get("r_full") or {}).get("reliability") or {}
    if rel:
        ok = [c for c, v in rel.items() if _rel_ok(v)]
        # The count includes second-order constructs; say so, or 「7 個構面」
        # above and 「8 / 8」 here read as a contradiction.
        second = [c for c in rel if c in (bundle["model"].get("higher_order") or {})]
        low_alpha = [c for c, v in rel.items() if _rel_ok(v) and (v.get("cronbach_alpha") or 1) < 0.7]
        lines.append(t(f"測量模型：{len(ok)} / {len(rel)} 個構面" + (f"（含二階構面 {'、'.join(second)}）" if second else "")
                       + "的 CR ≥ 0.70 且 AVE ≥ 0.50" + (f"；{'、'.join(low_alpha)} 的 Cronbach's α 低於 0.70" if low_alpha else "") + "。",
                       f"Measurement model: {len(ok)} of {len(rel)} constructs" + (f" (including the second-order {', '.join(second)})" if second else "")
                       + " meet CR ≥ 0.70 and AVE ≥ 0.50" + (f"; Cronbach's α is below 0.70 for {', '.join(low_alpha)}" if low_alpha else "") + "."))
    cmv = bundle.get("cmv") or {}
    if cmv.get("harman_first_factor_pct") is not None:
        fails = _cmv_failures(cmv)
        pct = cmv["harman_first_factor_pct"]
        lines.append(t(f"共同方法變異：Harman 第一因子 {pct:.1f}%（{'< 50%' if cmv.get('harman_ok') else '≥ 50%'}）；"
                       + ("完全共線性 VIF 皆 < 3.3。" if not fails else f"{len(fails)} 個構面的完全共線性 VIF ≥ 3.3（{'、'.join(c for c, _ in fails)}）。"),
                       f"Common method variance: Harman's first factor {pct:.1f}% ({'< 50%' if cmv.get('harman_ok') else '≥ 50%'}); "
                       + ("all full collinearity VIFs < 3.3." if not fails else
                          f"full collinearity VIF ≥ 3.3 for {len(fails)} construct{'s' if len(fails) > 1 else ''} ({', '.join(c for c, _ in fails)}).")))
    over = [(a, b, v) for a, b, v in _all_htmt(bundle) if v >= 0.90]
    if over:
        lines.append(t("區別效度：" + "、".join(f"{a} 與 {b}（HTMT {v:.3f}）" for a, b, v in over) + " 超過 0.90，兩個構面可能測到相近的概念。",
                       "Discriminant validity: " + ", ".join(f"{a} and {b} (HTMT {v:.3f})" for a, b, v in over)
                       + " exceed 0.90; the two constructs may measure similar concepts."))
    paths = bundle.get("r_paths") or {}
    if paths:
        # p can be exactly 0 (no bootstrap draw on the other side of 0): don't
        # let `or` treat it as missing -- that listed 態度 → 使用意向 as not significant.
        sig = [p for p, v in paths.items() if v.get("p_value") is not None and v["p_value"] < 0.05]
        neg = [p for p in sig if (paths[p].get("beta") or 0) < 0]
        lines.append(t(f"結構模型：{len(sig)} / {len(paths)} 條路徑顯著" + (f"，其中 {'、'.join(neg)} 為負向" if neg else "") + "。",
                       f"Structural model: {len(sig)} of {len(paths)} paths are significant"
                       + (f", of which {', '.join(neg)} {'is' if len(neg) == 1 else 'are'} negative" if neg else "") + "."))
        nonsig = [p for p in paths if p not in sig]
        if nonsig:
            lines.append(t(f"未達顯著的路徑：{'、'.join(nonsig)}。", f"Not significant: {', '.join(nonsig)}."))
    opt = bundle.get("optimization")
    if opt:
        became = [e["path"] for e in opt.get("stage_b") or [] if e.get("status") == "success"]
        lines.append(t(
            "優化搜尋（探索性）：" + (f"{'、'.join(became)} 在刪除少量品質可疑樣本後達顯著" if became else "沒有路徑因刪除樣本而變顯著")
            + "；此結果不能作為假設成立的證據。",
            "Optimization search (exploratory): "
            + (f"{', '.join(became)} became significant after removing a few low-quality respondents" if became
               else "no path became significant by removing respondents")
            + "; this is not evidence that a hypothesis holds."))
    return lines


def _action_lines(bundle: Dict[str, Any], lang: str = "zh") -> List[str]:
    """Concrete next steps, most important first."""
    t = _tr(lang)
    out = []
    items = item_assessment(bundle)
    weak = [r for r in items if r["判定"].startswith("建議")]
    review = [r for r in items if r["判定"] == "保留・建議檢視措辭"]
    if weak:
        lst = _join([f"{r['代碼']}（{_num(r['負荷量'])}）" if lang != "en" else f"{r['代碼']} ({_num(r['負荷量'])})" for r in weak], lang)
        out.append(t(f"修改或刪除題目：{lst}。逐題建議見「題項定稿清單」。",
                     f"Revise or drop items: {lst}. See the item list document for item-by-item advice."))
    if review:
        lst = _join([f"{r['代碼']}（{_num(r['負荷量'])}）" if lang != "en" else f"{r['代碼']} ({_num(r['負荷量'])})" for r in review], lang)
        out.append(t(f"檢視措辭：{lst} 負荷量偏低但構面仍達標，下一版問卷可調整措辭，不必刪除。",
                     f"Review wording: {lst} load below 0.70 but their constructs still meet the criteria; reword them in the next version rather than drop them."))
    rel = (bundle.get("r_full") or {}).get("reliability") or {}
    formative = set(bundle["model"].get("formative") or [])
    bad = [c for c, v in rel.items() if c not in formative and not _rel_ok(v)]
    if bad:
        out.append(t(f"信度／收斂效度未達標的構面：{'、'.join(bad)}，先處理其中負荷量最低的題目。",
                     f"Constructs below the reliability / convergent validity criteria: {', '.join(bad)}. Start with their lowest-loading items."))
    over = sorted([(a, b, v) for a, b, v in _all_htmt(bundle) if v >= 0.85], key=lambda x: -x[2])
    if over:
        out.append(t("區別效度：" + "、".join(f"{a}／{b}（{v:.3f}）" for a, b, v in over)
                     + " 的 HTMT ≥ 0.85。比對兩個構面的題目是否語意重疊；在論文中說明兩者的理論差異，必要時改寫題目或合併構面。",
                     "Discriminant validity: HTMT ≥ 0.85 for " + ", ".join(f"{a} / {b} ({v:.3f})" for a, b, v in over)
                     + ". Check whether their items overlap in meaning, explain the theoretical distinction in the paper, and reword items or merge the constructs if needed."))
    vifs = [(dv, iv, v) for dv, iv, v in _inner_vifs(bundle) if v > 3.3]
    if vifs:
        dvs = sorted({dv for dv, _, _ in vifs})
        out.append(t("共線性：預測「" + "、".join(dvs) + "」的前因構面中，" + "、".join(f"{iv}（VIF {v:.2f}）" for _, iv, v in vifs)
                     + " 超過 3.3。這些前因彼此相關，個別路徑係數（特別是方向相反或不顯著的）需要保守解讀。",
                     "Collinearity: among the predictors of " + ", ".join(dvs) + ", " + ", ".join(f"{iv} (VIF {v:.2f})" for _, iv, v in vifs)
                     + " exceed 3.3. These predictors are correlated, so interpret individual path coefficients (especially reversed or non-significant ones) cautiously."))
    cmv = bundle.get("cmv") or {}
    fails = _cmv_failures(cmv)
    if fails or (cmv and cmv.get("harman_ok") is False):
        lst = _join([f"{c}（{v:.2f}）" if lang != "en" else f"{c} ({v:.2f})" for c, v in fails], lang)
        out.append(t("共同方法變異：" + (f"完全共線性 VIF ≥ 3.3 的構面有 {lst}；" if fails else "")
                     + ("Harman 第一因子 ≥ 50%；" if cmv.get("harman_ok") is False else "")
                     + "可能受共同方法變異或構面之間高度相關影響。在論文的限制中說明，並描述收集資料時採取的程序控制（例如匿名作答、題目順序隨機）。",
                     "Common method variance: " + (f"full collinearity VIF ≥ 3.3 for {lst}; " if fails else "")
                     + ("Harman's first factor ≥ 50%; " if cmv.get("harman_ok") is False else "")
                     + "results may be affected by common method variance or highly correlated constructs. Discuss it as a limitation and describe procedural remedies used during data collection (e.g., anonymity, randomized item order)."))
    paths = bundle.get("r_paths") or {}
    neg = [p for p, v in paths.items() if v.get("p_value") is not None and v["p_value"] < 0.05 and (v.get("beta") or 0) < 0]
    if neg:
        out.append(t(f"負向路徑：{'、'.join(neg)} 顯著為負。若與理論預期方向相反，需要在討論中解釋（例如抑制效果或前因之間的共線性）。",
                     f"Negative paths: {', '.join(neg)} {'is' if len(neg) == 1 else 'are'} significantly negative. If this contradicts the expected direction, discuss it (e.g., suppression or collinearity among predictors)."))
    nonsig = [p for p, v in paths.items() if v.get("p_value") is None or v["p_value"] >= 0.05]
    if nonsig:
        out.append(t(f"不支持的假設：{'、'.join(nonsig)}。請在討論章節說明可能原因（理論情境、樣本特性、測量），不要為了顯著而刪除樣本。",
                     f"Unsupported hypotheses: {', '.join(nonsig)}. Discuss possible reasons (context, sample, measurement) rather than removing respondents to reach significance."))
    border = [p for p, v in paths.items() if v.get("p_value") is not None and 0.04 <= v["p_value"] <= 0.06]
    if border:
        out.append(t(f"臨界結果：{'、'.join(border)} 的 p 值接近 0.05，結論可能隨 bootstrap 抽樣改變，報告時請保守措辭。",
                     f"Borderline results: p for {', '.join(border)} is close to 0.05, so the conclusion may change with bootstrap resampling; report it cautiously."))
    dq = bundle.get("data_quality") or {}
    if dq.get("flagged_count"):
        n = dq["flagged_count"]
        out.append(t(f"複查 {n} 筆品質可疑的樣本（成果資料「樣本品質」工作表）。只有在有作答過程的證據時才排除，並在論文中寫明排除標準。",
                     f"Review the {n} flagged respondents (results workbook, 「樣本品質」 sheet). Exclude them only with evidence from the response process, and state the exclusion criteria in the paper."))
    if not out:
        out.append(t("測量與結構模型都沒有需要處理的問題，可以直接依本報告的表格撰寫結果章節。",
                     "Neither the measurement nor the structural model needs attention; the tables in this report can be used for the results chapter as they are."))
    return out


# ─── content: analysis report ─────────────────────────────────────────

def _result_diagram_png(bundle: Dict[str, Any]) -> Optional[bytes]:
    """Structural model with β (stars) on each arrow and R² in each
    endogenous construct; non-significant paths dashed. None when graphviz
    or R results are unavailable -- the tables carry the same numbers."""
    paths = bundle.get("r_paths") or {}
    if not paths:
        return None
    try:
        import graphviz
    except ImportError:
        return None
    r2 = (bundle.get("r_full") or {}).get("r_squared") or {}
    font = os.environ.get("DIAGRAM_FONT", "Noto Sans CJK TC")
    g = graphviz.Digraph("result")
    g.attr(rankdir="LR", nodesep="0.25", ranksep="1.3", dpi="200", fontname=font, bgcolor="white")
    g.attr("node", shape="box", style="rounded,filled", fontname=font, fontsize="12", color="#" + ACCENT,
           fillcolor="#" + ACCENT_SOFT, fontcolor="#1d2b2a", margin="0.18,0.08", penwidth="1.2")
    g.attr("edge", fontname=font, fontsize="10", arrowsize="0.7")
    nodes = []
    for p in paths:
        for c in _split_path(p):
            if c not in nodes:
                nodes.append(c)
    for c in nodes:
        v = (r2.get(c) or {}).get("r_squared")
        g.node(c, label=f"{c}\nR² = {v:.3f}" if v is not None else c,
               fillcolor="#" + (ACCENT if v is not None else ACCENT_SOFT), fontcolor="white" if v is not None else "#1d2b2a")
    for p, v in paths.items():
        iv, dv = _split_path(p)
        sig = v.get("p_value") is not None and v["p_value"] < 0.05
        g.edge(iv, dv, label=f" {_num(v.get('beta'))}{_stars(v.get('p_value'))} ",
               color="#" + (ACCENT if sig else "A9B4B2"), fontcolor="#" + (ACCENT if sig else MUTED),
               style="solid" if sig else "dashed", penwidth="1.6" if sig else "1.0")
    try:
        return graphviz.Source(g.source).pipe(format="png")
    except Exception:
        return None


def report_blocks(bundle: Dict[str, Any], lang: str = "zh") -> List[Block]:
    t = _tr(lang)
    T, F = _Tables(), _Tables()
    meta, model = bundle["meta"], bundle["model"]
    before = bundle.get("measurement_before") or {}
    r_full = bundle.get("r_full") or {}
    r_paths = bundle.get("r_paths") or {}
    sep = ", " if lang == "en" else "、"
    b: List[Block] = [("cover", {
        "title": t("問卷診斷與優化分析報告", "Questionnaire Diagnosis and Optimization Report"),
        "subtitle": t("PLS-SEM 測量模型、結構模型與優化搜尋結果",
                      "PLS-SEM measurement model, structural model and optimization search"),
        "info": [
            (t("資料檔", "Data file"), meta.get("filename") or "—"),
            (t("有效樣本數／欄位數", "Valid responses / columns"), f"{meta.get('rows')} ／ {meta.get('columns')}" if lang != "en" else f"{meta.get('rows')} / {meta.get('columns')}"),
            (t("研究設計宣告", "Pre-registered design"),
             (f"#{meta['declaration_id']}（{_short_time(meta.get('declaration_created_at'))}）" if lang != "en"
              else f"#{meta['declaration_id']} ({_short_time(meta.get('declaration_created_at'))})") if meta.get("declaration_id")
             else t("尚未建立宣告", "Not declared")),
            (t("報告產生時間", "Generated"), meta.get("generated_at")),
            (t("資料雜湊值（SHA-256）", "Data hash (SHA-256)"), meta.get("dataset_hash")),
        ],
        "note": t("資料雜湊值可確認報告對應哪一份資料；宣告時間是驗證性分析的基準點。",
                  "The data hash identifies exactly which data this report describes; the declaration time separates confirmatory from exploratory analysis."),
    })]

    b.append(("summary", {"title": t("重點結論", "Key findings"), "lines": _summary_lines(bundle, lang)}))
    b.append(("summary", {"title": t("建議下一步", "Recommended next steps"), "lines": _action_lines(bundle, lang), "numbered": True}))

    # 1. model
    b.append(("h1", t("研究模型", "Research model")))
    dvs = set(model["structural"])
    ivs = {iv for v in model["structural"].values() for iv in v}
    formative = set(model.get("formative") or [])

    def role(c: str) -> str:
        if c in dvs and c in ivs:
            return t("中介（內生）", "Mediator (endogenous)")
        if c in dvs:
            return t("內生", "Endogenous")
        return t("外生", "Exogenous") if c in ivs else t("未納入路徑", "Not in any path")
    b.append(T(t("構面設定", "Constructs"), [t("構面", "Construct"), t("角色", "Role"), t("測量方式", "Measurement"), t("題數", "Items")],
               [[c, role(c), t("形成性", "Formative") if c in formative else t("反映性", "Reflective"), len(items)]
                for c, items in model["constructs"].items()]))
    by_user = model.get("removed_by_user") or []
    if by_user:
        grouped: Dict[str, List[str]] = {}
        for r in by_user:
            grouped.setdefault(r.get("construct") or t("（未記錄）", "(not recorded)"), []).append(r["item"])
        b.append(T(t("研究者刪除的題項", "Items removed by the researcher"), [t("原屬構面", "Construct"), t("刪除的題項", "Removed items")],
                   [[c, sep.join(_item_label(i) for i in items)] for c, items in grouped.items()],
                   note=t("在對話中依研究者指示移除；本報告所有信效度與路徑結果都是移除後的模型，原始資料保留在 Excel 的「原始資料」工作表。",
                          "Removed in the chat at the researcher's request; every reliability and path result in this report is for the model without them. "
                          "The full data stays in the workbook's original-data sheet.")))
    after = model.get("changes_after_results") or []
    if after:
        rows_after = []
        for ch in after:
            parts = [(t("新增路徑", "Added paths"), ch.get("added_paths")), (t("刪除路徑", "Removed paths"), ch.get("removed_paths")),
                     (t("題目改分構面", "Items moved"), ch.get("moved_items")), (t("移除題目", "Items removed"), ch.get("removed_items"))]
            what = "；".join(ch.get("exploratory") or []) or "；".join(f"{k}：{sep.join(v)}" for k, v in parts if v)
            rows_after.append([str(ch.get("at", ""))[:16].replace("T", " "), ch.get("source", ""), what,
                               ch.get("reason") or "—"])
        b.append(T(t("看過結果後的修改（探索性）", "Changes made after seeing results (exploratory)"),
                   [t("時間（UTC）", "Time (UTC)"), t("來源", "Source"), t("修改", "Changes"), t("研究者的理由", "Researcher's reason")], rows_after,
                   note=t("這些修改是在看過分析結果之後做的，屬於事後探索；原本宣告的研究假設仍須在論文中全部報告，不能當作事前假設。",
                          "These changes were made after the results were seen and are post hoc; every originally declared hypothesis must still be reported, and none of these may be presented as a priori.")))
    b.append(T(t("研究假設", "Hypotheses"), [t("假設", "Hypothesis"), t("路徑", "Path")], [[h, p] for h, p in _hypotheses(bundle)],
               note=t("假設編號依結構模型的路徑順序自動編排；若論文中已有編號，請對照路徑替換。",
                      "Hypotheses are numbered in the order of the structural paths; renumber them to match your paper if needed.")))
    extras = []
    for name, spec in (model.get("higher_order") or {}).items():
        kind = t("形成性", "formative") if spec.get("formative") else t("反映性", "reflective")
        extras.append([t(f"二階構面 {name}（{kind}）", f"Higher-order construct {name} ({kind})"), sep.join(spec.get("dimensions") or [])])
    if model.get("demographics"):
        extras.append([t("人口統計／控制變數", "Demographic / control variables"), sep.join(model["demographics"])])
    if model.get("expected_outcome"):
        extras.append([t("研究者的預期結果（僅供對照，不影響計算）", "Researcher's expected outcome (for reference only)"),
                       model["expected_outcome"] + (t("（看過分析結果後才記錄，不能當作事前假設）", " (recorded after seeing the results; not an a-priori hypothesis)")
                                                    if model.get("expected_after_results") else "")])
    if extras:
        b.append(T(t("其他模型設定", "Other model settings"), [t("設定", "Setting"), t("內容", "Value")], extras))

    # sample and item descriptives
    sample_rows, unlabeled = _sample_rows(bundle, lang)
    descriptives = bundle.get("item_descriptives") or []
    if sample_rows or descriptives:
        b.append(("h1", t("樣本與題項描述", "Sample and item descriptives")))
    if sample_rows:
        b.append(T(t(f"樣本基本資料（N = {meta.get('rows')}）", f"Sample profile (N = {meta.get('rows')})"),
                   [t("變項", "Variable"), t("類別", "Category"), t("人數", "n"), t("百分比", "%")], sample_rows,
                   note=(t("類別只有數字代碼時，在對話中告訴助手代碼意義（例如「性別 1=男 2=女」），重新產生報告即會顯示類別名稱。",
                           "Categories shown as codes have no labels yet; tell the chat assistant what the codes mean (e.g., 1 = male, 2 = female) and regenerate the report.")
                         if unlabeled else None)))
    if descriptives:
        codes = _item_codes(model["constructs"])
        rows, flags, last = [], set(), None
        for r in descriptives:
            i = len(rows)
            rows.append([r["construct"] if r["construct"] != last else "", codes.get(r["item"], r["item"]),
                         _num(r["mean"], 2), _num(r["sd"], 2), _num(r["skewness"], 2), _num(r["kurtosis"], 2)])
            last = r["construct"]
            if abs(r["skewness"]) > 2:
                flags.add((i, 4))
            if abs(r["kurtosis"]) > 7:
                flags.add((i, 5))
        b.append(T(t("題項描述統計", "Item descriptive statistics"),
                   [t("構面", "Construct"), t("代碼", "Code"), t("平均數", "M"), t("標準差", "SD"), t("偏態", "Skewness"), t("峰度", "Kurtosis")],
                   rows, flags=flags,
                   note=t("題目文字見測量模型的負荷量表。偏態絕對值 > 2 或峰度絕對值 > 7 為明顯非常態（紅字）；PLS-SEM 不要求常態分配，僅供描述。",
                          "Item wording is in the loading table of the measurement model. |Skewness| > 2 or |kurtosis| > 7 indicates marked non-normality (red); PLS-SEM does not assume normality, so this is descriptive only.")))

    # 2. data quality
    b.append(("h1", t("資料品質（L1）", "Data quality (L1)")))
    dq = bundle.get("data_quality") or {}
    if dq.get("error"):
        b.append(("p", t(f"資料品質檢測失敗：{dq['error']}", f"Data quality check failed: {dq['error']}")))
    else:
        n_sig, need = len(dq.get("signals_used") or []), dq.get("min_signals_required")
        flagged, total = dq.get("flagged_count", 0), dq.get("total_respondents", 0)
        share = flagged / max(total or 1, 1)
        crit = dq.get("criteria") or {}
        merged = crit.get("method") == "merged"
        b.append(("p", t(f"以 {n_sig} 種獨立訊號檢查作答品質；" + ("符合任一訊號" if need == 1 else f"同時符合 {need} 個以上訊號")
                         + ("，或整份問卷答案完全相同" if merged else "") + f"的樣本列為建議複查，共 {flagged} / {total} 筆（{share:.1%}）。"
                         "系統只標記；是否排除由研究者依作答品質決定。",
                         f"Response quality was screened with {n_sig} independent signals; respondents meeting " + ("any one" if need == 1 else f"{need} or more")
                         + (", or giving the same answer to every item," if merged else "") + f" were flagged for review: {flagged} of {total} ({share:.1%}). "
                         "Flagging does not remove anyone; exclusion is the researcher's decision based on response quality.")))
        if merged:
            b.append(("note", t(f"判斷標準：多變量離群為 Mahalanobis D² > {crit.get('mahalanobis_threshold')}（χ² 臨界值，α = {crit.get('mahalanobis_alpha')}，{crit.get('n_items')} 題）；"
                                + (f"直線作答為連續 {crit.get('long_string_threshold')} 題以上相同或整份答案相同" if crit.get("straight_lining_judged", True)
                                 else f"題目少於 {crit.get('min_items_straight_lining')} 題，未判斷直線作答")
                                + (f"；作答過快依「{crit.get('time_column')}」欄位最快的 5%" if crit.get("time_column") else "") + "。",
                                f"Criteria: multivariate outlier = Mahalanobis D² > {crit.get('mahalanobis_threshold')} (χ² critical value, α = {crit.get('mahalanobis_alpha')}, {crit.get('n_items')} items); "
                                + (f"straight-lining = {crit.get('long_string_threshold')}+ identical consecutive answers or the same answer to every item" if crit.get("straight_lining_judged", True)
                                 else f"straight-lining was not judged (fewer than {crit.get('min_items_straight_lining')} items)")
                                + (f"; speeding = fastest 5% on 「{crit.get('time_column')}」" if crit.get("time_column") else "") + ".")))
        counts = {s: sum(1 for r in dq.get("respondents") or [] if s in (r.get("signals_triggered") or [])) for s in dq.get("signals_used") or []}
        if counts:
            short, label = (SIGNAL_SHORT_EN, SIGNAL_LABELS_EN) if lang == "en" else (SIGNAL_SHORT, SIGNAL_LABELS)
            b.append(T(t("品質訊號", "Quality signals"), [t("訊號", "Signal"), t("意義", "Meaning"), t("觸發樣本數", "Respondents")],
                       [[short.get(s, s), label.get(s, s), n] for s, n in counts.items()],
                       note=t("單一訊號很常見（例如真心認同而連續選同一個選項），所以要同時觸發多個訊號才建議複查。",
                              "A single signal is common (e.g., genuinely choosing the same option throughout), so only respondents with several signals are flagged.")))
        flagged_rows = _flagged_rows(dq, lang)
        if flagged_rows:
            shown = flagged_rows[:40]
            b.append(T(t("建議複查的樣本", "Respondents flagged for review"),
                       [t("原始檔案列號", "Row in file"), t("原因", "Reason"), t("離群距離 D²", "Mahalanobis D²"),
                        t("最長連續相同題數", "Longest identical run"), t("作答標準差", "Response SD")], shown,
                       note=(t(f"只列出前 40 筆，完整名單見成果資料的「樣本品質」工作表。", "First 40 shown; the full list is in the results workbook.")
                             if len(flagged_rows) > 40 else None)))
    excluded = meta.get("excluded") or []
    if excluded:
        b.append(T(t("依作答品質排除的樣本", "Respondents excluded on response quality"),
                   [t("原始檔案列號", "Row in file"), t("理由", "Reason"), t("品質檢查是否標記", "Flagged by the check"), t("排除時間", "Excluded at"), t("相對宣告", "Relative to declaration")],
                   [[e["file_row"], e.get("reason", ""), t("是", "Yes") if e.get("flagged_by_quality_check") else t("否", "No"),
                     _short_time(e.get("excluded_at")), t("宣告後", "After") if e.get("after_declaration") else t("宣告前", "Before")] for e in excluded],
                   flags={(i, 2) for i, e in enumerate(excluded) if not e.get("flagged_by_quality_check")},
                   note=t(f"原始 {meta.get('rows_original')} 筆，排除後分析使用 {meta.get('rows')} 筆；原始資料沒有被修改。未被品質檢查標記的樣本若被排除（紅字），該步驟已在稽核紀錄中標記為探索性，論文中須說明。",
                          f"{meta.get('rows_original')} uploaded, {meta.get('rows')} analysed after exclusion; the uploaded data was not modified. Excluding a respondent the check did not flag (red) is logged as exploratory and must be reported.")))

    # 3. measurement model
    b.append(("h1", t("測量模型（L2）", "Measurement model (L2)")))
    items = item_assessment(bundle)
    reflective = [r for r in items if r["構面"] not in formative]
    if reflective:
        rows, flags, last = [], set(), None
        for r in reflective:
            i = len(rows)
            rows.append([r["構面"] if r["構面"] != last else "", r["代碼"], r["題目"], _num(r["負荷量"]), _num(r["VIF"], 2)])
            last = r["構面"]
            if r["負荷量"] is not None and r["負荷量"] < 0.70:
                flags.add((i, 3))
            if r["VIF"] is not None and r["VIF"] > 5:
                flags.add((i, 4))
        source = t("R/seminr 外部負荷量", "R/seminr outer loadings") if _r_loadings(bundle) else t("Python 快速版近似負荷量", "approximate loadings (Python fast engine)")
        b.append(T(t("題項負荷量與共線性", "Item loadings and collinearity"),
                   [t("構面", "Construct"), t("代碼", "Code"), t("題目", "Item"), t("負荷量", "Loading"), "VIF"], rows, flags=flags,
                   note=source + t("。判準：負荷量 ≥ 0.70（0.40–0.70 視構面信效度決定是否保留），題項 VIF < 5。紅字為未達判準。",
                                   ". Criteria: loading ≥ 0.70 (0.40–0.70 kept if the construct meets reliability and validity), item VIF < 5. Values in red miss the criterion.")))
    r_rel = r_full.get("reliability") or {}
    if r_rel:
        two = [c for c, its in (bundle["model"].get("constructs") or {}).items() if len(its) == 2 and c in r_rel and c not in formative]
        rows, flags = [], set()
        for i, (c, v) in enumerate(r_rel.items()):
            vals = [v.get("cronbach_alpha"), v.get("rho_a"), v.get("composite_reliability"), v.get("ave")]
            for j, (val, cut) in enumerate(zip(vals, (0.7, 0.7, 0.7, 0.5))):
                if val is not None and val < cut and c not in formative:
                    flags.add((i, j + 1))
            rows.append([c, *(_num(x) for x in vals), "—" if c in formative else _rel_verdict(v, lang)])
        b.append(T(t("信度與收斂效度", "Reliability and convergent validity"),
                   [t("構面", "Construct"), "Cronbach's α", "ρA", t("CR（ρC）", "CR (ρC)"), "AVE", t("判定", "Criteria")], rows, flags=flags,
                   note=t("R/seminr。判準：α、ρA、CR ≥ 0.70，AVE ≥ 0.50。形成性構面不適用；二階構面的數值描述的是一階構面之間的關係。"
                          + (f"{'、'.join(two)} 只有 2 題：PLS 的 AVE、CR 在 2 題時會偏高（兩題完全不相關也有 AVE 0.50），信度以 α、ρA 為準。" if two else ""),
                          "R/seminr. Criteria: α, ρA, CR ≥ 0.70; AVE ≥ 0.50. Not applicable to formative constructs; for a higher-order construct the values describe its first-order dimensions."
                          + (f" {', '.join(two)} have two items: PLS AVE and CR are inflated with two items (uncorrelated items still give AVE 0.50), so judge reliability by α and ρA." if two else ""))))
    else:
        b.append(T(t("信度與收斂效度（快速版）", "Reliability and convergent validity (fast engine)"), [t("構面", "Construct"), "α", "CR", "AVE"],
                   [[c, _num(v.get("alpha")), _num(v.get("CR")), _num(v.get("AVE"))] for c, v in before.items()],
                   note=t("R 完整版未執行，以下為 Python 快速版近似值。", "R was not run; these are approximations from the Python fast engine.")))
    order, pairs = _htmt_matrix(bundle)
    htmt_note = t("判準：< 0.85（嚴格）或 < 0.90（寬鬆）。紅字為 ≥ 0.85。形成性構面不適用 HTMT，已排除。",
                  "Criteria: < 0.85 (strict) or < 0.90 (lenient). Values ≥ 0.85 in red. Formative constructs are excluded.")
    if pairs and 2 < len(order) <= 12:
        rows, flags = [], set()
        for i, a in enumerate(order[1:]):
            row = [a]
            for j, c in enumerate(order[:-1]):
                v = _htmt_value(pairs, a, c) if j <= i else None
                row.append(_num(v) if v is not None else "")
                if v is not None and v >= 0.85:
                    flags.add((i, j + 1))
            rows.append(row)
        b.append(T(t("區別效度（HTMT）", "Discriminant validity (HTMT)"), [t("構面", "Construct")] + order[:-1], rows, flags=flags, note=htmt_note))
    elif bundle.get("htmt_rows"):
        b.append(T(t("區別效度（HTMT）", "Discriminant validity (HTMT)"), [t("構面 A", "Construct A"), t("構面 B", "Construct B"), "HTMT"],
                   [[a, c, _num(v)] for a, c, v in bundle["htmt_rows"]],
                   flags={(i, 2) for i, (_, _, v) in enumerate(bundle["htmt_rows"]) if v >= 0.85}, note=htmt_note))
    weights = (bundle.get("r_full_trimmed") or {}).get("weights") or {}
    if weights:
        b.append(T(t("形成性構面外部權重", "Outer weights of formative constructs"),
                   [t("題項 → 構面", "Item → construct"), t("權重", "Weight"), "p", t("結果", "Result")],
                   [[_item_label(k.split("->")[0].strip()) + " → " + k.split("->")[-1].strip(), _num(v.get("weight")), _p(v.get("p_value")),
                     _w(_sig(v.get("p_value")), lang)] for k, v in weights.items()],
                   note=t("形成性構面以權重顯著性與題項 VIF（< 3.3）判斷；權重不顯著的題項應優先依理論定義決定是否保留。",
                          "Formative constructs are judged by weight significance and item VIF (< 3.3); keep or drop non-significant indicators based on the construct's theoretical definition.")))

    fl = bundle.get("fornell_larcker") or {}
    if fl.get("matrix") and len(fl["constructs"]) <= 12:
        cons = fl["constructs"]
        bad = {(a, b2) for a, b2, _ in fl.get("violations") or []}
        rows, flags = [], set()
        for i, a in enumerate(cons):
            row = [a]
            for j, c in enumerate(cons):
                v = fl["matrix"][a].get(c) if j <= i else None
                row.append("" if v is None else _num(v))
                if (a, c) in bad or (c, a) in bad:
                    flags.add((i, j + 1))
            rows.append(row)
        b.append(T(t("區別效度（Fornell-Larcker 準則）", "Discriminant validity (Fornell-Larcker criterion)"), [t("構面", "Construct")] + cons, rows, flags=flags,
                   note=t("對角線為 √AVE，須大於同列與同欄的構面相關係數；紅字為未通過。HTMT 為目前建議的判準，此表為補充。",
                          "Diagonal: √AVE, which should exceed the construct's correlations in its row and column; violations in red. HTMT is the currently recommended criterion; this table is supplementary.")))
    cmv = bundle.get("cmv") or {}
    if cmv.get("harman_first_factor_pct") is not None:
        pct = cmv["harman_first_factor_pct"]
        rows = [[t("Harman 單因子：第一因子解釋變異", "Harman's single factor: variance explained by the first factor"),
                 f"{pct:.2f}%", "< 50%", _w("達標" if cmv.get("harman_ok") else "未達", lang)]]
        flags = set() if cmv.get("harman_ok") else {(0, 1)}
        for c, v in (cmv.get("full_collinearity_vif") or {}).items():
            rows.append([t(f"完全共線性 VIF：{c}", f"Full collinearity VIF: {c}"), _num(v, 2), "< 3.3", _w("達標" if v < 3.3 else "未達", lang)])
            if v >= 3.3:
                flags.add((len(rows) - 1, 1))
        source = (t("構面分數為 R/seminr 的 PLS 分數", "construct scores are R/seminr PLS scores") if cmv.get("scores_source") == "pls"
                  else t("構面分數為題項平均", "construct scores are item means"))
        b.append(T(t("共同方法變異檢定", "Common method variance"), [t("檢定", "Test"), t("數值", "Value"), t("判準", "Criterion"), t("結果", "Result")],
                   rows, flags=flags,
                   note=t(f"Harman 單因子以未轉軸主成分估計；完全共線性 VIF 依 Kock（2015），{source}。兩者都只是統計上的事後檢查，不能完全排除共同方法變異。",
                          f"Harman's test uses unrotated principal components; full collinearity VIF follows Kock (2015), {source}. Both are post-hoc statistical checks and cannot rule out common method variance entirely.")))

    # 4. structural model
    b.append(("h1", t("結構模型（L3）", "Structural model (L3)")))
    if r_paths:
        png = _result_diagram_png(bundle)
        if png:
            b.append(F.figure(t("結構模型結果", "Structural model results"), png,
                              note=t("箭頭上為路徑係數 β（* p < .05、** p < .01、*** p < .001），虛線為未達顯著；深色構面內為 R²。",
                                     "Arrows show path coefficients β (* p < .05, ** p < .01, *** p < .001); dashed arrows are not significant; dark boxes show R².")))
        rows, flags = [], set()
        for i, (h, p) in enumerate(_hypotheses(bundle)):
            v = r_paths.get(p) or {}
            iv, dv = _split_path(p)
            f2 = _f2(bundle, iv, dv)
            f2_text = "—" if f2 is None else (f"{_num(f2)} ({F2_EN[_f2_label(f2)]})" if lang == "en" else f"{_num(f2)}（{_f2_label(f2)}）")
            rows.append([h, p, _num(v.get("beta")), _num(v.get("t_stat"), 2), _p(v.get("p_value")), _ci(v), f2_text, _w(_verdict(v), lang)])
            if _verdict(v) == "顯著（負向）":
                flags.add((i, 7))
        boot = bundle.get("r_bootstrap", "—")
        b.append(T(t("假設檢定結果", "Hypothesis testing"), [t("假設", "Hypothesis"), t("路徑", "Path"), "β", "t", "p", "95% CI", "f²", t("結果", "Result")],
                   rows, flags=flags,
                   note=t(f"R/seminr（PLS 演算法），bootstrap {boot} 次；f² 判準 0.02 小、0.15 中、0.35 大。"
                          "「顯著（負向）」：若假設為正向影響，方向相反即不支持該假設；若原本就假設負向，則為支持。論文數字請以此表為準。",
                          f"R/seminr (PLS algorithm), {boot} bootstrap samples; f²: 0.02 small, 0.15 medium, 0.35 large. "
                          "\"Significant (negative)\": if the hypothesis predicted a positive effect, the reversed direction means it is not supported; "
                          "if a negative effect was hypothesized, it is supported. Use this table for the numbers in your paper.")))
        for note in bundle.get("r_model_notes") or []:
            b.append(("note", note))
    else:
        b.append(("note", bundle.get("r_error") or t("R 完整版未執行。", "R was not run.")))
    r2 = r_full.get("r_squared") or {}
    if r2:
        q2 = _q2_by_construct(bundle)

        def dv_name(dv: str) -> str:
            return dv + (t("（主要依變數）", " (key target)") if (q2.get(dv) or {}).get("key_target") else "")

        def level(dv: str) -> str:
            lv = (q2.get(dv) or {}).get("level")
            return "—" if not lv else (PREDICTIVE_LEVEL_EN.get(lv, lv) if lang == "en" else lv)
        b.append(T(t("解釋力與預測力", "Explanatory and predictive power"),
                   [t("依變數", "Dependent"), "R²", t("調整後 R²", "Adjusted R²"), t("解釋力", "Level"), "Q²predict",
                    t("PLS 誤差較小的題數", "Items where PLS < LM"), t("預測力", "Predictive power")],
                   [[dv_name(dv), _num(v.get("r_squared")), _num(v.get("adj_r_squared")), _w(_r2_label(v.get("r_squared")), lang),
                     _num((q2.get(dv) or {}).get("q2")),
                     (t(f"{q2[dv]['beats']} / {q2[dv]['n']} 題（{q2[dv]['metric']}）", f"{q2[dv]['beats']} / {q2[dv]['n']} ({q2[dv]['metric']})") if dv in q2 else "—"),
                     level(dv)]
                    for dv, v in r2.items()],
                   flags={(i, 6) for i, dv in enumerate(r2) if (q2.get(dv) or {}).get("level") in ("缺乏", "缺乏預測相關性")},
                   note=t("R² 判準 0.25 弱、0.50 中、0.75 強。預測力依 Shmueli et al.（2019）的 PLSpredict：10 折交叉驗證重複 10 次（亂數種子 123）；"
                          "各題 Q²predict 皆 > 0 才具預測相關性，再逐題比較 PLS 與線性迴歸基準（LM）的預測誤差（一般用 RMSE，誤差分布偏態絕對值 > 1 時改用 MAE）："
                          "全部題目 PLS 較小為高、多數為中、少數為低、皆無為缺乏預測力。評估以主要依變數為主。",
                          "R²: 0.25 weak, 0.50 moderate, 0.75 substantial. Predictive power follows the PLSpredict procedure of Shmueli et al. (2019): "
                          "10-fold cross-validation repeated 10 times (seed 123); every indicator needs Q²predict > 0 for predictive relevance, then PLS is compared "
                          "with the linear-model benchmark (LM) on RMSE, or MAE when the prediction errors are highly skewed (|skewness| > 1): smaller for all "
                          "indicators = high, a majority = medium, a minority = low, none = no predictive power. The key target construct is the focus.")))
    vifs = _inner_vifs(bundle)
    if vifs:
        b.append(T(t("結構模型共線性（VIF）", "Structural model collinearity (VIF)"), [t("依變數", "Dependent"), t("前因構面", "Predictor"), "VIF"],
                   [[dv, iv, _num(v, 2)] for dv, iv, v in vifs],
                   flags={(i, 2) for i, (_, _, v) in enumerate(vifs) if v > 3.3},
                   note=t("判準：< 3.3 理想、< 5 可接受。紅字為 > 3.3。", "Criteria: < 3.3 ideal, < 5 acceptable. Values > 3.3 in red.")))

    # 5. writing aid
    sentences = _results_sentences(bundle, lang)
    if sentences:
        b.append(("h1", t("結果敘述範例", "Example results text")))
        b.append(("note", t("依本報告數字自動產生的參考句，可直接改寫進論文結果章節；請依學校格式調整小數位數與用詞。",
                            "Sentences generated from the numbers in this report, to adapt for the results section; adjust wording and decimals to your journal's style.")))
        for title, lines in sentences:
            b.append(("h2", title))
            b.append(("bullets", lines))

    # 6. advanced
    adv = bundle.get("advanced") or {}
    if adv.get("mediation") or adv.get("moderation") or adv.get("ipma"):
        b.append(("h1", t("進階分析", "Advanced analyses")))
        if adv.get("mediation"):
            b.append(T(t("中介（間接效果）", "Mediation (indirect effects)"),
                       [t("路徑", "Path"), t("間接效果", "Indirect effect"), "p", "95% CI", t("結果", "Result")],
                       [[k, _num(v.get("beta")), _p(v.get("p_value")), _ci(v), _w(_sig(v.get("p_value")), lang)]
                        for k, v in adv["mediation"].items() if not v.get("error")]))
        if adv.get("moderation"):
            b.append(T(t("調節（交互作用）", "Moderation (interaction)"),
                       [t("交互作用項", "Interaction term"), "β", "p", "95% CI", t("結果", "Result")],
                       [[k, _num(v.get("beta")), _p(v.get("p_value")), _ci(v), _w(_sig(v.get("p_value")), lang)]
                        for k, v in adv["moderation"].items() if not v.get("error")]))
        if adv.get("ipma"):
            ipma = adv["ipma"]
            m = ipma.get("map") or {}
            if m:
                imp_mean = sum(v.get("importance") or 0 for v in m.values()) / len(m)
                perf_mean = sum(v.get("performance") or 0 for v in m.values()) / len(m)

                def quadrant(v: Dict) -> str:
                    hi_i, hi_p = (v.get("importance") or 0) >= imp_mean, (v.get("performance") or 0) >= perf_mean
                    return _w("優先改善" if hi_i and not hi_p else "繼續保持" if hi_i else "次要" if not hi_p else "可能過度投入", lang)
                ranked = sorted(m.items(), key=lambda kv: -(kv[1].get("importance") or 0))
                target = ipma.get("target_construct")
                b.append(T(t(f"重要性-表現分析（IPMA，目標：{target}）", f"Importance-performance map analysis (IPMA, target: {target})"),
                           [t("前因構面", "Predictor"), t("重要性（總效果）", "Importance (total effect)"), t("表現（0–100）", "Performance (0–100)"), t("管理意涵", "Implication")],
                           [[c, _num(v.get("importance")), _num(v.get("performance"), 1), quadrant(v)] for c, v in ranked],
                           note=t(f"依重要性排序；以平均重要性 {imp_mean:.3f}、平均表現 {perf_mean:.1f} 分成四個象限。重要性高、表現低的構面最值得優先改善。",
                                  f"Sorted by importance; quadrants split at mean importance {imp_mean:.3f} and mean performance {perf_mean:.1f}. High-importance, low-performance constructs are the first to improve.")))
        b.append(("note", t("進階分析取自本資料最近一次的對應分析紀錄。", "Advanced analyses are taken from the most recent run of each analysis on this data.")))
    stale = bundle.get("advanced_stale") or []
    if stale:
        names = {"mediation": ("中介", "mediation"), "moderation": ("調節", "moderation"), "ipma": ("IPMA", "IPMA"),
                 "optimization": ("優化搜尋", "optimization search")}
        b.append(("note", t(f"{'、'.join(names[n][0] for n in stale)} 是在資料、排除樣本或模型設定改變之前做的，與本報告的模型不一致，沒有列入；需要的話請在對話中重新執行。",
                            f"The {', '.join(names[n][1] for n in stale)} ran before the data, exclusions or model changed and do not match this report's model, so they are left out; rerun them in the chat if needed.")))

    # 7. optimization
    b.append(("h1", t("優化搜尋（L4，探索性）", "Optimization search (L4, exploratory)")))
    opt = bundle.get("optimization")
    if not opt:
        b.append(("p", t("本次沒有執行優化搜尋。", "No optimization search was run.")))
    else:
        b.append(("note", t(EXPLORATORY_NOTE, EXPLORATORY_NOTE_EN)))
        removed = opt.get("removed_items") or []
        if removed:
            b.append(T(t("Stage A：刪除的題項", "Stage A: removed items"), [t("構面", "Construct"), t("刪除的題項", "Removed items"), t("說明", "Detail")],
                       [[r["construct"], "；".join(_item_label(i) for i in r["items"]), r.get("detail", "")] for r in removed],
                       note=t("刪題至每個構面 AVE ≥ 0.50，每構面至少保留 2 題。", "Items removed until each construct reaches AVE ≥ 0.50, keeping at least 2 items per construct.")))
        else:
            b.append(("h2", t("Stage A：題項刪除", "Stage A: item removal")))
            b.append(("p", t("所有構面的 AVE 原本就達 0.50，沒有刪除任何題項。", "Every construct already had AVE ≥ 0.50; no items were removed.")))
        if bundle.get("r_after_reliability"):
            r_before = r_full.get("reliability") or {}
            after = bundle["r_after_reliability"]
            b.append(T(t("刪題前後的信度與收斂效度（R/seminr）", "Reliability before and after item removal (R/seminr)"),
                       [t("構面", "Construct"), t("CR（前 → 後）", "CR (before → after)"), t("AVE（前 → 後）", "AVE (before → after)")],
                       [[c, f"{_num((r_before.get(c) or {}).get('composite_reliability'))} → {_num(v.get('composite_reliability'))}",
                         f"{_num((r_before.get(c) or {}).get('ave'))} → {_num(v.get('ave'))}"] for c, v in after.items()]))
        if bundle.get("r_after_paths"):
            b.append(T(t("刪題前後的路徑（R/seminr）", "Paths before and after item removal (R/seminr)"),
                       [t("路徑", "Path"), t("β（前 → 後）", "β (before → after)"), t("p（前 → 後）", "p (before → after)")],
                       [[p, f"{_num((r_paths.get(p) or {}).get('beta'))} → {_num(v.get('beta'))}",
                         f"{_p((r_paths.get(p) or {}).get('p_value'))} → {_p(v.get('p_value'))}"] for p, v in bundle["r_after_paths"].items()]))
        stage_b = opt.get("stage_b") or []
        searched = [e for e in stage_b if e.get("status") != "already_significant"]
        n_done = len(stage_b) - len(searched)
        b.append(("h2", t("Stage B：逐條路徑的樣本排除搜尋", "Stage B: per-path respondent removal search")))
        b.append(("p", t(f"{n_done} 條路徑原本就顯著，不需要搜尋；" + (f"其餘 {len(searched)} 條路徑的搜尋結果如下表。" if searched else "沒有需要搜尋的路徑。"),
                         f"{n_done} paths were already significant and were not searched; "
                         + (f"results for the other {len(searched)} are below." if searched else "no path needed a search."))))
        if searched:
            status = STATUS_TEXT_EN if lang == "en" else STATUS_TEXT
            cap = _pct(opt.get("max_drop_ratio"))
            b.append(T(t("Stage B 搜尋結果", "Stage B results"),
                       [t("路徑", "Path"), t("原始 p", "Original p"), t("結果", "Result"), t("排除樣本數", "Removed"), t("搜尋後 β", "β after"), t("搜尋後 p", "p after")],
                       [[e.get("path"), _p((r_paths.get(e.get("path")) or {}).get("p_value")) if r_paths else "—",
                         status.get(e.get("status"), e.get("status")), e.get("drop_count") or 0,
                         _num(e.get("final_beta")) if e.get("status") == "success" else "—",
                         _p(e.get("final_p")) if e.get("status") == "success" else "—"]
                        for e in searched],
                       note=t(f"只排除同時「Cook's Distance 高」且「被 L1 標記」的樣本，上限 {cap}。"
                              "原始 p 為 R/seminr，搜尋後為 Python 快速版。每條路徑各自搜尋，被排除的樣本與 Cook's D 見成果資料的「樣本排除紀錄」。",
                              f"Only respondents with both a high Cook's distance and an L1 flag were removed, capped at {cap}. "
                              "Original p from R/seminr; searched values from the Python fast engine. Each path was searched separately; "
                              "removed respondents and their Cook's D are listed in the results workbook (「樣本排除紀錄」 sheet).")))

    # 8. literature
    cites = bundle.get("citations") or []
    docs = bundle.get("reference_documents") or []
    if cites or docs:
        b.append(("h1", t("文獻依據", "Literature")))
        if docs:
            b.append(T(t("上傳的參考文獻", "Uploaded references"), [t("檔名", "File"), t("備註", "Note")],
                       [[d.get("filename"), d.get("user_note") or "—"] for d in docs]))
        if cites:
            b.append(T(t("分析過程中引用的文獻段落", "Passages cited during the analysis"),
                       [t("問題", "Question"), t("文獻", "Source"), t("頁碼", "Page"), t("引用段落", "Passage")],
                       [[c["question"], c["filename"], c.get("page") or "—", f"「…{c['excerpt'][:220]}…」" if lang != "en" else f"\"…{c['excerpt'][:220]}…\""]
                        for c in cites],
                       note=t("頁碼為 PDF 檔的實際頁序。引用段落取自對話助手回覆中標註的文獻。",
                              "Page numbers are the PDF's physical pages. Passages are those the chat assistant cited in its replies.")))

    b += [("h1", t("說明與限制", "Notes and limitations")), ("bullets", [
        t("結構模型與信度以 R/seminr（PLS 演算法）結果為準；Python 快速版為近似計算，數字可能略有差異。",
          "Structural and reliability results come from R/seminr (PLS algorithm); the Python fast engine is an approximation and its numbers may differ slightly."),
        t("bootstrap 的 p 值為抽樣比例，p 值接近 0.05 的路徑結論可能隨抽樣改變，報告時應保守解讀。",
          "Bootstrap p values are resampling proportions; conclusions for paths with p near 0.05 may change between runs and should be reported cautiously."),
        t("「優化搜尋」一節屬探索性分析，不能取代原始模型的驗證性結果。",
          "The optimization search section is exploratory and does not replace the confirmatory results of the original model."),
        t("各步驟的時間與參數見「稽核紀錄附錄」。本報告由系統自動產生，撰寫論文時請自行確認內容與研究脈絡一致。",
          "Timestamps and parameters of every step are in the audit appendix. This report is generated automatically; check that it fits your research context before using it."),
    ])]
    checks = meta.get("data_checks") or []
    if checks:
        b.append(("h2", t("資料與設定的限制", "Data and setup limitations")))
        b.append(("bullets", [f"{c.get('title_en') or c['title']}: {c.get('detail_en') or c['detail']}" if lang == "en"
                              else f"{c['title']}：{c['detail']}" for c in checks]))
    software = meta.get("software") or {}
    if software:
        b.append(T(t("軟體版本", "Software versions"), [t("軟體", "Software"), t("版本", "Version")],
                   [[t("問卷分析助手", "Survey Analysis Assistant") if k == "問卷分析助手" else k, v] for k, v in software.items()],
                   note=t("重現分析時請使用相同版本；問卷分析助手的版本為程式的 commit 編號。R/seminr 的 bootstrap 使用固定亂數種子（123）。",
                          "Use the same versions to reproduce the analysis; the Survey Analysis Assistant version is the code commit. R/seminr bootstrapping uses a fixed seed (123).")))
    if lang == "en":
        b.append(("note", "Construct names, item wording and other text entered by the researcher are shown as entered."))
    # Number the sections in order; optional ones (進階分析, 文獻依據 ...) may be absent.
    n = 0
    for i, (kind, payload) in enumerate(b):
        if kind == "h1":
            n += 1
            b[i] = ("h1", f"{n}. " + re.sub(r"^\d+\.\s*", "", payload))
    return b


def _pct(v: Any) -> str:
    try:
        return f"{float(v):.0%}"
    except (TypeError, ValueError):
        return "—"


def _range(vals: List[float], lang: str = "zh") -> str:
    if len(vals) <= 1:
        return f"{vals[0]:.3f}"
    return f"{min(vals):.3f} to {max(vals):.3f}" if lang == "en" else f"{min(vals):.3f}–{max(vals):.3f}"


def _results_sentences(bundle: Dict[str, Any], lang: str = "zh") -> List[Tuple[str, List[str]]]:
    t = _tr(lang)
    out = []
    profile = bundle.get("sample_profile") or {}
    labeled = {col: cats for col, cats in profile.items() if cats and all(c.get("label") for c in cats if c["value"] != "mean_sd")
               and cats[0]["value"] != "mean_sd"}
    n = bundle["meta"].get("rows")
    if profile:
        parts = []
        for col, cats in labeled.items():
            top = max(cats, key=lambda c: c["n"])
            parts.append(t(f"{col}以{top['label']}居多（{top['pct']:.1f}%）", f"most respondents were {top['label']} in {col} ({top['pct']:.1f}%)"))
        out.append((t("樣本描述", "Sample"), [
            t(f"本研究有效樣本 {n} 份" + ("；" + "，".join(parts) + "。" if parts else "。"),
              f"The study had {n} valid responses" + ("; " + "; ".join(parts) + "." if parts else "."))
        ]))
    r_full = bundle.get("r_full") or {}
    formative = set(bundle["model"].get("formative") or [])
    rel = {c: v for c, v in (r_full.get("reliability") or {}).items() if c not in formative}
    if rel:
        lines = []
        loads = [r["負荷量"] for r in item_assessment(bundle) if r["負荷量"] is not None and r["構面"] not in formative and not r["判定"].startswith("已刪除")]
        if loads:
            rng = _range(loads, lang)
            lines.append(t(f"各題項的標準化因素負荷量介於 {rng}"
                           + ("，皆高於 0.70 的建議值。" if min(loads) >= 0.70 else "；少數題項低於 0.70，但所屬構面的組合信度與平均變異萃取量仍達標準，故予以保留。"),
                           f"Standardized outer loadings ranged from {rng}"
                           + (", all above the recommended 0.70." if min(loads) >= 0.70
                              else "; a few items fell below 0.70 but were retained because their constructs still met the composite reliability and AVE criteria.")))
        alphas = [v["cronbach_alpha"] for v in rel.values() if v.get("cronbach_alpha") is not None]
        crs = [v["composite_reliability"] for v in rel.values() if v.get("composite_reliability") is not None]
        aves = [v["ave"] for v in rel.values() if v.get("ave") is not None]
        if alphas and crs and aves:
            ok = all(_rel_ok(v) for v in rel.values()) and min(alphas) >= 0.7
            a_r, c_r, v_r = _range(alphas, lang), _range(crs, lang), _range(aves, lang)
            lines.append(t(f"各構面的 Cronbach's α 介於 {a_r}，組合信度（CR）介於 {c_r}，平均變異萃取量（AVE）介於 {v_r}"
                           + ("，皆達建議門檻（α、CR ≥ 0.70；AVE ≥ 0.50），顯示測量模型具備良好的信度與收斂效度。" if ok
                              else "；部分構面未達建議門檻（α、CR ≥ 0.70；AVE ≥ 0.50），詳見表格。"),
                           f"Cronbach's α ranged from {a_r}, composite reliability (CR) from {c_r}, and average variance extracted (AVE) from {v_r}"
                           + (", all meeting the recommended thresholds (α, CR ≥ 0.70; AVE ≥ 0.50), indicating good reliability and convergent validity." if ok
                              else "; some constructs did not meet the recommended thresholds (α, CR ≥ 0.70; AVE ≥ 0.50); see the tables.")))
        htmt = _all_htmt(bundle)
        if htmt:
            vals = [v for _, _, v in htmt]
            over = [(a, c, v) for a, c, v in htmt if v >= 0.85]
            rng = _range(vals, lang)
            lenient = all(v < 0.90 for _, _, v in over)
            lines.append(t(f"區別效度以 HTMT 檢驗，數值介於 {rng}"
                           + ("，皆低於 0.85，顯示各構面具備區別效度。" if not over else
                              "；其中" + "、".join(f"{a}與{c}（{v:.3f}）" for a, c, v in over)
                              + (" 高於 0.85 但低於 0.90 的寬鬆門檻，區別效度尚可接受。" if lenient else " 超過 0.85 的門檻，區別效度有待商榷。")),
                           f"Discriminant validity was assessed with HTMT, ranging from {rng}"
                           + (", all below 0.85, indicating discriminant validity." if not over else
                              "; " + ", ".join(f"{a} and {c} ({v:.3f})" for a, c, v in over)
                              + (" exceeded 0.85 but stayed below the lenient 0.90 threshold, so discriminant validity is acceptable." if lenient
                                 else " exceeded the 0.85 threshold, so discriminant validity is questionable."))))
        fl = bundle.get("fornell_larcker") or {}
        if fl.get("matrix"):
            lines.append(t("Fornell-Larcker 準則：" + ("各構面的 √AVE 皆大於其與其他構面的相關係數，亦支持區別效度。" if not fl.get("violations")
                                                    else "部分構面的 √AVE 未大於其與其他構面的相關係數（" + "、".join(f"{a}與{c}" for a, c, _ in fl["violations"]) + "）。"),
                           "Fornell-Larcker criterion: " + ("each construct's √AVE exceeded its correlations with the other constructs, also supporting discriminant validity." if not fl.get("violations")
                                                            else "√AVE did not exceed the inter-construct correlation for " + ", ".join(f"{a} and {c}" for a, c, _ in fl["violations"]) + ".")))
        cmv = bundle.get("cmv") or {}
        if cmv.get("harman_first_factor_pct") is not None:
            pct, fails = cmv["harman_first_factor_pct"], _cmv_failures(cmv)
            vifs = list((cmv.get("full_collinearity_vif") or {}).values())
            rng = _range(vifs, lang) if vifs else "—"
            lines.append(t(f"共同方法變異方面，Harman 單因子檢定的第一個因子解釋 {pct:.2f}% 的變異（{'低於' if cmv.get('harman_ok') else '高於'} 50%）；"
                           f"完全共線性 VIF 介於 {rng}" + ("，皆低於 3.3，顯示共同方法變異不嚴重。" if not fails else
                                                       "，其中" + "、".join(c for c, _ in fails) + " 高於 3.3，可能存在共同方法變異的疑慮。"),
                           f"For common method variance, the first factor in Harman's single-factor test explained {pct:.2f}% of the variance ({'below' if cmv.get('harman_ok') else 'above'} 50%); "
                           f"full collinearity VIFs ranged from {rng}" + (", all below 3.3, suggesting common method variance is not a serious concern." if not fails else
                                                                           "; " + ", ".join(c for c, _ in fails) + " exceeded 3.3, so common method variance may be a concern.")))
        out.append((t("測量模型", "Measurement model"), lines))
    paths = bundle.get("r_paths") or {}
    if paths:
        lines = []
        for h, p in _hypotheses(bundle):
            v = paths.get(p) or {}
            iv, dv = _split_path(p)
            stats = f"β = {_num(v.get('beta'))}, t = {_num(v.get('t_stat'), 2)}, {_apa_p(v.get('p_value'))}"
            if _verdict(v) == "支持":
                lines.append(t(f"{iv}對{dv}有顯著正向影響（{stats}），{h} 獲得支持。",
                               f"{iv} had a significant positive effect on {dv} ({stats}), supporting {h}."))
            elif _verdict(v) == "顯著（負向）":
                lines.append(t(f"{iv}對{dv}有顯著負向影響（{stats}）；若 {h} 假設為正向影響，則結果方向與假設相反，{h} 未獲支持。",
                               f"{iv} had a significant negative effect on {dv} ({stats}); if {h} predicted a positive effect, the result runs opposite to it and {h} is not supported."))
            else:
                lines.append(t(f"{iv}對{dv}的影響未達顯著（{stats}），{h} 未獲支持。",
                               f"The effect of {iv} on {dv} was not significant ({stats}); {h} is not supported."))
        r2 = r_full.get("r_squared") or {}
        if r2:
            lines.append(t("模型對" + "、".join(f"{dv}的解釋力 R² 為 {_num(v.get('r_squared'))}" for dv, v in r2.items()) + "。",
                           "The model explained " + ", ".join(f"{_num(v.get('r_squared'))} of the variance in {dv} (R²)" for dv, v in r2.items()) + "."))
        q2 = _q2_by_construct(bundle)
        for dv, d in q2.items():
            if not d["key_target"]:
                continue
            lv = d["level"]
            if lv == "缺乏預測相關性":
                lines.append(t(f"以 PLSpredict（10 折、重複 10 次）評估，主要依變數{dv}有題項的 Q²predict 未大於 0，模型對{dv}不具預測相關性。",
                               f"Using PLSpredict (10 folds, 10 repetitions), some indicators of the key target construct {dv} had Q²predict ≤ 0, so the model lacks predictive relevance for {dv}."))
            else:
                lv_en = {"高": "high", "中": "medium", "低": "low", "缺乏": "no"}[lv]
                lines.append(t(f"以 PLSpredict（10 折、重複 10 次）評估，主要依變數{dv}各題的 Q²predict 皆大於 0，且 {d['n']} 題中有 {d['beats']} 題 PLS 的預測誤差（{d['metric']}）小於線性迴歸基準，"
                               + (f"顯示模型具{lv}度預測力。" if lv != "缺乏" else "顯示模型具預測相關性，但預測力未優於線性基準。"),
                               f"Using PLSpredict (10 folds, 10 repetitions), all indicators of the key target construct {dv} had Q²predict > 0, and PLS had a smaller prediction error ({d['metric']}) "
                               f"than the linear-model benchmark for {d['beats']} of {d['n']} indicators, indicating {lv_en} predictive power."))
        out.append((t("結構模型", "Structural model"), lines))
    return out


# ─── content: item list (題項定稿清單) ─────────────────────────────────

def item_list_blocks(bundle: Dict[str, Any], lang: str = "zh") -> List[Block]:
    t = _tr(lang)
    en = lang == "en"
    T = _Tables()
    meta = bundle["meta"]
    rows = item_assessment(bundle)
    rel = (bundle.get("r_full") or {}).get("reliability") or {}
    before = bundle.get("measurement_before") or {}
    n_removed = sum(1 for r in rows if r["判定"].startswith("已刪除"))
    n_change = sum(1 for r in rows if r["判定"].startswith("建議"))
    n_review = sum(1 for r in rows if r["判定"].startswith("保留・"))
    n_keep = len(rows) - n_removed - n_change - n_review
    n_c = len(bundle["model"]["constructs"])
    b: List[Block] = [
        ("header", {"title": t("題項定稿清單", "Final Item List"), "info": [
            (t("資料檔", "Data file"), meta.get("filename") or "—"), (t("產生時間", "Generated"), meta.get("generated_at"))]}),
        ("summary", {"title": t("總覽", "Overview"), "lines": [
            t(f"共 {n_c} 個構面、{len(rows)} 題：直接保留 {n_keep} 題、保留但建議檢視 {n_review} 題、建議修改或刪除 {n_change} 題、已在探索性優化中刪除 {n_removed} 題。",
              f"{n_c} constructs, {len(rows)} items: {n_keep} kept as they are, {n_review} kept but worth reviewing, "
              f"{n_change} to revise or drop, {n_removed} removed in the exploratory optimization."),
            t("第一部分逐題列出判定與理由；第二部分是只留下保留題目的問卷草稿，可作為下一版問卷的起點。",
              "Part 1 gives a verdict and its reason for every item; Part 2 is a draft questionnaire with only the retained items, a starting point for the next version."),
            t("刪除建議來自統計結果，改版前請對照理論定義與原量表；任何新增或改寫的題目都需要重新施測才能驗證。",
              "Drop suggestions come from the statistics; check them against the construct definitions and the original scales first. New or reworded items have to be tested on new data."),
        ]}),
        ("h1", t("1. 逐題判定", "1. Item verdicts")),
    ]
    by_user = [r["item"] for r in bundle["model"].get("removed_by_user") or []]
    if by_user:
        b[1][1]["lines"].insert(1, t(f"另有 {len(by_user)} 題已依研究者指示在對話中刪除，不在下列清單中：{'、'.join(by_user)}。",
                                     f"{len(by_user)} more items were removed in the chat at the researcher's request and are not listed below: {', '.join(by_user)}."))

    def table_row(r: Dict[str, Any]) -> List[Any]:
        verdict, note = (r["判定_en"], r["建議_en"]) if en else (r["判定"], r["建議"])
        return [r["代碼"], r["題目"], _num(r["負荷量"]), verdict + (f"\n{note}" if note else "")]
    all_rows = [table_row(r) for r in rows]
    for construct in bundle["model"]["constructs"]:
        sub = [r for r in rows if r["構面"] == construct]
        v = rel.get(construct)
        dot = " · " if en else "・"
        stats = (f"α {_num(v.get('cronbach_alpha'))}{dot}CR {_num(v.get('composite_reliability'))}{dot}AVE {_num(v.get('ave'))}" if v
                 else f"α {_num((before.get(construct) or {}).get('alpha'))}{dot}AVE {_num((before.get(construct) or {}).get('AVE'))}")
        flags = {(i, 3) for i, r in enumerate(sub) if r["判定"].startswith(VERDICT_ATTENTION)}
        flags |= {(i, 2) for i, r in enumerate(sub) if r["負荷量"] is not None and r["負荷量"] < 0.70}
        b.append(T(f"{construct} ({stats})" if en else f"{construct}（{stats}）",
                   [t("代碼", "Code"), t("題目", "Item"), t("負荷量", "Loading"), t("判定與理由", "Verdict and reason")],
                   [table_row(r) for r in sub], flags=flags, width_rows=all_rows))
    b.append(("note", t("判定依據：負荷量 ≥ 0.70 保留；0.40–0.70 時，構面 CR ≥ 0.70 且 AVE ≥ 0.50 就保留並建議檢視措辭，否則建議修改或刪除；< 0.40 建議刪除。"
                        "題項 VIF > 5 表示與同構面題目高度重疊。紅字為需要注意的項目。",
                        "Rules: loading ≥ 0.70 keep; 0.40–0.70 keep and review the wording if the construct has CR ≥ 0.70 and AVE ≥ 0.50, otherwise revise or drop; "
                        "< 0.40 drop. Item VIF > 5 means heavy overlap with other items of the construct. Items needing attention are in red.")))

    b.append(("h1", t("2. 下一版問卷草稿", "2. Draft of the next questionnaire")))
    b.append(("note", t("只列出保留的題目（含建議檢視者，以 ※ 標示），題號重新連續編排。請沿用原量表的作答尺度（例如 Likert 五點或七點）。",
                        "Only retained items are listed (those worth reviewing are marked ※), renumbered consecutively. Keep the original response scale (e.g., a 5- or 7-point Likert scale).")))
    if en:
        b.append(("note", "Construct names and item wording are shown as entered."))
    q = 0
    for construct in bundle["model"]["constructs"]:
        kept = [r for r in rows if r["構面"] == construct and not r["判定"].startswith(("已刪除", "建議刪除"))]
        if not kept:
            continue
        entries = []
        for r in kept:
            q += 1
            entries.append((f"Q{q}", r["題目"] + ("　※" if r["判定"] != "保留" else "")))
        b.append(("h2", construct))
        b.append(("qlist", entries))
    return b


# ─── content: audit appendix (稽核紀錄附錄) ────────────────────────────

ACTION_LABELS = {
    "upload": "上傳資料", "declare": "建立研究設計宣告", "chat_message": "對話",
    "chat_run_full_pipeline": "快速診斷（L1–L3）", "chat_analyze_data_quality": "資料品質（L1）",
    "chat_analyze_measurement_structural": "測量與結構模型（L2–L3）", "chat_run_seminr_validation": "R 完整版驗證",
    "chat_run_ipma": "IPMA", "optimize_full_search": "優化搜尋（L4）", "upload_reference_document": "上傳文獻",
    "delete_reference_document": "刪除文獻", "export_report_seminr": "匯出時的 R 重算",
    "export_report_seminr_optimized": "匯出時的 R 重算（刪題後模型）",
    "chat_canvas_apply": "在模型畫布套用模型", "chat_integrity_blocked": "研究誠信：擋下的要求",
    "chat_change_after_results": "看過結果後修改（探索性）", "chat_run_full_pipeline_r": "完整診斷（R/seminr）",
    "chat_optimization_r_after": "優化搜尋後的 R 重算（刪題後模型）",
    "export_report": "匯出分析報告", "export_results": "匯出成果資料", "export_package": "匯出全部成果",
    "analyze_data_quality": "資料品質（L1）", "analyze_measurement": "測量模型（L2）",
    "chat_describe_sample": "樣本與題項描述", "chat_check_common_method_bias": "共同方法變異檢定",
    "chat_set_declaration": "更新研究設計宣告", "chat_search_reference_documents": "查詢參考文獻",
    "chat_rerun_optimization": "優化搜尋（L4）",
    "chat_check_data_quality": "資料品質檢查（L1）", "chat_exclude_respondents": "依作答品質排除／加回樣本",
}
ACTION_LABELS_EN = {
    "upload": "Data upload", "declare": "Pre-registered design", "chat_message": "Chat",
    "chat_run_full_pipeline": "Quick diagnosis (L1–L3)", "chat_analyze_data_quality": "Data quality (L1)",
    "chat_analyze_measurement_structural": "Measurement and structural model (L2–L3)", "chat_run_seminr_validation": "R validation",
    "chat_run_ipma": "IPMA", "optimize_full_search": "Optimization search (L4)", "upload_reference_document": "Reference upload",
    "delete_reference_document": "Reference removal", "export_report_seminr": "R run for export",
    "export_report_seminr_optimized": "R run for export (item-pruned model)",
    "export_report": "Report export", "export_results": "Results workbook export", "export_package": "Deliverables export",
    "analyze_data_quality": "Data quality (L1)", "analyze_measurement": "Measurement model (L2)",
    "chat_describe_sample": "Sample and item descriptives", "chat_check_common_method_bias": "Common method variance check",
    "chat_set_declaration": "Declaration update", "chat_search_reference_documents": "Reference search",
    "chat_rerun_optimization": "Optimization search (L4)",
    "chat_check_data_quality": "Data quality check (L1)", "chat_exclude_respondents": "Quality-based exclusion / restore",
}
PARAM_LABELS = {
    "expected_outcome": "預期結果", "stated_after_results": "看過分析結果後才記錄",
    "filename": "檔名", "max_drop_ratio": "樣本排除上限", "boot_iterations": "bootstrap 次數",
    "require_data_quality_flag": "只排除 L1 標記的樣本", "target_construct": "目標構面", "min_signals": "最少訊號數",
    "time_column": "作答時間欄位", "user_note": "備註", "triggered_by": "觸發來源", "reason": "理由",
    "rows": "列號", "action": "動作",
}
PARAM_LABELS_EN = {
    "expected_outcome": "expected outcome", "stated_after_results": "recorded after seeing results",
    "filename": "file", "max_drop_ratio": "removal cap", "boot_iterations": "bootstrap samples",
    "require_data_quality_flag": "only L1-flagged respondents", "target_construct": "target construct", "min_signals": "minimum signals",
    "time_column": "time column", "user_note": "note", "triggered_by": "triggered by", "reason": "reason",
    "rows": "rows", "action": "action",
}


def _action_label(action: str, lang: str = "zh") -> str:
    label = (ACTION_LABELS_EN if lang == "en" else ACTION_LABELS).get(action)
    if label:
        return label
    if action.endswith("_l2_override"):
        return "L2 gate overridden (reason recorded)" if lang == "en" else "略過 L2 關卡（已登記理由）"
    return action


def _brief_params(params: Any, limit: int = 180, lang: str = "zh") -> str:
    """Audit parameters as a short readable line instead of raw JSON."""
    if not params:
        return "—"
    if not isinstance(params, dict):
        text = str(params)
        return text if len(text) <= limit else text[:limit] + "…"
    en = lang == "en"
    labels = PARAM_LABELS_EN if en else PARAM_LABELS
    parts = []
    if "message" in params:
        msg = str(params["message"])[:80]
        parts.append(f'User: "{msg}"' if en else f"使用者：「{msg}」")
        tools = params.get("tool_calls") or []
        if tools:
            names = [(ACTION_LABELS_EN if en else ACTION_LABELS).get("chat_" + x, x) for x in tools]
            parts.append(("Ran: " + ", ".join(names)) if en else ("執行：" + "、".join(names)))
    for key, value in params.items():
        if key in ("message", "tool_calls") or value in (None, "", [], {}):
            continue
        if key == "structural_model" and isinstance(value, dict):
            n = sum(len(v) for v in value.values())
            parts.append(f"structural model, {n} paths" if en else f"結構模型 {n} 條路徑")
        elif key in ("construct_dict", "measurement") and isinstance(value, dict):
            parts.append(f"{len(value)} constructs" if en else f"{len(value)} 個構面")
        elif key in ("mediation", "moderation") and isinstance(value, list):
            parts.append(f"{key} ×{len(value)}" if en else f"{'中介' if key == 'mediation' else '調節'} {len(value)} 組")
        elif key == "max_drop_ratio":
            parts.append(f"{labels[key]} {_pct(value)}")
        elif isinstance(value, bool):
            parts.append(f"{labels.get(key, key)}: {'yes' if value else 'no'}" if en else f"{labels.get(key, key)}：{'是' if value else '否'}")
        elif isinstance(value, (dict, list)):
            sep = ": " if en else "："
            parts.append(f"{labels.get(key, key)}{sep}{json.dumps(value, ensure_ascii=False, default=str)[:60]}")
        else:
            parts.append(f"{labels.get(key, key)}: {value}" if en else f"{labels.get(key, key)}：{value}")
    text = ("; " if en else "；").join(parts) or "—"
    return text if len(text) <= limit else text[:limit] + "…"


EXPLORATORY_TINT = "FFF4D6"


def audit_blocks(bundle: Dict[str, Any], lang: str = "zh") -> List[Block]:
    t = _tr(lang)
    en = lang == "en"
    T = _Tables()
    meta = bundle["meta"]
    entries = bundle.get("audit") or []
    n_exp = sum(1 for e in entries if e["is_exploratory"])
    first_exp = next((e for e in entries if e["is_exploratory"]), None)
    upload = next((e for e in entries if e["action"] == "upload"), None)
    up_time = _short_time((upload or {}).get("created_at"))
    timeline = [t(f"上傳資料：{up_time}", f"Data uploaded: {up_time}")]
    if meta.get("declaration_id"):
        d_id, d_time = meta["declaration_id"], _short_time(meta.get("declaration_created_at"))
        timeline.append(t(f"研究設計宣告 #{d_id}：{d_time}（驗證性分析的基準點）",
                          f"Pre-registered design #{d_id}: {d_time} (the point separating confirmatory from exploratory analysis)"))
    if first_exp:
        e_time, e_label = _short_time(first_exp["created_at"]), _action_label(first_exp["action"], lang)
        timeline.append(t(f"第一個探索性步驟：{e_time}（{e_label}）", f"First exploratory step: {e_time} ({e_label})"))
    else:
        timeline.append(t("沒有任何探索性步驟。", "No exploratory steps."))
    declaration = (f"#{meta.get('declaration_id') or '—'} ({_short_time(meta.get('declaration_created_at'))})" if en
                   else f"#{meta.get('declaration_id') or '—'}（{_short_time(meta.get('declaration_created_at'))}）")
    return [
        ("header", {"title": t("稽核紀錄附錄", "Audit Trail Appendix"), "info": [
            (t("資料檔", "Data file"), meta.get("filename") or "—"),
            (t("研究設計宣告", "Pre-registered design"), declaration),
            (t("產生時間", "Generated"), meta.get("generated_at")),
            (t("資料雜湊值", "Data hash (SHA-256)"), meta.get("dataset_hash")),
            (t("軟體版本", "Software"), "・".join(f"{k} {v}" for k, v in (meta.get("software") or {}).items()) or "—"),
        ]}),
        ("summary", {"title": t("說明", "About this appendix"), "lines": [
            t(f"共 {len(entries)} 筆紀錄：驗證性 {len(entries) - n_exp} 筆、探索性 {n_exp} 筆（表中以淡黃底標示）。",
              f"{len(entries)} entries: {len(entries) - n_exp} confirmatory, {n_exp} exploratory (shaded yellow in the table)."),
            t("系統把每一個分析動作寫入只能新增、不能修改的稽核紀錄，本附錄可交給指導教授或審查者確認分析過程。",
              "Every analysis step is written to an append-only audit log that cannot be edited; this appendix lets advisors and reviewers verify the analysis process."),
            t("宣告時間之後，凡是為了搜尋顯著性而調整資料或題項的動作都標記為「探索性」，與驗證性分析分開。",
              "After the declaration, any step that changes data or items in search of significance is labelled exploratory and kept apart from the confirmatory analysis."),
        ]}),
        ("h2", t("時間軸", "Timeline")),
        ("bullets", timeline),
        T(t("分析步驟紀錄", "Analysis steps"),
          ["#", t("時間（UTC）", "Time (UTC)"), t("動作", "Step"), t("性質", "Type"), t("內容摘要", "Details")],
          [[i + 1, e["created_at"][:19].replace("T", " "), _action_label(e["action"], lang),
            t("探索性", "Exploratory") if e["is_exploratory"] else t("驗證性", "Confirmatory"),
            _brief_params(e.get("request_params"), lang=lang)] for i, e in enumerate(entries)],
          tints={i: EXPLORATORY_TINT for i, e in enumerate(entries) if e["is_exploratory"]},
          note=t("內容摘要過長時已截斷；完整參數保存在系統稽核紀錄中。",
                 "Long details are truncated; the full parameters are kept in the system's audit log.")),
    ]


# ─── content: chat transcript (對話紀錄) ───────────────────────────────

TOOL_LABELS = {
    "set_declaration": "更新研究設計宣告", "run_full_pipeline": "快速診斷（L1–L3）",
    "rerun_optimization": "優化搜尋（L4，探索性）", "search_reference_documents": "查詢參考文獻",
    "run_seminr_validation": "R 完整版驗證", "run_ipma": "IPMA",
    "analyze_data_quality": "資料品質（L1）", "analyze_measurement_structural": "測量與結構模型（L2–L3）",
    "describe_sample": "樣本與題項描述", "check_common_method_bias": "共同方法變異檢定",
}
_CITE = re.compile(r"\[(R\d+(?:\s*[,，、]\s*R\d+)*)\]")


def _source_label(match: Dict[str, Any]) -> str:
    page = match.get("page")
    return f"{match.get('filename')}・第 {page} 頁" if page else str(match.get("filename"))


def transcript_blocks(bundle: Dict[str, Any]) -> List[Block]:
    """The chat as it was shown: questions, replies (markdown kept), which
    analyses each reply ran, and the literature passages it cited."""
    meta = bundle["meta"]
    turns = bundle.get("transcript") or []
    refs: Dict[str, Dict] = {}
    for t in turns:
        for tc in t.get("tool_calls") or []:
            if tc.get("name") == "search_reference_documents" and isinstance(tc.get("result"), dict):
                refs.update({m["ref_id"]: m for m in tc["result"].get("matches") or [] if m.get("ref_id")})
    n_questions = sum(1 for t in turns if t.get("role") == "user")
    b: List[Block] = [
        ("header", {"title": "對話紀錄", "info": [
            ("資料檔", meta.get("filename") or "—"), ("提問數", n_questions), ("產生時間", meta.get("generated_at")),
        ]}),
        ("summary", {"title": "說明", "lines": [
            "對話助手的完整討論，依時間順序排列，可附在研究紀錄或論文附錄。",
            "AI 回覆中的統計數字都來自系統實際計算；每則回覆下方列出它執行的分析與引用的文獻段落。",
            "完整的參數與時間戳記見「稽核紀錄附錄」。",
        ]}),
    ]
    if not turns:
        b.append(("p", "這個分析還沒有對話紀錄。"))
    for t in turns:
        role = t.get("role")
        if role == "divider":
            b.append(("note", t.get("content") or ""))
            continue
        order: List[str] = []

        def mark(m: "re.Match") -> str:
            nums = []
            for rid in re.split(r"\s*[,，、]\s*", m.group(1)):
                if rid in refs:
                    if rid not in order:
                        order.append(rid)
                    nums.append(str(order.index(rid) + 1))
            return f"⟦{','.join(nums)}⟧" if nums else ""
        tools, failed = [], []
        for tc in t.get("tool_calls") or []:
            label = TOOL_LABELS.get(tc.get("name"), tc.get("name"))
            if isinstance(tc.get("result"), dict) and tc["result"].get("error"):
                failed.append(label)
            elif label not in tools:
                tools.append(label)
        b.append(("turn", {
            "role": role, "text": _CITE.sub(mark, t.get("content") or ""), "tools": tools, "failed": failed,
            "sources": [(i + 1, _source_label(refs[rid]), (refs[rid].get("excerpt") or "")[:220]) for i, rid in enumerate(order)],
        }))
    return b


# ─── renderers ────────────────────────────────────────────────────────
# One visual language for every document: a deep-teal accent for headings
# and rules, a pale tint behind table headers and summary boxes, numbers
# right-aligned, 「顯著」 in bold and 「不顯著」 in grey.

ACCENT = "1F5A5E"        # headings, cover band, header rules
ACCENT_SOFT = "E3EEEC"   # table header / summary box fill
ZEBRA = "F6F9F8"         # alternate table rows
MUTED = "6B7775"         # notes, captions, page furniture
WARN = "B03A2E"          # values that miss their threshold


def _is_numeric_cell(v: Any) -> bool:
    text = str(v).strip()
    if text in ("—", ""):
        return True
    if text.startswith("< ") or text.startswith("["):
        return True
    try:
        float(text.replace(",", "").rstrip("%"))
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


STRONG_WORDS = {"顯著", "支持", "達標", "Significant", "Supported", "Met"}
MUTED_WORDS = {"不顯著", "不支持", "Not significant", "Not supported"}
WARN_WORDS = {"未達", "Not met"}

# Page furniture per report language.
FURNITURE = {
    "zh": {"table": "表 {n}　", "figure": "圖 {n}　", "note": "註：", "empty": "（沒有資料）", "page": "第 {n} 頁",
           "page_pre": "第 ", "page_post": " 頁"},
    "en": {"table": "Table {n}  ", "figure": "Figure {n}  ", "note": "Note. ", "empty": "(no data)", "page": "Page {n}",
           "page_pre": "Page ", "page_post": ""},
}


def _cell_tone(text: str, flagged: bool) -> Optional[str]:
    if flagged or text in WARN_WORDS:
        return "warn"
    if text in STRONG_WORDS:
        return "strong"
    if text in MUTED_WORDS:
        return "muted"
    return None


def render_docx(blocks: List[Block], doc_title: str = "", lang: str = "zh") -> bytes:
    fx = FURNITURE[lang]
    from docx import Document
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    accent, muted, warn = RGBColor.from_string(ACCENT), RGBColor.from_string(MUTED), RGBColor.from_string(WARN)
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
        lead = p.add_run(f"{doc_title}　·　{fx['page_pre']}" if doc_title else fx["page_pre"])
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
        tail = p.add_run(fx["page_post"])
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
            set_fonts(band.add_run("SURVEY ANALYSIS ASSISTANT" if lang == "en" else "問卷分析助手"), size=10, bold=True, color=accent)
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
            for n_line, line in enumerate(payload["lines"], 1):
                if payload.get("numbered"):
                    p = cell.add_paragraph()
                    p.paragraph_format.left_indent = Cm(0.6)
                    p.paragraph_format.first_line_indent = Cm(-0.6)
                    set_fonts(p.add_run(f"{n_line}.\t"), size=10, bold=True, color=accent)
                else:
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
        elif kind == "qlist":
            for code, text in payload:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(1.1)
                p.paragraph_format.first_line_indent = Cm(-1.1)
                p.paragraph_format.space_after = Pt(3)
                set_fonts(p.add_run(f"{code}\t"), size=10.5, bold=True, color=accent)
                set_fonts(p.add_run(text), size=10.5)
        elif kind == "image":
            cap = doc.add_paragraph()
            cap.paragraph_format.space_before = Pt(8)
            cap.paragraph_format.keep_with_next = True
            set_fonts(cap.add_run(fx["figure"].format(n=payload["number"])), size=10, bold=True, color=accent)
            title_run = cap.add_run(payload["title"])
            set_fonts(title_run, size=10)
            title_run.italic = True
            from PIL import Image as _PILImage
            w_px, h_px = _PILImage.open(io.BytesIO(payload["png"])).size
            # 200 dpi source; never wider than the text or taller than ~half a page.
            width_cm = min(16.6, w_px / 200 * 2.54, 12.0 * w_px / h_px)
            doc.add_picture(io.BytesIO(payload["png"]), width=Cm(width_cm))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if payload.get("note"):
                note = doc.add_paragraph()
                lead = note.add_run(fx["note"])
                set_fonts(lead, size=8.5, color=muted)
                lead.italic = True
                set_fonts(note.add_run(payload["note"]), size=8.5, color=muted)
        elif kind == "table":
            cap = doc.add_paragraph()
            cap.paragraph_format.space_before = Pt(8)
            cap.paragraph_format.keep_with_next = True
            set_fonts(cap.add_run(fx["table"].format(n=payload["number"])), size=10, bold=True, color=accent)
            title_run = cap.add_run(payload["title"])
            set_fonts(title_run, size=10)
            title_run.italic = True
            rows = payload["rows"]
            if not rows:
                set_fonts(doc.add_paragraph().add_run(fx["empty"]), size=9, color=muted)
                continue
            numeric = _numeric_columns(payload["headers"], rows)
            t = doc.add_table(rows=1, cols=len(payload["headers"]))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, (cell, h) in enumerate(zip(t.rows[0].cells, payload["headers"])):
                shade(cell, ACCENT_SOFT)
                cell_text(cell, h, bold=True, color=accent, align=WD_ALIGN_PARAGRAPH.RIGHT if numeric[i] else None)
            # Repeat the header row when a long table runs onto the next page.
            tr_pr = t.rows[0]._tr.get_or_add_trPr()
            repeat = OxmlElement("w:tblHeader")
            repeat.set(qn("w:val"), "true")
            tr_pr.append(repeat)
            flags, tints = payload.get("flags") or set(), payload.get("tints") or {}
            for n_row, r in enumerate(rows):
                cells = t.add_row().cells
                for i, (cell, v) in enumerate(zip(cells, r)):
                    text = "" if v is None else str(v)
                    tone = _cell_tone(text, (n_row, i) in flags)
                    cell_text(cell, text, bold=tone in ("strong", "warn"),
                              color=warn if tone == "warn" else muted if tone == "muted" else None,
                              align=WD_ALIGN_PARAGRAPH.RIGHT if numeric[i] else None)
                    if n_row in tints:
                        shade(cell, tints[n_row])
                    elif n_row % 2 == 1:
                        shade(cell, ZEBRA)
            fit_width(t, _column_widths(payload["headers"], payload.get("width_rows") or rows, 16.6, 0.19, 0.45))
            borders(t)
            if payload.get("note"):
                note = doc.add_paragraph()
                note.paragraph_format.space_before = Pt(3)
                lead = note.add_run(fx["note"])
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


def _text_units(v: Any) -> int:
    """Longest line in width units: CJK glyphs count 2, Latin letters/digits 1."""
    return max((sum(2 if ord(ch) >= 0x2E80 else 1 for ch in line) for line in str(v if v is not None else "").split("\n")), default=0)


def _column_widths(headers: List[str], rows: List[List[Any]], total: float, unit: float, pad: float) -> List[float]:
    """Short columns (codes, numbers, construct names) get exactly the room
    their longest value needs, so 「效能期望1」 or 0.148 never wraps; when the
    table is too wide, only the widest columns are narrowed (to a common
    cap), so long text wraps instead of numbers. unit / pad are the width of
    one text unit and of the cell padding, in the same measure as total
    (points for PDF, cm for Word)."""
    need = []
    for i, h in enumerate(headers):
        cells = max([_text_units(r[i]) for r in rows if i < len(r)] or [0])
        # A header may wrap between words, never inside one ("Hypothesi / s").
        longest_word = max((_text_units(w) for w in str(h).split()), default=0)
        need.append(max(cells, longest_word if str(h).isascii() else min(_text_units(h), 12), 2))
    natural = [n * unit + pad for n in need]
    if sum(natural) <= total:
        return [w * total / sum(natural) for w in natural]
    # Water-filling: find the cap L with sum(min(natural, L)) == total.
    lo, hi = 0.0, max(natural)
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(min(w, mid) for w in natural) > total:
            hi = mid
        else:
            lo = mid
    cap = lo
    if cap < 6 * unit + pad:  # far too many columns: share proportionally
        weights = [min(max(n, 6), 70) for n in need]
        return [total * w / sum(weights) for w in weights]
    widths = [min(w, cap) for w in natural]
    return [w * total / sum(widths) for w in widths]


# Colour emoji aren't in the PDF font and would print as empty boxes.
_EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")


_LATEX_SYMBOLS = {
    "rightarrow": "→", "to": "→", "leftarrow": "←", "Rightarrow": "⇒", "beta": "β", "alpha": "α", "rho": "ρ",
    "lambda": "λ", "chi": "χ", "sigma": "σ", "mu": "μ", "delta": "δ", "Delta": "Δ", "eta": "η", "gamma": "γ",
    "theta": "θ", "omega": "ω", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "approx": "≈",
    "times": "×", "pm": "±", "cdot": "·", "sqrt": "√", "infty": "∞",
}
_SUPERSCRIPTS = {"2": "²", "3": "³"}


def _latex_to_text(text: str) -> str:
    """The model writes math as LaTeX ($\\beta$, $p < 0.05$, $\\rightarrow$),
    which the chat page renders but a PDF would print as source."""
    def convert(m: "re.Match") -> str:
        body = m.group(1) or m.group(2) or ""
        body = re.sub(r"\\(?:text|mathrm|mathit|textbf)\{([^}]*)\}", r"\1", body)
        body = re.sub(r"\\([A-Za-z]+)", lambda c: _LATEX_SYMBOLS.get(c.group(1), c.group(1)), body)
        body = re.sub(r"\^\{?([23])\}?", lambda c: _SUPERSCRIPTS[c.group(1)], body)
        return body.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\$\$?([^$]+?)\$\$?|\\\((.+?)\\\)", convert, text)


def _md_inline(text: str) -> str:
    """Escaped text with **bold**, `code` and citation marks ⟦1⟧ as reportlab markup."""
    from xml.sax.saxutils import escape
    out = escape(_EMOJI.sub("", _latex_to_text(text)))
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    return re.sub(r"⟦([\d,]+)⟧", rf'<super><font color="#{ACCENT}">[\1]</font></super>', out)


def _md_flowables(text: str, st: Dict[str, Any], width: float) -> List[Any]:
    """The subset of markdown the assistant writes: paragraphs, headings,
    bullet / numbered lists, tables and rules."""
    from reportlab.lib import colors
    from reportlab.platypus import HRFlowable, Paragraph, Table, TableStyle

    out: List[Any] = []
    lines = text.replace("\r", "").split("\n")
    i, buf = 0, []

    def flush() -> None:
        if buf:
            out.append(Paragraph("<br/>".join(_md_inline(x) for x in buf), st["p"]))
            buf.clear()
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                n = max(len(r) for r in rows)
                rows = [r + [""] * (n - len(r)) for r in rows]
                data = [[Paragraph(_md_inline(c), st["head" if r == 0 else "cell"]) for c in row] for r, row in enumerate(rows)]
                t = Table(data, colWidths=_column_widths(rows[0], rows[1:] or rows, width, 4.9, 12), repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + ACCENT_SOFT)),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor("#" + ACCENT)),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor("#" + ACCENT)),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ]))
                out += [t, Paragraph("", st["p"])]
            continue
        if not stripped:
            flush()
        elif re.fullmatch(r"-{3,}|\*{3,}", stripped):
            flush()
            out.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#" + ACCENT_SOFT), spaceBefore=4, spaceAfter=4))
        elif re.match(r"#{1,6}\s", stripped):
            flush()
            out.append(Paragraph(_md_inline(re.sub(r"^#{1,6}\s+", "", stripped)), st["md_h"]))
        elif re.match(r"([-*•]|\d+[.)])\s+", stripped):
            flush()
            m = re.match(r"([-*•]|\d+[.)])\s+(.*)", stripped)
            level = (len(line) - len(line.lstrip(" "))) // 2
            bullet = "•" if m.group(1) in "-*•" else m.group(1)
            out.append(Paragraph(_md_inline(m.group(2)), st["li" if level == 0 else "li2"], bulletText=bullet))
        else:
            buf.append(stripped)
        i += 1
    flush()
    return out


def render_pdf(blocks: List[Block], landscape_page: bool = False, doc_title: str = "", lang: str = "zh") -> bytes:
    fx = FURNITURE[lang]
    from xml.sax.saxutils import escape

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (HRFlowable, KeepTogether, ListFlowable, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    font = _pdf_font()
    accent, soft, zebra, muted = (colors.HexColor("#" + c) for c in (ACCENT, ACCENT_SOFT, ZEBRA, MUTED))
    base = ParagraphStyle("base", fontName=font, fontSize=9.5, leading=14.5, wordWrap="CJK")
    st = {
        "cover_band": ParagraphStyle("cb", parent=base, fontSize=10, textColor=accent, spaceAfter=6),
        "cover_title": ParagraphStyle("ct", parent=base, fontSize=26, leading=34, textColor=accent, spaceAfter=8),
        "cover_sub": ParagraphStyle("cs", parent=base, fontSize=12, leading=18, textColor=muted, spaceAfter=26),
        "title": ParagraphStyle("t", parent=base, fontSize=20, leading=27, textColor=accent, spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base, fontSize=14, leading=20, textColor=accent, spaceBefore=14, spaceAfter=6, keepWithNext=1),
        "h2": ParagraphStyle("h2", parent=base, fontSize=11.5, leading=16, textColor=accent, spaceBefore=8, spaceAfter=4, keepWithNext=1),
        "p": ParagraphStyle("p", parent=base, spaceAfter=6),
        "note": ParagraphStyle("n", parent=base, fontSize=8.5, leading=12.5, textColor=muted, spaceAfter=6),
        "cap": ParagraphStyle("cap", parent=base, fontSize=10, leading=14, spaceBefore=10, spaceAfter=4),
        "cell": ParagraphStyle("c", parent=base, fontSize=8.8, leading=12),
        "cell_r": ParagraphStyle("cr", parent=base, fontSize=8.8, leading=12, alignment=TA_RIGHT),
        "head": ParagraphStyle("h", parent=base, fontSize=8.8, leading=12, textColor=accent),
        "head_r": ParagraphStyle("hr", parent=base, fontSize=8.8, leading=12, textColor=accent, alignment=TA_RIGHT),
        "box_title": ParagraphStyle("bt", parent=base, fontSize=11, leading=16, textColor=accent, spaceAfter=4),
        "info_k": ParagraphStyle("ik", parent=base, textColor=accent),
        "q": ParagraphStyle("q", parent=base, fontSize=10, leading=15, leftIndent=26, firstLineIndent=-26, spaceAfter=3),
        "md_h": ParagraphStyle("mdh", parent=base, fontSize=10.5, leading=15, textColor=accent, spaceBefore=4, spaceAfter=3),
        "li": ParagraphStyle("li", parent=base, leftIndent=14, bulletIndent=2, spaceAfter=2),
        "li2": ParagraphStyle("li2", parent=base, leftIndent=28, bulletIndent=16, spaceAfter=2),
        "who": ParagraphStyle("who", parent=base, fontSize=8.5, leading=12, textColor=accent, spaceBefore=8, spaceAfter=3),
        "ask": ParagraphStyle("ask", parent=base, backColor=soft, borderPadding=(5, 7, 5, 7), leftIndent=7, rightIndent=7,
                              spaceAfter=6),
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
            story += [Spacer(1, 55 * mm), para("SURVEY ANALYSIS ASSISTANT" if lang == "en" else "問卷分析助手", "cover_band"), para(payload["title"], "cover_title"),
                      para(payload.get("subtitle", ""), "cover_sub"), info_table(payload["info"])]
            if payload.get("note"):
                story += [Spacer(1, 6), para(payload["note"], "note")]
            story.append(PageBreak())
        elif kind == "header":
            story += [para(payload["title"], "title"), info_table(payload.get("info") or []), Spacer(1, 10)]
        elif kind == "summary":
            numbered = payload.get("numbered")
            inner = [para(payload.get("title", "摘要"), "box_title"),
                     ListFlowable([para(line, "p") for line in payload["lines"]],
                                  bulletType="1" if numbered else "bullet", start=None if numbered else "•",
                                  leftIndent=14 if numbered else 10, bulletColor=accent, bulletFontName=font,
                                  bulletFontSize=9.5, bulletFormat="%s." if numbered else None)]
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
        elif kind == "turn":
            if payload["role"] == "user":
                story += [para("你", "who"), Paragraph(_md_inline(payload["text"]).replace("\n", "<br/>"), st["ask"])]
            else:
                story.append(para("AI 助手", "who"))
                if payload.get("tools"):
                    story.append(para("執行的分析：" + "、".join(payload["tools"]), "note"))
                if payload.get("failed"):
                    story.append(Paragraph(f'<font color="#{WARN}">執行失敗：{escape("、".join(payload["failed"]))}</font>', st["note"]))
                story += _md_flowables(payload["text"], st, width)
                if payload.get("sources"):
                    sources = [Paragraph(f'<font color="#{ACCENT}">[{n}]</font> {escape(label)}　「…{escape(_EMOJI.sub("", excerpt))}…」', st["note"])
                               for n, label, excerpt in payload["sources"]]
                    story += [KeepTogether([para("引用來源", "note"), sources[0]])] + sources[1:]
                story.append(HRFlowable(width="100%", thickness=0.4, color=soft, spaceBefore=6, spaceAfter=2))
        elif kind == "qlist":
            for code, text in payload:
                story.append(Paragraph(f'<font color="#{ACCENT}"><b>{escape(code)}</b></font>&nbsp;&nbsp;{escape(text)}', st["q"]))
        elif kind == "image":
            from reportlab.platypus import Image
            img = Image(io.BytesIO(payload["png"]))
            scale = min(width / img.imageWidth, 120 * mm / img.imageHeight, 72 / 200)
            img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
            parts = [Paragraph(f'<font color="#{ACCENT}">{fx["figure"].format(n=payload["number"])}</font><i>{escape(payload["title"])}</i>', st["cap"]),
                     img]
            if payload.get("note"):
                parts.append(Paragraph(f'<i>{fx["note"]}</i>{escape(payload["note"])}', st["note"]))
            story += [KeepTogether(parts), Spacer(1, 4)]
        elif kind == "table":
            caption = Paragraph(f'<font color="#{ACCENT}">{fx["table"].format(n=payload["number"])}</font><i>{escape(payload["title"])}</i>', st["cap"])
            rows = payload["rows"]
            if not rows:
                story += [caption, para(fx["empty"], "note")]
                continue
            numeric = _numeric_columns(payload["headers"], rows)

            flags, tints = payload.get("flags") or set(), payload.get("tints") or {}

            def cell(v: Any, r: int, i: int) -> Paragraph:
                text = "" if v is None else str(v)
                style = "cell_r" if numeric[i] else "cell"
                body = escape(text).replace("\n", "<br/>")
                tone = _cell_tone(text, (r, i) in flags)
                if tone == "warn":
                    return Paragraph(f'<font color="#{WARN}"><b>{body}</b></font>', st[style])
                if tone == "strong":
                    return Paragraph(f"<b>{body}</b>", st[style])
                if tone == "muted":
                    return Paragraph(f'<font color="#{MUTED}">{body}</font>', st[style])
                return Paragraph(body, st[style])

            data = [[para(h, "head_r" if numeric[i] else "head") for i, h in enumerate(payload["headers"])]]
            data += [[cell(v, r, i) for i, v in enumerate(row)] for r, row in enumerate(rows)]
            t = Table(data, colWidths=_column_widths(payload["headers"], payload.get("width_rows") or rows, width, 4.9, 12), repeatRows=1)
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
            style += [("BACKGROUND", (0, r + 1), (-1, r + 1), colors.HexColor("#" + hexcolor)) for r, hexcolor in tints.items()]
            t.setStyle(TableStyle(style))
            parts = [caption, t]
            if payload.get("note"):
                parts.append(Paragraph(f'<i>{fx["note"]}</i>{escape(payload["note"])}', st["note"]))
            # Keep short tables with their caption and note; long ones may split.
            story.append(KeepTogether(parts) if len(rows) <= 15 else parts[0])
            if len(rows) > 15:
                story += parts[1:]
            story.append(Spacer(1, 4))

    # Never leave a heading alone at the bottom of a page: bundle it with
    # the flowable after it (keepWithNext doesn't hold across KeepTogether).
    merged: List[Any] = []
    i = 0
    while i < len(story):
        group = []
        while i < len(story) and isinstance(story[i], Paragraph) and story[i].style.name in ("h1", "h2"):
            group.append(story[i])
            i += 1
        if group:
            if i < len(story):
                nxt = story[i]
                # Flatten: a KeepTogether nested in another one measures as
                # far too tall and pushed short sections onto a new page.
                group += list(nxt._content) if isinstance(nxt, KeepTogether) else [nxt]
                i += 1
            merged.append(KeepTogether(group))
        else:
            merged.append(story[i])
            i += 1
    story = merged

    def furniture(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(font, 8)
        canvas.setFillColor(muted)
        canvas.setStrokeColor(soft)
        if doc.page > 1 or not any(k == "cover" for k, _ in blocks):
            canvas.line(margin, pagesize[1] - 12 * mm, pagesize[0] - margin, pagesize[1] - 12 * mm)
            canvas.drawString(margin, pagesize[1] - 10 * mm, doc_title)
        canvas.drawRightString(pagesize[0] - margin, 10 * mm, fx["page"].format(n=doc.page))
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=pagesize, leftMargin=margin, rightMargin=margin,
                      topMargin=18 * mm, bottomMargin=18 * mm, title=doc_title, author="Survey Analysis Assistant" if lang == "en" else "問卷分析助手").build(
        story, onFirstPage=furniture, onLaterPages=furniture)
    return buf.getvalue()


# ─── Excel workbook ───────────────────────────────────────────────────
# Sheets in the order a researcher uses them: the guide, the result tables
# (to paste into a thesis or re-format), the item verdicts, the respondent
# checks, then the data itself and the files needed to re-run the model.

XL_REVIEW = "FFF4D6"     # L1 建議複查 / 建議檢視
XL_EXCLUDED = "FBE3E1"   # excluded in the search / removed or to delete
XL_FLAG = "FBE3E1"       # a value that misses its threshold

GUIDE = [
    ("樣本基本資料", "每個人口統計變項各類別的人數與百分比", "論文第四章的樣本描述表"),
    ("題項描述統計", "每題的平均數、標準差、最小最大值、偏態、峰度", "題項描述與常態性說明"),
    ("假設檢定", "每條路徑的 β、t、p、95% CI、f² 與是否支持（R/seminr）", "撰寫結果章節、自行排版論文表格"),
    ("信效度", "各構面的 α、ρA、CR、AVE 與判定", "測量模型表格"),
    ("區別效度HTMT", "構面兩兩之間的 HTMT（下三角矩陣），≥ 0.85 以紅底標示", "區別效度表格"),
    ("Fornell-Larcker", "√AVE（對角線）與構面相關係數，未通過以紅底標示", "部分老師要求的區別效度補充判準"),
    ("共同方法變異", "Harman 單因子與 Kock 完全共線性 VIF", "回應審查者對單一來源問卷的質疑"),
    ("解釋力與預測力", "R²、調整後 R²、Q²predict", "結構模型表格"),
    ("題項清單", "每一題的代碼、負荷量、VIF、判定與建議", "決定下一版問卷要保留、修改或刪除哪些題目"),
    ("樣本品質", "觸發品質訊號的樣本（✓ 表示觸發）；黃底為建議複查", "回頭檢查可疑問卷"),
    ("樣本排除紀錄", "優化搜尋中每條路徑排除的樣本、Cook's D 與 L1 訊號", "說明探索性分析排除了誰"),
    ("原始資料", "上傳時的全部資料，前幾欄為標記（建議複查、依作答品質排除、因缺值未納入分析）；資料本身沒有修改", "追溯每一筆樣本"),
    ("優化後資料", "分析實際使用的資料：去掉依作答品質排除的樣本、研究者刪除的題項與 Stage A 移除的題項（有排除或刪題時才會出現）", "以相同資料重跑模型"),
    ("構面對照", "構面、題項欄位、反映性／形成性、所屬二階構面", "核對模型設定"),
    ("structural_model", "結構路徑（dependent → independent）", "與資料一起另存成 .xlsx，可重新上傳本系統或匯入 SmartPLS"),
]


ORIGINAL_MARKER_COLUMNS = ("原始檔案列號", "L1建議複查", "優化搜尋中被排除（路徑）", "依作答品質排除（理由）", "因缺值未納入分析")


def build_results_xlsx(bundle: Dict[str, Any], df: pd.DataFrame) -> bytes:
    from openpyxl.utils import get_column_letter

    model = bundle["model"]
    meta = bundle["meta"]
    dq = bundle.get("data_quality") or {}
    opt = bundle.get("optimization") or {}
    r_full = bundle.get("r_full") or {}
    r_paths = bundle.get("r_paths") or {}

    flagged = {r["index"]: r for r in dq.get("respondents") or [] if r.get("recommend_review")}
    excluded: Dict[Any, List[str]] = {}
    for e in opt.get("stage_b") or []:
        for idx in e.get("dropped_indices") or []:
            excluded.setdefault(idx, []).append(e.get("path"))

    # Markers first, so they stay in view next to the row number (frozen).
    quality_excluded = {e["file_row"]: e.get("reason", "") for e in bundle["meta"].get("excluded") or []}
    original = df.copy()
    # Rows dropped at upload for empty cells belong here too: the sheet is
    # the uploaded data, and it was one row short of the file.
    missing = bundle.get("missing_rows")
    missing_idx = set()
    if isinstance(missing, pd.DataFrame) and not missing.empty:
        missing_idx = set(missing.index)
        original = pd.concat([original, missing[[c for c in original.columns if c in missing.columns]]]).sort_index()
        original.insert(0, "因缺值未納入分析", ["是" if idx in missing_idx else "" for idx in original.index])
    rows = original.index
    original.insert(0, "依作答品質排除（理由）", [quality_excluded.get(_file_row(idx), "") for idx in rows])
    original.insert(0, "優化搜尋中被排除（路徑）", ["；".join(excluded.get(idx, [])) for idx in rows])
    original.insert(0, "L1建議複查", ["是" if idx in flagged else "" for idx in rows])
    original.insert(0, "原始檔案列號", [_file_row(idx) for idx in rows])

    sheets: List[Tuple[str, pd.DataFrame]] = []
    sample_rows, _ = _sample_rows(bundle)
    if sample_rows:
        sheets.append(("樣本基本資料", pd.DataFrame(sample_rows, columns=["變項", "類別", "人數", "百分比"])))
    if bundle.get("item_descriptives"):
        codes = _item_codes(model["constructs"])
        sheets.append(("題項描述統計", pd.DataFrame([{
            "構面": r["construct"], "代碼": codes.get(r["item"], r["item"]), "題目": _item_label(r["item"]), "N": r["n"],
            "平均數": r["mean"], "標準差": r["sd"], "最小值": r["min"], "最大值": r["max"], "偏態": r["skewness"], "峰度": r["kurtosis"],
        } for r in bundle["item_descriptives"]])))
    if r_paths:
        rows = []
        for h, p in _hypotheses(bundle):
            v = r_paths.get(p) or {}
            iv, dv = _split_path(p)
            rows.append({"假設": h, "路徑": p, "β": v.get("beta"), "t": v.get("t_stat"), "p": v.get("p_value"),
                         "CI 2.5%": v.get("ci_2_5"), "CI 97.5%": v.get("ci_97_5"), "f²": _f2(bundle, iv, dv),
                         "結果": _verdict(v)})
        sheets.append(("假設檢定", pd.DataFrame(rows)))
    rel = r_full.get("reliability") or {}
    if rel:
        formative = set(model.get("formative") or [])
        sheets.append(("信效度", pd.DataFrame([{
            "構面": c, "Cronbach's α": v.get("cronbach_alpha"), "ρA": v.get("rho_a"), "CR": v.get("composite_reliability"),
            "AVE": v.get("ave"), "判定": "—（形成性）" if c in formative else _rel_verdict(v),
        } for c, v in rel.items()])))
    order, pairs = _htmt_matrix(bundle)
    if pairs:
        sheets.append(("區別效度HTMT", pd.DataFrame(
            [{"構面": a, **{c: (_htmt_value(pairs, a, c) if j < i else None) for j, c in enumerate(order[:-1])}}
             for i, a in enumerate(order) if i > 0])))
    fl = bundle.get("fornell_larcker") or {}
    if fl.get("matrix"):
        cons = fl["constructs"]
        sheets.append(("Fornell-Larcker", pd.DataFrame(
            [{"構面": a, **{c: (fl["matrix"][a].get(c) if j <= i else None) for j, c in enumerate(cons)}} for i, a in enumerate(cons)])))
    cmv = bundle.get("cmv") or {}
    if cmv.get("harman_first_factor_pct") is not None:
        rows = [{"檢定": "Harman 單因子：第一因子解釋變異（%）", "數值": cmv["harman_first_factor_pct"], "判準": "< 50",
                 "結果": "通過" if cmv.get("harman_ok") else "未通過"}]
        rows += [{"檢定": f"完全共線性 VIF：{c}", "數值": v, "判準": "< 3.3", "結果": "通過" if v < 3.3 else "未通過"}
                 for c, v in (cmv.get("full_collinearity_vif") or {}).items()]
        sheets.append(("共同方法變異", pd.DataFrame(rows)))
    r2 = r_full.get("r_squared") or {}
    if r2:
        q2 = _q2_by_construct(bundle)
        sheets.append(("解釋力與預測力", pd.DataFrame([{
            "依變數": dv, "R²": v.get("r_squared"), "調整後 R²": v.get("adj_r_squared"), "解釋力": _r2_label(v.get("r_squared")),
            "Q²predict（各題平均）": (q2.get(dv) or {}).get("q2"),
            "Q²predict（最小）": (q2.get(dv) or {}).get("q2_min"),
            "PLS 誤差較小的題數": f"{q2[dv]['beats']} / {q2[dv]['n']}" if dv in q2 else None,
            "比較指標": (q2.get(dv) or {}).get("metric"),
            "預測力": (q2.get(dv) or {}).get("level"),
            "主要依變數": "是" if (q2.get(dv) or {}).get("key_target") else "",
        } for dv, v in r2.items()])))
    sheets.append(("題項清單", pd.DataFrame(item_assessment(bundle),
                                         columns=["構面", "代碼", "題目", "負荷量", "VIF", "判定", "建議", "欄位名稱"])))

    signals = dq.get("signals_used") or []
    quality = sorted((r for r in dq.get("respondents") or [] if r.get("signal_count")),
                     key=lambda r: (-r.get("signal_count", 0), _file_row(r["index"]) or 0))
    sheets.append(("樣本品質", pd.DataFrame([{
        "原始檔案列號": _file_row(r["index"]), "建議複查": "是" if r.get("recommend_review") else "",
        "整份答案相同": "✓" if r.get("all_identical") else "≈（90% 以上）" if r.get("nearly_identical") else "",
        "訊號數": r.get("signal_count"),
        **{SIGNAL_SHORT.get(s, s): ("✓" if s in (r.get("signals_triggered") or []) else "") for s in signals},
        "離群距離D²": (r.get("values") or {}).get("mahalanobis_d2"),
        "最長連續相同題數": (r.get("values") or {}).get("longest_run"),
        "作答標準差": (r.get("values") or {}).get("irv"),
    } for r in quality]) if quality else pd.DataFrame({"說明": ["沒有任何樣本觸發品質訊號"]})))

    exclusion_rows = []
    for e in opt.get("stage_b") or []:
        cooks = e.get("dropped_cooks_d") or {}
        for idx in e.get("dropped_indices") or []:
            r = flagged.get(idx) or {}
            exclusion_rows.append({
                "路徑": e.get("path"), "原始檔案列號": _file_row(idx),
                "Cook's D（該路徑迴歸）": cooks.get(idx, cooks.get(str(idx))),
                "L1 觸發訊號": "、".join(SIGNAL_SHORT.get(s, s) for s in r.get("signals_triggered") or []),
                "該路徑搜尋後 p": e.get("final_p"),
            })
    sheets.append(("樣本排除紀錄", pd.DataFrame(exclusion_rows) if exclusion_rows else
                   pd.DataFrame({"說明": ["沒有執行優化搜尋，或沒有任何路徑透過排除樣本達到顯著"]})))
    sheets.append(("原始資料", original))
    removed_items = {i for r in opt.get("removed_items") or [] for i in r["items"]}
    removed_items |= {r["item"] for r in model.get("removed_by_user") or [] if r["item"] in df.columns}
    if removed_items or quality_excluded:
        analysed = df[[(_file_row(i) not in quality_excluded) for i in df.index]]
        sheets.append(("優化後資料", analysed.drop(columns=sorted(removed_items))))
    higher_order = model.get("higher_order") or {}
    construct_rows = [{
        "構面": c, "題數": len(items), "測量方式": "形成性" if c in (model.get("formative") or []) else "反映性",
        "所屬二階構面": "、".join(n for n, s in higher_order.items() if c in (s.get("dimensions") or [])),
        "欄位名稱": "；".join(items),
    } for c, items in model["constructs"].items()]
    construct_rows += [{"構面": n, "題數": 0, "測量方式": f"二階（{'形成性' if s.get('formative') else '反映性'}）",
                        "所屬二階構面": "一階構面：" + "、".join(s.get("dimensions") or []), "欄位名稱": "（由一階構面組成）"}
                       for n, s in higher_order.items()]
    sheets.append(("構面對照", pd.DataFrame(construct_rows)))
    sheets.append(("structural_model", pd.DataFrame([{"dependent": dv, "independent": iv}
                                                     for dv, ivs in model["structural"].items() for iv in ivs],
                                                    columns=["dependent", "independent"])))

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, frame in sheets:
            frame.to_excel(w, sheet_name=name, index=False)
        _write_guide(w.book.create_sheet("說明", 0), meta, [n for n, _ in sheets])
        _style_workbook(w.book, data_sheets={"原始資料", "優化後資料"})
        w.book.active = 0
    return buf.getvalue()


def _write_guide(ws, meta: Dict[str, Any], present: List[str]) -> None:
    """A readable cover sheet instead of a one-column table."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    accent_font = Font(bold=True, color=ACCENT)
    rule = Border(bottom=Side(style="thin", color=ACCENT))
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 2
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 62
    ws.column_dimensions["D"].width = 44
    ws["B2"] = "分析成果資料"
    ws["B2"].font = Font(bold=True, size=18, color=ACCENT)
    ws["B3"] = "問卷分析助手匯出"
    ws["B3"].font = Font(color=MUTED)
    r = 5
    for k, v in [("資料檔", meta.get("filename") or "—"), ("有效樣本數", meta.get("rows")),
                 ("研究設計宣告", f"#{meta.get('declaration_id')}" if meta.get("declaration_id") else "尚未建立"),
                 ("產生時間", meta.get("generated_at")), ("資料雜湊值（SHA-256）", meta.get("dataset_hash"))]:
        ws.cell(r, 2, k).font = accent_font
        ws.cell(r, 3, v).alignment = Alignment(horizontal="left")
        for c in (2, 3, 4):
            ws.cell(r, c).border = rule
        r += 1
    r += 1
    for c, h in zip((2, 3, 4), ("工作表", "內容", "什麼時候用")):
        cell = ws.cell(r, c, h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=ACCENT)
    r += 1
    for name, what, when in GUIDE:
        if name not in present:
            continue
        ws.cell(r, 2, name).font = Font(bold=True)
        ws.cell(r, 3, what)
        ws.cell(r, 4, when).font = Font(color=MUTED)
        for c in (2, 3, 4):
            ws.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
            ws.cell(r, c).border = Border(bottom=Side(style="hair", color="C9D6D4"))
        r += 1
    r += 1
    ws.cell(r, 2, "顏色").font = accent_font
    r += 1
    for fill, text in [(XL_REVIEW, "黃底：L1 建議複查的樣本、建議檢視措辭的題目"),
                       (XL_EXCLUDED, "紅底：優化搜尋中被排除的樣本、建議刪除或已刪除的題目、未達判準的數值")]:
        ws.cell(r, 2).fill = PatternFill("solid", fgColor=fill)
        ws.cell(r, 3, text)
        r += 1
    r += 1
    ws.cell(r, 2, "注意").font = accent_font
    ws.cell(r, 3, EXPLORATORY_NOTE).alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=r, start_column=3, end_row=r, end_column=4)
    ws.row_dimensions[r].height = 48
    ws.sheet_properties.tabColor = ACCENT


def _style_workbook(wb, data_sheets: set) -> None:
    """Accent header row, frozen header and filter, widths from content
    (CJK counted double, capped), wrapped long text, 3-decimal statistics,
    and tints for what needs attention."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    head_fill = PatternFill("solid", fgColor=ACCENT)
    head_font = Font(bold=True, color="FFFFFF")
    line = Border(bottom=Side(style="hair", color="C9D6D4"))
    fills = {k: PatternFill("solid", fgColor=v) for k, v in
             {"review": XL_REVIEW, "excluded": XL_EXCLUDED, "flag": XL_FLAG}.items()}
    flag_font = Font(bold=True, color=WARN)

    def units(v) -> int:
        return max((sum(2 if ord(ch) >= 0x2E80 else 1 for ch in part) for part in str(v if v is not None else "").split("\n")), default=0)

    for ws in wb.worksheets:
        if ws.title == "說明":
            continue
        is_data = ws.title in data_sheets
        ws.sheet_properties.tabColor = "9DB8B5" if is_data or ws.title in ("構面對照", "structural_model") else ACCENT
        header = [c.value for c in ws[1]]
        for c in ws[1]:
            c.fill, c.font = head_fill, head_font
            c.alignment = Alignment(vertical="center", horizontal="center" if is_data else "left", wrap_text=True)
        # Data sheets: the item wording is the column name -- keep columns
        # narrow and let the header wrap instead of 60-character-wide columns.
        ws.row_dimensions[1].height = 90 if is_data else 30
        markers = sum(1 for c in ws[1] if c.value in ORIGINAL_MARKER_COLUMNS) if ws.title == "原始資料" else 0
        ws.freeze_panes = f"{get_column_letter(markers + 1)}2" if markers else ("B2" if ws.title in ("區別效度HTMT", "優化後資料") else "A2")
        if ws.max_row > 1:
            ws.auto_filter.ref = ws.dimensions
        for idx, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 400)), start=1):
            name = col[0].value
            longest = max(units(c.value) for c in col[1:]) if len(col) > 1 else 0
            if is_data:
                width = 14 if idx > markers else max(units(name) + 2, 10)
            else:
                width = min(max(longest, units(name), 6) + 3, 56)
            ws.column_dimensions[get_column_letter(idx)].width = width
            wrap = not is_data and longest > 56
            for c in col[1:]:
                if isinstance(c.value, float) and not is_data:
                    c.number_format = "0.000"
                c.alignment = Alignment(vertical="top" if wrap or not is_data else "center",
                                        horizontal="center" if is_data or c.value in ("✓", "是") else None,
                                        wrap_text=wrap)
                c.border = line

        def tint_rows(column: str, test, fill) -> None:
            if column not in header:
                return
            j = header.index(column) + 1
            for r in range(2, ws.max_row + 1):
                if test(ws.cell(r, j).value):
                    for c in ws[r]:
                        c.fill = fill

        def flag_cells(column: str, test) -> None:
            if column not in header:
                return
            j = header.index(column) + 1
            for r in range(2, ws.max_row + 1):
                if test(ws.cell(r, j).value):
                    ws.cell(r, j).fill, ws.cell(r, j).font = fills["flag"], flag_font

        low = (lambda cut: lambda v: isinstance(v, (int, float)) and v < cut)
        if ws.title == "原始資料":
            tint_rows("L1建議複查", lambda v: v == "是", fills["review"])
            tint_rows("優化搜尋中被排除（路徑）", lambda v: bool(v), fills["excluded"])
            tint_rows("依作答品質排除（理由）", lambda v: bool(v), fills["excluded"])
            tint_rows("因缺值未納入分析", lambda v: v == "是", fills["excluded"])
        elif ws.title == "題項清單":
            tint_rows("判定", lambda v: isinstance(v, str) and v.startswith("保留・"), fills["review"])
            tint_rows("判定", lambda v: isinstance(v, str) and v.startswith(VERDICT_ATTENTION), fills["excluded"])
            flag_cells("負荷量", low(0.70))
            flag_cells("VIF", lambda v: isinstance(v, (int, float)) and v > 5)
        elif ws.title == "樣本品質":
            tint_rows("建議複查", lambda v: v == "是", fills["review"])
        elif ws.title == "假設檢定":
            flag_cells("結果", lambda v: v in ("不支持", "顯著（負向）"))
        elif ws.title == "信效度":
            for col, cut in (("Cronbach's α", 0.7), ("ρA", 0.7), ("CR", 0.7), ("AVE", 0.5)):
                flag_cells(col, low(cut))
            flag_cells("判定", lambda v: v == "未達")
        elif ws.title == "區別效度HTMT":
            for col in header[1:]:
                flag_cells(col, lambda v: isinstance(v, (int, float)) and v >= 0.85)
        elif ws.title == "題項描述統計":
            flag_cells("偏態", lambda v: isinstance(v, (int, float)) and abs(v) > 2)
            flag_cells("峰度", lambda v: isinstance(v, (int, float)) and abs(v) > 7)
        elif ws.title == "共同方法變異":
            flag_cells("結果", lambda v: v == "未通過")
        elif ws.title == "Fornell-Larcker":
            # an off-diagonal correlation at or above either construct's √AVE
            diag = {ws.cell(r, 1).value: ws.cell(r, r).value for r in range(2, ws.max_row + 1)}
            for r in range(2, ws.max_row + 1):
                for j in range(2, r):
                    v, a, b = ws.cell(r, j).value, ws.cell(r, 1).value, header[j - 1]
                    if isinstance(v, (int, float)) and abs(v) >= min(diag.get(a) or 9, diag.get(b) or 9):
                        ws.cell(r, j).fill, ws.cell(r, j).font = fills["flag"], flag_font


# ─── public builders ──────────────────────────────────────────────────

REPORT_TITLE = {"zh": "問卷診斷與優化分析報告", "en": "Questionnaire Diagnosis and Optimization Report"}


def build_report_docx(bundle: Dict[str, Any], lang: str = "zh") -> bytes:
    return render_docx(report_blocks(bundle, lang), doc_title=REPORT_TITLE[lang], lang=lang)


def build_report_pdf(bundle: Dict[str, Any], lang: str = "zh") -> bytes:
    return render_pdf(report_blocks(bundle, lang), doc_title=REPORT_TITLE[lang], lang=lang)


def build_item_list_docx(bundle: Dict[str, Any], lang: str = "zh") -> bytes:
    return render_docx(item_list_blocks(bundle, lang), doc_title="Final Item List" if lang == "en" else "題項定稿清單", lang=lang)


def build_audit_pdf(bundle: Dict[str, Any], lang: str = "zh") -> bytes:
    return render_pdf(audit_blocks(bundle, lang), landscape_page=True,
                      doc_title="Audit Trail Appendix" if lang == "en" else "稽核紀錄附錄", lang=lang)


def build_transcript_pdf(bundle: Dict[str, Any]) -> bytes:
    return render_pdf(transcript_blocks(bundle), doc_title="對話紀錄")


PACKAGE_FILES = [
    ("分析報告.docx", build_report_docx),
    ("分析報告.pdf", build_report_pdf),
    ("題項定稿清單.docx", build_item_list_docx),
    ("稽核紀錄附錄.pdf", build_audit_pdf),
    ("對話紀錄.pdf", build_transcript_pdf),
]


ENGLISH_REPORT_FILES = [
    ("Analysis_Report_EN.docx", lambda bundle: build_report_docx(bundle, "en")),
    ("Analysis_Report_EN.pdf", lambda bundle: build_report_pdf(bundle, "en")),
    ("Item_List_EN.docx", lambda bundle: build_item_list_docx(bundle, "en")),
    ("Audit_Appendix_EN.pdf", lambda bundle: build_audit_pdf(bundle, "en")),
]


RESULTS_XLSX = "分析成果資料.xlsx"
ALL_PACKAGE_NAMES = [n for n, _ in PACKAGE_FILES] + [RESULTS_XLSX] + [n for n, _ in ENGLISH_REPORT_FILES]
# Files whose content uses the R run (reports, item verdicts on R loadings,
# workbook result sheets); the audit appendix and transcript don't.
NEEDS_R = {"分析報告.docx", "分析報告.pdf", "題項定稿清單.docx", RESULTS_XLSX, "Analysis_Report_EN.docx", "Analysis_Report_EN.pdf",
           "Item_List_EN.docx"}


def build_package_zip(bundle: Dict[str, Any], df: pd.DataFrame, english: bool = False,
                      files: Optional[List[str]] = None) -> bytes:
    """Deliverables in one zip, from one bundle (one R run for all of them).
    files: only these (names from ALL_PACKAGE_NAMES); default is every
    Chinese deliverable, plus the English report when english=True."""
    wanted = set(files) if files else {n for n in ALL_PACKAGE_NAMES if english or not n.endswith(("_EN.docx", "_EN.pdf"))}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, build in PACKAGE_FILES + ENGLISH_REPORT_FILES:
            if name in wanted:
                z.writestr(name, build(bundle))
        if RESULTS_XLSX in wanted:
            z.writestr(RESULTS_XLSX, build_results_xlsx(bundle, df))
    return buf.getvalue()
