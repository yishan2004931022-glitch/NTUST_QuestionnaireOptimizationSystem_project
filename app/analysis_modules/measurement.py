"""Measurement modules, computed in R: exploratory factor analysis
(efa_wrapper.R, psych) and reliability (stats_wrapper.R: psych::alpha with
Feldt CI, single-factor McDonald's ω, item-total statistics)."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import pandas as pd

from .base import AnalysisModule, IntegrityRule, RFailed, Session, call_r, fmt_p, fmt_r, needs_constructs, needs_data, r3

EFA_MIN_N = 50
LOADING_MIN = 0.40
CROSS_LOADING = 0.30


# ─── Item selection, shared by both modules ─────────────────────────────

def _groups(session: Session, args: dict) -> Dict[str, List[str]]:
    """Items to analyse, grouped by construct. `items` overrides the
    declaration; `constructs` narrows it."""
    if args.get("items"):
        return {"指定題目": [str(i) for i in args["items"]]}
    cd = session.get("construct_dict") or {}
    wanted = [str(c) for c in (args.get("constructs") or cd)]
    return {c: list(cd[c]) for c in wanted if c in cd}


def _all_items(groups: Dict[str, List[str]]) -> List[str]:
    return list(dict.fromkeys(i for items in groups.values() for i in items))


def items_known(session: Session, args: dict) -> Optional[str]:
    cd = session.get("construct_dict") or {}
    unknown_c = [c for c in args.get("constructs") or [] if str(c) not in cd]
    if unknown_c:
        return f"{'、'.join(map(str, unknown_c))} 不是已宣告的構面（目前的構面：{'、'.join(cd) or '無'}）。"
    df = session["df"]
    items = _all_items(_groups(session, args))
    missing = [i for i in items if i not in df.columns]
    if missing:
        return f"資料裡沒有這些欄位：{'、'.join(missing)}。"
    non_numeric = [i for i in items if not pd.api.types.is_numeric_dtype(df[i])]
    if non_numeric:
        return f"這些欄位不是數值，不能做這項分析：{'、'.join(non_numeric)}。"
    return None


# ─── Reliability ─────────────────────────────────────────────────────────

def reliability_groups_ok(session: Session, args: dict) -> Optional[str]:
    groups = _groups(session, args)
    if not groups:
        return "沒有可分析的構面。"
    short = [c for c, items in groups.items() if len(items) < 2]
    if short:
        return f"{'、'.join(short)} 只有 1 題，信度係數需要至少 2 題。"
    return None


def compute_reliability(session: Session, args: dict) -> dict:
    df = session["df"]
    groups = _groups(session, args)
    items = _all_items(groups)
    safe = {i: f"x{k + 1}" for k, i in enumerate(items)}
    back = {v: k for k, v in safe.items()}
    gsafe = {f"g{k + 1}": c for k, c in enumerate(groups)}
    try:
        raw = call_r(df[items].apply(pd.to_numeric, errors="coerce").rename(columns=safe),
                     {"analysis": "reliability", "groups": {g: [safe[i] for i in groups[c]] for g, c in gsafe.items()}})
    except RFailed as e:
        return {"error": str(e)}
    out, flags = {}, []
    for g, construct in gsafe.items():
        v = raw["reliability"][g]
        alpha = float(v["alpha"])
        rows = [{"item": back[r["item"]], "corrected_item_total_r": r3(r["corrected_item_total_r"]),
                 "alpha_if_deleted": r3(r.get("alpha_if_deleted"))} for r in v["item_statistics"]]
        out[construct] = {"items": groups[construct], "n": int(v["n"]), "alpha": r3(alpha),
                          "alpha_ci95": [r3(x) for x in v["alpha_ci95"]], "omega": r3(v.get("omega")),
                          "item_statistics": rows}
        if alpha < 0.70:
            flags.append(f"{construct} 的 α = {alpha:.3f}，低於 .70。")
        if alpha > 0.95:
            flags.append(f"{construct} 的 α = {alpha:.3f}，高於 .95，題目可能過度重複。")
        negative = [r["item"] for r in rows if (r["corrected_item_total_r"] or 0) < 0]
        if negative:
            flags.append(f"{construct} 的 {'、'.join(negative)} 與其他題負相關，可能是反向題還沒反向計分；"
                         "反向計分前的 α 不能報告。")
    return {"reliability": out, "flags": flags, "engine": f"R {raw.get('r_version', '')} / psych",
            "alpha_if_deleted_note": ("「刪除該題後 α」只用來診斷題目，不是刪題依據。刪題要有內容效度或測量標準的理由，"
                                      "宣告後才刪的題目會列為事後修改；不要建議使用者刪題直到 α 達標。")}


def report_reliability(result: dict) -> Dict[str, List[str]]:
    zh, en = [], []
    for c, v in result["reliability"].items():
        lo, hi = v["alpha_ci95"]
        omega_zh = f"，McDonald's ω = {fmt_r(v['omega'])}" if v.get("omega") is not None else ""
        omega_en = f", McDonald's ω = {fmt_r(v['omega'])}" if v.get("omega") is not None else ""
        zh.append(f"{c}（{len(v['items'])} 題，n = {v['n']}）的 Cronbach's α = {fmt_r(v['alpha'])}，"
                  f"95% CI [{fmt_r(lo)}, {fmt_r(hi)}]{omega_zh}。")
        en.append(f"{c} ({len(v['items'])} items, n = {v['n']}): Cronbach's α = {fmt_r(v['alpha'])}, "
                  f"95% CI [{fmt_r(lo)}, {fmt_r(hi)}]{omega_en}.")
    return {"zh": zh, "en": en}


RELIABILITY = AnalysisModule(
    name="check_reliability",
    family="measurement",
    label_zh="信度分析",
    label_en="Reliability analysis",
    description=(
        "計算各構面的 Cronbach's α（含 95% 信賴區間）、McDonald's ω，以及每題的校正後題目-總分相關與刪除該題後的 α。"
        "使用者問信度、α、內部一致性，或還沒跑 PLS-SEM 前想先看量表品質時用。constructs 可只分析部分構面；"
        "items 可分析一組未宣告的題目。數字照工具結果的 report 引用。"),
    parameters={"type": "object", "properties": {
        "constructs": {"type": "array", "items": {"type": "string"}, "description": "只分析這些已宣告的構面；不帶就全部"},
        "items": {"type": "array", "items": {"type": "string"}, "description": "分析這組題目（不依宣告的構面）"},
    }},
    compute=compute_reliability,
    preconditions=[needs_data, needs_constructs, items_known, reliability_groups_ok],
    integrity_rules=[IntegrityRule(
        "alpha_hunting",
        re.compile(r"(刪|拿掉|移除|去掉).{0,12}(直到|到).{0,6}(alpha|α|信度|cronbach).{0,8}(過|達到|達標|超過|大於|高於|>|≥)",
                   re.IGNORECASE),
        "一題一題刪到 α 達標，是讓信度看起來合格的資料驅動刪題。刪題要依內容效度或事前訂好的測量標準（例如負荷量），"
        "說明理由後會列為事後修改並在報告中揭露；α 未達標也可以照實報告並討論。",
            message_en="Deleting items one by one until α passes is data-driven item removal that makes reliability look acceptable. Remove items on content validity or measurement criteria set in advance (such as loadings); with a stated reason the removal is recorded as post hoc and disclosed in the report. An α below the cutoff can also be reported as it is and discussed.")],
    report=report_reliability,
    progress="正在計算信度（Cronbach's α、McDonald's ω）",
    progress_en="Computing reliability in R (Cronbach's α, McDonald's ω)",
)


# ─── Exploratory factor analysis ─────────────────────────────────────────

def efa_items_ok(session: Session, args: dict) -> Optional[str]:
    items = _all_items(_groups(session, args))
    if len(items) < 3:
        return "探索性因素分析至少需要 3 題。"
    n = int(session["df"][items].dropna().shape[0])
    if n < EFA_MIN_N:
        return f"完整作答的樣本只有 {n} 筆，探索性因素分析至少需要 {EFA_MIN_N} 筆，結果會不穩定，所以沒有執行。"
    if n <= len(items):
        return f"樣本數（{n}）沒有多於題數（{len(items)}），無法做因素分析。"
    nf = args.get("n_factors")
    if nf is not None and not (1 <= int(nf) < len(items)):
        return f"因素個數要介於 1 到 {len(items) - 1}。"
    return None


def _efa_runner():
    # Looked up at call time so tests can replace it without R.
    from app import r_bridge
    return r_bridge.run_efa


def compute_efa(session: Session, args: dict) -> dict:
    groups = _groups(session, args)
    items = _all_items(groups)
    data = session["df"][items].apply(pd.to_numeric, errors="coerce").dropna()
    nf = args.get("n_factors")
    try:
        raw = _efa_runner()(data, max_factors=min(10, len(items) - 1), n_factors=None if nf is None else int(nf), items_chosen=True)
    except Exception as e:  # RBridgeError, missing R
        return {"error": f"R 執行探索性因素分析失敗：{e}"}

    loadings = raw.get("loadings") or {}
    item_rows, weak, cross = [], [], []
    for item in items:
        vals = {f: v for f, v in (loadings.get(item) or {}).items() if v is not None}
        if not vals:
            continue
        ranked = sorted(vals.items(), key=lambda kv: -abs(kv[1]))
        primary, primary_val = ranked[0]
        second_val = ranked[1][1] if len(ranked) > 1 else 0.0
        row = {"item": item, "factor": primary, "loading": round(primary_val, 3),
               "communality": (raw.get("communalities") or {}).get(item)}
        item_rows.append(row)
        if abs(primary_val) < LOADING_MIN:
            weak.append(item)
        if abs(second_val) >= CROSS_LOADING:
            cross.append(item)

    declared = {}
    if not args.get("items") and session.get("construct_dict"):
        by_item = {r["item"]: r["factor"] for r in item_rows}
        for c, its in groups.items():
            factors = [by_item[i] for i in its if i in by_item]
            if factors:
                top = max(set(factors), key=factors.count)
                declared[c] = {"factor": top, "items_on_other_factors": [i for i in its if by_item.get(i) not in (None, top)]}

    warnings = []
    kmo = raw.get("kmo")
    if kmo is not None and kmo < 0.60:
        warnings.append(f"KMO = {kmo:.2f}，低於 .60，資料不太適合做因素分析。")
    bart = raw.get("bartlett") or {}
    if bart.get("p") is not None and bart["p"] >= 0.05:
        warnings.append("Bartlett 球形檢定不顯著，題目之間的相關可能不足以抽取因素。")
    if len(data) < 5 * len(items):
        warnings.append(f"樣本數 {len(data)} 少於題數的 5 倍（{5 * len(items)}），因素結構可能不穩定。")
    if nf is not None and raw.get("par_suggest") not in (None, int(nf)):
        warnings.append(f"平行分析建議 {raw['par_suggest']} 個因素，這次依使用者指定抽取 {int(nf)} 個；報告時兩者都要寫。")

    return {
        "n": int(len(data)), "items": items,
        "n_factors": raw.get("efa_factors"), "n_factors_source": "user" if nf is not None else "parallel_analysis",
        "parallel_analysis_suggests": raw.get("par_suggest"),
        "kmo": kmo, "bartlett": bart or None,
        "variance_explained": raw.get("variance_explained"),
        "factor_correlations": raw.get("factor_correlations"),
        "rotation": raw.get("rotation") or "oblimin", "extraction": raw.get("extraction") or "minres",
        "item_loadings": item_rows, "loadings_matrix": loadings,
        "weak_items": weak, "cross_loading_items": cross,
        "declared_vs_efa": declared or None,
        "warnings": warnings,
        "same_sample_note": ("若之後要在同一份樣本上做驗證性分析（PLS-SEM 測量模型或 CFA），"
                             "依 EFA 調整的題目歸屬屬於事後修改；理想做法是分割樣本或另收資料驗證。"),
    }


def report_efa(result: dict) -> Dict[str, List[str]]:
    k, n = result["n_factors"], result["n"]
    src_zh = "依平行分析" if result["n_factors_source"] == "parallel_analysis" else "依研究者指定"
    src_en = "based on parallel analysis" if result["n_factors_source"] == "parallel_analysis" else "as specified by the researcher"
    zh = [f"以最小殘差法（minres）搭配 oblimin 斜交轉軸，對 {len(result['items'])} 題（n = {n}）進行探索性因素分析，{src_zh}抽取 {k} 個因素。"]
    en = [f"An exploratory factor analysis (minimum residual extraction, oblimin rotation) of {len(result['items'])} items "
          f"(n = {n}) retained {k} factor{'s' if k != 1 else ''} {src_en}."]
    if result.get("kmo") is not None:
        b = result.get("bartlett") or {}
        btxt = (f"，Bartlett 球形檢定 χ²({b['df']}) = {b['chisq']:.2f}，{fmt_p(b['p'])}" if b.get("chisq") is not None else "")
        btxt_en = (f", Bartlett's test χ²({b['df']}) = {b['chisq']:.2f}, {fmt_p(b['p'])}" if b.get("chisq") is not None else "")
        zh.append(f"KMO = {fmt_r(result['kmo'])}{btxt}。")
        en.append(f"KMO = {fmt_r(result['kmo'])}{btxt_en}.")
    ve = result.get("variance_explained")
    if isinstance(ve, dict) and ve.get("cumulative") is not None:
        zh.append(f"{k} 個因素合計解釋 {ve['cumulative'] * 100:.1f}% 的變異。")
        en.append(f"The factors together explained {ve['cumulative'] * 100:.1f}% of the variance.")
    if result["weak_items"]:
        zh.append(f"{'、'.join(result['weak_items'])} 的最大負荷量低於 {fmt_r(LOADING_MIN)}。")
        en.append(f"{', '.join(result['weak_items'])} had no loading above {fmt_r(LOADING_MIN)}.")
    if result["cross_loading_items"]:
        zh.append(f"{'、'.join(result['cross_loading_items'])} 在第二個因素的負荷量也達 {fmt_r(CROSS_LOADING)} 以上（交叉負荷）。")
        en.append(f"{', '.join(result['cross_loading_items'])} cross-loaded (≥ {fmt_r(CROSS_LOADING)}) on a second factor.")
    return {"zh": zh, "en": en}


EFA = AnalysisModule(
    name="run_efa",
    family="measurement",
    label_zh="探索性因素分析",
    label_en="Exploratory factor analysis",
    description=(
        "用 R（psych）做探索性因素分析：KMO、Bartlett 球形檢定、平行分析建議的因素個數、oblimin 轉軸後的負荷量、"
        "交叉負荷與低負荷題目，並對照已宣告的構面。使用者想知道題目會分成幾個因素、題目歸屬是否跟宣告一致、"
        "或量表是新編／改編時用。n_factors 只在使用者明確指定因素個數時帶；不帶就依平行分析。"
        "工具結果的 warnings 與 same_sample_note 要轉告使用者。"),
    parameters={"type": "object", "properties": {
        "constructs": {"type": "array", "items": {"type": "string"}, "description": "只分析這些構面的題目；不帶就全部已宣告的題目"},
        "items": {"type": "array", "items": {"type": "string"}, "description": "分析這組題目（不依宣告的構面）"},
        "n_factors": {"type": "integer", "description": "使用者明確指定的因素個數；不帶就依平行分析"},
    }},
    compute=compute_efa,
    preconditions=[needs_data, needs_constructs, items_known, efa_items_ok],
    integrity_rules=[IntegrityRule(
        "efa_fit_hunting",
        re.compile(r"(刪|拿掉|移除|去掉|換|調|改|試).{0,14}(直到|到|看哪個).{0,12}"
                   r"(因素|因子|構面|結構|歸屬).{0,8}(符合|吻合|一致|對上|一樣|最好看|漂亮)"),
        "反覆刪題或更換因素個數，直到因素結構符合預期，是資料驅動的模型搜尋。因素個數請依平行分析或事前理由決定；"
        "要刪題請說明依據（例如負荷量 < .40、交叉負荷），這些修改會列為事後修改並在報告中揭露。",
            message_en="Repeatedly deleting items or changing the number of factors until the structure matches expectations is a data-driven model search. Decide the number of factors by parallel analysis or a prior rationale; item removals need a stated basis (for example a loading below .40 or a cross-loading) and are recorded as post hoc and disclosed.")],
    report=report_efa,
    progress="正在用 R 做探索性因素分析（平行分析與 oblimin 轉軸）",
    progress_en="Running the exploratory factor analysis in R (parallel analysis, oblimin rotation)",
)
