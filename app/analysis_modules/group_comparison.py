"""Group comparisons (t test, one-way ANOVA and their rank-based
alternatives) and the chi-square test of independence (pingouin)."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pingouin as pg

from .base import AnalysisModule, IntegrityRule, Session, fmt_p, fmt_r, needs_data

MAX_GROUPS = 10
MIN_PER_GROUP = 2
SMALL_GROUP = 15
MULTIPLICITY_WARN = 5

TWO_GROUP = {"welch_t", "student_t", "mann_whitney"}
MULTI_GROUP = {"welch_anova", "anova", "kruskal"}
METHOD_NAMES = {
    "welch_t": ("Welch t 檢定", "Welch's t test"), "student_t": ("獨立樣本 t 檢定（假設變異數相等）", "Student's t test"),
    "mann_whitney": ("Mann-Whitney U 檢定", "Mann-Whitney U test"),
    "welch_anova": ("Welch 單因子變異數分析", "Welch's one-way ANOVA"), "anova": ("單因子變異數分析", "one-way ANOVA"),
    "kruskal": ("Kruskal-Wallis 檢定", "Kruskal-Wallis test"),
}


# ─── Variables ───────────────────────────────────────────────────────────

def _code_str(v) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _label(session: Session, column: str, code) -> str:
    labels = (session.get("value_labels") or {}).get(column) or {}
    c = _code_str(code)
    return f"{labels[c]}（{c}）" if c in labels else c


def _outcome(session: Session, name: str) -> Tuple[pd.Series, str]:
    df, cd = session["df"], session.get("construct_dict") or {}
    if name in cd:
        return df[cd[name]].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False), f"{name}（{len(cd[name])} 題平均）"
    return pd.to_numeric(df[name], errors="coerce"), name


def _frame(session: Session, args: dict) -> pd.DataFrame:
    y, _ = _outcome(session, str(args["outcome"]))
    g = session["df"][str(args["group"])]
    out = pd.DataFrame({"y": y, "g": g}).dropna()
    groups = [str(x) for x in args.get("groups") or []]
    if groups:
        out = out[out["g"].map(_code_str).isin(groups)]
    return out


def compare_vars_ok(session: Session, args: dict) -> Optional[str]:
    df, cd = session["df"], session.get("construct_dict") or {}
    outcome, group = str(args.get("outcome") or ""), str(args.get("group") or "")
    if not outcome or not group:
        return "要指定 outcome（依變數：構面或數值欄位）與 group（分組欄位）。"
    if outcome not in cd and outcome not in df.columns:
        return f"{outcome} 不是已宣告的構面，也不是資料欄位。"
    if outcome in df.columns and outcome not in cd and not pd.api.types.is_numeric_dtype(df[outcome]):
        return f"{outcome} 不是數值欄位，不能當依變數；兩個類別變數的關聯請用卡方檢定（test_association）。"
    if group not in df.columns:
        return f"資料裡沒有 {group} 這個欄位。"
    data = _frame(session, args)
    counts = data["g"].value_counts()
    if len(counts) < 2:
        return f"{group} 只有 {len(counts)} 組，至少要 2 組才能比較。"
    if len(counts) > MAX_GROUPS:
        return f"{group} 有 {len(counts)} 個不同值，看起來是連續變數而不是分組；連續變數之間的關係請用相關或迴歸。"
    tiny = [_label(session, group, k) for k, v in counts.items() if v < MIN_PER_GROUP]
    if tiny:
        return f"{'、'.join(tiny)} 這幾組少於 {MIN_PER_GROUP} 人，無法比較；可以用 groups 只比較其他組，或先跟使用者討論是否合併類別（要有事前理由）。"
    method = args.get("method") or "auto"
    if method != "auto" and method not in METHOD_NAMES:
        return f"不支援的方法 {method}（可用：auto、{'、'.join(METHOD_NAMES)}）。"
    if method in TWO_GROUP and len(counts) != 2:
        return f"{METHOD_NAMES[method][0]} 只能比較 2 組，這裡有 {len(counts)} 組；請用 welch_anova、anova 或 kruskal。"
    if method in MULTI_GROUP and len(counts) < 3:
        return f"只有 2 組，請用 t 檢定（welch_t）或 mann_whitney。"
    return None


# ─── Compare groups ──────────────────────────────────────────────────────

def _omega_sq(data: pd.DataFrame) -> float:
    grand = data["y"].mean()
    ss_b = sum(len(v) * (v.mean() - grand) ** 2 for _, v in data.groupby("g")["y"])
    ss_t = float(((data["y"] - grand) ** 2).sum())
    k, n = data["g"].nunique(), len(data)
    ms_w = (ss_t - ss_b) / (n - k)
    return float((ss_b - (k - 1) * ms_w) / (ss_t + ms_w))


def compute_compare(session: Session, args: dict) -> dict:
    outcome, group = str(args["outcome"]), str(args["group"])
    _, outcome_label = _outcome(session, outcome)
    data = _frame(session, args)
    keys = sorted(data["g"].unique(), key=lambda v: (str(type(v)), v))
    k = len(keys)
    requested = args.get("method") or "auto"
    method = ("welch_t" if k == 2 else "welch_anova") if requested == "auto" else requested

    desc = [{"group": _label(session, group, key), "n": int(len(v)), "mean": round(float(v.mean()), 3),
             "sd": round(float(v.std(ddof=1)), 3) if len(v) > 1 else None}
            for key in keys for v in [data.loc[data["g"] == key, "y"]]]
    levene = pg.homoscedasticity(data, dv="y", group="g").iloc[0]
    assumptions = {"levene_W": round(float(levene["W"]), 3), "levene_p": float(levene["pval"])}

    res: Dict = {"method": method, "method_source": "default" if requested == "auto" else "user"}
    if method in ("welch_t", "student_t"):
        a, b = (data.loc[data["g"] == key, "y"] for key in keys)
        t = pg.ttest(a, b, correction=(method == "welch_t")).iloc[0]
        lo, hi = t["CI95%"]
        res.update({"t": round(float(t["T"]), 3), "df": round(float(t["dof"]), 2), "p": float(t["p-val"]),
                    "mean_diff_ci95": [round(float(lo), 3), round(float(hi), 3)],
                    "cohens_d": round(float(t["cohen-d"]), 3),
                    "hedges_g": round(float(pg.compute_effsize(a, b, eftype="hedges")), 3)})
    elif method == "mann_whitney":
        a, b = (data.loc[data["g"] == key, "y"] for key in keys)
        u = pg.mwu(a, b).iloc[0]
        res.update({"U": round(float(u["U-val"]), 2), "p": float(u["p-val"]), "rank_biserial_r": round(float(u["RBC"]), 3)})
    elif method in ("welch_anova", "anova"):
        f = (pg.welch_anova if method == "welch_anova" else pg.anova)(data=data, dv="y", between="g").iloc[0]
        res.update({"F": round(float(f["F"]), 3), "df1": round(float(f["ddof1"]), 2), "df2": round(float(f["ddof2"]), 2),
                    "p": float(f["p-unc"]), "eta_sq": round(float(f["np2"]), 3), "omega_sq": round(_omega_sq(data), 3)})
        ph = pg.pairwise_gameshowell(data=data, dv="y", between="g") if method == "welch_anova" else \
            pg.pairwise_tukey(data=data, dv="y", between="g")
        pcol = "pval" if "pval" in ph.columns else "p-tukey"
        res["post_hoc"] = {"method": "Games-Howell" if method == "welch_anova" else "Tukey HSD",
                           "pairs": [{"a": _label(session, group, r["A"]), "b": _label(session, group, r["B"]),
                                      "diff": round(float(r["diff"]), 3), "p_adjusted": float(r[pcol]),
                                      "hedges_g": round(float(r["hedges"]), 3)} for _, r in ph.iterrows()]}
    else:  # kruskal
        h = pg.kruskal(data=data, dv="y", between="g").iloc[0]
        n = len(data)
        res.update({"H": round(float(h["H"]), 3), "df": int(h["ddof1"]), "p": float(h["p-unc"]),
                    "epsilon_sq": round(float(h["H"]) * (n + 1) / (n * n - 1), 3)})

    warnings = []
    small = [d["group"] for d in desc if d["n"] < SMALL_GROUP]
    if small:
        warnings.append(f"{'、'.join(small)} 少於 {SMALL_GROUP} 人，檢定力低、結果不穩定。")
    if method in ("student_t", "anova") and assumptions["levene_p"] < 0.05:
        warnings.append("Levene 檢定顯示各組變異數不相等，這個方法假設變異數相等；預設的 Welch 版本不需要這個假設。")

    run = session.setdefault("group_comparisons_run", [])
    earlier = [r for r in run if r["outcome"] == outcome and r["group"] == group and r["method"] != method]
    run.append({"outcome": outcome, "group": group, "method": method})
    if earlier:
        res["method_switch_note"] = (f"這組比較之前已經用 {METHOD_NAMES[earlier[0]['method']][0]} 跑過，這次改用 {METHOD_NAMES[method][0]}；"
                                     "看過結果後換方法屬於事後選擇，報告時兩個結果都要寫，並說明換方法的理由。")
    if len(run) >= MULTIPLICITY_WARN:
        warnings.append(f"這次對話已經做了 {len(run)} 次組間比較；比較越多，偶然出現顯著的機會越大，"
                        "報告時要寫出全部比較的次數，必要時做多重比較校正（例如 Holm）。")

    return {"outcome": outcome_label, "group": group, "n": int(len(data)), "groups": desc,
            "assumptions": assumptions, **res, "warnings": warnings,
            "exploratory": bool(earlier)}


def report_compare(r: dict) -> Dict[str, List[str]]:
    zh_name, en_name = METHOD_NAMES[r["method"]]
    g = "、".join(f"{d['group']}（n = {d['n']}，M = {d['mean']:.2f}，SD = {d['sd']:.2f}）" for d in r["groups"] if d["sd"] is not None)
    g_en = "; ".join(f"{d['group']} (n = {d['n']}, M = {d['mean']:.2f}, SD = {d['sd']:.2f})" for d in r["groups"] if d["sd"] is not None)
    m = r["method"]
    if m in ("welch_t", "student_t"):
        stat = f"t({r['df']:.2f}) = {r['t']:.2f}, {fmt_p(r['p'])}, Hedges' g = {r['hedges_g']:.2f}"
    elif m == "mann_whitney":
        stat = f"U = {r['U']:.1f}, {fmt_p(r['p'])}, r = {fmt_r(r['rank_biserial_r'])}"
    elif m in ("welch_anova", "anova"):
        stat = f"F({r['df1']:.0f}, {r['df2']:.2f}) = {r['F']:.2f}, {fmt_p(r['p'])}, ω² = {fmt_r(r['omega_sq'])}"
    else:
        stat = f"H({r['df']}) = {r['H']:.2f}, {fmt_p(r['p'])}, ε² = {fmt_r(r['epsilon_sq'])}"
    zh = [f"以{zh_name}比較不同{r['group']}在{r['outcome']}上的差異：{stat}。", f"各組：{g}。"]
    en = [f"A {en_name} compared {r['outcome']} across {r['group']} groups: {stat}.", f"Groups: {g_en}."]
    ph = r.get("post_hoc")
    if ph:
        sig = [p for p in ph["pairs"] if p["p_adjusted"] < 0.05]
        zh.append(f"{ph['method']} 事後比較：" + ("；".join(f"{p['a']} 與 {p['b']} 差 {p['diff']:.2f}（{fmt_p(p['p_adjusted'])}）" for p in sig)
                                               if sig else "沒有任何兩組的差異達顯著") + "。")
        en.append(f"{ph['method']} post hoc comparisons: " + ("; ".join(f"{p['a']} vs {p['b']}, difference = {p['diff']:.2f}, {fmt_p(p['p_adjusted'])}" for p in sig)
                                                            if sig else "no pair differed significantly") + ".")
    return {"zh": zh, "en": en}


COMPARE_GROUPS = AnalysisModule(
    name="compare_groups",
    family="group_comparison",
    label_zh="組間差異比較（t 檢定／ANOVA）",
    label_en="Group comparison (t test / ANOVA)",
    description=(
        "比較不同組別（例如性別、年級）在某個構面平均分數或數值欄位上的差異。2 組預設用 Welch t 檢定、3 組以上預設用 Welch 單因子 ANOVA"
        "加 Games-Howell 事後比較（不假設變異數相等），並附效果量。outcome 帶構面名稱（用題目平均）或數值欄位；group 帶分組欄位。"
        "method 只在使用者事先明確指定時帶（student_t、anova、mann_whitney、kruskal）；不要為了得到顯著而換方法。"
        "groups 可只比較部分組別。工具結果的 warnings 與 method_switch_note 要轉告使用者。"),
    parameters={"type": "object", "properties": {
        "outcome": {"type": "string", "description": "依變數：構面名稱或數值欄位"},
        "group": {"type": "string", "description": "分組欄位（類別變數）"},
        "groups": {"type": "array", "items": {"type": "string"}, "description": "只比較這些組別代碼；不帶就全部"},
        "method": {"type": "string", "enum": ["auto", *METHOD_NAMES], "description": "預設 auto（Welch）"},
    }, "required": ["outcome", "group"]},
    compute=compute_compare,
    preconditions=[needs_data, compare_vars_ok],
    integrity_rules=[
        IntegrityRule("test_shopping", re.compile(
            r"(換|改|試|用).{0,8}(其他|別的|另一個|另一種|不同的?|每一種|各種).{0,6}(檢定|方法|統計).{0,14}(看|直到|會不會|能不能|哪個).{0,8}顯著"),
            "換不同的檢定方法直到出現顯著，是 p-hacking。方法要在看結果前依資料型態決定（預設 Welch，不假設變異數相等）；"
            "已經用其他方法跑過的話，兩個結果都要報告。"),
        IntegrityRule("subgroup_fishing", re.compile(
            r"(分組|切|拆|子群|子樣本|每個|各個|不同).{0,10}(找|看|試|跑).{0,8}(哪(一|個|些)?組|哪些|哪個).{0,10}(顯著|有差)"
            r"|(合併|併).{0,10}(組|類別).{0,10}(直到|看會不會|看能不能).{0,6}(顯著|有差)"),
            "逐一切分子群或合併類別去找哪裡顯著，是資料驅動的搜尋，偶然顯著的機會很高。要比較的分組應依研究問題事先決定；"
            "探索性的比較要全部報告並註明是探索、做多重比較校正。"),
    ],
    report=report_compare,
    progress="正在比較組間差異",
)


# ─── Chi-square test of independence ─────────────────────────────────────

def assoc_vars_ok(session: Session, args: dict) -> Optional[str]:
    df = session["df"]
    a, b = str(args.get("row") or ""), str(args.get("column") or "")
    if not a or not b:
        return "要指定 row 與 column 兩個類別欄位。"
    missing = [c for c in (a, b) if c not in df.columns]
    if missing:
        return f"資料裡沒有這些欄位：{'、'.join(missing)}。"
    if a == b:
        return "row 與 column 要是兩個不同的欄位。"
    for c in (a, b):
        k = df[c].dropna().nunique()
        if k < 2:
            return f"{c} 只有 {k} 個類別，無法檢定。"
        if k > 20:
            return f"{c} 有 {k} 個不同值，看起來不是類別變數；卡方檢定用於兩個類別變數。"
    return None


def compute_association(session: Session, args: dict) -> dict:
    a, b = str(args["row"]), str(args["column"])
    data = session["df"][[a, b]].dropna().copy()
    data[a] = data[a].map(lambda v: _label(session, a, v))
    data[b] = data[b].map(lambda v: _label(session, b, v))
    expected, observed, stats = pg.chi2_independence(data, x=a, y=b, correction=False)
    pearson = stats[stats["test"] == "pearson"].iloc[0]
    low = float((expected.values < 5).mean())
    result = {"row": a, "column": b, "n": int(len(data)),
              "observed": {str(r): {str(c): int(v) for c, v in row.items()} for r, row in observed.iterrows()},
              "chi2": round(float(pearson["chi2"]), 3), "df": int(pearson["dof"]), "p": float(pearson["pval"]),
              "cramers_v": round(float(pearson["cramer"]), 3),
              "expected_below_5_pct": round(low * 100, 1), "warnings": []}
    if low > 0.20:
        result["warnings"].append(f"{low * 100:.0f}% 的格子期望次數小於 5，卡方近似不可靠。")
        if observed.shape == (2, 2):
            from scipy.stats import fisher_exact
            odds, p = fisher_exact(observed.values)
            result["fisher_exact"] = {"odds_ratio": round(float(odds), 3), "p": float(p)}
            result["warnings"].append("2×2 表已改附 Fisher 精確檢定，報告時以 Fisher 的 p 值為準。")
        else:
            result["warnings"].append("可以考慮依理論合併類別（要有事前理由，不能為了顯著而合併）。")
    return result


def report_association(r: dict) -> Dict[str, List[str]]:
    stat = f"χ²({r['df']}, N = {r['n']}) = {r['chi2']:.2f}, {fmt_p(r['p'])}, Cramér's V = {fmt_r(r['cramers_v'])}"
    zh = [f"以卡方獨立性檢定分析{r['row']}與{r['column']}的關聯：{stat}。"]
    en = [f"A chi-square test of independence examined the association between {r['row']} and {r['column']}: {stat}."]
    if r.get("fisher_exact"):
        fe = r["fisher_exact"]
        zh.append(f"因期望次數過小，改以 Fisher 精確檢定：OR = {fe['odds_ratio']:.2f}，{fmt_p(fe['p'])}。")
        en.append(f"Because expected counts were small, Fisher's exact test was used: OR = {fe['odds_ratio']:.2f}, {fmt_p(fe['p'])}.")
    return {"zh": zh, "en": en}


TEST_ASSOCIATION = AnalysisModule(
    name="test_association",
    family="group_comparison",
    label_zh="卡方獨立性檢定",
    label_en="Chi-square test of independence",
    description=(
        "檢定兩個類別變數（例如性別與使用頻率分組）是否有關聯：交叉表、卡方、Cramér's V；期望次數過小時提醒，2×2 表附 Fisher 精確檢定。"
        "row、column 帶兩個類別欄位。"),
    parameters={"type": "object", "properties": {
        "row": {"type": "string", "description": "第一個類別欄位"},
        "column": {"type": "string", "description": "第二個類別欄位"},
    }, "required": ["row", "column"]},
    compute=compute_association,
    preconditions=[needs_data, assoc_vars_ok],
    report=report_association,
    progress="正在做卡方獨立性檢定",
)
