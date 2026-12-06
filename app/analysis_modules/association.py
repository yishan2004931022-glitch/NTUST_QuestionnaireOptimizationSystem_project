"""Correlation (Pearson / Spearman with Holm-adjusted p) and multiple
linear regression (OLS, optional hierarchical control block) via
pingouin and statsmodels."""
from __future__ import annotations

import re
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from .base import AnalysisModule, IntegrityRule, Session, fmt_p, fmt_r, needs_data
from .group_comparison import _code_str

MAX_VARIABLES = 15
VIF_WARN = 5.0


def _variable(session: Session, name: str) -> Tuple[pd.Series, str]:
    df, cd = session["df"], session.get("construct_dict") or {}
    if name in cd:
        return df[cd[name]].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False), name
    return pd.to_numeric(df[name], errors="coerce"), name


def _check_numeric(session: Session, names: List[str]) -> Optional[str]:
    df, cd = session["df"], session.get("construct_dict") or {}
    unknown = [n for n in names if n not in cd and n not in df.columns]
    if unknown:
        return f"{'、'.join(unknown)} 不是已宣告的構面，也不是資料欄位。"
    non_numeric = [n for n in names if n not in cd and not pd.api.types.is_numeric_dtype(df[n])]
    if non_numeric:
        return f"{'、'.join(non_numeric)} 不是數值欄位。"
    return None


# ─── Correlation ─────────────────────────────────────────────────────────

def corr_vars_ok(session: Session, args: dict) -> Optional[str]:
    names = [str(v) for v in args.get("variables") or (session.get("construct_dict") or {})]
    if len(names) < 2:
        return "相關分析至少要 2 個變數（構面或數值欄位）；還沒宣告構面時請在 variables 指定。"
    if len(names) > MAX_VARIABLES:
        return f"一次最多 {MAX_VARIABLES} 個變數。"
    if (args.get("method") or "pearson") not in ("pearson", "spearman"):
        return "method 只能是 pearson 或 spearman。"
    return _check_numeric(session, names)


def compute_correlation(session: Session, args: dict) -> dict:
    names = [str(v) for v in args.get("variables") or (session.get("construct_dict") or {})]
    method = args.get("method") or "pearson"
    data = pd.DataFrame({n: _variable(session, n)[0] for n in names})
    desc = {n: {"mean": round(float(data[n].mean()), 3), "sd": round(float(data[n].std(ddof=1)), 3),
                "n": int(data[n].notna().sum())} for n in names}
    pairs = []
    for a, b in combinations(names, 2):
        sub = data[[a, b]].dropna()
        c = pg.corr(sub[a], sub[b], method=method).iloc[0]
        lo, hi = c["CI95%"]
        pairs.append({"a": a, "b": b, "n": int(c["n"]), "r": round(float(c["r"]), 3), "p": float(c["p-val"]),
                      "ci95": [round(float(lo), 3), round(float(hi), 3)]})
    if pairs:
        adjusted = multipletests([p["p"] for p in pairs], method="holm")[1]
        for p, adj in zip(pairs, adjusted):
            p["p_holm"] = float(adj)
    matrix = {a: {b: None for b in names} for a in names}
    for p in pairs:
        matrix[p["a"]][p["b"]] = matrix[p["b"]][p["a"]] = p["r"]
    for a in names:
        matrix[a][a] = 1.0
    return {"method": method, "variables": names, "descriptives": desc, "matrix": matrix, "pairs": pairs,
            "multiplicity_note": (f"共 {len(pairs)} 組相關；p_holm 是 Holm 校正後的 p 值。只挑顯著的相關報告屬於選擇性報告，"
                                  "相關矩陣要完整呈現。"),
            "causality_note": "相關不代表因果；橫斷面問卷資料只能說兩者有關聯。"}


def report_correlation(r: dict) -> Dict[str, List[str]]:
    sym = "r" if r["method"] == "pearson" else "rₛ"
    name_zh = "Pearson 積差相關" if r["method"] == "pearson" else "Spearman 等級相關"
    zh = [f"以{name_zh}分析 {len(r['variables'])} 個變數之間的關係（共 {len(r['pairs'])} 組，Holm 校正）。"]
    en = [f"{'Pearson' if r['method'] == 'pearson' else 'Spearman'} correlations among {len(r['variables'])} variables "
          f"({len(r['pairs'])} pairs, Holm-adjusted)."]
    for p in r["pairs"]:
        direction_zh = "正相關" if p["r"] > 0 else "負相關"
        zh.append(f"{p['a']} 與 {p['b']}：{sym}({p['n'] - 2}) = {fmt_r(p['r'])}，{fmt_p(p['p'])}"
                  f"（Holm 校正後 {fmt_p(p['p_holm'])}），{direction_zh if p['p_holm'] < 0.05 else '校正後未達顯著'}。")
        en.append(f"{p['a']} and {p['b']}: {sym}({p['n'] - 2}) = {fmt_r(p['r'])}, {fmt_p(p['p'])} (Holm-adjusted {fmt_p(p['p_holm'])}).")
    return {"zh": zh, "en": en}


RUN_CORRELATION = AnalysisModule(
    name="run_correlation",
    family="association",
    label_zh="相關分析",
    label_en="Correlation analysis",
    description=(
        "計算構面（題目平均分數）或數值欄位之間的相關矩陣：r、95% CI、p 值與 Holm 校正後的 p 值，以及平均數與標準差。"
        "variables 不帶就用全部已宣告的構面。method 預設 pearson；資料是順序尺度或使用者事先指定時才用 spearman。"
        "相關矩陣要完整呈現，不要只挑顯著的報告。"),
    parameters={"type": "object", "properties": {
        "variables": {"type": "array", "items": {"type": "string"}, "description": "構面名稱或數值欄位；不帶就全部構面"},
        "method": {"type": "string", "enum": ["pearson", "spearman"]},
    }},
    compute=compute_correlation,
    preconditions=[needs_data, corr_vars_ok],
    report=report_correlation,
    progress="正在計算相關矩陣",
)


# ─── Multiple regression ─────────────────────────────────────────────────

def reg_vars_ok(session: Session, args: dict) -> Optional[str]:
    dv = str(args.get("dependent") or "")
    ivs = [str(v) for v in args.get("predictors") or []]
    controls = [str(v) for v in args.get("controls") or []]
    if not dv or not ivs:
        return "要指定 dependent（依變數）與 predictors（自變數）。"
    if dv in ivs + controls or set(ivs) & set(controls):
        return "依變數、自變數、控制變數不能重複。"
    problem = _check_numeric(session, [dv] + ivs)
    if problem:
        return problem
    df = session["df"]
    missing = [c for c in controls if c not in df.columns and c not in (session.get("construct_dict") or {})]
    if missing:
        return f"資料裡沒有這些控制變數：{'、'.join(missing)}。"
    y, X, _, _ = _design(session, args)
    n, k = len(y), X.shape[1] - 1
    if n < k + 10:
        return f"完整資料只有 {n} 筆，對 {k} 個預測項太少（至少要 {k + 10} 筆），迴歸結果會不穩定，所以沒有執行。"
    return None


def _design(session: Session, args: dict) -> Tuple[pd.Series, pd.DataFrame, List[str], List[str]]:
    """y, X (with constant), the control columns and predictor columns in X.
    Categorical controls (non-numeric, or a labelled or demographic column
    with ≤ 10 codes) become dummies against their first category."""
    df = session["df"]
    labels = session.get("value_labels") or {}
    dv = str(args["dependent"])
    ivs = [str(v) for v in args["predictors"]]
    frame = pd.DataFrame({dv: _variable(session, dv)[0]})
    for v in ivs:
        frame[v] = _variable(session, v)[0]
    control_cols: List[str] = []
    for c in [str(v) for v in args.get("controls") or []]:
        col = df[c] if c in df.columns else _variable(session, c)[0]
        demographic = c in labels or c in (session.get("demographic_columns") or [])
        categorical = (not pd.api.types.is_numeric_dtype(col)) or (demographic and col.nunique() <= 10)
        if categorical:
            codes = col.map(lambda v: None if pd.isna(v) else _code_str(v))
            dummies = pd.get_dummies(codes, prefix=c, drop_first=True, dtype=float)
            dummies[codes.isna()] = np.nan
            for d in dummies.columns:
                code = d[len(c) + 1:]
                name = f"{c}={labels.get(c, {}).get(code, code)}"
                frame[name] = dummies[d]
                control_cols.append(name)
        else:
            frame[c] = pd.to_numeric(col, errors="coerce")
            control_cols.append(c)
    frame = frame.dropna()
    X = sm.add_constant(frame[control_cols + ivs], has_constant="add")
    return frame[dv], X, control_cols, ivs


def _fit_table(y: pd.Series, X: pd.DataFrame) -> Tuple[object, List[dict]]:
    fit = sm.OLS(y, X).fit()
    sd_y = y.std(ddof=1)
    ci = fit.conf_int()
    rows = []
    for name in X.columns:
        if name == "const":
            continue
        sd_x = X[name].std(ddof=1)
        rows.append({"term": name, "B": round(float(fit.params[name]), 3), "SE": round(float(fit.bse[name]), 3),
                     "beta": round(float(fit.params[name] * sd_x / sd_y), 3) if sd_x > 0 else None,
                     "t": round(float(fit.tvalues[name]), 3), "p": float(fit.pvalues[name]),
                     "ci95": [round(float(ci.loc[name, 0]), 3), round(float(ci.loc[name, 1]), 3)]})
    return fit, rows


def compute_regression(session: Session, args: dict) -> dict:
    y, X, controls, ivs = _design(session, args)
    fit, rows = _fit_table(y, X)
    vif = {}
    if X.shape[1] > 2:
        for i, name in enumerate(X.columns):
            if name != "const":
                vif[name] = round(float(variance_inflation_factor(X.values, i)), 3)
    for r in rows:
        r["vif"] = vif.get(r["term"])
    cooks = fit.get_influence().cooks_distance[0]
    influential = int((cooks > 4 / len(y)).sum())
    result = {"dependent": str(args["dependent"]), "predictors": ivs, "controls": controls, "n": int(len(y)),
              "coefficients": rows, "r2": round(float(fit.rsquared), 3), "adj_r2": round(float(fit.rsquared_adj), 3),
              "F": round(float(fit.fvalue), 3), "df1": int(fit.df_model), "df2": int(fit.df_resid), "p": float(fit.f_pvalue),
              "durbin_watson": round(float(durbin_watson(fit.resid)), 3),
              "influential_cases": influential, "warnings": []}
    if controls:
        base_fit = sm.OLS(y, X[["const"] + controls]).fit()
        d_r2 = fit.rsquared - base_fit.rsquared
        df_num, df_den = len(ivs), fit.df_resid
        f_change = (d_r2 / df_num) / ((1 - fit.rsquared) / df_den)
        from scipy.stats import f as f_dist
        result["hierarchical"] = {"step1_r2": round(float(base_fit.rsquared), 3), "delta_r2": round(float(d_r2), 3),
                                  "F_change": round(float(f_change), 3), "df1": df_num, "df2": int(df_den),
                                  "p": float(f_dist.sf(f_change, df_num, df_den))}
    high = [t for t, v in vif.items() if v > VIF_WARN]
    if high:
        result["warnings"].append(f"{'、'.join(high)} 的 VIF 大於 {VIF_WARN:g}，共線性高，個別係數不穩定。")
    if influential:
        result["warnings"].append(f"有 {influential} 筆觀察值的 Cook's distance 大於 4/n，可能影響結果；"
                                  "不要只因為影響結果就刪除，刪除要有作答品質的理由，並報告刪除前後的結果。")
    result["causality_note"] = "迴歸係數表示控制其他變數後的關聯，橫斷面資料不能據此推論因果。"
    return result


def report_regression(r: dict) -> Dict[str, List[str]]:
    zh, en = [], []
    if r.get("hierarchical"):
        h = r["hierarchical"]
        zh.append(f"第一步放入控制變數（{'、'.join(r['controls'])}），R² = {fmt_r(h['step1_r2'])}；"
                  f"第二步加入{'、'.join(r['predictors'])}後，ΔR² = {fmt_r(h['delta_r2'])}，"
                  f"ΔF({h['df1']}, {h['df2']}) = {h['F_change']:.2f}，{fmt_p(h['p'])}。")
        en.append(f"Step 1 entered the controls ({', '.join(r['controls'])}), R² = {fmt_r(h['step1_r2'])}; adding "
                  f"{', '.join(r['predictors'])} in step 2 gave ΔR² = {fmt_r(h['delta_r2'])}, "
                  f"F({h['df1']}, {h['df2']}) = {h['F_change']:.2f}, {fmt_p(h['p'])}.")
    zh.append(f"整體模型 F({r['df1']}, {r['df2']}) = {r['F']:.2f}，{fmt_p(r['p'])}，R² = {fmt_r(r['r2'])}，"
              f"調整後 R² = {fmt_r(r['adj_r2'])}（n = {r['n']}）。")
    en.append(f"The model was {'' if r['p'] < 0.05 else 'not '}significant, F({r['df1']}, {r['df2']}) = {r['F']:.2f}, "
              f"{fmt_p(r['p'])}, R² = {fmt_r(r['r2'])}, adjusted R² = {fmt_r(r['adj_r2'])} (n = {r['n']}).")
    for c in r["coefficients"]:
        if c["term"] in r["predictors"]:
            beta = f"β = {fmt_r(c['beta'])}" if c["beta"] is not None else f"B = {c['B']:.2f}"
            zh.append(f"{c['term']} 對 {r['dependent']}：{beta}，t = {c['t']:.2f}，{fmt_p(c['p'])}。")
            en.append(f"{c['term']} → {r['dependent']}: {beta}, t = {c['t']:.2f}, {fmt_p(c['p'])}.")
    return {"zh": zh, "en": en}


RUN_REGRESSION = AnalysisModule(
    name="run_regression",
    family="association",
    label_zh="多元迴歸分析",
    label_en="Multiple linear regression",
    description=(
        "多元線性迴歸（OLS）：未標準化 B、標準誤、標準化 β、t、p、95% CI、VIF、R²、調整後 R²、F 檢定、Durbin-Watson 與高影響力觀察值數。"
        "dependent 與 predictors 帶構面（題目平均）或數值欄位；controls 帶控制變數（類別欄位會自動轉成虛擬變數），"
        "有控制變數時做階層迴歸並報告 ΔR²。變數要依使用者的研究問題決定，不要為了顯著而增減變數或刪除觀察值。"),
    parameters={"type": "object", "properties": {
        "dependent": {"type": "string", "description": "依變數：構面或數值欄位"},
        "predictors": {"type": "array", "items": {"type": "string"}, "description": "自變數：構面或數值欄位"},
        "controls": {"type": "array", "items": {"type": "string"}, "description": "控制變數（第一步放入）"},
    }, "required": ["dependent", "predictors"]},
    compute=compute_regression,
    preconditions=[needs_data, reg_vars_ok],
    integrity_rules=[
        IntegrityRule("predictor_shopping", re.compile(
            r"((加|加入|放入|放|拿掉|刪|移除|去掉|換|試).{0,8}(控制變數|自變數|預測變數|變數|共變數)"
            r"|(控制變數|自變數|預測變數|共變數).{0,6}(換|加|減|拿掉|刪|移除|增減|加減)).{0,14}"
            r"(直到|看會不會|看能不能|讓|使|才會).{0,8}(顯著|有影響)"),
            "增減自變數或控制變數直到出現顯著，是 p-hacking。模型要依研究問題與文獻事先決定；"
            "若有理論理由要改模型，兩個版本都要報告，並註明修改是看過結果後做的。"),
        IntegrityRule("outlier_trimming", re.compile(
            r"(刪|拿掉|移除|去掉|排除).{0,8}(極端值|離群值|outlier|影響點).{0,14}(讓|使|直到|看會不會|看能不能).{0,8}顯著",
            re.IGNORECASE),
            "為了讓結果顯著而刪除離群值，是 p-hacking。刪除要依事先訂好的標準或作答品質問題（例如注意力檢核未通過），"
            "並報告刪除前後的結果。"),
    ],
    report=report_regression,
    progress="正在跑多元迴歸",
)
