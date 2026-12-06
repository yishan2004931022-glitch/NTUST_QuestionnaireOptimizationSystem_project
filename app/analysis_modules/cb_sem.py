"""Confirmatory factor analysis and covariance-based SEM (R/lavaan).

lavaan needs syntactic names, so items and constructs are mapped to x1..,
f1.. here and mapped back in the result. AVE, CR, Fornell-Larcker and
HTMT are computed from lavaan's standardized loadings and the item
correlations."""
from __future__ import annotations

import re
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import AnalysisModule, IntegrityRule, Session, fmt_p, fmt_r, needs_constructs, needs_data

CFA_MIN_N = 100
CFA_GOOD_N = 200
ESTIMATORS = ("MLR", "ML", "WLSMV")
# Hu & Bentler (1999); "acceptable" bounds are the common looser ones.
CUTOFFS = {"cfi": (0.95, 0.90, "≥"), "tli": (0.95, 0.90, "≥"), "rmsea": (0.06, 0.08, "≤"), "srmr": (0.08, 0.10, "≤")}


def _constructs(session: Session, args: dict) -> Dict[str, List[str]]:
    cd = session.get("construct_dict") or {}
    wanted = [str(c) for c in (args.get("constructs") or cd)]
    return {c: list(cd[c]) for c in wanted if c in cd}


def _structural(session: Session, args: dict, constructs: Dict[str, List[str]]) -> Dict[str, List[str]]:
    if not args.get("structural"):
        return {}
    sm = session.get("chat_structural_model") or {}
    return {dv: [iv for iv in ivs if iv in constructs] for dv, ivs in sm.items() if dv in constructs and any(iv in constructs for iv in ivs)}


def cfa_ok(session: Session, args: dict) -> Optional[str]:
    cd = session.get("construct_dict") or {}
    unknown = [c for c in args.get("constructs") or [] if str(c) not in cd]
    if unknown:
        return f"{'、'.join(map(str, unknown))} 不是已宣告的構面（目前的構面：{'、'.join(cd) or '無'}）。"
    cons = _constructs(session, args)
    if not cons:
        return "沒有可分析的構面。"
    if (session.get("formative_constructs") or []) and any(c in cons for c in session.get("formative_constructs") or []):
        return "形成性構面不能用 CFA／CB-SEM 估計（CB-SEM 假設反映性測量）；請用 constructs 排除它們，或用 PLS-SEM。"
    one = [c for c, its in cons.items() if len(its) < 2]
    if one:
        return f"{'、'.join(one)} 只有 1 題，CFA 每個構面至少要 2 題（建議 3 題以上）。"
    items = [i for its in cons.values() for i in its]
    dup = sorted({i for i in items if items.count(i) > 1})
    if dup:
        return f"{'、'.join(dup)} 同時屬於兩個構面，CFA 的每一題只能屬於一個構面。"
    df = session["df"]
    missing = [i for i in items if i not in df.columns]
    if missing:
        return f"資料裡沒有這些欄位：{'、'.join(missing)}。"
    n = int(df[items].dropna().shape[0])
    if n < CFA_MIN_N:
        return f"完整作答的樣本只有 {n} 筆，CFA／CB-SEM 至少需要 {CFA_MIN_N} 筆，所以沒有執行；小樣本可以改用 PLS-SEM。"
    if (args.get("estimator") or "MLR") not in ESTIMATORS:
        return f"estimator 只能是 {'、'.join(ESTIMATORS)}。"
    if args.get("structural"):
        if not session.get("chat_structural_model"):
            return "還沒有宣告結構路徑；只做 CFA 時不要帶 structural，或先請使用者說明路徑（set_declaration）。"
        if not _structural(session, args, cons):
            return "宣告的結構路徑沒有落在這次分析的構面之間。"
    return None


def _lavaan_runner():
    from app import r_bridge
    return r_bridge.run_lavaan


def _htmt(df: pd.DataFrame, cons: Dict[str, List[str]]) -> Dict[str, float]:
    corr = df.corr().abs()
    out = {}
    for a, b in combinations(cons, 2):
        hetero = corr.loc[cons[a], cons[b]].values.mean()
        mono = []
        for c in (a, b):
            sub = corr.loc[cons[c], cons[c]].values
            mono.append(sub[np.triu_indices_from(sub, k=1)].mean())
        out[f"{a} ↔ {b}"] = round(float(hetero / np.sqrt(mono[0] * mono[1])), 3)
    return out


def _judge(fm: dict, robust: bool) -> Dict[str, dict]:
    out = {}
    for key, (good, ok, op) in CUTOFFS.items():
        v = fm.get(f"{key}.robust") if robust and fm.get(f"{key}.robust") is not None else fm.get(key)
        if v is None:
            continue
        better = (lambda x, t: x >= t) if op == "≥" else (lambda x, t: x <= t)
        verdict = "good" if better(v, good) else "acceptable" if better(v, ok) else "poor"
        out[key] = {"value": round(float(v), 3), "verdict": verdict, "cutoff_good": f"{op} {good}", "cutoff_acceptable": f"{op} {ok}"}
    return out


def compute_cfa(session: Session, args: dict) -> dict:
    cons = _constructs(session, args)
    struct = _structural(session, args, cons)
    estimator = args.get("estimator") or "MLR"
    items = [i for its in cons.values() for i in its]
    item_map = {i: f"x{k + 1}" for k, i in enumerate(items)}
    con_map = {c: f"f{k + 1}" for k, c in enumerate(cons)}
    back = {v: k for k, v in {**item_map, **con_map}.items()}
    data = session["df"][items].apply(pd.to_numeric, errors="coerce")
    try:
        raw = _lavaan_runner()(
            data.rename(columns=item_map),
            {con_map[c]: [item_map[i] for i in its] for c, its in cons.items()},
            {con_map[dv]: [con_map[iv] for iv in ivs] for dv, ivs in struct.items()},
            estimator=estimator)
    except Exception as e:
        return {"error": f"R/lavaan 執行失敗：{e}"}

    name = lambda s: back.get(s, s)
    loadings = [{"construct": name(r["lhs"]), "item": name(r["rhs"]), "std_loading": r["std"], "se": r.get("se"),
                 "z": r.get("z"), "p": r.get("p")} for r in raw.get("loadings") or []]
    reliability = {}
    for c in cons:
        lam = np.array([l["std_loading"] for l in loadings if l["construct"] == c and l["std_loading"] is not None], dtype=float)
        if lam.size:
            ave = float(np.mean(lam ** 2))
            cr = float(lam.sum() ** 2 / (lam.sum() ** 2 + np.sum(1 - lam ** 2)))
            reliability[c] = {"AVE": round(ave, 3), "CR": round(cr, 3), "items": int(lam.size)}
    correlations = {f"{name(r['lhs'])} ↔ {name(r['rhs'])}": r["std"] for r in raw.get("factor_covariances") or []}
    fl_violations = []
    for pair, r in correlations.items():
        a, b = pair.split(" ↔ ")
        if a in reliability and b in reliability and abs(r) > min(np.sqrt(reliability[a]["AVE"]), np.sqrt(reliability[b]["AVE"])):
            fl_violations.append(pair)
    htmt = _htmt(data.dropna(), cons) if len(cons) > 1 else {}

    fm = raw.get("fit_measures") or {}
    robust = estimator in ("MLR", "WLSMV")
    fit = _judge(fm, robust)
    chisq = fm.get("chisq.scaled") if robust and fm.get("chisq.scaled") is not None else fm.get("chisq")
    pval = fm.get("pvalue.scaled") if robust and fm.get("pvalue.scaled") is not None else fm.get("pvalue")
    rmsea_ci = [fm.get("rmsea.ci.lower.robust" if robust and fm.get("rmsea.ci.lower.robust") is not None else "rmsea.ci.lower"),
                fm.get("rmsea.ci.upper.robust" if robust and fm.get("rmsea.ci.upper.robust") is not None else "rmsea.ci.upper")]

    warnings = []
    n = raw.get("n") or int(data.dropna().shape[0])
    if n < CFA_GOOD_N:
        warnings.append(f"樣本數 {n} 少於 {CFA_GOOD_N}，CB-SEM 的估計與配適指標可能不穩定。")
    two = [c for c, v in reliability.items() if v["items"] == 2]
    if two:
        warnings.append(f"{'、'.join(two)} 只有 2 題，構面識別較弱，估計可能不穩定。")
    hey = raw.get("heywood") or {}
    bad = [name(x) for x in (hey.get("negative_variances") or []) + (hey.get("loadings_above_1") or [])]
    if bad:
        warnings.append(f"出現 Heywood case（負的殘差變異或標準化負荷量 > 1）：{'、'.join(dict.fromkeys(bad))}；結果不可解讀，通常是模型設定或樣本數問題。")
    weak = [f"{l['item']}（{l['std_loading']:.2f}）" for l in loadings if l["std_loading"] is not None and abs(l["std_loading"]) < 0.5]
    if weak:
        warnings.append(f"標準化負荷量低於 .50：{'、'.join(weak)}。")
    low_ave = [c for c, v in reliability.items() if v["AVE"] < 0.5]
    if low_ave:
        warnings.append(f"{'、'.join(low_ave)} 的 AVE 低於 .50，收斂效度不足。")
    if fl_violations:
        warnings.append(f"Fornell-Larcker 未通過：{'、'.join(fl_violations)}（構面相關高於 √AVE）。")
    high_htmt = [k for k, v in htmt.items() if v >= 0.85]
    if high_htmt:
        warnings.append(f"HTMT ≥ .85：{'、'.join(high_htmt)}，區別效度可能不足。")
    for w in raw.get("lavaan_warnings") or []:
        warnings.append(f"lavaan 警告：{w}")

    mi = [{"parameter": f"{name(m['lhs'])} {m['op']} {name(m['rhs'])}", "mi": m["mi"], "sepc_all": m.get("sepc_all")}
          for m in raw.get("modification_indices") or []]
    paths = [{"from": name(r["rhs"]), "to": name(r["lhs"]), "beta": r["std"], "se": r.get("se"), "z": r.get("z"), "p": r.get("p")}
             for r in raw.get("regressions") or []]
    return {
        "model": "CB-SEM" if struct else "CFA", "estimator": estimator, "n": n,
        "constructs": cons, "structural_model": struct or None,
        "fit": fit, "chisq": None if chisq is None else round(float(chisq), 3), "df": fm.get("df"),
        "chisq_p": pval, "rmsea_ci90": [None if v is None else round(float(v), 3) for v in rmsea_ci],
        "fit_statistics_are_robust": robust,
        "loadings": loadings, "reliability": reliability, "factor_correlations": correlations,
        "fornell_larcker_violations": fl_violations, "htmt": htmt,
        "paths": paths, "r2": {name(k): v for k, v in (raw.get("r2") or {}).items()},
        "modification_indices": mi,
        "mi_note": ("修正指標（MI）只列出供參考。依 MI 加誤差相關或改題目歸屬屬於事後修改，只有理論上說得通（例如兩題措辭幾乎相同）"
                    "才可以，且要在報告中逐一揭露；不要一路依 MI 修改到配適達標。"),
        "warnings": warnings, "lavaan_version": raw.get("lavaan_version"),
    }


def report_cfa(r: dict) -> Dict[str, List[str]]:
    f = r["fit"]
    get = lambda k: f[k]["value"] if k in f else None
    lo, hi = r["rmsea_ci90"]
    rob_zh, rob_en = ("（穩健估計）", " (robust)") if r["fit_statistics_are_robust"] else ("", "")
    ci = f" [{fmt_r(lo, 3)}, {fmt_r(hi, 3)}]" if lo is not None and hi is not None else ""
    stat = (f"χ²({r['df']:.0f}) = {r['chisq']:.2f}, {fmt_p(r['chisq_p'])}, CFI = {fmt_r(get('cfi'), 3)}, TLI = {fmt_r(get('tli'), 3)}, "
            f"RMSEA = {fmt_r(get('rmsea'), 3)}{ci}, SRMR = {fmt_r(get('srmr'), 3)}") if r.get("chisq") is not None and r.get("df") is not None else ""
    what_zh = "驗證性因素分析" if r["model"] == "CFA" else "共變數結構方程模型"
    what_en = "confirmatory factor analysis" if r["model"] == "CFA" else "covariance-based structural equation model"
    zh = [f"以 {r['estimator']} 估計{what_zh}（n = {r['n']}），配適指標{rob_zh}：{stat}。"]
    en = [f"The {what_en} was estimated with {r['estimator']} (n = {r['n']}); fit{rob_en}: {stat}."]
    for c, v in r["reliability"].items():
        zh.append(f"{c}：CR = {fmt_r(v['CR'])}，AVE = {fmt_r(v['AVE'])}。")
        en.append(f"{c}: CR = {fmt_r(v['CR'])}, AVE = {fmt_r(v['AVE'])}.")
    for p in r["paths"]:
        zh.append(f"{p['from']} → {p['to']}：β = {fmt_r(p['beta'])}，{fmt_p(p['p'])}。")
        en.append(f"{p['from']} → {p['to']}: β = {fmt_r(p['beta'])}, {fmt_p(p['p'])}.")
    return {"zh": zh, "en": en}


RUN_CFA = AnalysisModule(
    name="run_cfa",
    family="cb_sem",
    label_zh="驗證性因素分析／共變數 SEM",
    label_en="CFA / covariance-based SEM",
    description=(
        "用 R（lavaan）做驗證性因素分析（CFA）；structural=true 時加上已宣告的結構路徑，估計共變數結構方程模型（CB-SEM）。"
        "回傳 χ²、CFI、TLI、RMSEA（90% CI）、SRMR 與 Hu & Bentler 判準、標準化負荷量、CR、AVE、Fornell-Larcker、HTMT、"
        "標準化路徑係數與 R²。estimator 預設 MLR（穩健最大概似）；李克特量表題目少於 5 點或使用者指定時用 WLSMV。"
        "使用者要做 CFA、CB-SEM、AMOS 式的配適度分析，或想和 PLS-SEM 結果對照時用。"
        "modification_indices 只供參考，不要建議一路依 MI 修改到配適達標；warnings 與 mi_note 要轉告使用者。"),
    parameters={"type": "object", "properties": {
        "constructs": {"type": "array", "items": {"type": "string"}, "description": "只分析這些構面；不帶就全部"},
        "structural": {"type": "boolean", "description": "true：加上已宣告的結構路徑（CB-SEM）；不帶或 false：只做 CFA"},
        "estimator": {"type": "string", "enum": list(ESTIMATORS), "description": "預設 MLR"},
    }},
    compute=compute_cfa,
    preconditions=[needs_data, needs_constructs, cfa_ok],
    integrity_rules=[IntegrityRule(
        "mi_fishing",
        re.compile(r"((修正指標|MI|modification).{0,14}(加|設|開放|釋放|連|改)"
                   r"|(誤差|殘差).{0,4}(相關|共變).{0,6}(一直加|加到|都加|一直連|全部加)).{0,16}"
                   r"(直到|讓|使|到|才會).{0,10}(配適|fit|CFI|TLI|RMSEA|SRMR|達標|過關|通過)", re.IGNORECASE),
        "依修正指標一路加誤差相關或改模型，直到配適指標達標，是資料驅動的模型修改，結果無法類推。"
        "只有理論上說得通的修改（例如兩題措辭幾乎相同）才可以，每一項都要在報告中揭露，並同時報告修改前的配適度。",
            message_en="Adding error covariances or changing the model from modification indices until the fit indices pass is data-driven model modification whose results do not generalise. Only theoretically justified changes (such as two items with near-identical wording) are acceptable; disclose each one and report the fit before the change as well.")],
    report=report_cfa,
    progress="正在用 R/lavaan 估計驗證性因素分析",
    progress_en="Estimating the CFA in R/lavaan",
)
