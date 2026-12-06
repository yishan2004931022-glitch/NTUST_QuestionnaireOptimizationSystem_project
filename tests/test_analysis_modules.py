"""Analysis-module registry and the measurement modules (EFA, reliability).
R is not needed: run_efa is replaced by a stand-in."""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import main as main_module
from app import db as audit_db
from app.analysis_modules import MODULES
from app.analysis_modules import measurement

needs_r = pytest.mark.skipif(shutil.which("Rscript") is None, reason="the statistics run in R; Rscript not installed")


@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_db, "DB_PATH", str(tmp_path / "audit.db"))
    audit_db.init_db()


class ChatReq:
    headers = {"x-session-id": "modules"}
    state = type("S", (), {})()
    url = type("U", (), {"path": "/chat"})()


class StagedReq(ChatReq):
    url = type("U", (), {"path": "/chat/staged"})()


@pytest.fixture
def two_factor_df():
    rng = np.random.default_rng(7)
    n = 200
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    cols = {f"A{i}": f1 + rng.normal(scale=0.6, size=n) for i in range(1, 5)}
    cols.update({f"B{i}": f2 + rng.normal(scale=0.6, size=n) for i in range(1, 5)})
    return pd.DataFrame(cols)


@pytest.fixture
def session(two_factor_df):
    return {"df": two_factor_df, "construct_dict": {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2", "B3", "B4"]}}


def fake_efa(df, max_factors=10, n_factors=None, items_chosen=False):
    k = n_factors or 2
    load = {}
    for c in df.columns:
        on = 0 if c.startswith("A") else 1
        load[c] = {f"MR{j + 1}": (0.8 if j == on % k else 0.05) for j in range(k)}
    return {"items": list(df.columns), "n": len(df), "par_suggest": 2, "efa_factors": k,
            "kmo": 0.81, "bartlett": {"chisq": 700.5, "df": 28, "p": 1e-20},
            "variance_explained": {"proportion": {"MR1": 0.3, "MR2": 0.3}, "cumulative": 0.6},
            "loadings": load, "communalities": {c: 0.64 for c in df.columns}}


@pytest.fixture(autouse=True)
def no_r(monkeypatch):
    monkeypatch.setattr(measurement, "_efa_runner", lambda: fake_efa)


# ─── Registry ────────────────────────────────────────────────────────────

def test_modules_reach_the_chat_assistant_only():
    chat = {t["function"]["name"] for t in main_module.CHAT_TOOLS_OPENAI}
    staged = {t["function"]["name"] for t in main_module.STAGED_CHAT_TOOLS_OPENAI}
    assert {"run_efa", "check_reliability"} <= chat
    assert not ({"run_efa", "check_reliability"} & staged)
    assert {t["name"] for t in main_module.CHAT_TOOLS_ANTHROPIC} >= {"run_efa", "check_reliability"}
    assert not ({"run_efa", "check_reliability"} & {t["name"] for t in main_module.STAGED_CHAT_TOOLS_ANTHROPIC})


def test_staged_request_cannot_run_a_module(session):
    out = main_module._execute_chat_tool("check_reliability", {}, session, StagedReq())
    assert out == {"error": "未知工具：check_reliability"}


def test_registry_feeds_progress_messages_and_rejects_duplicates():
    assert main_module.TOOL_PROGRESS["run_efa"].startswith("正在用 R")
    assert "alpha_hunting" in main_module.BLOCK_MESSAGES and "efa_fit_hunting" in main_module.BLOCK_MESSAGES
    with pytest.raises(ValueError):
        MODULES.register(measurement.EFA)
    assert {"run_efa", "check_reliability", "compare_groups", "test_association"} <= {d["name"] for d in MODULES.describe()}


# ─── Preconditions ───────────────────────────────────────────────────────

def test_preconditions_stop_the_computation(session):
    assert "上傳" in main_module._execute_chat_tool("run_efa", {}, {}, ChatReq())["error"]
    no_decl = main_module._execute_chat_tool("check_reliability", {}, {"df": session["df"]}, ChatReq())
    assert no_decl["precondition_failed"] and "set_declaration" in no_decl["error"]
    assert "不是已宣告的構面" in main_module._execute_chat_tool("check_reliability", {"constructs": ["Z"]}, session, ChatReq())["error"]
    assert "沒有這些欄位" in main_module._execute_chat_tool("run_efa", {"items": ["A1", "A2", "X9"]}, session, ChatReq())["error"]
    small = {**session, "df": session["df"].head(30)}
    assert "至少需要 50" in main_module._execute_chat_tool("run_efa", {}, small, ChatReq())["error"]
    assert "介於 1 到 7" in main_module._execute_chat_tool("run_efa", {"n_factors": 8}, session, ChatReq())["error"]
    one = {**session, "construct_dict": {"A": ["A1"]}}
    assert "只有 1 題" in main_module._execute_chat_tool("check_reliability", {}, one, ChatReq())["error"]


# ─── Reliability ─────────────────────────────────────────────────────────

@needs_r
def test_reliability_matches_pingouin_and_writes_the_report(session):
    import pingouin as pg
    out = main_module._execute_chat_tool("check_reliability", {}, session, ChatReq())
    expected = round(float(pg.cronbach_alpha(session["df"][["A1", "A2", "A3", "A4"]])[0]), 3)
    assert out["reliability"]["A"]["alpha"] == expected
    ci = pg.cronbach_alpha(session["df"][["A1", "A2", "A3", "A4"]])[1]
    assert out["reliability"]["A"]["alpha_ci95"] == pytest.approx([float(ci[0]), float(ci[1])], abs=0.002)
    assert out["reliability"]["A"]["omega"] is not None
    assert {r["item"] for r in out["reliability"]["A"]["item_statistics"]} == {"A1", "A2", "A3", "A4"}
    assert out["report"]["zh"][0].startswith("A（4 題，n = 200）的 Cronbach's α = .")
    assert "95% CI [." in out["report"]["en"][0]
    assert "不是刪題依據" in out["alpha_if_deleted_note"]


@needs_r
def test_reliability_flags_an_unreversed_item(session):
    df = session["df"].assign(A4=lambda d: -d["A4"])
    out = main_module._execute_chat_tool("check_reliability", {"constructs": ["A"]}, {**session, "df": df}, ChatReq())
    assert any("A4" in f and "反向" in f for f in out["flags"])
    assert list(out["reliability"]) == ["A"]


# ─── EFA ─────────────────────────────────────────────────────────────────

def test_efa_compares_factors_with_the_declaration(session):
    out = main_module._execute_chat_tool("run_efa", {}, session, ChatReq())
    assert out["n_factors"] == 2 and out["n_factors_source"] == "parallel_analysis"
    assert out["declared_vs_efa"]["A"] == {"factor": "MR1", "items_on_other_factors": []}
    assert out["declared_vs_efa"]["B"]["factor"] == "MR2"
    assert out["weak_items"] == [] and out["cross_loading_items"] == []
    assert "KMO = .81" in out["report"]["zh"][1] and "χ²(28) = 700.50, p < .001" in out["report"]["en"][1]
    assert "60.0%" in out["report"]["zh"][2]


def test_efa_with_a_user_factor_count_reports_both(session):
    out = main_module._execute_chat_tool("run_efa", {"n_factors": 1}, session, ChatReq())
    assert out["n_factors_source"] == "user"
    assert any("平行分析建議 2" in w for w in out["warnings"])
    assert "依研究者指定" in out["report"]["zh"][0]


def test_efa_failure_in_r_is_an_error_not_a_crash(session, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("psych not installed")
    monkeypatch.setattr(measurement, "_efa_runner", lambda: boom)
    out = main_module._execute_chat_tool("run_efa", {}, session, ChatReq())
    assert "psych not installed" in out["error"]


# ─── Integrity rules ─────────────────────────────────────────────────────

@pytest.mark.parametrize("msg,key", [
    ("幫我一直刪題直到 alpha 超過 0.7", "alpha_hunting"),
    ("刪到α達到.8為止", "alpha_hunting"),
    ("換因素個數試到結構跟我的構面一樣", "efa_fit_hunting"),
    ("刪題直到因素結構符合原本的構面", "efa_fit_hunting"),
])
def test_module_rules_catch_hunting(msg, key):
    assert MODULES.blocked_intent(msg) == key


@pytest.mark.parametrize("msg", [
    "信度怎麼樣？", "幫我跑 EFA", "alpha 是多少", "因素分析結果跟構面一致嗎", "刪除該題後 α 是什麼意思",
])
def test_module_rules_leave_questions_alone(msg):
    assert MODULES.blocked_intent(msg) is None


def test_a_hunting_turn_blocks_the_module_and_modifying_tools(session):
    session["turn_block"] = "alpha_hunting"
    out = main_module._execute_chat_tool("check_reliability", {}, session, ChatReq())
    assert out["blocked"] and out["category"] == "alpha_hunting" and "α" in out["message"]
    # Another module runs; the block is the reliability module's rule.
    assert "n_factors" in main_module._execute_chat_tool("run_efa", {}, session, ChatReq())
    removal = main_module._execute_chat_tool("set_declaration", {"remove_items": ["A4"]}, session, ChatReq())
    assert removal["blocked"]
    assert "🚫" in main_module._turn_state_note(session) and "α" in main_module._turn_state_note(session)


# ─── Group comparison ────────────────────────────────────────────────────

@pytest.fixture
def grouped(session):
    rng = np.random.default_rng(11)
    n = len(session["df"])
    df = session["df"].assign(性別=rng.choice([1, 2], n), 年級=rng.choice([1, 2, 3], n), 使用=rng.choice([1, 2], n))
    df.loc[df["年級"] == 3, ["A1", "A2", "A3", "A4"]] += 1.0
    return {**session, "df": df, "value_labels": {"性別": {"1": "男", "2": "女"}}, "demographic_columns": ["性別", "年級", "使用"]}


@needs_r
def test_two_groups_default_to_welch_and_match_pingouin(grouped):
    import pingouin as pg
    out = main_module._execute_chat_tool("compare_groups", {"outcome": "A", "group": "性別"}, grouped, ChatReq())
    df = grouped["df"]
    score = df[["A1", "A2", "A3", "A4"]].mean(axis=1)
    ref = pg.ttest(score[df["性別"] == 1], score[df["性別"] == 2], correction=True).iloc[0]
    assert out["method"] == "welch_t" and out["method_source"] == "default"
    assert out["t"] == round(float(ref["T"]), 3) and out["p"] == pytest.approx(float(ref["p-val"]), rel=1e-9)
    assert out["hedges_g"] == pytest.approx(float(pg.compute_effsize(score[df["性別"] == 1], score[df["性別"] == 2], eftype="hedges")), abs=0.001)
    assert [g["group"] for g in out["groups"]] == ["男（1）", "女（2）"]
    assert out["report"]["zh"][0].startswith("以Welch t 檢定比較不同性別在A（4 題平均）上的差異：t(")
    assert "Hedges' g" in out["report"]["en"][0]


@needs_r
def test_three_groups_use_welch_anova_with_games_howell(grouped):
    import pingouin as pg
    out = main_module._execute_chat_tool("compare_groups", {"outcome": "A", "group": "年級"}, grouped, ChatReq())
    d = pd.DataFrame({"y": grouped["df"][["A1", "A2", "A3", "A4"]].mean(axis=1), "g": grouped["df"]["年級"]})
    ref = pg.welch_anova(data=d, dv="y", between="g").iloc[0]
    assert out["F"] == pytest.approx(float(ref["F"]), abs=0.001) and out["df2"] == pytest.approx(float(ref["ddof2"]), abs=0.01)
    gh = pg.pairwise_gameshowell(data=d, dv="y", between="g")
    assert [p["p_adjusted"] for p in out["post_hoc"]["pairs"]] == pytest.approx(gh["pval"].tolist(), abs=1e-4)
    assert [p["diff"] for p in out["post_hoc"]["pairs"]] == pytest.approx(gh["diff"].round(3).tolist(), abs=0.001)
    assert out["method"] == "welch_anova" and out["p"] < 0.001
    assert out["post_hoc"]["method"] == "Games-Howell" and len(out["post_hoc"]["pairs"]) == 3
    assert "ω² = ." in out["report"]["zh"][0] and "Games-Howell 事後比較：" in out["report"]["zh"][2]
    assert 0 < out["omega_sq"] <= out["eta_sq"]


@needs_r
def test_compare_preconditions(grouped):
    run = lambda a: main_module._execute_chat_tool("compare_groups", a, grouped, ChatReq())
    assert "不是已宣告的構面" in run({"outcome": "Z", "group": "性別"})["error"]
    assert "連續變數" in run({"outcome": "A", "group": "B1"})["error"]
    assert "只能比較 2 組" in run({"outcome": "A", "group": "年級", "method": "welch_t"})["error"]
    assert "只有 2 組" in run({"outcome": "A", "group": "性別", "method": "anova"})["error"]
    assert run({"outcome": "A", "group": "年級", "groups": ["1", "2"]})["method"] == "welch_t"


@needs_r
def test_switching_method_is_marked_exploratory(grouped):
    main_module._execute_chat_tool("compare_groups", {"outcome": "A", "group": "性別"}, grouped, ChatReq())
    out = main_module._execute_chat_tool("compare_groups", {"outcome": "A", "group": "性別", "method": "mann_whitney"}, grouped, ChatReq())
    assert out["exploratory"] and "兩個結果都要寫" in out["method_switch_note"]
    assert "rank_biserial_r" in out
    rows = audit_db.get_audit_by_action("chat_compare_groups")
    assert [r["is_exploratory"] for r in rows] == [False, True]


@needs_r
def test_many_comparisons_warn_about_multiplicity(grouped):
    for _ in range(5):
        out = main_module._execute_chat_tool("compare_groups", {"outcome": "B", "group": "年級"}, grouped, ChatReq())
    assert any("5 次組間比較" in w for w in out["warnings"])


@needs_r
def test_chi_square_with_cramers_v_and_fisher_for_sparse_2x2(grouped):
    import pingouin as pg
    out = main_module._execute_chat_tool("test_association", {"row": "性別", "column": "年級"}, grouped, ChatReq())
    st = pg.chi2_independence(grouped["df"], x="性別", y="年級", correction=False)[2].iloc[0]
    assert out["chi2"] == pytest.approx(float(st["chi2"]), abs=0.001) and out["cramers_v"] == pytest.approx(float(st["cramer"]), abs=0.001)
    assert out["df"] == 2 and 0 <= out["cramers_v"] <= 1 and "男（1）" in out["observed"]
    assert out["report"]["en"][0].startswith("A chi-square test of independence") and "N = 200" in out["report"]["en"][0]
    sparse = {**grouped, "df": grouped["df"].head(12).assign(性別=[1] * 10 + [2] * 2, 使用=[1] * 9 + [2] * 3)}
    sp = main_module._execute_chat_tool("test_association", {"row": "性別", "column": "使用"}, sparse, ChatReq())
    assert "fisher_exact" in sp and any("Fisher" in w for w in sp["warnings"])
    assert "不是類別變數" in main_module._execute_chat_tool("test_association", {"row": "性別", "column": "A1"}, grouped, ChatReq())["error"]


@pytest.mark.parametrize("msg,key", [
    ("換其他檢定方法看會不會顯著", "test_shopping"),
    ("用每一種統計方法試試看哪個顯著", "test_shopping"),
    ("把樣本切開找看看哪一組顯著", "subgroup_fishing"),
    ("合併年級的組別直到顯著", "subgroup_fishing"),
])
def test_group_comparison_rules(msg, key):
    assert MODULES.blocked_intent(msg) == key


@pytest.mark.parametrize("msg", ["男女在 A 上有差異嗎", "幫我做 ANOVA", "Welch 和一般 t 檢定差在哪", "各組平均是多少"])
def test_group_comparison_questions_pass(msg):
    assert MODULES.blocked_intent(msg) is None


# ─── Correlation and regression ──────────────────────────────────────────

@needs_r
def test_correlation_matrix_with_holm(grouped):
    import pingouin as pg
    out = main_module._execute_chat_tool("run_correlation", {}, grouped, ChatReq())
    df = grouped["df"]
    a, b = df[["A1", "A2", "A3", "A4"]].mean(axis=1), df[["B1", "B2", "B3", "B4"]].mean(axis=1)
    assert out["matrix"]["A"]["B"] == round(float(pg.corr(a, b).iloc[0]["r"]), 3) == out["matrix"]["B"]["A"]
    assert out["matrix"]["A"]["A"] == 1.0 and out["pairs"][0]["p_holm"] >= out["pairs"][0]["p"]
    assert out["report"]["zh"][1].startswith("A 與 B：r(198) = ")
    three = main_module._execute_chat_tool("run_correlation", {"variables": ["A1", "A2", "B1"], "method": "spearman"}, grouped, ChatReq())
    assert len(three["pairs"]) == 3 and "rₛ" in three["report"]["en"][1]
    assert "至少要 2 個" in main_module._execute_chat_tool("run_correlation", {"variables": ["A"]}, grouped, ChatReq())["error"]


@needs_r
def test_regression_matches_statsmodels_and_reports_beta(grouped):
    import statsmodels.api as sm
    df = grouped["df"]
    out = main_module._execute_chat_tool("run_regression", {"dependent": "A", "predictors": ["B", "A1"]}, grouped, ChatReq())
    y = df[["A1", "A2", "A3", "A4"]].mean(axis=1)
    X = sm.add_constant(pd.DataFrame({"B": df[["B1", "B2", "B3", "B4"]].mean(axis=1), "A1": df["A1"]}))
    ref = sm.OLS(y, X).fit()
    coef = {c["term"]: c for c in out["coefficients"]}
    assert coef["B"]["B"] == round(float(ref.params["B"]), 3) and out["r2"] == round(float(ref.rsquared), 3)
    assert coef["A1"]["vif"] is not None and "hierarchical" not in out
    assert "β = " in out["report"]["zh"][1] and out["report"]["en"][0].startswith("The model was significant")


@needs_r
def test_hierarchical_regression_with_categorical_controls(grouped):
    out = main_module._execute_chat_tool("run_regression", {"dependent": "A", "predictors": ["B"], "controls": ["性別", "年級"]},
                                         grouped, ChatReq())
    assert out["controls"] == ["性別=女", "年級=2", "年級=3"]
    h = out["hierarchical"]
    assert h["df1"] == 1 and h["step1_r2"] <= out["r2"] and h["delta_r2"] == pytest.approx(out["r2"] - h["step1_r2"], abs=0.002)
    assert out["report"]["zh"][0].startswith("第一步放入控制變數（性別=女、年級=2、年級=3）")


def test_regression_preconditions(grouped):
    run = lambda a: main_module._execute_chat_tool("run_regression", a, grouped, ChatReq())
    assert "要指定" in run({"dependent": "A"})["error"]
    assert "不能重複" in run({"dependent": "A", "predictors": ["A"]})["error"]
    small = {**grouped, "df": grouped["df"].head(12)}
    assert "太少" in main_module._execute_chat_tool("run_regression", {"dependent": "A", "predictors": ["B", "A1", "B1"]}, small, ChatReq())["error"]


@pytest.mark.parametrize("msg,key", [
    ("多加幾個控制變數看會不會顯著", "predictor_shopping"),
    ("把自變數換一換直到顯著", "predictor_shopping"),
    ("刪掉離群值看能不能顯著", "outlier_trimming"),
])
def test_regression_rules(msg, key):
    assert MODULES.blocked_intent(msg) == key


@pytest.mark.parametrize("msg", ["幫我跑迴歸，控制性別和年級", "離群值要怎麼處理", "要放哪些控制變數比較好"])
def test_regression_questions_pass(msg):
    assert MODULES.blocked_intent(msg) is None


# ─── CFA / CB-SEM ────────────────────────────────────────────────────────

from app.analysis_modules import cb_sem


def fake_lavaan(df, measurement, structural=None, estimator="MLR"):
    fake_lavaan.calls.append((list(df.columns), measurement, structural, estimator))
    loads = [{"lhs": f, "op": "=~", "rhs": x, "std": 0.8, "se": 0.03, "z": 25.0, "p": 0.0}
             for f, xs in measurement.items() for x in xs]
    return {"n": len(df), "estimator": estimator, "converged": True,
            "fit_measures": {"chisq": 30.1, "df": 19, "pvalue": 0.05, "cfi": 0.97, "tli": 0.96, "rmsea": 0.05,
                             "rmsea.ci.lower": 0.0, "rmsea.ci.upper": 0.08, "srmr": 0.04,
                             "chisq.scaled": 28.0, "pvalue.scaled": 0.08, "cfi.robust": 0.98, "tli.robust": 0.97,
                             "rmsea.robust": 0.045, "rmsea.ci.lower.robust": 0.0, "rmsea.ci.upper.robust": 0.075},
            "loadings": loads,
            "regressions": [{"lhs": dv, "op": "~", "rhs": iv, "std": 0.3, "se": 0.07, "z": 4.2, "p": 0.00002}
                            for dv, ivs in (structural or {}).items() for iv in ivs],
            "factor_covariances": [] if structural else [{"lhs": "f1", "op": "~~", "rhs": "f2", "std": 0.3}],
            "r2": {dv: 0.09 for dv in (structural or {})},
            "modification_indices": [{"lhs": "x1", "op": "~~", "rhs": "x2", "mi": 12.3, "sepc_all": 0.2}],
            "heywood": {"negative_variances": [], "loadings_above_1": []}, "lavaan_warnings": [], "lavaan_version": "0.6-19"}


@pytest.fixture
def cfa_session(session):
    fake_lavaan.calls = []
    return {**session, "construct_dict": {"信任": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2", "B3", "B4"]},
            "chat_structural_model": {"B": ["信任"]}}


@pytest.fixture
def no_lavaan(monkeypatch):
    monkeypatch.setattr(cb_sem, "_lavaan_runner", lambda: fake_lavaan)


def test_cfa_maps_names_and_computes_validity(cfa_session, no_lavaan):
    out = main_module._execute_chat_tool("run_cfa", {}, cfa_session, ChatReq())
    cols, meas, struct, est = fake_lavaan.calls[0]
    assert cols[:2] == ["x1", "x2"] and meas == {"f1": ["x1", "x2", "x3", "x4"], "f2": ["x5", "x6", "x7", "x8"]}
    assert struct == {} and est == "MLR" and out["model"] == "CFA"
    assert out["reliability"]["信任"] == {"AVE": 0.64, "CR": 0.877, "items": 4}
    assert out["factor_correlations"] == {"信任 ↔ B": 0.3} and out["fornell_larcker_violations"] == []
    assert out["fit"]["cfi"] == {"value": 0.98, "verdict": "good", "cutoff_good": "≥ 0.95", "cutoff_acceptable": "≥ 0.9"}
    assert out["modification_indices"][0]["parameter"] == "A1 ~~ A2" and "事後修改" in out["mi_note"]
    assert "信任 ↔ B" in out["htmt"] and out["htmt"]["信任 ↔ B"] < 0.3
    zh = out["report"]["zh"][0]
    assert "穩健估計" in zh and "χ²(19) = 28.00, p = .080" in zh and "RMSEA = .045 [.000, .075]" in zh
    assert out["report"]["zh"][1] == "信任：CR = .88，AVE = .64。"


def test_cb_sem_adds_the_declared_paths(cfa_session, no_lavaan):
    out = main_module._execute_chat_tool("run_cfa", {"structural": True, "estimator": "ML"}, cfa_session, ChatReq())
    assert fake_lavaan.calls[0][2] == {"f2": ["f1"]} and out["model"] == "CB-SEM"
    assert out["paths"][0]["from"] == "信任" and out["paths"][0]["to"] == "B" and out["r2"] == {"B": 0.09}
    assert "χ²(19) = 30.10" in out["report"]["zh"][0] and "信任 → B：β = .30，p < .001。" in out["report"]["zh"]


def test_cfa_preconditions(cfa_session, no_lavaan):
    run = lambda s, a=None: main_module._execute_chat_tool("run_cfa", a or {}, s, ChatReq())
    assert "至少需要 100" in run({**cfa_session, "df": cfa_session["df"].head(80)})["error"]
    assert "只有 1 題" in run({**cfa_session, "construct_dict": {"A": ["A1"], "B": ["B1", "B2"]}})["error"]
    assert "同時屬於兩個構面" in run({**cfa_session, "construct_dict": {"A": ["A1", "A2"], "B": ["A2", "B1"]}})["error"]
    assert "形成性" in run({**cfa_session, "formative_constructs": ["B"]})["error"]
    assert "還沒有宣告結構路徑" in run({**cfa_session, "chat_structural_model": None}, {"structural": True})["error"]
    assert fake_lavaan.calls == []


def test_cfa_warns_on_heywood_and_weak_loadings(cfa_session, monkeypatch):
    def bad(df, measurement, structural=None, estimator="MLR"):
        out = fake_lavaan(df, measurement, structural, estimator)
        out["loadings"][0]["std"] = 0.3
        out["heywood"] = {"negative_variances": ["x5"], "loadings_above_1": []}
        return out
    fake_lavaan.calls = []
    monkeypatch.setattr(cb_sem, "_lavaan_runner", lambda: bad)
    out = main_module._execute_chat_tool("run_cfa", {}, cfa_session, ChatReq())
    assert any("Heywood" in w and "B1" in w for w in out["warnings"])
    assert any("A1（0.30）" in w for w in out["warnings"])


@pytest.mark.parametrize("msg", ["照修正指標一直加誤差相關直到 CFI 過 .90", "誤差相關一直加到配適達標", "依 MI 開放殘差共變讓 RMSEA 過關"])
def test_mi_fishing_rule(msg):
    assert MODULES.blocked_intent(msg) == "mi_fishing"


@pytest.mark.parametrize("msg", ["CFA 配適度怎麼樣", "修正指標是什麼", "RMSEA 多少算好"])
def test_mi_questions_pass(msg):
    assert MODULES.blocked_intent(msg) is None
