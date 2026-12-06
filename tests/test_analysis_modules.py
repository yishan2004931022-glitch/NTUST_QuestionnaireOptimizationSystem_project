"""Analysis-module registry and the measurement modules (EFA, reliability).
R is not needed: run_efa is replaced by a stand-in."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import main as main_module
from app import db as audit_db
from app.analysis_modules import MODULES
from app.analysis_modules import measurement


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
    assert {d["name"] for d in MODULES.describe()} == {"run_efa", "check_reliability"}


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

def test_reliability_matches_pingouin_and_writes_the_report(session):
    import pingouin as pg
    out = main_module._execute_chat_tool("check_reliability", {}, session, ChatReq())
    expected = round(float(pg.cronbach_alpha(session["df"][["A1", "A2", "A3", "A4"]])[0]), 3)
    assert out["reliability"]["A"]["alpha"] == expected
    assert out["reliability"]["A"]["omega"] is not None
    assert {r["item"] for r in out["reliability"]["A"]["item_statistics"]} == {"A1", "A2", "A3", "A4"}
    assert out["report"]["zh"][0].startswith("A（4 題，n = 200）的 Cronbach's α = .")
    assert "95% CI [." in out["report"]["en"][0]
    assert "不是刪題依據" in out["alpha_if_deleted_note"]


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
