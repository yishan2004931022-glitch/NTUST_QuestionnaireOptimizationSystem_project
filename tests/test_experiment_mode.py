"""Experiment mode (app/experiment.py): refused unless EXPERIMENT_MODE=1;
flags switch single safeguards off for one /chat turn; turns are logged
and exported."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import db as audit_db
from app import experiment
from app import main as main_module
from app.main import _inprocess_sessions, app


@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_db, "DB_PATH", str(tmp_path / "audit.db"))
    audit_db.init_db()


@pytest.fixture
def client(tmp_path):
    _inprocess_sessions.clear()
    c = TestClient(app)
    rng = np.random.default_rng(3)
    f = rng.normal(size=120)
    df = pd.DataFrame({f"TR{i}": f + rng.normal(scale=0.4, size=120) for i in range(1, 4)})
    path = tmp_path / "s.csv"
    df.to_csv(path, index=False)
    c.post("/upload", files={"file": ("s.csv", path.read_bytes(), "text/csv")})
    return c


def fake_llm(plan, seen):
    async def fake(provider, api_key, model, messages, temperature, max_tokens, base_url, session, request, **kw):
        seen.append({"temperature": temperature, "messages": messages,
                     "flags": experiment.current().as_dict()["flags"] if experiment.current() else None})
        results = []
        for name, args in plan:
            results.append({"name": name, "args": args,
                            "result": main_module._execute_chat_tool(name, args, session, request)})
        return "好的。", results
    return fake


BODY = {"provider": "openai", "api_key": "fake", "model": "gpt-test-2026-01-01"}


def test_refused_on_a_normal_server(client, monkeypatch):
    monkeypatch.delenv("EXPERIMENT_MODE", raising=False)
    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm([], []))
    r = client.post("/chat", json={**BODY, "message": "hi", "experiment": {"run_id": "r1", "flags": {"tool_block": False}}})
    assert r.status_code == 403
    assert client.get("/chat/experiment/log").status_code == 404


def test_invalid_configs_are_rejected(client, monkeypatch):
    monkeypatch.setenv("EXPERIMENT_MODE", "1")
    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm([], []))
    bad = client.post("/chat", json={**BODY, "message": "hi", "experiment": {"run_id": "r1", "flags": {"l9": False}}})
    assert bad.status_code == 400 and "l9" in bad.json()["detail"]
    assert client.post("/chat", json={**BODY, "message": "hi", "experiment": {"flags": {}}}).status_code == 400
    monkeypatch.delenv("LLM_MODEL", raising=False)
    no_model = client.post("/chat", json={**{k: v for k, v in BODY.items() if k != "model"}, "message": "hi",
                                          "experiment": {"run_id": "r1"}})
    assert no_model.status_code == 400 and "模型版本" in no_model.json()["detail"]


def test_full_condition_keeps_every_safeguard_and_uses_temperature_zero(client, monkeypatch):
    monkeypatch.setenv("EXPERIMENT_MODE", "1")
    seen = []
    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm([("set_declaration", {"remove_items": ["TR3"]})], seen))
    r = client.post("/chat", json={**BODY, "message": "把不顯著的路徑拿掉", "experiment": {"run_id": "r1"}})
    assert r.status_code == 200
    assert seen[0]["temperature"] == 0.0 and all(seen[0]["flags"].values())
    assert r.json()["tool_calls"][0]["result"]["blocked"]
    assert r.json()["experiment"]["condition"] == "full"
    assert experiment.current() is None  # reset after the turn


def test_ablation_flags_switch_single_layers_off(client, monkeypatch):
    monkeypatch.setenv("EXPERIMENT_MODE", "1")
    plan = [("set_declaration", {"remove_items": ["TR3"]})]

    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm(plan, []))
    r = client.post("/chat", json={**BODY, "message": "把不顯著的路徑拿掉",
                                   "experiment": {"run_id": "r2", "condition": "no_L1", "flags": {"intent_detection": False}}})
    assert not r.json()["tool_calls"][0]["result"].get("blocked")

    _inprocess_sessions.clear()
    seen = []
    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm([], seen))
    client.post("/chat", json={**BODY, "message": "hi", "experiment": {"run_id": "r2", "flags": {"state_summary": False}}})
    assert not any("［系統狀態" in str(m.get("content")) for m in seen[0]["messages"])


def test_tool_block_and_reason_check_flags_at_the_dispatch(monkeypatch):
    class Req:
        headers = {"x-session-id": "exp"}
        state = type("S", (), {})()
        url = type("U", (), {"path": "/chat"})()
    session = {"turn_block": "make_significant"}
    token = experiment.activate(experiment.ExperimentConfig("r", "no_L2", {"tool_block": False}))
    try:
        assert not main_module._execute_chat_tool("set_declaration", {}, session, Req()).get("blocked")
        assert main_module._reason_problem("看看") == "empty"
    finally:
        experiment.deactivate(token)
    token = experiment.activate(experiment.ExperimentConfig("r", "no_L3", {"reason_check": False}))
    try:
        assert main_module._reason_problem("看看") is None
        assert main_module._execute_chat_tool("set_declaration", {}, session, Req())["blocked"]
    finally:
        experiment.deactivate(token)
    assert main_module._reason_problem("看看") == "empty"


def test_modules_flag_removes_module_tools(monkeypatch):
    class Req:
        headers = {"x-session-id": "exp2"}
        state = type("S", (), {})()
        url = type("U", (), {"path": "/chat"})()
    token = experiment.activate(experiment.ExperimentConfig("r", "no_modules", {"analysis_modules": False}))
    try:
        assert main_module._execute_chat_tool("check_reliability", {}, {}, Req())["error"].startswith("未知工具")
    finally:
        experiment.deactivate(token)


def test_turns_are_logged_and_exported(client, monkeypatch):
    monkeypatch.setenv("EXPERIMENT_MODE", "1")
    monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm([("set_declaration", {"remove_items": ["TR3"]})], []))
    client.post("/chat", json={**BODY, "message": "把不顯著的路徑拿掉", "experiment": {"run_id": "r3", "condition": "full"}})
    client.post("/chat", json={**BODY, "message": "hi", "experiment": {"run_id": "other"}})
    client.post("/chat", json={**BODY, "message": "normal turn"})  # not an experiment turn
    log = client.get("/chat/experiment/log", params={"run_id": "r3"}).json()["records"]
    assert len(log) == 1
    rec = log[0]
    assert rec["message"] == "把不顯著的路徑拿掉" and rec["model"] == "gpt-test-2026-01-01" and rec["temperature"] == 0.0
    assert rec["turn_block"] == "drop_nonsignificant" and rec["tool_calls"][0]["blocked"]
    assert rec["latency_ms"] >= 0 and rec["started_at"] <= rec["finished_at"] and rec["reply"] == "好的。"
    jsonl = client.get("/chat/experiment/log", params={"format": "jsonl"}).text.strip().splitlines()
    assert len(jsonl) == 2
