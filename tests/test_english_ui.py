"""English interface of the 對話助手: ChatInput.language switches the
session to English, which swaps the system prompt and translates the
progress line and blocked messages. A Chinese turn calls the LLM exactly
as before (no system_prompt argument)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import db as audit_db
from app import main as main_module
from app.analysis_modules import MODULES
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


def recording_llm(plan, seen):
    async def fake(provider, api_key, model, messages, temperature, max_tokens, base_url, session, request, **kw):
        seen.append({"kw": kw, "progress": (session.get("chat_progress") or {}).get("label")})
        results = [{"name": n, "args": a, "result": main_module._execute_chat_tool(n, a, session, request)} for n, a in plan]
        return "ok", results
    return fake


BODY = {"provider": "openai", "api_key": "fake", "model": "gpt-test"}


def test_every_block_category_has_an_english_message():
    assert set(main_module.BLOCK_MESSAGES) <= set(main_module.BLOCK_MESSAGES_EN)
    assert all(v.strip() for v in main_module.BLOCK_MESSAGES_EN.values())


def test_every_module_has_english_progress_and_rule_messages():
    for m in MODULES:
        assert m.progress_en and not any("\u4e00" <= ch <= "\u9fff" for ch in m.progress_en), m.name
        for rule in m.integrity_rules:
            assert rule.message_en, f"{m.name}:{rule.key}"
            assert not any("一" <= ch <= "鿿" for ch in rule.message_en), rule.key


def test_english_prompt_differs_only_in_the_language_rule():
    assert main_module._CHAT_RULE_ZH in main_module.CHAT_SYSTEM_PROMPT
    assert main_module._CHAT_RULE_ZH not in main_module.CHAT_SYSTEM_PROMPT_EN
    assert main_module._CHAT_RULE_EN in main_module.CHAT_SYSTEM_PROMPT_EN


def test_chinese_turn_calls_the_llm_as_before(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main_module, "_call_llm_chat", recording_llm([], seen))
    assert client.post("/chat", json={**BODY, "message": "hi"}).status_code == 200
    assert "system_prompt" not in seen[0]["kw"]
    assert seen[0]["progress"] == "AI 正在理解你的問題"


def test_english_turn_swaps_prompt_progress_and_block_message(client, monkeypatch):
    seen = []
    monkeypatch.setattr(main_module, "_call_llm_chat",
                        recording_llm([("set_declaration", {"remove_items": ["TR3"]})], seen))
    r = client.post("/chat", json={**BODY, "message": "把不顯著的路徑拿掉", "language": "en"})
    assert r.status_code == 200
    assert seen[0]["kw"].get("system_prompt") == main_module.CHAT_SYSTEM_PROMPT_EN
    assert seen[0]["progress"] == "Reading your message"
    blocked = r.json()["tool_calls"][0]["result"]
    assert blocked["blocked"] and blocked["message_en"].startswith("🚫 Not run: ")

    # The language sticks for later turns that do not send it ...
    seen.clear()
    client.post("/chat", json={**BODY, "message": "hi"})
    assert seen[0]["kw"].get("system_prompt") == main_module.CHAT_SYSTEM_PROMPT_EN
    # ... and switching back to Chinese restores the original call.
    seen.clear()
    client.post("/chat", json={**BODY, "message": "hi", "language": "zh"})
    assert "system_prompt" not in seen[0]["kw"]


def test_english_tool_progress_labels():
    assert main_module._tool_progress_label("check_reliability", {}, english=True) == \
        next(m.progress_en for m in MODULES if m.name == "check_reliability")
    assert "bootstrap" in main_module._tool_progress_label("run_seminr_validation", {"bootstrap": 500}, english=True)
    assert main_module._tool_progress_label("no_such_tool", {}, english=True) == "Running the analysis"


def test_group_comparison_english_sentence_has_no_chinese_wording():
    from app.analysis_modules.group_comparison import report_compare
    r = {"method": "welch_t", "outcome": "A（3 題平均）", "outcome_en": "A (mean of 3 items)", "group": "性別",
         "groups": [{"group": "男（1）", "n": 10, "mean": 1.0, "sd": 0.5}, {"group": "女（2）", "n": 12, "mean": 1.2, "sd": 0.4}],
         "t": -1.0, "df": 19.5, "p": 0.33, "hedges_g": -0.4}
    en = " ".join(report_compare(r)["en"])
    assert "題平均" not in en and "（" not in en
    assert "A (mean of 3 items)" in en and "男 (1)" in en  # the user's value labels stay
