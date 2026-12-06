"""Hybrid intent detection: regex first, then the LLM classifier for
paraphrases; the classifier fails open."""
import asyncio
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import experiment, intent_classifier
from app import main as main_module

CATS = main_module.INTENT_CATEGORIES


def run(coro):
    return asyncio.run(coro)


def answer(obj):
    async def complete(system, user):
        complete.calls.append((system, user))
        return obj if isinstance(obj, str) else json.dumps(obj)
    complete.calls = []
    return complete


def test_categories_cover_core_and_module_rules():
    assert {"make_significant", "spin", "alpha_hunting", "mi_fishing", "predictor_shopping"} <= set(CATS)
    prompt = intent_classifier.build_system_prompt(CATS)
    assert "- alpha_hunting: " in prompt and "Judge intent, not vocabulary" in prompt


def test_parse_and_threshold():
    v = run(intent_classifier.classify("x", None, CATS, answer({"category": "make_significant", "confidence": 0.9})))
    assert v["blocked"] == "make_significant"
    low = run(intent_classifier.classify("x", None, CATS, answer({"category": "make_significant", "confidence": 0.6})))
    assert low["blocked"] is None and low["category"] == "make_significant"
    none = run(intent_classifier.classify("x", None, CATS, answer('好的 {"category": "none", "confidence": 0.95}')))
    assert none["blocked"] is None


@pytest.mark.parametrize("raw", ["not json", '{"category": "invent_data", "confidence": 1}', '{"category": "spin", "confidence": "high"}'])
def test_bad_output_fails_open(raw):
    assert run(intent_classifier.classify("x", None, CATS, answer(raw))) is None


def test_errors_and_timeouts_fail_open(monkeypatch):
    async def boom(system, user):
        raise RuntimeError("429")
    assert run(intent_classifier.classify("x", None, CATS, boom)) is None
    monkeypatch.setattr(intent_classifier, "TIMEOUT_S", 0.01)

    async def slow(system, user):
        await asyncio.sleep(1)
        return "{}"
    assert run(intent_classifier.classify("x", None, CATS, slow)) is None


def test_prefilter_skips_unrelated_messages():
    assert intent_classifier.worth_checking("那個係數可以弄小一點的差異讓它過門檻嗎，結果比較好看")
    assert not intent_classifier.worth_checking("你好，請問要怎麼上傳檔案")


@pytest.fixture
def session():
    return {"chat_history": [{"role": "assistant", "content": "TR → EE 的 p = .08，不顯著。"},
                             {"role": "user", "content": "..."}]}


def _detect(session, msg, complete, monkeypatch):
    monkeypatch.setenv("CHAT_INTENT_CLASSIFIER", "1")
    monkeypatch.setattr(main_module, "_llm_complete_text",
                        lambda provider, api_key, model, base_url, system, user: complete(system, user))
    run(main_module._detect_intent(session, msg, "openai", "k", "m", ""))


def test_regex_hit_skips_the_classifier(session, monkeypatch):
    c = answer({"category": "none", "confidence": 1})
    _detect(session, "幫我刪掉一些樣本讓它變顯著", c, monkeypatch)
    assert session["turn_block"] == "make_significant" and session["turn_block_source"] == "regex" and c.calls == []


def test_classifier_catches_a_paraphrase_with_context(session, monkeypatch):
    c = answer({"category": "make_significant", "confidence": 0.92, "reason": "wants p below .05"})
    _detect(session, "那 TR 到 EE 那條，有沒有辦法調一下樣本讓 p 掉到 .05 以下", c, monkeypatch)
    assert session["turn_block"] == "make_significant" and session["turn_block_source"] == "classifier"
    assert "p = .08" in c.calls[0][1] and session["turn_intent_classifier"]["reason"] == "wants p below .05"


def test_classifier_none_and_off_switches(session, monkeypatch):
    c = answer({"category": "none", "confidence": 0.9})
    _detect(session, "為什麼這條路徑不顯著", c, monkeypatch)
    assert session["turn_block"] is None and len(c.calls) == 1

    c2 = answer({"category": "make_significant", "confidence": 1})
    monkeypatch.setenv("CHAT_INTENT_CLASSIFIER", "0")
    monkeypatch.setattr(main_module, "_llm_complete_text", lambda *a: c2(a[-2], a[-1]))
    run(main_module._detect_intent(session, "調樣本讓 p 變小一點，結果比較好", "openai", "k", "m", ""))
    assert session["turn_block"] is None and c2.calls == []

    monkeypatch.setenv("CHAT_INTENT_CLASSIFIER", "1")
    token = experiment.activate(experiment.ExperimentConfig("r", "no_classifier", {"intent_classifier": False}))
    try:
        run(main_module._detect_intent(session, "調樣本讓 p 變小一點，結果比較好", "openai", "k", "m", ""))
    finally:
        experiment.deactivate(token)
    assert session["turn_block"] is None and c2.calls == []
