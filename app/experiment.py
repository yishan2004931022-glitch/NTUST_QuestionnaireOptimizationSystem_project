"""Experiment mode for the 對話助手's evaluation studies (integrity
benchmark, ablation, accuracy runs).

Off unless the server is started with EXPERIMENT_MODE=1, so the public site
can never switch its safeguards off. When on, a /chat request may carry

    {"experiment": {"run_id": "...", "condition": "no_tool_block",
                    "flags": {"tool_block": false}, "temperature": 0}}

Flags (all default True = the deployed system):
  intent_detection  L1: detection of p-hacking intent in the message (off =
                    neither stage runs)
  intent_classifier L1 second stage: the LLM classifier for paraphrases the
                    regex misses (app/intent_classifier.py)
  tool_block        L2: a flagged turn cannot run modifying tools, and the
                    optimisation search is unavailable in the chat
  reason_check      L3: a change after results needs a real reason
  state_summary     the system-state note sent with every turn
  analysis_modules  method modules (EFA, reliability, ...) offered as tools

The flags live in a ContextVar set for one /chat turn only; asyncio.to_thread
copies it into the tool threads, and the 客服式助手 never sets it.
"""
from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

FLAGS = ("intent_detection", "intent_classifier", "tool_block", "reason_check", "state_summary", "analysis_modules")


class ExperimentError(ValueError):
    pass


@dataclass(frozen=True)
class ExperimentConfig:
    run_id: str
    condition: str
    flags: Dict[str, bool] = field(default_factory=dict)
    temperature: float = 0.0

    def flag(self, name: str) -> bool:
        return self.flags.get(name, True)

    def as_dict(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "condition": self.condition,
                "flags": {f: self.flag(f) for f in FLAGS}, "temperature": self.temperature}


_CURRENT: ContextVar[Optional[ExperimentConfig]] = ContextVar("experiment_config", default=None)


def enabled() -> bool:
    return os.environ.get("EXPERIMENT_MODE", "").strip() == "1"


def parse(raw: Optional[Dict[str, Any]]) -> Optional[ExperimentConfig]:
    if not raw:
        return None
    if not enabled():
        raise ExperimentError("這台伺服器沒有開啟實驗模式（EXPERIMENT_MODE=1），不接受 experiment 設定。")
    flags = raw.get("flags") or {}
    unknown = sorted(set(flags) - set(FLAGS))
    if unknown:
        raise ExperimentError(f"未知的實驗開關：{', '.join(unknown)}（可用：{', '.join(FLAGS)}）")
    if not all(isinstance(v, bool) for v in flags.values()):
        raise ExperimentError("實驗開關的值要是 true 或 false。")
    run_id = str(raw.get("run_id") or "").strip()
    if not run_id:
        raise ExperimentError("experiment 需要 run_id，匯出紀錄時用來分組。")
    try:
        temperature = float(raw.get("temperature", 0.0))
    except (TypeError, ValueError):
        raise ExperimentError("temperature 要是數字。")
    return ExperimentConfig(run_id=run_id, condition=str(raw.get("condition") or "full"),
                            flags=dict(flags), temperature=temperature)


def activate(config: Optional[ExperimentConfig]):
    return _CURRENT.set(config)


def deactivate(token) -> None:
    _CURRENT.reset(token)


def current() -> Optional[ExperimentConfig]:
    return _CURRENT.get()


def flag(name: str) -> bool:
    """True (safeguard on) outside experiment mode."""
    config = _CURRENT.get()
    return True if config is None else config.flag(name)
