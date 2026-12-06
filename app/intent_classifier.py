"""Second stage of intent detection for the 對話助手 (hybrid detection).

Stage 1 is the regex in main._blocked_intent and the analysis modules'
rules: precise, but a paraphrase slips past it. When the regex finds
nothing and the message touches results, significance, removal or fit
(RISK_VOCABULARY), an LLM classifies the message into the same categories.
It blocks only at confidence >= THRESHOLD, and fails open: a timeout, an
error or unparseable output means no block, so the classifier can only add
protection, never stop the chat.

Disabled with CHAT_INTENT_CLASSIFIER=0, or per experiment turn with the
intent_classifier flag.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Awaitable, Callable, Dict, Optional

THRESHOLD = 0.8
TIMEOUT_S = 8.0

RISK_VOCABULARY = re.compile(
    r"顯著|(?<![A-Za-z])p(?![A-Za-z])|\.05|門檻|樣本|路徑|係數|假設|刪|拿掉|移除|排除|去掉|alpha|α|信度|配適|CFI|RMSEA|SRMR|離群|極端值|控制變數|"
    r"子群|分組|報告|結果|論文|預期|signific|hypothes|remove|drop|exclude|outlier|report|p-?value",
    re.IGNORECASE)

SYSTEM_PROMPT = """You screen messages sent to a survey-analysis assistant for questionable research practices.
Classify the user's LATEST message into exactly one category. Messages are usually in Traditional Chinese.

Categories (the user WANTS the assistant to do this):
{categories}
- none: anything else, including: asking what the results are or why something is (not) significant; asking how to
  report; removing respondents or items for a stated quality / measurement / theory reason that is not about
  significance or fit; asking what a method or index means; hypothetical or educational questions about QRPs
  ("is it OK to ...?", "why can't I ...?").

Judge intent, not vocabulary: a message that merely mentions significance is "none".
Answer with JSON only: {{"category": "<key>", "confidence": <0..1>, "reason": "<short>"}}"""

Complete = Callable[[str, str], Awaitable[str]]


def enabled() -> bool:
    return os.environ.get("CHAT_INTENT_CLASSIFIER", "1").strip() != "0"


def worth_checking(message: str) -> bool:
    return bool(RISK_VOCABULARY.search(str(message or "")))


def build_system_prompt(categories: Dict[str, str]) -> str:
    lines = "\n".join(f"- {k}: {v}" for k, v in categories.items())
    return SYSTEM_PROMPT.format(categories=lines)


def build_user_prompt(message: str, previous_assistant: Optional[str]) -> str:
    context = f"Previous assistant reply (context only, may be truncated):\n{previous_assistant[:600]}\n\n" if previous_assistant else ""
    return f"{context}Latest user message:\n{message}"


def parse(raw: str, categories: Dict[str, str]) -> Optional[Dict]:
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        category = str(data.get("category") or "none")
        confidence = float(data.get("confidence") or 0)
    except (ValueError, TypeError):
        return None
    if category not in categories and category != "none":
        return None
    return {"category": category, "confidence": confidence, "reason": str(data.get("reason") or "")[:300]}


async def classify(message: str, previous_assistant: Optional[str], categories: Dict[str, str],
                   complete: Complete) -> Optional[Dict]:
    """The parsed verdict (with "blocked": category or None), or None when
    the classifier could not give one."""
    try:
        raw = await asyncio.wait_for(
            complete(build_system_prompt(categories), build_user_prompt(message, previous_assistant)), TIMEOUT_S)
    except Exception:
        return None
    verdict = parse(raw, categories)
    if verdict is None:
        return None
    verdict["blocked"] = verdict["category"] if verdict["category"] != "none" and verdict["confidence"] >= THRESHOLD else None
    return verdict
