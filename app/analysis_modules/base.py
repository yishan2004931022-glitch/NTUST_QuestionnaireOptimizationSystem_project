"""What an analysis module is, for the 對話助手.

Every method the assistant can run (PLS-SEM, EFA, reliability, later
t-tests, ANOVA, regression, CB-SEM) has the same four parts:

1. computation -- R or a Python statistics library, never the LLM;
2. preconditions -- checked before the computation; a failed one returns an
   error the LLM must relay, so it cannot run a method the data does not
   support;
3. integrity rules -- method-specific questionable research practices,
   matched against the user's message; a match blocks this module and every
   tool that changes the model, items or sample for that turn;
4. a report template -- the APA-style sentences are written by code from the
   numbers, so the LLM quotes rather than invents them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

Session = Dict[str, Any]
Precondition = Callable[[Session, dict], Optional[str]]


@dataclass(frozen=True)
class IntegrityRule:
    key: str
    pattern: "re.Pattern[str]"
    message: str
    message_en: str = ""


@dataclass
class AnalysisModule:
    name: str                      # tool name the LLM calls
    family: str                    # e.g. "measurement", "group_comparison"
    label_zh: str
    label_en: str
    description: str               # tool description for the LLM
    parameters: dict               # JSON schema of the arguments
    compute: Callable[[Session, dict], dict]
    preconditions: List[Precondition] = field(default_factory=list)
    integrity_rules: List[IntegrityRule] = field(default_factory=list)
    report: Optional[Callable[[dict], Dict[str, List[str]]]] = None
    modifies: bool = False         # changes model, items or sample
    progress: str = "正在執行分析"
    progress_en: str = "Running the analysis"

    def openai_tool(self) -> dict:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.parameters}}

    def anthropic_tool(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.parameters}

    def run(self, session: Session, args: dict) -> dict:
        for check in self.preconditions:
            problem = check(session, args)
            if problem:
                return {"error": problem, "precondition_failed": True, "module": self.name}
        result = self.compute(session, args)
        if not isinstance(result, dict) or result.get("error"):
            return result
        result.setdefault("module", self.name)
        if self.report is not None:
            result["report"] = self.report(result)
            result["report_note"] = ("report 裡的句子是程式依數字產生的；引用數字時照 report 或表格，不要自己改寫數值。")
        return result


# ─── Shared preconditions ────────────────────────────────────────────────

def needs_data(session: Session, args: dict) -> Optional[str]:
    if session.get("df") is None:
        return "使用者還沒有上傳資料檔案，請先請使用者上傳。"
    return None


def needs_constructs(session: Session, args: dict) -> Optional[str]:
    if not (session.get("construct_dict") or args.get("items")):
        return "還沒有宣告構面與題目，請先請使用者說明每個構面有哪些題目（呼叫 set_declaration），或在 items 指定要分析的題目。"
    return None


def fmt_p(p: Optional[float]) -> str:
    """APA: no leading zero, < .001 for small values."""
    if p is None:
        return "p = —"
    if p < 0.001:
        return "p < .001"
    return "p = " + f"{p:.3f}".lstrip("0")


def fmt_r(x: Optional[float], digits: int = 2) -> str:
    """APA: statistics bounded by 1 lose the leading zero."""
    if x is None:
        return "—"
    s = f"{x:.{digits}f}"
    return s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s


# ─── R ───────────────────────────────────────────────────────────────────

def stats_runner():
    """r_bridge.run_stats, looked up at call time (tests replace it)."""
    from app import r_bridge
    return r_bridge.run_stats


def r3(x, digits: int = 3):
    """Round an R number for display; None stays None."""
    return None if x is None else round(float(x), digits)


class RFailed(Exception):
    pass


def call_r(df, spec: dict) -> dict:
    try:
        return stats_runner()(df, spec)
    except Exception as e:  # RBridgeError, R missing
        raise RFailed(f"R 計算失敗：{e}") from e
