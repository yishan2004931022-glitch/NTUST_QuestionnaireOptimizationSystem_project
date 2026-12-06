"""The 對話助手's analysis-module registry: tool schemas, dispatch,
integrity patterns and progress labels come from one place, so adding a
method is one module file plus one register() call."""
from __future__ import annotations

import re
from typing import Dict, Iterator, List, Optional

from .base import AnalysisModule


class ModuleRegistry:
    def __init__(self) -> None:
        self._modules: Dict[str, AnalysisModule] = {}

    def register(self, module: AnalysisModule) -> AnalysisModule:
        if module.name in self._modules:
            raise ValueError(f"analysis module {module.name!r} registered twice")
        keys = {r.key for m in self._modules.values() for r in m.integrity_rules}
        clash = keys & {r.key for r in module.integrity_rules}
        if clash:
            raise ValueError(f"integrity rule keys already used: {sorted(clash)}")
        self._modules[module.name] = module
        return module

    def __contains__(self, name: object) -> bool:
        return name in self._modules

    def __iter__(self) -> Iterator[AnalysisModule]:
        return iter(self._modules.values())

    def get(self, name: str) -> Optional[AnalysisModule]:
        return self._modules.get(name)

    def openai_tools(self) -> List[dict]:
        return [m.openai_tool() for m in self]

    def anthropic_tools(self) -> List[dict]:
        return [m.anthropic_tool() for m in self]

    def modifying(self) -> set:
        return {m.name for m in self if m.modifies}

    def progress_labels(self) -> Dict[str, str]:
        return {m.name: m.progress for m in self}

    def block_messages(self) -> Dict[str, str]:
        return {r.key: r.message for m in self for r in m.integrity_rules}

    def block_messages_en(self) -> Dict[str, str]:
        return {r.key: r.message_en or r.message for m in self for r in m.integrity_rules}

    def progress_labels_en(self) -> Dict[str, str]:
        return {m.name: m.progress_en for m in self}

    def rule_descriptions(self) -> Dict[str, str]:
        """Category definitions for the intent classifier: each rule's
        message up to its first full stop."""
        return {r.key: r.message.split("。")[0] for m in self for r in m.integrity_rules}

    def rule_owner(self, key: Optional[str]) -> Optional[str]:
        for m in self:
            if any(r.key == key for r in m.integrity_rules):
                return m.name
        return None

    def blocked_intent(self, message: str) -> Optional[str]:
        text = re.sub(r"\s+", "", str(message or ""))
        for m in self:
            for rule in m.integrity_rules:
                if rule.pattern.search(text):
                    return rule.key
        return None

    def describe(self) -> List[dict]:
        """For documentation and the paper's module table."""
        return [{"name": m.name, "family": m.family, "label_zh": m.label_zh, "label_en": m.label_en,
                 "preconditions": [p.__name__ for p in m.preconditions],
                 "integrity_rules": [r.key for r in m.integrity_rules],
                 "modifies": m.modifies, "has_report_template": m.report is not None} for m in self]
