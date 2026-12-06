"""Analysis modules for the 對話助手 (see base.py for what a module is).
The existing PLS-SEM tools still live in app/main.py; new methods register
here and the 對話助手 picks them up (tool schemas, dispatch, integrity
rules, progress labels). The 客服式助手 does not use this registry."""
from .association import RUN_CORRELATION, RUN_REGRESSION
from .cb_sem import RUN_CFA
from .base import AnalysisModule, IntegrityRule  # noqa: F401
from .group_comparison import COMPARE_GROUPS, TEST_ASSOCIATION
from .measurement import EFA, RELIABILITY
from .registry import ModuleRegistry

MODULES = ModuleRegistry()
MODULES.register(RELIABILITY)
MODULES.register(EFA)
MODULES.register(COMPARE_GROUPS)
MODULES.register(TEST_ASSOCIATION)
MODULES.register(RUN_CORRELATION)
MODULES.register(RUN_REGRESSION)
MODULES.register(RUN_CFA)
