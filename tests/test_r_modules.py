"""The analysis modules against real R (psych, lavaan). Skipped where
Rscript or the package is missing; run locally after installing R and on
the VM image."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import db as audit_db
from app import main as main_module
from app import r_bridge


def _has_r_package(pkg: str) -> bool:
    rscript = shutil.which("Rscript")
    if not rscript:
        return False
    proc = subprocess.run([rscript, "-e", f'quit(status = !requireNamespace("{pkg}", quietly = TRUE))'],
                          capture_output=True, timeout=60)
    return proc.returncode == 0


needs_psych = pytest.mark.skipif(not _has_r_package("psych"), reason="R/psych not installed")
needs_lavaan = pytest.mark.skipif(not _has_r_package("lavaan"), reason="R/lavaan not installed")


@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_db, "DB_PATH", str(tmp_path / "audit.db"))
    audit_db.init_db()


class ChatReq:
    headers = {"x-session-id": "r-modules"}
    state = type("S", (), {})()
    url = type("U", (), {"path": "/chat"})()


@pytest.fixture
def session():
    rng = np.random.default_rng(21)
    n = 300
    f1 = rng.normal(size=n)
    f2 = 0.5 * f1 + rng.normal(scale=0.85, size=n)
    cols = {f"信任{i}": 0.8 * f1 + rng.normal(scale=0.6, size=n) for i in range(1, 5)}
    cols.update({f"IDE{i}": 0.8 * f2 + rng.normal(scale=0.6, size=n) for i in range(1, 5)})
    return {"df": pd.DataFrame(cols),
            "construct_dict": {"信任": [f"信任{i}" for i in range(1, 5)], "IDE": [f"IDE{i}" for i in range(1, 5)]},
            "chat_structural_model": {"IDE": ["信任"]}}


@needs_psych
def test_efa_in_r_recovers_two_factors(session):
    out = main_module._execute_chat_tool("run_efa", {}, session, ChatReq())
    assert "error" not in out, out
    assert out["n_factors"] == 2 and out["kmo"] > 0.7 and out["bartlett"]["p"] < 0.001
    assert out["declared_vs_efa"]["信任"]["items_on_other_factors"] == []
    assert out["declared_vs_efa"]["IDE"]["items_on_other_factors"] == []
    assert out["declared_vs_efa"]["信任"]["factor"] != out["declared_vs_efa"]["IDE"]["factor"]
    # IDE* items survive: the caller chose the columns, R must not filter "id*".
    assert set(out["items"]) == set(session["df"].columns)
    assert 0 < out["variance_explained"]["cumulative"] < 1


@needs_psych
def test_efa_in_r_honours_a_user_factor_count(session):
    out = main_module._execute_chat_tool("run_efa", {"n_factors": 1}, session, ChatReq())
    assert out["n_factors"] == 1 and out["n_factors_source"] == "user"


@needs_lavaan
def test_cfa_in_r_fits_the_true_model(session):
    out = main_module._execute_chat_tool("run_cfa", {}, session, ChatReq())
    assert "error" not in out, out
    assert out["fit"]["cfi"]["verdict"] == "good" and out["fit"]["srmr"]["verdict"] == "good"
    assert all(0.6 < l["std_loading"] < 0.95 for l in out["loadings"])
    assert {l["item"] for l in out["loadings"]} == set(session["df"].columns)
    assert 0.3 < out["factor_correlations"]["信任 ↔ IDE"] < 0.7
    assert out["reliability"]["信任"]["CR"] > 0.8 and out["lavaan_version"]


@needs_lavaan
def test_cb_sem_in_r_estimates_the_path(session):
    out = main_module._execute_chat_tool("run_cfa", {"structural": True, "estimator": "ML"}, session, ChatReq())
    assert "error" not in out, out
    path = out["paths"][0]
    assert path["from"] == "信任" and path["to"] == "IDE" and path["p"] < 0.001 and 0.3 < path["beta"] < 0.7
    assert 0 < out["r2"]["IDE"] < 1
    assert out["report"]["en"][0].startswith("The covariance-based structural equation model was estimated with ML")


@needs_lavaan
def test_misspecified_cfa_fits_poorly(session):
    swapped = {"信任": ["信任1", "信任2", "IDE1", "IDE2"], "IDE": ["IDE3", "IDE4", "信任3", "信任4"]}
    out = main_module._execute_chat_tool("run_cfa", {}, {**session, "construct_dict": swapped}, ChatReq())
    assert "error" not in out, out
    assert out["fit"]["cfi"]["verdict"] == "poor" or out["fit"]["rmsea"]["verdict"] == "poor"


@needs_lavaan
def test_lavaan_bridge_reports_r_errors():
    df = pd.DataFrame({"x1": [1, 2, 3] * 40, "x2": [1, 2, 3] * 40})
    with pytest.raises(r_bridge.RBridgeError):
        r_bridge.run_lavaan(df, {"f1": ["x1", "x9"]})
