# -*- coding: utf-8 -*-
"""
R-backed endpoint tests: /analyze/efa, /analyze/deleted-alpha, /analyze/seminr

These tests require Rscript + R packages (psych, seminr) on PATH.
They are skipped when R is unavailable, keeping CI green.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import shutil
import pytest
import numpy as np
import pandas as pd
import tempfile

from fastapi.testclient import TestClient
from app.main import app, _inprocess_sessions
from app import main as main_module
from app.session_store import save_session, load_session, clear_session
from app import db as audit_db


@pytest.fixture(autouse=True)
def session_clean():
    _inprocess_sessions.clear()
    yield
    _inprocess_sessions.clear()


@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    monkeypatch.setattr(audit_db, "DB_PATH", str(tmp_path / "test_audit.db"))
    audit_db.init_db()
    yield

# R availability: prefer PATH, fall back to default install location.
try:
    from app.r_bridge import _find_rscript
    _find_rscript()
    r_not_available = False
    r_skip_reason = "Rscript not available"
except Exception as e:
    r_not_available = True
    r_skip_reason = f"Rscript not available: {e}"


@pytest.fixture()
def synthetic_df():
    np.random.seed(42)
    n = 120
    F_TR = np.random.normal(0, 1, n)
    F_PE = 0.6 * F_TR + 0.8 * np.random.normal(0, 1, n)
    return pd.DataFrame({
        "TR1": F_TR + np.random.normal(0, 0.3, n),
        "TR2": F_TR + np.random.normal(0, 0.4, n),
        "TR3": F_TR + np.random.normal(0, 0.4, n),
        "TR4": F_TR + np.random.normal(0, 0.35, n),
        "PE1": F_PE + np.random.normal(0, 0.3, n),
        "PE2": F_PE + np.random.normal(0, 0.35, n),
        "PE3": F_PE + np.random.normal(0, 0.4, n),
        "PE4": F_PE + np.random.normal(0, 0.3, n),
    })


@pytest.fixture()
def construct_dict():
    return {
        "Trust": ["TR1", "TR2", "TR3", "TR4"],
        "Performance": ["PE1", "PE2", "PE3", "PE4"],
    }


@pytest.fixture()
def structural_model():
    return {
        "Performance": ["Trust"],
    }


def _make_client():
    _inprocess_sessions.clear()
    return TestClient(app)


def _upload_synthetic(client, df):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        df.to_csv(tmp.name, index=False)
        files = {"file": ("survey.csv", open(tmp.name, "rb").read(), "text/csv")}
        return client.post("/upload", files=files)


def _inject_session(synthetic_df, construct_dict):
    _inprocess_sessions.setdefault("user_session_default", {}).update(
        {"df": synthetic_df, "construct_dict": construct_dict}
    )


r_not_available = shutil.which("Rscript") is None


class TestEFAEndpoint:
    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_efa_with_data(self, synthetic_df, construct_dict):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/efa", json={"max_factors": 2})
        assert r.status_code == 200
        data = r.json()
        assert "par_suggest" in data
        assert "efa_factors" in data

        history = client.get("/audit/history").json()["entries"]
        assert any(e["action"] == "analyze_efa" for e in history)

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_efa_requires_data(self):
        r = _make_client().post("/analyze/efa", json={"max_factors": 2})
        assert r.status_code == 400


class TestDeletedAlphaEndpoint:
    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_deleted_alpha_endpoint(self, synthetic_df, construct_dict):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/deleted-alpha", json={"items": construct_dict["Trust"]})
        assert r.status_code == 200
        data = r.json()
        assert "items" in data
        assert "deleted" in data

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_deleted_alpha_no_data(self):
        client = TestClient(app)
        r = client.post("/analyze/deleted-alpha", json={"items": ["TR1", "TR2"]})
        assert r.status_code == 400

    def test_deleted_alpha_without_r_returns_200(self, synthetic_df, construct_dict):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/deleted-alpha", json={"items": construct_dict["Trust"]})
        assert r.status_code == 200


class TestSeminrEndpoint:
    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_seminr_endpoint(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": construct_dict,
            "structural": structural_model,
            "bootstrap": 200,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert not data.get("error")

        # Reliability / measurement model
        assert set(data["reliability"].keys()) == {"Trust", "Performance"}
        for construct_stats in data["reliability"].values():
            assert 0 <= construct_stats["ave"] <= 1
            assert 0 <= construct_stats["composite_reliability"] <= 1

        # HTMT: only one pair for a 2-construct model, value must be a valid correlation-like ratio
        htmt = data["validity"]["htmt"]
        htmt_values = [v for row in htmt.values() for v in row.values()]
        assert len(htmt_values) == 1
        assert 0 <= htmt_values[0] <= 2  # HTMT can exceed 1 for poorly-discriminated constructs

        # Path significance: bootstrap p-value must be internally consistent with the t-stat
        path = data["paths"]["Trust  ->  Performance"]
        assert path["p_value"] is not None
        if abs(path["t_stat"]) > 2.6:  # ~p<0.01 two-tailed threshold
            assert path["p_value"] < 0.05

        # R-squared for the single dependent construct
        assert 0 <= data["r_squared"]["Performance"]["r_squared"] <= 1

        # f-squared effect size for the single path
        assert data["f_squared"]["Trust"]["Performance"] >= 0

        # Q2predict / PLSpredict: only the endogenous construct's items get out-of-sample predictions
        assert set(data["predictive"].keys()) == set(construct_dict["Performance"])
        for stats in data["predictive"].values():
            assert stats["rmse_pls"] > 0
            assert stats["rmse_lm_benchmark"] > 0

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_seminr_no_data(self):
        r = _make_client().post("/analyze/seminr", json={
            "measurement": {"Trust": ["TR1", "TR2"]},
            "structural": {"Performance": ["Trust"]},
        })
        assert r.status_code == 400

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_seminr_missing_models(self, synthetic_df, construct_dict):
        _inject_session(synthetic_df, construct_dict)
        r = _make_client().post("/analyze/seminr", json={})
        assert r.status_code == 400

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_seminr_blocked_by_l2_gate_on_noise_construct(self, synthetic_df):
        np.random.seed(1)
        n = len(synthetic_df)
        noisy_df = synthetic_df.copy()
        noisy_df["N1"] = np.random.normal(0, 1, n)
        noisy_df["N2"] = np.random.normal(0, 1, n)
        noisy_df["N3"] = np.random.normal(0, 1, n)
        cd = {"Trust": ["TR1", "TR2", "TR3", "TR4"], "Noise": ["N1", "N2", "N3"]}
        _inject_session(noisy_df, cd)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": cd,
            "structural": {"Noise": ["Trust"]},
            "bootstrap": 50,
        })
        assert r.status_code == 403
        assert "Noise" in r.json()["detail"]

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_seminr_is_audited(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        client.post("/analyze/seminr", json={
            "measurement": construct_dict, "structural": structural_model, "bootstrap": 50,
        })
        history = client.get("/audit/history").json()["entries"]
        assert any(e["action"] == "analyze_seminr" for e in history)


class _FakeRequest:
    """_resolve_user_id() only ever reads request.headers -- a real Request
    isn't needed to exercise the audit-logging path in a direct tool call."""
    headers: dict = {}


class TestRunSeminrValidationChatTool:
    """
    Phase 2 of the roadmap: the chat tool wraps the same run_seminr() the
    REST /analyze/seminr endpoint already uses, just trimming the result
    before it goes to the LLM -- so the real correctness check is that the
    numbers it keeps match /analyze/seminr's untrimmed output exactly, on
    the same data/spec.
    """

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_matches_analyze_seminr_endpoint_on_same_data(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        reference = client.post("/analyze/seminr", json={
            "measurement": construct_dict, "structural": structural_model, "bootstrap": 200,
        }).json()

        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        # seminr_wrapper.R pins bootstrap_model(..., seed = 123) internally,
        # so the same data/spec/bootstrap-count reproduces identical numbers
        # across the two calls -- no seeding needed on this (Python) side.
        tool_result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {"bootstrap": 200})

        assert "error" not in tool_result
        # HTMT: 2-construct model stays under the ≤8 full-matrix threshold
        assert tool_result["htmt"] == reference["validity"]["htmt"]
        # f-squared: only the declared paths' cells of seminr's full matrix
        assert tool_result["f_squared"] == {
            iv: {dv: reference["f_squared"][iv][dv]}
            for dv, ivs in structural_model.items() for iv in ivs
        }
        # Path results: seminr's own numbers, one compact row per path
        for name, ref in reference["paths"].items():
            iv, _, dv = (part.strip() for part in name.partition("->"))
            row = tool_result["paths"][f"{iv} → {dv}"]
            assert (row["beta"], row["t_stat"], row["p_value"]) == (ref["beta"], ref["t_stat"], ref["p_value"])
        assert set(tool_result["predictive"].keys()) == set(reference["predictive"].keys())
        # Bulk/redundant fields must not have leaked through
        assert "composite_scores" not in tool_result
        assert "measurement_loadings" not in tool_result

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_is_audited(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {})

        history = TestClient(app).get("/audit/history").json()["entries"]
        assert any(e["action"] == "chat_run_seminr_validation" for e in history)

    def test_reports_r_unavailable_without_crashing(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        # Simulate the "R not installed" case regardless of whether this
        # machine actually has R, so this path is covered in CI either way.
        from app.r_bridge import RBridgeError
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model

        def _raise(*a, **k):
            raise RBridgeError("Rscript not available")
        monkeypatch.setattr(main_module, "run_seminr", _raise)

        result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {})
        assert "error" in result
        assert "R" in result["error"]


class TestMediationAnalysis:
    """
    Phase 4 of the roadmap. specific_effect_significance() is seminr's own
    built-in mediation test (Zhao, Lynch & Chen 2010), not a new formula --
    manually verified once against R directly (see the plan) that its point
    estimate for a specific indirect effect equals the product of the two
    direct path betas within rounding. These tests encode that same check
    as an automated case, using a synthetic A->M->B chain with known
    (if noisy) generating coefficients.
    """

    @pytest.fixture()
    def mediation_df(self):
        np.random.seed(42)
        n = 300
        FA = np.random.normal(0, 1, n)
        FM = 0.6 * FA + np.random.normal(0, 0.8, n)
        FB = 0.5 * FM + np.random.normal(0, 0.8, n)
        return pd.DataFrame({
            "A1": FA + np.random.normal(0, 0.3, n), "A2": FA + np.random.normal(0, 0.3, n), "A3": FA + np.random.normal(0, 0.3, n),
            "M1": FM + np.random.normal(0, 0.3, n), "M2": FM + np.random.normal(0, 0.3, n), "M3": FM + np.random.normal(0, 0.3, n),
            "B1": FB + np.random.normal(0, 0.3, n), "B2": FB + np.random.normal(0, 0.3, n), "B3": FB + np.random.normal(0, 0.3, n),
        })

    @pytest.fixture()
    def mediation_construct_dict(self):
        return {"A": ["A1", "A2", "A3"], "M": ["M1", "M2", "M3"], "B": ["B1", "B2", "B3"]}

    @pytest.fixture()
    def mediation_structural_model(self):
        return {"M": ["A"], "B": ["A", "M"]}

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_indirect_effect_matches_product_of_direct_betas(self, mediation_df, mediation_construct_dict, mediation_structural_model):
        _inject_session(mediation_df, mediation_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": mediation_construct_dict,
            "structural": mediation_structural_model,
            "bootstrap": 200,
            "mediation": [{"from": "A", "through": ["M"], "to": "B"}],
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")

        direct_am = data["paths"]["A  ->  M"]["beta"]
        direct_mb = data["paths"]["M  ->  B"]["beta"]
        indirect = data["mediation"]["A->M->B"]
        assert not indirect.get("error")
        assert indirect["beta"] == pytest.approx(direct_am * direct_mb, abs=0.02)
        assert indirect["significant"] is True  # generating coefficients (0.6, 0.5) are both far from zero
        assert indirect["p_value"] < 0.05

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_bad_construct_name_reports_error_without_failing_whole_request(self, mediation_df, mediation_construct_dict, mediation_structural_model):
        _inject_session(mediation_df, mediation_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": mediation_construct_dict,
            "structural": mediation_structural_model,
            "bootstrap": 100,
            "mediation": [{"from": "DOES_NOT_EXIST", "through": ["M"], "to": "B"}],
        })
        assert r.status_code == 200  # the request itself must still succeed
        data = r.json()
        assert not data.get("error")  # the overall seminr run isn't affected by one bad mediation request
        med = data["mediation"]["DOES_NOT_EXIST->M->B"]
        assert med.get("error")

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_via_chat_tool_with_mediation_param(self, mediation_df, mediation_construct_dict, mediation_structural_model):
        _inject_session(mediation_df, mediation_construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = mediation_structural_model
        result = main_module._tool_exec_run_seminr_validation(
            session, _FakeRequest(), {"bootstrap": 100, "mediation": [{"from": "A", "through": ["M"], "to": "B"}]},
        )
        assert "error" not in result
        assert "A->M->B" in result["mediation"]
        assert result["mediation"]["A->M->B"]["beta"] > 0

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_no_mediation_param_omits_key_backward_compatibly(self, synthetic_df, construct_dict, structural_model):
        # Every pre-existing caller of run_seminr()/_tool_exec_run_seminr_validation
        # (Phase 2) never passes mediation -- confirm nothing changed for them.
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {"bootstrap": 100})
        assert "mediation" not in result


class TestModerationAnalysis:
    """
    Phase 5 of the roadmap. interaction_term() is seminr's own built-in
    moderation mechanism (product-indicator method). Manually verified once
    against R directly (see the plan) with a synthetic X, Z, Y where the
    data-generating process has a known interaction coefficient (0.4): the
    recovered interaction path was significant (p<0.001), same sign, and
    comparable magnitude (0.464). These tests encode that same DGP as an
    automated case.
    """

    @pytest.fixture()
    def moderation_df(self):
        np.random.seed(7)
        n = 400
        FX = np.random.normal(0, 1, n)
        FZ = np.random.normal(0, 1, n)
        FY = 0.3 * FX + 0.2 * FZ + 0.4 * (FX * FZ) + np.random.normal(0, 0.7, n)
        return pd.DataFrame({
            "X1": FX + np.random.normal(0, 0.3, n), "X2": FX + np.random.normal(0, 0.3, n), "X3": FX + np.random.normal(0, 0.3, n),
            "Z1": FZ + np.random.normal(0, 0.3, n), "Z2": FZ + np.random.normal(0, 0.3, n), "Z3": FZ + np.random.normal(0, 0.3, n),
            "Y1": FY + np.random.normal(0, 0.3, n), "Y2": FY + np.random.normal(0, 0.3, n), "Y3": FY + np.random.normal(0, 0.3, n),
        })

    @pytest.fixture()
    def moderation_construct_dict(self):
        return {"X": ["X1", "X2", "X3"], "Z": ["Z1", "Z2", "Z3"], "Y": ["Y1", "Y2", "Y3"]}

    @pytest.fixture()
    def moderation_structural_model(self):
        return {"Y": ["X", "Z"]}

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_recovers_known_interaction_effect(self, moderation_df, moderation_construct_dict, moderation_structural_model):
        _inject_session(moderation_df, moderation_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": moderation_construct_dict,
            "structural": moderation_structural_model,
            "bootstrap": 200,
            "moderation": [{"iv": "X", "moderator": "Z", "dv": "Y"}],
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")

        mod = data["moderation"]["X*Z->Y"]
        assert not mod.get("error")
        assert mod["beta"] > 0  # true interaction coefficient (0.4) is positive
        assert mod["significant"] is True
        assert mod["p_value"] < 0.05

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_bad_construct_name_reports_error_without_failing_whole_request(self, moderation_df, moderation_construct_dict, moderation_structural_model):
        _inject_session(moderation_df, moderation_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": moderation_construct_dict,
            "structural": moderation_structural_model,
            "bootstrap": 100,
            "moderation": [{"iv": "DOES_NOT_EXIST", "moderator": "Z", "dv": "Y"}],
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")
        mod = data["moderation"]["DOES_NOT_EXIST*Z->Y"]
        assert mod.get("error")

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_via_chat_tool_with_moderation_param(self, moderation_df, moderation_construct_dict, moderation_structural_model):
        _inject_session(moderation_df, moderation_construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = moderation_structural_model
        result = main_module._tool_exec_run_seminr_validation(
            session, _FakeRequest(), {"bootstrap": 100, "moderation": [{"iv": "X", "moderator": "Z", "dv": "Y"}]},
        )
        assert "error" not in result
        assert "X*Z->Y" in result["moderation"]

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_no_moderation_param_omits_key_backward_compatibly(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {"bootstrap": 100})
        assert "moderation" not in result


class TestFormativeMeasurement:
    """
    Phase 6 of the roadmap. composite(..., weights=mode_B) is seminr's own
    built-in formative-mode estimator. Manually verified once against R
    directly (see the plan) with 3 independently generated formative items
    with known true weights 0.5 / 0.3 / 0.1: the recovered outer weight for
    the near-zero item (FI3) was small (0.142) and not bootstrap-significant
    (p=0.230), the other two were significant, and all indicator VIFs were
    near 1.0 (no collinearity, as expected from independent generation).
    These tests encode that same DGP as an automated case.
    """

    @pytest.fixture()
    def formative_df(self):
        np.random.seed(11)
        n = 300
        FI1 = np.random.normal(0, 1, n)
        FI2 = np.random.normal(0, 1, n)
        FI3 = np.random.normal(0, 1, n)
        FI = 0.5 * FI1 + 0.3 * FI2 + 0.1 * FI3 + np.random.normal(0, 0.3, n)
        FY = 0.5 * FI + np.random.normal(0, 0.7, n)
        return pd.DataFrame({
            "FI1": FI1, "FI2": FI2, "FI3": FI3,
            "Y1": FY + np.random.normal(0, 0.3, n), "Y2": FY + np.random.normal(0, 0.3, n), "Y3": FY + np.random.normal(0, 0.3, n),
        })

    @pytest.fixture()
    def formative_construct_dict(self):
        return {"FI": ["FI1", "FI2", "FI3"], "Y": ["Y1", "Y2", "Y3"]}

    @pytest.fixture()
    def formative_structural_model(self):
        return {"Y": ["FI"]}

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_recovers_known_formative_weights_and_vif(self, formative_df, formative_construct_dict, formative_structural_model):
        _inject_session(formative_df, formative_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": formative_construct_dict,
            "structural": formative_structural_model,
            "bootstrap": 300,
            "formative_constructs": ["FI"],
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")

        weights = data["weights"]
        assert weights["FI1  ->  FI"]["significant"] is True
        assert weights["FI2  ->  FI"]["significant"] is True
        assert weights["FI3  ->  FI"]["weight"] < weights["FI1  ->  FI"]["weight"], \
            "true weight 0.1 must recover a smaller outer weight than the 0.5/0.3 items"

        # VIF is only a meaningful diagnostic for the *formative* construct's
        # own indicators (independently generated here, so should show no
        # collinearity) -- Y's indicators are deliberately correlated
        # (reflective, AVE ~0.9) and are expected to show high VIF, which is
        # normal and not a defect to assert against.
        fi_vif = data["validity"]["vif_items"]["FI"]
        for item_vif in fi_vif.values():
            assert item_vif < 2.0, "independently generated formative items must show no meaningful collinearity"

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_via_chat_tool_with_formative_constructs_param(self, formative_df, formative_construct_dict, formative_structural_model):
        _inject_session(formative_df, formative_construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = formative_structural_model
        result = main_module._tool_exec_run_seminr_validation(
            session, _FakeRequest(), {"bootstrap": 200, "formative_constructs": ["FI"]},
        )
        assert "error" not in result
        assert "FI3  ->  FI" in result["weights"]

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_reflective_declaration_unaffected_when_omitted(self, synthetic_df, construct_dict, structural_model):
        # Backward-compatibility: omitting formative_constructs must leave
        # Phase 2/4/5 behavior (reflective AVE/loadings-based estimation via
        # composite()'s mode_A default) completely unchanged -- HTMT/f_squared
        # still come back as before, and no formative-only "weights" key is
        # surfaced when nothing was declared formative.
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {"bootstrap": 100})
        assert "error" not in result
        assert "htmt" in result
        assert "vif_items" in result  # always computed regardless of mode, unaffected either way
        assert "weights" not in result


class TestHigherOrderConstructs:
    """
    Phase 8 of the roadmap. higher_composite(..., method=two_stage) is
    seminr's own built-in second-order estimator (Becker et al., 2012).
    seminr's higher_reflective() is documented as CBSEM-only, not PLS, so
    higher_composite() (which supports both mode_A/reflective and
    mode_B/formative weighting of the dimensions) is the only higher-order
    path usable in this PLS-only system.

    Manually verified once against R directly (see the plan) with a
    synthetic second-order construct Q formed by two first-order reflective
    dimensions D1, D2 (true loadings 0.8, 0.7 on Q) predicting an outcome Y
    (true path coefficient 0.5): recovered dimension loadings/weights on Q
    were both large and significant, and the Q -> Y path recovered at 0.46-
    0.49 across reruns, matching the true 0.5 within sampling noise. Also
    confirmed seminr's predict_pls has no published Q2predict procedure for
    higher-order models and degrades to an empty `predictive` rather than
    erroring -- already handled by the wrapper's existing tryCatch around
    that block, so no separate code path was needed for it.
    """

    @pytest.fixture()
    def hoc_df(self):
        np.random.seed(3)
        n = 300
        FQ = np.random.normal(0, 1, n)
        FD1 = 0.8 * FQ + np.random.normal(0, 0.5, n)
        FD2 = 0.7 * FQ + np.random.normal(0, 0.5, n)
        FY = 0.5 * FQ + np.random.normal(0, 0.8, n)
        return pd.DataFrame({
            "D1_1": FD1 + np.random.normal(0, 0.3, n), "D1_2": FD1 + np.random.normal(0, 0.3, n), "D1_3": FD1 + np.random.normal(0, 0.3, n),
            "D2_1": FD2 + np.random.normal(0, 0.3, n), "D2_2": FD2 + np.random.normal(0, 0.3, n), "D2_3": FD2 + np.random.normal(0, 0.3, n),
            "Y1": FY + np.random.normal(0, 0.3, n), "Y2": FY + np.random.normal(0, 0.3, n), "Y3": FY + np.random.normal(0, 0.3, n),
        })

    @pytest.fixture()
    def hoc_construct_dict(self):
        return {"D1": ["D1_1", "D1_2", "D1_3"], "D2": ["D2_1", "D2_2", "D2_3"], "Y": ["Y1", "Y2", "Y3"]}

    @pytest.fixture()
    def hoc_structural_model(self):
        return {"Y": ["Q"]}

    @pytest.fixture()
    def hoc_spec(self):
        return {"Q": {"dimensions": ["D1", "D2"], "formative": False}}

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_recovers_known_second_order_structure(self, hoc_df, hoc_construct_dict, hoc_structural_model, hoc_spec):
        _inject_session(hoc_df, hoc_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": hoc_construct_dict,
            "structural": hoc_structural_model,
            "bootstrap": 300,
            "higher_order": hoc_spec,
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")

        path = data["paths"]["Q  ->  Y"]
        assert 0.3 < path["beta"] < 0.65  # true coefficient is 0.5
        assert path["p_value"] < 0.05

        assert data["higher_order_constructs"] == {"Q": {"dimensions": ["D1", "D2"], "formative": False}}

        # Both dimensions must load meaningfully onto Q -- the reflective
        # (mode_A default) case, so this shows up as ordinary loadings/
        # reliability on Q, not the weights table (that's the formative case).
        assert data["reliability"]["Q"]["ave"] > 0.5

        # Q2predict has no published procedure for higher-order models in
        # seminr -- must degrade to empty, not error or fabricate a number.
        assert data["predictive"] == {} or data["predictive"] == []

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_formative_second_order_recovers_dimension_weights(self, hoc_df, hoc_construct_dict, hoc_structural_model):
        _inject_session(hoc_df, hoc_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": hoc_construct_dict,
            "structural": hoc_structural_model,
            "bootstrap": 300,
            "higher_order": {"Q": {"dimensions": ["D1", "D2"], "formative": True}},
        })
        assert r.status_code == 200
        data = r.json()
        assert not data.get("error")

        weights = data["weights"]
        assert weights["D1  ->  Q"]["significant"] is True
        assert weights["D2  ->  Q"]["significant"] is True

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_bad_dimension_name_rejected_before_reaching_r(self, hoc_df, hoc_construct_dict, hoc_structural_model):
        _inject_session(hoc_df, hoc_construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/seminr", json={
            "measurement": hoc_construct_dict,
            "structural": hoc_structural_model,
            "bootstrap": 100,
            "higher_order": {"Q": {"dimensions": ["D1", "DOES_NOT_EXIST"]}},
        })
        assert r.status_code == 400

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_via_chat_tool_with_higher_order_param(self, hoc_df, hoc_construct_dict, hoc_structural_model, hoc_spec):
        _inject_session(hoc_df, hoc_construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = hoc_structural_model
        result = main_module._tool_exec_run_seminr_validation(
            session, _FakeRequest(), {"bootstrap": 200, "higher_order": hoc_spec},
        )
        assert "error" not in result
        assert result["higher_order_constructs"] == hoc_spec

    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_no_higher_order_param_omits_key_backward_compatibly(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        session = _inprocess_sessions["user_session_default"]
        session["chat_structural_model"] = structural_model
        result = main_module._tool_exec_run_seminr_validation(session, _FakeRequest(), {"bootstrap": 100})
        assert "error" not in result
        assert "higher_order_constructs" not in result


class TestPlsCompositeScoreEndpoint:
    @pytest.mark.skipif(r_not_available, reason="Rscript not installed locally")
    def test_pls_composite_is_audited(self, synthetic_df, construct_dict, structural_model):
        _inject_session(synthetic_df, construct_dict)
        client = TestClient(app)
        r = client.post("/analyze/composite", json={
            "weighting": "pls", "structural_model": structural_model, "bootstrap": 30,
        })
        assert r.status_code == 200
        history = client.get("/audit/history").json()["entries"]
        composite_entries = [e for e in history if e["action"] == "analyze_composite"]
        assert len(composite_entries) == 1
        assert composite_entries[0]["request_params"]["weighting"] == "pls"
