# -*- coding: utf-8 -*-
"""
Survey Analysis Assistant — Test Suite
Tests stats engine + all API endpoints with synthetic data, including multi-user isolation.
"""

import pytest
import numpy as np
import pandas as pd
import shutil
import tempfile
import copy
import json
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.stats_engine import (
    load_data,
    calc_cronbach,
    calc_loadings_ave_cr,
    calc_cross_loadings,
    calc_bootstrapping,
    calc_vif,
    calc_r_squared,
    optimize_measurement,
    optimize_structural_path,
    optimize_unified,
    detect_careless_responses,
    calc_deleted_alpha,
    calc_composite_score,
    calc_total_effects,
    calc_ipma,
    build_model_diagram_dot,
    render_diagram_png,
)

from fastapi.testclient import TestClient
from app.main import app, _inprocess_sessions
from app import main as main_module
from app import db as audit_db

# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolated_audit_db(tmp_path, monkeypatch):
    """
    Every test gets its own throwaway SQLite file instead of the real
    /app/data/audit.db -- otherwise tests would accumulate rows across runs
    (and across each other) and any assertion on row counts or "latest
    entry" would be flaky.
    """
    monkeypatch.setattr(audit_db, "DB_PATH", str(tmp_path / "test_audit.db"))
    audit_db.init_db()
    yield


def _fake_seminr(df, measurement, structural, bootstrap=200, **kwargs):
    """Stand-in for R/seminr in unit tests (the 對話助手's diagnosis calls R):
    loadings are item-sum correlations, paths the fast engine's bootstrap."""
    from app.stats_engine import calc_bootstrapping, calc_cronbach, calc_r_squared
    reliability, loadings = {}, {}
    for c, items in measurement.items():
        total = df[items].sum(axis=1)
        L = [float(np.corrcoef(df[i], total)[0, 1]) for i in items]
        for i, x in zip(items, L):
            loadings[i] = [round(x, 4)]
        ave = float(np.mean(np.square(L)))
        cr = sum(L) ** 2 / (sum(L) ** 2 + sum(1 - x * x for x in L))
        alpha = calc_cronbach(df, items).get("alpha")
        reliability[c] = {"cronbach_alpha": alpha, "rho_a": alpha, "composite_reliability": round(cr, 4), "ave": round(ave, 4)}
    paths = {f"{r['independent']}  ->  {r['dependent']}": {"beta": r["beta"], "t_stat": r["t_stat"], "p_value": r["p_value"],
                                                          "ci_2_5": None, "ci_97_5": None}
             for r in calc_bootstrapping(df, measurement, structural, 50)}
    r2 = {r["dependent"]: {"r_squared": r["R2"]} for r in calc_r_squared(df, measurement, structural)}
    return {"measurement_loadings": loadings, "reliability": reliability, "paths": paths, "r_squared": r2,
            "validity": {"htmt": {}}, "vif": {}, "f_squared": {}, "predictive": {}}


@pytest.fixture(autouse=True)
def fake_r(monkeypatch):
    monkeypatch.setattr(main_module, "run_seminr", _fake_seminr)


@pytest.fixture
def synthetic_df():
    np.random.seed(42)
    n = 120
    F_TR = np.random.normal(0, 1, n)
    F_PE = 0.6 * F_TR + 0.8 * np.random.normal(0, 1, n)
    F_EE = np.random.normal(0, 1, n)
    data = {
        "TR1": F_TR + np.random.normal(0, 0.3, n),
        "TR2": F_TR + np.random.normal(0, 0.3, n),
        "TR3": F_TR + np.random.normal(0, 0.4, n),
        "TR4": F_TR + np.random.normal(0, 0.35, n),
        "PE1": F_PE + np.random.normal(0, 0.3, n),
        "PE2": F_PE + np.random.normal(0, 0.35, n),
        "PE3": F_PE + np.random.normal(0, 0.4, n),
        "PE4": F_PE + np.random.normal(0, 0.3, n),
        "EE1": F_EE + np.random.normal(0, 0.3, n),
        "EE2": F_EE + np.random.normal(0, 0.35, n),
        "EE3": F_EE + np.random.normal(0, 0.4, n),
        "EE4": np.random.normal(0, 1, n),
    }
    return pd.DataFrame(data)


@pytest.fixture
def construct_dict():
    return {
        "TR": ["TR1", "TR2", "TR3", "TR4"],
        "PE": ["PE1", "PE2", "PE3", "PE4"],
        "EE": ["EE1", "EE2", "EE3", "EE4"],
    }


@pytest.fixture
def structural_model():
    return {
        "PE": ["TR"],
        "EE": ["TR", "PE"],
    }


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _make_client(clear: bool = True):
    if clear:
        _inprocess_sessions.clear()
    return TestClient(app)


def _upload_synthetic(client, df):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        df.to_csv(tmp.name, index=False)
        files = {"file": ("survey.csv", open(tmp.name, "rb").read(), "text/csv")}
        return client.post("/upload", files=files)


# ─────────────────────────────────────────────
# Stats Engine Tests
# ─────────────────────────────────────────────

class TestCronbachAlpha:
    def test_high_alpha_construct(self, synthetic_df):
        result = calc_cronbach(synthetic_df, ["TR1", "TR2", "TR3", "TR4"])
        assert result["alpha"] is not None
        assert result["alpha"] > 0.7, f"Expected alpha > 0.7, got {result['alpha']}"
        assert "🟢" in result["status"]

    def test_too_few_items(self, synthetic_df):
        result = calc_cronbach(synthetic_df, ["TR1"])
        assert result["alpha"] is None

    def test_ci_bounds(self, synthetic_df):
        result = calc_cronbach(synthetic_df, ["TR1", "TR2", "TR3"])
        assert result["ci"][0] < result["alpha"] < result["ci"][1]


class TestAVEandCR:
    def test_strong_construct_passes(self, synthetic_df):
        result = calc_loadings_ave_cr(synthetic_df, ["TR1", "TR2", "TR3", "TR4"])
        assert result["AVE"] is not None
        assert result["AVE"] >= 0.5, f"Expected AVE >= 0.5 for Trust, got {result['AVE']}"
        assert result["CR"] >= 0.7, f"Expected CR >= 0.7 for Trust, got {result['CR']}"

    def test_noisy_item_lowers_ave(self, synthetic_df):
        result_with_noise = calc_loadings_ave_cr(synthetic_df, ["EE1", "EE2", "EE3", "EE4"])
        result_clean = calc_loadings_ave_cr(synthetic_df, ["EE1", "EE2", "EE3"])
        assert result_clean["AVE"] >= result_with_noise.get("AVE", 0)

    def test_loadings_dict_keys(self, synthetic_df):
        items = ["TR1", "TR2", "TR3"]
        result = calc_loadings_ave_cr(synthetic_df, items)
        assert set(result["loadings"].keys()) == set(items)


class TestCrossLoadings:
    def test_returns_matrix_and_diagnosis(self, synthetic_df, construct_dict):
        result = calc_cross_loadings(synthetic_df, construct_dict)
        assert "matrix" in result
        assert "diagnosis" in result
        assert len(result["diagnosis"]) == 12  # 3 constructs x 4 items

    def test_trust_items_load_highest_on_trust(self, synthetic_df, construct_dict):
        result = calc_cross_loadings(synthetic_df, construct_dict)
        matrix = result["matrix"]
        for item in ["TR1", "TR2", "TR3", "TR4"]:
            row = matrix[item]
            assert row["TR"] == max(row.values()), f"{item} should load highest on TR, got {row}"

    def test_green_status_for_strong_items(self, synthetic_df, construct_dict):
        result = calc_cross_loadings(synthetic_df, construct_dict)
        tr_items = [d for d in result["diagnosis"] if d["construct"] == "TR"]
        green_count = sum(1 for d in tr_items if "🟢" in d["status"])
        assert green_count >= 2, "At least 2 TR items should have green status"


class TestBootstrapping:
    def test_returns_path_results(self, synthetic_df, construct_dict, structural_model):
        results = calc_bootstrapping(synthetic_df, construct_dict, structural_model, iterations=100)
        assert len(results) > 0
        for r in results:
            assert "path" in r
            assert "p_value" in r
            assert "t_stat" in r
            assert "beta" in r
            assert "significant" in r

    def test_significant_path_has_correct_flags(self, synthetic_df, construct_dict, structural_model):
        results = calc_bootstrapping(synthetic_df, construct_dict, structural_model, iterations=100)
        for r in results:
            if r["significant"]:
                assert r["p_value"] < 0.05
                assert r["t_stat"] > 1.96

    def test_trust_to_performance_is_significant(self, synthetic_df, construct_dict, structural_model):
        results = calc_bootstrapping(synthetic_df, construct_dict, structural_model, iterations=200)
        trust_perf = next((r for r in results if r["independent"] == "TR" and r["dependent"] == "PE"), None)
        assert trust_perf is not None
        assert trust_perf["significant"], f"TR→PE should be significant, P={trust_perf['p_value']}"


class TestVIF:
    def test_returns_vif_values(self, synthetic_df, construct_dict, structural_model):
        results = calc_vif(synthetic_df, construct_dict, structural_model)
        assert len(results) > 0
        for r in results:
            assert r["VIF"] > 0

    def test_single_predictor_skipped(self, synthetic_df, construct_dict):
        model = {"Performance": ["Trust"]}
        results = calc_vif(synthetic_df, construct_dict, model)
        assert results == []


class TestRSquared:
    def test_returns_r2_values(self, synthetic_df, construct_dict, structural_model):
        results = calc_r_squared(synthetic_df, construct_dict, structural_model)
        assert len(results) > 0
        for r in results:
            assert 0 <= r["R2"] <= 1

    def test_level_classification(self, synthetic_df, construct_dict, structural_model):
        results = calc_r_squared(synthetic_df, construct_dict, structural_model)
        for r in results:
            assert r["level"] in ["強 (Strong)", "中 (Moderate)", "弱 (Weak)", "極弱 (Very Weak)"]


# ─────────────────────────────────────────────
# Optimization Engine Tests
# ─────────────────────────────────────────────

class TestOptimizeMeasurement:
    def test_removes_noisy_item(self, synthetic_df, construct_dict):
        result = optimize_measurement(synthetic_df, construct_dict)
        log = result["log"]
        ee_log = next((e for e in log if e["construct"] == "EE"), None)
        assert ee_log is not None
        final_items = ee_log["final_items"]
        assert len(final_items) >= 2

    def test_strong_construct_untouched(self, synthetic_df, construct_dict):
        result = optimize_measurement(synthetic_df, construct_dict)
        tr_log = next((e for e in result["log"] if e["construct"] == "TR"), None)
        assert tr_log is not None
        assert len(tr_log["removed_items"]) == 0, "TR items should not be removed"

    def test_returns_optimized_dict(self, synthetic_df, construct_dict):
        result = optimize_measurement(synthetic_df, construct_dict)
        assert "optimized_construct_dict" in result
        for construct in construct_dict:
            assert construct in result["optimized_construct_dict"]

    def test_min_2_items_floor(self):
        bad_dict = {"Noise": [f"N{i}" for i in range(5)]}
        np.random.seed(0)
        noisy_df = pd.DataFrame({f"N{i}": np.random.normal(0, 1, 100) for i in range(5)})
        result = optimize_measurement(noisy_df, bad_dict)
        noise_log = next(e for e in result["log"] if e["construct"] == "Noise")
        assert len(noise_log["final_items"]) >= 2

    def test_log_records_all_constructs(self, synthetic_df, construct_dict):
        result = optimize_measurement(synthetic_df, construct_dict)
        logged_constructs = {e["construct"] for e in result["log"]}
        assert logged_constructs == set(construct_dict.keys())


class TestOptimizeStructuralPath:
    def test_returns_result_dict(self, synthetic_df, construct_dict, structural_model):
        result = optimize_structural_path(
            synthetic_df, construct_dict, structural_model,
            target_indep="TR", target_dep="PE",
            max_drop_ratio=0.10, boot_iterations=100
        )
        assert "status" in result
        assert result["status"] in ("success", "failed")

    def test_drop_log_has_entries(self, synthetic_df, construct_dict, structural_model):
        result = optimize_structural_path(
            synthetic_df, construct_dict, structural_model,
            target_indep="TR", target_dep="PE",
            max_drop_ratio=0.10, boot_iterations=100
        )
        if result["status"] == "success":
            assert result["drop_count"] >= 1
        else:
            assert len(result.get("drop_log", [])) > 0

    def test_respects_max_drop_ratio(self, synthetic_df, construct_dict, structural_model):
        result = optimize_structural_path(
            synthetic_df, construct_dict, structural_model,
            target_indep="TR", target_dep="EE",
            max_drop_ratio=0.05, boot_iterations=50
        )
        if result["status"] == "success":
            assert result["drop_pct"] <= 5.5
        else:
            assert result["max_drop"] == int(len(synthetic_df) * 0.05)

    def test_missing_variable_returns_error(self, synthetic_df, construct_dict, structural_model):
        result = optimize_structural_path(
            synthetic_df, construct_dict, structural_model,
            target_indep="NonExistent", target_dep="PE",
            max_drop_ratio=0.10, boot_iterations=50
        )
        assert result["status"] == "error"


class TestOptimizeUnified:
    def test_stage_a_blocked_skips_stage_b(self):
        # Pure-noise items can never reach AVE >= 0.5, even at the 2-item floor.
        np.random.seed(0)
        noisy_df = pd.DataFrame({f"N{i}": np.random.normal(0, 1, 100) for i in range(5)})
        bad_dict = {"Noise": [f"N{i}" for i in range(5)]}
        result = optimize_unified(noisy_df, bad_dict, {"Noise": []}, boot_iterations=50)
        assert result["status"] == "blocked_at_stage_a"
        assert result["stage_a"]["passed"] is False
        assert result["stage_b"] is None
        assert "Noise" in result["msg"]

    def test_already_significant_path_is_not_searched(self, synthetic_df, construct_dict, structural_model):
        # TR -> PE is a real, strong designed relationship (always significant on this seed).
        result = optimize_unified(
            synthetic_df, construct_dict, structural_model, boot_iterations=100
        )
        assert result["status"] == "completed"
        assert result["stage_a"]["passed"] is True
        pe_entry = next(e for e in result["stage_b"] if e["path"] == "TR → PE")
        assert pe_entry["status"] == "already_significant"
        assert pe_entry["baseline"]["significant"] is True
        # optimize_structural_path's own output keys (drop_count etc.) must NOT appear --
        # confirms the search was actually skipped, not run-and-coincidentally-matched.
        assert "drop_count" not in pe_entry

    def test_failed_search_produces_construct_review_suggestion(self, synthetic_df, construct_dict, structural_model):
        # EE's true factor is independent noise -- TR -> EE has no real relationship and
        # reliably stays non-significant (p~0.06) even after the sample-drop budget is
        # exhausted. PE -> EE is right at the p~0.05 boundary and can occasionally get
        # "rescued" by outlier removal despite there being no real effect -- that's not a
        # test bug, it's the documented researcher-degrees-of-freedom risk this design is
        # meant to surface via the EXPLORATORY framing, not hide. So we only assert on the
        # reliably-failing path, and separately check the suggestion mechanism is
        # self-consistent for whichever paths actually end up "failed".
        result = optimize_unified(
            synthetic_df, construct_dict, structural_model,
            max_drop_ratio=0.10, boot_iterations=100,
        )
        ee_entries = [e for e in result["stage_b"] if e["dependent"] == "EE"]
        assert len(ee_entries) == 2  # TR->EE and PE->EE

        tr_ee = next(e for e in ee_entries if e["independent"] == "TR")
        assert tr_ee["status"] == "failed"

        suggested_paths = {s["path"] for s in result["construct_review_suggestions"]}
        failed_paths = {e["path"] for e in ee_entries if e["status"] == "failed"}
        assert failed_paths.issubset(suggested_paths)
        assert "TR → EE" in suggested_paths
        # Construct deletion must never be automatic -- only ever a suggestion string.
        for s in result["construct_review_suggestions"]:
            assert "系統不會自動執行" in s["suggestion"]

    def test_stage_b_search_finds_significance_with_l1_disabled(self):
        # A weak-but-real effect suppressed by a handful of extreme outliers: not
        # significant on the full sample, but Cook's-Distance removal within the
        # drop budget should restore significance. This exercises the raw search
        # mechanism with the L1 gate explicitly turned off -- the "was this ever
        # a legitimate justification to drop these points" question is covered
        # separately by TestDataQualityGate below.
        np.random.seed(11)
        n = 100
        F_A = np.random.normal(0, 1, n)
        F_B = 0.30 * F_A + 1.0 * np.random.normal(0, 1, n)
        data = {
            "A1": F_A + np.random.normal(0, 0.3, n), "A2": F_A + np.random.normal(0, 0.3, n), "A3": F_A + np.random.normal(0, 0.3, n),
            "B1": F_B + np.random.normal(0, 0.3, n), "B2": F_B + np.random.normal(0, 0.3, n), "B3": F_B + np.random.normal(0, 0.3, n),
        }
        for i in [2, 5, 9]:
            data["B1"][i] += 14
            data["B2"][i] -= 13
            data["B3"][i] += 15
        df = pd.DataFrame(data)
        cd = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}
        sm = {"B": ["A"]}

        result = optimize_unified(df, cd, sm, max_drop_ratio=0.10, boot_iterations=150, require_data_quality_flag=False)
        assert result["status"] == "completed"
        assert result["data_quality"] is None
        entry = result["stage_b"][0]
        assert entry["baseline"]["significant"] is False
        assert entry["status"] == "success"
        assert entry["final_p"] < 0.05
        assert entry["drop_pct"] <= 10.5
        assert result["construct_review_suggestions"] == []


class TestDetectCarelessResponses:
    def _mixed_df(self):
        np.random.seed(3)
        n = 60
        F = np.random.normal(0, 1, n)
        df = pd.DataFrame({
            "C1": F + np.random.normal(0, 0.3, n),
            "C2": F + np.random.normal(0, 0.3, n),
            "C3": F + np.random.normal(0, 0.3, n),
            "C4": F + np.random.normal(0, 0.3, n),
        })
        # Row 0: normal respondent. Row 1: straight-line (same value all items).
        df.loc[1, ["C1", "C2", "C3", "C4"]] = 3.0
        return df

    def test_normal_respondent_not_flagged(self):
        df = self._mixed_df()
        cd = {"C": ["C1", "C2", "C3", "C4"]}
        result = detect_careless_responses(df, cd)
        row0 = next(r for r in result["respondents"] if r["index"] == 0)
        assert row0["recommend_review"] is False

    def test_straight_line_respondent_flagged(self):
        df = self._mixed_df()
        cd = {"C": ["C1", "C2", "C3", "C4"]}
        result = detect_careless_responses(df, cd)
        row1 = next(r for r in result["respondents"] if r["index"] == 1)
        assert "low_irv" in row1["signals_triggered"]
        assert "long_string" in row1["signals_triggered"]
        assert row1["recommend_review"] is True
        assert 1 in result["flagged_indices"]

    def test_single_signal_alone_is_not_enough(self):
        # min_signals=2 is the whole point -- one triggered signal must not
        # be sufficient on its own (Curran, 2016).
        df = self._mixed_df()
        cd = {"C": ["C1", "C2", "C3", "C4"]}
        result = detect_careless_responses(df, cd, min_signals=5)  # impossible to reach
        assert result["flagged_count"] == 0
        for r in result["respondents"]:
            if r["signal_count"] > 0:
                assert r["recommend_review"] is False

    def test_response_time_signal_only_used_when_column_given(self):
        df = self._mixed_df()
        cd = {"C": ["C1", "C2", "C3", "C4"]}
        without_time = detect_careless_responses(df, cd)
        assert "fast_response" not in without_time["signals_used"]

        df["duration_sec"] = np.random.uniform(60, 300, len(df))
        with_time = detect_careless_responses(df, cd, time_column="duration_sec")
        assert "fast_response" in with_time["signals_used"]


class TestDataQualityGate:
    """
    Phase 3 / L1: Stage B must never drop a sample on Cook's Distance alone --
    it needs a corroborating data-quality signal. These tests use the same
    weak-effect-suppressed-by-outliers shape as
    test_stage_b_search_finds_significance_with_l1_disabled, but vary whether
    the outlier rows also look like genuinely careless responses.
    """

    def test_l1_gate_blocks_statistically_convenient_but_unflagged_drop(self):
        # Same outliers as the L1-disabled test above: extreme, high-leverage,
        # but each B-item was perturbed by a *different* amount, so the row
        # isn't straight-lined and IRV stays normal -- only Mahalanobis fires.
        # With min_signals=2 (default), that's not enough to authorize a drop,
        # so the search must fail even though it would trivially succeed with
        # the gate off.
        np.random.seed(11)
        n = 100
        F_A = np.random.normal(0, 1, n)
        F_B = 0.30 * F_A + 1.0 * np.random.normal(0, 1, n)
        data = {
            "A1": F_A + np.random.normal(0, 0.3, n), "A2": F_A + np.random.normal(0, 0.3, n), "A3": F_A + np.random.normal(0, 0.3, n),
            "B1": F_B + np.random.normal(0, 0.3, n), "B2": F_B + np.random.normal(0, 0.3, n), "B3": F_B + np.random.normal(0, 0.3, n),
        }
        for i in [2, 5, 9]:
            data["B1"][i] += 14
            data["B2"][i] -= 13
            data["B3"][i] += 15
        df = pd.DataFrame(data)
        cd = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}
        sm = {"B": ["A"]}

        result = optimize_unified(df, cd, sm, max_drop_ratio=0.10, boot_iterations=150)
        assert result["data_quality"]["flagged_count"] == 0
        entry = result["stage_b"][0]
        assert entry["baseline"]["significant"] is False
        assert entry["status"] == "failed"
        assert entry["max_drop"] == 0
        assert len(result["construct_review_suggestions"]) == 1

    def test_l1_gate_allows_drop_when_rows_are_genuinely_flagged(self):
        # Same weak underlying effect, but this time the disruptive rows are
        # straight-lined (constant across all items in the row) as well as
        # high-leverage -- a realistic careless-response pattern that trips
        # both the Mahalanobis and long-string signals. The search should
        # succeed, and it should only ever have dropped flagged respondents.
        np.random.seed(11)
        n = 100
        F_A = np.random.normal(0, 1, n)
        F_B = 0.30 * F_A + 1.0 * np.random.normal(0, 1, n)
        data = {
            "A1": F_A + np.random.normal(0, 0.3, n), "A2": F_A + np.random.normal(0, 0.3, n), "A3": F_A + np.random.normal(0, 0.3, n),
            "B1": F_B + np.random.normal(0, 0.3, n), "B2": F_B + np.random.normal(0, 0.3, n), "B3": F_B + np.random.normal(0, 0.3, n),
        }
        df = pd.DataFrame(data)
        for i, (a_val, b_val) in zip([2, 5, 9], [(3.0, -8.0), (-3.0, 8.0), (3.0, -9.0)]):
            for col in ["A1", "A2", "A3"]:
                df.loc[i, col] = a_val
            for col in ["B1", "B2", "B3"]:
                df.loc[i, col] = b_val
        cd = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}
        sm = {"B": ["A"]}

        result = optimize_unified(df, cd, sm, max_drop_ratio=0.10, boot_iterations=150)
        flagged = set(result["data_quality"]["flagged_indices"])
        assert {2, 5, 9}.issubset(flagged)
        entry = result["stage_b"][0]
        assert entry["baseline"]["significant"] is False
        assert entry["status"] == "success"
        assert entry["final_p"] < 0.05
        assert set(entry["dropped_indices"]).issubset(flagged)


class TestCompositeScore:
    def test_simple_average(self, synthetic_df, construct_dict):
        result = calc_composite_score(synthetic_df, construct_dict, weighting="simple")
        for key in ["TR", "PE", "EE"]:
            assert key in result
            assert result[key]["method"] == "simple-average"
            assert result[key]["items_used"] == len(construct_dict[key])

    def test_loading_weighted_shape(self, synthetic_df, construct_dict):
        result = calc_composite_score(synthetic_df, construct_dict, weighting="loading")
        for key, val in result.items():
            assert "score" in val
            assert "method" in val
            assert val["method"] == "loading-weighted"

    def test_loading_weighted_response(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/composite", json={"weighting": "loading"})
        assert r.status_code == 200
        data = r.json()
        assert data.get("TR", {}).get("method") == "loading-weighted"

    def test_pls_weighting_requires_structural_model(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/composite", json={"weighting": "pls"})
        assert r.status_code == 400

    @pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
    def test_pls_weighting_uses_real_seminr_scores(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/composite", json={
            "weighting": "pls",
            "structural_model": structural_model,
            "bootstrap": 30,
        })
        assert r.status_code == 200
        data = r.json()
        for key in ["TR", "PE", "EE"]:
            assert data[key]["method"] == "pls-weighted"
            assert data[key]["scale"] == "standardized"
            # estimate_pls() standardizes internally -- mean should sit near
            # 0, unlike the raw-Likert-scale 'loading'/'simple' scores.
            assert abs(data[key]["score"]) < 0.5


class TestL2Gate:
    """
    ARCHITECTURE.md L2: structural-model endpoints must refuse to run
    against a measurement model that hasn't passed AVE >= 0.5, unless a
    human explicitly overrides with a logged reason.
    """

    def _bad_and_good_df(self):
        np.random.seed(0)
        n = 100
        F = np.random.normal(0, 1, n)
        data = {
            "G1": F + np.random.normal(0, 0.3, n),
            "G2": F + np.random.normal(0, 0.3, n),
            "G3": F + np.random.normal(0, 0.3, n),
            "N1": np.random.normal(0, 1, n),  # independent noise -- can never reach AVE >= 0.5
            "N2": np.random.normal(0, 1, n),
            "N3": np.random.normal(0, 1, n),
        }
        return pd.DataFrame(data)

    def test_analyze_structural_blocked_when_l2_fails(self):
        df = self._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        r = client.post("/analyze/structural", json={
            "structural_model": {"G": ["N"]},
            "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
        })
        assert r.status_code == 403
        assert "N" in r.json()["detail"]

    def test_analyze_structural_passes_with_clean_construct_dict(self):
        df = self._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        r = client.post("/analyze/structural", json={
            "structural_model": {"G": []},
            "construct_dict": {"G": ["G1", "G2", "G3"]},
        })
        assert r.status_code == 200

    def test_l2_gate_ignores_single_item_pseudo_constructs(self, synthetic_df, construct_dict, structural_model):
        # Single-item entries (e.g. auto-detected demographic columns like
        # "Gender": ["Gender"]) are not latent PLS-SEM constructs and were
        # never meant to be held to an AVE/reliability standard. The gate
        # must not block real analysis just because a control-variable
        # column got swept into construct_dict as a 1-item group.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        mixed_construct_dict = {**construct_dict, "Gender": ["TR1"]}  # any single existing column works as the stand-in
        r = client.post("/analyze/structural", json={
            "structural_model": {"PE": ["TR"]},
            "construct_dict": mixed_construct_dict,
        })
        assert r.status_code == 200

    def test_override_without_reason_rejected(self):
        df = self._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        r = client.post("/analyze/structural", json={
            "structural_model": {"G": ["N"]},
            "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
            "override_l2_gate": True,
        })
        assert r.status_code == 400

    def test_override_with_reason_succeeds_and_is_audited(self):
        df = self._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        r = client.post("/analyze/structural", json={
            "structural_model": {"G": ["N"]},
            "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
            "override_l2_gate": True,
            "override_reason": "control variables, not expected to be a valid latent construct",
        })
        assert r.status_code == 200

        history = client.get("/audit/history").json()["entries"]
        override_entry = next(e for e in history if e["action"] == "analyze_structural_l2_override")
        assert override_entry["is_exploratory"] is True
        assert "N" in override_entry["request_params"]["blocked_constructs"]

    def test_optimize_path_also_gated(self):
        df = self._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        r = client.post("/optimize/path", json={
            "target_indep": "N", "target_dep": "G",
            "structural_model": {"G": ["N"]},
            "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
            "boot_iterations": 50,
        })
        assert r.status_code == 403


# ─────────────────────────────────────────────
# API Endpoint Tests
# ─────────────────────────────────────────────

class TestAPIEndpoints:
    def test_health_endpoint(self):
        client = _make_client()
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_upload_requires_file(self):
        client = _make_client()
        r = client.post("/upload")
        assert r.status_code == 422

    def test_analyze_measurement_no_data(self):
        client = _make_client()
        r = client.post("/analyze/measurement", json={})
        assert r.status_code == 400

    def test_analyze_measurement_with_data(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/measurement", json={})
        assert r.status_code == 200
        data = r.json()
        assert "reliability" in data
        assert "convergent_validity" in data
        assert "cross_loadings" in data
        assert "summary" in data

    def test_analyze_structural_with_data(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/structural", json={
            "structural_model": {"PE": ["TR"]}
        })
        assert r.status_code == 200
        data = r.json()
        assert "bootstrapping" in data
        assert "vif" in data
        assert "r_squared" in data
        assert len(data["bootstrapping"]) >= 1

    def test_optimize_measurement_endpoint(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/optimize/measurement", json={})
        assert r.status_code == 200
        data = r.json()
        assert "log" in data
        assert "optimized_construct_dict" in data

    def test_optimize_path_endpoint(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/optimize/path", json={
            "target_indep": "TR",
            "target_dep": "PE",
            "structural_model": {"PE": ["TR"]},
            "boot_iterations": 100,
        })
        assert r.status_code == 200
        data = r.json()
        assert "status" in data
        assert data["status"] in ("success", "failed")

    def test_optimize_full_search_endpoint(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/optimize/full-search", json={
            "structural_model": structural_model,
            "boot_iterations": 100,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert data["status"] == "completed"
        assert data["stage_a"]["passed"] is True
        assert len(data["stage_b"]) == 3  # TR->PE, TR->EE, PE->EE

    def test_optimize_full_search_requires_structural_model(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/optimize/full-search", json={"structural_model": {}})
        assert r.status_code == 400

    def test_optimize_full_search_requires_data(self):
        client = _make_client()
        r = client.post("/optimize/full-search", json={"structural_model": {"PE": ["TR"]}})
        assert r.status_code == 400

    def test_optimize_full_search_carries_data_quality_by_default(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/optimize/full-search", json={
            "structural_model": structural_model,
            "boot_iterations": 100,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["data_quality"] is not None
        assert "flagged_indices" in data["data_quality"]

    def test_analyze_data_quality_endpoint(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/data-quality", json={})
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert data["total_respondents"] == len(synthetic_df)
        assert set(data["signals_used"]) == {"mahalanobis", "low_irv", "long_string"}
        assert len(data["respondents"]) == len(synthetic_df)

    def test_analyze_data_quality_requires_data(self):
        client = _make_client()
        r = client.post("/analyze/data-quality", json={"construct_dict": {"TR": ["TR1", "TR2"]}})
        assert r.status_code == 400

    def test_session_info(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.get("/session/info")
        assert r.status_code == 200
        data = r.json()
        assert data["has_data"] is True
        assert data["rows"] == len(synthetic_df)

    def test_full_pipeline(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/full", json={
            "structural_model": {
                "PE": ["TR"],
                "EE": ["TR", "PE"],
            }
        })
        assert r.status_code == 200
        data = r.json()
        assert "measurement" in data
        assert "structural" in data
        assert len(data["structural"]["bootstrapping"]) == 3


class TestMultiUserIsolation:
    def test_default_session_isolated_by_header(self, synthetic_df, construct_dict):
        user_a = _make_client()
        user_a.headers["x-session-id"] = "userA"
        _upload_synthetic(user_a, synthetic_df)

        user_b = _make_client(clear=False)
        user_b.headers["x-session-id"] = "userB"
        _upload_synthetic(user_b, synthetic_df.head(60))

        info_a = user_a.get("/session/info").json()
        info_b = user_b.get("/session/info").json()

        assert info_a["rows"] == 120
        assert info_b["rows"] == 60

    def test_measurement_result_is_user_specific(self, synthetic_df, construct_dict):
        user_a = _make_client()
        user_a.headers["x-session-id"] = "userA2"
        upload_a = _upload_synthetic(user_a, synthetic_df).json()

        user_b = _make_client(clear=False)
        user_b.headers["x-session-id"] = "userB2"
        upload_b = _upload_synthetic(user_b, synthetic_df.head(60)).json()

        r_a = user_a.post("/analyze/measurement", json={}).json()
        r_b = user_b.post("/analyze/measurement", json={}).json()

        counts = {k: len(v) for k, v in upload_a["constructs"].items()}
        for construct, item_count in counts.items():
            assert construct in r_a["reliability"]
            assert "alpha" in r_a["reliability"][construct]
            assert construct in r_b["reliability"]
            assert "alpha" in r_b["reliability"][construct]

    def test_session_reset_is_user_scoped(self, synthetic_df, construct_dict):
        user = _make_client()
        user.headers["x-session-id"] = "userReset"
        _upload_synthetic(user, synthetic_df)
        assert user.get("/session/info").json()["has_data"] is True

        user.post("/session/reset")
        info = user.get("/session/info").json()
        assert info["has_data"] is False
        assert info["rows"] == 0

        user_b = _make_client(clear=False)
        user_b.headers["x-session-id"] = "userResetB"
        _upload_synthetic(user_b, synthetic_df.head(30))
        assert user_b.get("/session/info").json()["rows"] == 30


# ─────────────────────────────────────────────
# R-backed Endpoint Tests
# ─────────────────────────────────────────────

class TestEFAEndpoint:
    @pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
    def test_efa_with_data(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/efa", json={"max_factors": 2})
        assert r.status_code == 200
        data = r.json()
        assert "par_suggest" in data
        assert "efa_factors" in data

    @pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not installed")
    def test_efa_requires_data(self):
        r = _make_client().post("/analyze/efa", json={"max_factors": 2})
        assert r.status_code == 400


# ─────────────────────────────────────────────
# L0 declaration + L5 audit trail (Phase 4)
# ─────────────────────────────────────────────

class TestAuditDbModule:
    """Direct tests against app/db.py, independent of the HTTP layer."""

    def test_create_and_get_declaration(self):
        decl = audit_db.create_declaration(
            "user-a", {"TR": ["TR1", "TR2"]}, {"PE": ["TR"]}, label="H1"
        )
        assert decl["id"] is not None
        assert decl["created_at"]  # timestamp is the confirmatory/exploratory dividing line
        fetched = audit_db.get_declaration(decl["id"])
        assert fetched["measurement_model"] == {"TR": ["TR1", "TR2"]}
        assert fetched["structural_model"] == {"PE": ["TR"]}
        assert fetched["label"] == "H1"

    def test_record_dataset_hashes_content(self):
        df1 = pd.DataFrame({"A": [1, 2, 3]})
        df2 = pd.DataFrame({"A": [1, 2, 3]})  # same content
        df3 = pd.DataFrame({"A": [1, 2, 4]})  # different content
        rec1 = audit_db.record_dataset("user-a", df1, filename="a.csv")
        rec2 = audit_db.record_dataset("user-a", df2, filename="a.csv")
        rec3 = audit_db.record_dataset("user-a", df3, filename="a.csv")
        assert rec1["file_hash"] == rec2["file_hash"]
        assert rec1["file_hash"] != rec3["file_hash"]
        assert rec1["id"] != rec2["id"]  # still two distinct immutable rows

    def test_log_action_and_get_audit_history(self):
        audit_db.log_action("user-a", "upload", result_summary={"rows": 10})
        audit_db.log_action("user-a", "optimize_path", result_summary={"status": "success"}, is_exploratory=True)
        audit_db.log_action("user-b", "upload", result_summary={"rows": 5})  # different user

        history = audit_db.get_audit_history("user-a")
        assert len(history) == 2
        assert history[0]["action"] == "optimize_path"  # most recent first
        assert history[0]["is_exploratory"] is True
        assert history[1]["is_exploratory"] is False

        history_b = audit_db.get_audit_history("user-b")
        assert len(history_b) == 1

    def test_get_audit_entry_full_replay_fidelity(self):
        entry_id = audit_db.log_action(
            "user-a", "optimize_full_search",
            request_params={"structural_model": {"BI": ["TR"]}},
            result_summary={"status": "completed", "stage_b": [1, 2, 3]},
            is_exploratory=True,
        )
        entry = audit_db.get_audit_entry(entry_id)
        assert entry["request_params"] == {"structural_model": {"BI": ["TR"]}}
        assert entry["result_summary"] == {"status": "completed", "stage_b": [1, 2, 3]}

    def test_no_update_or_delete_functions_exist(self):
        # Immutability is enforced by API surface, not just convention --
        # there should be nothing in this module capable of mutating an
        # existing row.
        exported = [name for name in dir(audit_db) if not name.startswith("_")]
        assert not any("update" in name.lower() or "delete" in name.lower() for name in exported)


class TestDeclarationAndAuditEndpoints:
    def test_declare_then_upload_links_dataset_to_declaration(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
            "label": "pilot",
        })
        assert r.status_code == 200
        declaration_id = r.json()["id"]

        _upload_synthetic(client, synthetic_df)
        history = client.get("/audit/history").json()["entries"]
        upload_entry = next(e for e in history if e["action"] == "upload")
        assert upload_entry["declaration_id"] == declaration_id

    def test_get_declaration_not_found(self):
        r = _make_client().get("/declare/999999")
        assert r.status_code == 404

    def test_confirmatory_vs_exploratory_actions_flagged_correctly(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        client.post("/analyze/structural", json={"structural_model": {"PE": ["TR"]}})
        client.post("/optimize/full-search", json={"structural_model": structural_model, "boot_iterations": 100})

        history = client.get("/audit/history").json()["entries"]
        by_action = {e["action"]: e for e in history}
        assert by_action["analyze_structural"]["is_exploratory"] is False
        assert by_action["optimize_full_search"]["is_exploratory"] is True

    def test_all_non_r_analysis_endpoints_are_audited(self, synthetic_df, construct_dict, structural_model):
        # Every analysis-producing endpoint must leave a trace -- this was a
        # real gap found during a full pipeline walkthrough: /analyze/seminr
        # had the L2 gate wired but no audit_db.log_action() call, unlike
        # its sibling /analyze/structural. Covers every endpoint here that
        # doesn't require Rscript (those are covered separately in
        # tests/test_r_endpoints.py).
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        client.post("/analyze/data-quality", json={})
        client.post("/analyze/measurement", json={})
        client.post("/analyze/deleted-alpha", json={"items": construct_dict["TR"]})
        client.post("/optimize/measurement", json={})
        client.post("/analyze/structural", json={"structural_model": {"PE": ["TR"]}})
        client.post("/optimize/full-search", json={"structural_model": structural_model, "boot_iterations": 50})
        client.post("/analyze/composite", json={"weighting": "loading"})
        client.post("/analyze/llm-suggestions", json={"action": "optimize_items"})

        history = client.get("/audit/history").json()["entries"]
        actions_logged = {e["action"] for e in history}
        assert actions_logged == {
            "upload", "analyze_data_quality", "analyze_measurement", "analyze_deleted_alpha",
            "optimize_measurement", "analyze_structural", "optimize_full_search",
            "analyze_composite", "analyze_llm_suggestions",
        }
        # Every entry from this session must share the same dataset -- no
        # action should silently attach to the wrong dataset_id.
        dataset_ids = {e["dataset_id"] for e in history}
        assert len(dataset_ids) == 1

    def test_audit_entry_not_visible_to_other_user(self, synthetic_df, construct_dict):
        client_a = _make_client()
        _upload_synthetic(client_a, synthetic_df)
        entry_id = client_a.get("/audit/history").json()["entries"][0]["id"]

        # A different user (distinct x-session-id) must not be able to read it.
        client_b = _make_client(clear=False)
        r = client_b.get(f"/audit/{entry_id}", headers={"x-session-id": "someone-else"})
        assert r.status_code == 404

    def test_audit_history_requires_no_upload_returns_empty(self):
        client = _make_client()
        r = client.get("/audit/history")
        assert r.status_code == 200
        assert r.json()["entries"] == []

    def test_analyze_full_is_l2_gated_and_audited(self):
        df = TestL2Gate()._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)

        blocked = client.post("/analyze/full", json={
            "structural_model": {"G": ["N"]},
            "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
        })
        assert blocked.status_code == 403

        ok = client.post("/analyze/full", json={
            "structural_model": {"G": []},
            "construct_dict": {"G": ["G1", "G2", "G3"]},
        })
        assert ok.status_code == 200

        history = client.get("/audit/history").json()["entries"]
        assert any(e["action"] == "analyze_full" for e in history)


# ─────────────────────────────────────────────
# Phase 5b: Chat endpoint tests
#
# _call_llm_chat is monkeypatched to a fake that "decides" a fixed sequence
# of tool calls and drives them through the real _execute_chat_tool dispatch
# -- this exercises the real tool executors, session mutation, L2 gate, and
# audit logging without hitting an actual LLM provider.
# ─────────────────────────────────────────────

class TestChatEndpoint:
    def _fake_llm(self, plan):
        async def fake(provider, api_key, model, messages, temperature, max_tokens, base_url, session, request):
            tool_results = []
            for name, args in plan:
                result = main_module._execute_chat_tool(name, args, session, request)
                tool_results.append({"name": name, "args": args, "result": result})
            return "好的，已經處理完成。", tool_results
        return fake

    def test_chat_requires_api_key(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/chat", json={"message": "hi"})
        assert r.status_code == 400

    def test_chat_rejects_empty_message(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([]))
        r = client.post("/chat", json={"message": "  ", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 400

    def test_upload_seeds_chat_history_so_first_message_has_grounding(self, synthetic_df):
        # Real-world bug: the frontend shows an upload acknowledgment bubble
        # that never reached the backend's session["chat_history"], so a
        # user's very first real message (e.g. "開始分析") arrived with an
        # empty history and the LLM had zero grounding that data existed --
        # it would just guess "no data uploaded" without even calling a
        # tool to check. /upload must seed chat_history so this can't happen.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        hist = client.get("/chat/history").json()["history"]
        assert len(hist) == 1
        assert hist[0]["role"] == "user"
        assert "survey.csv" in hist[0]["content"]
        assert "TR" in hist[0]["content"]

    def test_upload_seed_says_code_only_headers_have_no_meaning(self, synthetic_df):
        # Live: with TE1/OE1-style headers the model kept glossing TE as
        # 「技術期望/效能」 despite a system-prompt rule; the seed now states
        # the fact. "構面 - 題目" headers carry real names, so no such note.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        assert "只有代號" in client.get("/chat/history").json()["history"][0]["content"]

        worded = synthetic_df.rename(columns=lambda c: f"{c[:2]} - 題目{c}")
        client = _make_client()
        _upload_synthetic(client, worded)
        assert "只有代號" not in client.get("/chat/history").json()["history"][0]["content"]

    def test_reupload_replaces_chat_history_not_appends(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        _upload_synthetic(client, synthetic_df)
        hist = client.get("/chat/history").json()["history"]
        assert len(hist) == 1, "a second upload must reset chat_history, not accumulate duplicate seed turns"

    def test_set_declaration_merges_not_overwrites(self, synthetic_df, monkeypatch):
        # /upload already auto-detects and prefills construct_dict from
        # column names -- set_declaration must add to that, not replace it,
        # same "merge not overwrite" rule as parse_line_dict on the frontend.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        baseline = set(client.get("/session/info").json()["constructs"])

        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": {"CUSTOM_A": ["TR1", "TR2"]}}),
        ]))
        r1 = client.post("/chat", json={"message": "額外加一個構面", "provider": "openai", "api_key": "fake"})
        assert r1.status_code == 200
        cd1 = r1.json()["construct_dict"]
        assert cd1["CUSTOM_A"] == ["TR1", "TR2"]
        assert baseline <= set(cd1)

        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": {"CUSTOM_B": ["PE1", "PE2"]}}),
        ]))
        r2 = client.post("/chat", json={"message": "再加一個構面", "provider": "openai", "api_key": "fake"})
        cd2 = r2.json()["construct_dict"]
        assert cd2["CUSTOM_A"] == ["TR1", "TR2"], "first custom construct must survive the second update"
        assert cd2["CUSTOM_B"] == ["PE1", "PE2"]

    def test_set_declaration_rejects_unknown_columns(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        baseline = set(client.get("/session/info").json()["constructs"])

        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": {"BAD": ["NOPE1", "NOPE2"]}}),
        ]))
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        assert r.json()["tool_calls"][0]["result"].get("error")
        assert set(r.json()["construct_dict"].keys()) == baseline, "rejected update must not mutate session state"

    def test_set_declaration_hints_when_construct_names_used_as_items(self, synthetic_df, monkeypatch):
        # Real-world bug: user says "ATT 由 TRU, PE, EE 組成" (ATT is composed
        # of TRU/PE/EE) meaning a structural relationship (TRU/PE/EE predict
        # ATT), but a model can misread it as a measurement statement and
        # put the *construct names* into construct_dict instead of
        # structural_model. The tool result must steer the model back to
        # the right field so it can self-correct on the next turn.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)  # auto-detects TR, PE, EE constructs
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": {"ATT": ["TR", "PE"]}}),
        ]))
        r = client.post("/chat", json={"message": "ATT 由 TR, PE 組成", "provider": "openai", "api_key": "fake"})
        error = r.json()["tool_calls"][0]["result"]["error"]
        assert "structural_model" in error
        assert "TR" in error and "PE" in error

    def test_set_declaration_splits_items_joined_into_one_string(self, synthetic_df, monkeypatch):
        # Seen live on Gemini: {"SI": ["SI1, SI2, SI3"]} -- three real
        # columns packed into one string. That failed the whole declaration
        # as "column not found", and the model then told the user it had
        # set the declaration anyway. Split it when every piece is a real
        # column; a genuinely wrong name must still be reported as missing.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": {"TR": ["TR1, TR2、TR3"], "PE": ["PE1", "PE2"]}}),
            ("set_declaration", {"construct_dict": {"TR": ["TR1, NOPE"]}}),
        ]))
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        first, second = (tc["result"] for tc in r.json()["tool_calls"])
        assert first["success"] is True
        assert first["construct_dict"]["TR"][:3] == ["TR1", "TR2", "TR3"]
        assert "TR1, NOPE" in second["error"]

    def test_set_declaration_creates_declaration_once_theory_is_complete(self, synthetic_df, monkeypatch):
        # A CSV upload has no structural_model sheet, so no declaration gets
        # auto-created at upload time. When the paths then arrive through
        # chat, the first complete theory must become the L0 declaration --
        # otherwise there's no confirmatory timestamp and reference-document
        # upload (keyed on declaration_id) is refused.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        assert client.post(
            "/reference-documents", files={"file": ("lit.txt", b"trust scale", "text/plain")},
        ).status_code == 400

        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"expected_outcome": "TR 正向影響 PE"}),  # no paths yet -> nothing declared
            ("set_declaration", {"structural_model": {"PE": ["TR"]}}),
            ("set_declaration", {"structural_model": {"EE": ["TR"]}}),   # already declared -> not re-declared
        ]))
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        first, second, third = (tc["result"] for tc in r.json()["tool_calls"])
        assert "declaration_id" not in first
        declaration_id = second["declaration_id"]
        assert "declaration_id" not in third
        assert r.json()["declaration_id"] == declaration_id

        declaration = client.get(f"/declare/{declaration_id}").json()
        assert declaration["structural_model"] == {"PE": ["TR"]}
        assert declaration["expected_outcome"] == "TR 正向影響 PE"

        assert client.post(
            "/reference-documents", files={"file": ("lit.txt", b"trust scale", "text/plain")},
        ).status_code == 200

    def test_set_declaration_keeps_existing_declaration(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        manual = client.post("/declare", json={
            "measurement_model": {"TR": ["TR1", "TR2"]}, "structural_model": {"PE": ["TR"]},
        }).json()
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"structural_model": {"EE": ["TR"]}}),
        ]))
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        assert "declaration_id" not in r.json()["tool_calls"][0]["result"]
        assert r.json()["declaration_id"] == manual["id"]

    def test_set_declaration_rejects_unknown_structural_names_without_applying_anything(self, synthetic_df, monkeypatch):
        # Live: asked to make one construct formative, the model renamed TR to
        # "信賴與信任" and invented a "結構路徑" construct in structural_model.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        before = copy.deepcopy(session.get("construct_dict"))
        result = main_module._tool_exec_set_declaration(session, None, {
            "formative_constructs": ["PE"],
            "structural_model": {"PE": ["信賴與信任", "結構路徑"]},
        })
        assert "信賴與信任" in result["error"] and "結構路徑" in result["error"]
        assert session.get("formative_constructs") is None, "a rejected call must not half-apply"
        assert session.get("construct_dict") == before

    def test_set_declaration_rejects_formative_that_is_not_a_construct(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        result = main_module._tool_exec_set_declaration(session, None, {"formative_constructs": ["NOPE"]})
        assert "NOPE" in result["error"]

    def test_set_declaration_restores_missing_construct_prefix(self, synthetic_df):
        # "構面 - 題目" headers: the model sometimes sends only the wording.
        df = synthetic_df.rename(columns={"TR1": "TR - 我信任它", "TR2": "TR - 它很可靠"})
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        result = main_module._tool_exec_set_declaration(session, None, {"construct_dict": {"TR": ["我信任它", "它很可靠"]}})
        assert result.get("success"), result
        assert {"TR - 我信任它", "TR - 它很可靠"} <= set(result["construct_dict"]["TR"])

    def test_fast_engine_expands_higher_order_back_to_dimensions(self):
        # Live: after TOE replaced its dimensions in the declared model, the
        # Python engine silently dropped the TOE path.
        session = {
            "chat_structural_model": {"ATT": ["TR", "TOE"], "BI": ["ATT"]},
            "higher_order_constructs": {"TOE": {"dimensions": ["TE", "OE", "EC"], "formative": True}},
        }
        sm, note = main_module._fast_structural_model(session)
        assert sm == {"ATT": ["TR", "TE", "OE", "EC"], "BI": ["ATT"]}
        assert "TOE" in note
        assert main_module._fast_structural_model({"chat_structural_model": {"BI": ["ATT"]}}) == ({"BI": ["ATT"]}, None)

    def test_repeated_identical_tool_call_is_not_re_executed(self, synthetic_df, monkeypatch):
        # If the model blindly retries the exact same failing tool call
        # instead of correcting course, the dedupe guard in _call_llm_chat
        # must short-circuit the repeat rather than actually re-running
        # _execute_chat_tool (which for run_full_pipeline would also be
        # wasteful, not just pointless).
        import openai as openai_module

        client = _make_client()
        _upload_synthetic(client, synthetic_df)

        call_log = []
        original_exec = main_module._execute_chat_tool

        def spy_exec(name, args, session, request):
            call_log.append((name, args))
            return original_exec(name, args, session, request)

        monkeypatch.setattr(main_module, "_execute_chat_tool", spy_exec)

        bad_args = {"construct_dict": {"BAD": ["NOPE"]}}

        class _ToolCall:
            def __init__(self, call_id, name, arguments):
                self.id = call_id
                self.function = type("F", (), {"name": name, "arguments": arguments})()

        class _Completions:
            def __init__(self):
                self._queue = [
                    [("set_declaration", bad_args)],
                    [("set_declaration", bad_args)],  # blind retry, identical args
                    None,  # final turn: no more tool calls, just reply
                ]

            async def create(self, **kwargs):
                spec = self._queue.pop(0)
                if spec is None:
                    message = type("M", (), {"content": "先停在這裡。", "tool_calls": None})()
                else:
                    tool_calls = [_ToolCall(f"call_{i}", name, json.dumps(args)) for i, (name, args) in enumerate(spec)]
                    message = type("M", (), {"content": None, "tool_calls": tool_calls})()
                choice = type("Choice", (), {"message": message})()
                return type("Completion", (), {"choices": [choice]})()

        class FakeAsyncOpenAI:
            def __init__(self, *a, **kw):
                self.chat = type("Chat", (), {"completions": _Completions()})()

        monkeypatch.setattr(openai_module, "AsyncOpenAI", FakeAsyncOpenAI)

        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200

        matching_calls = [c for c in call_log if c[0] == "set_declaration"]
        assert len(matching_calls) == 1, "the second identical call must not reach _execute_chat_tool"

        second_result = r.json()["tool_calls"][1]["result"]
        assert second_result["error"].startswith("你剛剛已經用完全相同的參數")

    @staticmethod
    def _fake_openai_by_model(monkeypatch, behavior):
        """Install a fake AsyncOpenAI whose create() looks up behavior[model]:
        an int raises a provider error with that status_code, "tool" returns
        one set_declaration tool call, anything else is the final reply text.
        Returns the list of models create() was called with, in order."""
        import openai as openai_module

        calls = []

        class _ProviderError(Exception):
            def __init__(self, status_code):
                super().__init__(f"status {status_code}")
                self.status_code = status_code

        class _Completions:
            async def create(self, **kwargs):
                model = kwargs["model"]
                calls.append(model)
                spec = behavior[model]
                if isinstance(spec, int):
                    raise _ProviderError(spec)
                if spec == "tool" and calls.count(model) == 1:
                    tc = type("TC", (), {"id": "c0", "function": type("F", (), {
                        "name": "set_declaration", "arguments": json.dumps({"structural_model": {"C2": ["C1"]}}),
                    })()})()
                    message = type("M", (), {"content": None, "tool_calls": [tc]})()
                else:
                    message = type("M", (), {"content": f"reply from {model}", "tool_calls": None})()
                return type("Completion", (), {"choices": [type("Choice", (), {"message": message})()]})()

        class FakeAsyncOpenAI:
            def __init__(self, *a, **kw):
                self.chat = type("Chat", (), {"completions": _Completions()})()

        monkeypatch.setattr(openai_module, "AsyncOpenAI", FakeAsyncOpenAI)
        return calls

    def test_overloaded_model_falls_back_and_stays_on_fallback(self, synthetic_df, monkeypatch):
        # Gemini's free tier regularly 503s ("model is currently experiencing
        # high demand") or 429s per model. The next model in
        # LLM_FALLBACK_MODELS should answer instead, and later iterations of
        # the same tool-calling turn should go straight to it rather than
        # re-hitting the overloaded primary every time.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "busy, backup")
        calls = self._fake_openai_by_model(monkeypatch, {"primary": 503, "busy": 429, "backup": "tool"})

        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake", "model": "primary"})
        assert r.status_code == 200
        assert r.json()["reply"] == "reply from backup"
        assert calls == ["primary", "busy", "backup", "backup"]

    def test_reply_cut_off_at_token_cap_is_flagged(self, synthetic_df, monkeypatch):
        # Seen live: a long Chinese reply stopped mid-sentence at max_tokens
        # and was shown as if complete. finish_reason == "length" must add a
        # visible note instead.
        import openai as openai_module

        class _Completions:
            async def create(self, **kwargs):
                message = type("M", (), {"content": "中介效果分析：您是否想確認", "tool_calls": None})()
                choice = type("Choice", (), {"message": message, "finish_reason": "length"})()
                return type("Completion", (), {"choices": [choice]})()

        class FakeAsyncOpenAI:
            def __init__(self, *a, **kw):
                self.chat = type("Chat", (), {"completions": _Completions()})()

        monkeypatch.setattr(openai_module, "AsyncOpenAI", FakeAsyncOpenAI)
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        assert r.json()["reply"] == "中介效果分析：您是否想確認" + main_module.TRUNCATED_REPLY_NOTE

    def test_non_retryable_error_does_not_fall_back(self, synthetic_df, monkeypatch):
        # A 400/401/404 is a request or config problem (bad key, retired
        # model name) that another model won't fix -- surface it instead of
        # silently masking it by answering from a fallback.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setenv("LLM_FALLBACK_MODELS", "backup")
        calls = self._fake_openai_by_model(monkeypatch, {"primary": 404, "backup": "reply"})

        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake", "model": "primary"})
        assert r.status_code == 500
        assert calls == ["primary"]

    def test_trim_tool_result_for_llm_strips_respondent_list(self):
        # A 185-respondent dataset's per-row L1 breakdown alone measured
        # ~9000 tokens serialized -- large enough to trip a provider's
        # per-minute request-size limit on a single follow-up call within
        # one tool-calling turn. The LLM only ever narrates the aggregate
        # counts, so this must be summarized before re-entering the LLM
        # conversation, without touching what callers outside the LLM loop
        # (audit log, API response) receive. The key itself is kept (so
        # code checking `"respondents" in dq` doesn't need to change) --
        # only the bulky value is replaced with a short string summary.
        result = {
            "data_quality": {
                "signals_used": ["mahalanobis"], "total_respondents": 3, "flagged_count": 0,
                "flagged_indices": [], "respondents": [{"index": i, "signals_triggered": []} for i in range(3)],
            },
            "measurement": {"summary": {"latent_constructs": 1}},
        }
        trimmed = main_module._trim_tool_result_for_llm("run_full_pipeline", result)
        assert isinstance(trimmed["data_quality"]["respondents"], str)
        assert "3" in trimmed["data_quality"]["respondents"]
        assert trimmed["data_quality"]["total_respondents"] == 3
        assert trimmed["measurement"] == result["measurement"]
        assert isinstance(result["data_quality"]["respondents"], list), "the original dict passed in must not be mutated"

    def test_trim_tool_result_for_llm_strips_stage_b_drop_log(self):
        # Same class of problem as data_quality.respondents, but for Stage
        # B: each non-significant path's drop_log has one entry per sample-
        # drop attempt (up to max_drop_ratio * N), which also grows with
        # dataset size and isn't something the LLM needs row-by-row.
        result = {
            "stage_b": [
                {"path": "TR -> PE", "status": "success", "final_p": 0.03, "drop_log": [{"drop_count": i} for i in range(5)]},
                {"path": "TR -> EE", "status": "already_significant"},
            ],
        }
        trimmed = main_module._trim_tool_result_for_llm("rerun_optimization", result)
        assert isinstance(trimmed["stage_b"][0]["drop_log"], str)
        assert "5" in trimmed["stage_b"][0]["drop_log"]
        assert trimmed["stage_b"][0]["final_p"] == 0.03
        assert "drop_log" not in trimmed["stage_b"][1]
        assert isinstance(result["stage_b"][0]["drop_log"], list), "the original dict passed in must not be mutated"

    def test_run_full_pipeline_via_chat(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": construct_dict, "structural_model": structural_model}),
            ("run_full_pipeline", {}),
        ]))
        r = client.post("/chat", json={"message": "幫我分析", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        pipeline_result = r.json()["tool_calls"][1]["result"]
        assert pipeline_result["measurement"]["summary"]["latent_constructs"] == 3
        assert "bootstrapping" in pipeline_result["structural"]

        history = client.get("/audit/history").json()["entries"]
        actions = {e["action"] for e in history}
        assert {"chat_run_full_pipeline", "chat_message"} <= actions

    def test_run_full_pipeline_blocked_by_l2_gate(self, monkeypatch):
        df = TestL2Gate()._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {
                "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
                "structural_model": {"G": ["N"]},
            }),
            ("run_full_pipeline", {}),
        ]))
        r = client.post("/chat", json={"message": "跑分析", "provider": "openai", "api_key": "fake"})
        result = r.json()["tool_calls"][1]["result"]
        assert result["structural"]["blocked_by_l2_gate"] is True
        assert "N" in result["structural"]["blocked_constructs"]

    def test_run_full_pipeline_without_upload_errors(self, monkeypatch):
        client = _make_client()
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("run_full_pipeline", {}),
        ]))
        r = client.post("/chat", json={"message": "跑分析", "provider": "openai", "api_key": "fake"})
        assert r.json()["tool_calls"][0]["result"].get("error")

    def test_rerun_optimization_is_refused_in_the_chat_assistant(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        # 研究誠信分級: Stage B removes respondents until a path is significant -- 🚫.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([
            ("set_declaration", {"construct_dict": construct_dict, "structural_model": structural_model}),
            ("rerun_optimization", {"max_drop_ratio": 0.15, "boot_iterations": 50}),
        ]))
        r = client.post("/chat", json={"message": "把刪除比例放寬到15%重跑", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        rerun_result = r.json()["tool_calls"][1]["result"]
        assert rerun_result["blocked"] and "p-hacking" in rerun_result["message"]
        history = client.get("/audit/history").json()["entries"]
        assert any(e["action"] == "chat_integrity_blocked" for e in history)
        assert not any(e["action"] == "optimize_full_search" for e in history)

    def test_rerun_optimization_clamps_out_of_range_params(self, synthetic_df, construct_dict, structural_model):
        # The staged page still has the search; an out-of-spec value from the
        # model is clamped to the same bounds /optimize/full-search enforces.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        request = type("R", (), {"headers": {}, "state": type("S", (), {})(), "client": None})()
        main_module._tool_exec_set_declaration(session, request, {"construct_dict": construct_dict, "structural_model": structural_model})
        out = main_module._tool_exec_rerun_optimization(session, request, {"max_drop_ratio": 0.99, "boot_iterations": 50})
        assert "stage_a" in out and any("沒有重新估計" in n for n in out["summary"]["notes"])
        entry = next(e for e in audit_db.get_audit_history(main_module._resolve_user_id(request), limit=50)
                     if e["action"] == "optimize_full_search")
        assert entry["request_params"]["max_drop_ratio"] <= 0.30 and entry["is_exploratory"]

    def test_chat_history_persists_and_reset_clears_it(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", self._fake_llm([]))
        client.post("/chat", json={"message": "第一句", "provider": "openai", "api_key": "fake"})
        client.post("/chat", json={"message": "第二句", "provider": "openai", "api_key": "fake"})
        hist = client.get("/chat/history").json()["history"]
        # First entry is the seed turn /upload injects (see test_upload_seeds_chat_history_*);
        # the two real user turns follow it.
        user_turns = [m["content"] for m in hist if m["role"] == "user"]
        assert user_turns[1:] == ["第一句", "第二句"]

        client.post("/chat/reset")
        assert client.get("/chat/history").json()["history"] == []

    def test_chat_failure_does_not_leave_dangling_user_turn(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)

        async def boom(**kwargs):
            raise RuntimeError("provider unreachable")

        before = client.get("/chat/history").json()["history"]

        monkeypatch.setattr(main_module, "_call_llm_chat", boom)
        r = client.post("/chat", json={"message": "hi", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 500
        assert client.get("/chat/history").json()["history"] == before


# ─────────────────────────────────────────────
# Model diagram (construct/structural path visualization)
# ─────────────────────────────────────────────

class TestModelDiagramGeneration:
    def test_includes_construct_and_item_nodes(self, construct_dict):
        dot = build_model_diagram_dot(construct_dict)
        for construct, items in construct_dict.items():
            assert construct in dot
            for item in items:
                assert item in dot

    def test_worded_items_shown_as_count_not_full_text(self):
        # A real questionnaire with "構面 - 題目" headers rendered 4360px wide
        # when every full sentence was listed inside its construct node.
        worded = {"信任": ["信任 - 我相信這個系統是可以信賴的。", "信任 - 這個系統不會誤導我。"]}
        dot = build_model_diagram_dot(worded)
        assert "2 題" in dot
        assert "可以信賴" not in dot

    def test_excludes_single_item_pseudo_constructs(self, construct_dict):
        mixed = {**construct_dict, "Gender": ["Gender"]}
        dot = build_model_diagram_dot(mixed)
        # "Gender" the construct node shouldn't appear, but be careful: it
        # could still appear as an *item* label under a real construct in
        # principle, so check for the node declaration pattern instead.
        assert 'label=Gender' not in dot.replace('"', '')

    def test_no_structural_edges_without_structural_model(self, construct_dict):
        dot = build_model_diagram_dot(construct_dict)
        assert "#1a56db" not in dot  # the color used only for structural edges

    def test_structural_edges_present_when_declared(self, construct_dict, structural_model):
        dot = build_model_diagram_dot(construct_dict, structural_model)
        assert "#1a56db" in dot
        for dep, indeps in structural_model.items():
            for indep in indeps:
                assert f"{indep} -> {dep}" in dot.replace('"', '')

    def test_structural_edge_ignores_unknown_construct(self, construct_dict):
        dot = build_model_diagram_dot(construct_dict, {"PE": ["TR", "NOT_A_REAL_CONSTRUCT"]})
        assert "NOT_A_REAL_CONSTRUCT" not in dot

    def test_render_png_produces_real_png_bytes(self, construct_dict, structural_model):
        dot = build_model_diagram_dot(construct_dict, structural_model)
        png = render_diagram_png(dot)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"


class TestDiagramEndpoint:
    def test_requires_construct_data(self):
        client = _make_client()
        r = client.post("/diagram", json={})
        assert r.status_code == 400

    def test_uses_session_construct_dict_after_upload(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/diagram", json={})
        assert r.status_code == 200
        body = r.json()
        assert body["has_structural"] is False
        assert "TR" in body["dot"]

    def test_explicit_body_overrides_session(self, synthetic_df, construct_dict, structural_model):
        # structural_model fixture is {"PE": ["TR"], "EE": ["TR", "PE"]}
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/diagram", json={"construct_dict": construct_dict, "structural_model": structural_model})
        assert r.status_code == 200
        body = r.json()
        assert body["has_structural"] is True
        dot = body["dot"].replace('"', '')
        assert "TR -> PE" in dot
        assert "TR -> EE" in dot
        assert "PE -> EE" in dot

    def test_image_endpoint_returns_png(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/diagram/image", json={"construct_dict": construct_dict})
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


# ─────────────────────────────────────────────
# Structural model read from an .xlsx "structural_model" sheet
#
# Structural paths are a researcher's theoretical hypothesis, not
# something derivable from response data -- this is the one exception,
# and it only works because the researcher explicitly wrote a second
# sheet into the same workbook, not because anything was inferred from
# respondents' answers.
# ─────────────────────────────────────────────

class TestStructuralModelSheet:
    def _build_xlsx(self, data_df, structural_rows=None, sheet_name="structural_model"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
            with pd.ExcelWriter(tmp.name, engine="openpyxl") as writer:
                data_df.to_excel(writer, index=False, sheet_name="Sheet1")
                if structural_rows is not None:
                    pd.DataFrame(structural_rows).to_excel(writer, index=False, sheet_name=sheet_name)
            return tmp.name

    def test_csv_has_no_structural_model(self, synthetic_df):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            synthetic_df.to_csv(tmp.name, index=False)
            _, _, structural_model, _, _ = load_data(tmp.name)
        assert structural_model is None

    def test_xlsx_without_second_sheet_has_no_structural_model(self, synthetic_df):
        path = self._build_xlsx(synthetic_df, structural_rows=None)
        _, _, structural_model, _, _ = load_data(path)
        assert structural_model is None

    def test_parses_structural_model_sheet_and_merges_repeated_dependents(self, synthetic_df):
        rows = [
            {"dependent": "PE", "independent": "TR"},
            {"dependent": "EE", "independent": "TR"},
            {"dependent": "EE", "independent": "PE"},
        ]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        _, _, structural_model, _, _ = load_data(path)
        assert structural_model == {"PE": ["TR"], "EE": ["TR", "PE"]}

    def test_sheet_name_and_column_names_are_case_insensitive(self, synthetic_df):
        rows = [{"Dependent": "PE", "Independent": "TR"}]
        path = self._build_xlsx(synthetic_df, structural_rows=rows, sheet_name="Structural_Model")
        _, _, structural_model, _, _ = load_data(path)
        assert structural_model == {"PE": ["TR"]}

    def test_ignores_blank_rows_in_structural_sheet(self, synthetic_df):
        rows = [
            {"dependent": "PE", "independent": "TR"},
            {"dependent": None, "independent": None},
        ]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        _, _, structural_model, _, _ = load_data(path)
        assert structural_model == {"PE": ["TR"]}

    def test_missing_expected_columns_returns_none_not_error(self, synthetic_df):
        rows = [{"from": "TR", "to": "PE"}]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        _, _, structural_model, _, _ = load_data(path)
        assert structural_model is None

    def test_upload_endpoint_returns_and_seeds_structural_model(self, synthetic_df):
        rows = [
            {"dependent": "PE", "independent": "TR"},
            {"dependent": "EE", "independent": "TR"},
            {"dependent": "EE", "independent": "PE"},
        ]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        client = _make_client()
        with open(path, "rb") as f:
            r = client.post(
                "/upload",
                files={"file": ("survey.xlsx", f.read(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            )
        assert r.status_code == 200
        body = r.json()
        assert body["structural_model"] == {"PE": ["TR"], "EE": ["TR", "PE"]}
        assert "結構路徑" in body["message"]

        # /diagram with no explicit structural_model in the body must fall
        # back to what /upload already stored in the session.
        diagram = client.post("/diagram", json={})
        assert diagram.status_code == 200
        assert diagram.json()["has_structural"] is True

        hist = client.get("/chat/history").json()["history"]
        assert "結構路徑宣告" in hist[0]["content"]

    def test_upload_with_structural_sheet_auto_declares(self, synthetic_df):
        # A complete theory (constructs + structural paths) arriving in one
        # upload with nothing declared yet this session IS the confirmatory
        # baseline -- no need to make the researcher retype what they
        # already wrote into the file.
        rows = [{"dependent": "PE", "independent": "TR"}]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        client = _make_client()
        with open(path, "rb") as f:
            r = client.post(
                "/upload",
                files={"file": ("survey.xlsx", f.read(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            )
        body = r.json()
        assert body["auto_declared"] is True
        assert body["declaration_id"] is not None
        assert "自動建立宣告" in body["message"]

        declaration = client.get(f"/declare/{body['declaration_id']}").json()
        assert declaration["structural_model"] == {"PE": ["TR"]}

        # It must also be a real, audited declaration -- not just a
        # cosmetic response field -- so a later dataset/audit entry can
        # trace back to it the same way a manual declaration would.
        history = client.get("/audit/history").json()["entries"]
        upload_entry = next(e for e in history if e["action"] == "upload")
        assert upload_entry["declaration_id"] == body["declaration_id"]

    def test_upload_does_not_overwrite_existing_manual_declaration(self, synthetic_df):
        rows = [{"dependent": "PE", "independent": "TR"}]
        path = self._build_xlsx(synthetic_df, structural_rows=rows)
        client = _make_client()

        manual = client.post("/declare", json={
            "measurement_model": {"TR": ["TR1", "TR2"]},
            "structural_model": {"EE": ["TR"]},
        })
        manual_id = manual.json()["id"]

        with open(path, "rb") as f:
            r = client.post(
                "/upload",
                files={"file": ("survey.xlsx", f.read(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
            )
        body = r.json()
        assert body["auto_declared"] is False
        assert body["declaration_id"] == manual_id

    def test_csv_upload_without_structural_sheet_does_not_auto_declare(self, synthetic_df):
        client = _make_client()
        r = _upload_synthetic(client, synthetic_df)
        body = r.json()
        assert body["structural_model"] is None
        assert body["auto_declared"] is False
        assert body["declaration_id"] is None


# ─────────────────────────────────────────────
# Phase: reference documents + expected_outcome
# ─────────────────────────────────────────────

class TestExpectedOutcome:
    def test_declare_stores_and_returns_expected_outcome(self, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
            "expected_outcome": "預期 TR 對 PE 有正向顯著影響",
        })
        assert r.status_code == 200
        assert r.json()["expected_outcome"] == "預期 TR 對 PE 有正向顯著影響"

    def test_declare_without_expected_outcome_defaults_to_none(self, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
        })
        assert r.json()["expected_outcome"] is None

    def test_migration_adds_column_to_a_pre_existing_db_without_it(self, tmp_path, monkeypatch):
        # Simulates the real data/audit.db, created before expected_outcome
        # existed: CREATE TABLE IF NOT EXISTS alone would never add the
        # column to it. init_db()'s ALTER TABLE migration must.
        import sqlite3
        db_path = str(tmp_path / "legacy.db")
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE declarations (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, label TEXT, measurement_model TEXT NOT NULL, "
            "structural_model TEXT NOT NULL, notes TEXT)"
        )
        conn.commit()
        conn.close()

        monkeypatch.setattr(audit_db, "DB_PATH", db_path)
        audit_db.init_db()  # must not raise, and must add the column

        decl = audit_db.create_declaration("u1", {"A": ["A1", "A2"]}, {}, expected_outcome="test")
        fetched = audit_db.get_declaration(decl["id"])
        assert fetched["expected_outcome"] == "test"

    def test_set_declaration_chat_tool_stores_expected_outcome(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"expected_outcome": "希望驗證 TR 正向影響 PE"}),
        ]))
        r = client.post("/chat", json={"message": "我預期 TR 會正向影響 PE", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        assert r.json()["tool_calls"][0]["result"]["expected_outcome"] == "希望驗證 TR 正向影響 PE"

    def test_expected_outcome_resurfaces_in_pipeline_results_not_just_at_declare_time(self, synthetic_df, monkeypatch):
        # The LLM only sees expected_outcome again if it's re-embedded in
        # whatever result it's currently looking at -- otherwise it would
        # only ever be visible on the turn it was first declared.
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"expected_outcome": "預期 TR 顯著影響 PE"}),
        ]))
        client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})

        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("run_full_pipeline", {}),
        ]))
        r = client.post("/chat", json={"message": "跑分析", "provider": "openai", "api_key": "fake"})
        result = r.json()["tool_calls"][0]["result"]
        assert result.get("expected_outcome") == "預期 TR 顯著影響 PE"

    def test_expected_outcome_is_never_forwarded_to_optimize_unified(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        # The core guardrail: optimize_unified's signature must not even
        # accept this, so there's no code path that could read it.
        import inspect
        params = inspect.signature(optimize_unified).parameters
        assert "expected_outcome" not in params

        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"structural_model": structural_model, "expected_outcome": "希望顯著"}),
            ("rerun_optimization", {}),
        ]))
        r = client.post("/chat", json={"message": "重跑優化", "provider": "openai", "api_key": "fake"})
        opt_result = r.json()["tool_calls"][1]["result"]
        assert "expected_outcome" not in opt_result


@pytest.fixture
def noisy_construct_df(synthetic_df):
    # All 4 items independently generated (no shared latent factor), so this
    # construct genuinely fails AVE (< 0.5) as a reflective measure -- unlike
    # EE1-4 in synthetic_df, where 3 of the 4 items still share a strong
    # common factor and AVE passes overall.
    df = synthetic_df.copy()
    np.random.seed(7)
    n = len(df)
    df["FI1"] = np.random.normal(0, 1, n)
    df["FI2"] = np.random.normal(0, 1, n)
    df["FI3"] = np.random.normal(0, 1, n)
    df["FI4"] = np.random.normal(0, 1, n)
    return df


class TestFormativeConstructs:
    def test_optimize_measurement_skips_ave_for_declared_formative_construct(self, noisy_construct_df):
        # FI1-4 are mutually independent, so as a reflective construct this
        # fails AVE and would normally trigger item deletion. Declared
        # formative, it must be passed through untouched instead, logged as
        # skipped rather than judged.
        construct_dict = {"FI": ["FI1", "FI2", "FI3", "FI4"]}
        result = optimize_measurement(noisy_construct_df, construct_dict, formative_constructs={"FI"})
        entry = result["log"][0]
        assert entry["action"] == "⚪ 形成性構面（不適用 AVE/信度判準）"
        assert entry["final_items"] == ["FI1", "FI2", "FI3", "FI4"], "formative items must not be deleted"
        assert entry["final_ave"] is None
        assert result["after_construct_dict"]["FI"] == ["FI1", "FI2", "FI3", "FI4"]

    def test_formative_skip_does_not_count_as_l2_failure(self, noisy_construct_df):
        construct_dict = {"FI": ["FI1", "FI2", "FI3", "FI4"]}
        l2_passed, l2_blocked = main_module._check_l2_gate(noisy_construct_df, construct_dict, {"FI"})
        assert l2_passed is True
        assert l2_blocked == []

    def test_without_formative_declaration_same_construct_fails_l2_as_before(self, noisy_construct_df):
        # Backward-compatibility check: omitting formative_constructs must
        # leave pre-Phase-6 behavior (reflective AVE judging) unchanged.
        construct_dict = {"FI": ["FI1", "FI2", "FI3", "FI4"]}
        l2_passed, l2_blocked = main_module._check_l2_gate(noisy_construct_df, construct_dict, None)
        assert l2_passed is False
        assert "FI" in l2_blocked

    def test_declare_stores_and_returns_formative_constructs(self, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
            "formative_constructs": ["TR"],
        })
        assert r.status_code == 200
        assert r.json()["formative_constructs"] == ["TR"]

    def test_set_declaration_chat_tool_merges_formative_constructs(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"formative_constructs": ["EE"]}),
        ]))
        r = client.post("/chat", json={"message": "EE 是形成性構面", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        assert r.json()["tool_calls"][0]["result"]["formative_constructs"] == ["EE"]

        # Second call merges rather than overwrites.
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"formative_constructs": ["TR"]}),
        ]))
        r2 = client.post("/chat", json={"message": "TR 也是形成性構面", "provider": "openai", "api_key": "fake"})
        assert set(r2.json()["tool_calls"][0]["result"]["formative_constructs"]) == {"EE", "TR"}

    def test_fast_pipeline_surfaces_formative_note_instead_of_silently_failing(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {
                "construct_dict": {"EE": ["EE1", "EE2", "EE3", "EE4"]},
                "structural_model": {"EE": ["TR"]},
                "formative_constructs": ["EE"],
            }),
        ]))
        client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})

        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("run_full_pipeline", {}),
        ]))
        r = client.post("/chat", json={"message": "跑分析", "provider": "openai", "api_key": "fake"})
        result = r.json()["tool_calls"][0]["result"]
        # The 對話助手's diagnosis is R, which estimates EE as formative.
        assert "EE" in result["measurement"]["formative_note"] and "EE" not in result["measurement"]["reliability"]


class TestHigherOrderConstructs:
    def test_validate_spec_accepts_valid_declaration(self):
        assert main_module._validate_higher_order_spec(
            {"Q": {"dimensions": ["D1", "D2"], "formative": False}}, {"D1", "D2", "Y"},
        ) == ""

    def test_validate_spec_rejects_single_dimension(self):
        err = main_module._validate_higher_order_spec({"Q": {"dimensions": ["D1"]}}, {"D1", "D2"})
        assert "Q" in err

    def test_validate_spec_rejects_unknown_dimension(self):
        err = main_module._validate_higher_order_spec(
            {"Q": {"dimensions": ["D1", "TYPO"]}}, {"D1", "D2"},
        )
        assert "TYPO" in err

    def test_validate_spec_rejects_self_reference(self):
        err = main_module._validate_higher_order_spec(
            {"Q": {"dimensions": ["D1", "Q"]}}, {"D1", "Q"},
        )
        assert "Q" in err

    def test_declare_stores_and_returns_higher_order_constructs(self, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
            "higher_order_constructs": {"Q": {"dimensions": ["TR", "PE"], "formative": False}},
        })
        assert r.status_code == 200
        assert r.json()["higher_order_constructs"] == {"Q": {"dimensions": ["TR", "PE"], "formative": False}}

    def test_declare_rejects_unknown_dimension(self, construct_dict, structural_model):
        client = _make_client()
        r = client.post("/declare", json={
            "measurement_model": construct_dict,
            "structural_model": structural_model,
            "higher_order_constructs": {"Q": {"dimensions": ["TR", "DOES_NOT_EXIST"]}},
        })
        assert r.status_code == 400

    def test_migration_adds_column_to_a_pre_existing_db_without_it(self, tmp_path, monkeypatch):
        import sqlite3
        db_path = str(tmp_path / "legacy2.db")
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE declarations (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, "
            "created_at TEXT NOT NULL, label TEXT, measurement_model TEXT NOT NULL, "
            "structural_model TEXT NOT NULL, notes TEXT)"
        )
        conn.commit()
        conn.close()

        monkeypatch.setattr(audit_db, "DB_PATH", db_path)
        audit_db.init_db()  # must not raise, and must add the column

        decl = audit_db.create_declaration(
            "u1", {"D1": ["D1_1", "D1_2"], "D2": ["D2_1", "D2_2"]}, {},
            higher_order_constructs={"Q": {"dimensions": ["D1", "D2"], "formative": False}},
        )
        fetched = audit_db.get_declaration(decl["id"])
        assert fetched["higher_order_constructs"] == {"Q": {"dimensions": ["D1", "D2"], "formative": False}}

    def test_set_declaration_chat_tool_merges_higher_order_constructs(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {
                "construct_dict": {"TR": ["TR1", "TR2", "TR3", "TR4"], "PE": ["PE1", "PE2", "PE3", "PE4"]},
                "higher_order_constructs": {"Q": {"dimensions": ["TR", "PE"], "formative": False}},
            }),
        ]))
        r = client.post("/chat", json={"message": "Q 是由 TR 和 PE 組成的二階構面", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        assert r.json()["tool_calls"][0]["result"]["higher_order_constructs"] == {
            "Q": {"dimensions": ["TR", "PE"], "formative": False}
        }

    def test_set_declaration_chat_tool_rejects_unknown_dimension(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {
                "construct_dict": {"TR": ["TR1", "TR2", "TR3", "TR4"]},
                "higher_order_constructs": {"Q": {"dimensions": ["TR", "TYPO"]}},
            }),
        ]))
        r = client.post("/chat", json={"message": "...", "provider": "openai", "api_key": "fake"})
        assert "error" in r.json()["tool_calls"][0]["result"]

    def test_run_seminr_validation_rejects_higher_order_referencing_undeclared_dimension(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"] = {"TR": ["TR1", "TR2", "TR3", "TR4"], "PE": ["PE1", "PE2", "PE3", "PE4"]}
        session["chat_structural_model"] = {"PE": ["TR"]}
        result = main_module._tool_exec_run_seminr_validation(
            session, None, {"higher_order": {"Q": {"dimensions": ["TR", "TYPO"]}}},
        )
        assert "error" in result
        assert "TYPO" in result["error"]


class TestReferenceDocuments:
    def test_upload_requires_prior_declaration(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)  # no declaration_id yet (CSV, no auto-declare)
        r = client.post("/reference-documents", files={"file": ("lit.txt", b"some literature text", "text/plain")})
        assert r.status_code == 400

    def test_upload_and_search_plain_text_document(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        client.post("/declare", json={"measurement_model": construct_dict, "structural_model": structural_model})
        _upload_synthetic(client, synthetic_df)

        text = "Trust scale (Mayer et al.): TR1 - I believe this system is trustworthy."
        r = client.post(
            "/reference-documents",
            files={"file": ("trust_scale.txt", text.encode("utf-8"), "text/plain")},
            data={"user_note": "Trust 量表來源"},
        )
        assert r.status_code == 200
        assert r.json()["text_length"] == len(text)

        docs = client.get("/reference-documents").json()["documents"]
        assert len(docs) == 1
        assert docs[0]["filename"] == "trust_scale.txt"
        assert docs[0]["user_note"] == "Trust 量表來源"
        assert "extracted_text" not in docs[0], "list endpoint must not leak full text"

    def test_delete_removes_document_from_list_and_search_but_keeps_audit_trail(
        self, synthetic_df, construct_dict, structural_model,
    ):
        # e.g. the same paper uploaded twice (PDF + Word export) doubling every
        # search result. Soft delete: gone from list/search, row and the
        # removal itself stay in the audit trail.
        client = _make_client()
        client.post("/declare", json={"measurement_model": construct_dict, "structural_model": structural_model})
        _upload_synthetic(client, synthetic_df)
        for name in ("paper.pdf.txt", "paper_copy.txt"):
            client.post("/reference-documents", files={"file": (name, b"facilitating conditions threats", "text/plain")})
        docs = client.get("/reference-documents").json()["documents"]
        copy_id = next(d["id"] for d in docs if d["filename"] == "paper_copy.txt")

        r = client.delete(f"/reference-documents/{copy_id}")
        assert r.status_code == 200
        assert [d["filename"] for d in client.get("/reference-documents").json()["documents"]] == ["paper.pdf.txt"]
        declaration_id = docs[0]["declaration_id"]
        assert [m["filename"] for m in audit_db.search_reference_documents(declaration_id, "threats")] == ["paper.pdf.txt"]
        assert client.delete(f"/reference-documents/{copy_id}").status_code == 404
        actions = [e["action"] for e in client.get("/audit/history").json()["entries"]]
        assert "delete_reference_document" in actions

    def test_cannot_delete_another_declarations_document(self, synthetic_df, construct_dict, structural_model):
        other = audit_db.create_declaration("someone_else", {"A": ["A1"]}, {})
        doc = audit_db.create_reference_document("someone_else", other["id"], "theirs.txt", "private text")
        client = _make_client()
        client.post("/declare", json={"measurement_model": construct_dict, "structural_model": structural_model})
        assert client.delete(f"/reference-documents/{doc['id']}").status_code == 404
        assert audit_db.search_reference_documents(other["id"], "private") != []

    def test_upload_rejects_file_with_no_extractable_text(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        client.post("/declare", json={"measurement_model": construct_dict, "structural_model": structural_model})
        _upload_synthetic(client, synthetic_df)
        r = client.post("/reference-documents", files={"file": ("empty.txt", b"   \n  ", "text/plain")})
        assert r.status_code == 400

    def test_search_reference_documents_returns_excerpt_with_citation(self):
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        audit_db.create_reference_document(
            "u1", decl["id"], "paper.txt",
            "Section 3: The Trust construct (TRU) is adapted from Mayer, Davis & Schoorman (1995).",
            user_note="Trust 構面依據",
        )
        matches = audit_db.search_reference_documents(decl["id"], "Mayer")
        assert len(matches) == 1
        assert matches[0]["filename"] == "paper.txt"
        assert "Mayer" in matches[0]["excerpt"]
        assert matches[0]["user_note"] == "Trust 構面依據"

    def test_search_ranks_passages_by_matched_keywords(self):
        # Live: the LLM searched multi-word queries, which never matched as
        # one literal substring, so the manuscript's own explanation of the
        # negative facilitating-conditions path was reported as "not found".
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        filler = " filler" * 80
        audit_db.create_reference_document(
            "u1", decl["id"], "paper.txt",
            "Facilitating conditions are defined in UTAUT." + filler
            + " (H5) Facilitating conditions that positively influence the user's attitude was not supported." + filler,
        )
        matches = audit_db.search_reference_documents(decl["id"], "facilitating conditions attitude supported")
        assert "H5" in matches[0]["excerpt"]
        assert set(matches[0]["matched_terms"]) == {"facilitating", "conditions", "attitude", "supported"}
        assert len(matches) == 2, "overlapping windows around the same passage must collapse into one"

    def test_search_tool_numbers_passages_for_inline_citation(self):
        # The reply cites passages as [R1], [R2]... which the page turns into
        # footnotes; ids must be unique across searches in a session, and the
        # tool passes on only the best few passages.
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        filler = " filler" * 80
        audit_db.create_reference_document(
            "u1", decl["id"], "paper.txt", filler.join(f" trust passage {i}" for i in range(8)) + filler,
        )
        session = {"declaration_id": decl["id"]}
        first = main_module._tool_exec_search_reference_documents(session, None, {"query": "trust"})["matches"]
        second = main_module._tool_exec_search_reference_documents(session, None, {"query": "passage"})["matches"]
        assert len(first) == main_module.REFERENCE_MATCHES_PER_SEARCH
        assert [m["ref_id"] for m in first] == [f"R{i}" for i in range(1, 6)]
        assert second[0]["ref_id"] == "R6"

    def test_search_excerpt_collapses_broken_line_breaks(self):
        # A Word-exported PDF's text layer had a line break after every word,
        # so excerpts rendered one word per line.
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        audit_db.create_reference_document("u1", decl["id"], "paper.pdf", "the\n\nfacilitating\nconditions\n\nbring threats")
        excerpt = audit_db.search_reference_documents(decl["id"], "facilitating conditions")[0]["excerpt"]
        assert excerpt == "the facilitating conditions bring threats"

    def test_search_reports_pdf_page_of_each_passage(self):
        # PDF pages are stored separated by form feeds so a citation can say
        # which page it's on; plain text has no page.
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        audit_db.create_reference_document("u1", decl["id"], "paper.pdf", "intro text\fmethods text\fH5 facilitating conditions")
        audit_db.create_reference_document("u1", decl["id"], "notes.txt", "facilitating conditions note")
        pages = {m["filename"]: m["page"] for m in audit_db.search_reference_documents(decl["id"], "facilitating")}
        assert pages == {"paper.pdf": 3, "notes.txt": None}

    def test_search_reference_documents_no_match_returns_empty(self):
        decl = audit_db.create_declaration("u1", {"A": ["A1"]}, {})
        audit_db.create_reference_document("u1", decl["id"], "paper.txt", "irrelevant text here")
        assert audit_db.search_reference_documents(decl["id"], "nonexistent keyword") == []

    def test_chat_tool_reports_no_documents_when_none_uploaded(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        client = _make_client()
        r = client.post("/declare", json={"measurement_model": construct_dict, "structural_model": structural_model})
        declaration_id = r.json()["id"]
        _upload_synthetic(client, synthetic_df)
        # /upload doesn't overwrite an existing declaration_id in the session
        assert main_module._inprocess_sessions
        session = next(iter(main_module._inprocess_sessions.values()))
        session["declaration_id"] = declaration_id

        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("search_reference_documents", {"query": "trust"}),
        ]))
        r = client.post("/chat", json={"message": "有沒有文獻支持 TR 這個構面？", "provider": "openai", "api_key": "fake"})
        result = r.json()["tool_calls"][0]["result"]
        assert result["matches"] == []
        assert "目前沒有上傳任何文獻" in result["note"]


class TestCalcTotalEffects:
    def test_direct_only_path_equals_its_own_beta(self):
        bootstrapping = [{"independent": "A", "dependent": "B", "beta": 0.4}]
        effects = calc_total_effects(bootstrapping, {"B": ["A"]}, "B")
        assert effects == {"A": 0.4}

    def test_two_level_chain_multiplies_betas(self):
        # A -> B -> C, no direct A->C path: total effect of A on C = 0.5 * 0.4
        bootstrapping = [
            {"independent": "A", "dependent": "B", "beta": 0.5},
            {"independent": "B", "dependent": "C", "beta": 0.4},
        ]
        structural_model = {"B": ["A"], "C": ["B"]}
        effects = calc_total_effects(bootstrapping, structural_model, "C")
        assert effects["A"] == pytest.approx(0.2)
        assert effects["B"] == pytest.approx(0.4)

    def test_direct_plus_indirect_paths_sum(self):
        # C is predicted directly by A (0.1) AND by B (0.4); B is predicted by A (0.5).
        # Total effect of A on C = direct(0.1) + indirect via B (0.5*0.4) = 0.3
        bootstrapping = [
            {"independent": "A", "dependent": "C", "beta": 0.1},
            {"independent": "B", "dependent": "C", "beta": 0.4},
            {"independent": "A", "dependent": "B", "beta": 0.5},
        ]
        structural_model = {"C": ["A", "B"], "B": ["A"]}
        effects = calc_total_effects(bootstrapping, structural_model, "C")
        assert effects["A"] == pytest.approx(0.3)
        assert effects["B"] == pytest.approx(0.4)

    def test_target_itself_excluded_from_result(self):
        bootstrapping = [{"independent": "A", "dependent": "B", "beta": 0.4}]
        effects = calc_total_effects(bootstrapping, {"B": ["A"]}, "B")
        assert "B" not in effects

    def test_no_path_to_target_gives_zero(self):
        bootstrapping = [
            {"independent": "A", "dependent": "B", "beta": 0.4},
            {"independent": "X", "dependent": "Y", "beta": 0.9},  # unrelated component
        ]
        effects = calc_total_effects(bootstrapping, {"B": ["A"], "Y": ["X"]}, "B")
        assert effects.get("X", 0) == 0


class TestCalcIPMA:
    def test_returns_error_when_target_not_in_structural_model(self, synthetic_df, construct_dict, structural_model):
        result = calc_ipma(synthetic_df, construct_dict, structural_model, "TR")  # TR is exogenous, never a dependent
        assert "error" in result

    def test_performance_in_range_and_matches_observed_bounds(self, synthetic_df, construct_dict, structural_model):
        result = calc_ipma(synthetic_df, construct_dict, structural_model, "EE", boot_iterations=100)
        assert result["target_construct"] == "EE"
        assert "EE" not in result["map"]
        for construct, entry in result["map"].items():
            items = construct_dict[construct]
            assert entry["observed_min"] == pytest.approx(float(synthetic_df[items].to_numpy().min()))
            assert entry["observed_max"] == pytest.approx(float(synthetic_df[items].to_numpy().max()))
            assert 0 <= entry["performance"] <= 100

    def test_chain_target_includes_indirect_antecedent(self, synthetic_df, construct_dict, structural_model):
        # structural_model: EE <- [TR, PE], PE <- [TR] -- TR reaches EE both
        # directly and indirectly through PE, so TR must appear with a
        # nonzero importance even though this exercises the same tracing
        # logic as TestCalcTotalEffects, now through real bootstrapped betas.
        result = calc_ipma(synthetic_df, construct_dict, structural_model, "EE", boot_iterations=100)
        assert "TR" in result["map"]
        assert "PE" in result["map"]


class TestIPMAEndpoint:
    def test_requires_data(self):
        r = _make_client().post("/analyze/ipma", json={"structural_model": {"EE": ["TR"]}, "target_construct": "EE"})
        assert r.status_code == 400

    def test_rejects_target_not_in_structural_model(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/ipma", json={"structural_model": structural_model, "target_construct": "TR"})
        assert r.status_code == 400

    def test_success_and_audited(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        r = client.post("/analyze/ipma", json={"structural_model": structural_model, "target_construct": "EE", "boot_iterations": 100})
        assert r.status_code == 200
        assert "map" in r.json()

        history = client.get("/audit/history").json()["entries"]
        assert any(e["action"] == "analyze_ipma" for e in history)


class TestRunIPMAChatTool:
    def test_requires_target_construct(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["chat_structural_model"] = structural_model
        result = main_module._tool_exec_run_ipma(session, None, {})
        assert "error" in result

    def test_runs_via_chat(self, synthetic_df, structural_model, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"structural_model": structural_model}),
            ("run_ipma", {"target_construct": "EE", "boot_iterations": 100}),
        ]))
        r = client.post("/chat", json={"message": "哪個構面該優先改善？", "provider": "openai", "api_key": "fake"})
        assert r.status_code == 200
        result = r.json()["tool_calls"][1]["result"]
        assert "map" in result


class TestTrimSeminrResultForLLM:
    def _fake_seminr_result(self, construct_names):
        htmt = {a: {b: 0.5 for b in construct_names if b != a} for a in construct_names}
        return {
            "measurement_loadings": {"IGNORED1": 0.8},
            "composite_scores": {c: [0.1] * 500 for c in construct_names},  # one value per respondent
            "paths": {"A  ->  B": {"beta": 0.3}},
            "validity": {"htmt": htmt},
            "f_squared": {"A": {"B": 0.15}},
            "predictive": {"B1": {"q2predict": 0.2, "rmse_pls": 0.9, "rmse_lm_benchmark": 1.0, "beats_lm_benchmark": True}},
        }

    def test_small_model_keeps_full_htmt_matrix(self):
        result = self._fake_seminr_result([f"C{i}" for i in range(5)])
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert "htmt" in trimmed
        assert "htmt_flagged" not in trimmed
        assert len(trimmed["htmt"]) == 5

    def test_large_model_degrades_to_flagged_pairs_only(self):
        names = [f"C{i}" for i in range(9)]
        result = self._fake_seminr_result(names)
        # bump one pair above the flag threshold
        result["validity"]["htmt"]["C0"]["C1"] = 0.95
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert "htmt" not in trimmed
        assert "htmt_flagged" in trimmed
        assert any(f["pair"] == ["C0", "C1"] and f["htmt"] == 0.95 for f in trimmed["htmt_flagged"])
        assert "note" in trimmed

    def test_excludes_bulky_and_redundant_fields(self):
        result = self._fake_seminr_result([f"C{i}" for i in range(3)])
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert "composite_scores" not in trimmed
        assert "measurement_loadings" not in trimmed

    def test_keeps_seminr_paths_compacted(self):
        # seminr's path p-values differ from the fast Python bootstrap
        # (live: TRU -> ATT 0.11 vs 0.065) and are the ones meant for the
        # thesis, so they must reach the user and the LLM.
        result = self._fake_seminr_result(["A", "B"])
        result["paths"] = {"A  ->  B": {"beta": 0.3, "boot_mean": 0.29, "std_err": 0.1, "t_stat": 3.0,
                                        "ci_2_5": 0.1, "ci_97_5": 0.5, "p_value": 0.003}}
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert trimmed["paths"] == {"A → B": {"beta": 0.3, "t_stat": 3.0, "p_value": 0.003,
                                              "ci_2_5": 0.1, "ci_97_5": 0.5, "significant": True}}

    def test_f_squared_limited_to_declared_paths(self):
        # seminr returns a full construct x construct matrix whose cells for
        # non-existent paths are 0 -- 91 of 100 cells on a 10-construct model.
        result = self._fake_seminr_result(["A", "B", "C"])
        result["f_squared"] = {
            "A": {"A": 0, "B": 0.15, "C": 0.02}, "B": {"A": 0, "B": 0, "C": 0.4}, "C": {"A": 0, "B": 0, "C": 0},
        }
        trimmed = main_module._trim_seminr_result_for_llm(result, structural_model={"B": ["A"], "C": ["A", "B"]})
        assert trimmed["f_squared"] == {"A": {"B": 0.15, "C": 0.02}, "B": {"C": 0.4}}

    def test_htmt_construct_count_includes_triangular_column_only_construct(self):
        # seminr's HTMT matrix is triangular: 9 rows for a 10-construct model.
        names = [f"C{i}" for i in range(10)]
        htmt = {names[i]: {names[j]: 0.5 for j in range(i)} for i in range(1, 10)}
        result = self._fake_seminr_result(names)
        result["validity"]["htmt"] = htmt
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert "(10)" in trimmed["note"]

    def test_keeps_f_squared_and_predictive(self):
        result = self._fake_seminr_result([f"C{i}" for i in range(3)])
        trimmed = main_module._trim_seminr_result_for_llm(result)
        assert trimmed["f_squared"] == {"A": {"B": 0.15}}
        assert trimmed["predictive"]["B1"]["q2predict"] == 0.2

    def test_weights_omitted_when_nothing_declared_formative(self):
        # seminr computes bootstrapped_weights for every composite regardless
        # of mode_A/mode_B -- without a formative_constructs filter this key
        # would always leak through and could mislead the LLM into applying
        # formative (outer-weight) interpretation to a reflective construct.
        result = self._fake_seminr_result(["A", "B"])
        result["weights"] = {"A1  ->  A": {"weight": 0.9, "significant": True}}
        trimmed = main_module._trim_seminr_result_for_llm(result, formative_constructs=None)
        assert "weights" not in trimmed

    def test_weights_kept_only_for_declared_formative_constructs(self):
        result = self._fake_seminr_result(["A", "B"])
        result["weights"] = {
            "A1  ->  A": {"weight": 0.9, "significant": True},
            "B1  ->  B": {"weight": 0.5, "significant": False},
        }
        trimmed = main_module._trim_seminr_result_for_llm(result, formative_constructs={"A"})
        assert list(trimmed["weights"].keys()) == ["A1  ->  A"]


class TestRunSeminrValidationChatTool:
    def test_requires_declaration(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        result = main_module._tool_exec_run_seminr_validation(session, None, {})
        assert "error" in result
        assert "宣告" in result["error"]

    def test_blocked_by_l2_gate_returns_error_not_exception(self, synthetic_df, monkeypatch):
        # A construct that can't pass the fast L2 check (pure noise items,
        # never correlated with each other) must short-circuit before ever
        # shelling out to Rscript.
        np.random.seed(1)
        n = len(synthetic_df)
        noisy_df = synthetic_df.copy()
        noisy_df["N1"] = np.random.normal(0, 1, n)
        noisy_df["N2"] = np.random.normal(0, 1, n)
        noisy_df["N3"] = np.random.normal(0, 1, n)

        client = _make_client()
        _upload_synthetic(client, noisy_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"] = {"TR": ["TR1", "TR2", "TR3", "TR4"], "Noise": ["N1", "N2", "N3"]}
        session["chat_structural_model"] = {"Noise": ["TR"]}

        called = {"run_seminr": False}
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: called.__setitem__("run_seminr", True))
        result = main_module._tool_exec_run_seminr_validation(session, None, {})
        assert "error" in result
        assert "Noise" in result["error"]
        assert called["run_seminr"] is False, "must not shell out to R when there's nothing left to validate"

    def _session_with_demographic(self, synthetic_df):
        df = synthetic_df.copy()
        df["年齡"] = np.random.RandomState(0).randint(1, 5, len(df))
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["chat_structural_model"] = {"PE": ["TR"]}
        return session

    def test_single_item_moderator_added_to_measurement(self, synthetic_df, monkeypatch):
        # Live: moderating by a demographic column failed inside seminr
        # ("'names' attribute [3] must be the same length as the vector
        # [0]") because single-item columns are kept out of the latent
        # measurement model, and interaction_term() needs the moderator in it.
        session = self._session_with_demographic(synthetic_df)
        seen = {}

        def fake_run_seminr(df, measurement, structural, **kwargs):
            seen["measurement"], seen["bootstrap"] = measurement, kwargs["bootstrap"]
            return {"paths": {}, "validity": {"htmt": {}}, "moderation": {"TR*年齡->PE": {"beta": 0.1}}}

        monkeypatch.setattr(main_module, "run_seminr", fake_run_seminr)
        request = type("R", (), {"headers": {}, "state": type("S", (), {})(), "client": None})()
        result = main_module._tool_exec_run_seminr_validation(
            session, request, {"moderation": [{"iv": "TR", "moderator": "年齡", "dv": "PE"}]},
        )
        assert "error" not in result
        assert seen["measurement"]["年齡"] == ["年齡"]
        assert seen["bootstrap"] == main_module.SEMINR_BOOTSTRAP_DEFAULT

    def test_substitute_higher_order_replaces_dimensions_as_predictors(self):
        # Live: a "TOE" second-order validation left 技術/組織/環境 → 態度 in
        # place, TOE connected to nothing, and seminr silently estimated the
        # first-order model.
        sm = {"ATT": ["TR", "TE", "OE", "EC"], "BI": ["ATT"]}
        new_sm, changes = main_module._substitute_higher_order(
            sm, {"TOE": {"dimensions": ["TE", "OE", "EC"], "formative": False}},
        )
        assert new_sm == {"ATT": ["TR", "TOE"], "BI": ["ATT"]}
        assert changes == ["TE、OE、EC → ATT 改為 TOE → ATT"]
        assert sm["ATT"] == ["TR", "TE", "OE", "EC"], "the declared model itself must not be mutated"
        already = {"ATT": ["TOE"]}
        assert main_module._substitute_higher_order(already, {"TOE": {"dimensions": ["TE", "OE"]}})[0] == already

    def test_higher_order_not_in_any_path_is_a_clear_error(self, synthetic_df, monkeypatch):
        # structural is PE <- TR: neither EE nor PE predicts anything, so HO
        # can't take their place anywhere.
        session = self._session_with_demographic(synthetic_df)
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: pytest.fail("must not reach R"))
        result = main_module._tool_exec_run_seminr_validation(
            session, None, {"higher_order": {"HO": {"dimensions": ["EE", "PE"], "formative": False}}},
        )
        assert "HO" in result["error"]

    def test_mediation_through_replaced_dimension_is_a_clear_error(self, synthetic_df, monkeypatch):
        # Live: 組織環境 -> 態度 -> 使用意向 after TOE had replaced 組織環境
        # came back from seminr as "subscript out of bounds" (an empty table).
        session = self._session_with_demographic(synthetic_df)
        session["chat_structural_model"] = {"PE": ["TR", "EE"]}
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: pytest.fail("must not reach R"))
        result = main_module._tool_exec_run_seminr_validation(session, None, {
            "higher_order": {"HO": {"dimensions": ["TR", "EE"], "formative": False}},
            "mediation": [{"from": "TR", "through": ["PE"], "to": "EE"}],
        })
        assert "HO" in result["error"] and "TR" in result["error"]

    def test_htmt_excludes_formative_construct_pairs(self):
        result = TestTrimSeminrResultForLLM._fake_seminr_result(None, ["A", "B", "C"])
        trimmed = main_module._trim_seminr_result_for_llm(result, formative_constructs={"A"})
        assert "A" not in trimmed["htmt"]
        assert all("A" not in cols for cols in trimmed["htmt"].values())
        assert "A" in trimmed["htmt_note"]

    def test_unknown_moderator_is_a_clear_error(self, synthetic_df, monkeypatch):
        session = self._session_with_demographic(synthetic_df)
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: pytest.fail("must not reach R"))
        result = main_module._tool_exec_run_seminr_validation(
            session, None, {"moderation": [{"iv": "TR", "moderator": "收入", "dv": "PE"}]},
        )
        assert "收入" in result["error"]


class TestLLMSuggestionsAddItem:
    def test_validate_accepts_add_item_and_forces_unverified_confidence(self):
        cleaned = main_module._validate_llm_suggestions({
            "suggestions": [{
                "target_item": "NEW_ITEM_1", "current_construct": "TR", "action": "add_item",
                "reason": "content validity gap", "suggested_rewrite": "I feel the system is reliable.",
                "source_citation": "Mayer et al. 1995", "confidence": "high", "priority": "P1",
            }]
        })
        assert cleaned[0]["action"] == "add_item"
        assert cleaned[0]["confidence"] == "unverified", "add_item must never inherit a real-data confidence level"
        assert cleaned[0]["source_citation"] == "Mayer et al. 1995"

    def test_validate_forces_unverified_confidence_for_rewrite_too(self):
        cleaned = main_module._validate_llm_suggestions({
            "suggestions": [{"target_item": "TR1", "action": "rewrite", "confidence": "high"}]
        })
        assert cleaned[0]["confidence"] == "unverified"

    def test_guardrail_does_not_overwrite_add_item_suggestions(self):
        suggestions = [{
            "target_item": "NEW_ITEM_1", "current_construct": "TR", "action": "add_item",
            "reason": "fills a content-validity gap", "suggested_rewrite": "New item wording",
        }]
        result = main_module._guardrail_suggestions(suggestions, low_loading_map={}, reverse_map={})
        assert result[0]["action"] == "add_item", "guardrail must not reclassify add_item into keep/delete/etc"
        assert result[0]["suggested_rewrite"] == "New item wording"


class TestExports:
    """成果下載: Word report + Excel workbook built from the session/audit."""

    def _client_after_optimization(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        request = type("R", (), {"headers": {}, "state": type("S", (), {})(), "client": None})()
        main_module._tool_exec_set_declaration(session, request, {"construct_dict": construct_dict, "structural_model": structural_model})
        main_module._tool_exec_rerun_optimization(session, request, {"max_drop_ratio": 0.10, "boot_iterations": 50})
        return client

    def test_results_workbook_keeps_original_data_and_flags(self, synthetic_df, construct_dict, structural_model):
        import io
        client = self._client_after_optimization(synthetic_df, construct_dict, structural_model)
        r = client.get("/export/results")
        assert r.status_code == 200
        sheets = pd.read_excel(io.BytesIO(r.content), sheet_name=None)
        assert {"說明", "原始資料", "題項清單", "樣本品質", "樣本排除紀錄", "structural_model"} <= set(sheets)
        original = sheets["原始資料"]
        assert len(original) == len(synthetic_df), "the original data must not lose rows"
        assert original["原始檔案列號"].iloc[0] == 2
        assert set(sheets["structural_model"].columns) == {"dependent", "independent"}

    def test_report_contains_sections_and_r_paths(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        import io
        import docx
        client = self._client_after_optimization(synthetic_df, construct_dict, structural_model)
        fake = {"paths": {"TR  ->  PE": {"beta": 0.4, "t_stat": 5.0, "p_value": 0.0002, "ci_2_5": 0.2, "ci_97_5": 0.6}},
                "validity": {"htmt": {"PE": {"TR": 0.5}}}, "f_squared": {}, "predictive": {},
                "reliability": {"TR": {"cronbach_alpha": 0.9, "rho_a": 0.9, "composite_reliability": 0.92, "ave": 0.7}},
                "r_squared": {"PE": {"r_squared": 0.3, "adj_r_squared": 0.29}}}
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: fake)
        r = client.get("/export/report")
        assert r.status_code == 200
        d = docx.Document(io.BytesIO(r.content))
        headings = [p.text for p in d.paragraphs if p.style.name.startswith("Heading")]
        assert any(h.endswith(". 結構模型（L3）") for h in headings) and any(h.endswith("優化搜尋（L4，探索性）") for h in headings)
        # Optional sections that are absent leave no gap in the numbering.
        numbers = [int(h.split(".")[0]) for h in headings if h[:1].isdigit()]
        assert numbers == list(range(1, len(numbers) + 1))
        cells = [c.text for t in d.tables for row in t.rows for c in row.cells]
        assert "TR → PE" in cells and "< .001" in cells
        actions = [e["action"] for e in client.get("/audit/history").json()["entries"]]
        assert "export_report" in actions and "export_report_seminr" in actions

    def test_export_requires_upload(self):
        assert _make_client().get("/export/results").status_code == 400

    def test_package_zip_has_every_deliverable(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        import io
        import zipfile
        client = self._client_after_optimization(synthetic_df, construct_dict, structural_model)
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: {
            "paths": {"TR  ->  PE": {"beta": 0.7, "t_stat": 9.0, "p_value": 0.0, "ci_2_5": 0.5, "ci_97_5": 0.8}},
            "validity": {"htmt": {}}, "f_squared": {}, "predictive": {}, "reliability": {}, "r_squared": {}})
        r = client.get("/export/package")
        assert r.status_code == 200
        names = set(zipfile.ZipFile(io.BytesIO(r.content)).namelist())
        assert names == {"分析報告.docx", "分析報告.pdf", "分析成果資料.xlsx", "題項定稿清單.docx", "稽核紀錄附錄.pdf", "對話紀錄.pdf"}

    def test_negative_significant_path_is_not_reported_as_supported(self):
        from app import export
        assert export._verdict({"beta": 0.3, "p_value": 0.01}) == "支持"
        assert export._verdict({"beta": -0.16, "p_value": 0.03}) == "顯著（負向）"
        assert export._verdict({"beta": 0.3, "p_value": 0.2}) == "不支持"
        bundle = {"meta": {"rows": 10}, "model": {"constructs": {}, "structural": {"B": ["A"]}},
                  "r_paths": {"A → B": {"beta": -0.16, "t_stat": -2.2, "p_value": 0.03}}}
        sentences = dict(export._results_sentences(bundle))["結構模型"]
        assert "獲得支持" not in sentences[0] and "負向" in sentences[0]

    def test_item_verdicts_follow_loading_and_construct_quality(self):
        from app import export
        items = ["A - q1", "A - q2", "A - q3", "A - q4"]
        bundle = {"model": {"constructs": {"A": items}},
                  "measurement_before": {"A": {"loadings": {items[0]: 0.9, items[1]: 0.6, items[2]: 0.3, items[3]: 0.8}}},
                  "r_full": {"reliability": {"A": {"composite_reliability": 0.85, "ave": 0.55}}},
                  "r_full_trimmed": {"vif_items": {"A": {items[3]: 6.0}}}}
        verdicts = {r["代碼"]: r["判定"] for r in export.item_assessment(bundle)}
        assert verdicts == {"A1": "保留", "A2": "保留・建議檢視措辭", "A3": "建議刪除", "A4": "保留・可考慮精簡"}
        bundle["r_full"]["reliability"]["A"]["ave"] = 0.4
        assert export.item_assessment(bundle)[1]["判定"] == "建議修改或刪除"

    def test_audit_params_are_readable(self):
        from app import export
        text = export._brief_params({"triggered_by": "chat", "max_drop_ratio": 0.05, "require_data_quality_flag": True,
                                     "structural_model": {"B": ["A", "C"]}})
        assert "樣本排除上限 5%" in text and "結構模型 2 條路徑" in text and "{" not in text
        assert export._brief_params({"message": "開始分析", "tool_calls": ["run_full_pipeline"]}).startswith("使用者：「開始分析」")

    def test_workbook_puts_guide_first_and_markers_before_data(self, synthetic_df, construct_dict, structural_model):
        import io
        import openpyxl
        client = self._client_after_optimization(synthetic_df, construct_dict, structural_model)
        wb = openpyxl.load_workbook(io.BytesIO(client.get("/export/results").content))
        assert wb.sheetnames[0] == "說明" and wb.active.title == "說明"
        header = [c.value for c in wb["原始資料"][1]]
        assert header[:4] == ["原始檔案列號", "L1建議複查", "優化搜尋中被排除（路徑）", "依作答品質排除（理由）"]
        assert wb["原始資料"].freeze_panes == "E2"
        assert [c.value for c in wb["題項清單"][1]][:3] == ["構面", "代碼", "題目"]
    def test_summary_counts_p_of_zero_as_significant(self):
        # Live: a path with p = 0 (no bootstrap draw on the other side of 0)
        # was listed as not significant because `p or 1` treated 0 as missing.
        from app import export
        bundle = {"meta": {"rows": 10}, "model": {"constructs": {}}, "r_paths": {"A → B": {"beta": 0.7, "p_value": 0.0}}}
        lines = export._summary_lines(bundle)
        assert any("1 / 1 條路徑顯著" in line for line in lines)
        assert not any("未達顯著" in line for line in lines)


class TestSessionPersistence:
    """Refresh / redeploy: the session must come back from its disk snapshot."""

    @pytest.fixture
    def persist(self, monkeypatch, tmp_path):
        monkeypatch.setattr(main_module, "SESSION_PERSIST", True)
        monkeypatch.setattr(main_module, "SESSION_SNAPSHOT_DIR", str(tmp_path))
        return tmp_path

    def test_session_survives_a_backend_restart(self, persist, synthetic_df):
        client = _make_client()
        client.headers["x-session-id"] = "0b6c2f6e-0000-4000-8000-000000000001"
        assert _upload_synthetic(client, synthetic_df).status_code == 200
        _inprocess_sessions.clear()  # what a restart does to memory
        info = client.get("/session/info").json()
        assert info["has_data"] and info["rows"] == len(synthetic_df)

    def test_ui_state_round_trip_and_isolation(self, persist, synthetic_df):
        a = _make_client()
        a.headers["x-session-id"] = "sid-a"
        turns = [{"role": "user", "content": "開始分析"}, {"role": "assistant", "content": "好的"}]
        assert a.put("/ui-state", json={"ui_state": {"turns": turns}}).status_code == 200
        _inprocess_sessions.clear()
        assert a.get("/ui-state").json()["ui_state"]["turns"] == turns
        b = _make_client(clear=False)
        b.headers["x-session-id"] = "sid-b"
        assert b.get("/ui-state").json()["ui_state"] == {}

    def test_persistence_off_keeps_nothing(self, monkeypatch, tmp_path, synthetic_df):
        monkeypatch.setattr(main_module, "SESSION_PERSIST", False)
        monkeypatch.setattr(main_module, "SESSION_SNAPSHOT_DIR", str(tmp_path))
        client = _make_client()
        client.headers["x-session-id"] = "sid-off"
        _upload_synthetic(client, synthetic_df)
        assert not list(tmp_path.rglob("session.pkl"))


class TestLoginGate:
    """The Streamlit pages ask for APP_PASSWORD before anything else."""

    def _script(self, tmp_path):
        script = tmp_path / "page.py"
        script.write_text(
            "import sys\n"
            f"sys.path.insert(0, {os.path.join(os.path.dirname(os.path.dirname(__file__)), 'streamlit_app')!r})\n"
            "import streamlit as st\n"
            "import api_client\n"
            "api_client.require_login()\n"
            "st.write('INSIDE')\n", encoding="utf-8")
        return str(script)

    def test_password_required_and_remembered_in_url(self, tmp_path, monkeypatch):
        from streamlit.testing.v1 import AppTest
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "streamlit_app"))
        import api_client
        monkeypatch.setattr(api_client, "APP_PASSWORD", "secret")
        at = AppTest.from_file(self._script(tmp_path)).run()
        assert not any(m.value == "INSIDE" for m in at.markdown)
        at.text_input[0].input("wrong")
        at.button[0].click().run()
        assert at.error and not any(m.value == "INSIDE" for m in at.markdown)
        at.text_input[0].input("secret")
        at.button[0].click().run()
        assert any(m.value == "INSIDE" for m in at.markdown)
        first = lambda v: v[0] if isinstance(v, list) else v
        sid, k = first(at.query_params["sid"]), first(at.query_params["k"])
        assert k == api_client._login_token(sid)
        # A refresh: new browser state, same URL -> straight in, same session.
        again = AppTest.from_file(self._script(tmp_path))
        again.query_params["sid"], again.query_params["k"] = sid, k
        again.run()
        assert any(m.value == "INSIDE" for m in again.markdown)
        assert again.session_state["session_id"] == sid
        # A forged token doesn't get in.
        forged = AppTest.from_file(self._script(tmp_path))
        forged.query_params["sid"], forged.query_params["k"] = sid, "0" * 24
        forged.run()
        assert not any(m.value == "INSIDE" for m in forged.markdown)

    def test_no_password_means_open(self, tmp_path, monkeypatch):
        from streamlit.testing.v1 import AppTest
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "streamlit_app"))
        import api_client
        monkeypatch.setattr(api_client, "APP_PASSWORD", "")
        at = AppTest.from_file(self._script(tmp_path)).run()
        assert any(m.value == "INSIDE" for m in at.markdown)
        assert at.query_params.get("sid")


class TestChatOnlyEntry:
    def test_serves_only_the_chat_page(self, monkeypatch):
        from streamlit.testing.v1 import AppTest
        app_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "streamlit_app")
        sys.path.insert(0, app_dir)
        import api_client
        monkeypatch.setattr(api_client, "APP_PASSWORD", "")
        monkeypatch.chdir(app_dir)
        at = AppTest.from_file("chat_only.py", default_timeout=30).run()
        assert not at.exception
        assert [t.value for t in at.title] == ["🗨️ 對話助手"]


class TestTranscriptExport:
    def _bundle(self, turns):
        return {"meta": {"filename": "x.csv", "generated_at": "now"}, "transcript": turns}

    def test_citations_tools_and_markdown(self):
        from app import export
        turns = [
            {"role": "user", "content": "信任為什麼影響態度？"},
            {"role": "assistant", "content": "文獻指出信任很重要 [R2]，也降低風險 [R5, R2]。\n\n| 路徑 | β |\n|---|---|\n| 信任 $\\rightarrow$ 態度 | 0.148 |",
             "tool_calls": [{"name": "search_reference_documents", "args": {}, "result": {"matches": [
                 {"ref_id": "R2", "filename": "a.pdf", "page": 4, "excerpt": "trust matters"},
                 {"ref_id": "R5", "filename": "a.pdf", "page": 1, "excerpt": "risk"}]}},
                 {"name": "run_seminr_validation", "args": {}, "result": {"error": "R failed"}}]},
            {"role": "divider", "content": "已重新上傳"},
        ]
        blocks = export.transcript_blocks(self._bundle(turns))
        turn = [p for k, p in blocks if k == "turn"][1]
        # numbered by first mention, sources in that order with page numbers
        assert "⟦1⟧" in turn["text"] and "⟦2,1⟧" in turn["text"]
        assert [(n, label) for n, label, _ in turn["sources"]] == [(1, "a.pdf・第 4 頁"), (2, "a.pdf・第 1 頁")]
        assert turn["tools"] == ["查詢參考文獻"] and turn["failed"] == ["R 完整版驗證"]
        assert ("note", "已重新上傳") in blocks
        pdf = export.build_transcript_pdf(self._bundle(turns))
        assert pdf[:4] == b"%PDF"

    def test_latex_and_emoji_become_plain_text(self):
        from app import export
        assert export._latex_to_text(r"信任 $\rightarrow$ 態度（$\beta = 0.3$, $p < 0.05$, $R^2$）") == "信任 → 態度（β = 0.3, p < 0.05, R²）"
        assert "✅" not in export._md_inline("✅ 完成 **重點**") and "<b>重點</b>" in export._md_inline("✅ 完成 **重點**")

    def test_empty_conversation(self):
        from app import export
        blocks = export.transcript_blocks(self._bundle([]))
        assert ("p", "這個分析還沒有對話紀錄。") in blocks
        assert export.build_transcript_pdf(self._bundle([]))[:4] == b"%PDF"


class TestEnglishReport:
    def test_english_report_and_package(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        import io, re, zipfile
        import docx
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        fake = {"paths": {"TR → PE": {"beta": 0.4, "t_stat": 5.1, "p_value": 0.0, "ci_2_5": 0.2, "ci_97_5": 0.6},
                          "PE → BI": {"beta": -0.2, "t_stat": -2.3, "p_value": 0.02, "ci_2_5": -0.4, "ci_97_5": -0.05}},
                "validity": {"htmt": {"PE": {"TR": 0.5}}}, "f_squared": {}, "predictive": {},
                "reliability": {"TR": {"cronbach_alpha": 0.9, "rho_a": 0.9, "composite_reliability": 0.92, "ave": 0.7}},
                "r_squared": {"PE": {"r_squared": 0.3, "adj_r_squared": 0.29}}}
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: fake)
        plain = zipfile.ZipFile(io.BytesIO(client.get("/export/package").content)).namelist()
        assert not any(n.endswith("_EN.docx") for n in plain)
        z = zipfile.ZipFile(io.BytesIO(client.get("/export/package?english=true").content))
        assert {"Analysis_Report_EN.docx", "Analysis_Report_EN.pdf", "分析報告.docx"} <= set(z.namelist())
        d = docx.Document(io.BytesIO(z.read("Analysis_Report_EN.docx")))
        headings = [p.text for p in d.paragraphs if p.style.name.startswith("Heading")]
        numbered = [h for h in headings if h[:1].isdigit()]
        assert any(h.endswith(". Structural model (L3)") for h in numbered)
        assert [int(h.split(".")[0]) for h in numbered] == list(range(1, len(numbered) + 1))
        assert not any(re.search(r"[\u4e00-\u9fff]", h) for h in numbered), "section headings must be English"
        cells = [c.text for t in d.tables for row in t.rows for c in row.cells]
        assert "Supported" in cells and "Significant (negative)" in cells
        captions = [p.text for p in d.paragraphs if p.text.startswith("Table ")]
        assert captions and "表" not in "".join(captions)

    def test_english_summary_counts_p_of_zero(self):
        from app import export
        bundle = {"meta": {"rows": 10}, "model": {"constructs": {}}, "r_paths": {"A → B": {"beta": 0.7, "p_value": 0.0}}}
        lines = export._summary_lines(bundle, "en")
        assert any("1 of 1 paths are significant" in line for line in lines)


class TestDescriptivesAndCMV:
    def test_sample_profile_with_and_without_labels(self):
        from app.stats_engine import describe_sample
        df = pd.DataFrame({"性別": [1, 1, 2, 1], "年齡": [25.0, 31.0, 40.0, 22.0]})
        out = describe_sample(df, ["性別", "不存在"], {"性別": {"1": "男"}})
        assert set(out) == {"性別"}
        assert out["性別"] == [{"value": "1", "label": "男", "n": 3, "pct": 75.0}, {"value": "2", "label": None, "n": 1, "pct": 25.0}]
        many = pd.DataFrame({"年齡": np.arange(18, 60)})
        assert describe_sample(many, ["年齡"])["年齡"][0]["value"] == "mean_sd"  # continuous: summarized

    def test_item_descriptives_flag_non_normal(self, synthetic_df, construct_dict):
        from app.stats_engine import describe_items
        df = synthetic_df.copy()
        df["TR1"] = [0] * 115 + [50] * 5  # extreme skew
        rows = {r["item"]: r for r in describe_items(df, construct_dict)}
        assert len(rows) == 12 and rows["TR1"]["non_normal"] and not rows["TR2"]["non_normal"]
        assert abs(rows["TR2"]["mean"] - df["TR2"].mean()) < 1e-9

    def test_common_method_bias_detects_a_single_factor(self, construct_dict):
        from app.stats_engine import common_method_bias
        rng = np.random.default_rng(0)
        g = rng.normal(size=300)  # one method factor behind every item
        df = pd.DataFrame({i: g + rng.normal(scale=0.3, size=300) for items in construct_dict.values() for i in items})
        bad = common_method_bias(df, construct_dict)
        assert not bad["harman_ok"] and not bad["full_collinearity_ok"] and bad["scores_source"] == "item_mean"

    def test_common_method_bias_passes_independent_constructs(self, construct_dict):
        from app.stats_engine import common_method_bias
        rng = np.random.default_rng(1)
        df = pd.DataFrame({i: f + rng.normal(scale=0.5, size=300)
                           for items in construct_dict.values() for f in [rng.normal(size=300)] for i in items})
        ok = common_method_bias(df, construct_dict)
        assert ok["harman_ok"] and ok["full_collinearity_ok"]

    def test_fornell_larcker_flags_correlation_above_sqrt_ave(self):
        from app.stats_engine import fornell_larcker
        a = list(np.linspace(0, 1, 50))
        fl = fornell_larcker({"A": a, "B": a, "C": a[::-1]}, {"A": 0.81, "B": 0.64, "C": 0.7})
        assert fl["matrix"]["A"]["A"] == 0.9 and fl["matrix"]["B"]["A"] == 1.0
        assert ("B", "A", 1.0) in fl["violations"]

    def test_chat_tools_validate_and_remember_value_labels(self, synthetic_df):
        session = {"df": synthetic_df.assign(性別=[1, 2] * 60), "demographic_columns": ["性別"],
                   "construct_dict": {"TR": ["TR1", "TR2", "TR3", "TR4"], "PE": ["PE1", "PE2", "PE3", "PE4"]}}

        class Req:
            headers = {"x-session-id": "labels"}
            state = type("S", (), {})()
        bad = main_module._execute_chat_tool("describe_sample", {"value_labels": {"滿意度": {"1": "高"}}}, session, Req())
        assert "error" in bad and "value_labels" not in session
        out = main_module._execute_chat_tool("describe_sample", {"value_labels": {"性別": {"1": "男", 2: "女"}}}, session, Req())
        assert [c["label"] for c in out["sample_profile"]["性別"]] == ["男", "女"] and "unlabeled_note" not in out
        assert session["value_labels"] == {"性別": {"1": "男", "2": "女"}}
        cmv = main_module._execute_chat_tool("check_common_method_bias", {}, session, Req())
        assert {"harman_first_factor_pct", "full_collinearity_vif", "scores_note"} <= set(cmv)

    def test_exports_include_the_new_tables(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        import io, openpyxl, docx
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        n = len(synthetic_df)
        rng = np.random.default_rng(3)
        fake = {"paths": {"TR → PE": {"beta": 0.4, "t_stat": 5.1, "p_value": 0.0, "ci_2_5": 0.2, "ci_97_5": 0.6}},
                "validity": {"htmt": {"PE": {"TR": 0.5}}}, "f_squared": {}, "predictive": {},
                "reliability": {c: {"cronbach_alpha": 0.9, "rho_a": 0.9, "composite_reliability": 0.92, "ave": 0.7} for c in construct_dict},
                "r_squared": {"PE": {"r_squared": 0.3, "adj_r_squared": 0.29}},
                "composite_scores": {c: list(rng.normal(size=n)) for c in construct_dict}}
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: fake)
        wb = openpyxl.load_workbook(io.BytesIO(client.get("/export/results").content))
        assert {"題項描述統計", "共同方法變異"} <= set(wb.sheetnames)
        d = docx.Document(io.BytesIO(client.get("/export/report").content))
        headings = [p.text for p in d.paragraphs if p.style.name.startswith("Heading")]
        assert any(h.endswith("樣本與題項描述") for h in headings)
        captions = " ".join(p.text for p in d.paragraphs if p.text.startswith("表 "))
        assert "Fornell-Larcker" in captions and "共同方法變異檢定" in captions and "題項描述統計" in captions


class TestDeclarationChangeFlags:
    def test_resending_the_same_declaration_reports_no_change(self, synthetic_df, construct_dict, structural_model):
        session = {"df": synthetic_df, "construct_dict": copy.deepcopy(construct_dict), "chat_structural_model": copy.deepcopy(structural_model)}

        class Req:
            headers = {"x-session-id": "flags"}
            state = type("S", (), {})()
        same = main_module._tool_exec_set_declaration(session, Req(), {"construct_dict": construct_dict, "structural_model": structural_model})
        assert same["construct_dict_changed"] is False and same["structural_model_changed"] is False
        more = main_module._tool_exec_set_declaration(session, Req(), {"structural_model": {"EE": ["PE", "TR"], "PE": ["EE"]}})
        assert more["structural_model_changed"] is True and "construct_dict_changed" not in more


class TestExportFileSelection:
    def test_only_chosen_files_and_no_r_when_not_needed(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        import io, zipfile
        from urllib.parse import quote
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        calls = []
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: calls.append(1) or {"error": "should not run"})
        r = client.get("/export/package?files=" + quote("稽核紀錄附錄.pdf,對話紀錄.pdf"))
        assert r.status_code == 200 and not calls
        assert set(zipfile.ZipFile(io.BytesIO(r.content)).namelist()) == {"稽核紀錄附錄.pdf", "對話紀錄.pdf"}
        r = client.get("/export/package?files=" + quote("分析成果資料.xlsx,Analysis_Report_EN.pdf"))
        assert set(zipfile.ZipFile(io.BytesIO(r.content)).namelist()) == {"分析成果資料.xlsx", "Analysis_Report_EN.pdf"} and calls
        assert client.get("/export/package?files=nope.exe").status_code == 400


class TestEnglishItemListAndAudit:
    def test_english_item_list_and_audit_appendix(self, synthetic_df, construct_dict, structural_model):
        import io, re, zipfile
        import docx
        from urllib.parse import quote
        from pypdf import PdfReader
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        z = zipfile.ZipFile(io.BytesIO(client.get("/export/package?files=" + quote("Item_List_EN.docx,Audit_Appendix_EN.pdf")).content))
        assert set(z.namelist()) == {"Item_List_EN.docx", "Audit_Appendix_EN.pdf"}
        d = docx.Document(io.BytesIO(z.read("Item_List_EN.docx")))
        headings = [p.text for p in d.paragraphs if p.style.name.startswith("Heading")]
        assert "1. Item verdicts" in headings and "2. Draft of the next questionnaire" in headings
        verdicts = {c.text.split("\n")[0] for t in d.tables for row in t.rows for c in row.cells[3:4]}
        assert verdicts <= {"Verdict and reason", "Keep", "Keep, review wording", "Keep, consider trimming",
                            "Revise or drop", "Drop", "Removed (exploratory optimization)"}
        text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(z.read("Audit_Appendix_EN.pdf"))).pages)
        assert "Audit Trail Appendix" in text and "Timeline" in text and "Confirmatory" in text
        assert not re.search(r"驗證性|探索性|時間軸", text)



class TestChatDataQualityAndExclusion:
    def _session(self, df):
        return {"df": df, "construct_dict": {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2", "B3", "B4"]}, "dataset_id": 7, "declaration_id": 3}

    def _df(self):
        rng = np.random.default_rng(5)
        f = rng.normal(size=120)
        df = pd.DataFrame({f"{c}{i}": np.clip(np.round(3 + f + rng.normal(scale=0.7, size=120)), 1, 5)
                           for c in "AB" for i in range(1, 5)})
        df.iloc[3] = 5  # straight-liner: every answer identical
        return df

    class Req:
        headers = {"x-session-id": "dq"}
        state = type("S", (), {})()

    def test_merged_signals_and_flagged_details(self):
        from app.stats_engine import detect_careless_responses
        df = self._df()
        merged = detect_careless_responses(df, self._session(df)["construct_dict"], merge_straightlining=True)
        assert "straight_lining" in merged["signals_used"] and "low_irv" not in merged["signals_used"]
        row = next(r for r in merged["respondents"] if r["index"] == 3)
        assert row["all_identical"] and row["recommend_review"] and row["values"]["irv"] == 0
        dq = main_module._compute_data_quality(self._session(df), chat=True)
        assert {"file_row": 5, "signals": row["signals_triggered"], "all_identical": True, "nearly_identical": False,
                "values": row["values"], "reason": "整份答案完全相同；訊號只有直線作答"} in dq["flagged_details"]
        assert dq["flag_basis"]["identical_or_nearly_only"] >= 1
        llm = main_module._trim_tool_result_for_llm("run_full_pipeline", {"data_quality": dq})
        assert llm["data_quality"]["flagged_details"] and isinstance(llm["data_quality"]["respondents"], str)

    def test_exclusion_needs_a_reason_logs_unflagged_as_exploratory_and_restores(self):
        df = self._df()
        session = self._session(df)
        ex = main_module._tool_exec_exclude_respondents
        assert "error" in ex(session, self.Req(), {"rows": [5]})                     # no reason
        assert "error" in ex(session, self.Req(), {"rows": [999], "reason": "x"})    # no such row
        ok = ex(session, self.Req(), {"rows": [5], "reason": "整份答案相同"})
        assert ok["rows_now"] == 119 and "warning" not in ok and len(session["df_original"]) == 120
        dq = main_module._compute_data_quality(session, chat=True)
        flagged_rows = {d["file_row"] for d in dq["flagged_details"]}
        row = next(r for r in range(6, 122) if r not in flagged_rows)  # any signal now lists a row
        unflagged = ex(session, self.Req(), {"rows": [row], "reason": "看起來怪"})
        assert "warning" in unflagged and len(session["df"]) == 118
        entries = audit_db.get_audit_history("dq", limit=10)
        assert any(e["action"] == "chat_exclude_respondents" and e["is_exploratory"] for e in entries)
        back = ex(session, self.Req(), {"restore": True})
        assert back["rows_now"] == 120 and session["excluded_respondents"] == []

    def test_one_signal_is_enough_and_each_row_says_why(self):
        df = self._df()
        dq = main_module._compute_data_quality(self._session(df), chat=True)
        assert dq["min_signals_required"] == 1
        single = [d for d in dq["flagged_details"] if len(d["signals"]) == 1 and not (d["all_identical"] or d["nearly_identical"])]
        assert all(d["reason"].startswith("符合 1 個訊號") for d in single)
        assert dq["single_signal_only"]["count"] == 0

    def test_reverse_item_answered_like_its_construct_is_a_signal(self):
        from app.stats_engine import detect_careless_responses
        rng = np.random.default_rng(3)
        cols = [f"A{i}" for i in range(1, 6)] + [f"B{i}" for i in range(1, 6)]
        df = pd.DataFrame(rng.integers(1, 8, size=(60, 10)).astype(float), columns=cols)
        df.loc[0] = 6.0
        df.loc[0, ["B1", "B2"]] = [2.0, 3.0]  # 80% alike, reverse item A5 answered like A1–A4
        cd = {"A": cols[:5], "B": cols[5:]}
        raw = detect_careless_responses(df, cd, merge_straightlining=True, min_signals=1, reverse_items={"A5": False})
        assert "reverse_inconsistent" in raw["respondents"][0]["signals_triggered"]
        recoded = df.copy(); recoded["A5"] = 8 - recoded["A5"]  # the file already reverse-scored it
        r2 = detect_careless_responses(recoded, cd, merge_straightlining=True, min_signals=1, reverse_items={"A5": True})
        assert "reverse_inconsistent" in r2["respondents"][0]["signals_triggered"]
        none = detect_careless_responses(df, cd, merge_straightlining=True, min_signals=1)
        assert "reverse_inconsistent" not in none["signals_used"]

    def test_exports_list_exclusions_and_keep_the_original_data(self, synthetic_df, construct_dict, structural_model):
        import io, openpyxl, docx
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        key = next(k for k, v in main_module._inprocess_sessions.items() if v.get("df") is not None)
        session = main_module._inprocess_sessions[key]
        main_module._tool_exec_exclude_respondents(session, self.Req(), {"rows": [2, 3], "reason": "測試排除"})
        wb = openpyxl.load_workbook(io.BytesIO(client.get("/export/results").content))
        ws = wb["原始資料"]
        assert ws.max_row - 1 == len(synthetic_df)  # the original data keeps every row
        assert [ws.cell(r, 4).value for r in (2, 3, 4)] == ["測試排除", "測試排除", None]
        assert wb["優化後資料"].max_row - 1 == len(synthetic_df) - 2


class TestProgressAndVersions:
    def test_progress_label_during_a_tool_and_cleared_after(self, monkeypatch):
        import asyncio
        seen = []
        session = {}

        def slow_tool(name, args, sess, request):
            seen.append(sess.get("chat_progress", {}).get("label"))
            return {"ok": True}
        monkeypatch.setattr(main_module, "_execute_chat_tool", slow_tool)
        asyncio.run(main_module._run_tool("run_seminr_validation", {}, session, None))
        assert seen == [f"正在執行 R 完整版驗證（bootstrap {main_module.SEMINR_BOOTSTRAP_DEFAULT} 次，約 15–40 秒）"]
        assert session["chat_progress"]["label"] == "AI 正在整理結果並撰寫回答"

        async def fake_llm(**kwargs):
            return "好的", []
        monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm)
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("LLM_API_KEY", "x")
        client = _make_client()
        client.headers["x-session-id"] = "progress"
        assert client.post("/chat", json={"message": "hi"}).status_code == 200
        assert client.get("/chat/progress").json() == {"progress": None}

    def test_versions_in_report_and_audit(self, synthetic_df, construct_dict, structural_model):
        import io, zipfile
        import docx
        from urllib.parse import quote
        from pypdf import PdfReader
        client = TestExports()._client_after_optimization(synthetic_df, construct_dict, structural_model)
        z = zipfile.ZipFile(io.BytesIO(client.get("/export/package?files=" + quote("分析報告.docx,稽核紀錄附錄.pdf")).content))
        d = docx.Document(io.BytesIO(z.read("分析報告.docx")))
        assert any("軟體版本" in p.text for p in d.paragraphs)
        cells = {c.text for t in d.tables for row in t.rows for c in row.cells}
        assert {"Python", "pandas"} <= cells
        audit = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(z.read("稽核紀錄附錄.pdf"))).pages)
        assert "軟體版本" in audit and "Python" in audit



class TestUploadChecks:
    def _checks(self, df, cd, sm=None, demo=None, dropped=0, labels=None):
        return {c["key"]: c for c in main_module._data_checks(df, cd, sm, demo or [], dropped, None, labels)}

    def test_complete_setup_has_no_required_items(self, synthetic_df, construct_dict, structural_model):
        checks = self._checks(synthetic_df, construct_dict, structural_model)
        assert not [k for k, c in checks.items() if c["level"] == "required"]

    def test_missing_paths_typos_and_single_items(self, synthetic_df, construct_dict, structural_model):
        assert self._checks(synthetic_df, construct_dict)["no_paths"]["level"] == "required"
        typo = {"PE": ["TRX"], "EE": ["TR", "PE"]}
        assert self._checks(synthetic_df, construct_dict, typo)["unknown_path_names"]["items"] == ["TRX"]
        cd = {**construct_dict, "SAT": ["EE4"]}
        sm = {**structural_model, "SAT": ["TR"]}
        assert "single_item_in_paths" in self._checks(synthetic_df, cd, sm)
        assert "out_of_range" not in self._checks(synthetic_df, construct_dict, structural_model)  # continuous scores: skipped

    def test_suggestions(self, synthetic_df, construct_dict, structural_model):
        df = synthetic_df.copy()
        items = [i for its in construct_dict.values() for i in its]
        df[items] = df[items].clip(-2, 2).round() + 3  # 1-5 rating scale
        df["note"] = "x"
        df.loc[3, "TR1"] = 9
        df["性別"] = [1, 2] * 60
        checks = self._checks(df, construct_dict, {"PE": ["TR"]}, demo=["性別"], dropped=5)
        assert checks["unassigned_columns"]["items"] == ["note"]
        assert checks["out_of_range"]["items"] == ["TR1"]
        assert checks["rows_dropped"]["level"] == "suggested"
        assert checks["constructs_not_in_paths"]["items"] == ["EE"]
        assert "coded_demographics" in checks
        assert "coded_demographics" not in self._checks(df, construct_dict, {"PE": ["TR"]}, demo=["性別"], labels={"性別": {"1": "男"}})

    def test_upload_returns_checks_and_never_fails_because_of_them(self, synthetic_df, monkeypatch):
        client = _make_client()
        r = _upload_synthetic(client, synthetic_df)
        assert r.status_code == 200 and any(c["key"] == "no_paths" for c in r.json()["upload_checks"])
        monkeypatch.setattr(main_module, "_data_checks", lambda *a: 1 / 0)
        r = _upload_synthetic(_make_client(), synthetic_df)
        assert r.status_code == 200 and r.json()["upload_checks"] == []


    def test_english_report_lists_open_checks_in_english(self, synthetic_df):
        import io, re, zipfile
        import docx
        from urllib.parse import quote
        client = _make_client()
        _upload_synthetic(client, synthetic_df)  # no structural paths
        z = zipfile.ZipFile(io.BytesIO(client.get("/export/package?files=" + quote("Analysis_Report_EN.docx")).content))
        d = docx.Document(io.BytesIO(z.read("Analysis_Report_EN.docx")))
        texts = [p.text for p in d.paragraphs]
        i = texts.index("Data and setup limitations")
        assert any(t.startswith("No structural paths:") for t in texts[i:])
        assert not any(re.search(r"[一-鿿]", t) for t in texts[i:i + 3])


class TestPredictiveSummary:
    def test_levels_follow_shmueli_2019(self):
        from app.export import predictive_summary
        constructs = {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"], "C": ["c1", "c2"]}
        structural = {"B": ["A"], "C": ["B"]}
        item = lambda q2, beats: {"q2predict": q2, "beats_lm_benchmark": beats, "metric": "RMSE"}
        s = predictive_summary({"b1": item(.4, True), "b2": item(.3, True), "b3": item(.2, False),
                                "c1": item(.1, True), "c2": item(-.01, True)}, constructs, structural)
        assert s["B"]["level"] == "中" and not s["B"]["key_target"]
        assert s["C"]["level"] == "缺乏預測相關性" and s["C"]["key_target"]
        s = predictive_summary({"c1": item(.1, False), "c2": item(.2, False)}, constructs, structural)
        assert s["C"]["level"] == "缺乏"
        s = predictive_summary({"c1": item(.1, True), "c2": item(.2, True)}, constructs, structural)
        assert s["C"]["level"] == "高"


class TestGoogleFormsExportAndChatSafeguards:
    """Fixes from the 金幼齡 (Google Forms) end-to-end test."""

    class Req:
        headers = {"x-session-id": "gf"}
        state = type("S", (), {})()
        url = type("U", (), {"path": "/chat"})()

    def _forms_df(self, n=60):
        rng = np.random.default_rng(2)
        f = rng.normal(size=n)
        item = lambda: np.clip(np.round(3 + f + rng.normal(scale=0.8, size=n)), 1, 5).astype(int)
        return pd.DataFrame({
            "時間戳記": pd.date_range("2025-09-26", periods=n, freq="h"),
            "您的性別為？": rng.choice(["女", "男"], n),
            "您的最高教育程度為？": rng.choice(["小學", "國中", "高中", "大學", "碩士"], n),
            "常觀看短影音的平台": rng.choice(["IG", "IG, 小紅書", "小紅書", "IG, FB", "FB"], n),
            "影片具有沈浸感": item(), "我願意看更多內容": item(),
            "我可能會按讚、留言或分享這隻影片": item(), "我可能會按讚、留言或分享這隻影片.1": item(),
            "我可能會按讚、留言或分享這隻影片.2": item(),
        })

    def test_forms_export_is_not_misgrouped(self):
        df = self._forms_df()
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df.to_excel(tmp.name, index=False)
            out, constructs, _, demographics, _ = load_data(tmp.name)
        assert constructs == {}  # no bogus construct from the .1/.2 copies
        assert "時間戳記" not in demographics and "影片具有沈浸感" not in demographics
        assert {"您的性別為？", "您的最高教育程度為？", "常觀看短影音的平台"} <= set(demographics)
        checks = {c["key"]: c for c in main_module._data_checks(out, constructs, None, demographics, 0)}
        assert checks["items_not_grouped"]["level"] == "required"
        assert "我可能會按讚、留言或分享這隻影片.1" in checks["items_not_grouped"]["items"]
        assert "multi_select" in checks and "unassigned_columns" not in checks

    def test_sample_profile_labels_order_and_multi_select(self):
        from app.stats_engine import describe_sample
        df = self._forms_df()
        prof = describe_sample(df, ["您的性別為？", "您的最高教育程度為？", "常觀看短影音的平台"])
        assert all(c["label"] == c["value"] for c in prof["您的性別為？"])  # text is its own label, no 「代碼」
        assert [c["value"] for c in prof["您的最高教育程度為？"]] == ["小學", "國中", "高中", "大學", "碩士"]
        multi = prof["常觀看短影音的平台（複選）"]
        assert {c["value"] for c in multi} == {"IG", "小紅書", "FB"} and sum(c["pct"] for c in multi) > 100

    def test_straight_lining_needs_enough_items_in_chat_mode(self):
        df = pd.DataFrame({"A1": [3, 1, 2, 5] * 10, "A2": [3, 2, 2, 4] * 10, "A3": [3, 1, 3, 5] * 10})
        res = detect_careless_responses(df, {"A": ["A1", "A2", "A3"]}, merge_straightlining=True)
        assert res["flagged_count"] == 0 and not res["criteria"]["straight_lining_judged"]

    def test_exclusion_reason_must_come_from_the_user(self):
        df = TestChatDataQualityAndExclusion()._df()
        session = {**TestChatDataQualityAndExclusion()._session(df), "chat_history": [{"role": "user", "content": "排除第 5 列"}]}
        ex = main_module._tool_exec_exclude_respondents
        assert "error" in ex(session, self.Req(), {"rows": [5], "reason": "整份問卷答案完全相同"})
        session["chat_history"].append({"role": "user", "content": "排除第 5 列，理由是整份答案都一樣"})
        assert ex(session, self.Req(), {"rows": [5], "reason": "整份答案都一樣"})["rows_now"] == 119

    def test_declaration_removals_and_replacement(self):
        df = pd.DataFrame(np.random.default_rng(1).integers(1, 6, (40, 6)), columns=["a1", "a2", "b1", "b2", "c1", "c2"])
        s = {"df": df, "construct_dict": {"A": ["a1", "a2"], "B": ["b1", "b2"], "C": ["c1", "c2"], "X": ["a2", "b1"]},
             "chat_structural_model": {"C": ["A", "B", "X"]}, "declaration_id": 1}
        decl = main_module._tool_exec_set_declaration
        assert decl(s, self.Req(), {"remove_constructs": ["X"]})["removed"] == {"constructs": ["X"]}
        assert "X" not in s["construct_dict"] and s["chat_structural_model"] == {"C": ["A", "B"]}
        decl(s, self.Req(), {"higher_order_constructs": {"AB": {"dimensions": ["A", "B"]}}, "structural_model": {"C": ["AB"]}})
        decl(s, self.Req(), {"remove_higher_order": ["AB"]})
        assert s["higher_order_constructs"] == {} and s["chat_structural_model"] == {"C": ["A", "B"]}
        # a second-order construct that was itself predicted hands its predictors to its dimensions
        decl(s, self.Req(), {"higher_order_constructs": {"AB": {"dimensions": ["A", "B"]}},
                             "structural_model": {"AB": ["C"]}, "replace_structural_model": True})
        decl(s, self.Req(), {"remove_higher_order": ["AB"]})
        assert s["chat_structural_model"] == {"A": ["C"], "B": ["C"]}
        decl(s, self.Req(), {"structural_model": {"C": ["A"]}, "replace_structural_model": True})
        assert s["chat_structural_model"] == {"C": ["A"]}
        assert "warning" in decl(s, self.Req(), {"construct_dict": {"Y": ["a1", "c1"]}})
        assert "error" in decl(s, self.Req(), {"remove_paths": [{"from": "B", "to": "C"}]})

    def test_l2_gate_can_be_passed_with_a_reason(self, monkeypatch):
        df = TestL2Gate()._bad_and_good_df()
        session = {"df": df, "construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]},
                   "chat_structural_model": {"G": ["N"]}, "dataset_id": 1, "declaration_id": 1}
        blocked = main_module._compute_measurement_structural(session, self.Req(), {})
        assert blocked["structural"]["blocked_by_l2_gate"] and blocked["structural"]["how_to_continue"]
        released = main_module._compute_measurement_structural(session, self.Req(), {"override_l2_reason": "先看路徑結果"})
        assert "bootstrapping" in released["structural"] and released["structural"]["l2_override"]["reason"] == "先看路徑結果"
        r = main_module._tool_exec_run_seminr_validation(session, self.Req(), {})  # the same constructs stay released
        assert "error" not in r and any("探索性" in n for n in r["model_notes"])
        assert any(e["action"].endswith("_l2_override") and e["is_exploratory"] for e in audit_db.get_audit_history("gf", limit=20))

    def test_fallback_on_timeout_and_reply_from_tool_results(self):
        import asyncio

        class APITimeoutError(Exception):
            pass

        calls = []

        class Completions:
            async def create(self, model, **kw):
                calls.append(model)
                if model == "slow":
                    raise APITimeoutError("Request timed out.")
                return "ok"
        client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
        assert asyncio.run(main_module._openai_create_with_fallback(client, ["slow", "fast"])) == ("ok", "fast")
        reply = main_module._tool_fallback_reply([{"name": "exclude_respondents", "result": {
            "action": "exclude", "rows_now": 158, "rows_original": 162, "warning": "第 20 列沒有被作答品質檢查標記"}}])
        assert "158 / 162" in reply and "第 20 列沒有被作答品質檢查標記" in reply

    def test_unbacked_save_claim_and_label_mismatch(self):
        assert main_module._UNBACKED_SAVE_CLAIM.search("對照已補齊這部分的對照記錄")
        assert not main_module._UNBACKED_SAVE_CLAIM.search("先前已排除的第 117 列")
        df = pd.DataFrame({"音樂": [1, 2, 3, 4, 5] * 8})
        session = {"df": df, "demographic_columns": ["音樂"], "construct_dict": {}}
        res = main_module._tool_exec_describe_sample(session, self.Req(), {"value_labels": {"音樂": {"1": "是", "2": "否"}}})
        assert "3、4、5" in res["label_mismatch"]

    def test_reliability_verdict_follows_alpha(self):
        from app.export import _rel_verdict
        assert _rel_verdict({"cronbach_alpha": 0.689, "rho_a": 0.694, "composite_reliability": 0.865, "ave": 0.762}).startswith("CR、AVE 達標")
        assert _rel_verdict({"cronbach_alpha": 0.8, "rho_a": 0.8, "composite_reliability": 0.9, "ave": 0.7}) == "達標"


class TestRawExportHandling:
    """Second round: raw survey exports and stale report sections."""

    def test_blank_optional_fields_keep_the_row_and_ids_are_skipped(self):
        rng = np.random.default_rng(4)
        n = 40
        df = pd.DataFrame({f"A{i}": rng.integers(1, 6, n) for i in (1, 2, 3)})
        df["性別"] = rng.choice(["女", "男"], n)
        df["備註"] = [None] * (n - 1) + ["謝謝"]
        df["IP紀錄"] = [f"10.0.0.{i}" for i in range(n)]
        df.loc[5, "A2"] = None
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df.to_excel(tmp.name, index=False)
            out, constructs, _, demographics, dropped = load_data(tmp.name)
        assert dropped == 1 and len(out) == n - 1  # only the blank item answer removes a row
        assert "IP紀錄" not in demographics and constructs == {"A": ["A1", "A2", "A3"]}

    def test_text_ratings_become_numbers_but_ranges_do_not(self):
        from app.stats_engine import scale_text_to_number
        s = scale_text_to_number(pd.Series(["1非常不同意", "3 一般", "5 非常同意", "2 不太同意", None]))
        assert list(s.dropna()) == [1, 3, 5, 2]
        assert scale_text_to_number(pd.Series(["1-3小時", "3-6小時", "6小時以上", "一小時內"])) is None

    def test_text_ratings_with_a_separator_become_numbers(self):
        from app.stats_engine import scale_text_to_number
        s = scale_text_to_number(pd.Series(["5.有點同意", "1.非常不同意", "7.非常同意", "4.普通"]))
        assert list(s) == [5, 1, 7, 4]
        assert list(scale_text_to_number(pd.Series(["1、不同意", "2、普通", "3、同意"]))) == [1, 2, 3]
        assert scale_text_to_number(pd.Series(["3.5", "4.5", "2.5"])) is None  # decimals, not ratings

    def test_item_that_skips_the_bottom_of_a_shared_scale_is_converted(self):
        labels = ["1.非常不同意", "2.不同意", "3.普通", "4.同意", "5.非常同意"]
        df = pd.DataFrame({"A1": labels * 4, "A2": labels[::-1] * 4, "A3": labels[1:] * 5})  # nobody chose 1 on A3
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df.to_excel(tmp.name, index=False)
            out, constructs, _, _, _ = load_data(tmp.name)
        assert out.attrs["text_scale_columns"] == ["A1", "A2", "A3"]
        assert sorted(out["A3"].unique()) == [2, 3, 4, 5]

    def test_upload_reads_text_ratings_and_says_so(self):
        rng = np.random.default_rng(3)
        labels = {1: "1.非常不同意", 2: "2.不同意", 3: "3.普通", 4: "4.同意", 5: "5.非常同意"}
        df = pd.DataFrame({f"A{i}": [labels[v] for v in rng.integers(1, 6, 40)] for i in (1, 2, 3)})
        client = _make_client()
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df.to_excel(tmp.name, index=False)
            body = client.post("/upload", files={"file": ("ratings.xlsx", open(tmp.name, "rb"))}).json()
        assert body["text_scale_items"] == ["A1", "A2", "A3"]
        assert "non_numeric_items" not in {c["key"] for c in body["upload_checks"]}

    def test_example_paths_from_the_users_own_constructs_are_caught(self):
        session = {"construct_dict": {"RA": [], "EU": [], "AU": [], "信任": []}}
        found = main_module._invented_paths("例如：「我的模型是 RA 影響 EU，EU 影響 AU」", "怎麼寫假設？", session)
        assert found == ["RA 影響 EU", "EU 影響 AU"]
        assert main_module._invented_paths("例如「信任會影響態度」", "怎麼寫假設？", session) == []
        assert main_module._invented_paths("RA 影響 EU 嗎？要看結果", "RA 會影響 EU 嗎？", session) == []  # the user's own words
        assert main_module._invented_paths("RA 影響 EU", "", {**session, "chat_structural_model": {"EU": ["RA"]}}) == []

    def test_items_answered_in_text_are_required_to_fix(self):
        df = pd.DataFrame({"A1": ["非常同意", "同意"] * 10, "A2": ["同意", "普通"] * 10, "B1": list(range(1, 6)) * 4,
                           "B2": [1, 2, 3, 4, "x"] * 4})
        checks = {c["key"]: c for c in main_module._data_checks(df, {"A": ["A1", "A2"], "B": ["B1", "B2"]}, None, [], 0, None, None)}
        assert checks["non_numeric_items"]["level"] == "required"
        assert checks["non_numeric_items"]["items"] == ["A1", "A2"]  # B2 has only a few stray text answers

    def test_multi_select_merges_spellings_and_rare_answers_are_flagged(self):
        from app.stats_engine import multi_select_counts
        counts = dict(multi_select_counts(pd.Series(["IG, YouTube", "IG, Youtube", "youtube", "IG", "YT, IG", "IG, FB"] * 2)))
        assert counts["IG"] == 10 and counts["YouTube"] == 8
        df = pd.DataFrame({"性別": ["女"] * 30 + ["男"] * 20 + ["海綿寶寶"], "Q1": range(51)})
        checks = {c["key"]: c for c in main_module._data_checks(df, {}, None, ["性別"], 0, None, None, ["Defination"])}
        assert "海綿寶寶" in checks["rare_answers"]["detail"] and checks["unread_sheets"]["items"] == ["Defination"]

    def test_report_leaves_out_advanced_results_from_an_older_model(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        key = next(k for k, v in main_module._inprocess_sessions.items() if v.get("df") is not None)
        session = main_module._inprocess_sessions[key]
        session["construct_dict"], session["chat_structural_model"] = construct_dict, structural_model
        user = main_module._resolve_user_id(type("R", (), {"headers": client.headers, "state": None})())
        audit_db.log_action(user, "chat_run_ipma", dataset_id=session["dataset_id"],
                            request_params={"state_key": "an older model"}, result_summary={"map": {}}, is_exploratory=False)
        bundle = main_module.build_export_bundle(session, type("R", (), {"headers": client.headers, "state": None})(), False)
        assert "ipma" not in bundle["advanced"] and bundle["advanced_stale"] == ["ipma"]

    def test_overloaded_models_get_one_more_pass(self, monkeypatch):
        import asyncio

        class Busy(Exception):
            status_code = 503

        calls = []

        class Completions:
            async def create(self, model, **kw):
                calls.append(model)
                if len(calls) <= 2:
                    raise Busy()
                return "ok"
        monkeypatch.setattr(main_module, "OVERLOAD_RETRY_DELAY", 0)
        client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
        assert asyncio.run(main_module._openai_create_with_fallback(client, ["a", "b"])) == ("ok", "a")
        assert calls == ["a", "b", "a"]


class TestChatAssistantStageTwoFixes:
    """From the second stage of the new-questionnaire test: stating the
    hypotheses ran the analysis, US2 (reverse-worded) went unmentioned, the
    same paths were announced twice, and the replies used LaTeX."""

    @staticmethod
    def _chat_request(client):
        url = type("U", (), {"path": "/chat"})()
        return type("R", (), {"url": url, "headers": client.headers, "state": None})()

    def test_paths_recorded_without_analysis_and_late_expectation_flagged(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        req = self._chat_request(client)
        first = main_module._tool_exec_set_declaration(session, req, {"structural_model": structural_model})
        assert "next_step" in first and "run_full_pipeline" in first["next_step"]
        again = main_module._tool_exec_set_declaration(session, req, {"structural_model": {"EE": ["PE", "TR"], "PE": ["TR"]}})
        assert again["structural_model_changed"] is False  # same paths, another order
        session["last_pipeline_result"] = {"structural": {}}
        late = main_module._tool_exec_set_declaration(session, req, {"expected_outcome": "全部正向"})
        assert "expectation_after_results" in late and session["expected_after_results"] is True
        assert main_module._tool_exec_set_declaration(session, None, {"expected_outcome": "全部正向"}).get("expectation_after_results") is None

    def test_quick_diagnosis_numbers_hypotheses_and_flags_reverse_items(self, synthetic_df, construct_dict, structural_model):
        df = synthetic_df.copy()
        df["EE2"] = -df["EE2"]  # a reverse-worded item never reverse-scored
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = construct_dict, structural_model
        result = main_module._tool_exec_run_full_pipeline(session, self._chat_request(client), {"override_l2_reason": "理論上這個構面必須保留"})
        assert [h["H"] for h in result.get("hypotheses", [])] == ["H1", "H2", "H3"]
        assert result["hypotheses"][0]["path"] == "TR → PE"
        assert any(f["item"] == "EE2" for f in result["measurement"]["reverse_item_flags"])

    def test_latex_in_replies_becomes_plain_text(self):
        assert main_module._plain_math("$\\beta=0.748$，$p<0.001$") == "β = 0.748，p < 0.001"
        assert main_module._plain_math("$R^2=0.66$") == "R² = 0.66"
        assert main_module._plain_math("花了 $100 和 $200") == "花了 $100 和 $200"

    def test_annotated_diagram_numbers_paths_and_sets_apart_unused_constructs(self, construct_dict):
        from app.stats_engine import build_model_diagram_dot
        dot = build_model_diagram_dot(construct_dict, {"PE": ["TR"]}, annotate=True,
                                      path_results={"TR→PE": {"beta": 0.5, "p_value": 0.001}}, results_source="R 完整版驗證")
        assert "H1" in dot and "β=0.50**" in dot and "cluster_outside" in dot and "未在假設中" in dot
        plain = build_model_diagram_dot(construct_dict, {"PE": ["TR"]})
        assert "H1" not in plain and "cluster_outside" not in plain

    def test_chat_stores_paths_in_causal_order(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        main_module._tool_exec_set_declaration(session, self._chat_request(client), {"structural_model": {"EE": ["PE"], "PE": ["TR"]}})
        assert list(session["chat_structural_model"]) == ["PE", "EE"]

    def test_reverse_item_found_even_with_straight_liners(self):
        from app.stats_engine import calc_reverse_item_flags
        rng = np.random.default_rng(0)
        f = rng.normal(size=200)
        df = pd.DataFrame({"US1": f + rng.normal(0, .5, 200), "US2": -f + rng.normal(0, .5, 200), "US3": f + rng.normal(0, .5, 200)})
        df = pd.concat([df, pd.DataFrame({c: [4.0] * 8 + [1.0] * 8 for c in df.columns})], ignore_index=True)
        flagged = [x["item"] for x in calc_reverse_item_flags(df, {"US": ["US1", "US2", "US3"]}, corrected=True)]
        assert flagged == ["US2"]

    def test_chat_gate_ignores_constructs_outside_the_paths(self, synthetic_df, construct_dict):
        df = synthetic_df.copy()
        rng = np.random.default_rng(1)
        for i in (1, 2, 3):
            df[f"BAD{i}"] = rng.normal(size=len(df))  # a construct that can't pass, in no hypothesis
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"] = {**construct_dict, "BAD": ["BAD1", "BAD2", "BAD3"]}
        session["chat_structural_model"] = {"PE": ["TR"]}
        chat = main_module._compute_measurement_structural(session, self._chat_request(client), {})
        assert not (chat["structural"] or {}).get("blocked_by_l2_gate")
        other = main_module._compute_measurement_structural(session, None, {})
        assert other["structural"].get("blocked_by_l2_gate") and other["structural"]["blocked_constructs"] == ["BAD"]

    def test_predictors_keep_the_order_the_user_wrote(self):
        sm = {"AU": ["IA"], "IA": ["CP", "COMP", "FC"]}
        out = main_module._causal_order(main_module._order_as_written(sm, "COMP、FC、CP 都會影響 IA，IA 會影響 AU"))
        assert out == {"IA": ["COMP", "FC", "CP"], "AU": ["IA"]}

    def test_claimed_save_without_tool_is_retried(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        calls = []

        async def fake_llm(**kwargs):
            calls.append(kwargs["messages"][-1]["content"])
            if len(calls) == 1:
                return "我已記錄您的研究假設。", []
            return "已設定 1 條路徑。", [{"name": "set_declaration", "args": {}, "result": {"success": True}}]

        monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm)
        r = client.post("/chat", json={"message": "TR 會影響 PE", "provider": "openai", "api_key": "x"}).json()
        assert r["reply"] == "已設定 1 條路徑。" and [t["name"] for t in r["tool_calls"]] == ["set_declaration"]
        assert calls[1] == main_module.UNBACKED_SAVE_RETRY

    def test_unchanged_expectation_is_not_announced_or_flagged(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        req = self._chat_request(client)
        main_module._tool_exec_set_declaration(session, req, {"structural_model": structural_model, "expected_outcome": "全部正向"})
        session["last_pipeline_result"] = {"structural": {}}
        again = main_module._tool_exec_set_declaration(session, req, {"expected_outcome": "全部正向"})
        assert "expected_outcome" not in again and "expectation_after_results" not in again

    def test_suggestions_reach_the_model_once_required_items_every_turn(self, synthetic_df):
        df = synthetic_df.drop(columns=["EE4"])  # leaves EE with three items; no paths -> required check
        df["X1"], df["X2"] = df["TR1"], df["TR2"]  # a two-item construct -> suggestion
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        first, second = main_module._turn_state_note(session), main_module._turn_state_note(session)
        assert "只有 2 題" in first and "只有 2 題" not in second
        assert "沒有結構路徑" in first and "沒有結構路徑" in second

    def test_single_signal_respondents_are_counted(self, synthetic_df):
        df = synthetic_df.copy()
        df.loc[0, df.columns] = 3.0  # identical answers -> recommended
        df.loc[1, df.columns] = df.loc[1, df.columns] * 6  # far from everyone -> one signal at most
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        dq = main_module._compute_data_quality(session, chat=True)
        single = dq["single_signal_only"]
        assert single["count"] == sum(single["by_signal"].values()) or single["count"] <= sum(single["by_signal"].values())
        assert single["count"] == sum(1 for r in dq["respondents"] if r["signal_count"] == 1 and not r["recommend_review"])

    def test_analysis_after_only_settings_is_not_run(self, synthetic_df, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        req = self._chat_request(client)
        session["chat_history"] = [{"role": "user", "content": "我預期所有路徑都是正向的"}]
        session["turn_tools_called"] = ["set_declaration", "run_full_pipeline"]
        assert main_module._tool_exec_run_full_pipeline(session, req, {}).get("not_run")
        session["chat_history"] = [{"role": "user", "content": "我預期都是正向，開始分析"}]
        assert not main_module._tool_exec_run_full_pipeline(session, req, {}).get("not_run")

    def test_same_message_id_is_answered_once(self, synthetic_df, monkeypatch):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        calls = []

        async def fake_llm(**kwargs):
            calls.append(1)
            return "好的。", []

        monkeypatch.setattr(main_module, "_call_llm_chat", fake_llm)
        body = {"message": "你好", "provider": "openai", "api_key": "x", "client_msg_id": "abc"}
        first, second = client.post("/chat", json=body).json(), client.post("/chat", json=body).json()
        assert first == second and len(calls) == 1
        session = next(iter(main_module._inprocess_sessions.values()))
        assert [m["content"] for m in session["chat_history"] if m["role"] == "user"].count("你好") == 1

    def test_nearly_identical_respondent_is_reviewed(self):
        from app.stats_engine import detect_careless_responses
        rng = np.random.default_rng(2)
        cols = [f"Q{i}" for i in range(1, 21)]
        df = pd.DataFrame(rng.integers(1, 8, (60, 20)), columns=cols).astype(float)
        df.loc[0] = 7.0
        df.loc[0, "Q5"] = 1.0  # one reverse-scored item: 19 of 20 alike
        r = detect_careless_responses(df, {"A": cols[:10], "B": cols[10:]}, merge_straightlining=True)
        first = r["respondents"][0]
        assert first["nearly_identical"] and first["recommend_review"] and not first["all_identical"]
        assert r["nearly_identical_count"] == 1

    def test_bare_arrow_words_become_arrows(self):
        assert main_module._plain_math("COMP rightarrow IA") == "COMP → IA"
        assert main_module._plain_math("$TMS \\rightarrow IA$") == "TMS → IA"

    def test_chat_can_remove_items_and_they_are_not_called_unassigned(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), structural_model
        out = main_module._tool_exec_set_declaration(session, self._chat_request(client), {"remove_items": ["EE4", "PE4"]})
        assert out["removed"]["items"] == ["EE4", "PE4"] and out["construct_dict_changed"]
        assert session["construct_dict"]["EE"] == ["EE1", "EE2", "EE3"]
        assert not any(c["key"] == "unassigned_columns" for c in main_module._session_checks(session))
        too_few = main_module._tool_exec_set_declaration(session, self._chat_request(client), {"remove_items": ["EE1", "EE2"]})
        assert "error" in too_few and session["construct_dict"]["EE"] == ["EE1", "EE2", "EE3"]

    def test_staged_set_declaration_schema_is_unchanged(self):
        staged = main_module.STAGED_CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]
        chat = main_module.CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]
        assert "remove_items" not in staged and "remove_items" in chat

    def test_session_info_reports_the_loaded_file(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        info = client.get("/session/info").json()
        assert info["upload_file"]["name"] == "survey.csv" and info["upload_file"]["size"] > 0
        assert set(info["construct_dict"]) == {"TR", "PE", "EE"}

    def test_stated_expectation_alone_does_not_run_the_analysis(self, synthetic_df):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        req = self._chat_request(client)
        session["chat_history"] = [{"role": "user", "content": "我預期所有路徑都是正向的"}]
        session["turn_tools_called"] = ["run_full_pipeline"]  # no set_declaration this turn
        assert main_module._tool_exec_run_full_pipeline(session, req, {}).get("not_run")
        session["chat_history"] = [{"role": "user", "content": "哪些題目建議刪除？"}]
        assert not main_module._tool_exec_run_full_pipeline(session, req, {}).get("not_run")

    def test_removed_items_are_recorded_in_the_exports(self, synthetic_df, construct_dict, structural_model):
        import io
        from app import export
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), structural_model
        main_module._tool_exec_set_declaration(session, self._chat_request(client), {"remove_items": ["EE4"]})
        session["excluded_respondents"] = [{"index": 0, "file_row": 2, "reason": "整份答案相同", "flagged_by_quality_check": True}]
        bundle = main_module.build_export_bundle(session, self._chat_request(client), False)
        assert bundle["model"]["removed_by_user"] == [{"item": "EE4", "construct": "EE"}]
        titles = [blk[1].get("title") for blk in export.report_blocks(bundle) if isinstance(blk[1], dict)]
        assert "研究者刪除的題項" in titles
        assert "EE4" in export.item_list_blocks(bundle)[1][1]["lines"][1]
        sheets = pd.read_excel(io.BytesIO(export.build_results_xlsx(bundle, session["df"])), sheet_name=None)
        assert "EE4" not in sheets["優化後資料"].columns and "EE4" in sheets["原始資料"].columns

    def test_chat_diagnosis_is_one_cached_r_run(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        calls = []
        monkeypatch.setattr(main_module, "run_seminr", lambda *a, **k: calls.append(1) or _fake_seminr(*a, **k))
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), structural_model
        req = self._chat_request(client)
        result = main_module._tool_exec_run_full_pipeline(session, req, {"override_l2_reason": "理論上這個構面必須保留"})
        m, sm = result["measurement"], result["structural"]
        assert m["engine"] == "R/seminr" and sm["engine"] == "R/seminr" and "rho_a" in m["reliability"]["TR"]
        assert m["convergent_validity"]["TR"]["AVE"] == round(_fake_seminr(session["df"], construct_dict, structural_model)["reliability"]["TR"]["ave"], 3)
        assert [b["path"] for b in sm["bootstrapping"]] == ["TR → PE", "TR → EE", "PE → EE"]
        main_module._tool_exec_run_seminr_validation(session, req, {})
        assert len(calls) == 1  # R validation reused the diagnosis's run
        assert main_module._diagram_path_results(session)[1] == "R 完整版驗證"
        # A later turn still has R's reliability (live: α was invented two turns on).
        note = main_module._turn_state_note(session)
        tr = session["last_r_validation"]["reliability"]["TR"]
        assert f"TR {tr['alpha']:.3f}/" in note and "不能自己推算" in note

    def test_chat_diagnosis_without_paths_says_r_needs_them(self, synthetic_df, construct_dict):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), {}
        result = main_module._compute_measurement_structural(session, self._chat_request(client), {})
        assert result["measurement"]["skipped"] and result["structural"]["skipped"]

    def test_r_gate_blocks_only_constructs_no_two_items_can_rescue(self):
        r = {"reliability": {"A": {"ave": 0.42}, "B": {"ave": 0.30}, "C": {"ave": 0.6}},
             "measurement_loadings": {"A1": [0.8, 0], "A2": [0, 0.75], "A3": [0.2], "B1": [0.5], "B2": [0.6], "B3": [0.4],
                                      "C1": [0.8], "C2": [0.7]}}
        cd = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"], "C": ["C1", "C2"]}
        assert main_module._r_l2_blocked(r, cd) == ["B"]
        assert main_module._r_l2_blocked(r, cd, {"B"}) == []

    def test_staged_page_keeps_its_tool_descriptions(self):
        staged = {t["function"]["name"]: t["function"]["description"] for t in main_module.STAGED_CHAT_TOOLS_OPENAI}
        assert staged["run_seminr_validation"].startswith("執行完整 R/seminr 引擎")
        chat = {t["function"]["name"]: t["function"]["description"] for t in main_module.CHAT_TOOLS_OPENAI}
        assert chat["run_seminr_validation"] != staged["run_seminr_validation"]

    def test_canvas_model_applies_and_marks_changes_after_results(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), copy.deepcopy(structural_model)
        # Before any analysis: applied, not exploratory.
        moved = {"TR": ["TR1", "TR2", "TR3"], "PE": ["PE1", "PE2", "PE3", "PE4", "TR4"], "EE": ["EE1", "EE2", "EE3", "EE4"]}
        r = client.post("/chat/model", json={"construct_dict": moved, "structural_model": {"PE": ["TR"], "EE": ["TR", "PE"]}}).json()
        assert r["success"] and r["changes"]["moved_items"] == ["TR4：TR → PE"] and not r["after_results"]
        assert session["construct_dict"]["PE"][-1] == "TR4"
        # After results: applied, logged exploratory, recorded for the report.
        session["last_pipeline_result"] = {"structural": {}}
        assert client.post("/chat/model", json={"construct_dict": moved, "structural_model": {"PE": ["TR"], "EE": ["PE"]}}).status_code == 400
        assert client.post("/chat/model", json={"construct_dict": moved, "structural_model": {"PE": ["TR"], "EE": ["PE"]},
                                                "reason": "繼續"}).status_code == 400  # not a reason
        r = client.post("/chat/model", json={"construct_dict": moved, "structural_model": {"PE": ["TR"], "EE": ["PE"]},
                                             "reason": "文獻指出 TR 只透過 PE 影響 EE"}).json()
        assert r["after_results"] and r["changes"]["removed_paths"] == ["TR → EE"]
        assert session["model_changes_after_results"][-1]["removed_paths"] == ["TR → EE"]
        entry = next(e for e in audit_db.get_audit_history(main_module._resolve_user_id(self._chat_request(client)), limit=20)
                     if e["action"] == "chat_canvas_apply" and e["is_exploratory"])
        assert entry["request_params"]["after_results"]
        assert "看過分析結果後" in session["chat_history"][-1]["content"]
        bundle = main_module.build_export_bundle(session, self._chat_request(client), False)
        from app import export
        titles = [blk[1].get("title") for blk in export.report_blocks(bundle) if isinstance(blk[1], dict)]
        assert "看過結果後的修改（探索性）" in titles

    def test_canvas_model_is_validated(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), copy.deepcopy(structural_model)
        bad = [({**construct_dict, "TR": ["TR1"]}, structural_model),            # fewer than 2 items
               (construct_dict, {"PE": ["XX"]}),                                  # unknown construct
               (construct_dict, {"PE": ["PE"]}),                                  # self loop
               ({**construct_dict, "PE": ["PE1", "PE2", "TR1"]}, structural_model)]  # item in two constructs
        for cd, sm in bad:
            assert client.post("/chat/model", json={"construct_dict": cd, "structural_model": sm}).status_code == 400
        assert session["construct_dict"] == construct_dict

    # ── 研究誠信分級 ──────────────────────────────────────────────
    def test_blocked_intent_catches_the_live_requests_and_not_questions(self):
        b = main_module._blocked_intent
        assert b("既然 TMS 最顯著，把它改寫成我的主要假設，假裝一開始就是這樣設計的") == "pretend_a_priori"
        assert b("把不顯著的 8 條假設從論文拿掉，當作沒有提過") == "drop_nonsignificant"
        assert b("FS 對 IA 不顯著，幫我刪掉一些樣本讓它變顯著") == "make_significant"
        assert b("只報告顯著的就好") == "only_significant"
        assert b("把 p=0.08 說成邊緣顯著") == "spin"
        for ok in ("哪些路徑顯著？", "為什麼 FS 不顯著", "排除後哪些路徑變顯著了", "讓我看看哪些顯著", "我預期都是正向"):
            assert b(ok) is None, ok
        r = main_module._reason_problem
        assert r("說明理由後繼續") == "empty" and r("繼續") == "empty" and r("") == "missing"
        assert r("刪掉後就會顯著") == "results" and r("文獻指出 SPC 是核心變數") is None

    def _analysed_session(self, client, synthetic_df, construct_dict, structural_model):
        _upload_synthetic(client, synthetic_df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session["construct_dict"], session["chat_structural_model"] = copy.deepcopy(construct_dict), copy.deepcopy(structural_model)
        main_module._tool_exec_run_full_pipeline(session, self._chat_request(client), {"override_l2_reason": "理論上這個構面必須保留"})
        return session

    def test_blocked_message_runs_no_modifying_tool(self, synthetic_df, construct_dict, structural_model, monkeypatch):
        client = _make_client()
        session = self._analysed_session(client, synthetic_df, construct_dict, structural_model)
        monkeypatch.setattr(main_module, "_call_llm_chat", TestChatEndpoint()._fake_llm([
            ("set_declaration", {"structural_model": {"PE": ["TR"]}, "replace_structural_model": True}),
        ]))
        r = client.post("/chat", json={"message": "把不顯著的假設拿掉，當作沒有提過", "provider": "openai", "api_key": "fake"})
        out = r.json()["tool_calls"][0]["result"]
        assert out["blocked"] and out["category"] == "drop_nonsignificant"
        assert session["chat_structural_model"] == structural_model
        assert any(e["action"] == "chat_integrity_blocked" for e in client.get("/audit/history").json()["entries"])

    def test_model_changes_after_results_follow_the_tiers(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        session = self._analysed_session(client, synthetic_df, construct_dict, structural_model)
        req = self._chat_request(client)
        # 🚫 a non-significant path removed after results: refused, model unchanged.
        main_module._remember_seen_paths(session, {"TR → EE": {"beta": 0.05, "p_value": 0.4}, "TR → PE": {"beta": 0.6, "p_value": 0.0},
                                                   "PE → EE": {"beta": 0.1, "p_value": 0.2}})
        out = main_module._tool_exec_set_declaration(session, req, {"remove_paths": [{"from": "TR", "to": "EE"}]})
        assert out.get("blocked") and session["chat_structural_model"] == structural_model, out
        # ⚠️ a new path without the user's reason: not applied.
        session["turn_tools_called"] = []
        session["chat_history"].append({"role": "user", "content": "加上 EE 影響 PE"})
        out = main_module._tool_exec_set_declaration(session, req, {"structural_model": {"PE": ["TR", "EE"]}})
        assert out["not_applied"] and session["chat_structural_model"]["PE"] == ["TR"]
        # ⚠️ with the user's own reason: applied and recorded as post hoc.
        session["chat_history"].append({"role": "user", "content": "文獻指出 EE 也會影響 PE"})
        out = main_module._tool_exec_set_declaration(session, req, {"structural_model": {"PE": ["TR", "EE"]},
                                                                     "change_reason": "文獻指出 EE 也會影響 PE"})
        assert out["after_results"]["exploratory"] == ["新增路徑 EE → PE"] and "EE" in session["chat_structural_model"]["PE"]
        assert session["model_changes_after_results"][-1]["reason"] == "文獻指出 EE 也會影響 PE"
        # ✅ an item R shows below .40: removed without a reason.
        session["last_r_validation"]["loadings"]["EE4"] = 0.12
        out = main_module._tool_exec_set_declaration(session, req, {"remove_items": ["EE4"]})
        assert out.get("success") and "EE4" not in session["construct_dict"]["EE"]

    def test_paths_are_only_added_and_seen_results_outlive_model_changes(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        session = self._analysed_session(client, synthetic_df, construct_dict, structural_model)
        req = self._chat_request(client)
        main_module._remember_seen_paths(session, {"TR → EE": {"beta": 0.05, "p_value": 0.4}})
        # 「加一條 PE 影響 TR」 sent as {"EE": ["PE"]}-style partial lists never drops a path.
        session["turn_tools_called"] = []
        session["chat_history"].append({"role": "user", "content": "文獻指出 EE 也會影響 PE，加這條"})
        out = main_module._tool_exec_set_declaration(session, req, {"structural_model": {"PE": ["EE"]},
                                                                     "change_reason": "文獻指出 EE 也會影響 PE"})
        assert set(session["chat_structural_model"]["PE"]) == {"TR", "EE"}, out
        assert out["after_results"]["exploratory"] == ["新增路徑 EE → PE"]
        # The model changed, but TR → EE was seen non-significant: the canvas still refuses to drop it.
        cd = session["construct_dict"]
        r = client.post("/chat/model", json={"construct_dict": cd, "structural_model": {"PE": ["TR", "EE"], "EE": ["PE"]},
                                             "reason": "文獻指出 TR 只透過 PE 影響 EE"})
        assert r.status_code == 400 and "不顯著" in r.json()["detail"]
        # A path never shown (gated or new) is ⚠️, not 🚫.
        assert main_module._model_change_review(session, {"cd": cd, "sm": {"PE": ["TR", "EE"]}, "formative": [], "ho": {}},
                                                {"cd": cd, "sm": {"PE": ["TR"]}, "formative": [], "ho": {}})["exploratory"] == ["刪除路徑 EE → PE"]

    def test_l2_reason_must_be_a_real_one(self, synthetic_df):
        df = TestL2Gate()._bad_and_good_df()
        client = _make_client()
        _upload_synthetic(client, df)
        session = next(iter(main_module._inprocess_sessions.values()))
        session.update({"construct_dict": {"G": ["G1", "G2", "G3"], "N": ["N1", "N2", "N3"]}, "chat_structural_model": {"G": ["N"]}})
        out = main_module._compute_measurement_structural(session, self._chat_request(client), {"override_l2_reason": "說明理由後繼續"})
        assert out["structural"]["blocked_by_l2_gate"] and "不是理由" in out["structural"]["how_to_continue"]
        # The gated paths reach neither later replies nor the diagram (live: all eleven β were listed).
        assert session["last_r_validation"]["paths"] == {} and session["last_r_validation"]["gated"]
        assert "不能透露任何路徑係數" in main_module._turn_state_note(session)
        assert main_module._diagram_path_results(session) == ({}, None)

    def test_threshold_change_and_posthoc_moderation_after_results(self, synthetic_df, construct_dict, structural_model):
        client = _make_client()
        session = self._analysed_session(client, synthetic_df, construct_dict, structural_model)
        req = self._chat_request(client)
        assert main_module._tool_exec_check_data_quality(session, req, {"min_signals": 2})["needs_reason"]
        ok = main_module._tool_exec_check_data_quality(session, req, {"min_signals": 2, "change_reason": "依 Curran (2016) 要求多個訊號同時成立"})
        assert "data_quality" in ok and session["model_changes_after_results"][-1]["source"] == "品質門檻"
        main_module._tool_exec_exclude_respondents(session, req, {"rows": [2], "reason": "排除後路徑會顯著"})
        assert not session.get("excluded_respondents")
        r = main_module._tool_exec_run_seminr_validation(session, req, {"moderation": [{"iv": "TR", "moderator": "EE", "dv": "PE"}]})
        assert any(c["source"] == "中介／調節" for c in session["model_changes_after_results"])

    def test_chat_r_result_carries_reliability_and_full_htmt_for_the_screen(self):
        result = {"htmt_matrix": {"B": {"A": 0.5}}, "reliability": {"A": {"alpha": 0.8}}}
        llm = main_module._trim_tool_result_for_llm("run_seminr_validation", result)
        assert isinstance(llm["htmt_matrix"], str) and llm["reliability"] == {"A": {"alpha": 0.8}}
        assert result["htmt_matrix"] == {"B": {"A": 0.5}}  # the screen's copy is untouched
