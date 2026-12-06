# -*- coding: utf-8 -*-
"""
R Bridge for the Survey Analysis Assistant.

Currently used for Stage 1 EFA + Parallel Analysis via Rscript.
Callers should not import R-specific exceptions outside this module.
"""

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Optional


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_WRAPPER = os.path.join(REPO_ROOT, "r", "efa_wrapper.R")
R_SEMINR_WRAPPER = os.path.join(REPO_ROOT, "r", "seminr_wrapper.R")


class RBridgeError(Exception):
    status_code = 500


class RNotAvailableError(RBridgeError):
    status_code = 501


def _find_rscript() -> str:
    for candidate in ["Rscript", "rscript"]:
        path = shutil.which(candidate)
        if path:
            return path
    return ""


def _run_r_command(cmd: list) -> dict:
    rscript = _find_rscript()
    if not rscript:
        return {
            "returncode": 501,
            "stdout": "",
            "stderr": "Rscript not available",
        }
    proc = subprocess.run([rscript] + cmd[1:], capture_output=True, text=True)
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def run_efa(df, max_factors: int = 10, n_factors: Optional[int] = None, items_chosen: bool = False) -> Dict[str, Any]:
    """
    Run full-item EFA + Parallel Analysis through R.

    n_factors overrides the parallel-analysis suggestion. items_chosen: the
    caller passes only item columns, so R keeps every numeric column.

    Returns parsed JSON payload from efa_wrapper.R.
    """
    if not os.path.exists(R_WRAPPER):
        raise RBridgeError(f"R wrapper not found at {R_WRAPPER}")

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp_csv, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_json:
        try:
            df.to_csv(tmp_csv.name, index=False)
            cmd = [_find_rscript(), R_WRAPPER, tmp_csv.name, tmp_json.name, str(int(max_factors)),
                   "NA" if n_factors is None else str(int(n_factors))] + (["all"] if items_chosen else [])
            proc = _run_r_command(cmd)
            payload_path = tmp_json.name
            csv_path = tmp_csv.name
        finally:
            pass

    try:
        if not os.path.exists(payload_path):
            raise RBridgeError(f"R did not write output JSON. stderr={proc.get('stderr', '')[-800:]}")
        with open(payload_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "error" in data:
            raise RBridgeError(data["error"])
        return data
    except json.JSONDecodeError as e:
        raise RBridgeError(f"Invalid R output JSON: {e}; stderr={proc.get('stderr', '')[-400:]}")
    finally:
        for p in (payload_path, csv_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def run_parallel_only(df, max_factors: int = 10) -> Dict[str, Any]:
    """
    Lightweight parallel-analysis only endpoint is not separately implemented
    in the R wrapper. This function just calls run_efa; frontend should use
    par_suggest alone if only that value is needed.
    """
    return run_efa(df, max_factors=max_factors)


def run_seminr(
    df, measurement: Dict[str, list], structural: Dict[str, list], bootstrap: int = 200,
    mediation: Optional[list] = None, moderation: Optional[list] = None,
    formative_constructs: Optional[list] = None, higher_order: Optional[Dict[str, dict]] = None,
) -> Dict[str, Any]:
    """
    Run full PLS-SEM via R seminr:
    - measurement loadings
    - reliability (alpha, rhoA, CR, AVE)
    - path coefficients + significance
    - R^2 / VIF
    - mediation: optional list of {"from": str, "through": [str, ...], "to": str}
      specific-indirect-effect requests, computed on the same bootstrapped
      model (no extra bootstrap run) via seminr's specific_effect_significance().
    - moderation: optional list of {"iv": str, "moderator": str, "dv": str}
      interaction requests, via seminr's interaction_term(). Unlike mediation,
      each one re-estimates and re-bootstraps its own augmented model (the
      interaction term must exist at estimation time), so this is the most
      expensive of the seminr-backed features -- avoid requesting many at once.
    - formative_constructs: optional list of construct names to estimate with
      regression (mode_B) weights instead of the default correlation
      (mode_A/reflective) weights. AVE/alpha don't apply to these; the
      response's `weights` (outer weight significance) and
      `validity.vif_items` (indicator collinearity) are the formative-
      appropriate numbers instead.
    - higher_order: optional {construct_name: {"dimensions": [c1, c2, ...],
      "formative": bool}} -- builds a second-order construct from first-order
      constructs already declared in `measurement`, via seminr's
      higher_composite(..., method=two_stage). "formative": true estimates
      the dimensions with regression (mode_B) weights; default/false uses
      correlation (mode_A) weights. That construct's reliability/weights in
      the response describe the relationship BETWEEN DIMENSIONS, not raw
      items -- a different thing than every other construct in the same
      response. Q2predict is not defined for higher-order models (seminr has
      no published procedure for it) and is silently omitted rather than
      computed incorrectly, same as any other predict_pls failure.
    """
    if not os.path.exists(R_SEMINR_WRAPPER):
        raise RBridgeError(f"seminr wrapper not found at {R_SEMINR_WRAPPER}")

    spec = {"measurement": measurement, "structural": structural}

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp_csv, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_spec, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_out:
        try:
            df.to_csv(tmp_csv.name, index=False)
            with open(tmp_spec.name, "w", encoding="utf-8") as f:
                json.dump(spec, f, ensure_ascii=False)
            cmd = [
                _find_rscript(), R_SEMINR_WRAPPER, tmp_csv.name, tmp_out.name, tmp_spec.name, str(int(bootstrap)),
                json.dumps(mediation or [], ensure_ascii=False),
                json.dumps(moderation or [], ensure_ascii=False),
                json.dumps(formative_constructs or [], ensure_ascii=False),
                json.dumps(higher_order or {}, ensure_ascii=False),
            ]
            proc = _run_r_command(cmd)
            payload_path = tmp_out.name
        finally:
            pass

    try:
        if not os.path.exists(payload_path):
            raise RBridgeError(f"seminr R did not write output JSON. stderr={proc.get('stderr', '')[-800:]}")
        with open(payload_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("error"):
            raise RBridgeError(data["error"])
        return data
    finally:
        for p in [payload_path, tmp_spec.name, tmp_csv.name]:
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


R_LAVAAN_WRAPPER = os.path.join(REPO_ROOT, "r", "lavaan_wrapper.R")
R_STATS_WRAPPER = os.path.join(REPO_ROOT, "r", "stats_wrapper.R")


def run_lavaan(df, measurement: Dict[str, list], structural: Optional[Dict[str, list]] = None,
               estimator: str = "MLR") -> Dict[str, Any]:
    """CFA (no structural part) or CB-SEM through R lavaan. Names in df,
    measurement and structural must be syntactic (the caller maps them)."""
    spec = {"measurement": measurement, "structural": structural or {}, "estimator": estimator}
    return _run_json_wrapper(R_LAVAAN_WRAPPER, df, spec)


def run_stats(df, spec: Dict[str, Any]) -> Dict[str, Any]:
    """The 對話助手's general statistics (r/stats_wrapper.R): reliability,
    group comparisons, chi-square, correlation, regression."""
    return _run_json_wrapper(R_STATS_WRAPPER, df, spec)


def _run_json_wrapper(script: str, df, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Rscript <script> <csv> <out.json> <spec.json>; the parsed output,
    RBridgeError on an R-side error."""
    if not os.path.exists(script):
        raise RBridgeError(f"R wrapper not found at {script}")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp_csv, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_spec, \
         tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp_out:
        df.to_csv(tmp_csv.name, index=False)
        with open(tmp_spec.name, "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False)
        proc = _run_r_command([_find_rscript(), script, tmp_csv.name, tmp_out.name, tmp_spec.name])
    try:
        try:
            with open(tmp_out.name, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise RBridgeError(f"R did not write valid JSON ({e}). stderr={proc.get('stderr', '')[-800:]}")
        if isinstance(data, dict) and data.get("error"):
            raise RBridgeError(data["error"])
        return data
    finally:
        for p in (tmp_csv.name, tmp_spec.name, tmp_out.name):
            try:
                os.remove(p)
            except OSError:
                pass


_R_VERSIONS: Optional[dict] = None


def r_versions() -> dict:
    """R and seminr versions, for the reproducibility notes in the exports.
    Asked once per process; {} when R isn't available."""
    global _R_VERSIONS
    if _R_VERSIONS is not None:
        return _R_VERSIONS
    rscript = _find_rscript()
    if not rscript:
        _R_VERSIONS = {}
        return _R_VERSIONS
    try:
        proc = subprocess.run(
            [rscript, "-e", 'cat(paste(R.version$major, R.version$minor, sep="."), as.character(packageVersion("seminr")), sep="|")'],
            capture_output=True, text=True, timeout=60,
        )
        r_ver, seminr_ver = proc.stdout.strip().split("|")
        _R_VERSIONS = {"R": r_ver, "seminr": seminr_ver}
    except Exception:
        _R_VERSIONS = {}
    return _R_VERSIONS
