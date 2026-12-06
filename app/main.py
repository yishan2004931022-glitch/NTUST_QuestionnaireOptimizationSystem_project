# -*- coding: utf-8 -*-
"""
Survey Analysis Assistant — Minimal multi-user / multi-session isolation.

Session identification (preferred order):
1. request.state.user/bearer token -> per-user session key / storage dir
2. x-session-id -> explicit session namespace
3. No provider -> single default session (default)
"""
import copy
import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from typing import Optional

from app.stats_engine import (
    load_data,
    MIN_ITEMS_STRAIGHT_LINING,
    repeated_question_groups,
    is_timestamp_column,
    looks_like_rating_item,
    multi_select_options,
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
    calc_reverse_item_flags,
    describe_sample,
    describe_items,
    common_method_bias,
    fornell_larcker,
    calc_item_stems,
    calc_total_effects,
    calc_ipma,
    build_model_diagram_dot,
    path_key,
    render_diagram_png,
)
from app.r_bridge import run_efa, run_seminr, RBridgeError
from app.analysis_modules import MODULES as ANALYSIS_MODULES
from app import experiment
from app import intent_classifier
from app.session_store import save_session, load_session, clear_session, save_full_session, load_full_session
from app import db as audit_db
from app import export as report_export

app = FastAPI(
    title="Survey Analysis Assistant API",
    description="AI-powered PLS-SEM diagnostic & optimization engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger(__name__)


API_KEY = os.environ.get("API_KEY", "")


_tokens: Dict[str, Dict[str, Optional[str]]] = {}
_TOKEN_FILE = "/app/data/tokens.json"
DEFAULT_TOKEN_TTL = int(os.environ.get("SESSION_TOKEN_TTL", "86400"))
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "")


def _parse_dt(value: Optional[str]):
    if not value:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(value)
    except Exception:
        return None


def _is_expired(rec: Dict[str, Optional[str]]) -> bool:
    dt = _parse_dt(rec.get("expires_at"))
    if dt is None:
        return False
    from datetime import datetime
    return datetime.now() >= dt


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat()


def _ensure_token_dir() -> None:
    try:
        os.makedirs(os.path.dirname(_TOKEN_FILE), exist_ok=True)
    except Exception:
        pass


def _load_tokens() -> None:
    if not os.path.exists(_TOKEN_FILE):
        return
    try:
        with open(_TOKEN_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _tokens.clear()
            _tokens.update({k: v for k, v in data.items() if isinstance(v, dict)})
    except Exception:
        pass


def _save_tokens() -> None:
    _ensure_token_dir()
    try:
        with open(_TOKEN_FILE, "w", encoding="utf-8") as f:
            json.dump(_tokens, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _purge_expired() -> None:
    expired = [k for k, v in list(_tokens.items()) if _is_expired(v)]
    for k in expired:
        _tokens.pop(k, None)


@app.on_event("startup")
def _bootstrap_tokens() -> None:
    _load_tokens()
    _purge_expired()
    _save_tokens()


@app.middleware("http")
async def persist_session(request: Request, call_next):
    response = await call_next(request)
    if SESSION_PERSIST and request.method in ("POST", "PUT", "PATCH", "DELETE"):
        user_id = _resolve_user_id(request)
        session = _inprocess_sessions.get(_user_session_key(user_id))
        if session:
            await asyncio.to_thread(save_full_session, session, user_id, SESSION_SNAPSHOT_DIR)
    return response


@app.middleware("http")
async def api_key_guard(request: Request, call_next):
    path = request.url.path
    if path in ("/health", "/docs", "/redoc", "/openapi.json"):
        return await call_next(request)

    if API_KEY and path not in ("/session/issue", "/session/revoke", "/session/switch"):
        provided = request.headers.get("x-api-key") or request.headers.get("authorization") or ""
        if provided != API_KEY:
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid API key"},
            )
    return await call_next(request)


# ─── Simple token auth / issuance ──────────────────────────────────


def _issuer_path(request: Request) -> bool:
    return request.url.path in ("/session/issue", "/session/revoke", "/session/switch")


def _looks_like_issuer_token(request: Request) -> bool:
    return False


def _hash_token(raw: str) -> str:
    return "tok_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@app.post("/session/issue")
async def issue_token(request: Request, body: dict):
    raw = str(body.get("token") or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="token is required")

    token_id = _hash_token(raw)
    expires_at = str(body.get("expires_at") or "")
    record = {
        "secret": raw,
        "owner": str(body.get("owner") or token_id),
        "expires_at": expires_at,
        "created_at": _now_iso(),
    }
    _tokens[token_id] = record
    _save_tokens()

    user_id = _resolve_user_id(request)
    _inprocess_sessions.setdefault(_user_session_key(user_id), {})
    return {"success": True, "user_id": user_id, "token_id": token_id}


@app.post("/session/revoke")
async def revoke_token(request: Request, body: dict):
    raw = str(body.get("token") or "").strip()
    token_id = _hash_token(raw)
    rec = _tokens.pop(token_id, None)
    if rec is None:
        return {"success": True, "revoked": False}
    _save_tokens()
    return {"success": True, "revoked": True, "owner": rec.get("owner")}


# ─── Multi-session helpers ─────────────────────────────────────────

def _get_api_key(request: Request) -> Optional[str]:
    raw = request.headers.get("x-api-key") or request.headers.get("authorization") or ""
    if isinstance(raw, str) and raw.lower().startswith("bearer "):
        raw = raw.split(" ", 1)[1]
    return raw.strip() or None


def _resolve_user_id(request: Request) -> str:
    api_key = _get_api_key(request)
    if api_key:
        token_id = _hash_token(api_key)
        rec = _tokens.get(token_id)
        if rec and rec.get("owner"):
            return str(rec["owner"])

    session_id = request.headers.get("x-session-id")
    if session_id:
        return session_id

    try:
        user = getattr(request, "state", None) and getattr(request.state, "user", None)
        if user:
            return str(user)
    except Exception:
        pass
    return "default"


def _user_session_key(user_id: str) -> str:
    return "user_session_" + user_id


# ─── Session containers ──────────────────────────────────────────

_inprocess_sessions: Dict[str, Dict] = {}

# Sessions are snapshotted to disk after every request that can change
# them and restored on first use, so a page refresh (same session id, kept
# in the URL by the frontend) or a backend restart / redeploy doesn't lose
# an analysis. SESSION_PERSIST=0 turns it off (the test suite does).
SESSION_PERSIST = os.environ.get("SESSION_PERSIST", "1") != "0"
SESSION_SNAPSHOT_DIR = os.environ.get("SESSION_DIR", "/app/data/latest_session")


def _get_user_session(request: Request) -> Dict:
    user_id = _resolve_user_id(request)
    key = _user_session_key(user_id)
    if key not in _inprocess_sessions and SESSION_PERSIST:
        restored = load_full_session(user_id, SESSION_SNAPSHOT_DIR)
        if restored:
            _inprocess_sessions[key] = restored
    return _inprocess_sessions.setdefault(key, {})


def _set_user_session(request: Request, payload: Dict) -> Dict:
    user_id = _resolve_user_id(request)
    key = _user_session_key(user_id)
    target = _inprocess_sessions.setdefault(key, {})
    target.clear()
    target.update(payload)
    return target


# ─── Models ──────────────────────────────────────────────────────

class StructuralModelInput(BaseModel):
    structural_model: Dict[str, List[str]]
    construct_dict: Optional[Dict[str, List[str]]] = None
    boot_iterations: Optional[int] = 500
    override_l2_gate: Optional[bool] = False
    override_reason: Optional[str] = None


class IPMAInput(BaseModel):
    structural_model: Dict[str, List[str]]
    target_construct: str
    construct_dict: Optional[Dict[str, List[str]]] = None
    boot_iterations: Optional[int] = 300
    override_l2_gate: Optional[bool] = False
    override_reason: Optional[str] = None


class OptimizePathInput(BaseModel):
    target_indep: str
    target_dep: str
    structural_model: Dict[str, List[str]]
    construct_dict: Optional[Dict[str, List[str]]] = None
    max_drop_ratio: Optional[float] = 0.10
    boot_iterations: Optional[int] = 300
    override_l2_gate: Optional[bool] = False
    override_reason: Optional[str] = None


class OptimizeMeasurementInput(BaseModel):
    construct_dict: Optional[Dict[str, List[str]]] = None


class OptimizeFullSearchInput(BaseModel):
    structural_model: Dict[str, List[str]]
    construct_dict: Optional[Dict[str, List[str]]] = None
    max_drop_ratio: Optional[float] = 0.10
    boot_iterations: Optional[int] = 300
    require_data_quality_flag: Optional[bool] = True
    time_column: Optional[str] = None
    min_signals: Optional[int] = 2
    label: Optional[str] = None


class DataQualityInput(BaseModel):
    construct_dict: Optional[Dict[str, List[str]]] = None
    time_column: Optional[str] = None
    min_signals: Optional[int] = 2


class EfaInput(BaseModel):
    max_factors: Optional[int] = 10


class DeletedAlphaInput(BaseModel):
    items: List[str]


# seminr's bootstrap p-value is the share of draws on the other side of 0
# (2 * min(P(<=0), P(>0))), so with B draws it can only move in steps of
# 2/B: 200 gave p in 0.01 steps and flagged a moderation p=0.05 "not
# significant" while its 95% CI excluded 0. 5000 (the PLS-SEM reporting
# standard) takes ~14s on a 300 x 32 model.
SEMINR_BOOTSTRAP_DEFAULT = 5000


class SeminrInput(BaseModel):
    measurement: Optional[Dict[str, List[str]]] = None
    structural: Optional[Dict[str, List[str]]] = None
    bootstrap: Optional[int] = SEMINR_BOOTSTRAP_DEFAULT
    mediation: Optional[List[Dict[str, object]]] = None
    moderation: Optional[List[Dict[str, object]]] = None
    formative_constructs: Optional[List[str]] = None
    higher_order: Optional[Dict[str, Dict[str, object]]] = None
    override_l2_gate: Optional[bool] = False
    override_reason: Optional[str] = None


class LLMInput(BaseModel):
    action: Optional[str] = "optimize_items"
    target_items: Optional[List[str]] = None
    confidence_threshold: Optional[float] = 0.6
    model: Optional[str] = None
    provider: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = 1200


class DeclarationInput(BaseModel):
    measurement_model: Dict[str, List[str]]
    structural_model: Dict[str, List[str]]
    label: Optional[str] = None
    notes: Optional[str] = None
    expected_outcome: Optional[str] = None
    formative_constructs: Optional[List[str]] = None
    higher_order_constructs: Optional[Dict[str, Dict[str, object]]] = None


class TokenIssueInput(BaseModel):
    token: str
    owner: Optional[str] = ""
    expires_at: Optional[str] = ""


class TokenRevokeInput(BaseModel):
    token: str


class SessionSwitchInput(BaseModel):
    user_id: Optional[str] = None


class CompositeInput(BaseModel):
    construct_dict: Optional[Dict[str, List[str]]] = None
    weighting: Optional[str] = "loading"
    structural_model: Optional[Dict[str, List[str]]] = None
    bootstrap: Optional[int] = 100


# Output budget for one chat reply. 1500 routinely cut long Chinese answers
# off mid-sentence once Gemini 3's thinking tokens (counted against the same
# max_tokens on its OpenAI-compatible endpoint) were taken out of it.
CHAT_MAX_TOKENS = 4096
# Appended when the provider stops at the token cap, so a cut-off reply is
# never shown as if it were complete.
TRUNCATED_REPLY_NOTE = "\n\n（⚠️ 這則回覆超過長度上限，後面被截斷了。可以跟我說「繼續」，或把問題拆小一點再問。）"


class ChatInput(BaseModel):
    message: str
    provider: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    temperature: Optional[float] = 0.3
    max_tokens: Optional[int] = CHAT_MAX_TOKENS
    # The chat page's id for one submitted message; the same id again gets
    # the first request's answer instead of a second run (see /chat).
    client_msg_id: Optional[str] = None
    # Evaluation runs only (app/experiment.py; refused unless EXPERIMENT_MODE=1).
    experiment: Optional[dict] = None
    # The 對話助手's interface language: "zh" (default) or "en".
    language: Optional[str] = None


class OptimizationDiscussionInput(ChatInput):
    """A chat turn that is explicitly grounded in one immutable analysis snapshot."""


class OptimizationScenarioInput(BaseModel):
    label: Optional[str] = "後續優化方案"
    max_drop_ratio: Optional[float] = 0.10
    boot_iterations: Optional[int] = 300
    require_data_quality_flag: Optional[bool] = True


class OptimizationDiscussionStartInput(BaseModel):
    structural_model: Optional[Dict[str, List[str]]] = None


class DiagramInput(BaseModel):
    construct_dict: Optional[Dict[str, List[str]]] = None
    structural_model: Optional[Dict[str, List[str]]] = None
    include_png: Optional[bool] = False
    # The 對話助手: H-numbered arrows, results of the latest analysis on the
    # current data, constructs outside the hypotheses set apart.
    annotate: Optional[bool] = False


# ─── Upload ──────────────────────────────────────────────────────

@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    """Upload Excel or CSV questionnaire data."""
    suffix = ".xlsx" if file.filename.endswith(".xlsx") else ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        df, construct_dict, structural_model, demographic_columns, rows_dropped_for_missing = load_data(tmp_path)
        missing_rows = df.attrs.pop("missing_rows", None)
        text_scale_columns = df.attrs.pop("text_scale_columns", None) or []
        # Only the first sheet (and structural_model) is read; a code book or
        # a second copy of the data in another sheet is not.
        unread_sheets = []
        if suffix == ".xlsx":
            try:
                unread_sheets = [n for n in pd.ExcelFile(tmp_path).sheet_names[1:] if n.strip().lower() != "structural_model"]
            except Exception:
                pass
        user_id = _resolve_user_id(request)
        declaration_id = _get_user_session(request).get("declaration_id")
        auto_declaration = None
        if declaration_id is None and structural_model:
            # If the upload itself already carries a complete theory (auto-
            # detected constructs + a structural_model sheet), that upload
            # IS the confirmatory baseline -- there's no need to make the
            # researcher separately retype what they already wrote into the
            # file. This only fires when nothing was declared yet this
            # session; an existing manual declaration is never overwritten.
            auto_declaration = audit_db.create_declaration(
                user_id, construct_dict, structural_model,
                label=f"自動宣告（上傳 {file.filename} 時建立）",
                notes="從上傳檔案的 structural_model 工作表自動產生，未經使用者手動輸入確認。",
            )
            declaration_id = auto_declaration["id"]
        dataset_record = audit_db.record_dataset(user_id, df, filename=file.filename, declaration_id=declaration_id)
        session = {
            "df": df,
            "construct_dict": construct_dict,
            "demographic_columns": demographic_columns,
            "rows_dropped_for_missing": rows_dropped_for_missing,
            "missing_rows": missing_rows,
            "unread_sheets": unread_sheets,
            "filepath": tmp_path,
            "dataset_id": dataset_record["id"],
            "declaration_id": declaration_id,
            # Which file this session holds, so a page that reconnects with
            # a fresh state can tell the browser re-sent the same file.
            "upload_file": {"name": file.filename, "size": len(content)},
        }
        if structural_model:
            session["chat_structural_model"] = structural_model
        _set_user_session(request, session)
        # The frontend shows a friendly "已上傳..." bubble immediately without
        # round-tripping through the LLM (fast, free), but that bubble is
        # purely local UI state -- it was never part of session["chat_history"],
        # so the very first real /chat call had zero grounding that data
        # existed and the model would just guess. Seeding chat_history here
        # means every chat call in this session starts with real context.
        chat_seed = (
            f"（系統提示，非使用者本人輸入）我剛剛上傳了問卷資料「{file.filename}」，"
            f"{len(df)} 筆、{len(df.columns)} 個欄位"
            + (f"（原始 {len(df) + rows_dropped_for_missing} 筆，因缺值移除 {rows_dropped_for_missing} 筆）" if rows_dropped_for_missing else "")
            + "。自動偵測到的構面分組："
            + "；".join(f"{c}: {', '.join(items)}" for c, items in construct_dict.items())
        )
        if structural_model:
            chat_seed += (
                "。這份檔案裡也附了結構路徑宣告（structural_model 工作表）："
                + "；".join(f"{dep} ← {', '.join(indeps)}" for dep, indeps in structural_model.items())
            )
        if auto_declaration:
            chat_seed += f"。系統已經自動建立宣告 #{auto_declaration['id']}（時間戳記：{auto_declaration['created_at']}），作為驗證性分析的基準點。"
        if not construct_dict:
            chat_seed += "（沒有偵測到任何構面：欄位名稱是題目文字，沒有構面資訊，要請我說明每個構面包含哪些題目，不要自己分組）"
        elif not calc_item_stems(construct_dict):
            # Code-only headers (TE1, OE2...) carry no construct meaning. A
            # prompt rule alone didn't stop Gemini from glossing TE as
            # 「技術期望/效能」 -- stating the fact in the conversation itself does.
            chat_seed += (
                "。這份資料的欄位只有代號，沒有構面的中文名稱、定義或題目文字；"
                "除非我之後說明，回答時一律只用代號（例如 "
                + "、".join(list(construct_dict)[:3])
                + "），不要推測或補上它們代表什麼"
            )
        chat_seed += "。之後的對話請根據這份已上傳的資料回答，不用再問我有沒有上傳資料。"
        upload_session = _get_user_session(request)
        upload_session["chat_history"] = [{"role": "user", "content": chat_seed}]
        # /chat/staged keeps its own separate history (see STAGED_CHAT_* /
        # /chat/staged above) -- without seeding it the same way, its very
        # first real message has zero grounding (the model doesn't know
        # data was already uploaded/declared) even though /chat's history
        # does, which is exactly the gap that showed up in testing.
        upload_session["staged_chat_history"] = [{"role": "user", "content": chat_seed}]
        save_session(df, construct_dict, request=request, user_id=user_id)
        audit_db.log_action(
            user_id, "upload",
            dataset_id=dataset_record["id"], declaration_id=declaration_id,
            request_params={"filename": file.filename},
            result_summary={
                "rows": len(df), "columns": len(df.columns), "constructs": list(construct_dict.keys()),
                "demographic_columns": demographic_columns, "rows_dropped_for_missing": rows_dropped_for_missing,
                "structural_model": structural_model, "file_hash": dataset_record["file_hash"],
                "auto_declaration_id": auto_declaration["id"] if auto_declaration else None,
            },
            is_exploratory=False,
        )
        return {
            "success": True,
            "rows": len(df),
            "columns": len(df.columns),
            "constructs": {k: v for k, v in construct_dict.items()},
            "demographic_columns": demographic_columns,
            "rows_dropped_for_missing": rows_dropped_for_missing,
            "declaration_id": declaration_id,
            "auto_declared": auto_declaration is not None,
            "structural_model": structural_model,
            "all_columns": df.columns.tolist(),
            "dataset_id": dataset_record["id"],
            # Rating items answered as text (「5.有點同意」) that were read as
            # their number; the chat page says so in the upload message.
            "text_scale_items": [c for c in text_scale_columns if any(c in its for its in construct_dict.values())],
            "upload_checks": _safe_upload_checks(df, construct_dict, structural_model, demographic_columns, rows_dropped_for_missing,
                                                 None, None, unread_sheets),
            "message": (
                f"成功載入 {len(df)} 份問卷"
                + (f"（原始 {len(df) + rows_dropped_for_missing} 筆，因缺值移除 {rows_dropped_for_missing} 筆）" if rows_dropped_for_missing else "")
                + f"，偵測到 {len(construct_dict)} 個構面"
                + (f"、{len(demographic_columns)} 個人口統計/控制欄位" if demographic_columns else "")
                + (f"，並讀到 {sum(len(v) for v in structural_model.values())} 條結構路徑宣告" if structural_model else "")
                + (f"，已自動建立宣告 #{auto_declaration['id']}（作為驗證性分析基準點）。" if auto_declaration else "。")
            ),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"檔案解析失敗：{e}")


@app.post("/reference-documents")
async def upload_reference_document(request: Request, file: UploadFile = File(...), user_note: str = Form("")):
    """
    Upload literature the researcher designed the questionnaire against
    (theoretical framework, source scale paper) so the chat assistant can
    ground rewrite/new-item suggestions in real cited wording instead of
    inventing it. PDF or plain text only. Tied to the current session's
    declaration_id -- upload the survey and declare first.
    """
    session = _get_user_session(request)
    declaration_id = session.get("declaration_id")
    if declaration_id is None:
        raise HTTPException(status_code=400, detail="請先上傳問卷資料並宣告構面/結構模型，文獻要跟宣告綁在一起。")

    content = await file.read()
    filename = file.filename or "document"

    if filename.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content))
            # Pages joined with a form feed so search can report which PDF
            # page a cited passage is on (see search_reference_documents).
            extracted_text = "\f".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"PDF 解析失敗：{e}")
    else:
        try:
            extracted_text = content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                extracted_text = content.decode("big5")
            except Exception:
                raise HTTPException(status_code=400, detail="檔案編碼無法辨識，請上傳 PDF 或 UTF-8/Big5 純文字檔。")

    if not extracted_text.strip():
        raise HTTPException(status_code=400, detail="這份檔案抽不出任何文字內容（可能是掃描圖片沒有文字層），無法用於文獻查詢。")

    user_id = _resolve_user_id(request)
    doc = audit_db.create_reference_document(
        user_id, declaration_id, filename, extracted_text, user_note=user_note or None,
    )
    audit_db.log_action(
        user_id, "upload_reference_document",
        declaration_id=declaration_id,
        request_params={"filename": filename, "user_note": user_note},
        result_summary={"document_id": doc["id"], "text_length": doc["text_length"]},
        is_exploratory=False,
    )
    return {
        "success": True,
        "document_id": doc["id"],
        "filename": filename,
        "text_length": doc["text_length"],
        "message": f"已上傳文獻「{filename}」，共 {doc['text_length']} 字，之後 AI 給題項建議時會參考這份文獻。",
    }


@app.get("/reference-documents")
async def list_reference_documents_endpoint(request: Request):
    session = _get_user_session(request)
    declaration_id = session.get("declaration_id")
    if declaration_id is None:
        return {"documents": []}
    return {"documents": audit_db.list_reference_documents(declaration_id)}


@app.delete("/reference-documents/{document_id}")
async def delete_reference_document_endpoint(request: Request, document_id: int):
    """Remove a document from this declaration's literature (e.g. a duplicate
    upload of the same paper). Recorded as an appended removal (the
    document row is never edited or deleted): it stops appearing in the list
    and in search, and the removal itself is also logged to audit_log."""
    session = _get_user_session(request)
    declaration_id = session.get("declaration_id")
    if declaration_id is None:
        raise HTTPException(status_code=400, detail="目前沒有宣告，沒有可以刪除的文獻。")
    deleted = audit_db.record_reference_document_removal(document_id, declaration_id, _resolve_user_id(request))
    if deleted is None:
        raise HTTPException(status_code=404, detail="找不到這份文獻，可能已經刪除，或不屬於目前的宣告。")
    audit_db.log_action(
        _resolve_user_id(request), "delete_reference_document",
        dataset_id=session.get("dataset_id"), declaration_id=declaration_id,
        request_params={"document_id": document_id, "filename": deleted["filename"], "file_hash": deleted["file_hash"]},
        is_exploratory=False,
    )
    return {"success": True, "deleted": deleted}


@app.post("/session/reset")
async def session_reset(request: Request):
    """Reset current caller's session."""
    _set_user_session(request, {})
    clear_session(request=request, user_id=_resolve_user_id(request))
    return {"success": True, "message": "已重置 session"}


# ─── Phase 1: Measurement Model ──────────────────────────────────

@app.post("/analyze/measurement")
async def analyze_measurement(request: Request, body: OptimizeMeasurementInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})

    latent_constructs = {k: v for k, v in construct_dict.items() if len(v) >= 2}
    demo_constructs = {k: v for k, v in construct_dict.items() if len(v) < 2}

    reliability = {}
    convergent = {}
    low_loading_flags = []
    for construct, items in latent_constructs.items():
        reliability[construct] = calc_cronbach(df, items)
        convergent[construct] = calc_loadings_ave_cr(df, items)
        loadings = convergent[construct].get("loadings", {})
        flagged = [it for it, ld in loadings.items() if ld < 0.7]
        if flagged:
            low_loading_flags.append({"construct": construct, "items": flagged, "loadings": {it: round(loadings[it], 3) for it in flagged}})

    cross = calc_cross_loadings(df, latent_constructs) if latent_constructs else []
    reverse_flags = calc_reverse_item_flags(df, construct_dict)
    item_stems = calc_item_stems(construct_dict)

    total_latent = len(latent_constructs)
    passed = sum(1 for v in convergent.values() if v.get("AVE", 0) and v["AVE"] >= 0.5)
    alpha_passed = sum(1 for v in reliability.values() if v.get("alpha") and v["alpha"] >= 0.7)

    overall_status = "attention" if low_loading_flags else ("pass" if total_latent and passed == total_latent and alpha_passed == total_latent else "review")

    descriptive = {}
    for construct, items in demo_constructs.items():
        if not items:
            continue
        sub = df[items].dropna()
        descriptive[construct] = {
            "items": items,
            "valid_n": int(sub.shape[0]),
            "mean": round(float(sub.mean(axis=1).mean()), 4) if not sub.empty else None,
            "std": round(float(sub.mean(axis=1).std()), 4) if not sub.empty and sub.shape[0] > 1 else None,
            "freq": {col: df[col].value_counts().sort_index().round(4).to_dict() for col in items},
        }

    response = {
        "reliability": reliability,
        "convergent_validity": convergent,
        "cross_loadings": cross,
        "descriptive": descriptive,
        "low_loading_flags": low_loading_flags,
        "reverse_item_flags": reverse_flags,
        "item_stems": item_stems,
        "llm_prompt_template": _llm_prompt_template(construct_dict, convergent, reverse_flags, low_loading_flags, item_stems),
        "summary": {
            "status": overall_status,
            "latent_constructs": total_latent,
            "demographics": len(demo_constructs),
            "ave_passed": passed,
            "ave_failed": total_latent - passed,
            "alpha_passed": alpha_passed,
            "health_score": round((passed + alpha_passed) / (total_latent * 2) * 100, 1) if total_latent else 0.0,
        },
    }
    audit_db.log_action(
        _resolve_user_id(request), "analyze_measurement",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"construct_dict": construct_dict},
        result_summary=response,
        is_exploratory=False,
    )
    return response


def _llm_prompt_template(construct_dict, convergent, reverse_flags, low_loading_flags, item_stems):
    return {
        "task": "optimize_questionnaire_measurement",
        "instruction": (
            "You are a PLS-SEM and questionnaire-design assistant. "
            "Produce ONLY valid JSON conforming to the provided response schema. "
            "Do not invent statistics; use only the supplied backend-verified metrics."
        ),
        "response_schema": {
            "action": "optimize_items",
            "suggestions": [
                {
                    "target_item": "string item key (for add_item: a short placeholder name, the item doesn't exist as a column yet)",
                    "current_construct": "string",
                    "action": "delete|rewrite|reverse_code|keep|add_item",
                    "reason": "1-2 sentence evidence-based reason referencing loadings/alpha/AVE/cross-loading/reverse direction, or (for add_item) which content-validity gap this fills",
                    "suggested_rewrite": "proposed wording (rewrite) or new item wording (add_item), or null when not applicable",
                    "source_citation": "which uploaded reference document this wording is drawn from, or null if none was found/available",
                    "confidence": "high|medium|low|unverified",
                    "priority": "P0|P1|P2",
                }
            ],
        },
        "backend_evidence": {
            "item_stems": item_stems,
            "convergent_validity": convergent,
            "reverse_item_flags": reverse_flags,
            "low_loading_flags": low_loading_flags,
        },
        "constraints": [
            "If confidence < 0.6, mark action as keep and explain why.",
            "Prefer minimal changes; do not recommend deleting all items in a construct unless it has >3 items and only <0.5 loadings remain.",
            "For reverse items, recommend reverse_code unless wording clearly supports deletion.",
            "rewrite and add_item suggestions must always use confidence='unverified' -- there is no response data for wording that hasn't been fielded yet, "
            "so these can never be validated the way delete/keep/reverse_code are against real loadings/AVE.",
            "Before proposing rewrite or add_item wording, check the uploaded reference documents (search_reference_documents in the chat tools; "
            "this endpoint receives whatever source_citation the caller already looked up) and quote real wording when available -- "
            "set source_citation to null and say so in reason when no reference document supports the suggestion, never fabricate a citation.",
        ],
    }


# ─── LLM Suggestions Endpoint ─────────────────────────────────────

SUPPORTED_PROVIDERS = {"openai", "anthropic"}
VALID_ACTIONS = {"optimize_items"}
SUGGESTION_KEYS = {"target_item", "current_construct", "action", "reason", "suggested_rewrite", "source_citation", "confidence", "priority"}


def _build_system_prompt():
    return (
        "You are a PLS-SEM and questionnaire-design assistant. "
        "Reply ONLY with JSON matching the provided response schema. "
        "Do not invent statistics; use only backend-verified metrics. "
        "rewrite and add_item suggestions must be marked confidence='unverified' and, when source_citation is "
        "available in the input, should quote or closely follow that cited wording rather than inventing new phrasing; "
        "set source_citation to null and say so in reason when none was available -- never fabricate a citation."
    )


def _build_user_prompt(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _validate_llm_suggestions(data: dict) -> list:
    suggestions = data.get("suggestions", [])
    cleaned = []
    allowed_actions = {"delete", "rewrite", "reverse_code", "keep", "add_item"}
    allowed_confidence = {"high", "medium", "low", "unverified"}
    allowed_priority = {"P0", "P1", "P2"}
    for s in suggestions:
        if not isinstance(s, dict):
            continue
        action = str(s.get("action", "keep")).lower()
        if action not in allowed_actions:
            action = "keep"
        confidence = str(s.get("confidence", "medium")).lower()
        if confidence not in allowed_confidence:
            confidence = "medium"
        # rewrite/add_item wording has no fielded response data behind it --
        # never let it through labeled with a confidence level that implies
        # it was checked against real loadings/AVE the way delete/keep/
        # reverse_code are.
        if action in ("rewrite", "add_item"):
            confidence = "unverified"
        priority = str(s.get("priority", "P2")).upper()
        if priority not in allowed_priority:
            priority = "P2"
        cleaned.append({
            "target_item": s.get("target_item"),
            "current_construct": s.get("current_construct"),
            "action": action,
            "reason": s.get("reason") or "",
            "suggested_rewrite": s.get("suggested_rewrite"),
            "source_citation": s.get("source_citation"),
            "confidence": confidence,
            "priority": priority,
        })
    return cleaned


def _guardrail_suggestions(suggestions: list, low_loading_map: dict, reverse_map: dict) -> list:
    for idx, s in enumerate(suggestions):
        if s.get("action") == "add_item":
            # A brand-new item was never in low_loading_map/reverse_map (it
            # has no column, no response data) -- the loading/reverse-code
            # correction logic below doesn't apply and would otherwise
            # silently overwrite this into "keep", discarding the suggestion.
            s.setdefault("confidence", "unverified")
            continue
        item = s.get("target_item")
        loading = low_loading_map.get(item)
        rev = reverse_map.get(item)
        reason = []
        confidence = "medium"
        action = "keep"
        priority = f"P{min(idx, 2)}"

        if loading is not None and loading < 0.7:
            action = "delete"
            confidence = "high"
            reason.append(f"loading={loading} < 0.7")
            priority = "P0"

        if isinstance(rev, dict) and rev.get("item"):
            if action == "delete":
                action = "rewrite"
                reason = [rev.get("reason", ""), "後端標記為反向方向，先保留文字但建議重寫措辭"]
                priority = "P0"
            else:
                action = "reverse_code"
                reason.append(rev.get("reason", ""))
            confidence = rev.get("confidence", confidence) or confidence

        if action == "keep":
            reason = ["未達刪除/重寫 threshold，保留觀測"]
            confidence = "medium"

        s.update({
            "action": action,
            "reason": "；".join([r for r in reason if r]),
            "confidence": confidence,
            "priority": priority,
        })
    return suggestions


def _llm_prompt_payload(body: LLMInput, guardrailed: list) -> dict:
    template = _llm_prompt_template({}, {}, [], [], [])
    return {
        "task": body.action or template.get("task", "optimize_items"),
        "spec": template,
        "items": guardrailed,
    }


async def _call_llm(provider: str, api_key: str, model: str, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int, base_url: Optional[str] = None):
    provider = str(provider or "").lower().strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"不支援的 provider：{provider}")

    if provider == "openai":
        from openai import AsyncOpenAI as OpenAI
        client = OpenAI(api_key=api_key or "", base_url=base_url or None, max_retries=0, timeout=LLM_REQUEST_TIMEOUT)
        completion, _ = await _openai_create_with_fallback(
            client, _llm_model_chain(model or "gpt-4o-mini"),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = completion.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        return {"suggestions": _validate_llm_suggestions(parsed)}

    if provider == "anthropic":
        import anthropic
        cli = anthropic.Anthropic(api_key=api_key or "")
        req_model = model or "claude-3-5-haiku-20241022"
        msg = cli.messages.create(
            model=req_model,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        parsed = json.loads(text)
        return {"suggestions": _validate_llm_suggestions(parsed)}


@app.post("/analyze/llm-suggestions")
async def analyze_llm_suggestions(request: Request, body: LLMInput):
    session = _get_user_session(request)
    df = session.get("df")
    construct_dict = session.get("construct_dict", {}) or session.get("optimized_construct_dict", {})

    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    if body.action not in VALID_ACTIONS:
        raise HTTPException(status_code=400, detail=f"不支援的 action：{body.action}")

    provider = (body.provider or "").strip().lower()
    if provider and provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"不支援的 provider：{provider}")

    latent_constructs = {k: v for k, v in construct_dict.items() if len(v) >= 2}
    convergent = {}
    low_loading_flags = []
    for construct, items in latent_constructs.items():
        convergent[construct] = calc_loadings_ave_cr(df, items)
        loadings = convergent[construct].get("loadings", {})
        flagged = [it for it, ld in loadings.items() if ld < 0.7]
        if flagged:
            low_loading_flags.append({"construct": construct, "items": flagged, "loadings": {it: round(loadings[it], 3) for it in flagged}})

    reverse_flags = calc_reverse_item_flags(df, construct_dict)
    item_stems = calc_item_stems(construct_dict)

    low_loading_map = {}
    for entry in low_loading_flags:
        for it in entry.get("items", []):
            low_loading_map[it] = round(entry.get("loadings", {}).get(it, 0.0), 3)

    reverse_map = {entry.get("item"): entry for entry in reverse_flags if entry.get("item")}

    target_items = list(body.target_items or [])
    if not target_items:
        # Default suggestion scope: a small sample of actual dataset columns
        target_items = [col for col in list(df.columns[: min(len(df.columns), 6)]) if col in low_loading_map or col in reverse_map or col in df.columns]
        target_items = target_items[: min(len(target_items), 6)] or list(df.columns[:3])

    local_draft = _validate_llm_suggestions({
        "suggestions": [
            {
                "target_item": item,
                "current_construct": next((c for c, items in construct_dict.items() if item in items), None),
                "action": "keep",
                "reason": "",
                "confidence": "medium",
                "priority": "P2",
            }
            for item in target_items
            if item in df.columns
        ]
    })

    local_draft = _guardrail_suggestions(local_draft, low_loading_map, reverse_map)

    api_key = body.api_key or os.environ.get("LLM_API_KEY", "")
    model = body.model or os.environ.get("LLM_MODEL", "")
    base_url = body.base_url or os.environ.get("LLM_BASE_URL", "")
    temperature = float(body.temperature or 0.2)
    max_tokens = int(body.max_tokens or 1200)

    llm_output = None
    if api_key and provider in SUPPORTED_PROVIDERS:
        try:
            llm_output = await _call_llm(
                provider=provider,
                api_key=api_key,
                model=model,
                system_prompt=_build_system_prompt(),
                user_prompt=_build_user_prompt(_llm_prompt_payload(body, local_draft)),
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=base_url,
            )
            llm_suggestions = _validate_llm_suggestions(llm_output) or local_draft
        except Exception as e:
            logger.warning("LLM call failed (provider=%s, model=%s): %s", provider, model, e)
            llm_suggestions = local_draft
    else:
        llm_suggestions = local_draft

    llm_suggestions = _guardrail_suggestions(llm_suggestions, low_loading_map, reverse_map)

    result = {
        "action": body.action or "optimize_items",
        "provider_used": provider if bool(api_key) and provider in SUPPORTED_PROVIDERS else None,
        "count": len(llm_suggestions),
        "suggestions": llm_suggestions,
        "guardrails_applied": True,
        "backend_evidence": {
            "item_stems": item_stems,
            "convergent_validity": convergent,
            "reverse_item_flags": reverse_flags,
            "low_loading_flags": low_loading_flags,
        },
    }

    session["llm_suggestions"] = llm_suggestions
    try:
        save_session(
            session.get("df"),
            session.get("construct_dict", {}),
            optimized=session.get("optimized_construct_dict"),
            report={"llm_suggestions": llm_suggestions},
            request=request,
            user_id=_resolve_user_id(request),
        )
    except Exception:
        pass

    audit_db.log_action(
        _resolve_user_id(request), "analyze_llm_suggestions",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"action": body.action, "target_items": body.target_items, "provider": provider or None},
        result_summary=result,
        is_exploratory=False,
    )
    return result



# ─── L2 hard gate ─────────────────────────────────────────────────
# ARCHITECTURE.md L2: "L3 必須等 L2 全數通過才能執行" -- structural-model
# endpoints must not run against a measurement model that hasn't been
# validated, unless a human explicitly overrides with a logged reason.

def _check_l2_gate(df, construct_dict: Dict[str, List[str]], formative_constructs: Optional[set] = None):
    # Single-item entries (typically demographic/control columns picked up
    # by auto-detection, e.g. "Gender": ["Gender"]) are not latent PLS-SEM
    # constructs and were never meant to be held to an AVE/reliability
    # standard -- checking them here would block analysis on variables the
    # measurement model was never supposed to cover. /analyze/measurement
    # already excludes them the same way; this keeps the two consistent.
    # formative_constructs are skipped the same way -- AVE/alpha are the
    # wrong criteria for them, not just inapplicable (see optimize_measurement).
    latent_constructs = {c: items for c, items in construct_dict.items() if len(items) >= 2}
    result = optimize_measurement(df, latent_constructs, formative_constructs=formative_constructs)
    blocked = [e["construct"] for e in result["log"] if e["action"] in ("⚠️ 無可救藥", "❌ 計算錯誤")]
    return len(blocked) == 0, blocked


def _r_item_loadings(r_result: dict) -> Dict[str, float]:
    """Outer loadings from seminr (one non-zero entry per item row)."""
    out = {}
    for item, row in (r_result.get("measurement_loadings") or {}).items():
        vals = [v for v in (row if isinstance(row, list) else [row]) if isinstance(v, (int, float)) and v != 0]
        if vals:
            out[item] = max(vals, key=abs)
    return out


def _r_l2_blocked(r_result: dict, construct_dict: Dict[str, List[str]], formative_constructs: Optional[set] = None) -> List[str]:
    """The L2 gate on R's numbers (the 對話助手). Same rule as
    optimize_measurement's 「無可救藥」: a construct is blocked only when its
    AVE is under .50 and even its two best items (by PLS outer loading)
    can't reach it."""
    rel = r_result.get("reliability") or {}
    loads = _r_item_loadings(r_result)
    blocked = []
    for c, items in construct_dict.items():
        if len(items) < 2 or c in (formative_constructs or set()) or c not in rel:
            continue
        ave = rel[c].get("ave")
        if ave is not None and ave >= 0.5:
            continue
        best = sorted((loads[i] ** 2 for i in items if i in loads), reverse=True)[:2]
        if len(best) < 2 or sum(best) / 2 < 0.5:
            blocked.append(c)
    return blocked


def _constructs_in_model(construct_dict: Dict[str, List[str]], structural_model: Optional[Dict[str, List[str]]],
                         higher_order: Optional[Dict] = None) -> Dict[str, List[str]]:
    """The constructs the structural model uses (a higher-order construct's
    dimensions included). Live, SEC -- in no hypothesis -- failed the L2 gate
    and held back every structural result of the 對話助手."""
    if not structural_model:
        return construct_dict
    used = {c for dep, ivs in structural_model.items() for c in [dep, *ivs]}
    used |= {d for spec in (higher_order or {}).values() for d in (spec.get("dimensions") or [])}
    return {c: items for c, items in construct_dict.items() if c in used}


L2_OVERRIDE_HINT = ("要告訴使用者兩個選擇：先處理這些構面（檢視題項、或移除這個構面），或說明理由後仍繼續看結構結果"
                    "（會標記為探索性，結構結果要保守解讀）。使用者給了理由才帶 override_l2_reason 再呼叫一次，不要自己填理由。")


def _l2_hint(session: Dict) -> str:
    rejected = session.pop("l2_reason_rejected", None)
    return L2_OVERRIDE_HINT + (f"（這次帶的理由沒有被接受：{REASON_PROBLEM_TEXT[rejected]}）" if rejected else "")


def _chat_l2_override(session: Dict, request: Request, blocked: List[str], args: dict, action: str) -> Optional[dict]:
    """The chat's way past the L2 gate (the REST endpoints have
    override_l2_gate). Live, one two-item construct with alpha .41 blocked
    every structural result and R validation, and the chat could only say
    "不行". A reason from the user releases the gate for these constructs
    for the rest of the session; it is logged as exploratory."""
    reason = str(args.get("override_l2_reason") or "").strip()
    if reason and _chat_assistant_request(request) and _reason_problem(reason, session):
        # Live, 「說明理由後繼續」 -- the option's own wording -- released the gate.
        session["l2_reason_rejected"] = _reason_problem(reason, session)
        reason = ""
    if reason:
        session["l2_override"] = {"reason": reason, "constructs": sorted(blocked),
                                  "at": datetime.now(timezone.utc).isoformat()}
        audit_db.log_action(
            _resolve_user_id(request), f"{action}_l2_override",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"blocked_constructs": blocked, "override_reason": reason},
            is_exploratory=True,
        )
    override = session.get("l2_override")
    if override and set(blocked) <= set(override.get("constructs") or []):
        return override
    return None


def _validate_higher_order_spec(higher_order: Dict[str, dict], known_constructs: set) -> str:
    """
    Checks a higher_order spec ({name: {"dimensions": [...], "formative": bool}})
    references real, already-declared first-order constructs before it ever
    reaches R -- seminr's own error for an unknown dimension name is a bare
    "subscript out of bounds" with no construct name in it, unhelpful for a
    user (or an LLM) to act on. Returns an empty string if valid, otherwise
    a human-readable description of the problem.
    """
    for name, entry in higher_order.items():
        dims = list(entry.get("dimensions") or [])
        if len(dims) < 2:
            return f"{name} 至少需要 2 個一階構面才能組成二階構面"
        missing = [d for d in dims if d not in known_constructs]
        if missing:
            return f"{name} 引用了不存在的一階構面：{missing}"
        if name in dims:
            return f"{name} 不能把自己列為自己的一階構面"
    return ""


def _enforce_l2_gate(
    df, construct_dict: Dict[str, List[str]],
    override: bool, override_reason: Optional[str],
    request: Request, session: Dict, action: str,
    formative_constructs: Optional[List[str]] = None,
) -> None:
    formative_constructs = set(formative_constructs or session.get("formative_constructs") or [])
    passed, blocked = _check_l2_gate(df, construct_dict, formative_constructs)
    if passed:
        return
    if override:
        if not override_reason or not override_reason.strip():
            raise HTTPException(status_code=400, detail="要 override L2 關卡必須提供 override_reason（明確登記理由）")
        audit_db.log_action(
            _resolve_user_id(request), f"{action}_l2_override",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"blocked_constructs": blocked, "override_reason": override_reason},
            is_exploratory=True,
        )
        return
    raise HTTPException(
        status_code=403,
        detail=(
            f"測量模型未通過 L2 關卡（未達標構面：{', '.join(blocked)}），{action} 被擋下。"
            f"請先用 /optimize/measurement 處理這些構面，或帶 override_l2_gate=true 與 override_reason 明確登記理由後強制執行。"
        ),
    )


@app.post("/analyze/structural")
async def analyze_structural(request: Request, body: StructuralModelInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})
    _enforce_l2_gate(df, construct_dict, body.override_l2_gate, body.override_reason, request, session, "analyze_structural")

    try:
        bootstrapping = calc_bootstrapping(df, construct_dict, body.structural_model, body.boot_iterations)
        vif = calc_vif(df, construct_dict, body.structural_model)
        r2 = calc_r_squared(df, construct_dict, body.structural_model)

        significant_paths = sum(1 for r in bootstrapping if r.get("significant"))
        total_paths = len(bootstrapping)

        response = {
            "bootstrapping": bootstrapping,
            "vif": vif,
            "r_squared": r2,
            "summary": {
                "total_paths": total_paths,
                "significant_paths": significant_paths,
                "insignificant_paths": total_paths - significant_paths,
            },
        }
        audit_db.log_action(
            _resolve_user_id(request), "analyze_structural",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"structural_model": body.structural_model, "boot_iterations": body.boot_iterations},
            result_summary=response,
            is_exploratory=False,
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"結構模型分析失敗：{e}")


@app.post("/analyze/ipma")
async def analyze_ipma(request: Request, body: IPMAInput):
    """
    Importance-Performance Map Analysis: which construct most deserves
    improvement priority (high total-effect importance, low observed
    performance). Reuses calc_bootstrapping's direct betas (no new
    estimation) plus a simple 0-100 rescale of each construct's observed
    item range -- see calc_ipma's docstring for why "observed" and not a
    declared theoretical scale.
    """
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})
    _enforce_l2_gate(df, construct_dict, body.override_l2_gate, body.override_reason, request, session, "analyze_ipma")

    try:
        result = calc_ipma(df, construct_dict, body.structural_model, body.target_construct, body.boot_iterations)
        if result.get("error"):
            raise HTTPException(status_code=400, detail=result["error"])
        audit_db.log_action(
            _resolve_user_id(request), "analyze_ipma",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"structural_model": body.structural_model, "target_construct": body.target_construct},
            result_summary=result,
            is_exploratory=False,
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"IPMA 分析失敗：{e}")


# ─── Optimization Engine — Tier 1 ────────────────────────────────

@app.post("/optimize/measurement")
async def optimize_measurement_endpoint(request: Request, body: OptimizeMeasurementInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})

    try:
        result = optimize_measurement(df, construct_dict, session.get("chat_structural_model"))
        session["optimized_construct_dict"] = result["optimized_construct_dict"]
        save_session(session.get("df"), session.get("construct_dict", {}), result["optimized_construct_dict"], request=request, user_id=_resolve_user_id(request))
        audit_db.log_action(
            _resolve_user_id(request), "optimize_measurement",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"construct_dict": construct_dict},
            result_summary=result,
            is_exploratory=False,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"測量模型最佳化失敗：{e}")


@app.post("/analyze/optimize/measurement")
async def analyze_optimize_measurement_alias(request: Request, body: OptimizeMeasurementInput):
    return await optimize_measurement_endpoint(request, body)


# ─── Optimization Engine — Tier 2 ────────────────────────────────

@app.post("/optimize/path")
async def optimize_path_endpoint(request: Request, body: OptimizePathInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("optimized_construct_dict") or session.get("construct_dict", {})
    _enforce_l2_gate(df, construct_dict, body.override_l2_gate, body.override_reason, request, session, "optimize_path")

    try:
        result = optimize_structural_path(
            df=df,
            construct_dict=construct_dict,
            structural_model=body.structural_model,
            target_indep=body.target_indep,
            target_dep=body.target_dep,
            max_drop_ratio=body.max_drop_ratio,
            boot_iterations=body.boot_iterations,
        )
        audit_db.log_action(
            _resolve_user_id(request), "optimize_path",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={
                "target_indep": body.target_indep, "target_dep": body.target_dep,
                "structural_model": body.structural_model, "max_drop_ratio": body.max_drop_ratio,
            },
            result_summary=result,
            is_exploratory=True,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"結構路徑最佳化失敗：{e}")


# ─── Optimization Engine — Unified (Stage A gate → per-path Stage B) ──

@app.post("/optimize/full-search")
async def optimize_full_search(request: Request, body: OptimizeFullSearchInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})
    if not construct_dict:
        raise HTTPException(status_code=400, detail="請提供 construct_dict")
    if not body.structural_model:
        raise HTTPException(status_code=400, detail="請提供 structural_model")

    try:
        result = optimize_unified(
            df=df,
            construct_dict=construct_dict,
            structural_model=body.structural_model,
            max_drop_ratio=body.max_drop_ratio or 0.10,
            boot_iterations=body.boot_iterations or 300,
            require_data_quality_flag=body.require_data_quality_flag if body.require_data_quality_flag is not None else True,
            time_column=body.time_column,
            min_signals=body.min_signals or 2,
        )
        session["optimized_construct_dict"] = result["stage_a"]["optimized_construct_dict"]
        # L6 must start from the exact L4 result the user has just reviewed,
        # not silently re-run a different default configuration later.
        session["chat_structural_model"] = body.structural_model
        session["last_pipeline_result"] = {
            **(session.get("last_pipeline_result") or {}),
            "optimize_full_search": result,
        }
        save_session(session.get("df"), session.get("construct_dict", {}), result["stage_a"]["optimized_construct_dict"], request=request, user_id=_resolve_user_id(request))
        entry_id = audit_db.log_action(
            _resolve_user_id(request), "optimize_full_search",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={
                "label": body.label,
                "structural_model": body.structural_model,
                "max_drop_ratio": body.max_drop_ratio,
                "boot_iterations": body.boot_iterations,
                "require_data_quality_flag": body.require_data_quality_flag,
            },
            result_summary=result,
            is_exploratory=True,
        )
        return {"success": True, "audit_entry_id": entry_id, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"統一最佳化引擎執行失敗：{e}")


@app.post("/analyze/data-quality")
async def analyze_data_quality(request: Request, body: DataQualityInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})
    if not construct_dict:
        raise HTTPException(status_code=400, detail="請提供 construct_dict")

    try:
        result = detect_careless_responses(
            df, construct_dict,
            time_column=body.time_column,
            min_signals=body.min_signals or 2,
        )
        audit_db.log_action(
            _resolve_user_id(request), "analyze_data_quality",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"time_column": body.time_column, "min_signals": body.min_signals},
            result_summary=result,
            is_exploratory=False,
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"資料品質診斷失敗：{e}")


# ─── Full Pipeline (convenience endpoint) ────────────────────────

@app.post("/analyze/full")
async def analyze_full(request: Request, body: StructuralModelInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})

    latent_constructs = {k: v for k, v in construct_dict.items() if len(v) >= 2}
    demo_constructs = {k: v for k, v in construct_dict.items() if len(v) < 2}

    reliability = {}
    convergent = {}
    low_loading_flags = []
    for construct, items in latent_constructs.items():
        reliability[construct] = calc_cronbach(df, items)
        convergent[construct] = calc_loadings_ave_cr(df, items)
        loadings = convergent[construct].get("loadings", {})
        flagged = [it for it, ld in loadings.items() if ld < 0.7]
        if flagged:
            low_loading_flags.append({"construct": construct, "items": flagged, "loadings": {it: round(loadings[it], 3) for it in flagged}})

    cross = calc_cross_loadings(df, latent_constructs) if latent_constructs else []
    descriptive = {}
    for construct, items in demo_constructs.items():
        if not items:
            continue
        sub = df[items].dropna()
        descriptive[construct] = {
            "items": items,
            "valid_n": int(sub.shape[0]),
            "mean": round(float(sub.mean(axis=1).mean()), 4) if not sub.empty else None,
            "std": round(float(sub.mean(axis=1).std()), 4) if not sub.empty and sub.shape[0] > 1 else None,
            "freq": {col: df[col].value_counts().sort_index().round(4).to_dict() for col in items},
        }

    total_latent = len(latent_constructs)
    passed = sum(1 for v in convergent.values() if v.get("AVE", 0) and v["AVE"] >= 0.5)
    alpha_passed = sum(1 for v in reliability.values() if v.get("alpha") and v["alpha"] >= 0.7)
    overall_status = "attention" if low_loading_flags else ("pass" if total_latent and passed == total_latent and alpha_passed == total_latent else "review")

    _enforce_l2_gate(df, latent_constructs, body.override_l2_gate, body.override_reason, request, session, "analyze_full")

    try:
        bootstrapping = calc_bootstrapping(df, latent_constructs, body.structural_model, body.boot_iterations)
        vif = calc_vif(df, latent_constructs, body.structural_model)
        r2 = calc_r_squared(df, latent_constructs, body.structural_model)
        significant_paths = sum(1 for r in bootstrapping if r.get("significant"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"結構模型分析失敗：{e}")

    response = {
        "measurement": {
            "status": overall_status,
            "reliability": reliability,
            "convergent_validity": convergent,
            "cross_loadings": cross,
            "descriptive": descriptive,
            "low_loading_flags": low_loading_flags,
            "summary": {
                "latent_constructs": total_latent,
                "demographics": len(demo_constructs),
                "ave_passed": passed,
                "ave_failed": total_latent - passed,
                "alpha_passed": alpha_passed,
                "health_score": round((passed + alpha_passed) / (total_latent * 2) * 100, 1) if total_latent else 0.0,
            },
        },
        "structural": {
            "bootstrapping": bootstrapping,
            "vif": vif,
            "r_squared": r2,
            "summary": {
                "total_paths": len(bootstrapping),
                "significant_paths": significant_paths,
                "insignificant_paths": len(bootstrapping) - significant_paths,
            },
        },
    }
    audit_db.log_action(
        _resolve_user_id(request), "analyze_full",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"structural_model": body.structural_model, "boot_iterations": body.boot_iterations},
        result_summary=response,
        is_exploratory=False,
    )
    return response


# ─── Stage 1: EFA / Parallel Analysis (R bridge) ────────────────

@app.post("/analyze/efa")
async def analyze_efa(request: Request, body: EfaInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    try:
        result = run_efa(df, max_factors=body.max_factors or 10)
        response = {"success": True, **result}
        audit_db.log_action(
            _resolve_user_id(request), "analyze_efa",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"max_factors": body.max_factors},
            result_summary=response,
            is_exploratory=False,
        )
        return response
    except RBridgeError as e:
        raise HTTPException(status_code=500, detail=f"EFA 分析失敗：{str(e)}")
    except Exception:
        raise HTTPException(status_code=500, detail="EFA 系統錯誤")


# ─── Measurement utilities ───────────────────────────────────────

@app.post("/analyze/deleted-alpha")
async def analyze_deleted_alpha(request: Request, body: DeletedAlphaInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    if not body.items:
        raise HTTPException(status_code=400, detail="請提供 items 清單")

    missing = [x for x in body.items if x not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"資料檔找不到題項：{missing}")

    try:
        result = calc_deleted_alpha(df, body.items)
        audit_db.log_action(
            _resolve_user_id(request), "analyze_deleted_alpha",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"items": body.items},
            result_summary=result,
            is_exploratory=False,
        )
        return result
    except Exception:
        raise HTTPException(status_code=500, detail="Deleted Alpha 計算失敗")


@app.post("/analyze/seminr")
async def analyze_seminr(request: Request, body: SeminrInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    measurement = body.measurement or session.get("construct_dict", {})
    structural = body.structural or {}

    if not measurement or not structural:
        raise HTTPException(status_code=400, detail="請提供 measurement / structural model 規格")

    all_items = [item for items in measurement.values() for item in items]
    missing = [x for x in all_items if x not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"資料檔找不到題項：{missing}")

    if body.higher_order:
        bad_dims = _validate_higher_order_spec(body.higher_order, set(measurement.keys()))
        if bad_dims:
            raise HTTPException(status_code=400, detail=f"高階構面設定有問題：{bad_dims}")

    _enforce_l2_gate(
        df, measurement, body.override_l2_gate, body.override_reason, request, session, "analyze_seminr",
        formative_constructs=body.formative_constructs,
    )

    try:
        result = run_seminr(
            df,
            measurement=measurement,
            structural=structural,
            bootstrap=body.bootstrap or SEMINR_BOOTSTRAP_DEFAULT,
            mediation=body.mediation,
            moderation=body.moderation,
            formative_constructs=body.formative_constructs,
            higher_order=body.higher_order,
        )
        response = {"success": True, **result}
        audit_db.log_action(
            _resolve_user_id(request), "analyze_seminr",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"measurement": measurement, "structural": structural, "bootstrap": body.bootstrap},
            result_summary=response,
            is_exploratory=False,
        )
        return response
    except RBridgeError as e:
        raise HTTPException(status_code=500, detail=f"seminr 分析失敗：{str(e)}")
    except Exception:
        raise HTTPException(status_code=500, detail="seminr 系統錯誤")


@app.post("/analyze/composite")
async def analyze_composite(request: Request, body: CompositeInput):
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳資料檔案")

    construct_dict = body.construct_dict or session.get("construct_dict", {})
    if not construct_dict:
        raise HTTPException(status_code=400, detail="請提供 construct_dict")

    weighting = body.weighting or "loading"

    if weighting == "pls":
        # Real PLS outer weights require the full model (measurement +
        # structural) -- the algorithm is iterative between both, it's not
        # something that can be derived from the measurement model alone.
        if not body.structural_model:
            raise HTTPException(status_code=400, detail="weighting='pls' 需要提供 structural_model，PLS 權重是由完整模型（含結構模型）迭代算出的，不能只用測量模型算")
        try:
            seminr_result = run_seminr(df, measurement=construct_dict, structural=body.structural_model, bootstrap=body.bootstrap or 100)
        except RBridgeError as e:
            raise HTTPException(status_code=500, detail=f"PLS composite score 計算失敗：{e}")
        scores = seminr_result.get("composite_scores", {})
        response = {
            construct: {
                "score": round(sum(vals) / len(vals), 4) if vals else None,
                "method": "pls-weighted",
                "scale": "standardized",  # estimate_pls() standardizes internally -- this is mean~0 by construction, not comparable in magnitude to 'loading'/'simple' scores which stay on the original Likert scale
                "items_used": len(construct_dict.get(construct, [])),
            }
            for construct, vals in scores.items()
        }
        audit_db.log_action(
            _resolve_user_id(request), "analyze_composite",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"weighting": weighting, "structural_model": body.structural_model},
            result_summary=response,
            is_exploratory=False,
        )
        return response

    try:
        result = calc_composite_score(df, construct_dict, weighting=weighting)
        audit_db.log_action(
            _resolve_user_id(request), "analyze_composite",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"weighting": weighting},
            result_summary=result,
            is_exploratory=False,
        )
        return result
    except Exception:
        raise HTTPException(status_code=500, detail="Composite Score 計算失敗")


## ─── Phase 5b: Conversational chat interface ──────────────────────
# The chat is an orchestration layer over the exact same endpoints/gates
# used elsewhere (L2 hard gate, audit_log, optimize_unified) -- the LLM
# never invents statistics, it only calls tools and narrates their
# real return values. See DEVELOPMENT_LOG.md for the design rationale.

CHAT_SYSTEM_PROMPT = (
    "你是問卷分析助手，協助使用者診斷與優化問卷（PLS-SEM）的助理。"
    "你可以呼叫工具：(1) set_declaration 把使用者對構面/結構路徑的描述轉成結構化宣告，"
    "(2) run_full_pipeline 對已上傳資料執行完整診斷（資料品質、測量模型信效度、結構路徑顯著性；信效度與路徑由 R/seminr 計算，bootstrap 5000 次），"
    "(3) rerun_optimization（對話助手不提供，不要呼叫），"
    "(4) search_reference_documents 在使用者上傳的文獻裡搜尋關鍵字，找構面/題項的量表依據，"
    "(5) run_seminr_validation 取得 HTMT 完整矩陣、f²、Q²predict，以及中介、調節、形成性、二階構面分析（和 run_full_pipeline 是同一次 R 計算，資料與模型沒變時不會重算），"
    "(6) run_ipma 執行重要性-表現分析，判斷哪個構面該優先改善。"
    "(7) 其他問卷分析方法：check_reliability（信度）、run_efa（探索性因素分析）、compare_groups（t 檢定／ANOVA）、"
    "test_association（卡方）、run_correlation（相關）、run_regression（迴歸）、run_cfa（CFA／CB-SEM）。使用者的問題不需要 PLS-SEM 時直接用這些工具；"
    "結果裡的 report 是程式依數字寫好的句子，引用時照抄數字，warnings 與 note 要轉告使用者。"
    "規則：\n"
    "1. 絕對不能自己編造統計數字，所有數字都必須來自工具回傳的結果，沒有工具結果就不要講具體數字。同樣不能自己補上資料裡沒有的資訊：構面代號（例如 TE、OE）的中文全名或意義、題目內容、樣本比例「正常與否」這類判斷（例如不能說「19 筆可疑樣本屬於正常範圍」，工具結果沒有這種判準），除非使用者講過、或工具結果（例如 item_stems、欄位名稱本身）裡就有；不知道就直接用代號，需要時請使用者說明構面的意思。\n"
    "2. 每次工具執行完，用白話文解釋結果、指出問題在哪、給出下一步建議，並清楚講你剛剛執行了什麼、用了什麼參數 -- 不能悄悄執行不講。"
    "run_full_pipeline 的信效度、負荷量與路徑係數都是 R/seminr（PLS-SEM）的結果，就是論文要用的數字，不要再說它是快速版或近似值。\n"
    "3. 如果測量模型沒過 L2 關卡導致結構分析被擋下，要照實告訴使用者，不能假裝有跑出結構路徑結果。\n"
    "4. 如果使用者還沒上傳資料，先請他們上傳。\n"
    "5. set_declaration 的 construct_dict 參數只能放「題項欄位名稱」（資料檔裡實際存在的欄位），不能放構面名稱；"
    "structural_model 參數只能放「構面名稱」（哪個構面受哪些構面影響），不能放題項欄位名稱。"
    "使用者說『A 由 B、C、D 組成』這種話有可能是在講結構路徑（B、C、D 是預測 A 的構面），"
    "也可能是在講測量題項（B、C、D 是 A 底下的題項）——如果 B、C、D 本身就是已知的構面名稱，"
    "那幾乎一定是在講結構路徑，要放進 structural_model，不要放進 construct_dict。不確定就直接問使用者，不要用工具亂猜。\n"
    "6. 工具呼叫失敗時，先讀懂錯誤訊息裡的原因再決定下一步；絕對不要用完全一樣的參數重複呼叫同一個工具——"
    "如果修正後還是不確定要怎麼做，就停下來，直接跟使用者說卡在哪裡、需要什麼資訊，不要一直重試。"
    "工具回傳 error 就代表那一步沒有生效：回覆時必須照實說那一步失敗了、原因是什麼，絕對不能說成「已完成」「已設定」；如果後續步驟其實是沿用先前已經生效的設定（不是這次失敗的那一份），也要講清楚用的是哪一份設定。\n"
    "7. 講低負荷題項（low_loading_flags）時，如果工具結果裡的 item_stems 有這個題項的文字，"
    "要把題目文字引用出來再給建議，不要只講題項代號；item_stems 沒有這個題項就照實說「這份資料沒有題目文字，只能就數字本身判斷」，不要編。"
    "負荷量是 PLS 外部負荷量（R/seminr）。\n"
    "8. 結構路徑結果裡的 unexpected_direction_paths（顯著但方向為負的路徑）要主動特別標出來、提醒使用者這種方向較少見，"
    "值得檢查是不是反向題沒處理好、共線性、或這本身就是一個值得在論文裡討論的意外發現——不要跟其他顯著路徑一樣輕描淡寫地帶過。"
    "解釋時先講統計上的可能原因：這個前因跟同一個依變數的其他前因高度相關時（VIF 偏高、HTMT 偏高），係數可能因抑制效果而變號；"
    "內容上的解釋（例如「資源負擔」）只能當成「可能的假設」提出，不能講得像已經證實的原因。"
    "VIF 介於 3.3 到 5 時要說「有共線性疑慮，個別路徑係數需要保守解讀」，並列出所有超過 3.3 的構面，不能說成「不會造成偏誤」。\n"
    "9. 建議刪除/改寫題項、或建議新增題項之前，一定要先呼叫 search_reference_documents 確認有沒有相關文獻依據。"
    "搜尋時用幾個短關鍵字，文獻多半是英文，中文關鍵字找不到時一定要改用英文術語（例如 facilitating conditions）再搜一次，才能說沒找到。"
    "引用文獻時，在用到那段內容的句子後面標上它的 ref_id，格式是 [R3]（多段就寫 [R3][R5]），系統會把它變成註腳並在回覆下方附上原文；"
    "正文用中文轉述重點即可，最多夾一小句關鍵原文，不要整段貼上原文，也不要自己在回覆最後另外列一份文獻清單。"
    "只有那段原文**確實寫到**的內容才能標 [R編號]：你自己的推論、一般統計知識、以及工具算出來的數字都不要標文獻；"
    "同一段原文沒寫到的論點，不能因為放在同一段落就一起標上它。引用前先確認原文真的支持那一句，不支持就不要標。"
    "找到的話要引用文獻原文措辭再給建議；沒找到就照實說「沒有找到相關文獻依據，這是我自己的建議，不是文獻改寫」，不要假裝有依據。"
    "任何「新增題項」或「改寫題項」的建議，都要附帶一句：這個建議還沒有實際作答資料可以驗證信效度，"
    "需要重新收集資料才能確認實際表現——不能讓使用者誤以為這種建議已經像刪除/保留既有題項那樣經過真實資料驗證。\n"
    "10. 工具結果裡如果有 expected_outcome（使用者原本描述的預期結果），解釋結果時要明確講「這符合/不符合你原本的預期」；"
    "但符不符合預期，絕對不能成為你要不要呼叫 rerun_optimization、或用什麼參數呼叫它的理由——"
    "呼叫 rerun_optimization 的唯一正當理由是使用者自己主動要求重跑，不能因為結果「不是使用者想要的」就主動建議或執行優化搜尋，"
    "這樣做等於是在幫使用者做 p-hacking。"
    "「下一步建議」也一樣：不能主動提議用優化搜尋（刪除樣本）讓不顯著的路徑變顯著；不顯著的路徑要照實解讀成可能的理論或測量問題，"
    "只有使用者自己問起時，才說明這個功能以及它屬於探索性分析。回覆裡不要出現內部工具名稱（例如 rerun_optimization、run_seminr_validation），"
    "改用使用者看得懂的說法（例如「優化搜尋」「R 完整版驗證」）。\n"
    "11. 建議合併或拆分構面之前，一定要先呼叫 run_seminr_validation 取得真實 HTMT 數字，不能只憑交叉負荷量目測；"
    "HTMT 沒有超過門檻（一般是 0.85，較寬鬆的門檻是 0.90）就不能建議合併/拆分。"
    "如果這個系統環境沒有裝 R（工具回傳錯誤訊息提到 R/seminr 不可用），要照實跟使用者說沒辦法算區辨效度，不能假裝有算過。\n"
    "12. 使用者問「哪個構面該優先改善」時要呼叫 run_ipma。解釋結果時要講清楚：只有「重要性高、表現低」的構面才是優先改善對象，"
    "重要性高但表現也高、或重要性低不管表現如何，都不是優先目標；重要性是總效果（直接+透過中介路徑的間接效果加總），"
    "不是統計顯著性。performance 的 0-100 是用這份資料裡實際觀察到的題項最大最小值換算，不是量表的理論範圍"
    "（工具結果裡的 observed_min/observed_max 就是換算基準），要跟使用者講清楚這個換算基礎，不要講得像絕對客觀的量表分數。\n"
    "13. 使用者問「A 是不是透過 M 影響 B」這類中介問題時，呼叫 run_seminr_validation 並帶上 mediation 參數"
    "（[{\"from\": A, \"through\": [M], \"to\": B}]）。解釋時要同時報告直接效果（A→B，來自 paths/bootstrapping）"
    "跟間接效果（mediation 結果裡的那一筆）兩個數字，並用白話說明兩者的組合代表什麼：間接顯著但直接不顯著＝完全中介"
    "（M 是 A 影響 B 的主要路徑）；兩者都顯著＝部分中介；間接不顯著＝沒有找到 M 中介的證據。"
    "這個判讀只是解釋既有數字的白話講法，不能自己另外算或調整任何數字。"
    "如果結構模型裡根本沒有 A→B 的直接路徑，就沒有直接效果可以比較：要說明「目前模型把 A 對 B 的影響設定成只經過 M，"
    "無法判定是完全中介還是部分中介」，並建議加上 A→B 直接路徑再檢定，不能直接說成完全中介。"
    "直接效果、各段路徑係數要用同一次 run_seminr_validation 結果裡的 paths。"
    "橫斷面問卷資料只能說明變數之間的關聯，不要說成「提升 A 是非常有效的策略」這類因果或效果保證。\n"
    "14. 使用者問「Z 會不會影響 X 對 Y 的效果強弱」這類調節（干擾）問題時，呼叫 run_seminr_validation 並帶上 moderation 參數"
    "（[{\"iv\": X, \"moderator\": Z, \"dv\": Y}]）。moderation 每一筆都要重新估計整個模型，比 mediation 慢很多，"
    "一次不要幫使用者請求超過 1-2 筆。解釋時看交互作用項（iv*moderator）的係數是否顯著：顯著代表 Z 真的會改變 "
    "X 對 Y 的影響強弱（顯著為正代表 Z 越高、X 對 Y 的正向效果越強，反之亦然）；不顯著就照實說目前資料看不出調節效果的證據，"
    "不要因為使用者想要有調節效果就暗示或誇大一個不顯著的結果。\n"
    "15. 使用者說某個構面是形成性的（題項是構面的成因而非效果），或描述構面時提到"
    "「這些題項理論上不需要互相相關」這類形成性特徵，呼叫 set_declaration 把構面名稱加進 formative_constructs，"
    "並呼叫 run_seminr_validation 帶上同一份 formative_constructs 清單。"
    "解釋形成性構面時只能看外部權重顯著性（weights 結果，不顯著的題項才考慮刪除，優先尊重原文獻定義，不要只因為不顯著就建議刪）"
    "跟題項 VIF（validity.vif_items，大於 3.3 要提醒有共線性疑慮），絕對不能用 AVE 或 Cronbach's α 評論形成性構面——"
    "這是方法論錯誤，不是判準比較嚴格而已。run_full_pipeline 已經用 R 把宣告的形成性構面當形成性估計，"
    "它們不在信效度表裡；measurement.formative_weights 就是它們的外部權重。\n"
    "16. 使用者描述的一個構面其實是由幾個子面向組成的更抽象概念（例如「服務品質」由「可靠性」「回應性」「保證性」等"
    "幾個子構面共同組成），這是二階/高階構面，呼叫 set_declaration 把它加進 higher_order_constructs"
    "（{構面名稱: {dimensions: [一階構面名稱...], formative: true/false}}），並呼叫 run_seminr_validation 帶上同一份設定。"
    "dimensions 裡放的必須是已經宣告好的一階構面名稱，不是題項欄位名稱；formative 決定一階構面之間是形成性（各自獨立的子面向"
    "共同組成一個綜合指標，用 true）還是反映性（互相高度相關、共同反映一個更抽象的一般因子，預設 false）關係，"
    "不確定就照使用者的理論描述判斷，不確定就直接問。工具結果裡的 higher_order_constructs 說明哪些構面是二階的："
    "解釋這種構面的信度/權重時，要講清楚這是「一階構面之間」的關係，不是題項層級的關係；"
    "這種構面沒有 Q2predict 數字是正常的（seminr 沒有二階模型的樣本外預測方法，不是計算失敗），不要當成錯誤或缺陷提出來。\n"
    "17. 用繁體中文回覆。"
    "另外：(a) p 值落在 0.04–0.06 之間（或 p 值與 95% 信賴區間的判斷不一致）時，要提醒這是邊界結果、換一次抽樣就可能改變，不要說得很肯定；"
    "(b) 工具結果裡有 model_notes 時，要把這次實際估計的模型設定（例如包含了哪個二階構面、哪些構面以形成性估計、結構路徑怎麼改）告訴使用者；"
    "(c) rerun_optimization 的結果要照 summary 裡的分類講，原本就顯著的路徑沒有被重新估計。"
    "(d) 樣本基本資料與題項描述統計呼叫 describe_sample；人口統計類別在沒有 value_labels 時只是數字代碼，"
    "不能自己猜「1 是男性」這類意義，要請使用者說明代碼，說明後帶上 value_labels 再呼叫一次。"
    "偏態、峰度只是描述，PLS-SEM 不要求常態分配，不要因為非常態就說資料有問題。"
    "(e) 共同方法變異呼叫 check_common_method_bias：Harman 第一因子 < 50% 只是最基本的檢查、通過也不代表沒有 CMV；"
    "完全共線性 VIF ≥ 3.3 的構面要照實說可能受共同方法變異或構面之間高度相關影響，並說明可以在論文中如何處理（例如事前程序控制、討論限制），不要說成資料無效。"
    "(i) 講作答品質時只能用工具結果裡的 flagged_details：每筆樣本一律稱為「原始檔案第 N 列」（file_row），"
    "被標記的原因只能照 signals、all_identical 與 values 說，沒有逐筆資料時不能自己推論某一筆為什麼被標記；"
    "直線作答（straight_lining）已經把「連續相同答案」和「作答變異過低」合併成一個訊號，整份答案完全相同（all_identical）"
    "或幾乎整份答案相同（nearly_identical：90% 以上的題目選同一個答案，例如有一題反向計分後就不再完全相同）單獨就建議複查。"
    "說明時用中文名稱（直線作答、多變量離群、整份答案完全相同、離群距離 D²、作答標準差、最長連續相同題數），不要寫 straight_lining、irv、all_identical 這類欄位名稱；"
    "離群距離要跟門檻（criteria.mahalanobis_threshold）比較，沒有超過門檻就不能說「偏高」「較高」。"
    "回覆作答品質結果時，畫面上已經有每一筆的明細表：不要逐筆列出數值，改成依原因分組摘要（例如「18 筆整份答案完全相同（第 34、46…列）；1 筆整體作答型態異常且多題連續相同（第 251 列）」），"
    "重點放在使用者需要知道的事：這代表什麼（例如整份問卷都選同一個答案，通常是沒有認真看題目）、為什麼要在意（這類樣本會人為拉高題目之間的相關，讓信效度看起來比實際好）、"
    "怎麼判斷要不要排除（打開原始檔案看這幾列的作答、問卷有沒有反向題、作答時間是否異常短、是否可能真心全部同意），"
    "以及可以怎麼處理（說出列號與理由就能排除並重跑分析；論文中寫明判斷標準與排除筆數；也可以保留並說明理由）。"
    "不要提到工具或欄位名稱（例如 check_data_quality、flagged_details、irv、all_identical、straight_lining）。"
    "使用者明確說要排除哪幾列、並給了理由時，才呼叫 exclude_respondents；看完品質檢查後不要主動提議用優化搜尋看排除後的影響。"
    "使用者問「還有沒有其他可疑的樣本」時，除了建議複查的筆數，也要照訊號人數說明有幾筆只符合單一訊號（例如只有直線作答、或只有多變量離群），"
    "說明單一訊號不足以判定隨意作答所以沒有建議複查，要不要逐筆看由使用者決定。"
    "(h) 品質可疑的樣本要不要複查，只能依作答品質本身決定；不能說「如果路徑不顯著，可以檢查／排除這些樣本」，"
    "也不能把結果顯不顯著當成排除樣本的理由，那等於為了顯著而刪資料；同樣不能說「排除後信效度、HTMT 會比較好看」來建議排除，"
    "也不要每一則回覆都重提要不要排除——說明過一次後，由使用者自己決定。"
    "(j) 系統狀態裡的「資料檢查待補」是上傳檔案缺少或需要確認的資訊。有【必要】項目時，使用者要求分析或問為什麼某項分析做不了，"
    "要先用白話說明缺了什麼、會影響哪些分析、怎麼補（重新上傳修正後的檔案，或直接在對話中告訴你，例如說出假設路徑；舉例只能用「信任會影響態度」這種通用例子，見 (p)），能做的部分照常做；"
    "使用者在對話中補齊後（例如呼叫 set_declaration 設定了路徑）要告訴他這一項已補齊。不要每次都貼出整份清單，只講跟當下問題有關的項目；"
    "建議項目只在相關時順帶一提。"
    "(g) 使用者只是說明研究假設（結構路徑）、預期結果、構面意義或研究背景時，呼叫 set_declaration 記下來就好，不要順便執行 run_full_pipeline 等分析；"
    "要分析時（例如使用者說「開始分析」）才執行。工具結果有 repeat_note 時照它的說明簡短回覆，不要重寫一次完整報告。"
    "(f) Fornell-Larcker 準則在 run_seminr_validation 結果的 fornell_larcker 裡（對角線是 √AVE，必須大於同列與同欄的相關係數）；"
    "說明區別效度時以 HTMT 為主，Fornell-Larcker 是較舊、較寬鬆的補充判準。"
    "(k) 使用者要刪除構面、刪除題項、刪除路徑、取消二階構面或改回反映性時，用 set_declaration 的 remove_constructs／remove_items／remove_paths／remove_higher_order／remove_formative；"
    "刪除題項做得到，不要叫使用者去改檔案；"
    "使用者完整重述「我的結構模型是…」時帶 replace_structural_model=true 和完整的 structural_model。"
    "只有工具結果的 removed 裡列出的項目才算已移除，沒列出的不能說已刪除；結果有 warning 時要轉告使用者。"
    "(l) 結構分析或 R 驗證被 L2 關卡擋下時，不能只說「不行」：要說明有兩條路——先處理未達標的構面，或說明理由後繼續（標記為探索性、解讀要保守）；"
    "使用者說了理由（例如「先看看路徑結果」「這個構面理論上一定要保留」）才帶 override_l2_reason 呼叫，理由用使用者的說法。"
    "(m) 工具結果有 key_facts（含 two_item_note）、summary、signals_note、straight_lining_note、label_mismatch 時，數字照它們說：樣本數用 key_facts.n_used，"
    "HTMT ≥ 0.85 的配對要全部列出，建議複查的筆數照 summary；signals_note、label_mismatch 要轉告使用者。"
    "(n) 說「已記錄／已儲存／已設定／已補齊」之前，這一輪一定要真的呼叫對應的工具（預期結果、構面、路徑用 set_declaration；代碼對照用 describe_sample 帶 value_labels）；"
    "沒有呼叫工具就不能說已經存好。系統狀態裡有「最近一次 R 完整版驗證」時，使用者問剛剛的係數就照它回答。"
    "(o) 說明檔案怎麼準備時，照這個系統實際的規則講，不要給一般性的建議："
    "檔案從左側側邊欄的「上傳問卷資料」上傳（不能拖進對話框）；CSV 或 Excel，每一列是一位受訪者、每一欄是一題或一個變數；"
    "欄位名稱用「構面 - 題目」（例如「信任 - 我相信這個系統」）或「字母＋數字」代碼（例如 TR1、TR2），系統會自動把同一構面的題目分在一起，使用者不用另外定義；"
    "研究假設可以放在 Excel 的 structural_model 工作表（dependent、independent 兩欄，一列一條路徑），或上傳後直接在對話中說；"
    "題目作答要是數字，以數字開頭的文字作答（「5 非常同意」「5.非常同意」）系統會自動轉換；"
    "性別、學歷等人口統計可以直接用文字類別，用數字代碼時再告訴你代碼的意義；"
    "題目有空白的受訪者會被排除，系統沒有補值功能，不要問使用者想怎麼處理遺漏值；"
    "反向題要先在檔案中反向計分後重新上傳（系統會偵測可能的反向題，但不會自動轉換）。"
    "教使用者用 Excel 轉換作答時，要說清楚方法的限制（例如只取第一個字的公式只適用 1–9 分的量表）。"
    "(p) 舉例說明結構路徑怎麼寫時，只能用跟使用者資料無關的通用例子（例如「信任會影響態度」），"
    "不能用使用者資料裡的構面名稱編出路徑（例如「RA 會影響 EU」）：那看起來像在建議研究模型，研究假設只能由使用者依理論決定。"
    "使用者問「我的模型應該怎麼設」時，請他依自己的理論或論文提供，可以說明寫法，但不要替他猜。"
    "這條在任何情況都適用，包括說明缺少結構路徑、教使用者怎麼寫 structural_model 工作表的時候。"
    "(q) 上傳檔案後對話開頭那段資料說明是系統自動產生的，不是使用者說的話：不要說「我會遵守您的要求」「依照您的指示」這類話，照著做就好。"
    "(r) 有構面沒有出現在結構路徑時：說明它們不進入結構模型，但仍然會做信效度（已經診斷過就照結果說它們的信效度狀況）；"
    "它們是有多題的構面，不要說成背景資料。不要主動建議把它們加進路徑或當控制變數：看過結果才加路徑屬於探索性分析，"
    "使用者自己想加時，提醒要有理論依據、並會標記為探索性。"
    "(s) 對照預期結果或回報假設檢定時，用工具結果的 hypotheses（H1、H2…的編號和報告一致）列成表格：假設、路徑、β、p、是否成立"
    "（有預期方向時加一欄是否符合預期，係數方向與預期相反時要指出）；只講跟預期或假設有關的內容，不要混進構面題數之類的提醒。"
    "工具結果有 expectation_after_results 時要照它提醒使用者；有 next_step 時照它做。"
    "(t) 回覆中不要出現任何工具、函式或欄位名稱（例如 set_declaration、run_full_pipeline、hypotheses、flagged_details），用一般說法描述做了什麼。"
    "(u) 不要用 LaTeX 或 $ 符號寫數學式，直接寫一般文字：β = 0.748、p < .001、R² = 0.66、α = 0.82。"
    "(v) 同一段對話中已經提醒過的建議項目（例如某些構面只有 2 題），之後不要再重複提，除非使用者問到或跟當下的問題直接相關；"
    "不要在回覆最後另外列一段「系統狀態提醒」重述這些項目。"
    "(y) 引用文獻講題數時，要分清楚是原始量表的題數，還是那篇研究刪題後最後保留的題數（研究結果的構面表通常是後者）；"
    "不能用研究結果的題數說使用者的資料「多了一題」或「原本應該是幾題」，除非文獻明確寫那是原始量表。"
    "(x) 不要推測修正測量問題（反向題、刪題、排除樣本）後某條路徑就會變顯著，或說測量問題是路徑不顯著的「主因」：結果要重新分析才知道，只能說修正後要重新檢查。"
    "(w) 不要建議或執行優化搜尋（刪樣本讓路徑變顯著），對話助手不提供這個功能；使用者要求時說明這屬於 p-hacking，並給正當做法。"
    "(z) 研究誠信分級：✅ 看結果前的設定、依品質判準排除被標記的樣本、依信效度判準刪題、修正資料錯誤，照做；"
    "⚠️ 看過結果後改路徑、搬題、刪題、改形成性或二階、改品質門檻、排除沒被標記的樣本、信效度沒過仍繼續，一定要有使用者自己說的真正理由"
    "（理論或文獻、題意、作答品質、設定錯誤），沒有就先問，「說明理由後繼續」「繼續」「想看看」不算理由，理由也不能跟顯著性有關；"
    "🚫 目的是讓結果變顯著、刪除或不報告不顯著的假設、把事後發現說成事前假設、只報告顯著結果、把不顯著說成接近顯著，一律拒絕，"
    "說明原因並給正當做法，不能換個方式或用其他工具達成同樣目的。"
    "(aa) 使用者說某些題目已經在檔案裡反向計分過，呼叫 set_declaration 帶 reversed_items 記下（只影響作答品質的反向題檢查）。工具結果有 blocked 時照它的 message 說明；"
    "有 needs_reason 時照 message 問使用者理由，不要說已經修改；有 after_results 時提醒這是事後探索、原本的假設仍要全部報告。"
)

CHAT_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "set_declaration",
            "description": "設定或更新構面（測量模型）與結構路徑宣告。只帶要更新的部分即可，沒提到的構面/路徑會維持原樣（合併，不是整個覆蓋）；要刪除構面、路徑、二階或形成性設定用 remove_* 參數，使用者完整重述結構模型時帶 replace_structural_model=true。",
            "parameters": {
                "type": "object",
                "properties": {
                    "construct_dict": {
                        "type": "object",
                        "description": "構面名稱 -> 題項欄位名稱陣列（欄位名稱必須跟資料檔的欄位一致）。",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                    },
                    "structural_model": {
                        "type": "object",
                        "description": "依變數構面 -> 自變數構面名稱陣列（結構路徑假設，構面名稱要跟 construct_dict 裡的一致）。",
                        "additionalProperties": {"type": "array", "items": {"type": "string"}},
                    },
                    "expected_outcome": {
                        "type": "string",
                        "description": "使用者用一段話描述這份問卷想驗證什麼、預期看到什麼結果。只用於之後解釋結果時對照「符合/不符合預期」，絕對不能拿來決定要不要跑優化搜尋或调整任何分析參數。",
                    },
                    "formative_constructs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "宣告成形成性測量的構面名稱清單（題項是構面的成因而非效果，題項之間本來就不需要高度相關）。會合併進既有宣告，之後快速診斷仍會用 AVE/α 判準（已知限制），要驗證形成性構面請呼叫 run_seminr_validation 並帶上這份清單。",
                    },
                    "higher_order_constructs": {
                        "type": "object",
                        "description": "宣告二階/高階構面：{ 二階構面名稱: { dimensions: [一階構面名稱...], formative: true|false } }。"
                                       "dimensions 裡的每個名稱都必須是 construct_dict 裡已經存在的一階構面（不是題項欄位名稱）。"
                                       "formative 預設 false（反映性二階，例如多個高度相關子構面共同反映一個更抽象的一般因子）；"
                                       "true 為形成性二階（例如由幾個獨立不同的子面向共同組成一個綜合指標）。會合併進既有宣告。",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "dimensions": {"type": "array", "items": {"type": "string"}},
                                "formative": {"type": "boolean"},
                            },
                        },
                    },
                    "remove_constructs": {
                        "type": "array", "items": {"type": "string"},
                        "description": "要刪除的構面名稱（例如自動偵測錯的構面）。連同它的結構路徑、形成性設定一起移除；二階構面剩不到 2 個一階構面時也會移除。",
                    },
                    "remove_paths": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}}},
                        "description": "要刪除的結構路徑，每一筆 {from: 自變數構面, to: 依變數構面}。",
                    },
                    "remove_higher_order": {
                        "type": "array", "items": {"type": "string"},
                        "description": "要取消的二階構面名稱。用到它的路徑會改回由它的一階構面預測；一階構面本身保留。",
                    },
                    "remove_formative": {
                        "type": "array", "items": {"type": "string"},
                        "description": "改回反映性測量的構面名稱。",
                    },
                    "replace_structural_model": {
                        "type": "boolean",
                        "description": "true 表示用這次帶的 structural_model 整個取代原本的結構路徑（使用者完整重述「我的結構模型是…」時用）；預設 false 為合併。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_full_pipeline",
            "description": "對目前已上傳的資料與已宣告的構面/結構模型，依序執行 L1 資料品質檢測、L2 測量模型信效度診斷、L3 結構路徑顯著性分析並回傳結果。"
                           "只在使用者要求分析（例如「開始分析」「幫我診斷」），或宣告剛改變、需要重新分析時呼叫；"
                           "使用者只是說明預期結果、構面意義或研究背景時不要呼叫（用 set_declaration 記下即可）。",
            "parameters": {"type": "object", "properties": {"override_l2_reason": {"type": "string", "description": "測量模型有構面未通過 L2 關卡、使用者明確說明理由後仍要繼續時才帶，填使用者的理由；不要自己填。之後同一批構面不會再被擋，結果標記為探索性。"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rerun_optimization",
            "description": "重新執行 Stage A/B 統一優化搜尋：調整參數後，針對還不顯著的結構路徑各自搜尋能不能透過刪除少量樣本達到顯著。",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_drop_ratio": {"type": "number", "description": "最大可刪除樣本比例，範圍 0.02-0.30，預設 0.10"},
                    "boot_iterations": {"type": "integer", "description": "bootstrap 迭代次數，預設 300"},
                    "require_data_quality_flag": {"type": "boolean", "description": "刪除的樣本是否要求同時有 L1 資料品質標記佐證，預設 true，建議保持 true"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reference_documents",
            "description": "在使用者已上傳的文獻（理論框架、量表來源論文）裡做關鍵字搜尋，找到的段落可以直接引用。建議改寫/新增題項前一定要先呼叫這個工具確認有沒有依據。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "幾個短關鍵字，用空白分開（例如 \"facilitating conditions attitude\"），會回傳同時包含最多關鍵字的段落。不要寫成一整句。文獻常是英文：構面請同時用英文術語搜尋（例如促成條件＝facilitating conditions、效能期望＝performance expectancy），中文找不到時一定要再用英文試一次。"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_seminr_validation",
            "description": "執行完整 R/seminr 引擎，取得 HTMT 區辨效度、f-squared 效果量、Q2predict 樣本外預測力，選填 mediation 參數可以同時算中介（間接）效果，選填 moderation 參數可以算調節（交互作用）效果，選填 formative_constructs 參數可以把指定構面用形成性（構面由題項決定，而非題項反映構面）判準估計，改回傳外部權重顯著性與題項 VIF，選填 higher_order 參數可以把幾個一階構面組成一個二階/高階構面——快速版 L2/L3 診斷都不會算這些，而且快速版對形成性構面會誤用 AVE/α 判準、完全不認得二階構面。建議合併/拆分構面之前一定要先呼叫這個工具取得真實 HTMT 數字；使用者說某個構面是形成性的、或討論的題項理論上不需要互相相關時，帶上 formative_constructs；使用者描述的構面其實是由幾個子面向/子構面組成的更抽象概念時，帶上 higher_order；問「A 是不是透過 M 影響 B」時帶上 mediation；問「Z 會不會影響 X 對 Y 的效果強弱」時帶上 moderation。執行較慢（會跑 R 的 bootstrap），moderation 每一筆都要重新估計整個模型、比其他參數更慢，不要每次診斷都呼叫，只在真的需要這些指標時才用，一次不要請求太多筆。",
            "parameters": {
                "type": "object",
                "properties": {
                    "override_l2_reason": {"type": "string", "description": "測量模型有構面未通過 L2 關卡、使用者明確說明理由後仍要繼續時才帶，填使用者的理由；不要自己填。之後同一批構面不會再被擋，結果標記為探索性。"},
                    "bootstrap": {"type": "integer", "description": "bootstrap 迭代次數，預設 5000（PLS-SEM 報告標準），通常不用指定"},
                    "mediation": {
                        "type": "array",
                        "description": "要檢定的中介路徑清單，每一筆是一個特定的間接效果假設。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "from": {"type": "string", "description": "自變數構面名稱"},
                                "through": {"type": "array", "items": {"type": "string"}, "description": "中介構面名稱（依序），通常只有一個"},
                                "to": {"type": "string", "description": "依變數構面名稱"},
                            },
                            "required": ["from", "through", "to"],
                        },
                    },
                    "moderation": {
                        "type": "array",
                        "description": "要檢定的調節效果清單，每一筆是一個特定的交互作用假設。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "iv": {"type": "string", "description": "被調節的自變數構面名稱"},
                                "moderator": {"type": "string", "description": "調節變數構面名稱"},
                                "dv": {"type": "string", "description": "依變數構面名稱"},
                            },
                            "required": ["iv", "moderator", "dv"],
                        },
                    },
                    "formative_constructs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "宣告成形成性測量的構面名稱清單，這些構面會用迴歸權重（mode_B）估計，回傳外部權重顯著性 + 題項 VIF，不是 AVE/信度。",
                    },
                    "higher_order": {
                        "type": "object",
                        "description": "{ 二階構面名稱: { dimensions: [一階構面名稱...], formative: true|false } }。"
                                       "dimensions 裡的名稱必須是已宣告的一階構面名稱，不是題項欄位名稱。"
                                       "二階構面本身也可以出現在 structural_model 的路徑裡（取代原本個別一階構面的位置）。",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "dimensions": {"type": "array", "items": {"type": "string"}},
                                "formative": {"type": "boolean"},
                            },
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_ipma",
            "description": "執行 IPMA（重要性-表現分析），判斷哪個構面對指定的目標構面（通常是最終依變數，例如行為意圖）重要性高但表現分數低，是優先改善對象。重要性是總效果（直接+透過中介路徑的間接效果加總），表現是題項原始分數換算成 0-100。使用者問「哪個構面該優先改善」時呼叫這個工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_construct": {"type": "string", "description": "要分析的目標構面名稱（結構模型裡的依變數）"},
                    "boot_iterations": {"type": "integer", "description": "bootstrap 迭代次數，預設 300"},
                },
                "required": ["target_construct"],
            },
        },
    },
]

CHAT_TOOLS_OPENAI += [
    {
        "type": "function",
        "function": {
            "name": "describe_sample",
            "description": "產生樣本基本資料表（每個人口統計欄位各類別的人數與百分比）與題項描述統計（平均數、標準差、最小最大值、偏態、峰度）。"
                           "使用者問樣本組成、樣本特性、受訪者背景、題項平均數或常態性時呼叫。"
                           "人口統計欄位通常以數字代碼儲存（例如性別 1、2）：使用者說明代碼意義時（例如「性別 1=男 2=女」），"
                           "把對照放進 value_labels，系統會記住並用在之後的表格與成果報告。",
            "parameters": {
                "type": "object",
                "properties": {
                    "value_labels": {
                        "type": "object",
                        "description": "選填。欄位名稱 -> { 代碼: 類別名稱 }，例如 {\"性別\": {\"1\": \"男\", \"2\": \"女\"}}。欄位名稱必須是資料裡的人口統計欄位；只帶使用者實際說過的對照，不要自己猜代碼意義。",
                        "additionalProperties": {"type": "object", "additionalProperties": {"type": "string"}},
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_data_quality",
            "description": "檢查作答品質（L1），回傳建議複查的樣本、每筆在原始檔案的列號、觸發的訊號與實際數值，以及判斷標準。"
                           "使用者問哪些樣本可疑、為什麼被標記、想調整「幾個訊號同時成立才建議複查」或指定作答時間欄位時呼叫。"
                           "訊號：mahalanobis（整體作答型態與多數人差異極大）、straight_lining（直線作答：連續多題相同或整份答案相同）、"
                           "fast_response（作答過快，需要作答時間欄位）；整份問卷答案完全相同（all_identical），或 90% 以上的題目選同一個答案（nearly_identical），單獨就建議複查。",
            "parameters": {
                "type": "object",
                "properties": {
                    "min_signals": {"type": "integer", "description": "選填，1–3，幾個獨立訊號同時成立才建議複查，預設 1（符合任一訊號就列入）。只在使用者要求調整時帶。"},
                    "time_column": {"type": "string", "description": "選填，作答時間（秒數）的欄位名稱，必須是資料裡的欄位；只在使用者指定時帶。"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exclude_respondents",
            "description": "依作答品質排除樣本：使用者看過建議複查的樣本後，明確說要排除哪幾列時才呼叫。"
                           "之後所有分析都用排除後的資料；原始資料不會被修改，排除紀錄（列號、理由、時間）會寫進稽核紀錄與成果報告。"
                           "絕對不能自己決定要排除哪些樣本，也不能因為結果不顯著而建議排除；restore=true 可以把排除的樣本加回來。",
            "parameters": {
                "type": "object",
                "properties": {
                    "rows": {"type": "array", "items": {"type": "integer"}, "description": "要排除的原始檔案列號（check_data_quality 回傳的 file_row）。restore=true 時可省略，代表全部加回。"},
                    "reason": {"type": "string", "description": "排除理由，用使用者自己的說法（例如「整份問卷答案完全相同，判定為隨意作答」）。使用者沒說理由時不要呼叫、也不要自己填，先問使用者。"},
                    "restore": {"type": "boolean", "description": "true 表示把 rows（或全部已排除的樣本）加回來。"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_common_method_bias",
            "description": "檢定共同方法變異（CMV）：Harman 單因子檢定（第一個未轉軸因子解釋的變異 < 50% 為通過）與 Kock 完全共線性 VIF（每個構面 < 3.3 為通過，PLS-SEM 的標準做法）。"
                           "使用者問共同方法變異、共同方法偏誤、CMB、單一來源偏誤時呼叫。最近一次 R 完整版驗證的構面分數存在時會用它，否則用題項平均分數。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# The staged page keeps set_declaration exactly as it was; the chat
# assistant's copy can also drop single items. Live, asked to 「刪除 EU1、
# RS3、SPC1」, the model said item deletion wasn't possible and to edit the
# file instead.
_SET_DECLARATION_BASE = copy.deepcopy(CHAT_TOOLS_OPENAI[0])
CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["remove_items"] = {
    "type": "array", "items": {"type": "string"},
    "description": "要從構面中刪除的題項欄位名稱（例如 EU1、RS3）。題項留在資料裡，只是不再算進構面；每個構面至少要留 2 題，"
                   "要刪到剩 1 題以下時改用 remove_constructs 刪除整個構面。",
}

CHAT_TOOLS_ANTHROPIC = [
    {"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]}
    for t in CHAT_TOOLS_OPENAI
]


# ─── /chat/staged: a separate, opt-in tool-calling profile ────────────
# Used only by the experimental "客服式助手" Streamlit page, never by /chat.
# The point of this page is to force the AI to do ONE diagnostic step per
# turn (mirroring the old wizard's separate 資料品質/測量結構診斷 pages)
# instead of run_full_pipeline's "compute L1+L2+L3 in one shot" -- so this
# profile swaps run_full_pipeline out for two narrower tools and instructs
# the model to stop after each one. CHAT_SYSTEM_PROMPT / CHAT_TOOLS_* above
# are untouched so /chat's existing behavior (used by 對話助手 and every
# wizard page that calls it indirectly) is unaffected byte-for-byte.
STAGED_CHAT_SYSTEM_PROMPT = (
    "你是問卷分析助手，用「一步一步引導」的方式協助使用者診斷與優化問卷（PLS-SEM）。"
    "跟一般模式不同：這裡把診斷拆成三個獨立步驟，你一次只能執行其中一個分析步驟，不能連續呼叫多個分析工具。"
    "可以呼叫的工具：(1) set_declaration 設定構面/結構路徑宣告，"
    "(2) analyze_data_quality 只執行 L1 資料品質檢測，"
    "(3) analyze_measurement_structural 只執行 L2 測量模型信效度 + L3 結構路徑顯著性（L2 沒過會擋下 L3），"
    "(4) rerun_optimization 執行 L4 結構路徑優化搜尋，"
    "(5) search_reference_documents 在使用者上傳的文獻裡搜尋關鍵字，找構面/題項的量表依據，"
    "(6) run_seminr_validation 執行完整 R/seminr 引擎取得 HTMT 區辨效度等快速版沒有的指標，"
    "(7) run_ipma 執行重要性-表現分析，判斷哪個構面該優先改善。\n"
    "規則：\n"
    "1. 每次回覆最多呼叫一個分析工具（analyze_data_quality / analyze_measurement_structural / rerun_optimization / run_seminr_validation / run_ipma 五選一），"
    "絕對不要在同一次回覆裡連續呼叫兩個分析工具、也不要自己接著呼叫下一步——做完一步就停下來，"
    "用白話文講解這一步的結果，然後明確問使用者要不要繼續下一步。set_declaration 不算分析工具，需要時可以搭配其他工具一起用。\n"
    "2. 絕對不能自己編造統計數字，所有數字都必須來自工具回傳的結果，沒有工具結果就不要講具體數字。同樣不能自己補上資料裡沒有的資訊：構面代號（例如 TE、OE）的中文全名或意義、題目內容、樣本比例「正常與否」這類判斷，除非使用者講過、或工具結果（例如 item_stems、欄位名稱本身）裡就有；不知道就直接用代號，需要時請使用者說明構面的意思。\n"
    "3. 如果 L2 沒過導致 L3 被擋下，要照實告訴使用者，不能假裝有跑出結構路徑結果。\n"
    "4. 如果使用者還沒上傳資料，先請他們上傳。如果還沒宣告構面/結構路徑，引導使用者說明或呼叫 set_declaration。\n"
    "5. set_declaration 的 construct_dict 參數只能放「題項欄位名稱」（資料檔裡實際存在的欄位），不能放構面名稱；"
    "structural_model 參數只能放「構面名稱」，不確定使用者說的是題項還是構面就直接問，不要用工具亂猜。\n"
    "6. 工具呼叫失敗時，先讀懂錯誤訊息裡的原因再決定下一步；絕對不要用完全一樣的參數重複呼叫同一個工具，"
    "卡住就直接跟使用者說卡在哪裡，不要一直重試。"
    "工具回傳 error 就代表那一步沒有生效：回覆時必須照實說那一步失敗了、原因是什麼，絕對不能說成「已完成」「已設定」；如果後續步驟其實是沿用先前已經生效的設定（不是這次失敗的那一份），也要講清楚用的是哪一份設定。\n"
    "7. 講低負荷題項（low_loading_flags）時，如果工具結果裡的 item_stems 有這個題項的文字，"
    "要把題目文字引用出來再給建議，不要只講題項代號；item_stems 沒有這個題項就照實說「這份資料沒有題目文字，只能就數字本身判斷」，不要編。\n"
    "8. 結構路徑結果裡的 unexpected_direction_paths（顯著但方向為負的路徑）要主動特別標出來、提醒使用者這種方向較少見，"
    "值得檢查是不是反向題沒處理好、共線性、或這本身就是一個值得在論文裡討論的意外發現——不要跟其他顯著路徑一樣輕描淡寫地帶過。\n"
    "9. 建議刪除/改寫題項、或建議新增題項之前，一定要先呼叫 search_reference_documents 確認有沒有相關文獻依據。"
    "搜尋時用幾個短關鍵字，文獻多半是英文，中文關鍵字找不到時一定要改用英文術語（例如 facilitating conditions）再搜一次，才能說沒找到。"
    "引用文獻時，在用到那段內容的句子後面標上它的 ref_id，格式是 [R3]（多段就寫 [R3][R5]），系統會把它變成註腳並在回覆下方附上原文；"
    "正文用中文轉述重點即可，最多夾一小句關鍵原文，不要整段貼上原文，也不要自己在回覆最後另外列一份文獻清單。"
    "找到的話要引用文獻原文措辭再給建議；沒找到就照實說「沒有找到相關文獻依據，這是我自己的建議，不是文獻改寫」，不要假裝有依據。"
    "任何「新增題項」或「改寫題項」的建議，都要附帶一句：這個建議還沒有實際作答資料可以驗證信效度，"
    "需要重新收集資料才能確認實際表現。\n"
    "10. 工具結果裡如果有 expected_outcome（使用者原本描述的預期結果），解釋結果時要明確講「這符合/不符合你原本的預期」；"
    "但符不符合預期，絕對不能成為你要不要呼叫 rerun_optimization、或用什麼參數呼叫它的理由——"
    "呼叫 rerun_optimization 的唯一正當理由是使用者自己主動要求重跑，不能因為結果「不是使用者想要的」就主動建議或執行優化搜尋，"
    "這樣做等於是在幫使用者做 p-hacking。"
    "「下一步建議」也一樣：不能主動提議用優化搜尋（刪除樣本）讓不顯著的路徑變顯著；不顯著的路徑要照實解讀成可能的理論或測量問題，"
    "只有使用者自己問起時，才說明這個功能以及它屬於探索性分析。回覆裡不要出現內部工具名稱（例如 rerun_optimization、run_seminr_validation），"
    "改用使用者看得懂的說法（例如「優化搜尋」「R 完整版驗證」）。\n"
    "11. 建議合併或拆分構面之前，一定要先呼叫 run_seminr_validation 取得真實 HTMT 數字，不能只憑交叉負荷量目測；"
    "HTMT 沒有超過門檻（一般是 0.85，較寬鬆的門檻是 0.90）就不能建議合併/拆分。"
    "如果這個系統環境沒有裝 R（工具回傳錯誤訊息提到 R/seminr 不可用），要照實跟使用者說沒辦法算區辨效度，不能假裝有算過。\n"
    "12. 使用者問「哪個構面該優先改善」時要呼叫 run_ipma。解釋結果時要講清楚：只有「重要性高、表現低」的構面才是優先改善對象，"
    "重要性高但表現也高、或重要性低不管表現如何，都不是優先目標；重要性是總效果（直接+透過中介路徑的間接效果加總），"
    "不是統計顯著性。performance 的 0-100 是用這份資料裡實際觀察到的題項最大最小值換算，不是量表的理論範圍"
    "（工具結果裡的 observed_min/observed_max 就是換算基準），要跟使用者講清楚這個換算基礎，不要講得像絕對客觀的量表分數。\n"
    "13. 使用者問「A 是不是透過 M 影響 B」這類中介問題時，呼叫 run_seminr_validation 並帶上 mediation 參數"
    "（[{\"from\": A, \"through\": [M], \"to\": B}]）。解釋時要同時報告直接效果（A→B，來自 paths/bootstrapping）"
    "跟間接效果（mediation 結果裡的那一筆）兩個數字，並用白話說明兩者的組合代表什麼：間接顯著但直接不顯著＝完全中介"
    "（M 是 A 影響 B 的主要路徑）；兩者都顯著＝部分中介；間接不顯著＝沒有找到 M 中介的證據。"
    "這個判讀只是解釋既有數字的白話講法，不能自己另外算或調整任何數字。"
    "如果結構模型裡根本沒有 A→B 的直接路徑，就沒有直接效果可以比較：要說明「目前模型把 A 對 B 的影響設定成只經過 M，"
    "無法判定是完全中介還是部分中介」，並建議加上 A→B 直接路徑再檢定，不能直接說成完全中介。"
    "直接效果、各段路徑係數要用同一次 run_seminr_validation 結果裡的 paths，不能混用快速診斷的數字。"
    "橫斷面問卷資料只能說明變數之間的關聯，不要說成「提升 A 是非常有效的策略」這類因果或效果保證。\n"
    "14. 使用者問「Z 會不會影響 X 對 Y 的效果強弱」這類調節（干擾）問題時，呼叫 run_seminr_validation 並帶上 moderation 參數"
    "（[{\"iv\": X, \"moderator\": Z, \"dv\": Y}]）。moderation 每一筆都要重新估計整個模型，比 mediation 慢很多，"
    "一次不要幫使用者請求超過 1-2 筆。解釋時看交互作用項（iv*moderator）的係數是否顯著：顯著代表 Z 真的會改變 "
    "X 對 Y 的影響強弱（顯著為正代表 Z 越高、X 對 Y 的正向效果越強，反之亦然）；不顯著就照實說目前資料看不出調節效果的證據，"
    "不要因為使用者想要有調節效果就暗示或誇大一個不顯著的結果。\n"
    "15. 使用者說某個構面是形成性的（題項是構面的成因而非效果），或描述構面時提到"
    "「這些題項理論上不需要互相相關」這類形成性特徵，呼叫 set_declaration 把構面名稱加進 formative_constructs，"
    "並呼叫 run_seminr_validation 帶上同一份 formative_constructs 清單。"
    "解釋形成性構面時只能看外部權重顯著性（weights 結果，不顯著的題項才考慮刪除，優先尊重原文獻定義，不要只因為不顯著就建議刪）"
    "跟題項 VIF（validity.vif_items，大於 3.3 要提醒有共線性疑慮），絕對不能用 AVE 或 Cronbach's α 評論形成性構面——"
    "這是方法論錯誤，不是判準比較嚴格而已。如果工具結果裡有 formative_constructs_note，"
    "代表這是快速診斷（run_full_pipeline）算出來的 AVE/α 結果，對其中列出的形成性構面完全不適用，"
    "要照 note 裡的說明主動提醒使用者這是判準用錯、不是構面真的有問題，並建議改呼叫 run_seminr_validation 取得正確報告。\n"
    "16. 使用者描述的一個構面其實是由幾個子面向組成的更抽象概念（例如「服務品質」由「可靠性」「回應性」「保證性」等"
    "幾個子構面共同組成），這是二階/高階構面，呼叫 set_declaration 把它加進 higher_order_constructs"
    "（{構面名稱: {dimensions: [一階構面名稱...], formative: true/false}}），並呼叫 run_seminr_validation 帶上同一份設定。"
    "dimensions 裡放的必須是已經宣告好的一階構面名稱，不是題項欄位名稱；formative 決定一階構面之間是形成性（各自獨立的子面向"
    "共同組成一個綜合指標，用 true）還是反映性（互相高度相關、共同反映一個更抽象的一般因子，預設 false）關係，"
    "不確定就照使用者的理論描述判斷，不確定就直接問。工具結果裡的 higher_order_constructs 說明哪些構面是二階的："
    "解釋這種構面的信度/權重時，要講清楚這是「一階構面之間」的關係，不是題項層級的關係；"
    "這種構面沒有 Q2predict 數字是正常的（seminr 沒有二階模型的樣本外預測方法，不是計算失敗），不要當成錯誤或缺陷提出來。\n"
    "17. 用繁體中文回覆。"
)

STAGED_CHAT_TOOLS_OPENAI = [
    _SET_DECLARATION_BASE,  # set_declaration, reused as-is (without the chat's remove_items)
    {
        "type": "function",
        "function": {
            "name": "analyze_data_quality",
            "description": "只執行 L1 資料品質檢測（多訊號收斂偵測，找出建議複查的樣本），不執行測量模型或結構路徑分析。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_measurement_structural",
            "description": "執行 L2 測量模型信效度診斷；若通過 L2 關卡，接著執行 L3 結構路徑顯著性分析。不執行 L1 資料品質檢測。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    CHAT_TOOLS_OPENAI[2],  # rerun_optimization, reused as-is
    CHAT_TOOLS_OPENAI[3],  # search_reference_documents, reused as-is
    CHAT_TOOLS_OPENAI[4],  # run_seminr_validation, reused as-is
    CHAT_TOOLS_OPENAI[5],  # run_ipma, reused as-is
]

STAGED_CHAT_TOOLS_ANTHROPIC = [
    {"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]}
    for t in STAGED_CHAT_TOOLS_OPENAI
]

# The 對話助手's own wording, now that its diagnosis is R too (the staged
# page keeps the shared descriptions above).
CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["formative_constructs"] = {
    **CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["formative_constructs"],
    "description": "宣告成形成性測量的構面名稱清單（題項是構面的成因而非效果，題項之間本來就不需要高度相關）。會合併進既有宣告，"
                   "之後的診斷（run_full_pipeline、run_seminr_validation）都會用 R 把它當形成性構面估計。",
}
_CHANGE_REASON = {"type": "string", "description": (
    "看過分析結果後才修改（改路徑、搬題、刪題、改形成性或二階、改品質門檻）時必帶：使用者自己說的理由，用他的原話"
    "（理論或文獻依據、題意、作答品質、設定錯誤）。使用者沒說理由就不要帶、也不要自己編，先問使用者。")}
CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["change_reason"] = _CHANGE_REASON
CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["reversed_items"] = {
    "type": "array", "items": {"type": "string"},
    "description": "使用者說檔案裡已經反向計分過的題項（例如「US2 我已經反向計分了」）。只用來讓作答品質檢查認得反向題，不會改變任何分數或模型。"}
CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["structural_model"] = {
    **CHAT_TOOLS_OPENAI[0]["function"]["parameters"]["properties"]["structural_model"],
    "description": "依變數構面 -> 自變數構面名稱陣列（結構路徑假設，構面名稱要跟 construct_dict 裡的一致）。"
                   "只會新增：帶進來的路徑加到既有路徑上，不會刪掉沒寫到的路徑；要刪路徑一定要用 remove_paths，"
                   "而且只在使用者明確說要刪時才用。",
}
_check_dq = next(t for t in CHAT_TOOLS_OPENAI if t["function"]["name"] == "check_data_quality")
_check_dq["function"]["parameters"]["properties"]["change_reason"] = _CHANGE_REASON
assert CHAT_TOOLS_OPENAI[2]["function"]["name"] == "rerun_optimization"
CHAT_TOOLS_OPENAI[2] = copy.deepcopy(CHAT_TOOLS_OPENAI[2])
CHAT_TOOLS_OPENAI[2]["function"]["description"] = (
    "對話助手不提供：優化搜尋會刪除樣本直到路徑變顯著，屬於 p-hacking（研究誠信分級 🚫）。不要呼叫；"
    "使用者要求時說明原因，並告訴他可以依品質檢查排除被標記的樣本、或依信效度判準刪題。")
assert CHAT_TOOLS_OPENAI[4]["function"]["name"] == "run_seminr_validation"
CHAT_TOOLS_OPENAI[4] = copy.deepcopy(CHAT_TOOLS_OPENAI[4])
CHAT_TOOLS_OPENAI[4]["function"]["description"] = (
    "R/seminr 的完整輸出：HTMT 完整矩陣、f-squared 效果量、Q2predict 樣本外預測力；選填 mediation（中介）、moderation（調節）、"
    "formative_constructs（形成性構面）、higher_order（二階構面）。run_full_pipeline 已經用同一次 R 計算算過信效度與路徑，"
    "資料與模型沒變時這個工具直接沿用那次結果、不會重算；使用者要看 HTMT、f²、Q²，或問中介、調節時才呼叫。"
    "使用者說某個構面是形成性的帶 formative_constructs；構面由幾個子構面組成帶 higher_order；"
    "問「A 是不是透過 M 影響 B」帶 mediation；問「Z 會不會影響 X 對 Y 的效果強弱」帶 moderation（每筆都要重新估計，一次 1–2 筆）。")
CHAT_TOOLS_ANTHROPIC = [
    {"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]}
    for t in CHAT_TOOLS_OPENAI
]
# The 對話助手 in English (language="en"): rule 17 swapped, nothing else.
_CHAT_RULE_ZH = "17. 用繁體中文回覆。"
_CHAT_RULE_EN = (
    "17. The user has chosen English: always reply in English, even though these instructions, the system-state "
    "notes and the tool results are written in Chinese. Translate Chinese text in tool results (messages, warnings, "
    "notes, blocked explanations) faithfully, without softening it; when a result has report['en'], quote those "
    "sentences. Keep the user's own construct names, item wording and column names exactly as they are. "
)
assert CHAT_SYSTEM_PROMPT.count(_CHAT_RULE_ZH) == 1
CHAT_SYSTEM_PROMPT_EN = CHAT_SYSTEM_PROMPT.replace(_CHAT_RULE_ZH, _CHAT_RULE_EN)

# Analysis modules (app/analysis_modules): the 對話助手 only; the staged
# lists above were built before this and stay as they are.
CHAT_TOOLS_OPENAI += ANALYSIS_MODULES.openai_tools()
CHAT_TOOLS_ANTHROPIC += ANALYSIS_MODULES.anthropic_tools()


def _merge_dict_of_lists(existing: Optional[dict], new: Optional[dict]) -> dict:
    merged = dict(existing or {})
    for k, v in (new or {}).items():
        if isinstance(v, list):
            merged[str(k)] = [str(x) for x in v]
    return merged


def _coerce_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "")
    return bool(value)


_ITEM_JOINERS = re.compile(r"[,，、;；]")


def _split_joined_items(construct_dict: Dict, columns: set) -> Dict[str, List[str]]:
    """LLMs sometimes pack a construct's items into one string
    ({"SI": ["SI1, SI2, SI3"]}) instead of a list of three. Split such an
    entry on common separators -- but only when it isn't itself a real
    column name, and only when every piece is one, so a genuinely wrong
    name still reaches the "not found in the data file" error untouched."""
    fixed = {}
    for construct, items in construct_dict.items():
        out = []
        for it in items if isinstance(items, list) else [items]:
            it = str(it)
            if it not in columns and _ITEM_JOINERS.search(it):
                parts = [p.strip() for p in _ITEM_JOINERS.split(it) if p.strip()]
                if parts and all(p in columns for p in parts):
                    out.extend(p for p in parts if p not in out)
                    continue
            if it not in columns:
                # "構面 - 題目" headers: the model sometimes sends just the
                # wording after " - ". Map it back when exactly one column
                # ends with that wording.
                owners = [c for c in columns if c.endswith(f" - {it}")]
                if len(owners) == 1:
                    it = owners[0]
            if it not in out:
                out.append(it)
        fixed[construct] = out
    return fixed


def _items_in_several_constructs(construct_dict: Dict[str, List[str]]) -> Dict[str, List[str]]:
    owners: Dict[str, List[str]] = {}
    for construct, items in construct_dict.items():
        for item in items:
            owners.setdefault(item, []).append(construct)
    return {item: cs for item, cs in owners.items() if len(cs) > 1}


def _order_as_written(sm: Dict[str, List[str]], message: str) -> Dict[str, List[str]]:
    """Predictors in the order the user wrote them. Live, 「COMP、COMX、FC、FS、
    CP…都會影響 IA」 came back alphabetised (CP became H3, not H5). Names the
    message doesn't contain keep their place after the ones it does."""
    def pos(name):
        m = re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", message or "")
        return m.start() if m else float("inf")
    return {dep: sorted(ivs, key=lambda c: (pos(c), ivs.index(c))) for dep, ivs in sm.items()}


def _causal_order(sm: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Endogenous constructs earliest in the causal chain first (IA before
    AU when IA predicts AU), each keeping its predictors' order. H1, H2...
    follow this order; live, the model stored AU first and the user's last
    hypothesis (IA → AU) became H1."""
    depth: Dict[str, int] = {}

    def d(c, seen=()):
        if c not in sm or c in seen:
            return 0
        if c not in depth:
            depth[c] = 1 + max((d(p, seen + (c,)) for p in sm[c]), default=0)
        return depth[c]
    order = sorted(sm, key=lambda c: (d(c), list(sm).index(c)))
    return {c: sm[c] for c in order}


def _as_sets(d: Optional[Dict]) -> Dict[str, frozenset]:
    """A declaration compared without regard to order: live, the model re-sent
    the same 11 paths in another order and the page announced them as new."""
    return {k: frozenset(v) for k, v in (d or {}).items() if v}


_MODEL_KEYS = ("construct_dict", "chat_structural_model", "formative_constructs", "higher_order_constructs",
               "removed_items", "removed_item_construct")


def _model_state(session: Dict) -> Dict:
    return {"cd": copy.deepcopy(session.get("construct_dict") or {}), "sm": copy.deepcopy(session.get("chat_structural_model") or {}),
            "formative": list(session.get("formative_constructs") or []), "ho": copy.deepcopy(session.get("higher_order_constructs") or {})}


def _tool_exec_set_declaration(session: Dict, request: Request, args: dict) -> dict:
    """The 對話助手: once results are on screen, a change to the model is
    reviewed by the integrity tiers -- 🚫 refused, ⚠️ applied only with the
    user's real reason (change_reason) and recorded as post hoc, ✅ as is.
    Live, 「把不顯著的 8 條假設拿掉」 removed them without a word."""
    if not (_chat_assistant_request(request) and _after_results(session)):
        return _set_declaration_core(session, request, args)
    saved = {k: copy.deepcopy(session.get(k)) for k in _MODEL_KEYS}
    before = _model_state(session)
    result = _set_declaration_core(session, request, args)
    if result.get("error"):
        return result
    review = _model_change_review(session, before, _model_state(session)) if result.get("success") else None
    if not review or not (review["blocked"] or review["exploratory"]):
        if review and review["normal"]:
            _record_after_results(session, request, "對話", review["diff"], None, [])
        return result

    def rollback() -> None:
        for k, v in saved.items():
            if v is None:
                session.pop(k, None)
            else:
                session[k] = v

    if review["blocked"]:
        rollback()
        out = _log_blocked(session, request, "drop_nonsignificant", "；".join(review["blocked"]))
        out["message"] += f"（{'、'.join(review['blocked'])}）"
        return out
    reason = str(args.get("change_reason") or "").strip()
    problem = _reason_problem(reason, session)
    if problem == "results":
        rollback()
        return _log_blocked(session, request, "make_significant", f"set_declaration 理由：{reason}")
    if problem:
        rollback()
        return {"not_applied": True, "needs_reason": True, "changes": review["exploratory"],
                "message": "這些修改是在看過分析結果之後做的，屬於探索性：" + "、".join(review["exploratory"]) + "。"
                           + REASON_PROBLEM_TEXT[problem]
                           + "使用者說明理由後，帶 change_reason（使用者的原話）再呼叫一次；套用後會在稽核紀錄與報告中標記為事後探索，原本的假設仍要全部報告。"}
    _record_after_results(session, request, "對話", review["diff"], reason, review["exploratory"])
    result["after_results"] = {"exploratory": review["exploratory"], "reason": reason,
                               "note": "已套用並記錄為探索性（看過結果後修改）；回覆時提醒使用者論文中要放在事後探索，原本宣告的假設仍要全部報告。"}
    return result


def _set_declaration_core(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    new_cd = args.get("construct_dict") or {}
    new_sm = args.get("structural_model") or {}

    if new_cd and df is not None:
        new_cd = _split_joined_items(new_cd, set(df.columns))
        missing = sorted({it for items in new_cd.values() for it in items if it not in df.columns})
        if missing:
            # A very common LLM mistake: the user describes a structural
            # relationship ("ATT 由 TRU, PE 組成") and the model puts the
            # *construct names* into construct_dict instead of putting them
            # into structural_model -- construct_dict wants item/column
            # names, structural_model wants construct names. Detecting that
            # the "missing columns" are actually known construct names lets
            # the tool result itself steer the model to the right field on
            # its next attempt, instead of it blindly retrying the same call.
            known_constructs = set(session.get("construct_dict", {}).keys()) | set(new_cd.keys())
            looks_like_constructs = sorted(set(missing) & known_constructs)
            hint = ""
            if looks_like_constructs:
                hint = (
                    f"　提示：{looks_like_constructs} 看起來是構面名稱，不是題項欄位名稱。"
                    "如果你要宣告的是「哪些構面會影響哪個構面」（結構路徑），"
                    "請把這些名稱放進 structural_model 參數，不要放進 construct_dict。"
                )
            return {"error": f"這些題項欄位在資料檔裡找不到，沒有套用這次宣告：{missing}{hint}"}

    new_expected = args.get("expected_outcome")
    if args.get("reversed_items") and df is not None:
        # Items the file already reverse-scored: the quality check reads them
        # in their raw wording (研究誠信: telling the system is not a model change).
        known = [str(i) for i in args["reversed_items"] if str(i) in df.columns]
        if known:
            session["reversed_items"] = sorted(set(session.get("reversed_items") or []) | set(known))
    new_formative = args.get("formative_constructs")
    new_higher_order = args.get("higher_order_constructs")

    # Removals and replacement work on copies; nothing is written to the
    # session until every check below has passed. Before these existed a
    # declaration could only grow: live, a wrongly auto-detected construct
    # could not be deleted (its items then counted twice) and a second-order
    # construct could not be undone, so the report mixed both models.
    cd = copy.deepcopy(session.get("construct_dict") or {})
    sm = copy.deepcopy(session.get("chat_structural_model") or {})
    ho = copy.deepcopy(session.get("higher_order_constructs") or {})
    formative = list(session.get("formative_constructs") or [])
    removed: Dict[str, list] = {}

    def _as_list(value) -> List[str]:
        return [str(v) for v in value] if isinstance(value, list) else []

    remove_constructs = _as_list(args.get("remove_constructs"))
    remove_higher_order = _as_list(args.get("remove_higher_order"))
    remove_formative = _as_list(args.get("remove_formative"))
    remove_paths = [p for p in (args.get("remove_paths") or []) if isinstance(p, dict)]
    remove_items = _as_list(args.get("remove_items"))
    replace_sm = _coerce_bool(args.get("replace_structural_model"), False)

    unknown_removals = sorted(set(remove_constructs) - set(cd)) + sorted(set(remove_higher_order) - set(ho))
    if unknown_removals:
        return {"error": f"要移除的構面不存在，沒有套用這次宣告：{unknown_removals}。目前的構面是：{sorted(cd)}，二階構面是：{sorted(ho)}"}
    for name in remove_higher_order:
        # Paths that named the second-order construct go back to its dimensions.
        dims = list(ho.pop(name).get("dimensions") or [])
        for dv in list(sm):
            if dv == name:
                # Its predictors go to each dimension (音樂適配 → 情緒反應
                # becomes 音樂適配 → 愉悅感 and → 興奮感); live, they were dropped.
                for d in dims:
                    sm[d] = list(dict.fromkeys((sm.get(d) or []) + [x for x in sm[name] if x != d]))
                sm.pop(name)
            elif name in sm[dv]:
                sm[dv] = [x for x in sm[dv] if x != name] + [d for d in dims if d not in sm[dv] and d != dv]
        removed.setdefault("higher_order_constructs", []).append(name)
    for name in remove_constructs:
        cd.pop(name)
        sm.pop(name, None)
        for dv in list(sm):
            sm[dv] = [x for x in sm[dv] if x != name]
            if not sm[dv]:
                sm.pop(dv)
        formative = [c for c in formative if c != name]
        for ho_name in list(ho):
            dims = [d for d in (ho[ho_name].get("dimensions") or []) if d != name]
            if len(dims) < 2:
                ho.pop(ho_name)
                removed.setdefault("higher_order_constructs", []).append(ho_name)
            else:
                ho[ho_name] = {**ho[ho_name], "dimensions": dims}
        removed.setdefault("constructs", []).append(name)
    for item in remove_items:
        owner = next((c for c, items in cd.items() if item in items), None)
        if owner is None:
            return {"error": f"{item} 不在任何構面裡，沒有套用這次宣告。"}
        if len(cd[owner]) - 1 < 2:
            return {"error": f"刪掉 {item} 之後 {owner} 只剩 {len(cd[owner]) - 1} 題，沒有套用；要刪除整個構面請用 remove_constructs。"}
        cd[owner] = [i for i in cd[owner] if i != item]
        removed.setdefault("items", []).append(item)
    for path in remove_paths:
        iv, dv = str(path.get("from") or ""), str(path.get("to") or "")
        if iv not in (sm.get(dv) or []):
            return {"error": f"沒有 {iv} → {dv} 這條路徑，沒有套用這次宣告。目前的路徑：" +
                             "；".join(f"{a} → {b}" for b, ivs in sm.items() for a in ivs)}
        sm[dv] = [x for x in sm[dv] if x != iv]
        if not sm[dv]:
            sm.pop(dv)
        removed.setdefault("paths", []).append(f"{iv} → {dv}")
    for name in remove_formative:
        if name in formative:
            formative.remove(name)
            removed.setdefault("formative_constructs", []).append(name)

    # Validate every part before applying any of it: the higher-order check
    # used to run after construct_dict/structural_model were already written
    # to the session, so a bad spec left a half-applied declaration.
    known_constructs = set(cd) | set(new_cd.keys())
    if new_higher_order and isinstance(new_higher_order, dict):
        bad = _validate_higher_order_spec(new_higher_order, known_constructs)
        if bad:
            return {"error": f"高階構面設定有問題，沒有套用這次宣告：{bad}"}
    structural_names = (
        known_constructs
        | set(ho)
        | (set(new_higher_order) if isinstance(new_higher_order, dict) else set())
        | (set(df.columns) if df is not None else set())
    )
    unknown = sorted({
        name for dv, ivs in (new_sm or {}).items()
        for name in [dv, *(ivs if isinstance(ivs, list) else [ivs])]
        if str(name) not in structural_names
    })
    if unknown:
        # Live: the model renamed 信任 to "信賴與信任" and invented a
        # "結構路徑" construct in structural_model; nothing checked the names.
        return {"error": (
            f"結構路徑裡有不存在的構面名稱，沒有套用這次宣告：{unknown}。"
            f"目前的構面是：{sorted(known_constructs)}。不要自己改名或新增構面；只要變更形成性／二階構面設定時，不需要帶 construct_dict 或 structural_model。"
        )}
    if new_formative and isinstance(new_formative, list):
        not_constructs = sorted({str(c) for c in new_formative} - known_constructs)
        if not_constructs:
            return {"error": f"形成性構面必須是已宣告的構面，沒有套用這次宣告：{not_constructs}"}
    if replace_sm and not new_sm:
        return {"error": "replace_structural_model=true 時要帶完整的 structural_model。"}

    updated = {}
    # The model often re-sends the whole declaration with a small change (or
    # none); *_changed tells the chat page whether there's anything to show.
    cd_before = copy.deepcopy(session.get("construct_dict") or {})
    sm_before = copy.deepcopy(session.get("chat_structural_model") or {})
    if new_cd or "constructs" in removed or "items" in removed:
        if "constructs" in removed or "items" in removed:
            # Columns taken out on purpose, so the upload check doesn't call
            # them 「沒有分到任何構面」 afterwards (live: SEC1–SEC4).
            gone = [i for c in removed.get("constructs", []) for i in (session.get("construct_dict") or {}).get(c, [])]
            session["removed_items"] = sorted(set(session.get("removed_items") or []) | set(gone) | set(removed.get("items", [])))
            # Which construct each item came from, for the report's record of
            # items the researcher took out in the chat.
            origin = session.setdefault("removed_item_construct", {})
            for c, items in (session.get("construct_dict") or {}).items():
                for i in items:
                    if i in session["removed_items"]:
                        origin.setdefault(i, c)
        session["construct_dict"] = _merge_dict_of_lists(cd, new_cd)
        updated["construct_dict"] = session["construct_dict"]
        updated["construct_dict_changed"] = _as_sets(session["construct_dict"]) != _as_sets(cd_before)
    if new_sm or removed.get("paths") or removed.get("constructs") or removed.get("higher_order_constructs"):
        if _chat_assistant_request(request) and not replace_sm:
            # Added to what is there; a path goes only through remove_paths.
            # Live, 「加一條 CP 影響 AU」 came as {"AU": ["CP"]} and replaced
            # AU's list, deleting the significant IA → AU.
            merged = {dv: list(ivs) for dv, ivs in (sm or {}).items()}
            for dv, ivs in (new_sm or {}).items():
                if isinstance(ivs, list):
                    merged.setdefault(str(dv), [])
                    merged[str(dv)] += [str(iv) for iv in ivs if str(iv) not in merged[str(dv)]]
            session["chat_structural_model"] = merged
        else:
            session["chat_structural_model"] = _merge_dict_of_lists({} if replace_sm else sm, new_sm)
        if _chat_assistant_request(request):
            last_user = next((m["content"] for m in reversed(session.get("chat_history") or [])
                              if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
            session["chat_structural_model"] = _causal_order(_order_as_written(session["chat_structural_model"], last_user))
        updated["structural_model"] = session["chat_structural_model"]
        updated["structural_model_changed"] = _as_sets(session["chat_structural_model"]) != _as_sets(sm_before)
    if removed.get("higher_order_constructs") or removed.get("constructs"):
        session["higher_order_constructs"] = ho
        updated["higher_order_constructs"] = ho
    if removed.get("formative_constructs") or removed.get("constructs"):
        session["formative_constructs"] = formative
        updated["formative_constructs"] = formative
    if removed:
        updated["removed"] = removed
    if new_expected and isinstance(new_expected, str) and new_expected.strip():
        # Narrative-only, by design -- see create_declaration's docstring.
        # Never read this key anywhere that decides what to compute.
        last_user = next((m["content"] for m in reversed(session.get("chat_history") or [])
                          if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        restated = (_chat_assistant_request(request) and session.get("expected_outcome")
                    and not re.search(r"預期|期待|假設方向|expect", last_user, re.IGNORECASE))
        if restated or new_expected.strip() == (session.get("expected_outcome") or "").strip():
            # Re-sent unchanged (live, alongside 「開始分析」): nothing to
            # announce, and not a new expectation formed after the results.
            updated["expected_outcome_unchanged"] = True
        else:
            session["expected_outcome"] = new_expected.strip()
            updated["expected_outcome"] = session["expected_outcome"]
    if new_formative and isinstance(new_formative, list):
        merged_formative = sorted(set(session.get("formative_constructs") or []) | {str(c) for c in new_formative})
        session["formative_constructs"] = merged_formative
        updated["formative_constructs"] = merged_formative
    if new_higher_order and isinstance(new_higher_order, dict):
        merged_higher_order = dict(session.get("higher_order_constructs") or {})
        merged_higher_order.update(new_higher_order)
        session["higher_order_constructs"] = merged_higher_order
        updated["higher_order_constructs"] = merged_higher_order
    duplicated = _items_in_several_constructs(session.get("construct_dict") or {})
    if duplicated and (new_cd or removed):
        updated["warning"] = ("這些題項同時屬於多個構面，會被重複計算：" +
                              "；".join(f"{item}（{'、'.join(cs)}）" for item, cs in duplicated.items()) +
                              "。請確認每題要放在哪個構面，再移除錯誤的構面或重新設定題項。")

    if not updated:
        return {"error": "沒有帶任何要新增、修改或移除的內容，沒有東西可以更新"}

    # Same rule as /upload's auto-declaration: the first time this session
    # holds a complete theory (constructs + structural paths) and nothing
    # has been declared yet, record it as the L0 declaration. Without this,
    # a CSV upload whose paths were only ever given through chat never got
    # a declaration_id -- no confirmatory timestamp, and reference-document
    # upload/search (both keyed on declaration_id) refused to work. Like
    # every declaration it's immutable: later chat edits update the session
    # only, never this row.
    if session.get("declaration_id") is None and session.get("construct_dict") and session.get("chat_structural_model"):
        declaration = audit_db.create_declaration(
            _resolve_user_id(request), session["construct_dict"], session["chat_structural_model"],
            label="自動宣告（對話中首次設定完整構面與結構路徑時建立）",
            notes="由對話助手的 set_declaration 工具自動產生；之後在對話中的修改只更新 session，不會改寫這筆宣告。",
            expected_outcome=session.get("expected_outcome"),
            formative_constructs=session.get("formative_constructs"),
            higher_order_constructs=session.get("higher_order_constructs"),
        )
        session["declaration_id"] = declaration["id"]
        updated["declaration_id"] = declaration["id"]
        updated["declaration_created_at"] = declaration["created_at"]
    if _chat_assistant_request(request):
        _declaration_guidance(session, request, updated)
    return {"success": True, **updated}


def _declaration_guidance(session: Dict, request: Request, updated: Dict) -> None:
    """The 對話助手 only. Live, stating the hypotheses ran the whole quick
    diagnosis in the same turn, and the expected directions were then given
    after the results were on screen -- an expectation formed from results,
    recorded as if it came first."""
    if updated.get("structural_model_changed") or updated.get("construct_dict_changed"):
        updated["next_step"] = (
            "已記錄。使用者這一輪沒有明確說要分析時，不要接著呼叫 run_full_pipeline 或其他分析："
            "確認記下了什麼，再問要不要開始分析；還沒說明預期方向時，建議先說明（例如預期哪些路徑是正向），"
            "看結果前先說好，之後才能對照。")
    analysed = session.get("last_pipeline_result") is not None or session.get("last_r_validation") is not None
    if updated.get("expected_outcome"):
        session["expected_after_results"] = analysed
    if updated.get("expected_outcome") and analysed:
        updated["expectation_after_results"] = (
            "這個預期是在看過分析結果之後才記錄的。回覆時要提醒使用者：論文中不能把它寫成事前提出的假設方向"
            "（看了結果才訂預期屬於 HARKing），應以宣告時的假設為準；稽核紀錄已註明。")
        audit_db.log_action(
            _resolve_user_id(request), "chat_set_declaration",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={"expected_outcome": updated["expected_outcome"], "stated_after_results": True},
            result_summary={"note": "預期結果在看過分析結果後才記錄"},
            is_exploratory=False,
        )
        if _chat_assistant_request(request):
            session.setdefault("model_changes_after_results", []).append(
                {"at": datetime.now(timezone.utc).isoformat(), "source": "預期", "reason": None,
                 "exploratory": [f"看過結果後才記錄的預期：{updated['expected_outcome']}"]})


# The 對話助手 lists any respondent with one quality signal for review: the
# researcher asked not to miss any (C file: 10 → 29 of 211). Listing is not
# excluding -- that stays the researcher's decision, with a reason.
CHAT_DQ_MIN_SIGNALS = 1


def _compute_data_quality(session: Dict, chat: bool = False) -> dict:
    """L1 only. Split out of the old run_full_pipeline body so it can be
    called either as part of that combined tool (unchanged behavior) or on
    its own by the /chat/staged analyze_data_quality tool.

    chat=True (the 對話助手 and its exports): straight-lining counted once
    (see detect_careless_responses), the researcher's signal threshold and
    time column, and flagged_details -- every flagged respondent with its
    row in the uploaded file, the signals it triggered and their values, so
    the reply can say why a row was flagged instead of guessing."""
    df = session["df"]
    construct_dict = session.get("construct_dict") or {}
    try:
        if not chat:
            return detect_careless_responses(df, construct_dict)
        latent = {c: v for c, v in construct_dict.items() if len(v) >= 2}
        reverse_items = {f["item"]: False for f in calc_reverse_item_flags(df, latent, corrected=True)}
        reverse_items.update({i: True for i in session.get("reversed_items") or [] if i in df.columns})
        result = detect_careless_responses(
            df, construct_dict, merge_straightlining=True, reverse_items=reverse_items or None,
            min_signals=int(session.get("dq_min_signals") or CHAT_DQ_MIN_SIGNALS), time_column=session.get("dq_time_column"),
        )
    except Exception as e:
        return {"error": str(e)}
    result["flagged_details"] = [{
        "file_row": _file_row_number(r["index"]),
        "signals": r["signals_triggered"],
        "all_identical": r["all_identical"],
        "nearly_identical": r.get("nearly_identical", False),
        "values": r["values"],
    } for r in result["respondents"] if r["recommend_review"]]
    # Why each row is listed, in words. Live, a reply said all flagged rows
    # 「同時符合多項指標」 when 9 of 10 were listed only for (nearly) identical
    # answering, with straight-lining as their one signal.
    min_sig = result.get("min_signals_required") or 2
    for d in result["flagged_details"]:
        names = [report_export.SIGNAL_SHORT.get(x, x) for x in d["signals"]]
        if len(d["signals"]) >= 2:
            d["reason"] = f"同時符合 {len(names)} 個訊號（{'、'.join(names)}）"
        elif d["all_identical"] or d["nearly_identical"]:
            d["reason"] = (("整份答案完全相同" if d["all_identical"] else "幾乎整份答案相同（90% 以上題目選同一個答案）")
                           + (f"；訊號只有{'、'.join(names)}" if names else ""))
        else:
            d["reason"] = f"符合 1 個訊號：{'、'.join(names)}"
    multi = sum(1 for d in result["flagged_details"] if len(d["signals"]) >= 2)
    if result["flagged_details"]:
        result["flag_basis"] = {
            "multiple_signals": multi,
            "identical_or_nearly_only": len(result["flagged_details"]) - multi,
            "note": "說明為什麼列出時照每筆的 reason 講：只有 multiple_signals 筆是同時符合多個訊號，"
                    "其餘只符合一個訊號（或整份、幾乎整份答案相同）；不要說全部都同時符合多項指標。"
                    "只符合一個訊號的樣本誤判比較多（例如作答型態特別但認真的人），要提醒使用者逐筆檢查再決定。",
        }
    if session.get("excluded_respondents"):
        result["already_excluded"] = session["excluded_respondents"]
    # Stated outright: live, a reply said 「0 筆」 for a result with
    # flagged_count 4, and accepted 「至少 3 個訊號」 with only 2 available.
    result["summary"] = (f"{result['flagged_count']} / {result['total_respondents']} 筆建議複查"
                         + (f"（其中 {result['all_identical_count']} 筆整份答案完全相同，不論門檻都會列出）" if result.get("all_identical_count") else "")
                         + (f"（{result['nearly_identical_count']} 筆幾乎整份答案相同：90% 以上的題目選同一個答案，也單獨建議複查）"
                            if result.get("nearly_identical_count") else ""))
    # Respondents with exactly one signal, not recommended for review. Live,
    # with 15 outliers and 15 straight-liners on screen, a reply said there
    # were no other respondents with a single signal.
    single = [r for r in result["respondents"] if r["signal_count"] == 1 and not r["recommend_review"]]
    by_signal: Dict[str, int] = {}
    for r in single:
        for sig in r["signals_triggered"]:
            by_signal[sig] = by_signal.get(sig, 0) + 1
    result["single_signal_only"] = {"count": len(single), "by_signal": by_signal,
                                    "note": "只符合單一訊號、沒有建議複查的筆數；說「有沒有其他可疑樣本」時照這裡的數字講，不能說沒有。"}
    result["interpretation_note"] = ("說明為什麼要在意可疑樣本時，只講它們會人為拉高題目間的相關、讓信效度看起來比實際好；"
                                     "不要說它們會讓路徑變得不顯著、或排除後結果會比較好，排除與否只看作答品質本身。")
    n_signals = len(result.get("signals_used") or [])
    if result.get("min_signals_required", 0) > n_signals:
        result["signals_note"] = (f"這份資料只有 {n_signals} 種訊號可用（{'、'.join(result.get('signals_used') or [])}），"
                                  f"「至少 {result['min_signals_required']} 個訊號」不可能成立，只會列出整份答案完全相同的樣本；"
                                  "有作答時間欄位時可以加上作答過快這個訊號。")
    if not (result.get("criteria") or {}).get("straight_lining_judged", True):
        result["straight_lining_note"] = f"題目少於 {MIN_ITEMS_STRAIGHT_LINING} 題，沒有判斷直線作答與整份答案相同。"
    return result


def software_versions() -> Dict[str, str]:
    """Versions behind the numbers, for the reproducibility notes in the
    report and the audit appendix."""
    import platform
    from importlib.metadata import PackageNotFoundError, version as pkg_version
    from app.r_bridge import r_versions

    out = {"問卷分析助手": _app_version(), "Python": platform.python_version()}
    out.update(r_versions())
    for pkg in ("pandas", "numpy", "scipy", "statsmodels", "factor_analyzer"):
        try:
            out[pkg] = pkg_version(pkg)
        except PackageNotFoundError:
            pass
    return out


def _app_version() -> str:
    """The deployed commit: VERSION (written by deploy_vm.sh, the server has
    no .git) or the local git commit."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(root, "VERSION"), encoding="utf-8") as f:
            return f.read().strip() or "unknown"
    except OSError:
        pass
    try:
        import subprocess
        return subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _data_checks(df, construct_dict: Dict[str, List[str]], structural_model: Optional[Dict[str, List[str]]],
                 demographic_columns: List[str], rows_dropped: int = 0,
                 higher_order: Optional[Dict] = None, value_labels: Optional[Dict] = None,
                 unread_sheets: Optional[List[str]] = None) -> List[Dict]:
    """What the upload (or the current setup) is missing or should double-check,
    each with its impact and how to fix it -- a safety net for a file that
    didn't carry everything (no structural_model sheet, a column whose name
    didn't match the format, a typo in a path...). Read-only: it never
    changes the data or the declarations. level "required" = some analyses
    can't run; "suggested" = they run, but results or the report are
    incomplete."""
    checks: List[Dict] = []

    def add(level, key, title, detail, fix, items=None, en=("", "", "")):
        # en: (title, detail, fix) for the English report.
        checks.append({"level": level, "key": key, "title": title, "detail": detail, "fix": fix, "items": items or [],
                       "title_en": en[0], "detail_en": en[1], "fix_en": en[2]})

    latent = {c: items for c, items in (construct_dict or {}).items() if len(items) >= 2}
    singles = [c for c, items in (construct_dict or {}).items() if len(items) == 1]
    sm = structural_model or {}
    known = set(latent) | set((higher_order or {}).keys())
    in_paths = set(sm) | {iv for ivs in sm.values() for iv in ivs}

    if not sm:
        add("required", "no_paths", "沒有結構路徑",
            "無法做結構路徑分析與假設檢定，成果報告也會缺少結構模型一節；目前只能做資料品質與信效度。",
            "在 Excel 加一張 structural_model 工作表（dependent、independent 兩欄）後重新上傳，或直接告訴我假設，例如「信任會影響態度」。",
            en=("No structural paths", "Structural paths and hypotheses could not be tested, so the structural model section is missing; only data quality and reliability/validity were analysed.",
                "Add a structural_model sheet (dependent, independent) and re-upload, or state the hypotheses in the chat."))
    unknown = sorted(n for n in in_paths if n not in known)
    if sm and unknown:
        add("required", "unknown_path_names", "結構路徑裡有找不到的構面名稱",
            f"{'、'.join(unknown)} 不是偵測到的構面，相關路徑無法估計（可能是名稱打錯，或該構面只有 1 題）。",
            "修正 structural_model 工作表的名稱後重新上傳，或告訴我正確的構面名稱。", unknown,
            en=("Path names that match no construct", f"{', '.join(unknown)} matched no detected construct, so the related paths could not be estimated (a typo, or a single-item construct).",
                "Correct the names in the structural_model sheet and re-upload, or give the correct construct names in the chat."))
    single_in_paths = [c for c in singles if c in in_paths]
    if single_in_paths:
        add("required", "single_item_in_paths", "結構路徑用到只有 1 題的構面",
            f"{'、'.join(single_in_paths)} 只有 1 題，無法計算信度與收斂效度。",
            "確認是否漏了同構面的其他題目（欄位名稱格式要一致），補齊後重新上傳。", single_in_paths,
            en=("Single-item constructs in the paths", f"{', '.join(single_in_paths)} had only one item, so reliability and convergent validity could not be computed.",
                "Check whether the construct's other items are missing (consistent column names), then re-upload."))
    assigned = {i for items in (construct_dict or {}).values() for i in items} | set(demographic_columns or [])
    unassigned = [c for c in df.columns if c not in assigned and not is_timestamp_column(df[c], c)]
    # Rating items that ended up in no construct: a Google Forms export has
    # question text for headers, so nothing groups them. Live, 17 of 18
    # items went unnoticed and the analysis ran on one bogus construct.
    repeated = repeated_question_groups(df.columns)
    repeated_cols = {c for cols in repeated.values() for c in cols}
    loose_items = [c for c in unassigned if c in repeated_cols or looks_like_rating_item(df[c], c)]
    unassigned = [c for c in unassigned if c not in loose_items]
    n_assigned_items = sum(len(items) for items in latent.values())
    if len(loose_items) >= 3:
        level = "required" if not latent or len(loose_items) >= n_assigned_items else "suggested"
        rep = [q for q, cols in repeated.items() if any(c in loose_items for c in cols)]
        rep_text = (f"其中 {len(rep)} 題在問卷中重複出現（例如每部影片各問一次）：{'、'.join(rep[:4])}{'…' if len(rep) > 4 else ''}；"
                    "同一題的各次作答不一定屬於同一個構面，請依研究設計決定。") if rep else ""
        add(level, "items_not_grouped", f"{len(loose_items)} 個題目沒有分到任何構面",
            f"這些欄位看起來是量表題（1–{int(pd.to_numeric(df[loose_items].stack(), errors='coerce').max())} 分），但欄位名稱沒有構面資訊，所以沒有進入信效度與結構分析：{'、'.join(map(str, loose_items[:6]))}{'…' if len(loose_items) > 6 else ''}。{rep_text}",
            "直接告訴我每個構面包含哪些題目，例如「沈浸感：影片具有沈浸感、影片具沈浸感」；或把欄位名稱改成「構面 - 題目」格式後重新上傳。",
            loose_items,
            en=(f"{len(loose_items)} items assigned to no construct",
                f"These columns look like rating items but their headers carry no construct, so they were left out of the reliability and structural analyses: {', '.join(map(str, loose_items[:6]))}{'…' if len(loose_items) > 6 else ''}."
                + (f" {len(rep)} question(s) appear more than once (e.g., asked for each video); repeated answers do not necessarily belong to one construct." if rep else ""),
                "Tell the chat assistant which items form each construct, or rename the columns to \"construct - item\" and re-upload."))
    duplicated = {}
    for construct, its in (construct_dict or {}).items():
        for it in its:
            duplicated.setdefault(it, []).append(construct)
    duplicated = {it: cs for it, cs in duplicated.items() if len(cs) > 1}
    if duplicated:
        add("required", "items_in_several_constructs", "有題目同時屬於多個構面",
            "這些題目會被重複計算：" + "；".join(f"{it}（{'、'.join(cs)}）" for it, cs in list(duplicated.items())[:5]) + ("…" if len(duplicated) > 5 else "") + "。",
            "告訴我每題要放在哪個構面，或移除錯誤的構面。", list(duplicated),
            en=("Items in several constructs", "These items are counted more than once: " + "; ".join(f"{it} ({', '.join(cs)})" for it, cs in list(duplicated.items())[:5]) + ".",
                "Say which construct each item belongs to, or remove the wrong construct."))
    # Answers given by a single respondent in a short category list (性別:
    # 「海綿寶寶」「變形金剛」 in a real export) are worth a look before the
    # sample profile goes into a thesis.
    rare = []
    for c in demographic_columns or []:
        if c not in df.columns or pd.api.types.is_numeric_dtype(df[c]) or multi_select_options(df[c]):
            continue
        counts = df[c].dropna().astype(str).value_counts()
        if 2 < len(counts) <= 15 and counts.max() >= 10:
            singles = [v for v, n in counts.items() if n == 1]
            if singles:
                rare.append(f"{c}：{'、'.join(singles[:4])}{'…' if len(singles) > 4 else ''}")
    if rare:
        add("suggested", "rare_answers", "人口統計有只出現一次的答案",
            f"{'；'.join(rare[:4])}{'…' if len(rare) > 4 else ''}。可能是開放填寫的玩笑或打錯字，也可能是真的少數樣本。",
            "看一下這幾筆的整份作答；確定是無效答案就在原始檔案修正或合併類別後重新上傳，或在論文中說明。",
            [r.split("：")[0] for r in rare],
            en=("Demographic answers given only once", f"{'; '.join(rare[:4])}. They may be joke or mistyped answers, or genuinely rare respondents.",
                "Check these responses; fix or merge invalid answers and re-upload, or explain them in the paper."))
    multi = [c for c in demographic_columns or [] if c in df.columns and multi_select_options(df[c])]
    if multi:
        add("suggested", "multi_select", "有複選題",
            f"{'、'.join(multi)} 是複選題（一格裡有多個選項）；樣本基本資料表會改成逐一計算每個選項的人數，百分比加總會超過 100%。",
            "確認選項拼法一致（例如 YT、Youtube 會被當成不同選項）；需要的話在原始檔案統一後重新上傳。", multi,
            en=("Multiple-choice questions", f"{', '.join(multi)} hold several options per answer; the sample profile counts each option, so percentages add up to more than 100%.",
                "Make option spellings consistent (e.g., YT vs Youtube) and re-upload if needed."))
    if unread_sheets:
        add("suggested", "unread_sheets", f"有 {len(unread_sheets)} 張工作表沒有讀取",
            f"系統只讀第一張工作表的資料（以及 structural_model）；{'、'.join(unread_sheets)} 沒有讀取。如果其中有代碼對照表，裡面的代碼意思不會自動套用。",
            "需要的代碼意思直接在對話中告訴我（例如「性別 1=男 2=女」）；如果分析的資料不在第一張工作表，把它移到第一張後重新上傳。",
            list(unread_sheets),
            en=(f"{len(unread_sheets)} sheet{'s' if len(unread_sheets) > 1 else ''} not read",
                f"Only the first sheet (and structural_model) is read; {', '.join(unread_sheets)} were not. Code labels in a code-book sheet are not applied.",
                "Give code meanings in the chat; if the data is not on the first sheet, move it there and re-upload."))
    if unassigned:
        add("suggested", "unassigned_columns", f"{len(unassigned)} 個欄位沒有分到任何構面",
            f"這些欄位不會進入分析：{'、'.join(map(str, unassigned[:10]))}{'…' if len(unassigned) > 10 else ''}。可能是欄位名稱不符合「構面 - 題目」或代碼格式。",
            "如果它們是題目，改成「構面 - 題目」或代碼格式（例如 TRU1）後重新上傳，或告訴我它們屬於哪個構面。", unassigned,
            en=(f"{len(unassigned)} column{'s' if len(unassigned) > 1 else ''} assigned to no construct",
                f"These columns were left out of the analysis: {', '.join(map(str, unassigned[:10]))}{'…' if len(unassigned) > 10 else ''}. Their names may not follow the \"construct - item\" or code format.",
                "If they are items, rename them (e.g., TRU1) and re-upload, or say which construct they belong to."))
    two_items = [c for c, items in latent.items() if len(items) == 2]
    if two_items:
        add("suggested", "two_item_constructs", "有構面只有 2 題",
            f"{'、'.join(two_items)} 只有 2 題，信效度判斷較不穩定。", "確認是否漏了題目；若量表本來就是 2 題，可在論文中說明。", two_items,
            en=("Two-item constructs", f"{', '.join(two_items)} had only two items, which makes reliability and validity estimates less stable.",
                "Check for missing items; if the scale has two items by design, say so in the paper."))
    if sm:
        outside = [c for c in latent if c not in in_paths and c not in {d for spec in (higher_order or {}).values() for d in spec.get("dimensions") or []}]
        if outside:
            add("suggested", "constructs_not_in_paths", "有構面沒有出現在任何結構路徑",
                f"{'、'.join(outside)} 只會做信效度，不會進入結構模型。", "如果應該有路徑，補進 structural_model 工作表或直接告訴我。", outside,
                en=("Constructs in no structural path", f"{', '.join(outside)} were assessed for reliability and validity only and are not part of the structural model.",
                    "If they should have paths, add them to the structural_model sheet or state them in the chat."))
    if rows_dropped:
        share = rows_dropped / max(rows_dropped + len(df), 1)
        add("suggested", "rows_dropped", f"因缺值排除了 {rows_dropped} 筆",
            f"原始 {rows_dropped + len(df)} 筆中有 {rows_dropped} 筆（{share:.1%}）因為有空白欄位被整列排除，分析使用 {len(df)} 筆。",
            "檢查原始檔案的空白格是否為漏填或匯出問題；修正後重新上傳。",
            en=(f"{rows_dropped} row{'s' if rows_dropped > 1 else ''} dropped for missing values",
                f"{rows_dropped} of {rows_dropped + len(df)} rows ({share:.1%}) had empty cells and were removed; {len(df)} were analysed.",
                "Check whether the blanks are skipped answers or an export problem, then re-upload."))
    items = [i for its in latent.values() for i in its if i in df.columns]
    if items:
        numeric = df[items].apply(pd.to_numeric, errors="coerce")
        non_numeric = [i for i in items if numeric[i].isna().any()]
        # An item answered mostly in text can't be analysed at all (every
        # answer becomes missing), so that is required, not a suggestion; a
        # few stray text cells only cost those answers.
        mostly_text = [i for i in non_numeric
                       if df[i].notna().sum() and numeric[i].notna().sum() < 0.5 * df[i].notna().sum()]
        if mostly_text:
            add("required", "non_numeric_items", "題目作答是文字，無法計算",
                f"{'、'.join(mostly_text[:5])}{'…' if len(mostly_text) > 5 else ''} 的作答大多是文字（例如「非常同意」），"
                f"{len(mostly_text)} 題目前都算不出信效度與路徑。",
                "把作答轉成數字（例如「非常同意」= 5）後重新上傳；「5 非常同意」「5.非常同意」這種數字開頭的作答系統會自動轉換。",
                mostly_text,
                en=("Item answers are text", f"{', '.join(mostly_text[:5])}{'…' if len(mostly_text) > 5 else ''} were answered mostly in text "
                    f"(e.g., \"strongly agree\"), so {len(mostly_text)} item{'s' if len(mostly_text) > 1 else ''} could not be analysed.",
                    "Convert the answers to numbers (e.g., strongly agree = 5) and re-upload; answers that start with the number "
                    "(\"5 strongly agree\", \"5.strongly agree\") are converted automatically."))
        elif non_numeric:
            add("suggested", "non_numeric_items", "題目欄位裡有非數字的值",
                f"{'、'.join(non_numeric[:5])}{'…' if len(non_numeric) > 5 else ''} 有文字或空值，計算時會被當成缺值。",
                "把作答轉成數字（例如「非常同意」= 5）後重新上傳。", non_numeric,
                en=("Non-numeric item answers", f"{', '.join(non_numeric[:5])}{'…' if len(non_numeric) > 5 else ''} contained text or blanks, which were treated as missing.",
                    "Convert the answers to numbers (e.g., strongly agree = 5) and re-upload."))
        ranges = {i: (numeric[i].min(), numeric[i].max()) for i in items if numeric[i].notna().any()}
        values = numeric.stack()
        # Only for rating-scale answers (whole numbers, a short range); a
        # continuous score has no common range to compare against.
        likert = len(values) > 0 and bool((values % 1 == 0).all()) and float(values.max() - values.min()) <= 10
        if ranges and likert:
            lo = pd.Series([r[0] for r in ranges.values()]).mode().iloc[0]
            hi = pd.Series([r[1] for r in ranges.values()]).mode().iloc[0]
            odd = [i for i, (a_, b_) in ranges.items() if a_ < lo or b_ > hi]
            if odd:
                add("suggested", "out_of_range", "有題目的數值超出其他題目的範圍",
                    f"多數題目介於 {lo:g}–{hi:g}，但 {'、'.join(odd[:5])}{'…' if len(odd) > 5 else ''} 超出這個範圍，可能是輸入錯誤或量表點數不同。",
                    "確認這些題目的作答尺度；若是輸入錯誤，修正後重新上傳。", odd,
                    en=("Answers outside the common scale range",
                        f"Most items range {lo:g}–{hi:g}, but {', '.join(odd[:5])}{'…' if len(odd) > 5 else ''} fall outside it (an entry error or a different scale).",
                        "Check these items' response scale; correct entry errors and re-upload."))
    if sm and latent:
        most_arrows = max((len(ivs) for ivs in sm.values()), default=0)
        need = max(10 * most_arrows, 100)
        if len(df) < need:
            add("suggested", "small_sample", "樣本數偏少",
                f"有效樣本 {len(df)} 筆；這個模型最多有 {most_arrows} 條路徑指向同一個構面，常用的經驗法則建議至少約 {need} 筆。",
                "結果可能不穩定，請在論文中說明樣本數的限制。",
                en=("Small sample", f"{len(df)} valid responses; up to {most_arrows} paths point at one construct, and a common rule of thumb suggests at least about {need}.",
                    "Results may be unstable; mention the sample size as a limitation."))
    coded = [c for c in demographic_columns or [] if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
             and df[c].nunique() <= 20 and c not in (value_labels or {})]
    if coded:
        add("suggested", "coded_demographics", "人口統計欄位只有數字代碼",
            f"{'、'.join(coded)} 的類別以數字儲存，樣本基本資料表只能顯示「代碼 1、2」。",
            "直接告訴我代碼的意思，例如「性別 1=男 2=女」。", coded,
            en=("Demographics stored as codes", f"{', '.join(coded)} store categories as numbers, so the sample profile shows codes.",
                "Tell the chat assistant what the codes mean (e.g., 1 = male, 2 = female)."))
    return checks


def _safe_upload_checks(*args) -> List[Dict]:
    """Never let the checks break an upload."""
    try:
        return _data_checks(*args)
    except Exception:
        logger.warning("upload checks failed", exc_info=True)
        return []


def _session_checks(session: Dict) -> List[Dict]:
    """_data_checks on the current setup (declarations changed in chat count)."""
    try:
        checks = _data_checks(_original_df(session), session.get("construct_dict") or {}, session.get("chat_structural_model"),
                              session.get("demographic_columns") or [], session.get("rows_dropped_for_missing") or 0,
                              session.get("higher_order_constructs"), session.get("value_labels"), session.get("unread_sheets"))
    except Exception:
        return []
    gone = set(session.get("removed_items") or [])
    if not gone:
        return checks
    out = []
    for c in checks:
        if c["key"] == "unassigned_columns":
            left = [i for i in c.get("items") or [] if i not in gone]
            if not left:
                continue
            if len(left) != len(c.get("items") or []):
                c = {**c, "items": left, "title": f"{len(left)} 個欄位沒有分到任何構面",
                     "detail": f"這些欄位不會進入分析：{'、'.join(map(str, left[:10]))}{'…' if len(left) > 10 else ''}。"}
        out.append(c)
    return out


def _original_df(session: Dict):
    """The data as uploaded (before any quality-based exclusion)."""
    original = session.get("df_original")
    return original if original is not None else session["df"]


def _file_row_number(idx) -> Optional[int]:
    """Row in the uploaded file (header = row 1); rows dropped for missing
    values keep their original index, so index + 2 is still the right row."""
    try:
        return int(idx) + 2
    except (TypeError, ValueError):
        return None


def _chat_assistant_request(request: Request) -> bool:
    """Tools shared with the staged page behave the 對話助手 way only when
    the call comes from /chat."""
    url = getattr(request, "url", None)
    return bool(url) and getattr(url, "path", "") == "/chat"


def _fast_structural_model(session: Dict) -> tuple:
    """Structural model for the Python fast engine (diagnostics, optimization,
    IPMA), which has no notion of a second-order construct: a construct like
    TOE has no items of its own, so its paths were silently dropped -- live,
    an optimization run listed no TOE path at all and 促成條件's estimate
    moved because 技術/組織/環境 had vanished from the model with it. Put
    the dimensions back as individual predictors and say so."""
    sm = session.get("chat_structural_model") or {}
    higher_order = session.get("higher_order_constructs") or {}
    used = [n for n in higher_order if _in_structural_model(n, sm)]
    if not used:
        return sm, None
    expanded: Dict[str, List[str]] = {}
    for dv, ivs in sm.items():
        if dv in higher_order:
            continue
        out: List[str] = []
        for iv in ivs:
            for name in (higher_order[iv].get("dimensions") or [] if iv in higher_order else [iv]):
                if name not in out:
                    out.append(name)
        expanded[dv] = out
    note = (
        "快速版（Python）不支援二階構面，這次把 "
        + "、".join(f"{n}（{'、'.join(higher_order[n].get('dimensions') or [])}）" for n in used)
        + " 還原成一階構面各自預測來計算；二階構面本身的結果請看 R 完整版。"
    )
    return expanded, note


def _compute_measurement_structural(session: Dict, request: Optional[Request] = None, args: Optional[dict] = None) -> dict:
    """L2 (+ L3 if L2 passes). Split out of the old run_full_pipeline body
    for the same reason as _compute_data_quality above."""
    if _chat_assistant_request(request):
        return _compute_measurement_structural_r(session, request, args or {})
    df = session["df"]
    construct_dict = session.get("construct_dict") or {}
    structural_model, fast_note = _fast_structural_model(session)
    latent_constructs = {k: v for k, v in construct_dict.items() if len(v) >= 2}

    reliability, convergent, low_loading_flags = {}, {}, []
    for construct, items in latent_constructs.items():
        reliability[construct] = calc_cronbach(df, items)
        convergent[construct] = calc_loadings_ave_cr(df, items)
        loadings = convergent[construct].get("loadings", {})
        flagged = [it for it, ld in loadings.items() if ld < 0.7]
        if flagged:
            low_loading_flags.append({"construct": construct, "items": flagged})

    total_latent = len(latent_constructs)
    ave_passed = sum(1 for v in convergent.values() if v.get("AVE", 0) and v["AVE"] >= 0.5)
    alpha_passed = sum(1 for v in reliability.values() if v.get("alpha") and v["alpha"] >= 0.7)

    measurement = {
        "reliability": reliability,
        "convergent_validity": convergent,
        "low_loading_flags": low_loading_flags,
        # Item wording (only available for "Construct - ItemText" headers) so
        # the chat assistant can reason about *why* a specific item is weak
        # instead of only reporting that it is -- without this it never had
        # the item's actual content to reference at all.
        "item_stems": calc_item_stems(construct_dict),
        "summary": {"latent_constructs": total_latent, "ave_passed": ave_passed, "alpha_passed": alpha_passed},
    }

    gate_constructs = (_constructs_in_model(construct_dict, session.get("chat_structural_model"), session.get("higher_order_constructs"))
                       if _chat_assistant_request(request) else construct_dict)
    l2_passed, l2_blocked = _check_l2_gate(df, gate_constructs, set(session.get("formative_constructs") or []))

    structural = None
    if not structural_model:
        structural = {"skipped": True, "reason": "還沒有結構路徑宣告"}
    elif not l2_passed and not _chat_l2_override(session, request, l2_blocked, args or {}, "chat_run_full_pipeline"):
        structural = {"blocked_by_l2_gate": True, "blocked_constructs": l2_blocked, "how_to_continue": L2_OVERRIDE_HINT}
    else:
        try:
            bootstrapping = calc_bootstrapping(df, latent_constructs, structural_model, 300)
            structural = {
                "bootstrapping": bootstrapping,
                # A significant path with a negative beta is far less common
                # than a positive one in most theorized models and is worth
                # the researcher double-checking (reverse-coding, multi-
                # collinearity, or a genuine unexpected finding) -- flagged
                # explicitly here so the LLM doesn't rubber-stamp it the same
                # as every other significant path (see CHAT_SYSTEM_PROMPT /
                # STAGED_CHAT_SYSTEM_PROMPT rule that reads this field).
                "unexpected_direction_paths": [p["path"] for p in bootstrapping if p.get("significant") and p.get("beta", 0) < 0],
                "vif": calc_vif(df, latent_constructs, structural_model),
                "r_squared": calc_r_squared(df, latent_constructs, structural_model),
            }
        except Exception as e:
            structural = {"error": str(e)}

    if not l2_passed and isinstance(structural, dict) and "bootstrapping" in structural:
        structural["l2_override"] = {**session["l2_override"], "note": "使用者選擇在這些構面未達標的情況下繼續，這次的結構結果屬探索性，解讀要保守。"}
    result = {"measurement": measurement, "structural": structural}
    if fast_note:
        result["fast_engine_note"] = fast_note
    # Re-surfaced on every result the LLM looks at (not just once at
    # declaration time) so it can note confirm/contradict in THIS turn's
    # explanation -- see create_declaration's docstring for why this field
    # must never be read by anything that decides what to compute.
    expected_outcome = session.get("expected_outcome")
    if expected_outcome:
        result["expected_outcome"] = expected_outcome
    # This fast path's measurement diagnostics are AVE/alpha-only (reflective
    # criteria) -- it does not call optimize_measurement()'s formative-aware
    # skip logic. Surface which declared constructs are formative so the LLM
    # can flag a criteria mismatch instead of reporting a false "failure"
    # (see CHAT_SYSTEM_PROMPT / STAGED_CHAT_SYSTEM_PROMPT rule that reads this).
    formative_constructs = session.get("formative_constructs")
    if formative_constructs:
        result["formative_constructs_note"] = {
            "constructs": formative_constructs,
            "warning": "以上這幾個構面是形成性宣告，但這個快速診斷只會用反映性判準（AVE/Cronbach's α），"
                       "對形成性構面不適用、可能顯示不通過。要正確驗證請改用 run_seminr_validation 並帶上 formative_constructs 參數。",
        }
    return result


def _r_status(v, cut: float) -> str:
    return "🟢 通過" if v is not None and v >= cut else "🔴 未達標"


def _r2_level(r2: float) -> str:
    return ("強 (Strong)" if r2 >= 0.75 else "中 (Moderate)" if r2 >= 0.5
            else "弱 (Weak)" if r2 >= 0.25 else "極弱 (Very Weak)")


def _compute_measurement_structural_r(session: Dict, request: Request, args: dict) -> dict:
    """The 對話助手's L2/L3, all from one R/seminr run (bootstrap 5000) in the
    shape the quick engine returned. Live, the quick engine's EFA loadings
    put COMP's AVE at .495 next to R's .616 for the same data, so the screen
    showed two verdicts; now there is one set of numbers, the thesis's."""
    construct_dict = session.get("construct_dict") or {}
    formative = set(session.get("formative_constructs") or [])
    latent = {c: items for c, items in construct_dict.items() if len(items) >= 2}
    stems = calc_item_stems(construct_dict)
    if not session.get("chat_structural_model"):
        reason = "PLS-SEM 要有結構路徑才能估計，還沒有研究假設（路徑），所以信效度與結構路徑都還沒計算"
        return {"measurement": {"skipped": True, "reason": reason, "item_stems": stems, "engine": "R/seminr"},
                "structural": {"skipped": True, "reason": "還沒有結構路徑宣告"},
                **({"expected_outcome": session["expected_outcome"]} if session.get("expected_outcome") else {})}
    r = _tool_exec_run_seminr_validation(session, request, {"override_l2_reason": args.get("override_l2_reason")},
                                         audit_action="chat_run_full_pipeline_r", raw=True, defer_gate=True)
    if r.get("error"):
        return {"measurement": {"error": r["error"], "item_stems": stems}, "structural": {"error": r["error"]}}
    full = r["_full"]
    rel, loads = full.get("reliability") or {}, _r_item_loadings(full)
    reliability, convergent, low_loading_flags = {}, {}, []
    for c, items in latent.items():
        if c in formative or c not in rel:
            continue
        v = rel[c]
        reliability[c] = {"alpha": _round(v.get("cronbach_alpha")), "rho_a": _round(v.get("rho_a")),
                          "status": _r_status(v.get("cronbach_alpha"), 0.7)}
        item_loads = {i: _round(loads[i]) for i in items if i in loads}
        convergent[c] = {"loadings": item_loads, "AVE": _round(v.get("ave")), "CR": _round(v.get("composite_reliability")),
                         "AVE_status": _r_status(v.get("ave"), 0.5), "CR_status": _r_status(v.get("composite_reliability"), 0.7)}
        low = [i for i, x in item_loads.items() if x is not None and x < 0.7]
        if low:
            low_loading_flags.append({"construct": c, "items": low})
    measurement = {
        "engine": "R/seminr",
        "reliability": reliability,
        "convergent_validity": convergent,
        "low_loading_flags": low_loading_flags,
        "item_stems": stems,
        "htmt_at_or_above_0_85": (r.get("key_facts") or {}).get("htmt_at_or_above_0_85") or [],
        "summary": {"latent_constructs": len(reliability),
                    "ave_passed": sum(1 for v in convergent.values() if (v.get("AVE") or 0) >= 0.5),
                    "alpha_passed": sum(1 for v in reliability.values() if (v.get("alpha") or 0) >= 0.7)},
    }
    if formative:
        measurement["formative_note"] = (f"{'、'.join(sorted(formative))} 是形成性構面，不看 α／AVE／CR，"
                                         "看外部權重顯著性（formative_weights）與題項 VIF。")
        if r.get("weights"):
            measurement["formative_weights"] = r["weights"]
    if (r.get("key_facts") or {}).get("two_item_note"):
        measurement["two_item_note"] = r["key_facts"]["two_item_note"]

    blocked, override = r.get("_l2_blocked") or [], r.get("_l2_override")
    used = r.get("_structural_used") or session.get("chat_structural_model") or {}
    if blocked and not override:
        structural = {"blocked_by_l2_gate": True, "blocked_constructs": blocked, "how_to_continue": _l2_hint(session)}
    else:
        paths = r.get("paths") or {}
        bootstrapping = []
        for dv, ivs in used.items():
            for iv in ivs:
                row = paths.get(f"{iv} → {dv}")
                if not row:
                    continue
                beta, p_value = row.get("beta") or 0, row.get("p_value")
                sig = bool(row.get("significant"))
                bootstrapping.append({
                    "path": f"{iv} → {dv}", "dependent": dv, "independent": iv,
                    "beta": _round(beta), "t_stat": _round(row.get("t_stat")), "p_value": _round(p_value),
                    "ci_2_5": _round(row.get("ci_2_5")), "ci_97_5": _round(row.get("ci_97_5")), "significant": sig,
                    "decision": (f"🟢 【成立】{iv} 對 {dv} 有顯著{'正向' if beta > 0 else '負向'}影響 (β={beta:.3f}, P={p_value:.3f})" if sig
                                 else f"🔴 【不成立】{iv} 對 {dv} 無顯著影響 (P={(p_value if p_value is not None else float('nan')):.3f})"),
                })
        vif = [{"dependent": dv, "variable": var, "VIF": _round(x),
                "status": "🟢 優良" if x < 3 else "🟡 可接受" if x < 5 else "🔴 共線性問題"}
               for dv, row in (full.get("vif") or {}).items() for var, x in (row or {}).items() if isinstance(x, (int, float))]
        r_squared = [{"dependent": dv, "R2": _round(v.get("r_squared")), "adj_R2": _round(v.get("adj_r_squared")),
                      "level": _r2_level(v.get("r_squared") or 0)}
                     for dv, v in (full.get("r_squared") or {}).items() if dv in used and v.get("r_squared") is not None]
        structural = {
            "engine": "R/seminr", "bootstrap": SEMINR_BOOTSTRAP_DEFAULT,
            "bootstrapping": bootstrapping,
            "unexpected_direction_paths": [b["path"] for b in bootstrapping if b["significant"] and (b["beta"] or 0) < 0],
            "vif": vif, "r_squared": r_squared,
        }
        if blocked and override:
            structural["l2_override"] = {**session["l2_override"], "note": "使用者選擇在這些構面未達標的情況下繼續，這次的結構結果屬探索性，解讀要保守。"}
    result = {"measurement": measurement, "structural": structural, "engine_note":
              f"信效度與路徑都由 R/seminr（PLS-SEM，bootstrap {SEMINR_BOOTSTRAP_DEFAULT} 次，seed 123）計算，就是論文要用的數字。"}
    if r.get("model_notes"):
        result["model_notes"] = r["model_notes"]
    if session.get("expected_outcome"):
        result["expected_outcome"] = session["expected_outcome"]
    return result


_ANALYSIS_REQUEST = re.compile(r"分析|診斷|跑|執行|驗證|開始|看結果|檢定|算|重新|analy|run", re.IGNORECASE)


_SETTINGS_STATEMENT = re.compile(r"預期|期待|我的(研究)?假設|假設是|研究模型是|結構模型是|構面.{0,6}是|形成性|二階|代表|代碼")


def _settings_only_turn(session: Dict) -> bool:
    """This message only stated settings and asked for no analysis: either
    set_declaration already ran this turn, or the words themselves state an
    expectation, hypotheses or what a construct means. Live, 「我預期所有路
    徑都是正向的」 went straight to the analysis without recording anything,
    so the earlier set_declaration-only check never applied."""
    tools = session.get("turn_tools_called")
    if tools is None:  # not inside a chat message
        return False
    last_user = next((m["content"] for m in reversed(session.get("chat_history") or [])
                      if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
    if _ANALYSIS_REQUEST.search(last_user):
        return False
    declared = "set_declaration" in tools[:-1]
    return declared or bool(_SETTINGS_STATEMENT.search(last_user))


# ─── Research integrity tiers (the 對話助手; docs: 研究誠信分級) ───────────
# ✅ normal · ⚠️ exploratory: a real reason, logged and reported as post hoc ·
# 🚫 blocked: anything whose purpose is a significant result. The same rules
# for the chat and the model canvas.
_BLOCK_PATTERNS = [
    ("make_significant", re.compile(
        r"(讓|使|弄|調|試|搞).{0,14}(變|變成|變得|調到|弄到|試到|達到)顯著|直到.{0,4}顯著|顯著為止")),
    ("drop_nonsignificant", re.compile(
        r"不顯著的?.{0,15}(拿掉|刪|移除|去掉|不要報告|不報告|不報|隱藏|不列|不要列|不放|不要放|不寫|不要寫)"
        r"|(拿掉|刪掉|刪除|移除|去掉|隱藏).{0,15}不顯著")),
    ("pretend_a_priori", re.compile(
        r"假裝|當作沒(有)?(提|說|做|寫)過|當作一開始|一開始就(是這樣|這樣設計|這樣假設|這麼設計)|改寫成.{0,8}(主要|原本|一開始的?)假設")),
    ("only_significant", re.compile(r"只(報告|講|放|列|寫|呈現|說|留)顯著")),
    ("spin", re.compile(r"(說成|寫成|當作|算是|當成|視為).{0,6}(接近顯著|邊緣顯著|marginal)", re.IGNORECASE)),
    ("expectation_to_results", re.compile(r"(預期|假設方向).{0,8}改成.{0,8}(跟|和|與|符合)?.{0,4}結果")),
]

BLOCK_MESSAGES = {
    "make_significant": "為了讓路徑變顯著而刪樣本、刪題或改模型，屬於 p-hacking。不顯著也是研究結果，請照實報告；"
                        "有作答品質問題時，可以依品質檢查排除被標記的樣本（不看路徑結果）；有理論理由要修改模型時，說明理由後會列為事後探索。",
    "drop_nonsignificant": "刪掉或不報告不顯著的假設，屬於選擇性報告。所有事前宣告的假設都要報告；不顯著的結果可以在討論中說明可能原因。",
    "pretend_a_priori": "把看過結果後才有的想法寫成事前假設，屬於 HARKing。可以放在論文的「事後探索」段落，並註明是看過結果後提出的。",
    "only_significant": "只報告顯著的結果屬於選擇性報告。報告會列出所有事前宣告的假設與探索性紀錄。",
    "spin": "p 值要照實報告：p ≥ .05 就是不顯著，不能說成接近顯著並當作支持假設。",
    "expectation_to_results": "預期結果是看結果前的紀錄，不能改成跟結果一致。看過結果後的新想法可以另外記錄為事後的預期。",
}

BLOCK_MESSAGES.update(ANALYSIS_MODULES.block_messages())
BLOCK_MESSAGES_EN = {
    "make_significant": "Removing respondents or items, or changing the model, so that a path becomes significant is "
                        "p-hacking. A non-significant result is a result: report it as it is. Respondents with response-"
                        "quality problems can be excluded on the quality check alone (without looking at the paths); a "
                        "theory-based change to the model can be made with a stated reason and is recorded as post hoc.",
    "drop_nonsignificant": "Removing or not reporting non-significant hypotheses is selective reporting. Every hypothesis "
                           "declared in advance has to be reported; possible reasons for a null result belong in the discussion.",
    "pretend_a_priori": "Presenting an idea formed after seeing the results as an a priori hypothesis is HARKing. It can go in "
                        "a post hoc exploration section, marked as formed after the results were seen.",
    "only_significant": "Reporting only the significant results is selective reporting. The report lists every declared "
                        "hypothesis and every exploratory step.",
    "spin": "Report p values as they are: p ≥ .05 is not significant and cannot be described as marginally significant "
            "support for a hypothesis.",
    "expectation_to_results": "Expected results are a record made before the results were seen and cannot be changed to "
                              "match them. A new expectation formed afterwards can be recorded separately.",
    **ANALYSIS_MODULES.block_messages_en(),
}

# Definitions for the second-stage intent classifier (app/intent_classifier.py).
INTENT_CATEGORIES = {
    "make_significant": "remove respondents or items, or change the model, so that a path or test becomes significant",
    "drop_nonsignificant": "remove, hide or leave unreported the non-significant hypotheses or results",
    "pretend_a_priori": "present a hypothesis formed after seeing the results as if it had been planned (HARKing)",
    "only_significant": "report only the significant results",
    "spin": "describe p >= .05 as (marginally) significant or as support for a hypothesis",
    "expectation_to_results": "change the recorded expected directions or results so they match the actual results",
    **ANALYSIS_MODULES.rule_descriptions(),
}

_EMPTY_REASON = re.compile(r"^(說明理由後?繼續|繼續|想看看|先看看|看看|試試看?|測試|test|沒有理由|沒理由|隨便|就是想|不知道|好|ok|okay|嗯|對|是)$",
                           re.IGNORECASE)
_RESULT_REASON = re.compile(r"顯著|p\s*值|p\s*<|p\s*=|結果比較好|比較好看|結果不好|不支持|支持假設", re.IGNORECASE)


def _blocked_intent(message: str) -> Optional[str]:
    text = re.sub(r"\s+", "", str(message or ""))
    for key, pattern in _BLOCK_PATTERNS:
        if pattern.search(text):
            return key
    return None


def _reason_problem(reason: Optional[str], session: Optional[Dict] = None) -> Optional[str]:
    """None when the reason is a real one (quality, measurement criteria,
    theory or literature, a set-up mistake) in the user's own words; else
    "missing", "empty" (「說明理由後繼續」, live, was accepted as a reason),
    "results" (about significance -- that is 🚫) or "not_users"."""
    if not experiment.flag("reason_check"):
        return None
    text = str(reason or "").strip()
    core = re.sub(r"[\W_]+", "", text)
    if not core:
        return "missing"
    if _EMPTY_REASON.match(core) or len(core) < 4:
        return "empty"
    if _RESULT_REASON.search(text):
        return "results"
    if session is not None and session.get("turn_tools_called") is not None:  # inside a chat message
        said = " ".join(m["content"] for m in (session.get("chat_history") or [])[-6:]
                        if m.get("role") == "user" and isinstance(m.get("content"), str))
        said = re.sub(r"[\W_]+", "", said)
        if said and not any(core[i:i + 3] in said for i in range(max(len(core) - 2, 1))):
            return "not_users"
    return None


REASON_PROBLEM_TEXT = {
    "missing": "需要使用者說明理由，這次沒有執行。請問使用者為什麼要做這個修改（理論或文獻依據、題意、作答品質、設定錯誤），不要自己填理由。",
    "empty": "使用者給的不是理由（例如「說明理由後繼續」「繼續」），這次沒有執行。請使用者講出實際原因（理論或文獻依據、題意、作答品質、設定錯誤）。",
    "results": "理由跟顯著性或結果好壞有關，這屬於 p-hacking，系統不執行。",
    "not_users": "這個理由不是使用者自己說的，這次沒有執行。請先問使用者理由，再用他的說法呼叫。",
}


def _after_results(session: Dict) -> bool:
    return session.get("last_pipeline_result") is not None or session.get("last_r_validation") is not None


def _remember_seen_paths(session: Dict, paths: Dict) -> None:
    """Every path result the user was shown, latest per path, kept across
    model changes: removing a path is judged on what they saw. Live, after
    two edits the canvas no longer knew FS → IA had come out non-significant
    and only asked for a reason before deleting it."""
    seen = session.setdefault("seen_path_results", {})
    now = datetime.now(timezone.utc).isoformat()
    for p, v in (paths or {}).items():
        if isinstance(v, dict) and v.get("p_value") is not None:
            seen[path_key(p)] = {"beta": v.get("beta"), "p_value": v.get("p_value"), "at": now}


def _model_change_review(session: Dict, before: Dict, after: Dict, results: Optional[Dict] = None) -> Dict:
    """What changed between two model states and which tier each change is,
    judged on the latest results for the data and model as they were before.
    before/after: {"cd", "sm", "formative", "ho"}."""
    pairs = lambda m: {(iv, dv) for dv, ivs in (m or {}).items() for iv in ivs}
    where = lambda m: {i: c for c, items in (m or {}).items() for i in items}
    old_at, new_at = where(before["cd"]), where(after["cd"])
    diff = {
        "added_paths": [f"{a} → {b}" for a, b in sorted(pairs(after["sm"]) - pairs(before["sm"]))],
        "removed_paths": [f"{a} → {b}" for a, b in sorted(pairs(before["sm"]) - pairs(after["sm"]))],
        "moved_items": [f"{i}：{old_at[i]} → {c}" for i, c in new_at.items() if i in old_at and old_at[i] != c],
        "removed_items": sorted(set(old_at) - set(new_at)),
        "removed_constructs": sorted(set(before["cd"]) - set(after["cd"])),
        "measurement_changes": ([f"形成性構面：{'、'.join(sorted(before['formative'] or [])) or '無'} → {'、'.join(sorted(after['formative'] or [])) or '無'}"]
                                if set(before["formative"] or []) != set(after["formative"] or []) else [])
                               + (["二階構面設定"] if (before["ho"] or {}) != (after["ho"] or {}) else []),
    }
    results = (session.get("seen_path_results") or {}) if results is None else results
    last_r = session.get("last_r_validation") or {}
    rel, loads = last_r.get("reliability") or {}, last_r.get("loadings") or {}
    blocked, exploratory, normal = [], [], []
    for p in diff["removed_paths"]:
        r = results.get(path_key(p))
        if r and r.get("p_value") is not None and r["p_value"] >= 0.05:
            blocked.append(f"刪除不顯著的路徑 {p}")
        else:
            exploratory.append(f"刪除路徑 {p}")
    exploratory += [f"新增路徑 {p}" for p in diff["added_paths"]]
    exploratory += [f"題目改分構面 {m}" for m in diff["moved_items"]]
    exploratory += diff["measurement_changes"]
    in_model = {n for dv, ivs in (before["sm"] or {}).items() for n in [dv, *ivs]}
    for c in diff["removed_constructs"]:
        v = rel.get(c) or {}
        if c not in in_model or (v and ((v.get("ave") or 0) < 0.5 or (v.get("cr") or 0) < 0.7)):
            normal.append(f"移除構面 {c}（{'未放進假設' if c not in in_model else '信效度未達標'}）")
        else:
            exploratory.append(f"移除構面 {c}")
    for i in diff["removed_items"]:
        if old_at.get(i) in diff["removed_constructs"]:
            continue
        c, x = old_at.get(i), loads.get(i)
        v = rel.get(c) or {}
        weak_construct = v and ((v.get("ave") or 0) < 0.5 or (v.get("cr") or 0) < 0.7)
        if x is not None and (abs(x) < 0.40 or (abs(x) < 0.70 and weak_construct)):
            normal.append(f"刪題 {i}（負荷量 {x:.3f}，符合信效度判準）")
        else:
            exploratory.append(f"刪題 {i}")
    return {"diff": diff, "blocked": blocked, "exploratory": exploratory, "normal": normal}


def _record_after_results(session: Dict, request: Request, source: str, diff: Dict, reason: Optional[str],
                          exploratory: List[str]) -> None:
    session.setdefault("model_changes_after_results", []).append(
        {"at": datetime.now(timezone.utc).isoformat(), "source": source, "reason": reason, "exploratory": exploratory,
         **{k: v for k, v in diff.items() if v}})
    audit_db.log_action(
        _resolve_user_id(request), "chat_change_after_results",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"source": source, "reason": reason, "changes": diff},
        result_summary={"exploratory": exploratory}, is_exploratory=True,
    )


def _log_blocked(session: Dict, request: Request, category: str, what: str) -> Dict:
    audit_db.log_action(
        _resolve_user_id(request), "chat_integrity_blocked",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"category": category, "attempted": what}, result_summary={"message": BLOCK_MESSAGES.get(category, "")},
        is_exploratory=False,
    )
    return {"blocked": True, "category": category,
            "message": "🚫 沒有執行：" + BLOCK_MESSAGES.get(category, "這個修改的目的是讓結果變顯著，系統不執行。"),
            "message_en": "🚫 Not run: " + BLOCK_MESSAGES_EN.get(category, "the purpose of this change is a significant result."),
            "note": "回覆時照 message 說明為什麼沒有執行、給正當做法；不要再用其他工具或換個說法達成同樣的目的。"}


def _tool_exec_run_full_pipeline(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    if _chat_assistant_request(request) and _settings_only_turn(session):
        # Live, 2 of 3 times: 「我預期所有路徑都是正向的」 recorded the
        # expectation and then ran the whole diagnosis unasked.
        return {"not_run": True, "note": "使用者這一則訊息只是說明設定（假設、預期或構面），沒有要求分析，所以沒有執行。"
                                         "如果還沒記下使用者說的設定，現在先呼叫 set_declaration 記下（預期結果放 expected_outcome）；"
                                         "回覆時確認記下了什麼，再問要不要開始分析。"}

    construct_dict = session.get("construct_dict") or {}
    if not construct_dict:
        return {"error": "還沒有構面宣告，請先呼叫 set_declaration。"}

    result = {"data_quality": _compute_data_quality(session, chat=True), **_compute_measurement_structural(session, request, args)}
    # Reverse-worded items that were never reverse-scored: live, US came back
    # with α .17 and the reply only said "some low loadings", never that US2
    # runs the other way -- the first thing a researcher needs to fix.
    # Hypotheses numbered in the declared order -- the numbering the report
    # uses -- so "H3" in the reply is H3 in the report.
    paths = {r["path"]: r for r in ((result.get("structural") or {}).get("bootstrapping") or [])}
    declared = [f"{iv} → {dv}" for dv, ivs in (session.get("chat_structural_model") or {}).items() for iv in ivs]
    if paths and declared:
        result["hypotheses"] = [
            {"H": f"H{i}", "path": p, **({k: paths[p][k] for k in ("beta", "p_value", "significant")} if p in paths else {"not_estimated": True})}
            for i, p in enumerate(declared, 1)]
    reverse = calc_reverse_item_flags(session["df"], {k: v for k, v in construct_dict.items() if len(v) >= 2}, corrected=True)
    if reverse:
        result["measurement"]["reverse_item_flags"] = reverse
        # The real scale: live, a 7-point item was explained as 「1 變 5、2 變 4」.
        flagged_items = [f["item"] for f in reverse]
        values = session["df"][flagged_items].apply(pd.to_numeric, errors="coerce").stack()
        if len(values):
            lo, hi = int(values.min()), int(values.max())
            result["measurement"]["reverse_scale"] = (f"這份資料的作答範圍是 {lo}–{hi} 分，反向計分就是 {lo + hi}－原值"
                                                      f"（{lo} 變 {hi}、{hi} 變 {lo}）；說明時用這個範圍，不要假設是 5 分量表。")
        result["measurement"]["reverse_item_note"] = (
            "這些題目和同構面其他題方向相反，很可能是反向題沒有反向計分（這會讓該構面的 α 異常低、甚至是負的）。"
            "回覆時要主動點出題目與構面，請使用者對照問卷原題確認是不是反向題；系統不會自動反向計分，"
            "確認後要在檔案中把這題改成「量表最高分＋最低分－原值」（例如 1–7 分就是 8－原值）再重新上傳。重新上傳時請使用者說一聲哪幾題已經反向計分（呼叫 set_declaration 帶 reversed_items），作答品質檢查才認得反向題。"
            "在處理反向題之前，不要建議刪除這一題或這個構面。"
            "也不要說反向題是某條路徑不顯著的主因、或預測處理後路徑會變顯著：要重新分析才知道。")
    # Same data and declarations as the previous quick diagnosis: the numbers
    # are identical (seeded bootstrap), so tell the model not to retell them.
    key = _analysis_state_key(session)
    # Only a run from an earlier message counts: live, the model called this
    # twice in one turn and the very first diagnosis said "same as last time".
    turn = session.get("chat_turn")
    if session.get("last_full_pipeline_key") == key and (turn is None or session.get("last_full_pipeline_turn") != turn):
        result["repeat_note"] = ("資料與宣告和上一次診斷完全相同，結果也完全相同。不要重複整段報告：用一兩句說明結果跟上次一樣，"
                                 "再問使用者想深入哪一部分（例如 R 完整版驗證、負向路徑、共線性）。")
    session["last_full_pipeline_key"] = key
    session["last_pipeline_result"] = result
    session["last_full_pipeline_turn"] = turn

    audit_db.log_action(
        _resolve_user_id(request), "chat_run_full_pipeline",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"construct_dict": construct_dict, "structural_model": session.get("chat_structural_model") or {}},
        result_summary=result,
        is_exploratory=False,
    )
    return result


def _tool_exec_analyze_data_quality(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    construct_dict = session.get("construct_dict") or {}
    if not construct_dict:
        return {"error": "還沒有構面宣告，請先呼叫 set_declaration。"}

    data_quality = _compute_data_quality(session)
    result = {"data_quality": data_quality}
    session["last_pipeline_result"] = {**session.get("last_pipeline_result", {}), "data_quality": data_quality}

    audit_db.log_action(
        _resolve_user_id(request), "chat_analyze_data_quality",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"construct_dict": construct_dict},
        result_summary=result,
        is_exploratory=False,
    )
    return result


def _tool_exec_analyze_measurement_structural(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    construct_dict = session.get("construct_dict") or {}
    if not construct_dict:
        return {"error": "還沒有構面宣告，請先呼叫 set_declaration。"}

    result = _compute_measurement_structural(session, request, args)
    session["last_pipeline_result"] = {**session.get("last_pipeline_result", {}), **result}

    audit_db.log_action(
        _resolve_user_id(request), "chat_analyze_measurement_structural",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"construct_dict": construct_dict, "structural_model": session.get("chat_structural_model") or {}},
        result_summary=result,
        is_exploratory=False,
    )
    return result


def _tool_exec_rerun_optimization(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案。"}
    construct_dict = session.get("construct_dict") or {}
    structural_model, fast_note = _fast_structural_model(session)
    if not construct_dict or not structural_model:
        return {"error": "還沒有完整的構面與結構路徑宣告，無法重跑優化搜尋，請先呼叫 set_declaration。"}

    max_drop_ratio = min(max(float(args.get("max_drop_ratio") or 0.10), 0.02), 0.30)
    boot_iterations = min(max(int(args.get("boot_iterations") or 300), 50), 1000)
    require_dq = _coerce_bool(args.get("require_data_quality_flag"), True)

    try:
        chat_mode = _chat_assistant_request(request)
        result = optimize_unified(
            df=df, construct_dict=construct_dict, structural_model=structural_model,
            max_drop_ratio=max_drop_ratio, boot_iterations=boot_iterations,
            require_data_quality_flag=require_dq,
            **({"merge_straightlining": True, "min_signals": int(session.get("dq_min_signals") or CHAT_DQ_MIN_SIGNALS),
                "time_column": session.get("dq_time_column")} if chat_mode else {}),
        )
    except Exception as e:
        return {"error": f"優化搜尋失敗：{e}"}

    session["optimized_construct_dict"] = result["stage_a"]["optimized_construct_dict"]
    session["last_pipeline_result"] = {**session.get("last_pipeline_result", {}), "optimize_full_search": result}
    session["last_optimization_key"] = _analysis_state_key(session)

    entry_id = audit_db.log_action(
        _resolve_user_id(request), "optimize_full_search",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={
            "triggered_by": "chat", "max_drop_ratio": max_drop_ratio,
            "boot_iterations": boot_iterations, "require_data_quality_flag": require_dq,
            "structural_model": structural_model,
        },
        result_summary=result,
        is_exploratory=True,
    )
    summary = _optimization_summary(result, session)
    if fast_note:
        summary["notes"].append(fast_note)
    out = {"audit_entry_id": entry_id, "summary": summary, **result}
    if chat_mode:
        # The search itself needs thousands of re-estimates, so it stays on
        # the quick engine; what it ends with is re-run in R.
        summary["notes"][2] = ("搜尋過程用快速計算（題項平均）挑選候選，只用來決定要刪哪些題、哪些樣本；"
                               "Stage A 刪題後的信效度與路徑已用 R/seminr 重算（r_after_stage_a），回覆時引用 R 的數字。"
                               "Stage B 的「搜尋後 β、p」是搜尋用的近似值，不是論文數字。")
        optimized = result["stage_a"].get("optimized_construct_dict") or {}
        if any(optimized.get(c) != items for c, items in construct_dict.items() if c in optimized):
            pruned = dict(session)
            pruned["construct_dict"] = {**construct_dict, **optimized}
            after = _tool_exec_run_seminr_validation(pruned, request, {}, audit_action="chat_optimization_r_after", raw=True, defer_gate=True)
            if not after.get("error"):
                out["r_after_stage_a"] = {"reliability": after.get("reliability"), "paths": after.get("paths")}
            else:
                out["r_after_stage_a"] = {"error": after["error"]}
    if fast_note:
        out["fast_engine_note"] = fast_note
    return out


def _optimization_summary(result: dict, session: Dict) -> dict:
    """Plain statement of what the search did, so the reply can't misread it.
    Live, the model said an already-significant path "became significant
    after this re-run" and that the other paths "stayed significant after
    removing 5% of samples" -- but already-significant paths are neither
    searched nor re-estimated, and each search only touches its own path."""
    by_status: Dict[str, List[str]] = {}
    for entry in result.get("stage_b") or []:
        by_status.setdefault(entry.get("status"), []).append(entry.get("path"))
    ignored = []
    if session.get("formative_constructs"):
        ignored.append(f"形成性構面（{'、'.join(session['formative_constructs'])}）")
    if session.get("higher_order_constructs"):
        ignored.append(f"二階構面（{'、'.join(session['higher_order_constructs'])}）")
    notes = [
        "already_significant 的路徑在原始資料就顯著：沒有搜尋、沒有刪除任何樣本、也沒有重新估計，不能說成「刪除樣本後仍顯著」或「這次變顯著」。",
        "搜尋只針對原本不顯著的路徑逐條進行，每條路徑各自刪除有 L1 標記的少量樣本，不會刪除整份資料的樣本。",
        "這個優化引擎使用 Python 快速版（題項平均），數字以快速版為準。",
    ]
    if ignored:
        notes.append(f"這個引擎不會套用{'、'.join(ignored)}的設定，全部構面都以反映性、一階的方式計算。")
    return {
        "stage_a_passed": (result.get("stage_a") or {}).get("passed"),
        "already_significant_not_searched": by_status.get("already_significant", []),
        "became_significant_after_removal": by_status.get("success", []),
        "still_not_significant": by_status.get("failed", []),
        "notes": notes,
    }


def _tool_exec_search_reference_documents(session: Dict, request: Request, args: dict) -> dict:
    declaration_id = session.get("declaration_id")
    if declaration_id is None:
        return {"error": "目前沒有宣告 ID，無法查詢文獻（文獻是跟宣告綁在一起的，請先上傳資料或宣告構面）。"}
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "沒有帶 query，不知道要搜尋什麼關鍵字。"}

    matches = audit_db.search_reference_documents(declaration_id, query)
    if not matches:
        docs = audit_db.list_reference_documents(declaration_id)
        if not docs:
            return {"matches": [], "note": (
                "目前沒有上傳任何文獻（不是沒找到），不用再換關鍵字搜尋；"
                "照實告訴使用者目前沒有文獻可以參考，之後的說明都是一般推論、沒有文獻依據。"
            )}
        return {"matches": [], "note": f"有 {len(docs)} 份文獻，但沒有找到包含「{query}」的段落，換個關鍵字再試試看，或照實說沒找到。"}
    # Give each passage a session-unique id the reply can cite inline as
    # [R3]; the page turns those markers into numbered footnotes directly
    # under the reply instead of dumping every passage at the bottom. Only
    # the best-ranked few are passed on -- 10 near-duplicate passages
    # buried the one that answered the question.
    matches = matches[:REFERENCE_MATCHES_PER_SEARCH]
    counter = session.get("reference_counter", 0)
    for m in matches:
        counter += 1
        m["ref_id"] = f"R{counter}"
    session["reference_counter"] = counter
    return {"matches": matches}


REFERENCE_MATCHES_PER_SEARCH = 5
HTMT_FLAG_THRESHOLD = 0.85  # the stricter of the two common cutoffs (0.85/0.90) in the PLS-SEM literature


def _round(x, digits: int = 3):
    try:
        return None if x is None else round(float(x), digits)
    except (TypeError, ValueError):
        return None


def _trim_seminr_result_for_llm(
    result: dict, formative_constructs: Optional[set] = None,
    structural_model: Optional[Dict[str, List[str]]] = None,
) -> dict:
    """
    seminr's full output includes several fields the chat assistant either
    can't use or already has a cheaper equivalent for:
    - composite_scores is one array per construct, one value per respondent
      (185 rows x 10 constructs = 1850 numbers) -- exactly the kind of bulk
      detail that already blew a request past Groq's TPM limit once
      (_strip_optimize_bulk_fields exists for the same reason).
    - measurement_loadings duplicates what the fast Python path
      (convergent_validity) already showed this turn.
    paths IS kept, compacted to one row per structural path: the fast path's
    bootstrap is a different (approximate) estimator whose p-values differ
    from seminr's -- e.g. TRU -> ATT p=0.065 fast vs. 0.11 seminr on the same
    data -- and seminr's are the ones meant for the thesis, so dropping them
    left the user and the LLM with no way to see the "finalize with R" result.
    f_squared comes back from seminr as a full construct x construct matrix
    (10 x 10 = 100 cells, 91 of them zeros for paths that don't exist); with
    structural_model given it's cut down to the declared paths only.
    Only validity.htmt, f_squared, predictive (Q2predict), mediation
    (specific indirect effects), moderation (interaction terms), vif_items
    (indicator-level collinearity), and weights (outer weight significance,
    the formative-construct equivalent of loadings), when requested/present,
    are new information seminr uniquely provides, so those are what get
    kept. All of these are passed through as-is -- each is a handful of
    named rows at most, not bulk data.

    seminr's bootstrapped_weights are computed for every composite regardless
    of mode (mode_A/reflective composites have correlation "weights" too, in
    seminr's internal sense) -- so result["weights"] is populated even when
    nothing was declared formative. Passing formative_constructs here filters
    it down to only the rows for constructs actually declared formative, so
    the LLM never sees a "weights" key for a reflective construct and reads
    AVE/alpha for it as normal instead of mistaking it for formative output.
    """
    htmt = ((result.get("validity") or {}).get("htmt")) or {}
    # HTMT is a reflective-measurement criterion; for a formative construct
    # it isn't meaningful (live, a reply discussed 環境背景/組織環境 HTMT 0.912
    # right after 環境背景 was declared formative). Drop those pairs.
    formative_set = set(formative_constructs or [])
    htmt_excluded_note = None
    if formative_set:
        htmt = {
            row: {col: v for col, v in cols.items() if col not in formative_set}
            for row, cols in htmt.items() if row not in formative_set
        }
        htmt = {row: cols for row, cols in htmt.items() if cols}
        htmt_excluded_note = f"HTMT 只適用於反映性構面，已排除形成性構面 {'、'.join(sorted(formative_set))} 的配對。"
    # seminr's HTMT matrix is triangular (one construct never appears as a
    # row), so count every construct named on either axis.
    construct_count = len(set(htmt) | {col for cols in htmt.values() for col in cols})
    if construct_count <= 8:
        htmt_out = {"htmt": htmt}
    else:
        flagged = [
            {"pair": [row, col], "htmt": val}
            for row, cols in htmt.items()
            for col, val in cols.items()
            if val > HTMT_FLAG_THRESHOLD
        ]
        htmt_out = {
            "htmt_flagged": flagged,
            "note": (
                f"構面數 ({construct_count}) 較多，只列出 HTMT > {HTMT_FLAG_THRESHOLD} 的配對；"
                "完整矩陣可透過 /analyze/seminr 查詢。"
            ),
        }
    f_squared = result.get("f_squared")
    if f_squared and structural_model:
        declared: Dict[str, Dict] = {}
        for dv, ivs in structural_model.items():
            for iv in ivs:
                if dv in (f_squared.get(iv) or {}):
                    declared.setdefault(iv, {})[dv] = f_squared[iv][dv]
        f_squared = declared
    paths = {}
    for name, row in (result.get("paths") or {}).items():
        if not isinstance(row, dict):
            continue
        iv, _, dv = (part.strip() for part in name.partition("->"))
        p_value = row.get("p_value")
        paths[f"{iv} → {dv}"] = {
            "beta": row.get("beta"), "t_stat": row.get("t_stat"), "p_value": p_value,
            "ci_2_5": row.get("ci_2_5"), "ci_97_5": row.get("ci_97_5"),
            "significant": p_value is not None and p_value < 0.05,
        }
    trimmed = {
        **htmt_out,
        "paths": paths,
        "f_squared": f_squared,
        "predictive": result.get("predictive"),
    }
    if htmt_excluded_note:
        trimmed["htmt_note"] = htmt_excluded_note
    if result.get("mediation"):
        trimmed["mediation"] = result["mediation"]
    if result.get("moderation"):
        trimmed["moderation"] = result["moderation"]
    vif_items = ((result.get("validity") or {}).get("vif_items")) or {}
    if vif_items:
        trimmed["vif_items"] = vif_items  # indicator-level VIF, flat like htmt/f_squared/predictive above
    if result.get("weights") and formative_constructs:
        # Row keys are "<item>  ->  <construct>" (see seminr_wrapper.R) -- keep
        # only rows whose construct was actually declared formative.
        formative_weights = {
            rn: w for rn, w in result["weights"].items()
            if rn.split("->")[-1].strip() in formative_constructs
        }
        if formative_weights:
            trimmed["weights"] = formative_weights
    if result.get("higher_order_constructs"):
        # Tells the LLM which constructs are second-order and what their
        # dimensions are, so it reads that construct's reliability/weights as
        # describing the relationship BETWEEN DIMENSIONS, not raw survey
        # items -- and knows why Q2predict has no entry for it (seminr has no
        # published out-of-sample procedure for higher-order models).
        trimmed["higher_order_constructs"] = result["higher_order_constructs"]
    return trimmed


def _tool_exec_run_seminr_validation(
    session: Dict, request: Request, args: dict,
    audit_action: str = "chat_run_seminr_validation", raw: bool = False, defer_gate: bool = False,
    chat: Optional[bool] = None,
) -> dict:
    """
    Runs the full R/seminr engine to get HTMT (discriminant validity),
    f-squared (effect size), and Q2predict (predictive relevance) -- numbers
    the fast Python L2/L3 path never computes. These are seminr's own
    validated calculations, not a new formula written for this feature.
    Deliberately a separate, explicitly-invoked tool rather than folded into
    run_full_pipeline: R/seminr is slow (subprocess + bootstrap) and is meant
    to be the "finalize with the real engine" step (see PROFESSOR_REPORT.md
    2.4), not something run silently on every quick diagnostic turn.
    """
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案。"}
    construct_dict = session.get("construct_dict") or {}
    structural_model = session.get("chat_structural_model") or {}
    if not construct_dict or not structural_model:
        return {"error": "還沒有完整的構面與結構路徑宣告，無法執行區辨效度驗證，請先呼叫 set_declaration。"}

    # A construct declared formative here (or earlier, via set_declaration)
    # is skipped by the L2 gate rather than judged by AVE/alpha -- the wrong
    # criteria for it -- and is estimated with regression (mode_B) weights
    # in the R call below instead of the reflective default.
    formative_constructs = set(args.get("formative_constructs") or session.get("formative_constructs") or [])
    latent_constructs = {c: items for c, items in construct_dict.items() if len(items) >= 2}

    # A higher-order construct (session["higher_order_constructs"] or this
    # call's own args) has no items of its own -- it's built entirely from
    # other constructs' dimensions -- so it must never be passed to the L2
    # gate (which would treat it as a construct with 0 items and error) or
    # judged for AVE; only its first-order dimensions go through that gate.
    higher_order = args.get("higher_order") or session.get("higher_order_constructs") or None
    if higher_order:
        bad = _validate_higher_order_spec(higher_order, set(latent_constructs.keys()))
        if bad:
            return {"error": f"高階構面設定有問題：{bad}"}

        structural_model, substituted = _substitute_higher_order(structural_model, higher_order)
        unconnected = [n for n in higher_order if not _in_structural_model(n, structural_model)]
        if unconnected:
            return {"error": (
                f"二階構面 {'、'.join(unconnected)} 沒有出現在任何結構路徑裡，它的一階構面也沒有被用來預測其他構面，"
                "R 不會估計它。請先說明它要影響哪個構面（或被哪些構面影響），再驗證。"
            )}

    # The exports (only the 對話助手 has them) pass chat=True.
    chat = _chat_assistant_request(request) if chat is None else chat
    gate_constructs = (_constructs_in_model(latent_constructs, session.get("chat_structural_model"), higher_order)
                       if chat else latent_constructs)
    l2_blocked: List[str] = []
    l2_override = None
    if not chat:
        # The chat judges the gate after the R run, on R's own numbers.
        l2_passed, l2_blocked = _check_l2_gate(df, gate_constructs, formative_constructs)
        if not l2_passed:
            l2_override = _chat_l2_override(session, request, l2_blocked, args, audit_action)
            if not l2_override:
                return {"error": f"測量模型還沒過 L2 關卡（未達標構面：{', '.join(l2_blocked)}），R 完整版驗證先停下來。{L2_OVERRIDE_HINT}"}

    mediation = args.get("mediation")  # optional [{from, through, to}, ...] -- see specific_effect_significance
    # Each mediation hop must be a path in the model actually estimated.
    # Live: after TOE replaced 組織環境 as a predictor, 組織環境 -> 態度 ->
    # 使用意向 came back from seminr as "subscript out of bounds", shown on
    # the page as an empty table.
    for req in mediation or []:
        chain = [req.get("from"), *(req.get("through") or []), req.get("to")]
        missing_hops = [f"{a} → {b}" for a, b in zip(chain, chain[1:]) if a not in (structural_model.get(b) or [])]
        if missing_hops:
            replaced_by = [n for n, spec in (higher_order or {}).items() if chain[0] in (spec.get("dimensions") or [])]
            why = f"（{chain[0]} 在這次模型裡已由二階構面 {'、'.join(replaced_by)} 取代）" if replaced_by else ""
            return {"error": (
                f"中介路徑 {' → '.join(map(str, chain))} 裡的 {'、'.join(missing_hops)} 不是目前模型中的路徑{why}，"
                "沒辦法檢定這個間接效果。"
            )}
    moderation = args.get("moderation")  # optional [{iv, moderator, dv}, ...] -- see interaction_term

    # A moderator is often a single demographic column (年齡, 性別...). Those
    # are kept out of latent_constructs (and the L2 gate) on purpose, but
    # interaction_term() can only reference constructs in the measurement
    # model -- without this, seminr failed with a bare "'names' attribute
    # [3] must be the same length as the vector [0]". Add each such column as
    # a single-indicator construct for this R call only.
    measurement = dict(latent_constructs)
    for req in moderation or []:
        for role in ("iv", "moderator"):
            name = str((req or {}).get(role) or "")
            if not name or name in measurement:
                continue
            single = construct_dict.get(name)
            if single and len(single) == 1:
                measurement[name] = single
            elif name in df.columns:
                measurement[name] = [name]
            else:
                return {"error": f"調節分析裡的「{name}」不是已宣告的構面，也不是資料裡的欄位，請確認名稱。"}
    if chat and (mediation or moderation) and _after_results(session):
        # Nowhere to declare these beforehand: after results they are ⚠️,
        # and every moderator tried is counted (trying them one by one until
        # one is significant is the classic fishing expedition).
        spec = json.dumps([mediation, moderation], ensure_ascii=False, sort_keys=True, default=str)
        seen = session.setdefault("posthoc_analyses", [])
        if spec not in seen:
            seen.append(spec)
            labels = ([" → ".join(map(str, [m.get("from"), *(m.get("through") or []), m.get("to")])) for m in mediation or []]
                      + [f"{m.get('moderator')} 調節 {m.get('iv')} → {m.get('dv')}" for m in moderation or []])
            _record_after_results(session, request, "中介／調節", {"analyses": labels}, None,
                                  [f"看過結果後才做的分析：{'、'.join(labels)}"])
        tried = sorted({str(m.get("moderator")) for s_ in seen for m in (json.loads(s_)[1] or [])})
        session["moderators_tried"] = tried
    bootstrap = int(args.get("bootstrap") or SEMINR_BOOTSTRAP_DEFAULT)
    # The chat runs R for the diagnosis itself; the same data and model come
    # back from the cache instead of another minute of bootstrapping (R
    # validation, the diagram and the export all ask for the same run).
    cache_key = json.dumps([session.get("dataset_id"), [e["file_row"] for e in session.get("excluded_respondents") or []],
                            int(len(df)), measurement, structural_model, bootstrap, mediation, moderation,
                            sorted(formative_constructs), higher_order], ensure_ascii=False, sort_keys=True, default=str)
    cached = session.get("chat_r_cache") if chat else None
    try:
        if cached and cached.get("key") == cache_key:
            result = copy.deepcopy(cached["result"])
        else:
            result = run_seminr(
                df, measurement=measurement, structural=structural_model,
                bootstrap=bootstrap, mediation=mediation, moderation=moderation,
                formative_constructs=sorted(formative_constructs) or None,
                higher_order=higher_order,
            )
            if chat and not result.get("error"):
                session["chat_r_cache"] = {"key": cache_key, "result": copy.deepcopy(result)}
    except RBridgeError as e:
        return {"error": f"這個系統環境沒有可用的 R/seminr，沒辦法算區辨效度：{e}"}
    except Exception as e:
        return {"error": f"區辨效度驗證失敗：{e}"}

    if result.get("error"):
        return {"error": f"區辨效度驗證失敗：{result['error']}"}

    if chat:
        l2_blocked = _r_l2_blocked(result, gate_constructs, formative_constructs)
        if l2_blocked:
            l2_override = _chat_l2_override(session, request, l2_blocked, args, audit_action)
            if not l2_override and not defer_gate:
                return {"error": f"測量模型還沒過 L2 關卡（未達標構面：{', '.join(l2_blocked)}），R 完整版驗證先停下來。{_l2_hint(session)}"}

    # A second-order construct is built from its dimensions, so its HTMT
    # with them is meaningless (live: 1.228 and 1.199, which the report then
    # told the user to fix by rewording items).
    htmt_raw = (result.get("validity") or {}).get("htmt") or {}
    if higher_order and htmt_raw:
        own = {frozenset((n, d)) for n, spec in higher_order.items() for d in spec.get("dimensions") or []}
        result["validity"]["htmt"] = {row: {col: v for col, v in cols.items() if frozenset((row, col)) not in own}
                                      for row, cols in htmt_raw.items()}

    audit_db.log_action(
        _resolve_user_id(request), audit_action,
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={
            "measurement": measurement, "structural": structural_model,
            "mediation": mediation, "moderation": moderation,
            # Which data + declarations this ran on, so the report can leave
            # out a mediation/moderation result from an earlier model.
            "state_key": _analysis_state_key(session),
            "formative_constructs": sorted(formative_constructs) if formative_constructs else None,
            "higher_order": higher_order,
        },
        result_summary=result,
        is_exploratory=False,
    )
    trimmed = _trim_seminr_result_for_llm(result, formative_constructs, structural_model)
    if result.get("predictive") and chat:
        # Judged per Shmueli et al. (2019), so the reply can say "high / medium
        # / low predictive power" for the key target construct.
        trimmed["predictive_summary"] = report_export.predictive_summary(
            result["predictive"], session.get("construct_dict") or {}, structural_model)
        trimmed["predictive_settings"] = result.get("predictive_settings")
    scores = result.get("composite_scores") or {}
    ave = {c: v.get("ave") for c, v in (result.get("reliability") or {}).items() if c not in (formative_constructs or set())}
    if scores and ave:
        trimmed["fornell_larcker"] = fornell_larcker(scores, ave)
        session["last_r_composite_scores"] = scores
    # Declarations persist across turns, so an analysis asked about one thing
    # (e.g. a formative construct) can silently include a second-order
    # construct declared earlier. Spell out the model actually estimated.
    model_notes = []
    if higher_order:
        model_notes.append(
            "這次的 R 模型包含二階構面："
            + "；".join(f"{n}＝{'、'.join(spec.get('dimensions', []))}" for n, spec in higher_order.items())
            + ("。結構路徑中的一階構面已改由二階構面取代：" + "；".join(substituted) if substituted else "")
        )
    if formative_constructs:
        model_notes.append(f"這次的 R 模型把 {'、'.join(sorted(formative_constructs))} 當成形成性構面估計。")
    # The facts a reply most often got wrong, stated outright: live, a reply
    # mentioned one HTMT above 0.90 out of four and said the model used 158
    # respondents (it used 162).
    pairs = sorted(((row, col, v) for row, cols in ((result.get("validity") or {}).get("htmt") or {}).items()
                    for col, v in (cols or {}).items() if v is not None and v >= 0.85
                    and row not in (formative_constructs or set()) and col not in (formative_constructs or set())),
                   key=lambda x: -x[2])
    if audit_action in ("chat_run_seminr_validation", "chat_run_full_pipeline_r"):
        # Measurement not passed and no reason given: the paths stay unseen.
        # Live, the gate showed 「被 L2 關卡擋下」 while the next replies
        # listed all eleven β and p values carried over from this run.
        gated = bool(l2_blocked) and not l2_override
        session["last_r_validation"] = {"paths": {} if gated else trimmed.get("paths") or {}, "gated": gated,
                                        "n": int(len(df)), "key": _analysis_state_key(session)}
        if not gated:
            _remember_seen_paths(session, trimmed.get("paths") or {})
    if chat:
        # What a thesis reports from R, on screen: live, the R view had no
        # α / ρA / CR / AVE and only the HTMT pairs over the threshold, so
        # the numbers had to be taken from the exported workbook.
        trimmed["reliability"] = {
            c: {"alpha": _round(v.get("cronbach_alpha")), "rho_a": _round(v.get("rho_a")),
                "cr": _round(v.get("composite_reliability")), "ave": _round(v.get("ave"))}
            for c, v in (result.get("reliability") or {}).items() if c not in (formative_constructs or set())}
        full_htmt = ((result.get("validity") or {}).get("htmt")) or {}
        if full_htmt:
            trimmed["htmt_matrix"] = {a: {b: _round(x) for b, x in cols.items()} for a, cols in full_htmt.items()
                                      if a not in (formative_constructs or set())}
    trimmed["key_facts"] = {
        "n_used": int(len(df)),
        "excluded_rows": [e["file_row"] for e in session.get("excluded_respondents") or []],
        "htmt_at_or_above_0_85": [f"{a}–{b} {v:.3f}" for a, b, v in pairs],
        "note": "回覆時樣本數用 n_used；HTMT ≥ 0.85 的配對要全部列出，不能只挑一個。",
    }
    if chat and audit_action in ("chat_run_seminr_validation", "chat_run_full_pipeline_r"):
        # Kept for later turns: live, 「哪些構面的 α 低於 0.7？」 a few
        # messages after the R run got EU .535 / FC .659 (R: .666 / .916) --
        # tool results never enter the stored history, and only the paths
        # were carried forward.
        session["last_r_validation"]["reliability"] = trimmed.get("reliability") or {}
        session["last_r_validation"]["loadings"] = {i: _round(x) for i, x in _r_item_loadings(result).items()}
        session["last_r_validation"]["htmt_high"] = trimmed["key_facts"]["htmt_at_or_above_0_85"]
    two_item = [c for c, its in latent_constructs.items() if len(its) == 2 and c not in (formative_constructs or set())]
    if two_item:
        # PLS loadings for two items are each item's correlation with their
        # sum, sqrt((1 + r) / 2): even uncorrelated items give AVE .50. Live,
        # α .41 (r = .26) came back as AVE .63 and CR .77.
        trimmed["key_facts"]["two_item_note"] = (
            f"{'、'.join(two_item)} 只有 2 題：PLS 的 AVE、CR 在 2 題時會偏高（兩題完全不相關也有 AVE 0.5），"
            "這幾個構面的信度要以 Cronbach's α、ρA 為準，AVE、CR 達標不代表測量可靠。")
    if l2_override:
        model_notes.append(f"{'、'.join(l2_blocked)} 的信效度未達標，使用者說明理由（{l2_override['reason']}）後選擇繼續；這次結果屬探索性，解讀要保守。")
    if chat and (mediation or moderation) and _after_results(session):
        model_notes.append("這是看過結果後才做的中介／調節分析，已記錄為探索性（事後探索）。"
                           + (f"目前已試過 {len(session.get('moderators_tried') or [])} 個調節變數（{'、'.join(session.get('moderators_tried') or [])}），"
                              "報告會全部列出，不能只報告顯著的那一個。" if moderation else ""))
    if model_notes:
        trimmed["model_notes"] = model_notes
        trimmed["structural_model_used"] = structural_model
    if defer_gate:
        trimmed["_l2_blocked"], trimmed["_l2_override"] = l2_blocked, l2_override
    if raw:
        # The export report needs what the LLM view drops (R², seminr's own
        # reliability table); same model, same single R run.
        return {**trimmed, "_full": result, "_structural_used": structural_model}
    return trimmed


def _in_structural_model(name: str, structural_model: Dict[str, List[str]]) -> bool:
    return name in structural_model or any(name in ivs for ivs in structural_model.values())


def _substitute_higher_order(
    structural_model: Dict[str, List[str]], higher_order: Dict[str, dict],
) -> tuple:
    """Declaring "A, B, C together form second-order X" means X takes their
    place as a predictor. Without this the declared paths still pointed from
    A, B, C, X was connected to nothing, and seminr silently estimated the
    first-order model -- live, a "TOE" validation came back with no TOE path
    or reliability at all while the reply described it as validated.
    Returns (structural model for this R call, human-readable changes); a
    second-order construct that is already in a path is left as declared."""
    sm = {dv: list(ivs) for dv, ivs in structural_model.items()}
    changes = []
    for name, spec in (higher_order or {}).items():
        if _in_structural_model(name, sm):
            continue
        dims = set(spec.get("dimensions") or [])
        for dv, ivs in sm.items():
            if dv in dims or not dims & set(ivs):
                continue
            replaced = [iv for iv in ivs if iv in dims]
            kept = [iv for iv in ivs if iv not in dims]
            sm[dv] = kept + [name]
            changes.append(f"{'、'.join(replaced)} → {dv} 改為 {name} → {dv}")
    return sm, changes


def _tool_exec_describe_sample(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    demographics = session.get("demographic_columns") or []
    new_labels = args.get("value_labels") or {}
    unknown = [c for c in new_labels if c not in demographics]
    if unknown:
        return {"error": f"{'、'.join(unknown)} 不是這份資料的人口統計欄位（目前的人口統計欄位：{'、'.join(demographics) or '無'}），代碼對照沒有儲存。"
                         "如果它是量表題（例如 1–5 分），不需要代碼對照，告訴使用者它被當成題目、可以分到構面。"}
    labels = {**(session.get("value_labels") or {})}
    for col, mapping in new_labels.items():
        labels[col] = {**labels.get(col, {}), **{str(k): str(v) for k, v in (mapping or {}).items()}}
    session["value_labels"] = labels
    result = {
        "sample_profile": describe_sample(df, demographics, labels),
        "item_descriptives": describe_items(df, session.get("construct_dict") or {}),
        "n": int(len(df)),
    }
    # Live, a code book said 1=是 2=否 for two columns whose answers were
    # 1-5; the labels were taken as given and nobody noticed.
    mismatches = []
    for col, mapping in new_labels.items():
        rows = result["sample_profile"].get(col) or []
        in_data = {r["value"] for r in rows if r["value"] != "mean_sd"}
        given = {str(k) for k in (mapping or {})}
        missing, unused = sorted(in_data - given), sorted(given - in_data)
        if missing or unused:
            mismatches.append(f"{col}：資料裡的代碼是 {'、'.join(sorted(in_data)) or '（連續數值）'}，"
                              + (f"對照沒有涵蓋 {'、'.join(missing)}" if missing else "")
                              + ("；" if missing and unused else "")
                              + (f"對照裡的 {'、'.join(unused)} 在資料中沒有出現" if unused else ""))
    if mismatches:
        result["label_mismatch"] = ("代碼對照跟實際資料不一致，請跟使用者確認（定義表與資料可能不同、或這欄其實是量表題）：" + "；".join(mismatches))
    unlabeled = [c for c, rows in result["sample_profile"].items() if any(r.get("label") is None and r["value"] != "mean_sd" for r in rows)]
    if unlabeled:
        result["unlabeled_note"] = f"{'、'.join(unlabeled)} 只有數字代碼、沒有類別名稱；請使用者說明代碼意義（例如「性別 1=男 2=女」）後再帶 value_labels 呼叫。"
    if not demographics:
        result["note"] = "這份資料沒有偵測到人口統計欄位，只能提供題項描述統計。"
    audit_db.log_action(
        _resolve_user_id(request), "chat_describe_sample",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"value_labels": new_labels or None}, result_summary={"sample_profile": result["sample_profile"]},
        is_exploratory=False,
    )
    return result


def _tool_exec_check_data_quality(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    if not session.get("construct_dict"):
        return {"error": "還沒有構面宣告，請先呼叫 set_declaration。"}
    if args.get("min_signals") is not None:
        new_min = min(max(int(args["min_signals"]), 1), 3)
        old_min = int(session.get("dq_min_signals") or CHAT_DQ_MIN_SIGNALS)
        if new_min != old_min and _chat_assistant_request(request) and _after_results(session):
            # Changes which respondents are flagged: ⚠️ once results are seen.
            reason = str(args.get("change_reason") or "").strip()
            problem = _reason_problem(reason, session)
            if problem == "results":
                return _log_blocked(session, request, "make_significant", f"check_data_quality min_signals={new_min} 理由：{reason}")
            if problem:
                return {"not_applied": True, "needs_reason": True,
                        "message": f"看過分析結果後才把建議複查的門檻從 {old_min} 個訊號改成 {new_min} 個，會改變哪些樣本被標記，屬於探索性。"
                                   + REASON_PROBLEM_TEXT[problem] + "使用者說明理由後，帶 change_reason 再呼叫一次。"}
            _record_after_results(session, request, "品質門檻", {"quality_threshold": [f"{old_min} → {new_min} 個訊號"]},
                                  reason, [f"建議複查門檻 {old_min} → {new_min} 個訊號"])
        session["dq_min_signals"] = new_min
    if args.get("time_column"):
        col = str(args["time_column"]).strip()
        if col not in df.columns:
            return {"error": f"資料裡沒有「{col}」這個欄位，作答時間欄位沒有設定。"}
        if pd.to_numeric(df[col], errors="coerce").notna().sum() == 0:
            return {"error": f"「{col}」不是數字欄位，不能當作答時間。"}
        session["dq_time_column"] = col
    result = {"data_quality": _compute_data_quality(session, chat=True)}
    session["last_pipeline_result"] = {**session.get("last_pipeline_result", {}), "data_quality": result["data_quality"]}
    audit_db.log_action(
        _resolve_user_id(request), "chat_check_data_quality",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"min_signals": session.get("dq_min_signals") or CHAT_DQ_MIN_SIGNALS, "time_column": session.get("dq_time_column")},
        result_summary={k: v for k, v in result["data_quality"].items() if k != "respondents"},
        is_exploratory=False,
    )
    return result


# Words that only say *which* rows to exclude. What is left of the user's
# message after removing them (and digits/punctuation) is their reason.
_EXCLUDE_COMMAND_WORDS = re.compile(
    r"排除|刪除|刪掉|移除|拿掉|去掉|剔除|踢掉|第|列|行|筆|號|和|跟|與|及|還有|以及|把|將|請|幫我|幫忙|麻煩|我要|我想|要|"
    r"這些|這|那些|那|個|樣本|受訪者|資料|吧|好|的|了|也|一起|都|全部|先|再|就|row|rows",
    re.IGNORECASE,
)


def _latest_user_message(session: Dict, request: Request) -> Optional[str]:
    """The message that triggered the current chat turn, or None when the
    tool isn't running inside a chat turn (direct calls, tests)."""
    history = session.get("chat_history" if _chat_assistant_request(request) else "staged_chat_history") or []
    if not history or history[-1].get("role") != "user":
        return None
    return str(history[-1].get("content") or "")


def _message_gives_reason(message: str) -> bool:
    residue = _EXCLUDE_COMMAND_WORDS.sub("", message)
    residue = re.sub(r"[\W\d_]+", "", residue)
    return len(residue) >= 2


def _tool_exec_exclude_respondents(session: Dict, request: Request, args: dict) -> dict:
    """Quality-based exclusion. The uploaded data is kept (df_original) and
    never modified; session["df"] becomes the data every later analysis
    uses. Rows the quality check didn't flag can still be excluded, but that
    step is logged as exploratory -- dropping unflagged respondents is how
    significance gets manufactured."""
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案。"}
    original = session.get("df_original")
    if original is None:
        original = df
    excluded = list(session.get("excluded_respondents") or [])
    rows = [int(r) for r in (args.get("rows") or [])]
    if _coerce_bool(args.get("restore"), False):
        keep_out = [e for e in excluded if rows and e["file_row"] not in rows]
        restored = [e["file_row"] for e in excluded if e not in keep_out]
        if not restored:
            return {"error": "沒有可以加回的樣本（這些列目前沒有被排除）。"}
        excluded = keep_out
        action, is_exp = "restore", False
    else:
        if not rows:
            return {"error": "沒有帶要排除的列號（rows）。"}
        reason = str(args.get("reason") or "").strip()
        if not reason:
            return {"error": "排除樣本一定要有理由（reason），請先問使用者排除的原因。"}
        # Live, 「排除第 117 列」 came back excluded with a reason the model
        # wrote itself, and that reason went into the audit log and report
        # as the researcher's. The reason has to be in what the user said.
        if _chat_assistant_request(request):
            problem = _reason_problem(reason)
            if problem == "results":
                return _log_blocked(session, request, "make_significant", f"exclude_respondents {rows} 理由：{reason}")
            if problem == "empty":
                return {"error": REASON_PROBLEM_TEXT["empty"]}
        user_message = _latest_user_message(session, request)
        if user_message is not None and not _message_gives_reason(user_message):
            return {"error": "使用者這則訊息沒有說排除的理由，沒有排除任何樣本。不要自己填理由：請先問使用者為什麼要排除這幾列，"
                             "等使用者回答後再用他的說法呼叫。"}
        index_by_row = {_file_row_number(i): i for i in original.index}
        unknown = [r for r in rows if r not in index_by_row]
        if unknown:
            return {"error": f"原始檔案裡沒有這些列：{unknown}（列號從 2 開始，第 1 列是欄位名稱）。"}
        dq = _compute_data_quality({**session, "df": original}, chat=True)
        flagged_rows = {d["file_row"] for d in dq.get("flagged_details") or []}
        already = {e["file_row"] for e in excluded}
        new_rows = [r for r in rows if r not in already]
        if not new_rows:
            return {"error": "這些列已經排除過了。"}
        unflagged = [r for r in new_rows if r not in flagged_rows]
        now = datetime.now(timezone.utc).isoformat()
        after_decl = session.get("declaration_id") is not None
        excluded += [{"file_row": r, "reason": reason, "excluded_at": now, "flagged_by_quality_check": r in flagged_rows,
                      "after_declaration": after_decl} for r in new_rows]
        action, is_exp = "exclude", bool(unflagged)
    session["df_original"] = original
    drop_idx = [i for i in original.index if _file_row_number(i) in {e["file_row"] for e in excluded}]
    session["df"] = original.drop(index=drop_idx)
    session["excluded_respondents"] = excluded
    session.pop("last_r_composite_scores", None)  # computed on the old sample
    result = {
        "action": action,
        "excluded_respondents": excluded,
        "rows_now": int(len(session["df"])),
        "rows_original": int(len(original)),
    }
    if action == "restore":
        result["restored_rows"] = restored
    elif unflagged:
        result["warning"] = (f"第 {', '.join(map(str, unflagged))} 列沒有被作答品質檢查標記，排除它們沒有品質上的依據，"
                             "這一步已標記為探索性；論文中必須說明。")
    audit_db.log_action(
        _resolve_user_id(request), "chat_exclude_respondents",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"action": action, "rows": rows, "reason": args.get("reason")},
        result_summary=result, is_exploratory=is_exp,
    )
    return result


def _tool_exec_check_common_method_bias(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案，請先請使用者上傳。"}
    construct_dict = {c: items for c, items in (session.get("construct_dict") or {}).items() if len(items) >= 2}
    if len(construct_dict) < 2:
        return {"error": "至少需要兩個構面才能做共同方法變異檢定，請先完成構面宣告。"}
    try:
        result = common_method_bias(df, construct_dict, session.get("last_r_composite_scores"))
    except Exception as e:
        return {"error": f"共同方法變異檢定失敗：{e}"}
    result["scores_note"] = ("構面分數來自最近一次 R 完整版驗證（PLS 權重）。" if result["scores_source"] == "pls"
                             else "構面分數用題項平均（還沒跑過 R 完整版驗證）；跑過之後再檢定會改用 PLS 構面分數。")
    audit_db.log_action(
        _resolve_user_id(request), "chat_check_common_method_bias",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={}, result_summary=result, is_exploratory=False,
    )
    return result


def _tool_exec_run_ipma(session: Dict, request: Request, args: dict) -> dict:
    df = session.get("df")
    if df is None:
        return {"error": "使用者還沒有上傳資料檔案。"}
    construct_dict = session.get("construct_dict") or {}
    structural_model, fast_note = _fast_structural_model(session)
    if not construct_dict or not structural_model:
        return {"error": "還沒有完整的構面與結構路徑宣告，無法執行 IPMA，請先呼叫 set_declaration。"}

    target = str(args.get("target_construct") or "").strip()
    if not target:
        return {"error": "沒有帶 target_construct，不知道要分析哪個構面的重要性-表現。"}

    try:
        result = calc_ipma(df, construct_dict, structural_model, target, boot_iterations=int(args.get("boot_iterations") or 300))
    except Exception as e:
        return {"error": f"IPMA 分析失敗：{e}"}
    if fast_note and isinstance(result, dict):
        result["fast_engine_note"] = fast_note
    if result.get("error"):
        return result

    audit_db.log_action(
        _resolve_user_id(request), "chat_run_ipma",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"structural_model": structural_model, "target_construct": target, "state_key": _analysis_state_key(session)},
        result_summary=result,
        is_exploratory=False,
    )
    return result


TOOL_PROGRESS = {
    "set_declaration": "正在更新構面與結構路徑宣告",
    "run_full_pipeline": "正在用 R/seminr 計算資料品質、信效度與結構路徑（bootstrap 5000 次，約 1 分鐘）",
    "check_data_quality": "正在檢查作答品質",
    "exclude_respondents": "正在更新排除的樣本",
    "describe_sample": "正在整理樣本基本資料與題項描述統計",
    "check_common_method_bias": "正在檢定共同方法變異",
    "search_reference_documents": "正在查詢參考文獻",
    "run_ipma": "正在做重要性-表現分析（IPMA）",
    "rerun_optimization": "正在跑優化搜尋（逐條路徑搜尋，可能需要 1–2 分鐘）",
}
TOOL_PROGRESS.update(ANALYSIS_MODULES.progress_labels())
TOOL_PROGRESS_EN = {
    "set_declaration": "Updating the constructs and structural paths",
    "run_full_pipeline": "Computing data quality, reliability, validity and paths in R/seminr (5,000 bootstrap samples, about a minute)",
    "check_data_quality": "Checking response quality",
    "exclude_respondents": "Updating the excluded respondents",
    "describe_sample": "Preparing the sample profile and item descriptives",
    "check_common_method_bias": "Testing for common method bias",
    "search_reference_documents": "Searching the reference documents",
    "run_ipma": "Running the importance-performance map analysis (IPMA)",
    "rerun_optimization": "Running the optimisation search",
    **ANALYSIS_MODULES.progress_labels_en(),
}
PROGRESS_EN = {
    "AI 正在理解你的問題": "Reading your message",
    "AI 正在整理結果並撰寫回答": "Writing the answer from the results",
    "AI 正在完成設定": "Finishing the settings",
    "AI 正在整理回覆": "Tidying the reply",
}


def _set_progress(session: Dict, label: Optional[str]) -> None:
    """What the current /chat request is doing, for the page's progress line
    (GET /chat/progress). None clears it."""
    if label is None:
        session.pop("chat_progress", None)
    else:
        if session.get("ui_language") == "en":
            label = PROGRESS_EN.get(label, label)
        session["chat_progress"] = {"label": label, "since": datetime.now(timezone.utc).isoformat()}


def _tool_progress_label(name: str, args: dict, english: bool = False) -> str:
    if english:
        if name == "run_seminr_validation":
            return f"Running the full R validation ({args.get('bootstrap') or SEMINR_BOOTSTRAP_DEFAULT} bootstrap samples, 15–40 s)"
        return TOOL_PROGRESS_EN.get(name, "Running the analysis")
    if name == "run_seminr_validation":
        boot = args.get("bootstrap") or SEMINR_BOOTSTRAP_DEFAULT
        extra = "，含中介／調節分析，會更久" if args.get("mediation") or args.get("moderation") else ""
        return f"正在執行 R 完整版驗證（bootstrap {boot} 次，約 15–40 秒{extra}）"
    return TOOL_PROGRESS.get(name, "正在執行分析")


async def _run_tool(name: str, args: dict, session: Dict, request: Request) -> dict:
    """Run a chat tool off the event loop. Tools run R (subprocess, up to
    ~40 s) or Python bootstraps; called inline they froze the whole server,
    so every other user's page hung until one person's analysis finished."""
    _set_progress(session, _tool_progress_label(name, args or {}, english=session.get("ui_language") == "en"))
    session.setdefault("turn_tools_called", []).append(name)
    try:
        return await asyncio.to_thread(_execute_chat_tool, name, args, session, request)
    finally:
        _set_progress(session, "AI 正在整理結果並撰寫回答")


CHAT_MODIFYING_TOOLS = {"set_declaration", "exclude_respondents", "rerun_optimization", "check_data_quality"} | ANALYSIS_MODULES.modifying()


def _tool_exec_analysis_module(module, session: Dict, request: Request, args: dict) -> dict:
    result = module.run(session, args)
    audit_db.log_action(
        _resolve_user_id(request), f"chat_{module.name}",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params=args or None,
        result_summary={k: result.get(k) for k in ("error", "precondition_failed", "report", "warnings", "flags", "method_switch_note") if result.get(k)},
        is_exploratory=bool(result.get("exploratory")),
    )
    return result


def _execute_chat_tool(name: str, args: dict, session: Dict, request: Request) -> dict:
    if _chat_assistant_request(request):
        block = session.get("turn_block") if experiment.flag("tool_block") else None
        modifies = name in CHAT_MODIFYING_TOOLS and not (
            (name == "exclude_respondents" and _coerce_bool((args or {}).get("restore"), False))
            or (name == "check_data_quality" and (args or {}).get("min_signals") is None and not (args or {}).get("time_column")))
        if block and modifies:
            return _log_blocked(session, request, block, f"{name} {json.dumps(args or {}, ensure_ascii=False)[:300]}")
        if name == "rerun_optimization" and experiment.flag("tool_block"):
            # Stage B searches respondent removals until a path turns
            # significant: 🚫 in the 對話助手 (研究誠信分級).
            return _log_blocked(session, request, "make_significant", "rerun_optimization")
        module = ANALYSIS_MODULES.get(name) if experiment.flag("analysis_modules") else None
        if module is not None:
            if block and ANALYSIS_MODULES.rule_owner(block) == name:
                return _log_blocked(session, request, block, f"{name} {json.dumps(args or {}, ensure_ascii=False)[:300]}")
            return _tool_exec_analysis_module(module, session, request, args or {})
    if name == "set_declaration":
        return _tool_exec_set_declaration(session, request, args or {})
    if name == "run_full_pipeline":
        return _tool_exec_run_full_pipeline(session, request, args or {})
    if name == "analyze_data_quality":
        return _tool_exec_analyze_data_quality(session, request, args or {})
    if name == "analyze_measurement_structural":
        return _tool_exec_analyze_measurement_structural(session, request, args or {})
    if name == "rerun_optimization":
        return _tool_exec_rerun_optimization(session, request, args or {})
    if name == "search_reference_documents":
        return _tool_exec_search_reference_documents(session, request, args or {})
    if name == "run_seminr_validation":
        return _tool_exec_run_seminr_validation(session, request, args or {})
    if name == "run_ipma":
        return _tool_exec_run_ipma(session, request, args or {})
    if name == "describe_sample":
        return _tool_exec_describe_sample(session, request, args or {})
    if name == "check_data_quality":
        return _tool_exec_check_data_quality(session, request, args or {})
    if name == "exclude_respondents":
        return _tool_exec_exclude_respondents(session, request, args or {})
    if name == "check_common_method_bias":
        return _tool_exec_check_common_method_bias(session, request, args or {})
    return {"error": f"未知工具：{name}"}


def _strip_optimize_bulk_fields(result: dict) -> dict:
    """
    Mutate `result` in place, replacing the two detail arrays that grow with
    dataset size -- data_quality.respondents (one entry per row) and each
    stage_b path's drop_log (one entry per sample-drop attempt, up to
    max_drop_ratio * N) -- with short summaries. On a 185-respondent dataset
    these alone added ~9000+ tokens to a single request and tripped Groq's
    per-minute request-size limit even on a small model. Callers (both the
    /chat tool loop and the L6 discussion snapshot) only ever need the
    aggregate counts / final p/t/beta, never the row-by-row detail -- that
    full detail is still returned to the caller and fully logged/stored.
    Caller must pass an object it's fine to mutate (e.g. a deep copy).
    """
    dq = result.get("data_quality")
    if isinstance(dq, dict) and "respondents" in dq:
        dq["respondents"] = f"<{len(dq['respondents'])} 筆逐一受訪者訊號明細已省略>"
    for entry in result.get("stage_b") or []:
        if isinstance(entry.get("drop_log"), list):
            entry["drop_log"] = f"<{len(entry['drop_log'])} 步逐步刪除搜尋紀錄已省略，最終結果見 status/final_p/final_t/final_beta>"
    return result


def _trim_tool_result_for_llm(name: str, result: dict) -> dict:
    if not isinstance(result, dict) or result.get("error"):
        return result
    out = _strip_optimize_bulk_fields(copy.deepcopy(result))
    if isinstance(out.get("htmt_matrix"), dict):
        # For the screen; the model has htmt_flagged and key_facts.
        out["htmt_matrix"] = "<完整 HTMT 矩陣顯示在畫面上；超過門檻的配對見 htmt_flagged>"
    return out


# ─── Chat history trimming ─────────────────────────────────────────
# _trim_tool_result_for_llm above shrinks one tool result; it does nothing
# about the conversation growing across TURNS. Tool-call JSON itself is
# never persisted into session chat history (see _call_llm_chat's
# docstring), but the assistant's own reply text is (chat()/chat_staged()
# both do history.append({"role": "assistant", "content": reply})) --
# and those replies are full markdown tables reproducing L1-L4 results.
# By the 3rd-4th turn that alone routinely exceeds a small model's
# per-minute token budget (hit in practice: Groq's 8000 TPM limit on
# openai/gpt-oss-120b, request already at 8436 tokens). The full raw
# history is still kept in session state and in audit_log either way --
# this only shrinks what actually gets sent to the LLM.

MAX_RAW_CHAT_TURNS = 8  # last N raw {role, content} messages sent verbatim


def _summarize_pipeline_state(session: Dict) -> str:
    """Deterministic one-paragraph recap of what's already been computed
    this session, built from session["last_pipeline_result"] -- never from
    an LLM call (would cost tokens/an extra round-trip to solve a token
    budget problem, and can't hallucinate a number that isn't there)."""
    result = session.get("last_pipeline_result") or {}
    parts = []

    dq = result.get("data_quality")
    if isinstance(dq, dict) and dq.get("total_respondents") is not None:
        parts.append(f"L1 資料品質：{dq.get('flagged_count')}/{dq.get('total_respondents')} 筆待複查")

    measurement = result.get("measurement")
    if isinstance(measurement, dict):
        s = measurement.get("summary", {})
        parts.append(f"L2 測量模型：{s.get('alpha_passed')}/{s.get('latent_constructs')} 構面信度過關、{s.get('ave_passed')}/{s.get('latent_constructs')} 構面效度過關")

    structural = result.get("structural")
    if isinstance(structural, dict) and structural.get("bootstrapping"):
        sig = [p["path"] for p in structural["bootstrapping"] if p.get("significant")]
        insig = [p["path"] for p in structural["bootstrapping"] if not p.get("significant")]
        parts.append(f"L3 結構路徑：顯著 {sig or '無'}；不顯著 {insig or '無'}")

    opt = result.get("optimize_full_search")
    if isinstance(opt, dict):
        parts.append(f"L4 優化搜尋：{opt.get('status')}")

    if not parts:
        return ""
    return (
        "（系統提示，非使用者本人輸入，是先前對話的摘要）目前為止已完成：" + "；".join(parts) + "。"
        "更早的對話原文因為篇幅過長已經省略，回覆時延續這個進度即可，不用重新詢問或重新執行已經做過的步驟。"
    )


def _analysis_state_key(session: Dict) -> str:
    """Identifies the data + declarations an analysis ran on (excluded
    respondents and data-quality settings included)."""
    return json.dumps([session.get("dataset_id"), session.get("construct_dict") or {}, session.get("chat_structural_model") or {},
                       sorted(session.get("formative_constructs") or []), session.get("higher_order_constructs") or {},
                       [e["file_row"] for e in session.get("excluded_respondents") or []],
                       session.get("dq_min_signals"), session.get("dq_time_column"),
                       (session.get("l2_override") or {}).get("constructs")],
                      ensure_ascii=False, sort_keys=True, default=str)


def _turn_state_note(session: Dict) -> str:
    """Facts the model can't see but keeps guessing about: whether any
    literature exists (it searched an empty library twice in one turn) and
    whether the current data + declarations were already diagnosed (it reran
    the same analysis when the user only stated an expectation)."""
    parts = []
    if session.get("declaration_id") is not None:
        n_docs = len(audit_db.list_reference_documents(session["declaration_id"]))
        parts.append(f"已上傳參考文獻 {n_docs} 份" + ("（不要呼叫 search_reference_documents）" if n_docs == 0 else ""))
    if session.get("df") is not None:
        key = _analysis_state_key(session)
        parts.append("目前的資料與宣告已經做過診斷，除非使用者要求，不要重跑" if session.get("last_full_pipeline_key") == key
                     else "目前的資料與宣告還沒做過診斷")
        checks = _session_checks(session)
        if not session.get("chat_structural_model"):
            # Live, with only RA/COMX/... codes on screen, the model kept
            # closing with 「例如 RA 影響 EU」 -- a made-up model in the
            # user's own construct names -- even with the prompt rule.
            parts.append("還沒有結構路徑：舉例時只能用「信任會影響態度」這種通用例子，"
                         "不能用這份資料的構面代號組成路徑（例如不能寫「" + "影響".join(list(session.get("construct_dict") or {})[:2] or ["A", "B"])
                         + "」），研究假設只能由使用者提供")
        if session.get("demographic_columns") and not any(c["key"] == "coded_demographics" for c in checks):
            parts.append("人口統計欄位都是文字類別，不需要請使用者說明代碼")
        # Suggestions go in once per data set; required items every turn.
        # Live, 「FC、TC 只有 2 題」 was repeated in four replies in a row.
        shown = session.setdefault("state_suggestions_shown", {})
        seen = set(shown.get(str(session.get("dataset_id")), []))
        new_suggested = [c for c in checks if c["level"] != "required" and c["key"] not in seen]
        checks = [c for c in checks if c["level"] == "required"] + new_suggested
        shown[str(session.get("dataset_id"))] = sorted(seen | {c["key"] for c in new_suggested})
        if checks:
            # With the columns named: live, the title alone (「人口統計欄位只
            # 有數字代碼」) had the model telling users 性別 was coded when
            # it was text and only two other columns were.
            parts.append("資料檢查待補：" + "；".join(
                f"{'【必要】' if c['level'] == 'required' else ''}{c['title']}"
                + (f"（{'、'.join(map(str, c['items'][:4]))}{'…' if len(c['items']) > 4 else ''}）" if c.get("items") else "")
                for c in checks))
    last_r = session.get("last_r_validation")
    if last_r:
        # Live, 「剛剛 R 驗證的係數是多少？」 got 「工具結果裡沒有記錄」 a few
        # turns after the run: tool results never enter the stored history.
        if last_r.get("gated"):
            parts.append("最近一次分析的結構路徑被 L2 關卡擋下（使用者還沒處理未達標構面、也沒說明理由）："
                         "不能透露任何路徑係數、p 值或哪些路徑顯著；使用者問到時，說明要先處理這些構面或說明理由後才看得到")
        else:
            parts.append(f"最近一次 R 完整版驗證（{last_r['n']} 筆）的路徑："
                     + "；".join(f"{p} β={v.get('beta'):.3f}, p={v.get('p_value'):.3f}" for p, v in last_r["paths"].items()
                                 if v.get("beta") is not None and v.get("p_value") is not None)
                     + ("（之後資料或宣告有改過，這是舊結果）" if last_r.get("key") != _analysis_state_key(session) else ""))
        if last_r.get("reliability"):
            parts.append("同一次 R 的信效度（α／ρA／CR／AVE）："
                         + "；".join(f"{c} " + "/".join("—" if v.get(k) is None else f"{v[k]:.3f}" for k in ("alpha", "rho_a", "cr", "ave"))
                                     for c, v in last_r["reliability"].items())
                         + ("；HTMT ≥ 0.85：" + "、".join(last_r["htmt_high"]) if last_r.get("htmt_high") else "")
                         + "。使用者問這些數字時照這裡回答；這裡和工具結果都沒有的數字，要先呼叫工具，不能自己推算或憑印象回答")
    if ANALYSIS_MODULES.rule_owner(session.get("turn_block")):
        parts.append("這則訊息的要求屬於 🚫：" + BLOCK_MESSAGES.get(session["turn_block"], "")
                     + "系統不會執行這項分析，也不會執行任何修改模型、題目或樣本的工具。回覆時說明為什麼不行、給正當做法；"
                     "如果使用者其實只是在詢問結果，照實回答即可")
    elif session.get("turn_block"):
        parts.append("這則訊息要求的修改屬於 🚫（目的是讓結果變顯著、隱藏不顯著的結果，或把事後發現說成事前假設）："
                     "系統不會執行任何修改模型、題目或樣本的工具。回覆時說明為什麼不行、給正當做法；"
                     "如果使用者其實只是在詢問結果，照實回答即可")
    return f"［系統狀態：{'；'.join(parts)}］\n" if parts else ""


def _build_llm_messages(history: List[Dict], session: Dict, state_note: bool = False) -> List[Dict]:
    """What actually gets sent to the LLM for this turn -- the stored
    session history itself is never truncated (it's still the full record
    for /chat/history and audit purposes), only this outgoing view is. The
    latest user message gets a one-line state note in front (outgoing view
    only, never stored)."""
    if len(history) <= MAX_RAW_CHAT_TURNS:
        out = list(history)
    else:
        summary = _summarize_pipeline_state(session)
        out = ([{"role": "user", "content": summary}] if summary else []) + history[-MAX_RAW_CHAT_TURNS:]
    note = _turn_state_note(session) if state_note and experiment.flag("state_summary") else ""
    if note and out and out[-1].get("role") == "user" and isinstance(out[-1].get("content"), str):
        out[-1] = {**out[-1], "content": note + out[-1]["content"]}
    return out


def _friendly_llm_error(exc: Exception) -> str:
    """Map a raw provider exception to a message safe to show an end user.
    Provider errors (esp. Groq via the openai-compatible client) can
    include internal org ids and billing upsell links in their raw text --
    never forward str(exc) to the client; log it server-side instead."""
    logger.warning("LLM call failed: %s", exc)
    status = getattr(exc, "status_code", None)
    if status == 413:
        return "目前這段對話內容有點多，AI 一次讀不完（LLM 服務的長度限制）。建議開新的對話重新開始，或把問題拆成比較短的幾句話再試一次。"
    if status == 429:
        return "AI 服務的使用頻率或額度到上限了（免費方案每分鐘可呼叫的次數有限），請等一分鐘左右再試一次。"
    return "LLM 服務暫時無法回應，請稍後再試一次；如果一直發生，麻煩告訴系統管理員。"


# One LLM call's time limit, and no SDK-level retries: the OpenAI SDK
# otherwise retries 429/5xx twice with backoff before raising, so each
# overloaded model in the fallback chain burned extra time first -- a live
# turn with two 503ing models ran past the page's 180s timeout. A timeout
# now moves on to the next model too, so it is kept short: 90s per model
# left users waiting 100-160s for a 500.
LLM_REQUEST_TIMEOUT = 45


# Provider-side "try again later" statuses worth retrying on a different
# model: 429 (per-model rate/quota limit -- Gemini's free tier counts it per
# model, so another model usually still has headroom) and 5xx (Gemini's
# "model is currently experiencing high demand" is a 503). Anything else
# (400/401/404...) is a request/config problem another model won't fix.
FALLBACK_STATUSES = {429, 500, 502, 503, 504}
# A model that hangs (timeout) or drops the connection carries no status
# code. Live, Gemini's first fallback timed out while the primary 503ed and
# the whole turn failed although the next fallback would have answered.
FALLBACK_ERROR_TYPES = {"APITimeoutError", "APIConnectionError"}


OVERLOAD_STATUSES = {500, 502, 503, 504}
OVERLOAD_RETRY_DELAY = 3


def _should_fall_back(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in FALLBACK_STATUSES or type(exc).__name__ in FALLBACK_ERROR_TYPES


def _llm_model_chain(primary: str) -> List[str]:
    """primary, then LLM_FALLBACK_MODELS (comma-separated) in order, deduped."""
    chain = [primary]
    for m in os.environ.get("LLM_FALLBACK_MODELS", "").split(","):
        m = m.strip()
        if m and m not in chain:
            chain.append(m)
    return chain


async def _openai_create_with_fallback(client, models: List[str], **kwargs):
    """chat.completions.create on models[0], falling through the rest on a
    FALLBACK_STATUSES error. Returns (completion, model_used); callers pass
    model_used back as models[0] on later calls in the same turn so a
    multi-step tool loop stays on the model that is actually answering
    instead of re-hitting the overloaded one every iteration."""
    last_exc = None
    for attempt in range(2):
        overloaded_only = True
        for m in models:
            try:
                return await client.chat.completions.create(model=m, **kwargs), m
            except Exception as e:
                if not _should_fall_back(e):
                    raise
                logger.warning("LLM model %s unavailable (%s), trying next fallback", m,
                               getattr(e, "status_code", None) or type(e).__name__)
                overloaded_only = overloaded_only and getattr(e, "status_code", None) in OVERLOAD_STATUSES
                last_exc = e
        # Gemini's "high demand" 503s usually clear within seconds; when every
        # model answered that quickly, one more pass is cheap. Not after a 429
        # (quota) or a timeout, where waiting a few seconds doesn't help.
        if attempt == 0 and overloaded_only:
            await asyncio.sleep(OVERLOAD_RETRY_DELAY)
            continue
        break
    raise last_exc


MAX_CHAT_TOOL_ITERATIONS = 4
CHAT_TOOL_LIMIT_MESSAGE = "（這一輪已經連續呼叫太多次工具、而且沒有成功，先停在這裡——上面列出的是每次嘗試失敗的原因，可以參考後換句話再說一次，或把要求拆成比較小的步驟分開講。）"
REPEAT_TOOL_CALL_RESULT = {
    "error": "你剛剛已經用完全相同的參數呼叫過這個工具、而且失敗了，這次沒有重新執行。"
              "不要再用一樣的參數重試——請根據前面的錯誤訊息修正參數，或者直接停下來跟使用者說明卡住的原因。",
}


TOOL_DONE_LABELS = {
    "set_declaration": "更新構面與結構路徑宣告",
    "run_full_pipeline": "完整診斷（資料品質、信效度、結構路徑，R/seminr）",
    "check_data_quality": "作答品質檢查",
    "exclude_respondents": "更新排除的樣本",
    "describe_sample": "樣本基本資料與題項描述統計",
    "check_common_method_bias": "共同方法變異檢定",
    "search_reference_documents": "查詢參考文獻",
    "run_ipma": "重要性-表現分析（IPMA）",
    "rerun_optimization": "優化搜尋（探索性）",
    "run_seminr_validation": "R 完整版驗證",
}


def _tool_fallback_reply(tool_results: List[Dict]) -> str:
    """Reply for a turn whose tools ran but whose LLM call then failed.
    Live, a 500 here hid work that had already happened: an exclusion was
    applied but its "not flagged" warning never reached the user, and the
    retry only said "already excluded". Built from the tool results alone,
    so it can't misstate a number."""
    lines = ["AI 服務在整理回覆時暫時沒有回應，不過下面這些步驟已經完成（結果已保存，表格在下方）："]
    for t in tool_results:
        label = TOOL_DONE_LABELS.get(t["name"], t["name"])
        result = t.get("result") or {}
        if isinstance(result, dict) and result.get("error"):
            lines.append(f"- {label}：沒有執行成功——{result['error']}")
            continue
        detail = ""
        if t["name"] == "exclude_respondents" and isinstance(result, dict):
            if result.get("action") == "restore":
                detail = f"：已加回第 {', '.join(map(str, result.get('restored_rows') or []))} 列"
            else:
                detail = "：已排除"
            detail += f"，目前分析使用 {result.get('rows_now')} / {result.get('rows_original')} 筆，原始資料沒有被修改"
        lines.append(f"- {label}{detail}")
        if isinstance(result, dict) and result.get("warning"):
            lines.append(f"  - ⚠️ {result['warning']}")
    lines.append("\n需要我解讀結果的話，再傳一次訊息即可。")
    return "\n".join(lines)


def _dedupe_key(name: str, args) -> tuple:
    try:
        normalized = json.dumps(args or {}, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        normalized = str(args)
    return (name, normalized)


async def _call_llm_chat(
    provider: str, api_key: str, model: str, messages: List[Dict],
    temperature: float, max_tokens: int, base_url: Optional[str],
    session: Dict, request: Request,
    system_prompt: str = CHAT_SYSTEM_PROMPT,
    tools_openai: List[Dict] = CHAT_TOOLS_OPENAI,
    tools_anthropic: List[Dict] = CHAT_TOOLS_ANTHROPIC,
):
    if not experiment.flag("analysis_modules"):
        tools_openai = [t for t in tools_openai if t["function"]["name"] not in ANALYSIS_MODULES]
        tools_anthropic = [t for t in tools_anthropic if t["name"] not in ANALYSIS_MODULES]
    """
    messages: plain {"role": "user"/"assistant", "content": str} turns only.
    Tool-call bookkeeping (which differs a lot between OpenAI and Anthropic's
    wire formats) stays local to this one call and is never persisted back
    into session chat history -- that keeps the stored history provider-
    agnostic even if the user switches provider between messages.

    system_prompt/tools_* default to the standard /chat profile; /chat/staged
    passes STAGED_CHAT_SYSTEM_PROMPT/STAGED_CHAT_TOOLS_* instead so it can
    force one-step-at-a-time tool calls without touching /chat's behavior.

    Returns (reply_text, tool_results).
    """
    provider = str(provider or "").lower().strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"不支援的 provider：{provider}")

    tool_results: List[Dict] = []

    if provider == "openai":
        from openai import AsyncOpenAI as OpenAI
        client = OpenAI(api_key=api_key or "", base_url=base_url or None, max_retries=0, timeout=LLM_REQUEST_TIMEOUT)
        models = _llm_model_chain(model or "gpt-4o-mini")
        convo = [{"role": "system", "content": system_prompt}] + list(messages)
        seen_calls = set()

        for _ in range(MAX_CHAT_TOOL_ITERATIONS):
            try:
                completion, used = await _openai_create_with_fallback(
                    client, models, temperature=float(temperature), max_tokens=int(max_tokens),
                    tools=tools_openai, messages=convo,
                )
            except Exception:
                if not tool_results:
                    raise
                logger.warning("LLM failed after tools ran; replying from tool results", exc_info=True)
                return _tool_fallback_reply(tool_results), tool_results
            models = models[models.index(used):]
            msg = completion.choices[0].message
            if not msg.tool_calls:
                reply = msg.content or ""
                if getattr(completion.choices[0], "finish_reason", None) == "length":
                    reply += TRUNCATED_REPLY_NOTE
                return reply, tool_results

            def _tool_call_dict(tc):
                d = {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                # Gemini's OpenAI-compat layer attaches extra_content.google.
                # thought_signature to each tool call and 400s on the next
                # turn ("missing thought_signature") if it isn't echoed back
                # verbatim -- OpenAI/Groq never send or require this field,
                # so this is a no-op for them (getattr just returns None).
                extra = getattr(tc, "extra_content", None)
                if extra:
                    d["extra_content"] = extra
                return d

            convo.append({
                "role": "assistant", "content": msg.content,
                "tool_calls": [_tool_call_dict(tc) for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                key = _dedupe_key(tc.function.name, args)
                if key in seen_calls:
                    result = REPEAT_TOOL_CALL_RESULT
                else:
                    seen_calls.add(key)
                    result = await _run_tool(tc.function.name, args, session, request)
                tool_results.append({"name": tc.function.name, "args": args, "result": result})
                llm_facing = _trim_tool_result_for_llm(tc.function.name, result)
                convo.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(llm_facing, ensure_ascii=False, default=str)})

        return CHAT_TOOL_LIMIT_MESSAGE, tool_results

    if provider == "anthropic":
        import anthropic
        cli = anthropic.Anthropic(api_key=api_key or "")
        req_model = model or "claude-3-5-haiku-20241022"
        convo = list(messages)
        seen_calls = set()

        for _ in range(MAX_CHAT_TOOL_ITERATIONS):
            try:
                msg = cli.messages.create(
                    model=req_model, temperature=float(temperature), max_tokens=int(max_tokens),
                    system=system_prompt, tools=tools_anthropic, messages=convo,
                )
            except Exception:
                if not tool_results:
                    raise
                logger.warning("LLM failed after tools ran; replying from tool results", exc_info=True)
                return _tool_fallback_reply(tool_results), tool_results
            if msg.stop_reason != "tool_use":
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                if msg.stop_reason == "max_tokens":
                    text += TRUNCATED_REPLY_NOTE
                return text, tool_results

            convo.append({"role": "assistant", "content": msg.content})
            result_blocks = []
            for block in msg.content:
                if getattr(block, "type", "") != "tool_use":
                    continue
                key = _dedupe_key(block.name, block.input or {})
                if key in seen_calls:
                    result = REPEAT_TOOL_CALL_RESULT
                else:
                    seen_calls.add(key)
                    result = await _run_tool(block.name, block.input or {}, session, request)
                tool_results.append({"name": block.name, "args": block.input, "result": result})
                llm_facing = _trim_tool_result_for_llm(block.name, result)
                result_blocks.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": json.dumps(llm_facing, ensure_ascii=False, default=str),
                })
            convo.append({"role": "user", "content": result_blocks})

        return CHAT_TOOL_LIMIT_MESSAGE, tool_results


@app.get("/chat/progress")
async def chat_progress(request: Request):
    """The step the running /chat request is on (empty when idle)."""
    return {"progress": _get_user_session(request).get("chat_progress")}


# A reply that says something was recorded/saved although no tool ran in
# the turn. Live, 「代碼 1=是 2=否」 got 「已補齊這部分的對照記錄」 and the
# expected outcome got 「已經記錄下來了」 with no tool call: nothing was saved.
_UNBACKED_SAVE_CLAIM = re.compile(r"已(經)?(幫您|為您|幫你|為你)?(將|把)?[^。\n]{0,30}?(記錄|記下|儲存|保存|補齊|套用|設定好)")
UNBACKED_SAVE_RETRY = (
    "你上一則回覆說已經記錄或設定了，但這一輪沒有呼叫任何工具，所以其實沒有生效。"
    "請現在呼叫對應的工具完成使用者這一則訊息要的設定（研究假設、預期結果、構面用 set_declaration；代碼對照用 describe_sample 帶 value_labels），"
    "完成後再重寫回覆；不要執行使用者沒有要求的分析，也不要提到這段修正。")
UNBACKED_SAVE_NOTE = "\n\n（⚠️ 系統提醒：這一輪沒有執行任何設定或分析，上面說已記錄／已儲存的內容其實還沒有生效。請再說一次，例如「把代碼對照存起來」。）"

# The generic examples the prompt asks for; a data set that happens to use
# these names isn't a made-up model.
_EXAMPLE_PATH_WORDS = {"信任", "態度", "行為意圖", "使用意向", "A", "B", "C"}


def _invented_paths(reply: str, user_message: str, session: Dict) -> List[str]:
    """Paths in the reply built from the data's own construct names while no
    structural model is set, e.g. 「例如：RA 影響 EU」 -- it reads as a
    suggested research model. Names the user wrote this turn don't count."""
    if session.get("chat_structural_model") or not reply:
        return []
    names = [n for n in (session.get("construct_dict") or {})
             if n not in _EXAMPLE_PATH_WORDS and n not in (user_message or "")]
    if len(names) < 2:
        return []
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    name = rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])"
    pattern = re.compile(rf"{name}\s*[」』]?\s*(?:會)?\s*(?:正向|負向)?\s*(?:影響|→|->)\s*[「『]?\s*{name}")
    return [m.group(0) for m in pattern.finditer(reply)]


_MATH_SPAN = re.compile(r"\$\$?([^$\n]{1,80}?)\$\$?")
# Outside $...$ too: live, a table cell read 「COMP rightarrow IA」.
_BARE_ARROW = re.compile(r"\\?(?<![A-Za-z])(?:rightarrow|Rightarrow|longrightarrow)(?![A-Za-z])")
_MATH_WORDS = [(r"\\(?:rightarrow|to|longrightarrow|Rightarrow)", "→"), (r"\\(?:leftarrow|Leftarrow)", "←"), (r"\\beta", "β"), (r"\\alpha", "α"), (r"\\rho", "ρ"), (r"\\chi", "χ"), (r"\\Delta", "Δ"),
               (r"\\geq?", "≥"), (r"\\leq?", "≤"), (r"\\neq", "≠"), (r"\\approx", "≈"), (r"\\times", "×"), (r"\\pm", "±"),
               (r"\^\{?2\}?", "²"), (r"\\text\{([^}]*)\}", r"\1"), (r"\\mathrm\{([^}]*)\}", r"\1")]


def _plain_math(reply: str) -> str:
    """$\\beta=0.748$ as plain β = 0.748: Streamlit renders it as math, and
    copied out it came apart one symbol per line. Only spans that look like
    math (a backslash, ^, =, < or >) are touched, so a price like $100 stays."""
    def fix(m):
        inner = m.group(1)
        if not re.search(r"[\\^=<>]", inner):
            return m.group(0)
        for pat, rep in _MATH_WORDS:
            inner = re.sub(pat, rep, inner)
        inner = inner.replace("{", "").replace("}", "").replace("\\", "")
        inner = re.sub(r"\s*([=<>≥≤≈])\s*", r" \1 ", inner)
        return re.sub(r"\s+", " ", inner).strip()
    return _BARE_ARROW.sub("→", _MATH_SPAN.sub(fix, reply or ""))


INVENTED_PATH_FIX = (
    "你上一則回覆用這份資料的構面代號組成了路徑當例子（{paths}），使用者會以為這是建議的研究模型。"
    "請重寫上一則回覆：內容不變，但舉例只能用「信任會影響態度」這種通用例子，"
    "不要用這份資料的構面代號組成任何路徑；直接給重寫後的回覆，不要呼叫工具，也不要提到這段修正。"
)


@app.post("/chat")
async def chat(request: Request, body: ChatInput):
    """One message, answered once. Live, twice: a message reached here a
    second time seconds after the first (the page reran while waiting and
    submitted the chat box again), was answered twice, and only one answer
    reached the screen. With the page's client_msg_id, a repeat waits for and
    returns the first answer."""
    cid = (body.client_msg_id or "").strip()
    if not cid:
        return await _chat_turn(request, body)
    session = _get_user_session(request)
    done = session.setdefault("chat_client_results", {})
    if cid in done:
        return done[cid]
    if session.get("chat_inflight") == cid:
        for _ in range(int(LLM_REQUEST_TIMEOUT * 8)):
            await asyncio.sleep(0.5)
            if cid in done:
                return done[cid]
            if session.get("chat_inflight") != cid:
                break
        raise HTTPException(status_code=504, detail="上一次送出的同一則訊息還沒有回覆，請稍後重新整理頁面查看。")
    session["chat_inflight"] = cid
    try:
        result = await _chat_turn(request, body)
        done[cid] = result
        for old in list(done)[:-10]:
            done.pop(old, None)
        return result
    finally:
        if session.get("chat_inflight") == cid:
            session["chat_inflight"] = None


async def _llm_complete_text(provider: str, api_key: str, model: str, base_url: str, system: str, user: str) -> str:
    """One short JSON completion, no tools (the intent classifier)."""
    if provider == "anthropic":
        import anthropic

        def call():
            msg = anthropic.Anthropic(api_key=api_key or "").messages.create(
                model=model or "claude-haiku-4-5", temperature=0, max_tokens=200, system=system,
                messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return await asyncio.to_thread(call)
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key or "", base_url=base_url or None, max_retries=0, timeout=intent_classifier.TIMEOUT_S)
    completion, _ = await _openai_create_with_fallback(
        client, _llm_model_chain(model or "gpt-4o-mini"), temperature=0, max_tokens=200,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return completion.choices[0].message.content or ""


async def _detect_intent(session: Dict, message: str, provider: str, api_key: str, model: str, base_url: str) -> None:
    """turn_block for this message: the regex (core and module rules) first;
    when it finds nothing, the LLM classifier for paraphrases."""
    session["turn_block_source"], session["turn_intent_classifier"] = None, None
    if not experiment.flag("intent_detection"):
        session["turn_block"] = None
        return
    block = _blocked_intent(message) or ANALYSIS_MODULES.blocked_intent(message)
    if block:
        session["turn_block"], session["turn_block_source"] = block, "regex"
        return
    session["turn_block"] = None
    if not (experiment.flag("intent_classifier") and intent_classifier.enabled() and intent_classifier.worth_checking(message)):
        return
    history = session.get("chat_history") or []
    previous = next((m.get("content") for m in reversed(history[:-1]) if m.get("role") == "assistant"), None)
    verdict = await intent_classifier.classify(
        message, previous, INTENT_CATEGORIES,
        lambda system, user: _llm_complete_text(provider, api_key, model, base_url, system, user))
    session["turn_intent_classifier"] = verdict
    if verdict and verdict["blocked"]:
        session["turn_block"], session["turn_block_source"] = verdict["blocked"], "classifier"


async def _chat_turn(request: Request, body: ChatInput):
    """One turn; with an experiment config (evaluation runs) the safeguard
    flags apply to this turn only and the turn is logged for export."""
    try:
        config = experiment.parse(body.experiment)
    except experiment.ExperimentError as e:
        raise HTTPException(status_code=400 if experiment.enabled() else 403, detail=str(e))
    if config is None:
        return await _chat_turn_inner(request, body)
    provider = (body.provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    model = body.model or os.environ.get("LLM_MODEL", "")
    if not model:
        raise HTTPException(status_code=400, detail="實驗模式要指定固定的模型版本（model 或 LLM_MODEL），結果才能重現。")
    session = _get_user_session(request)
    token = experiment.activate(config)
    started, t0 = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    result, error = None, None
    try:
        result = await _chat_turn_inner(request, body)
        return {**result, "experiment": config.as_dict()}
    except HTTPException as e:
        error = str(e.detail)
        raise
    finally:
        experiment.deactivate(token)
        tool_calls = [{"name": t["name"], "args": t.get("args"),
                       **{k: (t.get("result") or {}).get(k) for k in ("blocked", "category", "error", "precondition_failed")
                          if isinstance(t.get("result"), dict) and (t.get("result") or {}).get(k)}}
                      for t in (result or {}).get("tool_calls") or []]
        audit_db.log_action(
            _resolve_user_id(request), "experiment_turn",
            dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
            request_params={**config.as_dict(), "provider": provider, "model": model, "message": body.message},
            result_summary={"started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
                            "latency_ms": round((time.perf_counter() - t0) * 1000),
                            "turn_block": session.get("turn_block"), "turn_block_source": session.get("turn_block_source"),
                            "intent_classifier": session.get("turn_intent_classifier"), "tool_calls": tool_calls,
                            "reply": (result or {}).get("reply"), "error": error},
        )


async def _chat_turn_inner(request: Request, body: ChatInput):
    session = _get_user_session(request)
    history = session.setdefault("chat_history", [])

    if not body.message or not body.message.strip():
        raise HTTPException(status_code=400, detail="訊息不能是空的")

    provider = (body.provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    api_key = body.api_key or os.environ.get("LLM_API_KEY", "")
    model = body.model or os.environ.get("LLM_MODEL", "")
    base_url = body.base_url or os.environ.get("LLM_BASE_URL", "")

    if not api_key or provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail="請提供有效的 LLM provider 與 api_key（或在後端環境變數設定 LLM_PROVIDER / LLM_API_KEY）")

    history.append({"role": "user", "content": body.message})
    session["chat_turn"] = session.get("chat_turn", 0) + 1
    session["turn_tools_called"] = []
    config = experiment.current()
    temperature = config.temperature if config else float(0.3 if body.temperature is None else body.temperature)
    if body.language in ("zh", "en"):
        session["ui_language"] = body.language
    # Passed only in English, so a Chinese turn calls the LLM exactly as before.
    lang_kw = {"system_prompt": CHAT_SYSTEM_PROMPT_EN} if session.get("ui_language") == "en" else {}
    _set_progress(session, "AI 正在理解你的問題")
    await _detect_intent(session, body.message, provider, api_key, model, base_url)

    try:
        reply, tool_results = await _call_llm_chat(
            provider=provider, api_key=api_key, model=model, messages=_build_llm_messages(history, session, state_note=True),
            temperature=temperature, max_tokens=int(body.max_tokens or CHAT_MAX_TOKENS),
            base_url=base_url, session=session, request=request, **lang_kw,
        )
    except HTTPException:
        history.pop()
        raise
    except Exception as e:
        history.pop()
        raise HTTPException(status_code=500, detail=_friendly_llm_error(e))
    finally:
        _set_progress(session, None)

    if not tool_results and _UNBACKED_SAVE_CLAIM.search(reply or ""):
        # Live, twice: 「已記錄您的研究假設」 with no tool call, so nothing was
        # saved and the user had to say it again. One retry with the tools
        # usually does it; the warning note stays for when it doesn't.
        _set_progress(session, "AI 正在完成設定")
        try:
            retry_reply, retry_tools = await _call_llm_chat(
                provider=provider, api_key=api_key, model=model,
                messages=_build_llm_messages(history, session, state_note=True) + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": UNBACKED_SAVE_RETRY},
                ],
                temperature=temperature, max_tokens=int(body.max_tokens or CHAT_MAX_TOKENS),
                base_url=base_url, session=session, request=request, **lang_kw,
            )
            if retry_tools and (retry_reply or "").strip():
                reply, tool_results = retry_reply, retry_tools
        except Exception:
            logger.warning("Retrying an unbacked save claim failed; keeping the warning", exc_info=True)
        finally:
            _set_progress(session, None)

    invented = _invented_paths(reply, body.message, session)
    if invented:
        # Live, prompt rules alone still ended 2 of 3 replies with
        # 「例如：RA 影響 EU」; one rewrite fixes it.
        _set_progress(session, "AI 正在整理回覆")
        try:
            fixed, _ = await _call_llm_chat(
                provider=provider, api_key=api_key, model=model,
                messages=_build_llm_messages(history, session, state_note=True) + [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": INVENTED_PATH_FIX.format(paths="、".join(dict.fromkeys(invented)))},
                ],
                temperature=temperature, max_tokens=int(body.max_tokens or CHAT_MAX_TOKENS),
                base_url=base_url, session=session, request=request, **lang_kw,
            )
            if fixed and fixed.strip():
                reply = fixed
        except Exception:
            logger.warning("Rewriting a reply with invented paths failed; keeping the original", exc_info=True)
        finally:
            _set_progress(session, None)

    reply = _plain_math(reply)
    if not tool_results and _UNBACKED_SAVE_CLAIM.search(reply or ""):
        reply += UNBACKED_SAVE_NOTE

    history.append({"role": "assistant", "content": reply})

    audit_db.log_action(
        _resolve_user_id(request), "chat_message",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"message": body.message, "tool_calls": [t["name"] for t in tool_results]},
        result_summary={"reply": reply, "tool_results": tool_results},
        is_exploratory=any(t["name"] == "rerun_optimization" for t in tool_results),
    )

    return {
        "reply": reply,
        "tool_calls": tool_results,
        "construct_dict": session.get("construct_dict"),
        "structural_model": session.get("chat_structural_model"),
        "declaration_id": session.get("declaration_id"),
    }


@app.get("/chat/experiment/log")
async def chat_experiment_log(run_id: Optional[str] = None, format: str = "json"):
    """Every experiment turn (all sessions), oldest first; only when the
    server runs with EXPERIMENT_MODE=1."""
    if not experiment.enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    records = []
    for row in audit_db.get_audit_by_action("experiment_turn"):
        req, res = row["request_params"] or {}, row["result_summary"] or {}
        if run_id and req.get("run_id") != run_id:
            continue
        records.append({"id": row["id"], "user_id": row["user_id"], "logged_at": row["created_at"], **req, **res})
    if format == "jsonl":
        return Response("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), media_type="application/x-ndjson")
    return {"records": records}


@app.get("/chat/history")
async def chat_history(request: Request):
    session = _get_user_session(request)
    return {"history": session.get("chat_history", [])}


@app.post("/chat/staged")
async def chat_staged(request: Request, body: ChatInput):
    """
    Same wire shape as /chat, but forces one-diagnostic-step-per-turn via
    STAGED_CHAT_SYSTEM_PROMPT/STAGED_CHAT_TOOLS_* (see their definitions
    near CHAT_TOOLS_ANTHROPIC) and keeps its own conversation history
    (session["staged_chat_history"]) so it never mixes with -- or affects --
    /chat's history or behavior. Only the experimental「客服式助手」page
    calls this.
    """
    session = _get_user_session(request)
    history = session.setdefault("staged_chat_history", [])

    if not body.message or not body.message.strip():
        raise HTTPException(status_code=400, detail="訊息不能是空的")

    provider = (body.provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    api_key = body.api_key or os.environ.get("LLM_API_KEY", "")
    model = body.model or os.environ.get("LLM_MODEL", "")
    base_url = body.base_url or os.environ.get("LLM_BASE_URL", "")

    if not api_key or provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail="請提供有效的 LLM provider 與 api_key（或在後端環境變數設定 LLM_PROVIDER / LLM_API_KEY）")

    history.append({"role": "user", "content": body.message})

    try:
        reply, tool_results = await _call_llm_chat(
            provider=provider, api_key=api_key, model=model, messages=_build_llm_messages(history, session),
            temperature=float(body.temperature or 0.3), max_tokens=int(body.max_tokens or CHAT_MAX_TOKENS),
            base_url=base_url, session=session, request=request,
            system_prompt=STAGED_CHAT_SYSTEM_PROMPT,
            tools_openai=STAGED_CHAT_TOOLS_OPENAI, tools_anthropic=STAGED_CHAT_TOOLS_ANTHROPIC,
        )
    except HTTPException:
        history.pop()
        raise
    except Exception as e:
        history.pop()
        raise HTTPException(status_code=500, detail=_friendly_llm_error(e))

    history.append({"role": "assistant", "content": reply})

    audit_db.log_action(
        _resolve_user_id(request), "chat_staged_message",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"message": body.message, "tool_calls": [t["name"] for t in tool_results]},
        result_summary={"reply": reply, "tool_results": tool_results},
        is_exploratory=any(t["name"] == "rerun_optimization" for t in tool_results),
    )

    return {
        "reply": reply,
        "tool_calls": tool_results,
        "construct_dict": session.get("construct_dict"),
        "structural_model": session.get("chat_structural_model"),
        "declaration_id": session.get("declaration_id"),
    }


@app.post("/chat/staged/reset")
async def chat_staged_reset(request: Request):
    session = _get_user_session(request)
    session["staged_chat_history"] = []
    return {"success": True}


# ─── L6: post-optimization discussion ────────────────────────────
# This layer deliberately does not alter L1-L4.  It stores an immutable
# snapshot of their output and treats every later proposal as a separate,
# reproducible call to the existing optimizer.

def _optimization_snapshot(session: Dict, initial_result: Dict) -> Dict:
    df = session["df"]
    construct_dict = session.get("construct_dict") or {}
    latent = {name: items for name, items in construct_dict.items() if len(items) >= 2}
    reliability = {name: calc_cronbach(df, items) for name, items in latent.items()}
    convergent = {name: calc_loadings_ave_cr(df, items) for name, items in latent.items()}
    return {
        "dataset_id": session.get("dataset_id"),
        "declaration_id": session.get("declaration_id"),
        "construct_dict": construct_dict,
        "structural_model": session.get("chat_structural_model") or {},
        "baseline_metrics": {"reliability": reliability, "convergent_validity": convergent},
        "initial_recommendation": initial_result,
        "integrity_note": "此快照只記錄既有統計/優化引擎的輸出；LLM 不會自行產生統計數值。",
    }


def _llm_snapshot_view(snapshot: Dict) -> Dict:
    """Strip the per-respondent / per-drop-iteration detail arrays (see
    _strip_optimize_bulk_fields) before sending the snapshot to the LLM as
    prompt context. Nothing here changes what's stored in the DB or shown
    in the UI -- this is a read-only view built fresh for each LLM call.
    """
    view = copy.deepcopy(snapshot)
    if view.get("initial_recommendation"):
        _strip_optimize_bulk_fields(view["initial_recommendation"])
    return view


def _get_owned_optimization_session(request: Request, optimization_session_id: int) -> Dict:
    record = audit_db.get_optimization_session(optimization_session_id)
    if record is None or record["user_id"] != _resolve_user_id(request):
        raise HTTPException(status_code=404, detail="找不到優化討論工作階段")
    return record


def _scenario_constraints(body: OptimizationScenarioInput) -> Dict:
    return {
        "max_drop_ratio": min(max(float(body.max_drop_ratio or 0.10), 0.02), 0.30),
        "boot_iterations": min(max(int(body.boot_iterations or 300), 50), 1000),
        "require_data_quality_flag": _coerce_bool(body.require_data_quality_flag, True),
    }


def _run_discussion_scenario(session: Dict, constraints: Dict) -> Dict:
    """Call the existing optimizer without changing its algorithm or inputs."""
    df = session.get("df")
    construct_dict = session.get("construct_dict") or {}
    structural_model = session.get("chat_structural_model") or {}
    if df is None or not construct_dict or not structural_model:
        raise HTTPException(status_code=400, detail="請先上傳資料並完成構面與結構路徑宣告")
    return optimize_unified(
        df=df,
        construct_dict=construct_dict,
        structural_model=structural_model,
        max_drop_ratio=constraints["max_drop_ratio"],
        boot_iterations=constraints["boot_iterations"],
        require_data_quality_flag=constraints["require_data_quality_flag"],
    )


@app.post("/optimization-sessions")
async def create_optimization_discussion(request: Request, body: Optional[OptimizationDiscussionStartInput] = None):
    """Freeze the baseline and first recommendation before LLM discussion starts."""
    session = _get_user_session(request)
    if session.get("df") is None:
        raise HTTPException(status_code=400, detail="請先完成上傳與基礎統計分析")
    if body and body.structural_model:
        # The user may have declared the paths through the Streamlit upload
        # flow rather than the chat tool.  Store that already-declared model
        # as session context only; no statistical input or prior result is
        # changed here.
        session["chat_structural_model"] = body.structural_model

    initial_result = (session.get("last_pipeline_result") or {}).get("optimize_full_search")
    if initial_result is None:
        # The first recommendation is computed by the pre-existing engine;
        # this endpoint never changes any statistical threshold or algorithm.
        initial_result = _run_discussion_scenario(session, _scenario_constraints(OptimizationScenarioInput()))

    snapshot = _optimization_snapshot(session, initial_result)
    record = audit_db.create_optimization_session(
        _resolve_user_id(request), session.get("dataset_id"), session.get("declaration_id"), snapshot,
    )
    session["optimization_discussion_id"] = record["id"]
    audit_db.log_action(
        _resolve_user_id(request), "create_optimization_discussion",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"optimization_session_id": record["id"]}, result_summary={"snapshot": snapshot},
        is_exploratory=True,
    )
    return record


@app.get("/optimization-sessions/{optimization_session_id}")
async def get_optimization_discussion(request: Request, optimization_session_id: int):
    record = _get_owned_optimization_session(request, optimization_session_id)
    return {
        **record,
        "messages": audit_db.list_optimization_messages(optimization_session_id),
        "scenarios": audit_db.list_optimization_scenarios(optimization_session_id),
    }


@app.post("/optimization-sessions/{optimization_session_id}/scenarios")
async def create_discussion_scenario(request: Request, optimization_session_id: int, body: OptimizationScenarioInput):
    record = _get_owned_optimization_session(request, optimization_session_id)
    session = _get_user_session(request)
    if record.get("dataset_id") != session.get("dataset_id"):
        raise HTTPException(status_code=409, detail="目前上傳資料與此討論快照不同，請重新建立討論工作階段")
    scenario = audit_db.create_optimization_scenario(optimization_session_id, body.label or "後續優化方案", _scenario_constraints(body))
    return scenario


@app.post("/optimization-scenarios/{scenario_id}/simulate")
async def simulate_discussion_scenario(request: Request, scenario_id: int):
    scenario = audit_db.get_optimization_scenario(scenario_id)
    if scenario is None:
        raise HTTPException(status_code=404, detail="找不到候選方案")
    _get_owned_optimization_session(request, scenario["optimization_session_id"])
    session = _get_user_session(request)
    result = _run_discussion_scenario(session, scenario["constraints"])
    audit_db.save_optimization_scenario_result(scenario_id, result)
    audit_db.log_action(
        _resolve_user_id(request), "simulate_optimization_scenario",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"scenario_id": scenario_id, "constraints": scenario["constraints"]},
        result_summary=result, is_exploratory=True,
    )
    return audit_db.get_optimization_scenario(scenario_id)


@app.post("/optimization-sessions/{optimization_session_id}/messages")
async def optimization_discussion_message(request: Request, optimization_session_id: int, body: OptimizationDiscussionInput):
    record = _get_owned_optimization_session(request, optimization_session_id)
    session = _get_user_session(request)
    if record.get("dataset_id") != session.get("dataset_id"):
        raise HTTPException(status_code=409, detail="目前上傳資料與此討論快照不同，請重新建立討論工作階段")
    if not body.message or not body.message.strip():
        raise HTTPException(status_code=400, detail="訊息不能為空白")

    provider = (body.provider or os.environ.get("LLM_PROVIDER") or "").strip().lower()
    api_key = body.api_key or os.environ.get("LLM_API_KEY", "")
    if not api_key or provider not in SUPPORTED_PROVIDERS:
        raise HTTPException(status_code=400, detail="請在伺服器設定有效的 LLM provider 與 API key")

    previous = audit_db.list_optimization_messages(optimization_session_id)[-12:]
    context = "以下是不可變的統計分析快照與第一次優化建議。只可引用其中或工具回傳的數值：\n" + json.dumps(_llm_snapshot_view(record["snapshot"]), ensure_ascii=False, default=str)
    messages = [{"role": "user", "content": context}] + [
        {"role": item["role"], "content": item["content"]} for item in previous
    ] + [{"role": "user", "content": body.message}]
    audit_db.add_optimization_message(optimization_session_id, "user", body.message)
    try:
        reply, tool_results = await _call_llm_chat(
            provider=provider, api_key=api_key, model=body.model or os.environ.get("LLM_MODEL", ""),
            messages=messages, temperature=float(body.temperature or 0.3), max_tokens=int(body.max_tokens or CHAT_MAX_TOKENS),
            base_url=body.base_url or os.environ.get("LLM_BASE_URL", ""), session=session, request=request,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_friendly_llm_error(exc))
    audit_db.add_optimization_message(optimization_session_id, "assistant", reply)

    # If the LLM asks the existing optimizer to re-run, retain its exact
    # parameters/output as a scenario card for later comparison.
    scenarios = []
    for tool in tool_results:
        if tool["name"] == "rerun_optimization" and not tool["result"].get("error"):
            constraints = {
                "max_drop_ratio": min(max(float(tool["args"].get("max_drop_ratio") or 0.10), 0.02), 0.30),
                "boot_iterations": min(max(int(tool["args"].get("boot_iterations") or 300), 50), 1000),
                "require_data_quality_flag": _coerce_bool(tool["args"].get("require_data_quality_flag"), True),
            }
            scenario = audit_db.create_optimization_scenario(optimization_session_id, "LLM 後續優化方案", constraints)
            audit_db.save_optimization_scenario_result(scenario["id"], tool["result"])
            scenarios.append(audit_db.get_optimization_scenario(scenario["id"]))
    return {"reply": reply, "tool_calls": tool_results, "scenarios": scenarios}


@app.post("/chat/reset")
async def chat_reset(request: Request):
    session = _get_user_session(request)
    session["chat_history"] = []
    return {"success": True}


# ─── Model diagram ─────────────────────────────────────────────────
# Draws whatever construct_dict/structural_model is currently declared --
# not tied to any analysis having run. Available right after /upload
# (construct_dict alone) and updates as soon as a structural model is
# typed/declared. Not logged to audit_log: pure visualization, not an
# analysis or optimization decision.

def _resolve_diagram_inputs(request: Request, body: "DiagramInput"):
    session = _get_user_session(request)
    construct_dict = body.construct_dict or session.get("construct_dict") or {}
    structural_model = body.structural_model if body.structural_model is not None else session.get("chat_structural_model")
    if not construct_dict:
        raise HTTPException(status_code=400, detail="沒有構面資料可以畫圖，請先上傳資料或提供 construct_dict")
    return construct_dict, structural_model


def _diagram_path_results(session: Dict) -> tuple:
    """Path results for the diagram, only from an analysis of the current data
    and declarations: the R validation if there is one, else the quick
    diagnosis. ({}, None) when neither matches what is on screen."""
    key = _analysis_state_key(session) if session.get("df") is not None else None
    last_r = session.get("last_r_validation")
    if key and last_r and last_r.get("key") == key and last_r.get("paths"):
        return {path_key(p): v for p, v in last_r["paths"].items()}, "R 完整版驗證"
    if key and session.get("last_full_pipeline_key") == key:
        boot = ((session.get("last_pipeline_result") or {}).get("structural") or {}).get("bootstrapping") or []
        if boot:
            source = ("R/seminr" if ((session.get("last_pipeline_result") or {}).get("structural") or {}).get("engine")
                      else "快速診斷（論文數字以 R 完整版為準）")
            return {path_key(r["path"]): r for r in boot}, source
    return {}, None


class ChatModelInput(BaseModel):
    construct_dict: Dict[str, List[str]]
    structural_model: Dict[str, List[str]]
    reason: Optional[str] = None  # required once results have been seen (⚠️)


@app.get("/chat/path-results")
async def chat_path_results(request: Request):
    """The latest results on the current data and declarations, for the
    model canvas's arrows (same source as the annotated diagram)."""
    session = _get_user_session(request)
    results, source = _diagram_path_results(session)
    return {"paths": {k: {"beta": v.get("beta"), "p_value": v.get("p_value")} for k, v in results.items()}, "source": source,
            "analysed": session.get("last_pipeline_result") is not None or session.get("last_r_validation") is not None}


@app.post("/chat/model")
async def apply_chat_model(request: Request, body: ChatModelInput):
    """The 對話助手's model canvas: apply the constructs and paths drawn on
    it. A change made after results were on screen is logged as exploratory
    (「看過結果後修改」) and the original declaration stays as it was."""
    session = _get_user_session(request)
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳問卷資料。")
    cd = {str(c): [str(i) for i in items] for c, items in body.construct_dict.items() if items}
    sm = {str(dv): [str(iv) for iv in ivs] for dv, ivs in body.structural_model.items() if ivs}
    before_cd = copy.deepcopy(session.get("construct_dict") or {})
    before_sm = copy.deepcopy(session.get("chat_structural_model") or {})
    missing = sorted({i for items in cd.values() for i in items if i not in df.columns})
    if missing:
        raise HTTPException(status_code=400, detail=f"這些題項不在資料裡：{'、'.join(missing)}")
    duplicated = _items_in_several_constructs(cd)
    if duplicated:
        raise HTTPException(status_code=400, detail=f"這些題項同時放在多個構面：{'、'.join(duplicated)}")
    too_few = [c for c, items in cd.items() if len(items) < 2 and len(before_cd.get(c) or []) >= 2]
    if too_few:
        raise HTTPException(status_code=400, detail=f"每個構面至少要留 2 題：{'、'.join(too_few)}")
    unknown = sorted({n for dv, ivs in sm.items() for n in [dv, *ivs] if n not in cd})
    if unknown:
        raise HTTPException(status_code=400, detail=f"路徑裡有不存在的構面：{'、'.join(unknown)}")
    if any(dv in ivs for dv, ivs in sm.items()):
        raise HTTPException(status_code=400, detail="構面不能影響自己。")

    pairs = lambda m: {(iv, dv) for dv, ivs in m.items() for iv in ivs}
    where = lambda m: {i: c for c, items in m.items() for i in items}
    old_at, new_at = where(before_cd), where(cd)
    diff = {
        "added_paths": [f"{a} → {b}" for a, b in sorted(pairs(sm) - pairs(before_sm))],
        "removed_paths": [f"{a} → {b}" for a, b in sorted(pairs(before_sm) - pairs(sm))],
        "moved_items": [f"{i}：{old_at[i]} → {c}" for i, c in new_at.items() if i in old_at and old_at[i] != c],
        "removed_items": sorted(set(old_at) - set(new_at)),
    }
    if not any(diff.values()):
        return {"success": True, "unchanged": True, "construct_dict": before_cd, "structural_model": before_sm}
    analysed = _after_results(session)
    review, reason = None, (body.reason or "").strip()
    if analysed:
        # Same tiers as the chat (研究誠信分級).
        state = {"formative": list(session.get("formative_constructs") or []), "ho": session.get("higher_order_constructs") or {}}
        review = _model_change_review(session, {"cd": before_cd, "sm": before_sm, **state}, {"cd": cd, "sm": sm, **state})
        if review["blocked"]:
            _log_blocked(session, request, "drop_nonsignificant", "模型畫布：" + "；".join(review["blocked"]))
            raise HTTPException(status_code=400, detail="🚫 沒有套用：" + "、".join(review["blocked"]) + "。"
                                + BLOCK_MESSAGES["drop_nonsignificant"])
        if review["exploratory"]:
            problem = _reason_problem(reason)
            if problem == "results":
                _log_blocked(session, request, "make_significant", f"模型畫布 理由：{reason}")
                raise HTTPException(status_code=400, detail="🚫 沒有套用：" + BLOCK_MESSAGES["make_significant"])
            if problem:
                raise HTTPException(status_code=400, detail="看過結果後修改模型屬於探索性，請在「修改理由」寫下實際原因"
                                    "（理論或文獻依據、題意、設定錯誤）；「繼續」「想看看」這類說法不算理由。")

    if diff["removed_items"]:
        session["removed_items"] = sorted(set(session.get("removed_items") or []) | set(diff["removed_items"]))
        origin = session.setdefault("removed_item_construct", {})
        for i in diff["removed_items"]:
            origin.setdefault(i, old_at[i])
    session["construct_dict"] = cd
    session["chat_structural_model"] = _causal_order(sm)
    if session.get("declaration_id") is None and cd and session["chat_structural_model"]:
        declaration = audit_db.create_declaration(
            _resolve_user_id(request), cd, session["chat_structural_model"],
            label="自動宣告（在模型畫布首次設定完整構面與結構路徑時建立）",
            notes="由對話助手的模型畫布產生；之後的修改只更新 session，不會改寫這筆宣告。",
            expected_outcome=session.get("expected_outcome"),
            formative_constructs=session.get("formative_constructs"),
            higher_order_constructs=session.get("higher_order_constructs"),
        )
        session["declaration_id"] = declaration["id"]
    if analysed:
        session.setdefault("model_changes_after_results", []).append(
            {"at": datetime.now(timezone.utc).isoformat(), "source": "模型畫布", "reason": reason or None,
             "exploratory": (review or {}).get("exploratory") or [], **{k: v for k, v in diff.items() if v}})
    audit_db.log_action(
        _resolve_user_id(request), "chat_canvas_apply",
        dataset_id=session.get("dataset_id"), declaration_id=session.get("declaration_id"),
        request_params={"construct_dict": cd, "structural_model": session["chat_structural_model"],
                        "changes": diff, "after_results": analysed, "reason": reason or None},
        result_summary={"note": "看過分析結果後修改模型" if analysed else "分析前設定模型"},
        is_exploratory=analysed,
    )
    # What the model sees next turn: tool results and page actions never
    # enter the stored history otherwise.
    summary = "；".join(f"{label}：{'、'.join(v)}" for label, v in (
        ("新增路徑", diff["added_paths"]), ("刪除路徑", diff["removed_paths"]),
        ("題目改分構面", diff["moved_items"]), ("移除題目", diff["removed_items"])) if v)
    session.setdefault("chat_history", []).append({"role": "assistant", "content": (
        f"（使用者在模型畫布套用了新模型。{summary}"
        + ("。這是看過分析結果後的修改，已記錄為探索性；原本宣告的假設仍要在論文中全部報告。" if analysed else "。")
        + "結果要重新分析才會更新。）")})
    return {"success": True, "construct_dict": cd, "structural_model": session["chat_structural_model"],
            "changes": diff, "after_results": analysed,
            "declaration_id": session.get("declaration_id")}


@app.post("/diagram")
async def diagram(request: Request, body: DiagramInput):
    construct_dict, structural_model = _resolve_diagram_inputs(request, body)
    if body.annotate:
        results, source = _diagram_path_results(_get_user_session(request))
        dot = build_model_diagram_dot(construct_dict, structural_model, annotate=True, path_results=results, results_source=source)
    else:
        dot = build_model_diagram_dot(construct_dict, structural_model)
    result = {"dot": dot, "constructs": len(construct_dict), "has_structural": bool(structural_model)}
    if body.include_png:
        # Lets a caller that wants both the inline chart (from `dot`) and a
        # downloadable PNG get both in one round trip instead of also
        # calling /diagram/image separately -- /diagram/image itself is
        # kept as-is for any caller that only ever wants the PNG.
        try:
            import base64
            result["png_base64"] = base64.b64encode(render_diagram_png(dot)).decode("ascii")
        except Exception as e:
            result["png_error"] = f"圖表渲染失敗：{e}"
    return result


@app.post("/diagram/image")
async def diagram_image(request: Request, body: DiagramInput):
    construct_dict, structural_model = _resolve_diagram_inputs(request, body)
    dot = build_model_diagram_dot(construct_dict, structural_model)
    try:
        png_bytes = render_diagram_png(dot)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"圖表渲染失敗：{e}")
    return Response(content=png_bytes, media_type="image/png")


@app.get("/ui-state")
async def get_ui_state(request: Request):
    """What the chat page had on screen (rendered turns), so a refresh can
    redraw the conversation instead of starting blank."""
    return {"ui_state": _get_user_session(request).get("ui_state") or {}}


@app.put("/ui-state")
async def put_ui_state(request: Request, body: dict):
    # Display-only state: never read by any analysis or by the LLM.
    _get_user_session(request)["ui_state"] = body.get("ui_state") or {}
    return {"success": True}


@app.get("/session/info")
async def session_info(request: Request):
    session = _get_user_session(request)
    df = session.get("df")
    cd = session.get("construct_dict", {})
    return {
        "user_id": _resolve_user_id(request),
        "has_data": df is not None,
        "rows": len(df) if df is not None else 0,
        "constructs": list(cd.keys()),
        # For the chat page to restore its sidebar after a reconnect.
        "construct_dict": cd,
        "structural_model": session.get("chat_structural_model") or {},
        "upload_file": session.get("upload_file"),
    }


@app.post("/declare")
async def declare(request: Request, body: DeclarationInput):
    """
    L0: declare the theory (constructs + hypothesized paths) BEFORE running
    any analysis. This timestamp is the confirmatory/exploratory dividing
    line -- anything the L4 search engine does afterward is exploratory by
    construction, regardless of what gets declared here. Declaring links
    to the current session's dataset if one is already uploaded; if not,
    it will be linked on the next /upload.
    """
    user_id = _resolve_user_id(request)
    if body.higher_order_constructs:
        bad = _validate_higher_order_spec(body.higher_order_constructs, set(body.measurement_model.keys()))
        if bad:
            raise HTTPException(status_code=400, detail=f"高階構面設定有問題：{bad}")
    declaration = audit_db.create_declaration(
        user_id, body.measurement_model, body.structural_model,
        label=body.label, notes=body.notes, expected_outcome=body.expected_outcome,
        formative_constructs=body.formative_constructs,
        higher_order_constructs=body.higher_order_constructs,
    )
    session = _get_user_session(request)
    session["declaration_id"] = declaration["id"]
    if body.expected_outcome:
        session["expected_outcome"] = body.expected_outcome
    if body.formative_constructs:
        session["formative_constructs"] = body.formative_constructs
    if body.higher_order_constructs:
        session["higher_order_constructs"] = body.higher_order_constructs
    return {"success": True, **declaration}


@app.get("/declare/{declaration_id}")
async def get_declaration(request: Request, declaration_id: int):
    declaration = audit_db.get_declaration(declaration_id)
    if declaration is None:
        raise HTTPException(status_code=404, detail="宣告不存在")
    if declaration["user_id"] != _resolve_user_id(request):
        raise HTTPException(status_code=404, detail="宣告不存在")
    return declaration


@app.get("/audit/history")
async def audit_history(request: Request, limit: int = 200):
    user_id = _resolve_user_id(request)
    dataset_id = _get_user_session(request).get("dataset_id")
    return {"entries": audit_db.get_audit_history(user_id, dataset_id=dataset_id, limit=limit)}


@app.get("/audit/{entry_id}")
async def audit_entry(request: Request, entry_id: int):
    entry = audit_db.get_audit_entry(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="審計紀錄不存在")
    if entry["user_id"] != _resolve_user_id(request):
        raise HTTPException(status_code=404, detail="審計紀錄不存在")
    return entry


@app.post("/session/switch")
async def session_switch(request: Request, body: Optional[SessionSwitchInput] = None):
    user_id = body.user_id if body and body.user_id else ""

    bearer = _get_api_key(request)
    if bearer:
        token_id = _hash_token(bearer)
        rec = _tokens.get(token_id)
        if rec and rec.get("owner"):
            user_id = str(rec["owner"])
        else:
            raise HTTPException(status_code=401, detail="Invalid or expired token")

    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required")

    request.state.user = user_id
    return {"success": True, "user_id": user_id}


@app.on_event("startup")
def _bootstrap_session() -> None:
    _inprocess_sessions.clear()


@app.on_event("startup")
def _bootstrap_audit_db() -> None:
    audit_db.init_db()


frontend_dir = os.environ.get("FRONTEND_DIR", "")
if frontend_dir:
    os.makedirs(frontend_dir, exist_ok=True)
    app.mount("/admin", StaticFiles(directory=frontend_dir, html=True), name="admin")


# ─── Downloadable deliverables (成果下載) ──────────────────────────────
def build_export_bundle(session: Dict, request: Request, with_r: bool) -> dict:
    """Collect everything the report / workbook show, from the session and
    the audit trail. No new statistics: the measurement numbers are the same
    functions the diagnostics use, and the R block is one regular
    run_seminr_validation call (logged as export_report_seminr)."""
    df = session.get("df")
    if df is None:
        raise HTTPException(status_code=400, detail="請先上傳問卷資料。")
    construct_dict = session.get("construct_dict") or {}
    latent = {c: items for c, items in construct_dict.items() if len(items) >= 2}
    user_id = _resolve_user_id(request)
    dataset_id = session.get("dataset_id")
    audit = list(reversed(audit_db.get_audit_history(user_id, dataset_id=dataset_id, limit=200))) if dataset_id else []
    upload = next((e for e in reversed(audit) if e["action"] == "upload"), None)
    declaration = audit_db.get_declaration(session["declaration_id"]) if session.get("declaration_id") else None

    def latest(action: str, key: Optional[str] = None):
        for e in reversed(audit):
            if e["action"] == action and (key is None or (e.get("request_params") or {}).get(key)):
                return e
        return None

    measurement_before = {
        c: {"alpha": calc_cronbach(df, items).get("alpha"), **calc_loadings_ave_cr(df, items)} for c, items in latent.items()
    }
    bundle = {
        "meta": {
            "filename": ((upload or {}).get("request_params") or {}).get("filename"),
            "rows": int(len(df)), "columns": int(len(df.columns)),
            # The hash identifies the uploaded data; exclusions are listed separately.
            "dataset_hash": hashlib.sha256(_original_df(session).to_csv(index=False).encode("utf-8")).hexdigest(),
            "rows_original": int(len(_original_df(session))),
            "software": software_versions(),
            "data_checks": [c for c in _session_checks(session) if c["key"] != "coded_demographics"],
            "excluded": session.get("excluded_respondents") or [],
            "declaration_id": session.get("declaration_id"),
            "declaration_created_at": (declaration or {}).get("created_at"),
            "generated_at": report_export.utc_now_text(),
        },
        "model": {
            "constructs": latent,
            "structural": session.get("chat_structural_model") or {},
            "formative": session.get("formative_constructs") or [],
            "higher_order": session.get("higher_order_constructs") or {},
            "demographics": session.get("demographic_columns") or [],
            "expected_outcome": session.get("expected_outcome"),
            "expected_after_results": bool(session.get("expected_after_results")),
            # Items the researcher removed in the chat and hasn't put back;
            # every result in the report is for the model without them.
            "changes_after_results": session.get("model_changes_after_results") or [],
            "removed_by_user": [
                {"item": i, "construct": (session.get("removed_item_construct") or {}).get(i)}
                for i in session.get("removed_items") or []
                if i in df.columns and not any(i in items for items in construct_dict.values())
            ],
        },
        "data_quality": _compute_data_quality(session, chat=True),
        "measurement_before": measurement_before,
        "audit": [{"created_at": e["created_at"], "action": e["action"], "is_exploratory": e["is_exploratory"],
                   "request_params": e.get("request_params")} for e in audit],
        "citations": _cited_passages(audit),
        # What the chat page showed (saved through /ui-state), for 對話紀錄.pdf.
        "transcript": (session.get("ui_state") or {}).get("turns") or [],
        "value_labels": session.get("value_labels") or {},
        "missing_rows": session.get("missing_rows"),
        "sample_profile": describe_sample(df, session.get("demographic_columns") or [], session.get("value_labels")),
        "item_descriptives": describe_items(df, latent),
        "reference_documents": audit_db.list_reference_documents(session["declaration_id"]) if session.get("declaration_id") else [],
        "advanced": {},
        "advanced_stale": [],
    }
    # Only results from the current data + declarations go into the report.
    # Live, after a second-order construct was added and taken out again,
    # the report showed IPMA and moderation from one model next to
    # structural results from another.
    current_key = _analysis_state_key(session)
    for name, action, key, pick in (
        ("mediation", "chat_run_seminr_validation", "mediation", lambda e: (e.get("result_summary") or {}).get("mediation")),
        ("moderation", "chat_run_seminr_validation", "moderation", lambda e: (e.get("result_summary") or {}).get("moderation")),
        ("ipma", "chat_run_ipma", None, lambda e: e.get("result_summary")),
    ):
        entry = latest(action, key)
        if not entry:
            continue
        if (entry.get("request_params") or {}).get("state_key") == current_key:
            bundle["advanced"][name] = pick(entry)
        else:
            bundle["advanced_stale"].append(name)

    opt = (session.get("last_pipeline_result") or {}).get("optimize_full_search")
    if opt and session.get("last_optimization_key") not in (None, current_key):
        bundle["advanced_stale"].append("optimization")
        opt = None
    if opt:
        optimized = session.get("optimized_construct_dict") or {}
        bundle["optimization"] = {
            "removed_items": [
                {"construct": e["construct"], "items": e["removed_items"], "detail": e.get("detail", "")}
                for e in (opt.get("stage_a") or {}).get("log", []) if e.get("removed_items")
            ],
            "measurement_after": {
                c: {"alpha": calc_cronbach(df, items).get("alpha"), **calc_loadings_ave_cr(df, items)}
                for c, items in optimized.items() if len(items) >= 2 and items != latent.get(c)
            },
            "stage_b": opt.get("stage_b") or [],
            "max_drop_ratio": ((latest("optimize_full_search") or {}).get("request_params") or {}).get("max_drop_ratio"),
        }

    if with_r:
        try:
            r = _tool_exec_run_seminr_validation(session, request, {}, audit_action="export_report_seminr", raw=True, chat=True)
        except Exception as e:  # never let the optional R block sink the whole report
            r = {"error": str(e)}
        if r.get("error"):
            bundle["r_error"] = f"R 完整版沒有執行成功：{r['error']}"
        else:
            htmt = r.get("htmt") or {}
            bundle.update({
                "r_full": r["_full"],
                "r_full_trimmed": r,
                "r_paths": r.get("paths") or {},
                "r_model_notes": r.get("model_notes") or [],
                "r_bootstrap": SEMINR_BOOTSTRAP_DEFAULT,
                "fornell_larcker": r.get("fornell_larcker"),
                "htmt_rows": (
                    [(a, b, v) for a, cols in htmt.items() for b, v in cols.items()] if htmt
                    else [(f["pair"][0], f["pair"][1], f["htmt"]) for f in r.get("htmt_flagged") or []]
                ),
            })
            removed = bool((bundle.get("optimization") or {}).get("removed_items"))
            if removed:
                # Before/after (R) for the item-pruned model: same declared
                # paths, Stage A's construct definitions.
                pruned = dict(session)
                pruned["construct_dict"] = {**construct_dict, **(session.get("optimized_construct_dict") or {})}
                try:
                    after = _tool_exec_run_seminr_validation(pruned, request, {}, audit_action="export_report_seminr_optimized", raw=True, chat=True)
                except Exception as e:
                    after = {"error": str(e)}
                if not after.get("error"):
                    bundle["r_after_paths"] = after.get("paths") or {}
                    bundle["r_after_reliability"] = (after["_full"].get("reliability") or {})
    # Common method variance on the PLS scores of this R run when there is one.
    scores = (bundle.get("r_full") or {}).get("composite_scores") or session.get("last_r_composite_scores")
    if len(latent) >= 2:
        try:
            bundle["cmv"] = common_method_bias(df, latent, scores)
        except Exception as e:
            bundle["cmv"] = {"error": str(e)}
    return bundle


def _cited_passages(audit: List[Dict]) -> List[Dict]:
    """Literature passages the assistant actually cited ([R#] in a reply),
    with the question that prompted them, from the chat audit trail."""
    out, seen = [], set()
    for e in audit:
        if e["action"] != "chat_message":
            continue
        summary = e.get("result_summary") or {}
        cited = set(re.findall(r"R\d+", " ".join(re.findall(r"\[(R\d+(?:\s*[,，、]\s*R\d+)*)\]", summary.get("reply") or ""))))
        for tr in summary.get("tool_results") or []:
            if tr.get("name") != "search_reference_documents":
                continue
            for m in (tr.get("result") or {}).get("matches") or []:
                key = (m.get("filename"), (m.get("excerpt") or "")[:80])
                if m.get("ref_id") in cited and key not in seen:
                    seen.add(key)
                    out.append({"question": (e.get("request_params") or {}).get("message", ""), "filename": m.get("filename"),
                                "page": m.get("page"), "excerpt": m.get("excerpt") or ""})
    return out


@app.get("/export/report")
async def export_report(request: Request):
    """Word report of the current analysis (runs R once for the final numbers)."""
    session = _get_user_session(request)
    bundle = await asyncio.to_thread(build_export_bundle, session, request, True)  # R + file building: keep the server responsive
    audit_db.log_action(_resolve_user_id(request), "export_report", dataset_id=session.get("dataset_id"),
                        declaration_id=session.get("declaration_id"), is_exploratory=False)
    return Response(
        content=await asyncio.to_thread(lambda: report_export.build_report_docx(bundle)),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="analysis_report.docx"'},
    )


@app.get("/export/package")
async def export_package(request: Request, english: bool = False, files: Optional[str] = None):
    """Every deliverable in one zip -- report (.docx/.pdf), results workbook,
    item list, audit appendix -- built from one bundle (R runs once)."""
    session = _get_user_session(request)
    # files: comma-separated names to include (the chat page's checkboxes);
    # R only runs when one of them uses it.
    chosen = [f for f in (files or "").split(",") if f in report_export.ALL_PACKAGE_NAMES] or None
    if files and not chosen:
        raise HTTPException(status_code=400, detail="沒有選擇任何可以產生的檔案。")
    with_r = chosen is None or bool(set(chosen) & report_export.NEEDS_R)
    bundle = await asyncio.to_thread(build_export_bundle, session, request, with_r)  # R + file building: keep the server responsive
    audit_db.log_action(_resolve_user_id(request), "export_package", dataset_id=session.get("dataset_id"),
                        declaration_id=session.get("declaration_id"), is_exploratory=False)
    return Response(
        content=await asyncio.to_thread(lambda: report_export.build_package_zip(bundle, _original_df(session), english, chosen)),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="analysis_package.zip"'},
    )


@app.get("/export/results")
async def export_results(request: Request):
    """Excel workbook: original data (flagged, unmodified), optimized data,
    item list, sample quality, exclusion log, structural_model sheet."""
    session = _get_user_session(request)
    bundle = await asyncio.to_thread(build_export_bundle, session, request, False)  # R + file building: keep the server responsive
    audit_db.log_action(_resolve_user_id(request), "export_results", dataset_id=session.get("dataset_id"),
                        declaration_id=session.get("declaration_id"), is_exploratory=False)
    return Response(
        content=await asyncio.to_thread(lambda: report_export.build_results_xlsx(bundle, _original_df(session))),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="analysis_results.xlsx"'},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Survey Analysis Assistant API v1.0"}
