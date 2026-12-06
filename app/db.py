# -*- coding: utf-8 -*-
"""
L0 declaration layer + L5 immutable audit trail (SQLite).

Three tables. declarations and datasets are each created once and never
mutated afterward; audit_log is strictly insert-only -- if something needs
correcting, a new row is added, the old one is never touched. There is no
UPDATE or DELETE anywhere in this module, by design (ARCHITECTURE.md L5).

- declarations: a research design declared BEFORE analysis. Its
  created_at timestamp is the confirmatory/exploratory dividing line --
  everything computed against a dataset linked to a declaration is
  confirmatory unless the action itself is inherently post-hoc (see
  is_exploratory below).
- datasets: one row per uploaded file version, content-hashed so the same
  upload is never silently conflated with a re-upload of different data.
- audit_log: one immutable row per analysis action, so the path from raw
  data to final numbers can be fully replayed. is_exploratory=1 marks
  anything produced by the L4 search engine (optimize_structural_path /
  optimize_unified) -- a post-hoc sample search is exploratory by
  construction, regardless of what was declared.
"""
import bisect
import hashlib
import json
import re
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DB_PATH = os.environ.get("AUDIT_DB_PATH", "/app/data/audit.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS declarations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    label TEXT,
    measurement_model TEXT NOT NULL,
    structural_model TEXT NOT NULL,
    notes TEXT,
    expected_outcome TEXT,
    formative_constructs TEXT,
    higher_order_constructs TEXT
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    declaration_id INTEGER REFERENCES declarations(id),
    uploaded_at TEXT NOT NULL,
    filename TEXT,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    columns TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    dataset_id INTEGER REFERENCES datasets(id),
    declaration_id INTEGER REFERENCES declarations(id),
    action TEXT NOT NULL,
    created_at TEXT NOT NULL,
    request_params TEXT,
    result_summary TEXT,
    is_exploratory INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_dataset ON audit_log(dataset_id);

-- L6: post-optimization discussion.  These records deliberately keep the
-- statistical engine's output separate from the LLM's prose.  A scenario is
-- only a reproducible request to the existing optimizer; it never mutates the
-- uploaded data, the declared model, or a prior audit record.
CREATE TABLE IF NOT EXISTS optimization_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    dataset_id INTEGER REFERENCES datasets(id),
    declaration_id INTEGER REFERENCES declarations(id),
    created_at TEXT NOT NULL,
    snapshot TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS optimization_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    optimization_session_id INTEGER NOT NULL REFERENCES optimization_sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS optimization_scenarios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    optimization_session_id INTEGER NOT NULL REFERENCES optimization_sessions(id),
    created_at TEXT NOT NULL,
    label TEXT NOT NULL,
    constraints TEXT NOT NULL,
    result TEXT,
    status TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_optimization_session_user ON optimization_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_optimization_message_session ON optimization_messages(optimization_session_id);
CREATE INDEX IF NOT EXISTS idx_optimization_scenario_session ON optimization_scenarios(optimization_session_id);

-- Literature the researcher designed the questionnaire against (theoretical
-- frameworks, source scales). Append-only like everything else here -- a
-- re-upload adds a new row, it never overwrites one. user_note is the
-- researcher's own short pointer ("this paper's Trust scale is the basis
-- for TRU1-3") -- that's what's cheap enough to put in every LLM prompt;
-- extracted_text is the full document, searched on demand via the
-- search_reference_documents chat tool rather than sent in full every turn.
CREATE TABLE IF NOT EXISTS reference_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    declaration_id INTEGER REFERENCES declarations(id),
    uploaded_at TEXT NOT NULL,
    filename TEXT,
    extracted_text TEXT NOT NULL,
    user_note TEXT,
    file_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reference_documents_declaration ON reference_documents(declaration_id);

-- Removing a document (e.g. the same paper uploaded twice) is recorded as a
-- new row here rather than by editing or deleting the document row, so the
-- whole module stays append-only: list/search skip documents that have a
-- removal, and the document plus who removed it when remain on record.
CREATE TABLE IF NOT EXISTS reference_document_removals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES reference_documents(id),
    declaration_id INTEGER REFERENCES declarations(id),
    user_id TEXT NOT NULL,
    removed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reference_document_removals_document ON reference_document_removals(document_id);
"""


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        # CREATE TABLE IF NOT EXISTS does not retroactively add columns to a
        # declarations table that already existed before expected_outcome was
        # introduced (e.g. a real, already-populated data/audit.db) -- add it
        # explicitly and ignore the error on a fresh DB where it's already there.
        try:
            conn.execute("ALTER TABLE declarations ADD COLUMN expected_outcome TEXT")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE declarations ADD COLUMN formative_constructs TEXT")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute("ALTER TABLE declarations ADD COLUMN higher_order_constructs TEXT")
        except sqlite3.OperationalError:
            pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_declaration(
    user_id: str,
    measurement_model: Dict[str, Any],
    structural_model: Dict[str, Any],
    label: Optional[str] = None,
    notes: Optional[str] = None,
    expected_outcome: Optional[str] = None,
    formative_constructs: Optional[List[str]] = None,
    higher_order_constructs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    L0: declare the theory BEFORE running analysis. The returned
    created_at timestamp is the confirmatory/exploratory dividing line.

    expected_outcome is the researcher's own free-text description of what
    result they expect/are trying to show -- it exists ONLY so the chat
    assistant can note whether a result confirms or contradicts it when
    explaining numbers that are already final. It must never be read by
    anything that decides what to search, drop, or recompute (optimize_unified,
    optimize_structural_path, rerun_optimization, calc_bootstrapping) --
    doing so would let "what the user wants" bias which samples get
    scrutinized, which is the exact p-hacking risk the L1 data-quality gate
    and the confirmatory/exploratory timestamp above exist to prevent.

    formative_constructs names constructs whose items are causes of the
    construct, not effects of it -- AVE/Cronbach's alpha are meaningless for
    them (see optimize_measurement's formative_constructs param). This is
    purely a declaration of measurement theory, same spirit as
    measurement_model/structural_model above.

    higher_order_constructs is {name: {"dimensions": [first-order construct
    names...], "formative": bool}} -- a second-order construct built from
    other, already-declared first-order constructs (see run_seminr's
    higher_order param). Also purely a measurement-theory declaration.
    """
    created_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO declarations (user_id, created_at, label, measurement_model, structural_model, notes, expected_outcome, formative_constructs, higher_order_constructs) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, created_at, label,
                json.dumps(measurement_model, ensure_ascii=False),
                json.dumps(structural_model, ensure_ascii=False),
                notes, expected_outcome,
                json.dumps(formative_constructs, ensure_ascii=False) if formative_constructs else None,
                json.dumps(higher_order_constructs, ensure_ascii=False) if higher_order_constructs else None,
            ),
        )
        decl_id = cur.lastrowid
    return {
        "id": decl_id, "user_id": user_id, "created_at": created_at, "label": label,
        "measurement_model": measurement_model, "structural_model": structural_model, "notes": notes,
        "expected_outcome": expected_outcome, "formative_constructs": formative_constructs or [],
        "higher_order_constructs": higher_order_constructs or {},
    }


def get_declaration(declaration_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM declarations WHERE id = ?", (declaration_id,)).fetchone()
    return _declaration_row_to_dict(row) if row is not None else None


def _declaration_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    keys = row.keys()
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "created_at": row["created_at"],
        "label": row["label"],
        "measurement_model": json.loads(row["measurement_model"]),
        "structural_model": json.loads(row["structural_model"]),
        "notes": row["notes"],
        # A row read before init_db()'s ALTER TABLE ran on an old DB
        # wouldn't have this column -- default to None rather than KeyError.
        "expected_outcome": row["expected_outcome"] if "expected_outcome" in keys else None,
        "formative_constructs": (
            json.loads(row["formative_constructs"])
            if "formative_constructs" in keys and row["formative_constructs"]
            else []
        ),
        "higher_order_constructs": (
            json.loads(row["higher_order_constructs"])
            if "higher_order_constructs" in keys and row["higher_order_constructs"]
            else {}
        ),
    }


def record_dataset(
    user_id: str,
    df,
    filename: Optional[str] = None,
    declaration_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Content-hash the uploaded data and store one immutable row per version."""
    file_hash = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
    uploaded_at = _now()
    columns = list(df.columns)
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO datasets (user_id, declaration_id, uploaded_at, filename, row_count, column_count, file_hash, columns) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, declaration_id, uploaded_at, filename,
                int(len(df)), int(len(columns)), file_hash,
                json.dumps(columns, ensure_ascii=False),
            ),
        )
        dataset_id = cur.lastrowid
    return {
        "id": dataset_id, "user_id": user_id, "declaration_id": declaration_id, "uploaded_at": uploaded_at,
        "filename": filename, "row_count": int(len(df)), "column_count": len(columns), "file_hash": file_hash,
    }


def log_action(
    user_id: str,
    action: str,
    dataset_id: Optional[int] = None,
    declaration_id: Optional[int] = None,
    request_params: Optional[Dict[str, Any]] = None,
    result_summary: Optional[Dict[str, Any]] = None,
    is_exploratory: bool = False,
) -> int:
    """Insert one immutable audit row. Never UPDATE/DELETE audit_log rows."""
    created_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO audit_log (user_id, dataset_id, declaration_id, action, created_at, request_params, result_summary, is_exploratory) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, dataset_id, declaration_id, action, created_at,
                json.dumps(request_params, ensure_ascii=False, default=str) if request_params is not None else None,
                json.dumps(result_summary, ensure_ascii=False, default=str) if result_summary is not None else None,
                1 if is_exploratory else 0,
            ),
        )
        return cur.lastrowid


def get_audit_entry(entry_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM audit_log WHERE id = ?", (entry_id,)).fetchone()
    return _audit_row_to_dict(row) if row is not None else None


def get_audit_history(user_id: str, dataset_id: Optional[int] = None, limit: int = 200) -> List[Dict[str, Any]]:
    query = "SELECT * FROM audit_log WHERE user_id = ?"
    params: List[Any] = [user_id]
    if dataset_id is not None:
        query += " AND dataset_id = ?"
        params.append(dataset_id)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_audit_row_to_dict(r) for r in rows]


def get_audit_by_action(action: str, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every row of one action, oldest first (experiment-log export)."""
    query, params = "SELECT * FROM audit_log WHERE action = ?", [action]
    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)
    with _connect() as conn:
        rows = conn.execute(query + " ORDER BY id ASC", params).fetchall()
    return [_audit_row_to_dict(r) for r in rows]


def _audit_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "dataset_id": row["dataset_id"],
        "declaration_id": row["declaration_id"],
        "action": row["action"],
        "created_at": row["created_at"],
        "request_params": json.loads(row["request_params"]) if row["request_params"] else None,
        "result_summary": json.loads(row["result_summary"]) if row["result_summary"] else None,
        "is_exploratory": bool(row["is_exploratory"]),
    }


def create_optimization_session(
    user_id: str,
    dataset_id: Optional[int],
    declaration_id: Optional[int],
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    created_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO optimization_sessions (user_id, dataset_id, declaration_id, created_at, snapshot) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, dataset_id, declaration_id, created_at, json.dumps(snapshot, ensure_ascii=False, default=str)),
        )
    return {"id": cur.lastrowid, "user_id": user_id, "dataset_id": dataset_id,
            "declaration_id": declaration_id, "created_at": created_at, "snapshot": snapshot}


def get_optimization_session(session_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM optimization_sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "user_id": row["user_id"], "dataset_id": row["dataset_id"],
            "declaration_id": row["declaration_id"], "created_at": row["created_at"],
            "snapshot": json.loads(row["snapshot"])}


def add_optimization_message(session_id: int, role: str, content: str) -> Dict[str, Any]:
    created_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO optimization_messages (optimization_session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, created_at),
        )
    return {"id": cur.lastrowid, "role": role, "content": content, "created_at": created_at}


def list_optimization_messages(session_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM optimization_messages WHERE optimization_session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    return [{"id": r["id"], "role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in rows]


def create_optimization_scenario(session_id: int, label: str, constraints: Dict[str, Any]) -> Dict[str, Any]:
    created_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO optimization_scenarios (optimization_session_id, created_at, label, constraints, status) "
            "VALUES (?, ?, ?, ?, 'draft')",
            (session_id, created_at, label, json.dumps(constraints, ensure_ascii=False, default=str)),
        )
    return {"id": cur.lastrowid, "optimization_session_id": session_id, "created_at": created_at,
            "label": label, "constraints": constraints, "result": None, "status": "draft"}


def save_optimization_scenario_result(scenario_id: int, result: Dict[str, Any], status: str = "simulated") -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE optimization_scenarios SET result = ?, status = ? WHERE id = ?",
            (json.dumps(result, ensure_ascii=False, default=str), status, scenario_id),
        )


def get_optimization_scenario(scenario_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM optimization_scenarios WHERE id = ?", (scenario_id,)).fetchone()
    return _optimization_scenario_row(row) if row is not None else None


def list_optimization_scenarios(session_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM optimization_scenarios WHERE optimization_session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    return [_optimization_scenario_row(row) for row in rows]


def _optimization_scenario_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {"id": row["id"], "optimization_session_id": row["optimization_session_id"],
            "created_at": row["created_at"], "label": row["label"],
            "constraints": json.loads(row["constraints"]),
            "result": json.loads(row["result"]) if row["result"] else None, "status": row["status"]}


def create_reference_document(
    user_id: str,
    declaration_id: Optional[int],
    filename: Optional[str],
    extracted_text: str,
    user_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Store one uploaded piece of literature (theory/scale source) the
    researcher designed the questionnaire against. Immutable, append-only --
    a re-upload of the same or a revised file is a new row, never an update."""
    file_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
    uploaded_at = _now()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO reference_documents (user_id, declaration_id, uploaded_at, filename, extracted_text, user_note, file_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, declaration_id, uploaded_at, filename, extracted_text, user_note, file_hash),
        )
        doc_id = cur.lastrowid
    return {
        "id": doc_id, "user_id": user_id, "declaration_id": declaration_id, "uploaded_at": uploaded_at,
        "filename": filename, "user_note": user_note, "file_hash": file_hash,
        "text_length": len(extracted_text),
    }


def record_reference_document_removal(document_id: int, declaration_id: int, user_id: str) -> Optional[Dict[str, Any]]:
    """Take one document of this declaration off the list and out of search,
    by appending a removal record. Returns the document's metadata, or None
    when there's no such (not yet removed) document under this declaration --
    so a session can never remove another declaration's (another user's) file."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, filename, file_hash FROM reference_documents WHERE id = ? AND declaration_id = ? "
            "AND id NOT IN (SELECT document_id FROM reference_document_removals)",
            (document_id, declaration_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "INSERT INTO reference_document_removals (document_id, declaration_id, user_id, removed_at) VALUES (?, ?, ?, ?)",
            (document_id, declaration_id, user_id, _now()),
        )
    return dict(row)


def list_reference_documents(declaration_id: int) -> List[Dict[str, Any]]:
    """Metadata only (no extracted_text) -- for showing what's on file, not for search."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, user_id, declaration_id, uploaded_at, filename, user_note, file_hash, length(extracted_text) as text_length "
            "FROM reference_documents WHERE declaration_id = ? "
            "AND id NOT IN (SELECT document_id FROM reference_document_removals) ORDER BY id",
            (declaration_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def search_reference_documents(declaration_id: int, query: str, context_chars: int = 400) -> List[Dict[str, Any]]:
    """
    Plain case-insensitive keyword search over stored literature text --
    no embeddings/vector store. A thesis typically cites a handful of scale-
    source papers, not a corpus, so keyword search is enough; this matches
    the rest of the codebase's preference for simple heuristics over ML
    machinery (L1's multi-signal rules, L4's greedy search).

    The query is split on whitespace/commas into terms. It used to be
    matched as one literal substring, so an LLM query like
    "facilitating conditions attitude negative" found nothing even though
    the manuscript discusses exactly that. Each hit of any term becomes a
    candidate window; windows are ranked by how many distinct terms they
    contain (then by position), overlapping windows are dropped, and at
    most 10 are returned. A single-term query behaves as before.

    Returns one entry per match with a text window around the hit so the
    caller (the LLM) can quote real wording instead of paraphrasing from
    memory.
    """
    if not query or not query.strip():
        return []
    terms = [t for t in re.split(r"[\s,，、;；]+", query.strip().lower()) if t]
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, filename, user_note, extracted_text FROM reference_documents "
            "WHERE declaration_id = ? AND id NOT IN (SELECT document_id FROM reference_document_removals)",
            (declaration_id,),
        ).fetchall()

    candidates = []
    for row in rows:
        # Some PDFs' text layer puts a line break after every word (seen on a
        # Word-exported manuscript): excerpts rendered one word per line, and
        # a phrase split across lines could never match. Collapse all runs of
        # whitespace before searching so excerpts come back as clean prose.
        # PDF pages are stored separated by a form feed (upload_reference_
        # document); keep track of where each page starts in the collapsed
        # text so every passage can say which PDF page it came from. Documents
        # uploaded before that (or plain text) have no page information.
        raw_pages = (row["extracted_text"] or "").split("\f")
        page_starts, parts, pos = [], [], 0
        for page_text in raw_pages:
            cleaned = re.sub(r"\s+", " ", page_text).strip()
            page_starts.append(pos)
            parts.append(cleaned)
            pos += len(cleaned) + 1
        text = " ".join(parts)
        has_pages = len(raw_pages) > 1
        haystack = text.lower()
        for term in terms:
            start = 0
            while True:
                idx = haystack.find(term, start)
                if idx == -1:
                    break
                window_start = max(0, idx - context_chars // 2)
                window_end = min(len(text), idx + len(term) + context_chars // 2)
                window = haystack[window_start:window_end]
                matched = [t for t in terms if t in window]
                page = bisect.bisect_right(page_starts, idx) if has_pages else None
                candidates.append((len(matched), row["id"], window_start, window_end, matched, row, text, page))
                start = idx + len(term)

    # With several keywords, a passage matching only one of them is usually
    # off-topic (live: a query about social influence surfaced an effort-
    # expectancy passage that was then cited for the wrong claim).
    min_terms = 2 if len(set(terms)) >= 2 else 1
    candidates = [c for c in candidates if c[0] >= min_terms]
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    matches: List[Dict[str, Any]] = []
    taken: Dict[int, List[tuple]] = {}
    for score, doc_id, ws, we, matched, row, text, page in candidates:
        if any(ws < te and we > ts for ts, te in taken.get(doc_id, [])):
            continue
        taken.setdefault(doc_id, []).append((ws, we))
        matches.append({
            "document_id": doc_id,
            "filename": row["filename"],
            "user_note": row["user_note"],
            "matched_terms": matched,
            "page": page,
            "excerpt": text[ws:we].strip(),
        })
        if len(matches) >= 10:  # cap so one very repetitive document can't flood the LLM's context
            break
    return matches
