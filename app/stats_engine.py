# -*- coding: utf-8 -*-
"""
Survey Analysis Assistant — Statistics Engine
PLS-SEM computation + AI Optimization Engine (Two-Tier Loop)
"""

import os
import re
import pandas as pd
import numpy as np
import statsmodels.api as sm
import scipy.stats as stats
import pingouin as pg
from factor_analyzer import FactorAnalyzer
from statsmodels.stats.outliers_influence import variance_inflation_factor
from typing import Any, Dict, List, Tuple, Optional


# ─────────────────────────────────────────────
# PHASE 0: Data Ingestion
# ─────────────────────────────────────────────

# pandas renames a repeated header "Q" to "Q.1", "Q.2"... -- Google Forms
# exports one column per question, so a question asked again for another
# video/condition arrives this way.
_PANDAS_DUP_SUFFIX = re.compile(r"^(.*)\.(\d+)$")

_DEMOGRAPHIC_WORDS = re.compile(
    r"性別|年齡|年紀|歲|教育|學歷|收入|所得|薪資|職業|職稱|職級|年級|科系|婚姻|居住|地區|縣市|年資|族群|宗教|"
    r"gender|sex|age|education|income|occupation|job|grade|marital|region",
    re.IGNORECASE,
)


# Short labels for a variable rather than a statement (資訊背景調查, 公司員工數).
_LABEL_ENDINGS = re.compile(r"(調查|人數|員工數|次數|秒數|數|程度|類別|別|時間|代碼|編號|id)$", re.IGNORECASE)


def repeated_question_groups(columns) -> Dict[str, List[str]]:
    """{question text: [its columns]} for questions that appear more than
    once (pandas suffixed the copies with .1, .2...)."""
    names = [str(c) for c in columns]
    present = set(names)
    groups: Dict[str, List[str]] = {}
    for col in names:
        m = _PANDAS_DUP_SUFFIX.match(col)
        if m and m.group(1) in present:
            groups.setdefault(m.group(1), [m.group(1)]).append(col)
    return groups


_ID_NAMES = re.compile(r"(^|_)(id|ip)$|編號|序號|hash|ip紀錄|ip位址|email|電子郵件|姓名|電話", re.IGNORECASE)


def is_timestamp_column(series: pd.Series, name: str) -> bool:
    """Submission time or a record identifier (IP, hash, member number): kept
    in the data but neither an item nor a demographic -- listed as one, it
    put one row per respondent into the sample profile."""
    if pd.api.types.is_datetime64_any_dtype(series) or str(name).strip().lower() in ("時間戳記", "timestamp", "時間", "填答時間戳記"):
        return True
    if _ID_NAMES.search(str(name).strip()):
        return True
    values = series.dropna()
    return (not pd.api.types.is_numeric_dtype(series) and len(values) >= 20
            and values.astype(str).nunique() >= 0.9 * len(values))


_OPTION_ALIASES = {"yt": "youtube", "ytshorts": "youtubeshorts", "tiktok": "tiktok抖音", "抖音": "tiktok抖音", "脆": "threads"}


def _option_key(option: str) -> str:
    """Spelling-insensitive key: YouTube / Youtube / youtube / YT are one option."""
    key = re.sub(r"\s+", "", option).casefold()
    return _OPTION_ALIASES.get(key, key)


def _split_options(answer: str) -> List[str]:
    # ", " joins the chosen options; a typed-in 「其他」 answer often uses 、
    return [p.strip() for chunk in str(answer).split(", ") for p in chunk.split("、") if p.strip()]


def multi_select_counts(series: pd.Series) -> Optional[List[Tuple[str, int]]]:
    """[(option, respondents who chose it)] for a check-box question exported
    as one text column ("IG, 小紅書, FB"), most chosen first, or None. Google
    Forms joins the chosen options with ", "; a column counts when at least
    15% of answers hold more than one option and the parts also occur on
    their own. Spellings of one option are merged under its most common one."""
    values = series.dropna().astype(str)
    if values.empty or pd.api.types.is_numeric_dtype(series):
        return None
    joined = values[values.str.contains(", ", regex=False)]
    if len(joined) < max(3, 0.15 * len(values)):
        return None
    singles = {_option_key(v) for v in values[~values.str.contains(", ", regex=False)]}
    per_answer = [{_option_key(p): p for p in _split_options(v)} for v in values]
    if not singles & {k for answer in per_answer for k in answer}:
        return None
    counts: Dict[str, int] = {}
    spellings: Dict[str, Dict[str, int]] = {}
    for answer in per_answer:
        for key, spelling in answer.items():
            counts[key] = counts.get(key, 0) + 1
            spellings.setdefault(key, {})[spelling] = spellings.setdefault(key, {}).get(spelling, 0) + 1
    display = {k: max(sp.items(), key=lambda kv: kv[1])[0] for k, sp in spellings.items()}
    return sorted(((display[k], n) for k, n in counts.items()), key=lambda kv: -kv[1])


def multi_select_options(series: pd.Series) -> Optional[List[str]]:
    counts = multi_select_counts(series)
    return [o for o, _ in counts] if counts else None


# The number may be followed by a separator before its label: 「5.有點同意」
# (a Google Forms / SurveyCake export), 「5、有點同意」, 「5) 有點同意」.
# The label still can't start with a digit, so 3.5 and 1-3 stay numbers/ranges.
_SCALE_LABEL = re.compile(r"^\s*(\d{1,2})\s*(?:[.．、:：)）\-－]\s*)?([^\d\s\-~～–.、,].*)?$")
_UNIT_WORDS = re.compile(r"小時|分鐘|次|歲|元|年|個月|天|人|萬")


def scale_text_to_number(series: pd.Series, known_labels: Optional[Dict[int, set]] = None) -> Optional[pd.Series]:
    """Numbers for a rating answered as "number + label" (「1非常不同意」,
    「3 一般」), or None. Every answer has to look like that, each number
    has one label, the numbers run 1..k (or 0..k) with at least 3 points,
    and the labels aren't units (「6小時以上」 is a range, not a rating).

    known_labels: number -> labels already seen in other columns of the same
    file. An item nobody answered 1 on (「2.不同意」…「7.非常同意」) uses the
    same scale as its neighbours, so matching labels are enough there."""
    if pd.api.types.is_numeric_dtype(series):
        return None
    values = series.dropna().astype(str)
    if values.empty:
        return None
    parsed = values.str.extract(_SCALE_LABEL)
    if parsed[0].isna().any():
        return None
    labels = parsed[1].fillna("").str.strip()
    if labels.str.contains(_UNIT_WORDS).any():
        return None
    numbers = parsed[0].astype(int)
    pairs = pd.DataFrame({"n": numbers, "label": labels}).drop_duplicates()
    if pairs.groupby("n")["label"].nunique().max() > 1:
        return None
    same_scale = bool(known_labels) and all(lab and lab in known_labels.get(n, set())
                                            for n, lab in zip(pairs["n"], pairs["label"]))
    points = sorted(numbers.unique())
    if not same_scale and (numbers.nunique() < 3 or points[0] not in (0, 1) or points[-1] > 10):
        return None
    out = pd.Series(np.nan, index=series.index)
    out[values.index] = numbers.values
    return out


_NUMBER_WITH_UNIT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(歲|岁|years?(?: old)?|yrs?)?\s*$", re.IGNORECASE)


def number_with_unit(series: pd.Series) -> Optional[pd.Series]:
    """Numbers for a text column whose every answer is a number, some with
    an age unit typed after it (「20歲」), or None."""
    if pd.api.types.is_numeric_dtype(series):
        return None
    values = series.dropna().astype(str)
    if values.empty:
        return None
    parsed = values.str.extract(_NUMBER_WITH_UNIT)
    if parsed[0].isna().any() or parsed[1].isna().all():
        return None
    out = pd.Series(np.nan, index=series.index)
    out[values.index] = parsed[0].astype(float).values
    return out


def looks_like_rating_item(series: pd.Series, name: str) -> bool:
    """A single column that is probably a questionnaire item (a statement
    rated 1-5/1-7...), not a demographic: whole numbers within 1-10 with at
    least 3 distinct answers, and a header that reads like a question
    rather than a short label such as 性別 or 教育程度. Live, 17 rating items
    of a Google Forms export were listed as coded demographics."""
    name = str(name).strip()
    if len(name) < 6 or _DEMOGRAPHIC_WORDS.search(name) or _LABEL_ENDINGS.search(name):
        return False
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty or values.nunique() < 3 or not (values % 1 == 0).all():
        return False
    return values.min() >= 1 and values.max() <= 10


def _parse_structural_sheet(sm_df: pd.DataFrame) -> Optional[Dict[str, List[str]]]:
    """
    Parse a "structural_model" Excel sheet: one row per (dependent,
    independent) pair, columns named `dependent` / `independent`
    (case-insensitive). Multiple rows with the same dependent accumulate
    into that dependent's independent list -- same merge-not-overwrite
    rule as the text-line declaration format elsewhere in this app.
    """
    cols = {str(c).strip().lower(): c for c in sm_df.columns}
    dep_col, indep_col = cols.get("dependent"), cols.get("independent")
    if not dep_col or not indep_col:
        return None

    structural_model: Dict[str, List[str]] = {}
    for _, row in sm_df.iterrows():
        dep = str(row[dep_col]).strip()
        indep = str(row[indep_col]).strip()
        if not dep or not indep or dep.lower() == "nan" or indep.lower() == "nan":
            continue
        existing = structural_model.setdefault(dep, [])
        if indep not in existing:
            existing.append(indep)

    return structural_model or None


def load_data(filepath: str) -> Tuple[pd.DataFrame, Dict[str, List[str]], Optional[Dict[str, List[str]]], List[str], int]:
    """
    Load Excel/CSV and auto-detect construct dictionary from column names.

    If the file is an .xlsx workbook with a second sheet named
    "structural_model" (case-insensitive), also parse that sheet into a
    structural_model dict -- see _parse_structural_sheet() for the
    expected columns. Structural paths are a researcher's theoretical
    hypothesis, not something derivable from response data, so this is
    the one exception to "auto-detect from the data": it only works
    because the researcher explicitly wrote it into a second sheet of the
    same file, not because it was inferred from respondents' answers.
    CSV files and single-sheet Excel files simply return None here.

    Returns (df, construct_dict, structural_model, demographic_columns,
    rows_dropped_for_missing). demographic_columns holds column names that
    never grouped with a sibling (single-item "constructs" like a Gender or
    Age column) -- see the split below for why these must not be treated as
    latent constructs needing reliability/AVE. rows_dropped_for_missing is
    how many respondent rows the missing-value dropna() below removed, so
    callers can tell the user their effective N shrank instead of it
    happening silently.
    """
    # latin1/cp1252 are single-byte codecs that map every byte 0-255 to some
    # character, so they NEVER raise UnicodeDecodeError -- they must come
    # last, or a real multi-byte encoding (big5, used by Traditional Chinese
    # questionnaires exported from a zh-TW Windows/Excel install) never gets
    # a chance to run: the loop below "succeeds" on the byte-preserving but
    # wrong latin1 decode first and returns silently mojibake'd column names
    # (caught via Dataset_1.csv, a real big5-encoded dataset).
    encodings = ["utf-8-sig", "utf-8", "big5", "cp1252", "latin1"]
    df = None
    last_err = None
    for enc in encodings:
        try:
            if filepath.endswith(".csv"):
                df = pd.read_csv(filepath, encoding=enc)
            else:
                df = pd.read_excel(filepath)
            break
        except Exception as e:
            last_err = e
    if df is None:
        raise last_err or RuntimeError("無法讀取檔案")

    # Trim header text to avoid BOM/spaces breaking construct detection
    df.columns = [str(c).strip() for c in df.columns]

    # 「1非常不同意」「3 一般」: a rating answered with its label attached;
    # 「20歲」 next to plain 21, 19...: one typed unit made age a text column
    # whose sample profile listed every age as its own category.
    text_scale_columns, scale_labels, unconverted = [], {}, []
    for col in df.columns:
        converted = scale_text_to_number(df[col])
        if converted is not None:
            text_scale_columns.append(col)
            parsed = df[col].dropna().astype(str).str.extract(_SCALE_LABEL)
            for n, lab in zip(parsed[0].astype(int), parsed[1].fillna("").str.strip()):
                scale_labels.setdefault(n, set()).add(lab)
        else:
            converted = number_with_unit(df[col])
            if converted is None:
                unconverted.append(col)
        if converted is not None:
            df[col] = converted
    # Second pass: an item that skips the bottom of the scale (nobody chose
    # 「1.非常不同意」) but uses the labels the other items use.
    for col in unconverted if scale_labels else []:
        converted = scale_text_to_number(df[col], known_labels=scale_labels)
        if converted is not None:
            df[col] = converted
            text_scale_columns.append(col)
    text_scale_columns.sort(key=list(df.columns).index)

    # Auto-detect construct dict from "ConstructName - ItemLabel" headers
    construct_dict: Dict[str, List[str]] = {}
    plain_items: Dict[str, List[str]] = {}

    # Neither a construct nor a demographic: the submission time, and copies
    # of a repeated question (grouping "Q.1", "Q.2" by their digit-stripped
    # prefix made one bogus construct out of three videos' answers while the
    # first video's column, which has no suffix, went to the demographics).
    repeated = {c for cols in repeated_question_groups(df.columns).values() for c in cols}
    timestamps = {c for c in df.columns if is_timestamp_column(df[c], c)}

    for col in df.columns:
        if col in timestamps:
            continue
        if " - " in col:
            construct = col.split(" - ")[0].strip()
            construct_dict.setdefault(construct, []).append(col)
        elif col in repeated:
            plain_items.setdefault(col, []).append(col)
        else:
            # Try prefix matching: TR1 → TR, PE1 → PE, etc.
            prefix = ''.join(c for c in col if not c.isdigit())
            if prefix:
                plain_items.setdefault(prefix, []).append(col)

    # Merge, not replace-if-empty: a real file commonly mixes both styles
    # (item columns using "Construct - Item" labels, demographic/control
    # columns as plain single words with no digits to strip) -- treating
    # them as alternatives meant a plain column silently vanished from
    # both construct_dict and demographic_columns whenever the file had
    # ANY " - " labelled column at all (caught via Dataset_1.csv, which
    # is exactly this mixed shape).
    for prefix, cols in plain_items.items():
        construct_dict.setdefault(prefix, []).extend(cols)

    # A prefix/label that only ever matched one column (e.g. "Gender", which
    # has no digits to strip so it never merges with a sibling column) isn't
    # a latent construct -- it's a standalone demographic/control column.
    # Splitting this out here, at detection time, means every downstream
    # consumer that just reads session["construct_dict"] gets a clean set
    # for free instead of each having to re-derive "is this real" via its
    # own len(items) >= 2 guess (or, as optimize_measurement did, not at all
    # -- see DEVELOPMENT_LOG.md 階段 21 real-data test that caught this).
    demographic_columns: List[str] = []
    for construct in list(construct_dict.keys()):
        items = construct_dict[construct]
        if len(items) < 2:
            # A lone rating item (often a repeated question) is left for the
            # researcher to assign; the upload checks say so.
            demographic_columns.extend(c for c in items if c not in repeated and not looks_like_rating_item(df[c], c)
                                       and df[c].notna().any())
            del construct_dict[construct]

    # Only an empty answer to an item removes the respondent. Every column
    # used to count: a blank in an optional field (備註, IP) removed the
    # whole row, and one real survey file came out with 0 rows.
    analysis_columns = [c for c in df.columns
                        if c not in timestamps and c not in demographic_columns and df[c].notna().any()]
    rows_before = len(df)
    incomplete = df[analysis_columns].isna().any(axis=1) if analysis_columns else pd.Series(False, index=df.index)
    missing_rows = df[incomplete]
    df = df[~incomplete]
    rows_dropped_for_missing = rows_before - len(df)
    # The dropped rows themselves, so the exported "original data" sheet can
    # still list every uploaded row; callers pop this right away.
    df.attrs["missing_rows"] = missing_rows
    # Ratings that were text (「5.有點同意」) and were read as their number,
    # so the upload message can say so; callers pop this too.
    df.attrs["text_scale_columns"] = text_scale_columns

    structural_model = None
    if not filepath.endswith(".csv"):
        try:
            xl = pd.ExcelFile(filepath)
            sheet_lookup = {s.strip().lower(): s for s in xl.sheet_names}
            if "structural_model" in sheet_lookup:
                structural_model = _parse_structural_sheet(xl.parse(sheet_lookup["structural_model"]))
        except Exception:
            structural_model = None

    return df, construct_dict, structural_model, demographic_columns, rows_dropped_for_missing


# ─────────────────────────────────────────────
# PHASE 1A: Reliability (Cronbach's Alpha)
# ─────────────────────────────────────────────

def calc_cronbach(df: pd.DataFrame, items: List[str]) -> dict:
    """Return alpha + 95% CI for a set of items."""
    if len(items) < 2:
        return {"alpha": None, "ci": [None, None], "status": "❌ 題數不足"}
    try:
        alpha, ci = pg.cronbach_alpha(df[items])
        status = "🟢 通過" if alpha >= 0.7 else "🔴 未達標"
        return {"alpha": round(float(alpha), 3), "ci": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "status": status}
    except Exception as e:
        return {"alpha": None, "ci": [None, None], "status": f"❌ 錯誤: {e}"}


# ─────────────────────────────────────────────
# PHASE 1B: Factor Loadings, AVE, CR
# ─────────────────────────────────────────────

def calc_loadings_ave_cr(df: pd.DataFrame, items: List[str]) -> dict:
    """Compute factor loadings, AVE, and CR using EFA (1 factor)."""
    if len(items) < 2:
        return {"loadings": {}, "AVE": None, "CR": None}
    try:
        data = df[items]
        fa = FactorAnalyzer(n_factors=1, rotation=None)
        fa.fit(data)
        raw = fa.loadings_.flatten()

        # Ensure positive loadings (flip if needed)
        if np.mean(raw) < 0:
            raw = -raw

        loadings = {item: round(float(l), 3) for item, l in zip(items, raw)}
        L = np.array(list(loadings.values()))
        ave = float(np.mean(L ** 2))
        cr_num = float(np.sum(L) ** 2)
        cr_den = cr_num + float(np.sum(1 - L ** 2))
        cr = cr_num / cr_den if cr_den > 0 else 0.0

        return {
            "loadings": loadings,
            "AVE": round(ave, 3),
            "CR": round(cr, 3),
            "AVE_status": "🟢 通過" if ave >= 0.5 else "🔴 未達標",
            "CR_status": "🟢 通過" if cr >= 0.7 else "🔴 未達標",
        }
    except Exception as e:
        return {"loadings": {}, "AVE": None, "CR": None, "error": str(e)}


# ─────────────────────────────────────────────
# PHASE 1C: Cross-loadings (PLS-SEM approximation)
# ─────────────────────────────────────────────

def calc_cross_loadings(df: pd.DataFrame, construct_dict: Dict[str, List[str]]) -> dict:
    """Compute cross-loading matrix and diagnose each item."""
    all_items = [item for items in construct_dict.values() for item in items]
    df_items = df[all_items]

    # Latent variable scores = unweighted mean
    latent = pd.DataFrame({c: df[items].mean(axis=1) for c, items in construct_dict.items()})

    matrix = {}
    for item in all_items:
        matrix[item] = {}
        for construct in latent.columns:
            corr = df_items[item].corr(latent[construct])
            matrix[item][construct] = round(float(corr), 3)

    diagnosis = []
    for construct, items in construct_dict.items():
        for item in items:
            row = matrix[item]
            target = row[construct]
            others = {k: v for k, v in row.items() if k != construct}
            max_other = max(others.values()) if others else 0.0
            gap = target - max_other

            if gap < 0:
                status = "🔴 淘汰"
                msg = "此題對其他變數的相關性更高，強烈建議刪除"
            elif gap < 0.10:
                status = "🟡 警告"
                msg = "差距小於 0.10，區辨效度有疑慮"
            else:
                status = "🟢 通過"
                msg = "區辨效度良好"

            short = item.split(" - ")[-1][:20] if " - " in item else item
            diagnosis.append({
                "construct": construct,
                "item": item,
                "item_short": short,
                "target_loading": round(target, 3),
                "max_other_loading": round(max_other, 3),
                "gap": round(gap, 3),
                "status": status,
                "message": msg,
            })

    return {"matrix": matrix, "diagnosis": diagnosis}


def calc_reverse_item_flags(df: pd.DataFrame, construct_dict: Dict[str, List[str]], corrected: bool = False) -> List[dict]:
    """Flag items whose loading/item-total direction opposes construct mean.
    
    Uses:
    1. item ↔ construct-mean correlation < 0  => reverse direction
    2. For latent constructs:
       - compute EFA-1F loading after flipping negative mean-loading cases to positive
       - flag items whose raw signed loading is strongly negative while EFA mean is positive
    """
    flags = []
    latent = {c: items for c, items in construct_dict.items() if len(items) >= 2}
    for construct, items in latent.items():
        try:
            means = pd.DataFrame({"construct_mean": df[items].mean(axis=1)})
            item_flags = []
            for item in items:
                # corrected (the chat assistant): against the mean of the
                # *other* items. Including the item itself pulled US2 (rest
                # r = -.33) up to +.18 with straight-liners in the data.
                rest = [i for i in items if i != item]
                r = df[item].corr(df[rest].mean(axis=1) if corrected else means["construct_mean"])
                r = 0.0 if pd.isna(r) else float(r)
                if r < 0:
                    item_flags.append({
                        "construct": construct,
                        "item": item,
                        "construct_mean_correlation": round(r, 3),
                        "loading_direction": "negative",
                        "reason": "與構面平均分方向相反，建議反向編碼（reverse-code）",
                        "confidence": "high" if abs(r) >= 0.3 else "medium",
                    })
            flags.extend(item_flags)
        except Exception:
            continue
    return flags


def calc_item_stems(construct_dict: Dict[str, List[str]]) -> Dict[str, str]:
    """
    Map item_key -> item wording, for headers of the form
    "Construct - ItemText" (e.g. "信任 - 我相信...是可以信賴的").

    Historically this took split(" - ", 1)[0] -- the CONSTRUCT name half,
    not the item text half -- so every caller (including the LLM
    suggestions prompt) was fed the construct's own name back as its
    "stem" instead of the actual question wording, for every item. Column
    names with no " - " (e.g. "TE1") carry no embedded item text at all,
    so there is nothing to extract for those -- callers should treat a
    missing key here as "no wording available for this item".
    """
    stems: Dict[str, str] = {}
    for items in construct_dict.values():
        for item in items:
            if " - " in item:
                stems[item] = item.split(" - ", 1)[1].strip()
    return stems


# ─────────────────────────────────────────────
# PHASE 2: Bootstrapping (P-value / T-value)
# ─────────────────────────────────────────────

def calc_bootstrapping(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    structural_model: Dict[str, List[str]],
    iterations: int = 500,
    df_override: Optional[pd.DataFrame] = None,
    seed: int = 123,
) -> List[dict]:
    """PLS-SEM style bootstrapping for path significance. Resampling uses a
    fixed seed (the R engine uses seed = 123 too), so the same data and model
    always give the same p values -- unseeded, asking for the same quick
    diagnosis twice gave p = 0.012 and then 0.030 for one path."""
    base_df = df_override if df_override is not None else df
    rng = np.random.default_rng(seed)

    # Build latent scores
    latent = pd.DataFrame({c: base_df[items].mean(axis=1) for c, items in construct_dict.items() if all(i in base_df.columns for i in items)})
    latent_std = (latent - latent.mean()) / latent.std(ddof=0)

    results = []
    for dep, indeps in structural_model.items():
        if dep not in latent_std.columns:
            continue
        valid_indeps = [i for i in indeps if i in latent_std.columns]
        if not valid_indeps:
            continue

        y = latent_std[dep]
        X = latent_std[valid_indeps]

        try:
            orig_model = sm.OLS(y, X).fit()
            orig_betas = orig_model.params
        except Exception:
            continue

        boot_betas = {i: [] for i in valid_indeps}
        for _ in range(iterations):
            idx = rng.choice(latent_std.index, size=len(latent_std), replace=True)
            try:
                m = sm.OLS(latent_std.loc[idx, dep], latent_std.loc[idx, valid_indeps]).fit()
                for i in valid_indeps:
                    boot_betas[i].append(m.params[i])
            except Exception:
                pass

        for indep in valid_indeps:
            O = float(orig_betas[indep])
            M = float(np.mean(boot_betas[indep])) if boot_betas[indep] else 0
            STDEV = float(np.std(boot_betas[indep], ddof=1)) if len(boot_betas[indep]) > 1 else 0
            T = abs(O / STDEV) if STDEV > 0 else 0
            P = float(2 * (1 - stats.norm.cdf(T)))

            if P < 0.05 and T > 1.96:
                direction = "正向" if O > 0 else "負向"
                decision = f"🟢 【成立】{indep} 對 {dep} 有顯著{direction}影響 (β={O:.3f}, P={P:.3f})"
                significant = True
            else:
                decision = f"🔴 【不成立】{indep} 對 {dep} 無顯著影響 (P={P:.3f})"
                significant = False

            results.append({
                "path": f"{indep} → {dep}",
                "dependent": dep,
                "independent": indep,
                "beta": round(O, 3),
                "sample_mean": round(M, 3),
                "stdev": round(STDEV, 3),
                "t_stat": round(T, 3),
                "p_value": round(P, 3),
                "significant": significant,
                "decision": decision,
            })

    return results


# ─────────────────────────────────────────────
# OPTIMIZATION ENGINE — TIER 1
# Measurement Model Auto-Fix (Greedy AVE optimizer)
# ─────────────────────────────────────────────

def optimize_measurement(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    structural_model: Optional[Dict[str, List[str]]] = None,
    formative_constructs: Optional[set] = None,
) -> dict:
    """
    Greedy algorithm:
    1. Flag items with loading < 0.7 as candidates for removal.
    2. For constructs with AVE < 0.5, iteratively remove the lowest-loading item
       until AVE >= 0.5 or only 2 items remain, preferring to remove flagged
       low-loading items first.
    Returns before/after construct dicts and per-construct change log.

    A construct with fewer than 2 items can't have AVE/reliability computed
    (both are undefined for a single item) and is skipped rather than judged
    -- callers upstream (load_data) already route genuine demographic/control
    columns away from construct_dict, but a caller can still hand this
    function a raw dict containing one (e.g. a manually-typed construct_dict
    body param), or a legitimate PLS-SEM single-indicator construct the
    researcher declared in structural_model. Either way this must not be
    silently dropped from the returned dict (a downstream structural_model
    path referencing it would then vanish with no error) or count as a
    Stage-A failure -- it's logged with its own action and passed through
    unchanged instead.

    formative_constructs names constructs whose items CAUSE the construct
    rather than reflect it (e.g. socioeconomic status formed by education +
    income + occupation) -- AVE and Cronbach's alpha assume the opposite
    causal direction (item correlations reflecting a shared common factor)
    and are methodologically meaningless here, not just inapplicable the way
    they are for a single item. These are skipped the same way, with their
    own log action, rather than judged by the wrong criteria. Formative
    validity (outer weight significance, indicator VIF) is a genuinely
    different set of statistics computed only by run_seminr_validation
    (phase 6 of the roadmap) -- this fast Python path has no equivalent, so
    it can only skip, not substitute a formative-appropriate check.
    """
    referenced = set()
    if structural_model:
        referenced = set(structural_model.keys()) | {v for vs in structural_model.values() for v in vs}
    formative_constructs = formative_constructs or set()

    log = []
    before_dict = {k: v[:] for k, v in construct_dict.items()}
    after_dict = {}

    for construct, items in construct_dict.items():
        if construct in formative_constructs:
            after_dict[construct] = items[:]
            log.append({
                "construct": construct, "action": "⚪ 形成性構面（不適用 AVE/信度判準）",
                "detail": "此構面宣告為形成性，題項是構面的成因而非效果，AVE/Cronbach's α 不適用；"
                          "請改用 run_seminr_validation 取得外部權重顯著性與題項 VIF。",
                "removed_items": [], "final_items": items[:], "final_ave": None,
                "before_ave": None, "after_ave": None, "low_loading_items": [], "suggestion": None,
            })
            continue
        if len(items) < 2:
            after_dict[construct] = items[:]
            if construct in referenced:
                log.append({
                    "construct": construct, "action": "⚪ 單一指標構面",
                    "detail": "PLS-SEM 單一指標構面慣例上不需要信效度檢驗，已在結構模型中原樣保留。",
                    "removed_items": [], "final_items": items[:], "final_ave": None,
                    "before_ave": None, "after_ave": None, "low_loading_items": [], "suggestion": None,
                })
            else:
                log.append({
                    "construct": construct, "action": "⚪ 略過（非測量構面）",
                    "detail": "單一題項，非潛在構面（例如人口統計/控制欄位），不檢驗信效度。",
                    "removed_items": [], "final_items": items[:], "final_ave": None,
                    "before_ave": None, "after_ave": None, "low_loading_items": [], "suggestion": None,
                })
            continue

        current_items = items.copy()
        removed = []
        initial_result = calc_loadings_ave_cr(df, current_items) if current_items else {}
        initial_ave = initial_result.get("AVE")
        initial_loadings = initial_result.get("loadings", {})
        low_loading_items = [it for it in current_items if initial_loadings.get(it, 1.0) < 0.7]

        if not current_items:
            log.append({
                "construct": construct,
                "action": "❌ 計算錯誤",
                "detail": "無題項",
                "removed_items": [],
                "final_items": [],
                "final_ave": None,
                "before_ave": None,
                "after_ave": None,
                "low_loading_items": [],
                "suggestion": "請補齊題項",
            })
            after_dict[construct] = current_items
            continue

        final_action = "達標"
        final_detail = f"AVE = {initial_ave} ✅"
        before_ave = initial_ave
        after_ave = initial_ave

        if initial_ave is None:
            final_action = "❌ 計算錯誤"
            final_detail = "無法計算 AVE，請檢查資料"
        elif initial_ave < 0.5:
            final_detail = f"初始 AVE = {initial_ave}，開始刪題"
            while True:
                result = calc_loadings_ave_cr(df, current_items)
                ave = result.get("AVE")
                loadings = result.get("loadings", {})

                if ave is None:
                    final_action = "❌ 計算錯誤"
                    final_detail = "無法計算 AVE，請檢查資料"
                    break
                if ave >= 0.5:
                    final_action = "刪除題項後達標" if removed else "達標"
                    final_detail = f"AVE = {ave} ✅"
                    after_ave = ave
                    break
                if len(current_items) <= 2:
                    final_action = "⚠️ 無可救藥"
                    final_detail = f"刪至剩 2 題，AVE = {ave} 仍未達標。建議整併或刪除此變數。"
                    after_ave = ave
                    break

                candidates = [it for it in current_items if loadings.get(it, 1.0) < 0.7]
                if not candidates:
                    candidates = current_items
                worst = min(candidates, key=lambda k: loadings[k])
                worst_val = loadings[worst]
                current_items.remove(worst)
                removed.append(worst)
                new_result = calc_loadings_ave_cr(df, current_items)
                new_ave = new_result.get("AVE", ave)
                after_ave = new_ave
                final_detail = f"刪除 {worst} (Loading={worst_val}) → AVE 從 {initial_ave if not removed else after_ave} → {new_ave}"

        suggestion_parts = []
        if low_loading_items:
            suggestion_parts.append(f"建議優先檢視低 loading 題項：{', '.join(low_loading_items)}")
        if removed:
            suggestion_parts.append(f"建議刪除題項：{', '.join(removed)}")
        if not suggestion_parts and final_action == "達標":
            suggestion_parts.append("目前題項符合建議，建議保留")

        log.append({
            "construct": construct,
            "action": final_action,
            "detail": final_detail,
            "removed_items": removed,
            "final_items": current_items,
            "final_ave": after_ave,
            "before_ave": before_ave,
            "after_ave": after_ave,
            "low_loading_items": low_loading_items,
            "suggestion": "；".join(suggestion_parts),
        })
        after_dict[construct] = current_items

    return {
        "before_construct_dict": before_dict,
        "after_construct_dict": after_dict,
        "log": log,
        "optimized_construct_dict": after_dict,
    }


# ─────────────────────────────────────────────
# DATA QUALITY LAYER (L1) — Multi-signal careless-responding detection
# See ARCHITECTURE.md L1 / Curran (2016): no single indicator (e.g. Mahalanobis
# distance alone) is trustworthy on its own. This layer only diagnoses and
# labels respondents -- it never deletes anything itself. Whether to act on a
# flag is either a human decision, or (see optimize_structural_path's
# allowed_drop_indices) a hard constraint on what Stage B is allowed to touch.
# ─────────────────────────────────────────────

def _mahalanobis_distances(sub: pd.DataFrame) -> np.ndarray:
    """Squared Mahalanobis distance of each row from the item-set centroid."""
    X = sub.values.astype(float)
    mean = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False)
    # Small ridge regularization guards against a near-singular covariance
    # matrix, which is common when items within a construct are highly
    # correlated (as they should be for a valid measurement model).
    p = cov.shape[0]
    reg = (1e-6 * np.trace(cov) / p) if p > 0 else 1e-6
    inv_cov = np.linalg.inv(cov + reg * np.eye(p))
    diff = X - mean
    return np.einsum("ij,jk,ik->i", diff, inv_cov, diff)


def _longest_run(values: np.ndarray) -> int:
    """Longest run of identical consecutive (non-NaN) values in a 1D array."""
    longest = current = 1
    for i in range(1, len(values)):
        a, b = values[i - 1], values[i]
        same = (a == b) and not (pd.isna(a) or pd.isna(b))
        current = current + 1 if same else 1
        longest = max(longest, current)
    return longest


MIN_ITEMS_STRAIGHT_LINING = 6


# A respondent giving one answer to at least this share of items (but not
# all) is reviewed on that alone, like an all-identical one.
NEARLY_IDENTICAL_SHARE = 0.9
REVERSE_INCONSISTENT_SHARE = 0.7  # with a reverse item answered like its construct


def detect_careless_responses(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    time_column: Optional[str] = None,
    min_signals: int = 2,
    mahalanobis_alpha: float = 0.001,
    irv_percentile: float = 5.0,
    long_string_ratio: float = 0.5,
    fast_response_percentile: float = 5.0,
    merge_straightlining: bool = False,
    reverse_items: Optional[Dict[str, bool]] = None,
) -> dict:
    """
    Multi-signal careless-responding detection:
    - Mahalanobis distance: multivariate outlier on the full item set.
    - IRV (intra-individual response variability): near-zero row-wise SD
      indicates straight-lining.
    - Long-string: longest run of identical consecutive answers.
    - Response time (optional, only if `time_column` is present): unusually
      fast completion.

    A respondent is only "recommended for review" when at least
    `min_signals` independent signals agree -- a single triggered signal is
    not enough (Curran, 2016).

    merge_straightlining (the chat assistant): low IRV and long-string both
    measure straight-lining -- a respondent who picks one option throughout
    trips both, so counting them separately made one behaviour look like two
    independent signals. They become a single "straight_lining" signal, and
    giving the identical answer to every item ("all_identical") is enough on
    its own. Every respondent also gets the underlying values (Mahalanobis
    D², longest run, row SD) so the size of a flag can be judged.
    """
    # dict.fromkeys: an item declared in two constructs is still one answer.
    all_items = list(dict.fromkeys(item for items in construct_dict.values() for item in items if item in df.columns))
    sub = df[all_items].apply(pd.to_numeric, errors="coerce")
    n = len(sub)

    signals: Dict[str, pd.Series] = {}

    d2 = pd.Series(np.nan, index=sub.index)
    threshold = None
    try:
        filled = sub.fillna(sub.mean(numeric_only=True))
        d2 = pd.Series(_mahalanobis_distances(filled), index=sub.index)
        threshold = float(stats.chi2.ppf(1 - mahalanobis_alpha, df=len(all_items)))
        signals["mahalanobis"] = d2 > threshold
    except Exception:
        signals["mahalanobis"] = pd.Series(False, index=sub.index)

    irv = sub.std(axis=1, ddof=0)
    irv_cutoff = np.nanpercentile(irv.dropna(), irv_percentile) if irv.notna().any() else 0.0
    long_string_threshold = max(2, int(len(all_items) * long_string_ratio))
    runs = sub.apply(lambda row: _longest_run(row.values), axis=1)
    all_identical = (irv == 0).fillna(False)
    # Nearly the same answer throughout (the chat assistant): live, after one
    # item was reverse-scored, 6 of 8 respondents who had answered all 49
    # items alike had 48 alike -- no longer "identical", so the same people
    # stopped being flagged just because a column was recoded.
    answered = sub.notna().sum(axis=1)
    modal_share = sub.apply(lambda row: row.value_counts().iloc[0] if row.notna().any() else 0, axis=1) / answered.where(answered > 0, np.nan)
    nearly_identical = ((modal_share >= NEARLY_IDENTICAL_SHARE) & ~all_identical).fillna(False)
    # On a handful of items the same answer throughout is ordinary: live,
    # 3 items flagged 54 of 162 respondents (33%) as "whole questionnaire
    # identical". Below MIN_ITEMS_STRAIGHT_LINING the chat assistant
    # (merge_straightlining) doesn't judge it at all.
    straight_lining_judged = not merge_straightlining or len(all_items) >= MIN_ITEMS_STRAIGHT_LINING
    if not straight_lining_judged:
        all_identical = pd.Series(False, index=sub.index)
        nearly_identical = pd.Series(False, index=sub.index)
        runs = pd.Series(0, index=sub.index)
    elif merge_straightlining:
        signals["straight_lining"] = ((runs >= long_string_threshold) | all_identical | nearly_identical).fillna(False)
    else:
        signals["low_irv"] = (irv <= irv_cutoff).fillna(False)
        signals["long_string"] = runs >= long_string_threshold

    # Reverse-item inconsistency: a reverse-worded item answered exactly like
    # the rest of its construct (read in its raw wording), by someone who
    # gave one answer to most items. On the 2024 FL thesis data, 14 of the
    # 23 respondents the authors removed did this, against 4 of 188 kept.
    # reverse_items: item -> True when the file already reverse-scored it.
    reverse_inconsistent = pd.Series(False, index=sub.index)
    if reverse_items and straight_lining_judged:
        vals = sub.stack()
        lo, hi = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 0.0)
        hits = []
        for item, recoded in reverse_items.items():
            construct = next((c for c, items in construct_dict.items() if item in items), None)
            others = [i for i in (construct_dict.get(construct) or []) if i != item and i in sub.columns]
            if item not in sub.columns or not others:
                continue
            raw = (lo + hi - sub[item]) if recoded else sub[item]
            hits.append(sub[others].eq(raw, axis=0).all(axis=1))
        if hits:
            reverse_inconsistent = (pd.concat(hits, axis=1).any(axis=1) & (modal_share >= REVERSE_INCONSISTENT_SHARE)).fillna(False)
            signals["reverse_inconsistent"] = reverse_inconsistent

    if time_column and time_column in df.columns:
        times = pd.to_numeric(df[time_column], errors="coerce")
        if times.notna().any():
            cutoff = np.nanpercentile(times.dropna(), fast_response_percentile)
            signals["fast_response"] = (times <= cutoff).fillna(False)

    flag_df = pd.DataFrame(signals)
    signal_count = flag_df.sum(axis=1)
    recommend_review = signal_count >= min_signals
    if merge_straightlining:
        recommend_review = recommend_review | all_identical | nearly_identical
    else:
        nearly_identical = pd.Series(False, index=sub.index)

    respondents = []
    for idx in df.index:
        triggered = [s for s in flag_df.columns if bool(flag_df.loc[idx, s])]
        respondents.append({
            "index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
            "signals_triggered": triggered,
            "signal_count": int(signal_count.loc[idx]),
            "recommend_review": bool(recommend_review.loc[idx]),
            "all_identical": bool(all_identical.loc[idx]),
            "nearly_identical": bool(nearly_identical.loc[idx]),
            "values": {
                "mahalanobis_d2": None if pd.isna(d2.loc[idx]) else round(float(d2.loc[idx]), 2),
                "longest_run": int(runs.loc[idx]),
                "irv": None if pd.isna(irv.loc[idx]) else round(float(irv.loc[idx]), 3),
            },
        })

    flagged_indices = [r["index"] for r in respondents if r["recommend_review"]]

    return {
        "signals_used": list(flag_df.columns),
        "min_signals_required": min_signals,
        "total_respondents": n,
        "flagged_count": len(flagged_indices),
        "flagged_indices": flagged_indices,
        "respondents": respondents,
        "signal_counts": {s: int(flag_df[s].sum()) for s in flag_df.columns},
        "all_identical_count": int(all_identical.sum()),
        "nearly_identical_count": int(nearly_identical.sum()),
        "criteria": {
            "method": "merged" if merge_straightlining else "separate",
            "n_items": len(all_items),
            "mahalanobis_alpha": mahalanobis_alpha,
            "mahalanobis_threshold": None if threshold is None else round(threshold, 2),
            "long_string_threshold": long_string_threshold,
            "irv_cutoff": round(float(irv_cutoff), 3),
            "time_column": time_column if "fast_response" in flag_df.columns else None,
            "straight_lining_judged": straight_lining_judged,
            "min_items_straight_lining": MIN_ITEMS_STRAIGHT_LINING,
            "reverse_items": sorted(reverse_items or {}) if "reverse_inconsistent" in flag_df.columns else [],
            "reverse_inconsistent_share": REVERSE_INCONSISTENT_SHARE,
        },
    }


# ─────────────────────────────────────────────
# OPTIMIZATION ENGINE — TIER 2
# Structural Model Auto-Fix (Cook's Distance Targeted Removal)
# ─────────────────────────────────────────────

def optimize_structural_path(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    structural_model: Dict[str, List[str]],
    target_indep: str,
    target_dep: str,
    max_drop_ratio: float = 0.10,
    boot_iterations: int = 300,
    allowed_drop_indices: Optional[List] = None,
) -> dict:
    """
    Cook's Distance targeted outlier removal to achieve significance
    on a specific path with minimum sample deletion.

    allowed_drop_indices: if given, restricts candidate deletions to this
    set of df.index labels (e.g. the L1 data-quality flagged respondents).
    This is what turns "drop whoever has the highest Cook's Distance" into
    "drop whoever has the highest Cook's Distance among samples that also
    have a substantive quality-flag reason" -- see ARCHITECTURE.md L1/L4.
    """
    latent = pd.DataFrame({c: df[items].mean(axis=1) for c, items in construct_dict.items() if all(i in df.columns for i in items)})

    if target_indep not in latent.columns or target_dep not in latent.columns:
        return {"status": "error", "msg": f"變數 '{target_indep}' 或 '{target_dep}' 不存在於潛在變數中"}

    latent_std = (latent - latent.mean()) / latent.std(ddof=0)

    y = latent_std[target_dep]
    X = sm.add_constant(latent_std[target_indep])

    model = sm.OLS(y, X).fit()
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]

    # Rank samples by Cook's Distance (descending = most disruptive first)
    outlier_order = list(np.argsort(cooks_d)[::-1])

    if allowed_drop_indices is not None:
        allowed_set = set(allowed_drop_indices)
        outlier_order = [i for i in outlier_order if df.index[i] in allowed_set]

    max_drop = min(int(len(df) * max_drop_ratio), len(outlier_order))

    if max_drop == 0:
        return {
            "status": "failed",
            "max_drop": 0,
            "drop_log": [],
            "msg": "🔴 沒有樣本同時符合「Cook's Distance 高」與「L1 資料品質標記」兩個條件，無法在有實質理由的前提下刪除任何樣本。",
        }

    drop_log = []

    for drop_count in range(1, max_drop + 1):
        drop_idx = outlier_order[:drop_count]
        clean_df = df.drop(df.index[drop_idx])

        path_results = calc_bootstrapping(clean_df, construct_dict, structural_model, iterations=boot_iterations)
        match = next((r for r in path_results if r["independent"] == target_indep and r["dependent"] == target_dep), None)

        p_val = match["p_value"] if match else 1.0
        t_val = match["t_stat"] if match else 0.0
        beta = match["beta"] if match else 0.0

        drop_log.append({
            "drop_count": drop_count,
            "drop_pct": round(drop_count / len(df) * 100, 1),
            "p_value": round(p_val, 3),
            "t_stat": round(t_val, 3),
            "beta": round(beta, 3),
            "significant": p_val < 0.05,
        })

        if p_val < 0.05:
            dropped_ids = [int(df.index[i]) for i in drop_idx]
            return {
                "status": "success",
                "drop_count": drop_count,
                "drop_pct": round(drop_count / len(df) * 100, 1),
                "dropped_indices": dropped_ids,
                # Each removed respondent's Cook's Distance on this path's
                # regression -- the statistical half of the "statistical +
                # L1 flag" reason, reported in the exported exclusion log.
                "dropped_cooks_d": {int(df.index[i]): round(float(cooks_d[i]), 4) for i in drop_idx},
                "final_p": round(p_val, 3),
                "final_t": round(t_val, 3),
                "final_beta": round(beta, 3),
                "drop_log": drop_log,
                "msg": f"✨ 成功！剔除 {drop_count} 份異常樣本 ({round(drop_count/len(df)*100,1)}%) 後，P={p_val:.3f} < 0.05，假說達到顯著。",
            }

    return {
        "status": "failed",
        "max_drop": max_drop,
        "drop_log": drop_log,
        "msg": f"🔴 已嘗試剔除最高上限 {max_drop} 份樣本 ({round(max_drop/len(df)*100,1)}%)，假說仍未顯著。建議：(1) 納入控制變數 (2) 考慮中介效果 (3) 重新檢視理論架構。",
    }


# ─────────────────────────────────────────────
# OPTIMIZATION ENGINE — UNIFIED (Stage A → Stage B gate)
# See ARCHITECTURE.md 第六節 for the design rationale: measurement-model
# validity must fully pass before any structural-significance search runs,
# and each non-significant path is searched independently (never combined —
# jointly optimizing multiple paths compounds researcher-degrees-of-freedom
# risk and is deliberately out of scope, see ARCHITECTURE.md 第六節末段).
# Construct deletion/merging is never automatic — only ever surfaced as a
# human-reviewed suggestion after Stage B exhausts its sample-drop budget.
# ─────────────────────────────────────────────

def optimize_unified(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    structural_model: Dict[str, List[str]],
    max_drop_ratio: float = 0.10,
    boot_iterations: int = 300,
    require_data_quality_flag: bool = True,
    time_column: Optional[str] = None,
    min_signals: int = 2,
    merge_straightlining: bool = False,
) -> dict:
    """
    Stage A: run optimize_measurement() as a hard gate. If any construct
    can't reach AVE >= 0.5 within the greedy item-deletion budget, stop —
    structural significance search is meaningless on a measurement model
    that hasn't been validated.

    Stage B (only if Stage A fully passes): for every structural path that
    is not yet significant on the Stage-A-cleaned data, run
    optimize_structural_path() independently. Paths already significant are
    reported as-is, not re-searched. Paths that remain non-significant even
    after the max sample-drop budget produce a human-reviewed suggestion to
    consider construct-level changes -- never an automatic deletion.

    require_data_quality_flag (default True, the enforced rule from
    ARCHITECTURE.md L1/L4): runs detect_careless_responses() on the Stage-A
    data and restricts Stage B to only ever drop respondents flagged by at
    least `min_signals` independent data-quality signals -- a high Cook's
    Distance alone is never sufficient justification. Set False only for
    debugging/comparison against the pre-L1 behavior; do not disable it for
    a result that will be reported as anything other than exploratory.
    """
    stage_a = optimize_measurement(df, construct_dict, structural_model)
    stage_a_passed = all(entry["action"] != "⚠️ 無可救藥" and entry["action"] != "❌ 計算錯誤" for entry in stage_a["log"])
    optimized_construct_dict = stage_a["optimized_construct_dict"]

    result = {
        "stage_a": {
            "passed": stage_a_passed,
            "log": stage_a["log"],
            "optimized_construct_dict": optimized_construct_dict,
        },
        "stage_b": None,
        "construct_review_suggestions": [],
        "data_quality": None,
    }

    if not stage_a_passed:
        blocked_constructs = [e["construct"] for e in stage_a["log"] if e["action"] in ("⚠️ 無可救藥", "❌ 計算錯誤")]
        result["status"] = "blocked_at_stage_a"
        result["msg"] = (
            f"🔴 測量模型未通過，Stage B 結構顯著性搜尋不會執行。"
            f"未達標構面：{', '.join(blocked_constructs)}。"
            f"請先處理這些構面（增加/更換題項，或考慮整併，需要文獻支持）再重新執行。"
        )
        return result

    baseline_paths = calc_bootstrapping(df, optimized_construct_dict, structural_model, iterations=boot_iterations)

    data_quality = None
    allowed_drop_indices = None
    if require_data_quality_flag:
        data_quality = detect_careless_responses(
            df, optimized_construct_dict, time_column=time_column, min_signals=min_signals,
            merge_straightlining=merge_straightlining,
        )
        allowed_drop_indices = data_quality["flagged_indices"]
    result["data_quality"] = data_quality

    stage_b_results = []
    for path in baseline_paths:
        entry = {
            "path": path["path"],
            "independent": path["independent"],
            "dependent": path["dependent"],
            "baseline": path,
        }
        if path["significant"]:
            entry["status"] = "already_significant"
            entry["msg"] = f"🟢 {path['path']} 在原始資料上已顯著（P={path['p_value']}），不需要搜尋。"
        else:
            search = optimize_structural_path(
                df=df,
                construct_dict=optimized_construct_dict,
                structural_model=structural_model,
                target_indep=path["independent"],
                target_dep=path["dependent"],
                max_drop_ratio=max_drop_ratio,
                boot_iterations=boot_iterations,
                allowed_drop_indices=allowed_drop_indices,
            )
            entry.update(search)
            if search.get("status") == "failed":
                result["construct_review_suggestions"].append({
                    "path": path["path"],
                    "suggestion": (
                        f"{path['path']} 在刪除上限 {int(max_drop_ratio*100)}% 樣本內仍未顯著。"
                        f"可考慮：(1) 檢視是否有中介變數 (2) 檢視構面定義是否需要調整或整併"
                        f"（需要文獻支持，系統不會自動執行）(3) 重新檢視理論架構。"
                    ),
                })
        stage_b_results.append(entry)

    result["stage_b"] = stage_b_results
    result["status"] = "completed"
    return result


# ─────────────────────────────────────────────
# VIF (Variance Inflation Factor)
# ─────────────────────────────────────────────

def calc_vif(df: pd.DataFrame, construct_dict: Dict[str, List[str]], structural_model: Dict[str, List[str]]) -> List[dict]:
    """Compute VIF for each independent variable in each structural equation."""
    latent = pd.DataFrame({c: df[items].mean(axis=1) for c, items in construct_dict.items() if all(i in df.columns for i in items)})

    results = []
    for dep, indeps in structural_model.items():
        valid = [i for i in indeps if i in latent.columns]
        if len(valid) < 2:
            continue
        X = latent[valid].dropna()
        X_const = sm.add_constant(X)
        for i, var in enumerate(valid):
            try:
                vif = variance_inflation_factor(X_const.values, i + 1)
                if vif < 3:
                    status = "🟢 優良"
                elif vif < 5:
                    status = "🟡 可接受"
                else:
                    status = "🔴 共線性問題"
                results.append({"dependent": dep, "variable": var, "VIF": round(float(vif), 3), "status": status})
            except Exception:
                pass
    return results


# ─────────────────────────────────────────────
# R² (Coefficient of Determination)
# ─────────────────────────────────────────────

def calc_r_squared(df: pd.DataFrame, construct_dict: Dict[str, List[str]], structural_model: Dict[str, List[str]]) -> List[dict]:
    latent = pd.DataFrame({c: df[items].mean(axis=1) for c, items in construct_dict.items() if all(i in df.columns for i in items)})

    results = []
    for dep, indeps in structural_model.items():
        valid = [i for i in indeps if i in latent.columns]
        if not valid or dep not in latent.columns:
            continue
        y = latent[dep]
        X = sm.add_constant(latent[valid])
        try:
            model = sm.OLS(y, X).fit()
            r2 = model.rsquared
            if r2 >= 0.75:
                level = "強 (Strong)"
            elif r2 >= 0.5:
                level = "中 (Moderate)"
            elif r2 >= 0.25:
                level = "弱 (Weak)"
            else:
                level = "極弱 (Very Weak)"
            results.append({"dependent": dep, "R2": round(float(r2), 3), "level": level})
        except Exception:
            pass
    return results


# ─────────────────────────────────────────────
# IPMA (Importance-Performance Map Analysis)
# ─────────────────────────────────────────────

def calc_total_effects(bootstrapping_results: List[dict], structural_model: Dict[str, List[str]], target: str) -> Dict[str, float]:
    """
    Total effect of every construct on `target` via Wright's path-tracing
    rule: sum, over every directed path from a construct to target, of the
    product of the direct betas along that path. This is pure arithmetic on
    calc_bootstrapping()'s already-computed direct betas -- no new
    estimation, no new model. For a construct with only a direct path to
    target, this reduces to that direct beta; for a chain (A->B->target),
    it's beta(A->B) * beta(B->target) plus any direct A->target beta if one
    is also declared.
    """
    direct_betas = {(r["independent"], r["dependent"]): r["beta"] for r in bootstrapping_results}
    all_constructs = {c for pair in direct_betas for c in pair} | set(structural_model.keys())

    memo: Dict[str, float] = {}

    def effect(source: str, seen: frozenset) -> float:
        if source == target:
            return 1.0
        if source in memo:
            return memo[source]
        if source in seen:
            return 0.0  # defensive cycle guard; a well-formed SEM structural model is a DAG
        total = 0.0
        for (indep, dep), beta in direct_betas.items():
            if indep != source:
                continue
            if dep == target:
                total += beta
            else:
                total += beta * effect(dep, seen | {source})
        memo[source] = total
        return total

    return {c: round(effect(c, frozenset()), 4) for c in all_constructs if c != target}


def calc_ipma(
    df: pd.DataFrame,
    construct_dict: Dict[str, List[str]],
    structural_model: Dict[str, List[str]],
    target_construct: str,
    boot_iterations: int = 300,
) -> dict:
    """
    Importance (total effect on target_construct, via calc_total_effects)
    paired with Performance (each antecedent's mean item score rescaled to
    0-100). No declared theoretical scale range exists anywhere in this
    system (nothing asks "is this a 1-5 or 1-7 Likert scale"), so performance
    is rescaled against the min/max actually OBSERVED across that
    construct's items in this dataset -- the only defensible basis absent
    that information. observed_min/observed_max are returned alongside so
    the researcher can judge whether that assumption holds, the same
    "state the limitation, don't silently assume" rule used elsewhere
    (e.g. item_stems when no reference wording is available).
    """
    if target_construct not in structural_model:
        return {"error": f"{target_construct} 不是結構模型裡的依變數，沒有任何構面指向它，無法算重要性。"}

    bootstrapping = calc_bootstrapping(df, construct_dict, structural_model, iterations=boot_iterations)
    importance = calc_total_effects(bootstrapping, structural_model, target_construct)

    result = {}
    for construct, effect in importance.items():
        items = construct_dict.get(construct)
        if not items or effect == 0:
            continue
        values = df[items].to_numpy(dtype=float)
        observed_min, observed_max = float(values.min()), float(values.max())
        if observed_max <= observed_min:
            continue  # no variance to rescale against -- skip rather than divide by zero
        performance = float((values.mean() - observed_min) / (observed_max - observed_min) * 100)
        result[construct] = {
            "importance": effect,
            "performance": round(performance, 2),
            "observed_min": observed_min,
            "observed_max": observed_max,
        }
    return {"target_construct": target_construct, "map": result}


def calc_deleted_alpha(df: pd.DataFrame, items: List[str]) -> dict:
    """
    Compute Cronbach's α if each item is removed one at a time.
    Returns sorted list by alpha delta ascending.
    """
    if len(items) < 3:
        return {"items": items, "deleted": []}

    full = calc_cronbach(df, items)
    full_alpha = full.get("alpha")
    result = []
    for item in items:
        remaining = [i for i in items if i != item]
        partial = calc_cronbach(df, remaining)
        a = partial.get("alpha")
        delta = round(a - full_alpha, 4) if a is not None and full_alpha is not None else None
        result.append({
            "item": item,
            "alpha_if_deleted": a,
            "alpha_delta": delta,
            "recommendation": "考慮刪除" if delta is not None and delta > 0.03 else "",
        })
    result.sort(key=lambda r: (r["alpha_delta"] if r["alpha_delta"] is not None else -999), reverse=False)
    return {"items": items, "full_alpha": full_alpha, "deleted": result}


# ─────────────────────────────────────────────
# Composite Score
# ─────────────────────────────────────────────

def calc_composite_score(df, construct_dict, weighting="loading"):
    """
    Calculate composite scores for each construct.

    weighting modes:
    - 'simple': unweighted mean
    - 'loading': loading-weighted mean using 1-factor EFA loadings
    """
    out = {}
    for construct, items in construct_dict.items():
        if not items:
            continue
        sub = df[items]
        score_series = sub.mean(axis=1)
        if weighting == "loading" and len(items) > 1:
            result = calc_loadings_ave_cr(sub, items)
            loadings = result.get("loadings", {})
            weights = [float(loadings.get(it, 0.0)) for it in items]
            denom = float(sum(weights))
            if denom > 0:
                score_series = sub.multiply(weights, axis=1).sum(axis=1) / denom
            method = "loading-weighted"
        else:
            method = "simple-average"

        out[construct] = {
            "score": round(float(score_series.mean()), 4),
            "method": method,
            "items_used": len(items),
        }
    return out


# ─────────────────────────────────────────────
# Model Diagram (measurement + structural path visualization)
# ─────────────────────────────────────────────

def build_model_diagram_dot(
    construct_dict: Dict[str, List[str]],
    structural_model: Optional[Dict[str, List[str]]] = None,
    annotate: bool = False,
    path_results: Optional[Dict[str, Dict[str, Any]]] = None,
    results_source: Optional[str] = None,
) -> str:
    """
    Build a Graphviz DOT diagram of the declared model spec: constructs with
    their reflective items (measurement model), plus structural paths
    between constructs if a structural model is supplied.

    This draws whatever is *declared* -- it does not run or depend on any
    statistical analysis, so it's available immediately after upload
    (construct_dict alone) and updates as soon as a structural model is
    typed/declared, without waiting for L2/L3 to actually run.

    Single-item entries (demographic/control columns like "Gender": ["Gender"])
    are excluded, same filter used by the L2 gate -- they were never meant
    to be latent constructs.

    Each construct is drawn as ONE node with its items listed inside the
    node's label (a few per line), rather than one node per item wired in
    with its own edge -- the latter looked correct in isolation but with
    ~10 constructs x 3-5 items each, dot's cluster layout stacked every
    construct's item-cluster vertically and produced a diagram thousands
    of pixels tall with structural arrows crossing the whole image. This
    keeps the measurement-model information (which items belong to which
    construct) without the layout blowing up as constructs/items scale up.
    """
    import graphviz  # local import: keeps this an optional dependency for the
    # rest of the module -- everything else must keep working even in an
    # environment where the graphviz package/binary isn't installed yet.

    latent = {c: items for c, items in (construct_dict or {}).items() if len(items) >= 2}

    # Helvetica has no CJK glyphs -- construct/item labels in Traditional
    # Chinese (the LLM's own reply language, per the chat system prompt)
    # rendered as empty boxes with it. "Noto Sans CJK TC" is the fontconfig
    # family name the Dockerfile's `fonts-noto-cjk` package actually
    # registers on the Linux deployment; overridable via env var in case a
    # given environment's font is named differently (verified this renders
    # correctly both there and via Pango's fallback matching on Windows).
    diagram_font = os.environ.get("DIAGRAM_FONT", "Noto Sans CJK TC")
    g = graphviz.Digraph("model")
    g.attr(rankdir="LR", fontname=diagram_font, nodesep="0.3", ranksep="1.0")
    g.attr("node", fontname=diagram_font)
    g.attr("edge", fontname=diagram_font)

    for construct, items in latent.items():
        if any(" - " in it for it in items):
            # "構面 - 題目" headers are full sentences: listing them made a
            # real 10-construct questionnaire render 4360px wide with
            # unreadable text. The wording is already shown in the upload
            # message and results, so the node just gives the item count.
            item_lines = [f"{len(items)} 題"]
        else:
            item_lines = [", ".join(items[i:i + 4]) for i in range(0, len(items), 4)]
        label = "\n".join([construct] + item_lines)
        g.node(construct, shape="box", style="rounded,filled", fillcolor="#dbe9ff", fontsize="11", label=label)

    if structural_model and not annotate:
        for dep, indeps in structural_model.items():
            if dep not in latent:
                continue
            for indep in indeps:
                if indep not in latent or indep == dep:
                    continue
                g.edge(indep, dep, color="#1a56db", penwidth="2")

    if annotate:
        _annotate_diagram(g, latent, structural_model or {}, path_results or {}, results_source)

    return g.source


def path_key(path: str) -> str:
    """「COMP  ->  IA」 / 「COMP → IA」 -> 「COMP→IA」."""
    return "→".join(p.strip() for p in re.split(r"->|→", str(path)))


def _annotate_diagram(g, latent: Dict[str, List[str]], structural_model: Dict[str, List[str]],
                      path_results: Dict[str, Dict[str, Any]], results_source: Optional[str]) -> None:
    """The chat assistant's diagram: arrows numbered H1, H2... in the declared
    order (the report's numbering), with β and significance once an analysis
    on the current data exists; constructs outside the hypotheses set apart
    so they don't look like forgotten arrows."""
    in_paths = {c for dep, ivs in structural_model.items() for c in [dep, *ivs]}
    outside = [c for c in latent if c not in in_paths]
    if structural_model and outside:
        with g.subgraph(name="cluster_outside") as sub:
            sub.attr(label="未在假設中（只做信效度）", style="rounded,dashed", color="#9ca3af", fontcolor="#6b7280", fontsize="11")
            for c in outside:
                sub.node(c, fillcolor="#f3f4f6", color="#9ca3af", fontcolor="#6b7280")
    n = 0
    for dep, indeps in structural_model.items():
        for indep in indeps:
            if dep not in latent or indep not in latent or indep == dep:
                continue
            n += 1
            res = path_results.get(f"{indep}→{dep}")
            if res is None or res.get("beta") is None or res.get("p_value") is None:
                g.edge(indep, dep, color="#1a56db", penwidth="2", label=f"H{n}", fontsize="10", fontcolor="#1a56db")
                continue
            p = float(res["p_value"])
            stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else " n.s."
            label = f"H{n}  β={float(res['beta']):.2f}{stars}"
            if p < .05:
                g.edge(indep, dep, color="#1a56db", penwidth="2.4", label=label, fontsize="10", fontcolor="#1a56db")
            else:
                g.edge(indep, dep, color="#9ca3af", penwidth="1.4", style="dashed", label=label, fontsize="10", fontcolor="#6b7280")
    if path_results and n:
        g.attr(label=f"實線：顯著（* p<.05，** p<.01，*** p<.001）　虛線：不顯著　數字來源：{results_source or '最近一次分析'}",
               labelloc="b", fontsize="10", fontcolor="#6b7280")


def render_diagram_png(dot_source: str) -> bytes:
    """Render DOT source to PNG bytes. Requires the `dot` binary (graphviz apt package)."""
    import graphviz
    return graphviz.Source(dot_source).pipe(format="png")


# ─────────────────────────────────────────────
# Descriptives, common method bias, Fornell-Larcker
# (the tables a thesis results chapter usually opens with)
# ─────────────────────────────────────────────

def describe_sample(df: pd.DataFrame, demographic_columns: List[str],
                    value_labels: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, List[dict]]:
    """Counts and percentages per category of each demographic column.
    Survey data usually stores categories as codes (性別 1 / 2); value_labels
    ({"性別": {"1": "男", "2": "女"}}) adds the names the researcher gave."""
    out: Dict[str, List[dict]] = {}
    labels = value_labels or {}
    for col in demographic_columns:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        total = len(series)
        if total == 0:
            continue
        counts = series.value_counts()
        if series.nunique() > 20 and pd.api.types.is_numeric_dtype(series):
            # A continuous variable (e.g. age in years): summarize instead of listing every value.
            out[col] = [{"value": "mean_sd", "label": f"{series.mean():.2f} ± {series.std():.2f}", "n": total, "pct": None}]
            continue
        option_counts = multi_select_counts(series)
        if option_counts:
            # Check-box question: each option counted once per respondent
            # who chose it, so the percentages add up to more than 100%.
            out[f"{col}（複選）"] = [{"value": o, "label": o, "n": n, "pct": round(n / total * 100, 1)} for o, n in option_counts]
            continue
        numeric = pd.api.types.is_numeric_dtype(series)
        if numeric:
            ordered = sorted(counts.index, key=float)
        else:
            rank = _category_order(list(counts.index))
            # Ordered answers (education, frequency, agreement, 1-3小時...)
            # keep their order; others go from most to least common. Sorting
            # by text put 國中/大學/小學/碩士/高中 in that order.
            ordered = sorted(counts.index, key=rank) if rank else list(counts.index)
        col_labels = {str(k): v for k, v in (labels.get(col) or {}).items()}
        rows = []
        for v in ordered:
            key = str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v)
            # A text category is its own name; only numeric codes need one
            # from the researcher (they used to show as 「代碼 女」).
            label = col_labels.get(key) or (None if numeric else key)
            rows.append({"value": key, "label": label, "n": int(counts[v]),
                         "pct": round(float(counts[v]) / total * 100, 1)})
        out[col] = rows
    return out


# Ordered answer words, most specific first; the number is the position.
_ORDERED_WORDS = [
    ("非常不同意", 1), ("很不同意", 1), ("不太同意", 2), ("不同意", 2), ("普通", 3), ("一般", 3), ("中立", 3), ("尚可", 3),
    ("非常同意", 5), ("很同意", 5), ("同意", 4),
    ("小學", 1), ("國小", 1), ("國中", 2), ("初中", 2), ("高中", 3), ("高職", 3), ("專科", 4), ("大學", 5), ("學士", 5),
    ("碩士", 6), ("研究所", 6), ("博士", 7),
    ("完全不", 0), ("從不", 0), ("從來不", 0), ("幾乎不", 1), ("很少", 2), ("偶爾", 3), ("每月", 4), ("一個月", 4),
    ("一週1次", 5), ("每週1次", 5), ("一週一次", 5), ("每週一次", 5), ("每週", 6), ("一週", 6), ("每天", 8), ("每日", 8),
]
_CHINESE_DIGITS = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _category_order(values: List) -> Optional[callable]:
    """A sort key for answers that have a natural order, or None when some
    answer has no recognisable position (then the caller sorts by count)."""
    def key(v):
        text = str(v).strip()
        m = re.match(r"^(\d+(?:\.\d+)?)", text)
        if m:
            base = float(m.group(1))
        else:
            for word, pos in _ORDERED_WORDS:
                if word in text:
                    return pos
            if text[:1] in _CHINESE_DIGITS:
                base = float(_CHINESE_DIGITS[text[:1]])
            else:
                return None
        # 「一小時內」 comes before 「1-3小時」, 「6小時以上」 after 「3-6小時」.
        if re.search(r"內|以下|以內|未滿", text):
            base -= 0.1
        elif re.search(r"以上|超過", text):
            base += 0.1
        return base
    keys = [key(v) for v in values]
    if any(k is None for k in keys):
        return None
    positions = dict(zip(values, keys))
    return lambda v: positions[v]


def describe_items(df: pd.DataFrame, construct_dict: Dict[str, List[str]]) -> List[dict]:
    """Mean, SD, range, skewness and (excess) kurtosis per item -- the same
    bias-corrected statistics SPSS reports. |skew| > 2 or |kurtosis| > 7
    marks a strongly non-normal item (West, Finch & Curran, 1995); PLS-SEM
    doesn't assume normality, so this is descriptive only."""
    rows = []
    for construct, items in construct_dict.items():
        if len(items) < 2:
            continue
        for item in items:
            if item not in df.columns:
                continue
            x = pd.to_numeric(df[item], errors="coerce").dropna()
            if x.empty:
                continue
            skew, kurt = float(x.skew()), float(x.kurt())
            rows.append({"construct": construct, "item": item, "n": int(len(x)), "mean": float(x.mean()),
                         "sd": float(x.std()), "min": float(x.min()), "max": float(x.max()),
                         "skewness": skew, "kurtosis": kurt,
                         "non_normal": bool(abs(skew) > 2 or abs(kurt) > 7)})
    return rows


def _construct_scores(df: pd.DataFrame, construct_dict: Dict[str, List[str]],
                      composite_scores: Optional[Dict[str, List[float]]] = None) -> pd.DataFrame:
    """PLS composite scores from R when given, else item means."""
    latent = {c: items for c, items in construct_dict.items() if len(items) >= 2}
    if composite_scores:
        usable = {c: v for c, v in composite_scores.items() if c in latent and len(v) == len(df)}
        if len(usable) == len(latent):
            return pd.DataFrame(usable)
    return pd.DataFrame({c: df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1) for c, items in latent.items()})


def common_method_bias(df: pd.DataFrame, construct_dict: Dict[str, List[str]],
                       composite_scores: Optional[Dict[str, List[float]]] = None) -> dict:
    """Two standard checks for common method variance in single-source
    survey data:
    - Harman's single-factor test: share of total item variance captured by
      the first unrotated factor (principal components); < 50% passes.
    - Kock's (2015) full collinearity test: each construct regressed on all
      the others; every VIF < 3.3 passes. This is the PLS-SEM standard."""
    items = [i for c, its in construct_dict.items() if len(its) >= 2 for i in its if i in df.columns]
    data = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(data.values, rowvar=False)))[::-1]
    first_pct = float(eig[0] / eig.sum() * 100)
    scores = _construct_scores(df, construct_dict, composite_scores).dropna()
    vifs: Dict[str, float] = {}
    if scores.shape[1] >= 2:
        for c in scores.columns:
            others = sm.add_constant(scores.drop(columns=[c]))
            r2 = sm.OLS(scores[c], others).fit().rsquared
            vifs[c] = float(1 / (1 - r2)) if r2 < 1 else float("inf")
    return {
        "harman_first_factor_pct": round(first_pct, 2),
        "harman_ok": first_pct < 50,
        "full_collinearity_vif": {c: round(v, 3) for c, v in vifs.items()},
        "full_collinearity_ok": all(v < 3.3 for v in vifs.values()),
        "scores_source": "pls" if composite_scores and len(composite_scores) else "item_mean",
        "n_items": len(items),
    }


def fornell_larcker(composite_scores: Dict[str, List[float]], ave: Dict[str, float]) -> dict:
    """Fornell-Larcker criterion: √AVE of each construct (diagonal) should
    exceed its correlations with every other construct. HTMT is the
    recommended test today; this is reported because many advisors still ask."""
    cons = [c for c in composite_scores if ave.get(c) is not None]
    if len(cons) < 2:
        return {"constructs": cons, "matrix": {}, "violations": []}
    corr = pd.DataFrame({c: composite_scores[c] for c in cons}).corr()
    matrix = {a: {b: (round(float(np.sqrt(ave[a])), 3) if a == b else round(float(corr.loc[a, b]), 3))
                  for b in cons[: i + 1]} for i, a in enumerate(cons)}
    violations = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(cons) for b in cons[:i]
                  if abs(corr.loc[a, b]) >= min(np.sqrt(ave[a]), np.sqrt(ave[b]))]
    return {"constructs": cons, "matrix": matrix, "violations": violations}
