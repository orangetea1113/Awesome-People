from __future__ import annotations

import re
from typing import Any

import pandas as pd


NON_ALNUM_RE = re.compile(r"[^A-Z0-9 ]+")
SPACE_RE = re.compile(r"\s+")
ORCID_ID_RE = re.compile(r"(\d{4}-\d{4}-\d{4}-\d{3}[\dXx])")


def clean_text_basic(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = SPACE_RE.sub(" ", text)
    return text


def clean_text_compare(value: Any) -> str:
    text = clean_text_basic(value).upper()
    text = NON_ALNUM_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def parse_date_col(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.date


def to_numeric_col(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def parse_name_conservative(raw_name: Any) -> tuple[str, str, str, str]:
    raw = clean_text_basic(raw_name)
    if ";" in raw:
        raw = raw.split(";")[0].strip()
    compare = clean_text_compare(raw)
    if not raw:
        return raw, "", "", compare

    first = ""
    last = ""
    if "," in raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) >= 2:
            last = clean_text_compare(parts[0])
            first = clean_text_compare(parts[1].split(" ")[0])
    else:
        tokens = clean_text_compare(raw).split()
        if len(tokens) == 1:
            last = tokens[0]
        elif len(tokens) >= 2:
            first = tokens[0]
            last = tokens[-1]
    return raw, first, last, compare


def normalize_orcid(value: Any) -> str:
    """Return canonical ORCID id (0000-0000-0000-000X) or empty string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return ""
    m = ORCID_ID_RE.search(s)
    if not m:
        return ""
    return m.group(1).upper()


def orcid_from_mapping(obj: Any) -> str:
    """Depth-first scan of dict/list values for an ORCID string (e.g. NIH PI JSON)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "orcid" in str(k).lower():
                n = normalize_orcid(v)
                if n:
                    return n
        for v in obj.values():
            n = normalize_orcid(v)
            if n:
                return n
            n2 = orcid_from_mapping(v)
            if n2:
                return n2
    elif isinstance(obj, list):
        for it in obj:
            n = orcid_from_mapping(it)
            if n:
                return n
    return ""


def series_first_non_empty_orcid(series: pd.Series) -> str:
    for v in series:
        n = normalize_orcid(v)
        if n:
            return n
    return ""
