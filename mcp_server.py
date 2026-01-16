#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import re
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DISABLE_SHM", "1")
os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("KMP_SHM_AVAILABLE", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pandas as pd

warnings.filterwarnings("ignore")
try:
    from PyPDF2 import PdfReader  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    PdfReader = None

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("cleaning-tools")


def _discover_files(cwd: Path) -> Tuple[Path, Optional[Path]]:
    data_candidates = []
    dict_candidates = []
    for p in cwd.iterdir():
        if p.suffix.lower() in [".csv", ".xlsx", ".xls", ".parquet"]:
            data_candidates.append(p)
        if p.suffix.lower() == ".pdf":
            dict_candidates.append(p)
    if not data_candidates:
        raise FileNotFoundError("No data files found")
    data_candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    data_path = data_candidates[0]
    dict_path = dict_candidates[0] if dict_candidates else None
    return data_path, dict_path


def _load_data(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def _normalize_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    colmap = {}
    new_cols = []
    for c in df.columns:
        c_str = str(c)
        c_norm = (
            c_str.strip()
            .replace("\u3000", " ")
            .replace("\t", " ")
            .replace("\n", " ")
        )
        c_norm = re.sub(r"\s+", "_", c_norm)
        c_norm = c_norm.lower()
        colmap[c_norm] = c_str
        new_cols.append(c_norm)
    df = df.copy()
    df.columns = new_cols
    return df, colmap


def _is_numeric_like(series: pd.Series, threshold: float = 0.8) -> bool:
    s = pd.to_numeric(series, errors="coerce")
    return float(s.notna().mean()) >= threshold


def _date_parse_rate(series: pd.Series) -> float:
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return 0.0
    date_like = sample.str.contains(
        r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})|(\d{8})|(\d{4}[-/]\d{1,2})",
        regex=True,
    )
    if date_like.mean() < 0.2:
        return 0.0
    s = pd.to_datetime(sample, errors="coerce")
    return float(s.notna().mean())


def _numeric_quantiles(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {}
    qs = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    return {str(q): float(s.quantile(q)) for q in qs}


def _eda_summary(df: pd.DataFrame, colmap: Dict[str, str]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": {},
        "suspected_keys": [],
        "wide_or_long": "wide" if df.shape[1] >= 30 else "long_or_medium",
        "colmap": colmap,
    }
    for col in df.columns: 
        series = df[col]
        missing = series.isna().mean()
        unique = series.nunique(dropna=True)
        sample_vals = series.dropna().astype(str).head(5).tolist()
        col_info: Dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing_rate": float(round(missing, 6)),
            "unique_count": int(unique),
            "sample_values": sample_vals,
            "date_parse_rate": float(round(_date_parse_rate(series), 6)),
        }
        if _is_numeric_like(series):
            col_info["numeric_quantiles"] = _numeric_quantiles(series)
        else:
            vc = series.astype(str).value_counts(dropna=True).head(8)
            col_info["value_counts_top"] = vc.to_dict()
        if missing < 0.01 and unique / max(1, len(series)) > 0.98:
            summary["suspected_keys"].append(col)
        summary["columns"][col] = col_info
    return summary


def _safe_json_loads(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
    return {}


def _apply_plan(df: pd.DataFrame, plan: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    plan_notes: List[str] = []
    df = df.copy()
    allowed_actions = {"keep", "drop", "transform", "normalize", "clean", "map"}
    protected_cols = {
        _find_col(df.columns, ["s_info_windcode", "windcode", "code"]),
        _find_col(df.columns, ["report_period", "reportperiod", "rpt_period", "rptdate"]),
        _find_col(df.columns, ["ann_dt", "ann_date", "announce_date"]),
        _find_col(df.columns, ["min_aging", "minaging", "min_age", "minage"]),
        _find_col(df.columns, ["max_aging", "maxaging", "max_age", "maxage"]),
    }
    protected_cols = {c for c in protected_cols if c}
    columns_plan = plan.get("columns", {})
    for col, cfg in columns_plan.items():
        if col not in df.columns:
            plan_notes.append(f"Plan column missing: {col}")
            continue
        action = cfg.get("action", "keep")
        if action not in allowed_actions:
            plan_notes.append(f"Unknown action '{action}' on {col}; defaulted to keep")
            action = "keep"
        if action == "drop":
            if col in protected_cols:
                plan_notes.append(f"Protected column not dropped: {col}")
            else:
                df = df.drop(columns=[col])
            continue
        if action == "clean":
            strategy = cfg.get("strategy", "")
            if strategy == "replace_nan_with_zero":
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
                continue
        if action == "map":
            mapping = cfg.get("map", {})
            if mapping:
                df[col] = df[col].map(mapping).where(df[col].notna(), df[col])
                continue
        transform = cfg.get("transform") or {}
        method = transform.get("method", "")
        params = transform.get("params", {})
        if method == "to_numeric":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif method == "parse_date":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif method == "strip":
            df[col] = df[col].astype(str).str.strip()
        elif method == "lower":
            df[col] = df[col].astype(str).str.lower()
        elif method == "regex":
            pattern = params.get("pattern", "")
            repl = params.get("repl", "")
            if pattern:
                df[col] = df[col].astype(str).str.replace(pattern, repl, regex=True)
        elif method == "map_enum":
            mapping = params.get("mapping", {})
            new_cols = params.get("new_columns", {})
            if mapping:
                df[col] = df[col].map(mapping).where(df[col].notna(), df[col])
            if new_cols and isinstance(new_cols, dict):
                for new_col, key in new_cols.items():
                    df[new_col] = df[col].apply(
                        lambda x: x.get(key) if isinstance(x, dict) else pd.NA
                    )

    row_filters = plan.get("row_filters", [])
    drop_mask = pd.Series(False, index=df.index)
    for rf in row_filters:
        rule = rf.get("rule", "")
        try:
            mask = df.eval(rule)
            drop_mask = drop_mask | mask
        except Exception:
            plan_notes.append(f"Failed row filter: {rule}")

    dropped_df = df[drop_mask].copy()
    cleaned_df = df[~drop_mask].copy()
    cleaned_df, dropped_dupes = _post_domain_clean(cleaned_df, plan_notes)
    if not dropped_dupes.empty:
        dropped_df = pd.concat([dropped_df, dropped_dupes], ignore_index=True)
    return cleaned_df, dropped_df, plan_notes


def _post_domain_clean(df: pd.DataFrame, plan_notes: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    dropped_dupes = pd.DataFrame(columns=df.columns)

    min_col = _find_col(df.columns, ["min_aging", "minaging", "min_age", "minage"])
    max_col = _find_col(df.columns, ["max_aging", "maxaging", "max_age", "maxage"])
    if min_col:
        df[min_col] = pd.to_numeric(df[min_col], errors="coerce")
    if max_col:
        df[max_col] = pd.to_numeric(df[max_col], errors="coerce")

    key_cols = [
        _find_col(df.columns, ["s_info_windcode", "windcode", "code"]),
        _find_col(df.columns, ["report_period", "reportperiod", "rpt_period", "rptdate"]),
        _find_col(df.columns, ["ann_dt", "ann_date", "announce_date"]),
    ]
    key_cols = [c for c in key_cols if c]

    if min_col and max_col and key_cols:
        dedupe_cols = key_cols + [min_col, max_col]
        dup_mask = df.duplicated(subset=dedupe_cols)
        dropped_dupes = df[dup_mask].copy()
        if not dropped_dupes.empty:
            dropped_dupes["_drop_reason"] = "dedupe_group_interval"
        df = df[~dup_mask].copy()
        if not dropped_dupes.empty:
            plan_notes.append(f"Deduped {dropped_dupes.shape[0]} rows by keys + aging interval")
    else:
        plan_notes.append("Skipped dedupe by aging interval due to missing columns")

    return df, dropped_dupes


def _basic_quality_checks(df: pd.DataFrame) -> Dict[str, Any]:
    min_col = _find_col(df.columns.tolist(), ["min_aging", "minaging", "min_age", "minage"])
    max_col = _find_col(df.columns.tolist(), ["max_aging", "maxaging", "max_age", "maxage"])
    checks: Dict[str, Any] = {}

    if min_col and max_col:
        min_v = pd.to_numeric(df[min_col], errors="coerce")
        max_v = pd.to_numeric(df[max_col], errors="coerce")
        invalid = (min_v.notna() & max_v.notna() & (min_v > max_v)).sum()
        checks["aging_interval_invalid"] = int(invalid)
        checks["min_aging_missing_rate"] = float(min_v.isna().mean())
        checks["max_aging_missing_rate"] = float(max_v.isna().mean())
    else:
        checks["aging_interval_invalid"] = None
        checks["min_aging_missing_rate"] = None
        checks["max_aging_missing_rate"] = None

    return checks


def _find_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    cols = list(columns)
    for cand in candidates:
        if cand in cols:
            return cand
    for col in cols:
        if any(cand in col for cand in candidates):
            return col
    return None


@mcp.tool()
def eda_summary(data_path: Optional[str] = None) -> Dict[str, Any]:
    try:
        cwd = Path.cwd()
        if data_path:
            data = Path(data_path)
        else:
            data, _ = _discover_files(cwd)
        df = _load_data(data)
        df, colmap = _normalize_columns(df)
        return _eda_summary(df, colmap)
    except Exception:
        return {"error": "eda_summary failed", "traceback": traceback.format_exc()}


@mcp.tool()
def read_dict_pdf(dict_path: Optional[str] = None) -> Dict[str, Any]:
    try:
        if PdfReader is None:
            return {"text": "", "note": "PyPDF2 not installed"}
        cwd = Path.cwd()
        if dict_path:
            path = Path(dict_path)
        else:
            _, path = _discover_files(cwd)
        if not path or not path.exists():
            return {"text": "", "note": "No pdf dictionary found"}
        reader = PdfReader(str(path))
        texts = []
        for page in reader.pages[:3]:
            texts.append(page.extract_text() or "")
        return {"text": "\n".join(texts)[:4000], "path": str(path)}
    except Exception:
        return {"text": "", "note": "Failed to read pdf", "traceback": traceback.format_exc()}


@mcp.tool()
def apply_clean_plan(plan_json: str, data_path: Optional[str] = None, out_dir: str = "out") -> Dict[str, Any]:
    try:
        cwd = Path.cwd()
        if data_path:
            data = Path(data_path)
        else:
            data, _ = _discover_files(cwd)
        df = _load_data(data)
        df, _ = _normalize_columns(df)
        plan = _safe_json_loads(plan_json)
        if not isinstance(plan, dict):
            plan = {}
        cleaned_df, dropped_df, plan_notes = _apply_plan(df, plan)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        clean_path = out / "clean.csv"
        dropped_path = out / "dropped.csv"
        cleaned_df.to_csv(clean_path, index=False)
        dropped_df.to_csv(dropped_path, index=False)
        return {
            "clean_path": str(clean_path),
            "dropped_path": str(dropped_path),
            "clean_rows": int(cleaned_df.shape[0]),
            "dropped_rows": int(dropped_df.shape[0]),
            "notes": plan_notes,
        }
    except Exception:
        return {"error": "apply_clean_plan failed", "traceback": traceback.format_exc()}


@mcp.tool()
def clean_summary(clean_path: str = "out/clean.csv") -> Dict[str, Any]:
    try:
        path = Path(clean_path)
        if not path.exists():
            return {"error": "clean.csv not found"}
        df = pd.read_csv(path, low_memory=False)
        summary = {"shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])}, "columns": {}}
        for col in df.columns:
            series = df[col]
            summary["columns"][col] = {
                "dtype": str(series.dtype),
                "missing_rate": float(series.isna().mean()),
                "unique_count": int(series.nunique(dropna=True)),
                "sample_values": series.dropna().astype(str).head(5).tolist(),
            }
        return summary
    except Exception:
        return {"error": "clean_summary failed", "traceback": traceback.format_exc()}


@mcp.tool()
def sample_rows(data_path: Optional[str] = None, n: int = 100) -> Dict[str, Any]:
    try:
        cwd = Path.cwd()
        if data_path:
            data = Path(data_path)
        else:
            data, _ = _discover_files(cwd)
        df = _load_data(data)
        df, colmap = _normalize_columns(df)
        sample = df.sample(n=min(n, len(df)), random_state=42)
        sample = sample.where(pd.notna(sample), None)
        return {
            "data_path": str(data),
            "rows": sample.to_dict(orient="records"),
            "colmap": colmap,
        }
    except Exception:
        return {"error": "sample_rows failed", "traceback": traceback.format_exc()}


@mcp.tool()
def validate_clean(clean_path: str = "out/clean.csv") -> Dict[str, Any]:
    try:
        path = Path(clean_path)
        if not path.exists():
            return {"error": "clean.csv not found"}
        df = pd.read_csv(path, low_memory=False)
        summary = {
            "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            "quality_checks": _basic_quality_checks(df),
        }
        key_cols = [
            _find_col(df.columns.tolist(), ["s_info_windcode", "windcode", "code"]),
            _find_col(df.columns.tolist(), ["report_period", "reportperiod", "rpt_period", "rptdate"]),
            _find_col(df.columns.tolist(), ["ann_dt", "ann_date", "announce_date"]),
            _find_col(df.columns.tolist(), ["min_aging", "minaging", "min_age", "minage"]),
            _find_col(df.columns.tolist(), ["max_aging", "maxaging", "max_age", "maxage"]),
        ]
        key_cols = [c for c in key_cols if c]
        if key_cols:
            dup = df.duplicated(subset=key_cols).sum()
            summary["duplicate_rows_by_group_interval"] = int(dup)
            summary["group_interval_keys"] = key_cols
        else:
            summary["duplicate_rows_by_group_interval"] = None
            summary["group_interval_keys"] = []
        return summary
    except Exception:
        return {"error": "validate_clean failed", "traceback": traceback.format_exc()}


@mcp.tool()
def write_text_file(path: str, content: str) -> Dict[str, Any]:
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {"path": str(p), "bytes": len(content.encode("utf-8"))}
    except Exception:
        return {"error": "write_text_file failed", "traceback": traceback.format_exc()}


if __name__ == "__main__":
    mcp.run()
