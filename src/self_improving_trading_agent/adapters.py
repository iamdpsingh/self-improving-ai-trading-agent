"""Local read-only historical point-in-time (PIT) data adapters (CSV, JSON/JSONL, SQLite)."""

import csv
import json
import os
import re
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from .data import MarketBar, align_pit_series
from .security import AgentError, sanitize_identifier

_SQL_TABLE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REQUIRED_CSV_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}
_BAR_FIELDS = ("timestamp", "available_at", "open", "high", "low", "close", "volume")


def _validate_safe_local_file(path: str | Path) -> Path:
    """Validate that path points to a regular non-symlink local file."""
    p = Path(path)
    parent_is_link = p.parent.is_symlink() and p.parent.parent != Path(p.parent.anchor)
    if p.is_symlink() or parent_is_link:
        raise AgentError("Symlink paths are not permitted")
    if not p.exists() or not p.is_file():
        raise AgentError(f"Data file not found: {p.name}")
    return p


def _read_safe_text(path: Path) -> str:
    """Open and read UTF-8 text using O_NOFOLLOW to prevent symlink following."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise AgentError(f"Unable to open local data file safely: {path.name}") from exc
    with os.fdopen(fd, "r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _finalize_pit_bars(raw_bars: list[dict], *, align_late: bool = False) -> list[dict]:
    """Validate MarketBar invariants, enforce causality (or align late bars), and sort chronologically."""
    if not raw_bars:
        return []
    if align_late:
        aligned = align_pit_series(raw_bars)
        return aligned["bars"]

    validated: list[dict] = []
    seen_ts: set[str] = set()
    for raw in raw_bars:
        try:
            bar = MarketBar.model_validate(raw)
        except ValidationError as exc:
            raise AgentError("Invalid market bar in historical adapter") from exc
        if bar.available_at > bar.timestamp:
            raise AgentError("Bar unavailable at close decision time; enable align_late=True")
        if bar.timestamp in seen_ts:
            raise AgentError("Duplicate bar timestamp in historical data")
        seen_ts.add(bar.timestamp)
        validated.append(bar.model_dump())

    validated.sort(key=lambda b: b["timestamp"])
    return validated


def _extract_bar_dict(raw: dict) -> dict:
    """Extract only MarketBar schema fields so optional metadata (e.g., symbol) does not fail extra='forbid'."""
    if not isinstance(raw, dict):
        raise AgentError("Each market bar record must be a JSON object")
    extra_keys = set(raw.keys()) - set(_BAR_FIELDS) - {"symbol"}
    if extra_keys:
        raise AgentError(f"Unexpected market bar fields: {sorted(extra_keys)}")
    return {k: raw[k] for k in _BAR_FIELDS if k in raw}


def _compute_available_at(ts_raw: str, lag_seconds: int) -> str:
    if lag_seconds == 0:
        return ts_raw
    try:
        instant = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AgentError("Invalid ISO timestamp in CSV bar") from exc
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise AgentError("Timezone-aware ISO timestamp required")
    return (
        (instant + timedelta(seconds=lag_seconds))
        .astimezone(UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


class HistoricalDataAdapter(ABC):
    """Abstract base class for local read-only historical point-in-time data adapters."""

    @abstractmethod
    def load_bars(self) -> list[dict]:
        """Load, validate, and return sorted causal OHLCV MarketBar dictionaries."""


class CSVBarAdapter(HistoricalDataAdapter):
    """Read-only local CSV historical OHLCV adapter with PIT validation."""

    def __init__(
        self,
        path: str | Path,
        *,
        symbol: str = "CSV",
        available_lag_seconds: int = 0,
        align_late: bool = False,
    ) -> None:
        self.path = Path(path)
        self.symbol = sanitize_identifier(symbol, field="symbol")
        if not isinstance(available_lag_seconds, int) or available_lag_seconds < 0:
            raise AgentError("available_lag_seconds must be a non-negative integer")
        self.available_lag_seconds = available_lag_seconds
        self.align_late = bool(align_late)

    def load_bars(self) -> list[dict]:
        safe_path = _validate_safe_local_file(self.path)
        try:
            text = _read_safe_text(safe_path)
        except UnicodeDecodeError as exc:
            raise AgentError("CSV file is not valid UTF-8") from exc

        reader = csv.DictReader(text.splitlines())
        if not reader.fieldnames:
            raise AgentError("CSV file missing header row")
        headers = [h.strip() if isinstance(h, str) else "" for h in reader.fieldnames]
        if any(not h for h in headers) or not _REQUIRED_CSV_COLUMNS.issubset(set(headers)):
            raise AgentError("CSV header missing required OHLCV columns")
        reader.fieldnames = headers

        has_symbol_col = "symbol" in headers
        raw_bars: list[dict] = []
        try:
            for row in reader:
                if has_symbol_col and self.symbol != "CSV":
                    row_sym = (row.get("symbol") or "").strip()
                    if row_sym != self.symbol:
                        continue
                ts_raw = (row.get("timestamp") or "").strip()
                avail_raw = (row.get("available_at") or "").strip()
                if not avail_raw:
                    avail_raw = _compute_available_at(ts_raw, self.available_lag_seconds)
                raw_bars.append(
                    {
                        "timestamp": ts_raw,
                        "available_at": avail_raw,
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row["volume"]),
                    }
                )
        except (csv.Error, TypeError, ValueError) as exc:
            raise AgentError("Failed to parse CSV OHLCV rows") from exc

        return _finalize_pit_bars(raw_bars, align_late=self.align_late)


class JSONBarAdapter(HistoricalDataAdapter):
    """Read-only local JSON or JSONL historical OHLCV adapter with PIT validation."""

    def __init__(
        self,
        path: str | Path,
        *,
        symbol: str | None = None,
        align_late: bool = False,
    ) -> None:
        self.path = Path(path)
        self.symbol = sanitize_identifier(symbol, field="symbol") if symbol is not None else None
        self.align_late = bool(align_late)

    def load_bars(self) -> list[dict]:
        safe_path = _validate_safe_local_file(self.path)
        try:
            text = _read_safe_text(safe_path)
        except UnicodeDecodeError as exc:
            raise AgentError("JSON file is not valid UTF-8") from exc

        stripped = text.strip()
        if not stripped:
            raise AgentError("JSON bar file is empty")

        raw_records: list[dict]
        parsed = None
        is_json = True
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            is_json = False

        if is_json:
            if isinstance(parsed, dict):
                if "bars" not in parsed or not isinstance(parsed["bars"], list):
                    raise AgentError("JSON object payload must contain a 'bars' list")
                if (
                    self.symbol is not None
                    and "symbol" in parsed
                    and parsed["symbol"] != self.symbol
                ):
                    raise AgentError("JSON payload symbol does not match requested symbol")
                raw_records = parsed["bars"]
            elif isinstance(parsed, list):
                raw_records = parsed
            else:
                raise AgentError("JSON bar payload must be a list or {'symbol', 'bars'} object")
        else:
            raw_records = []
            for line in stripped.splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    obj = json.loads(line_s)
                except json.JSONDecodeError as exc:
                    raise AgentError("Invalid JSON or JSONL market bar payload") from exc
                if not isinstance(obj, dict):
                    raise AgentError("Each JSONL line must be a JSON object")
                raw_records.append(obj)

        filtered: list[dict] = []
        for rec in raw_records:
            if not isinstance(rec, dict):
                raise AgentError("Each market bar record must be a JSON object")
            if self.symbol is not None and "symbol" in rec and rec["symbol"] != self.symbol:
                continue
            filtered.append(_extract_bar_dict(rec))

        return _finalize_pit_bars(filtered, align_late=self.align_late)


class SQLiteBarAdapter(HistoricalDataAdapter):
    """Read-only local SQLite historical OHLCV adapter opened via '?mode=ro' URI."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        table: str = "market_bars",
        symbol: str | None = None,
        align_late: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        sanitize_identifier(table, field="table")
        if _SQL_TABLE_RE.fullmatch(table) is None:
            raise AgentError("Invalid table: SQL identifier must match [A-Za-z_][A-Za-z0-9_]*")
        self.table = table
        self.symbol = sanitize_identifier(symbol, field="symbol") if symbol is not None else None
        self.align_late = bool(align_late)

    def load_bars(self) -> list[dict]:
        safe_path = _validate_safe_local_file(self.db_path)
        # Verify kernel-level non-symlink access before SQLite opens the URI.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(safe_path, flags)
            os.close(fd)
        except OSError as exc:
            raise AgentError(f"Unable to open SQLite database safely: {safe_path.name}") from exc

        uri = safe_path.absolute().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                cols_info = conn.execute(f'PRAGMA table_info("{self.table}")').fetchall()  # noqa: S608
                if not cols_info:
                    raise AgentError(f"SQLite table not found: {self.table}")
                col_names = {str(r["name"]) for r in cols_info}
                if not _REQUIRED_CSV_COLUMNS.issubset(col_names):
                    raise AgentError("SQLite table missing required OHLCV columns")

                has_avail = "available_at" in col_names
                select_cols = (
                    "timestamp, available_at, open, high, low, close, volume"
                    if has_avail
                    else "timestamp, open, high, low, close, volume"
                )
                if self.symbol is not None:
                    if "symbol" not in col_names:
                        raise AgentError("SQLite table does not have a 'symbol' column")
                    sql = (
                        f'SELECT {select_cols} FROM "{self.table}" '  # noqa: S608
                        "WHERE symbol = ? ORDER BY timestamp ASC"
                    )
                    rows = conn.execute(sql, (self.symbol,)).fetchall()
                else:
                    sql = f'SELECT {select_cols} FROM "{self.table}" ORDER BY timestamp ASC'  # noqa: S608
                    rows = conn.execute(sql).fetchall()
        except sqlite3.DatabaseError as exc:
            raise AgentError("Failed to query historical SQLite bars") from exc

        raw_bars = [
            {
                "timestamp": str(r["timestamp"]),
                "available_at": str(r["available_at"]) if has_avail else str(r["timestamp"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
            for r in rows
        ]
        return _finalize_pit_bars(raw_bars, align_late=self.align_late)
