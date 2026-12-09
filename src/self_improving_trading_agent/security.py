"""Private SQLite storage, RBAC auth, HMAC-SHA256 audit chain, and atomic backup/restore."""

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

V1_SCHEMA = """
CREATE TABLE models(
    model_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    framework TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    artifact_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(model_id, version)
);
CREATE TABLE deployments(
    deployment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    reason TEXT NOT NULL,
    actor TEXT NOT NULL,
    activated_at TEXT NOT NULL
);
CREATE TABLE claimed_holdouts(
    holdout_sha256 TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL
);
CREATE TABLE experiments(
    experiment_id TEXT PRIMARY KEY,
    dataset_sha256 TEXT NOT NULL,
    holdout_sha256 TEXT NOT NULL,
    selected_model TEXT,
    selected_version INTEGER,
    promoted INTEGER NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE audit_events(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    prev_hmac TEXT NOT NULL,
    event_hmac TEXT NOT NULL
);
"""

V2_TABLES_SCHEMA = """
CREATE TABLE hypotheses(
    hypothesis_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    round_num INTEGER NOT NULL,
    parent_experiment_id TEXT,
    model_id TEXT NOT NULL,
    rationale TEXT NOT NULL,
    params_json TEXT NOT NULL,
    outcome TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE paper_sessions(
    session_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    state_json TEXT NOT NULL,
    last_bar_ts TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE paper_orders(
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    bar_ts TEXT NOT NULL,
    signal REAL NOT NULL,
    target_pos REAL NOT NULL,
    filled_pos REAL NOT NULL,
    fill_cost REAL NOT NULL,
    step_pnl REAL NOT NULL,
    equity REAL NOT NULL,
    drawdown REAL NOT NULL,
    risk_event TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, bar_ts)
);
CREATE TABLE telemetry_events(
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    status_code INTEGER NOT NULL,
    detail_json TEXT NOT NULL
);
"""

SCHEMA = V1_SCHEMA + V2_TABLES_SCHEMA

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_DANGEROUS_TEXT_RE = re.compile(
    r"(?:<\s*/?\s*(?:script|iframe|svg)\b"
    r"|javascript\s*:"
    r"|vbscript\s*:"
    r"|data\s*:\s*text/html"
    r"|\bon(?:error|load|click|mouseover|focus)\s*="
    r"|ignore\s+(?:all\s+)?previous\s+instructions"
    r"|disregard\s+(?:all\s+)?previous\s+instructions"
    r"|\bsystem\s*:"
    r"|\bassistant\s*:"
    r"|<\|im_start\|>"
    r"|<\|im_end\|>"
    r"|<\|system\|>)",
    re.IGNORECASE,
)


class AgentError(ValueError):
    """Domain error with redacted messaging."""


def sanitize_identifier(value: str, *, field: str = "id", max_len: int = 64) -> str:
    """Validate an identifier allowing [A-Za-z0-9_.:-] without path traversal or control chars."""
    if not isinstance(value, str):
        raise AgentError(f"Invalid {field}: string required")
    if not value or len(value) > max_len:
        raise AgentError(f"Invalid {field}: length must be between 1 and {max_len}")
    if value == "." or ".." in value:
        raise AgentError(f"Invalid {field}: path traversal sequence rejected")
    if _IDENTIFIER_RE.fullmatch(value) is None:
        raise AgentError(f"Invalid {field}: disallowed characters")
    return value


def sanitize_text(value: str, *, max_len: int = 512) -> str:
    """Validate operator text rejecting control chars, scripts, and prompt-injection payloads."""
    if not isinstance(value, str):
        raise AgentError("Invalid text: string required")
    if len(value) > max_len:
        raise AgentError(f"Text exceeds maximum length of {max_len}")
    if "\x00" in value or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise AgentError("Control characters are not allowed in text")
    normalized = re.sub(r"\s+", " ", value)
    if _DANGEROUS_TEXT_RE.search(normalized):
        raise AgentError("Disallowed script or prompt-injection content detected")
    return value


def safe_resolve_data_path(file_path: str | Path, allowed_dir: str | Path) -> Path:
    """Resolve a data file path strictly within allowed_dir without traversal or symlinks."""
    if not isinstance(file_path, (str, Path)) or not isinstance(allowed_dir, (str, Path)):
        raise AgentError("Invalid path argument: string or Path required")
    raw_str = str(file_path)
    if not raw_str or not raw_str.strip():
        raise AgentError("Data path must not be empty")
    if "\x00" in raw_str or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_str):
        raise AgentError("Control characters are not allowed in data path")
    normalized_parts = raw_str.replace("\\", "/").split("/")
    if ".." in normalized_parts or ".." in Path(raw_str).parts:
        raise AgentError("Path traversal '..' is not allowed in data path")

    allowed_path = Path(allowed_dir)
    if allowed_path.is_symlink():
        raise AgentError("Allowed data directory must not be a symlink")
    allowed_base = allowed_path.resolve(strict=False)

    candidate_input = Path(file_path)
    if candidate_input.is_absolute():
        if candidate_input.is_symlink():
            raise AgentError("Symlinks are not permitted in data path")
        reached_allowed = False
        for parent in candidate_input.parents:
            if parent == allowed_path or parent == allowed_base:
                reached_allowed = True
                break
            if parent.is_symlink():
                raise AgentError("Symlinks are not permitted in data path")
        if not reached_allowed:
            raise AgentError("Data path must reside inside allowed data directory")
        candidate = candidate_input
    else:
        cur = allowed_path
        for part in candidate_input.parts:
            cur = cur / part
            if cur.is_symlink():
                raise AgentError("Symlinks are not permitted in data path")
        candidate = allowed_path / candidate_input

    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(allowed_base):
        raise AgentError("Resolved path escapes allowed data directory")
    if resolved == allowed_base:
        raise AgentError("Data path must name a file inside allowed data directory")
    if resolved.is_symlink():
        raise AgentError("Symlink target rejected")
    return resolved


@runtime_checkable
class StorageBackend(Protocol):
    """Persistence boundary protocol implemented by AgentDatabase and future DB adapters."""

    def transaction(self) -> AbstractContextManager[Any]:
        """Open an atomic write/read transaction yielding a DB connection/session."""
        ...

    def append_audit(self, db: Any, *, actor: str, action: str, detail: dict) -> None:
        """Append an HMAC-chained audit event within an active transaction."""
        ...

    def record_telemetry(
        self,
        endpoint: str,
        latency_ms: float,
        status_code: int,
        detail: dict | None = None,
    ) -> None:
        """Persist an API or system telemetry timing event."""
        ...

    def get_telemetry_summary(self) -> dict:
        """Return aggregated latency quantiles, error counts, and recent telemetry events."""
        ...

    def backup(self, dest_dir: str | Path) -> dict:
        """Create a consistent snapshot of database state and audit key."""
        ...

    def restore(self, backup_dir: str | Path) -> dict:
        """Validate and atomically restore a backup snapshot."""
        ...


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((pct / 100.0) * (len(sorted_vals) - 1))))
    return round(float(sorted_vals[idx]), 3)


def canonical_json(value) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def sha256_hex(value) -> str:
    data = value if isinstance(value, bytes) else canonical_json(value).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def redact_secrets(text: str) -> str:
    return re.sub(r"(Bearer\s+|api_key=|token=|secret=)[^\s,;]+", r"\1***", text, flags=re.I)


class AgentDatabase:
    """Private SQLite database with HMAC audit trail and backup/restore."""

    def __init__(self, root: str | Path = ".local/trading_agent"):
        self.root = Path(root)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_mode & 0o077:
            raise AgentError("Private non-symlink workspace root required")
        self.db_path = self.root / "agent.db"
        self.hmac_key_path = self.root / "audit.key"
        self._init_storage()

    def _init_storage(self):
        if self.db_path.is_symlink():
            raise AgentError("Symlink database rejected")
        fresh = not self.db_path.exists()
        if self.root.is_symlink() or self.hmac_key_path.is_symlink() or self.db_path.is_symlink():
            raise AgentError("Workspace symlink rejected")
        if fresh == self.hmac_key_path.exists():
            raise AgentError("Incomplete database/key pair. Recover the original workspace.")
        if fresh:
            fd = os.open(self.db_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        if self.db_path.stat().st_mode & 0o077:
            raise AgentError("Database permissions must be private (0600)")
        if not self.hmac_key_path.exists():
            fd = os.open(
                self.hmac_key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self._hmac_key = self._read_key()
        with closing(sqlite3.connect(self.db_path)) as db:
            if fresh:
                db.executescript(SCHEMA)
                db.execute("PRAGMA user_version=2")
                db.commit()
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 1:
                existing_tables = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                v1_required = {
                    "models",
                    "deployments",
                    "claimed_holdouts",
                    "experiments",
                    "audit_events",
                }
                if not v1_required.issubset(existing_tables):
                    raise AgentError("Corrupt v1 database missing required tables")
                v2_tables = {
                    "hypotheses",
                    "paper_sessions",
                    "paper_orders",
                    "telemetry_events",
                }
                if v2_tables & existing_tables:
                    raise AgentError("Partial v2 schema conflict during migration")
                db.executescript(V2_TABLES_SCHEMA)
                db.execute("PRAGMA user_version=2")
                db.commit()
                version = 2
            if version != 2:
                raise AgentError("Incompatible database schema version")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _read_key(self):
        path = self.hmac_key_path
        if self.root.is_symlink() or path.is_symlink() or not path.is_file():
            raise AgentError("Private audit key required")
        info = path.stat()
        if info.st_mode & 0o077 or info.st_size != 32:
            raise AgentError("Invalid audit key mode or size")
        with path.open("rb") as stream:
            key = stream.read(33)
        if len(key) != 32:
            raise AgentError("Invalid audit key")
        return key

    def _check_storage(self):
        if (
            self.db_path.is_symlink()
            or not self.db_path.is_file()
            or self.db_path.stat().st_mode & 0o077
        ):
            raise AgentError("Database security invariant violated")
        if not hmac.compare_digest(self._read_key(), self._hmac_key):
            raise AgentError("Audit key changed while workspace was open")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self._check_storage()
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def append_audit(self, db, *, actor: str, action: str, detail: dict):
        row = db.execute("SELECT event_hmac FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row[0] if row else "0" * 64
        ts = now_utc()
        detail_str = canonical_json(detail)
        msg = f"{ts}|{actor}|{action}|{detail_str}|{prev}".encode()
        mac = hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()
        db.execute(
            "INSERT INTO audit_events(event_time, actor, action, detail_json, prev_hmac, event_hmac) VALUES (?,?,?,?,?,?)",
            (ts, actor, action, detail_str, prev, mac),
        )

    def record_telemetry(
        self,
        endpoint: str,
        latency_ms: float,
        status_code: int,
        detail: dict | None = None,
    ) -> None:
        """Persist an API or system telemetry timing event."""
        safe_endpoint = "".join(ch for ch in redact_secrets(str(endpoint)) if 32 <= ord(ch) < 127)[
            :128
        ]
        lat = float(latency_ms)
        if not (lat >= 0.0):
            lat = 0.0
        with self.transaction() as db:
            db.execute(
                "INSERT INTO telemetry_events(event_time, endpoint, latency_ms, status_code, detail_json) "
                "VALUES (?,?,?,?,?)",
                (now_utc(), safe_endpoint, lat, int(status_code), canonical_json(detail or {})),
            )

    def get_telemetry_summary(self) -> dict:
        """Return aggregated latency quantiles, error counts, and recent telemetry events."""
        with self.transaction() as db:
            rows = db.execute(
                "SELECT event_time, endpoint, latency_ms, status_code, detail_json "
                "FROM telemetry_events ORDER BY event_id DESC"
            ).fetchall()
        latencies = sorted(float(r["latency_ms"]) for r in rows)
        total = len(rows)
        errors = sum(1 for r in rows if int(r["status_code"]) >= 400)
        ep_latencies: dict[str, list[float]] = {}
        ep_errors: dict[str, int] = {}
        for r in rows:
            ep = r["endpoint"]
            ep_latencies.setdefault(ep, []).append(float(r["latency_ms"]))
            if int(r["status_code"]) >= 400:
                ep_errors[ep] = ep_errors.get(ep, 0) + 1
        by_endpoint = {}
        for ep, vals in ep_latencies.items():
            svals = sorted(vals)
            by_endpoint[ep] = {
                "count": len(svals),
                "error_count": ep_errors.get(ep, 0),
                "p50_latency_ms": _percentile(svals, 50.0),
                "p95_latency_ms": _percentile(svals, 95.0),
                "avg_latency_ms": round(sum(svals) / len(svals), 3),
            }
        return {
            "total_requests": total,
            "error_count": errors,
            "p50_latency_ms": _percentile(latencies, 50.0),
            "p95_latency_ms": _percentile(latencies, 95.0),
            "avg_latency_ms": round(sum(latencies) / total, 3) if total else 0.0,
            "max_latency_ms": round(latencies[-1], 3) if latencies else 0.0,
            "by_endpoint": by_endpoint,
            "recent_events": [
                {
                    "event_time": r["event_time"],
                    "endpoint": r["endpoint"],
                    "latency_ms": round(float(r["latency_ms"]), 3),
                    "status_code": int(r["status_code"]),
                    "detail": json.loads(r["detail_json"]),
                }
                for r in rows[:20]
            ],
        }

    def backup(self, dest_dir: str | Path) -> dict:
        self._check_storage()
        dest = Path(dest_dir)
        if dest.is_symlink() or dest.exists():
            raise AgentError("Backup requires a new directory")
        dest.mkdir(parents=True, mode=0o700)
        bak_db = dest / "agent.db.bak"
        bak_key = dest / "audit.key.bak"
        with (
            closing(sqlite3.connect(self.db_path, timeout=10)) as src,
            closing(sqlite3.connect(bak_db)) as dst,
        ):
            src.execute("PRAGMA wal_checkpoint(PASSIVE)")
            src.backup(dst)
        bak_db.chmod(0o600)
        shutil.copy2(self.hmac_key_path, bak_key)
        bak_key.chmod(0o600)
        return {
            "backup_db": str(bak_db),
            "db_sha256": sha256_hex(bak_db.read_bytes()),
        }

    def restore(self, backup_dir: str | Path) -> dict:
        """Validate a private snapshot before atomically restoring this workspace's DB.

        The existing audit key stays in place. Cross-workspace/key rotation restores
        are rejected rather than attempting a non-atomic two-file replacement.
        """
        self._check_storage()
        src_dir = Path(backup_dir)
        if src_dir.is_symlink():
            raise AgentError("Backup directory symlink rejected")
        bak_db = src_dir / "agent.db.bak"
        bak_key = src_dir / "audit.key.bak"
        if any(p.is_symlink() or not p.is_file() for p in (bak_db, bak_key)):
            raise AgentError("Missing backup files")
        if bak_key.stat().st_size != 32 or bak_key.stat().st_mode & 0o077:
            raise AgentError("Invalid backup key")
        backup_key = bak_key.read_bytes()
        if not hmac.compare_digest(backup_key, self._hmac_key):
            raise AgentError("Backup audit key does not match this workspace")
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.root) as directory:
            stage = AgentDatabase(directory)
            try:
                with (
                    closing(
                        sqlite3.connect(bak_db.absolute().as_uri() + "?mode=ro", uri=True)
                    ) as src,
                    closing(sqlite3.connect(stage.db_path)) as dst,
                ):
                    src.backup(dst)
                    if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                        raise AgentError("Backup database integrity failure")
                    if dst.execute("PRAGMA foreign_key_check").fetchall():
                        raise AgentError("Backup foreign-key integrity failure")
                    if dst.execute("PRAGMA user_version").fetchone()[0] != 2:
                        raise AgentError("Incompatible backup schema version")
                    schema_query = (
                        "SELECT type, name, tbl_name, sql FROM sqlite_master "
                        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type, name"
                    )
                    with closing(sqlite3.connect(":memory:")) as expected:
                        expected.executescript(SCHEMA)
                        if (
                            dst.execute(schema_query).fetchall()
                            != expected.execute(schema_query).fetchall()
                        ):
                            raise AgentError("Incompatible backup schema")
                stage.hmac_key_path.write_bytes(backup_key)
                stage._hmac_key = backup_key
                if not verify_audit_chain(stage)["valid"]:
                    raise AgentError("Backup audit chain integrity failure")
                # SQLite backup publishes in a single destination transaction. No
                # live DB/key file is touched until all staging checks have passed.
                with (
                    closing(sqlite3.connect(stage.db_path, timeout=10)) as src,
                    closing(sqlite3.connect(self.db_path, timeout=10)) as dst,
                ):
                    src.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    src.backup(dst)
                    dst.execute("PRAGMA journal_mode=WAL")
                    dst.execute("PRAGMA synchronous=NORMAL")
                    dst.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.DatabaseError as exc:
                raise AgentError("Invalid backup database") from exc
        return verify_audit_chain(self)


def verify_audit_chain(db_wrapper: AgentDatabase) -> dict:
    """Recompute and verify every HMAC link in the audit log."""
    with db_wrapper.transaction() as db:
        rows = db.execute("SELECT * FROM audit_events ORDER BY seq ASC").fetchall()
    prev = "0" * 64
    for r in rows:
        if r["prev_hmac"] != prev:
            return {"valid": False, "count": len(rows), "broken_seq": r["seq"]}
        msg = f"{r['event_time']}|{r['actor']}|{r['action']}|{r['detail_json']}|{prev}".encode()
        expected = hmac.new(db_wrapper._hmac_key, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, r["event_hmac"]):
            return {"valid": False, "count": len(rows), "broken_seq": r["seq"]}
        prev = expected
    return {"valid": True, "count": len(rows), "head_hmac": prev}


class AuthStore:
    """RBAC Bearer token store supporting admin, researcher, and viewer roles."""

    ROLE_PERMS = {
        "admin": {"read", "run_loop", "promote", "rollback", "backup"},
        "researcher": {"read", "run_loop"},
        "viewer": {"read"},
    }

    def __init__(self, root: str | Path):
        self.path = Path(root) / "auth.json"

    def initialize(self) -> dict[str, str]:
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        tokens = {
            "admin": secrets.token_urlsafe(32),
            "researcher": secrets.token_urlsafe(32),
            "viewer": secrets.token_urlsafe(32),
        }
        hashed = {
            name: {
                "role": name,
                "token_sha256": hashlib.sha256(tok.encode()).hexdigest(),
            }
            for name, tok in tokens.items()
        }
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(canonical_json(hashed))
        return tokens

    def authenticate(self, bearer_header: str, required_perm: str) -> str:
        if not bearer_header.startswith("Bearer "):
            raise AgentError("Bearer token required")
        token = bearer_header[7:].strip()
        if len(token) < 32:
            raise AgentError("Invalid bearer token")
        if not self.path.exists():
            raise AgentError("Auth store not initialized")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        cand_hash = hashlib.sha256(token.encode()).hexdigest()
        for principal, rec in data.items():
            if hmac.compare_digest(cand_hash, rec["token_sha256"]):
                role = rec["role"]
                if required_perm not in self.ROLE_PERMS.get(role, set()):
                    raise PermissionError(f"Role '{role}' lacks permission '{required_perm}'")
                return principal
        raise AgentError("Unknown or invalid bearer token")
