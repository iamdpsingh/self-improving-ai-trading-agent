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
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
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


class AgentError(ValueError):
    """Domain error with redacted messaging."""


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
        self._hmac_key = self.hmac_key_path.read_bytes()
        with closing(sqlite3.connect(self.db_path)) as db:
            if fresh:
                db.executescript(SCHEMA)
                db.execute("PRAGMA user_version=1")
                db.commit()
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise AgentError("Incompatible database schema version")

    @contextmanager
    def transaction(self):
        if self.db_path.is_symlink() or self.db_path.stat().st_mode & 0o077:
            raise AgentError("Database security invariant violated")
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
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

    def backup(self, dest_dir: str | Path) -> dict:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, mode=0o700, exist_ok=True)
        bak_db = dest / "agent.db.bak"
        bak_key = dest / "audit.key.bak"
        with closing(sqlite3.connect(self.db_path)) as src, closing(sqlite3.connect(bak_db)) as dst:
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
        src_dir = Path(backup_dir)
        bak_db = src_dir / "agent.db.bak"
        bak_key = src_dir / "audit.key.bak"
        if any(p.is_symlink() or not p.is_file() for p in (bak_db, bak_key)):
            raise AgentError("Missing backup files")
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
                    if dst.execute("PRAGMA user_version").fetchone()[0] != 1:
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
                stage._hmac_key = backup_key
                if not verify_audit_chain(stage)["valid"]:
                    raise AgentError("Backup audit chain integrity failure")
                # SQLite backup publishes in a single destination transaction. No
                # live DB/key file is touched until all staging checks have passed.
                with (
                    closing(sqlite3.connect(stage.db_path)) as src,
                    closing(sqlite3.connect(self.db_path)) as dst,
                ):
                    src.backup(dst)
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
