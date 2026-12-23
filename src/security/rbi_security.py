"""
RBI-aligned security controls prototype for the
Secure Financial Transaction Fraud Detection and Monitoring System.

IMPORTANT DISCLAIMER:
This module implements illustrative, educational prototype controls aligned
with common banking cyber-security principles (least privilege, step-up MFA,
auditability, PII masking, rate limiting). It is NOT approved, certified,
audited, or endorsed by the Reserve Bank of India (RBI).
"""

import hashlib
import hmac
import json
import os
import secrets
import struct
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


RBI_COMPLIANCE_DISCLAIMER = (
    "Prototype Notice: These security controls are designed to align with common "
    "banking cyber-security principles (RBAC, 2FA simulation, audit logging, PII "
    "masking, and rate limiting). This project is NOT approved, certified, or "
    "audited by the Reserve Bank of India (RBI)."
)


# ---------------------------------------------------------------------------
# 1. Data Masking
# ---------------------------------------------------------------------------

def mask_account(account_id: Any) -> str:
    """Mask an account ID preserving only prefix/last-2 characters (e.g., CC_****42)."""
    s = str(account_id)
    if len(s) <= 4:
        return "****"
    if "_" in s:
        prefix, rest = s.split("_", 1)
        if len(rest) > 2:
            return f"{prefix}_{'*' * (len(rest) - 2)}{rest[-2:]}"
    return f"{'*' * (len(s) - 4)}{s[-4:]}"


def mask_card(card_number: Any) -> str:
    """Mask a payment card number showing only last 4 digits."""
    digits = "".join(ch for ch in str(card_number) if ch.isdigit())
    if len(digits) < 4:
        return "XXXX-XXXX-XXXX-XXXX"
    return f"XXXX-XXXX-XXXX-{digits[-4:]}"


def mask_email(email: Any) -> str:
    """Mask an email address preserving first character and domain."""
    s = str(email)
    if "@" not in s:
        return "***"
    local, domain = s.split("@", 1)
    return f"{local[:1]}***@{domain}" if local else f"***@{domain}"


def mask_amount_band(amount: float) -> str:
    """Bucket transaction amounts for low-privilege overview views."""
    amt = float(amount)
    if amt < 50:
        return "< 50"
    if amt < 200:
        return "50 - 200"
    if amt < 1000:
        return "200 - 1,000"
    if amt < 5000:
        return "1,000 - 5,000"
    return ">= 5,000"


def mask_transaction_record(record: Dict[str, Any], reveal_sensitive: bool = False) -> Dict[str, Any]:
    """Return a copy of a transaction dict with sensitive fields masked by default."""
    out = dict(record)
    if not reveal_sensitive:
        if "cc_num" in out:
            out["cc_num"] = mask_account(out["cc_num"])
        if "account_id" in out:
            out["account_id"] = mask_account(out["account_id"])
        if "email" in out:
            out["email"] = mask_email(out["email"])
        if "card_number" in out:
            out["card_number"] = mask_card(out["card_number"])
        if "balance_before" in out:
            out["balance_before"] = "***"
        if "balance_after" in out:
            out["balance_after"] = "***"
    return out


def mask_dataframe(df: pd.DataFrame, reveal_sensitive: bool = False) -> pd.DataFrame:
    """Return a masked copy of a transaction DataFrame for safe UI display."""
    masked = df.copy()
    if reveal_sensitive:
        return masked
    if "cc_num" in masked.columns:
        masked["cc_num"] = masked["cc_num"].map(mask_account)
    if "account_id" in masked.columns:
        masked["account_id"] = masked["account_id"].map(mask_account)
    if "email" in masked.columns:
        masked["email"] = masked["email"].map(mask_email)
    if "card_number" in masked.columns:
        masked["card_number"] = masked["card_number"].map(mask_card)
    for bal_col in ("balance_before", "balance_after"):
        if bal_col in masked.columns:
            masked[bal_col] = "***"
    return masked


# ---------------------------------------------------------------------------
# 2. Tamper-Evident Hash-Chained Audit Logger
# ---------------------------------------------------------------------------

class AuditLogger:
    """Append-only JSONL audit trail with SHA-256 hash chaining."""

    GENESIS_HASH = "0" * 64

    def __init__(self, log_path: Optional[str] = None):
        if log_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            log_path = os.path.join(base_dir, "logs", "audit_log.jsonl")
        self.log_path = log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _compute_hash(self, prev_hash: str, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()

    def _get_last_hash(self) -> str:
        if not os.path.exists(self.log_path):
            return self.GENESIS_HASH
        last_line = ""
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last_line = line.strip()
        if not last_line:
            return self.GENESIS_HASH
        try:
            return json.loads(last_line).get("entry_hash", self.GENESIS_HASH)
        except json.JSONDecodeError:
            return self.GENESIS_HASH

    def log_event(
        self,
        actor_user: str,
        actor_role: str,
        action: str,
        resource: str,
        status: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prev_hash = self._get_last_hash()
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "actor_user": str(actor_user),
            "actor_role": str(actor_role),
            "action": str(action),
            "resource": str(resource),
            "status": str(status),
            "details": details or {},
        }
        entry_hash = self._compute_hash(prev_hash, payload)
        record = {**payload, "prev_hash": prev_hash, "entry_hash": entry_hash}

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def read_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        if not os.path.exists(self.log_path):
            return []
        entries = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    entries.append({"corrupted_line": line, "status": "CORRUPTED"})
        return entries[-limit:]

    def verify_integrity(self) -> Tuple[bool, int, str]:
        """Walk the entire hash chain to detect tampering or deletions."""
        if not os.path.exists(self.log_path):
            return True, 0, "Audit log is empty (no entries yet)."

        expected_prev = self.GENESIS_HASH
        count = 0
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    rec = json.loads(raw_line)
                except json.JSONDecodeError:
                    return False, count, f"Corrupted JSON at line {line_no}."

                if rec.get("prev_hash") != expected_prev:
                    return False, count, f"Hash chain break at line {line_no} (prev_hash mismatch)."

                payload = {
                    k: rec[k]
                    for k in ("timestamp_utc", "actor_user", "actor_role", "action", "resource", "status", "details")
                    if k in rec
                }
                recomputed = self._compute_hash(expected_prev, payload)
                if rec.get("entry_hash") != recomputed:
                    return False, count, f"Tampered record detected at line {line_no} (entry_hash mismatch)."

                expected_prev = recomputed
                count += 1

        return True, count, f"Integrity verified across {count} chained audit record(s)."


# ---------------------------------------------------------------------------
# 3. Role-Based Access Control (RBAC)
# ---------------------------------------------------------------------------

class Role(str, Enum):
    VIEWER = "VIEWER"
    ANALYST = "ANALYST"
    COMPLIANCE_OFFICER = "COMPLIANCE_OFFICER"
    ADMIN = "ADMIN"


PERMISSIONS: Dict[str, List[str]] = {
    Role.VIEWER.value: [
        "view_overview",
        "view_model_metrics",
        "view_masked_transactions",
    ],
    Role.ANALYST.value: [
        "view_overview",
        "view_model_metrics",
        "view_masked_transactions",
        "view_explanations",
        "evaluate_rules",
        "flag_transaction",
    ],
    Role.COMPLIANCE_OFFICER.value: [
        "view_overview",
        "view_model_metrics",
        "view_masked_transactions",
        "view_explanations",
        "view_audit_logs",
        "view_unmasked_pii",
        "export_audit_logs",
    ],
    Role.ADMIN.value: [
        "view_overview",
        "view_model_metrics",
        "view_masked_transactions",
        "view_explanations",
        "evaluate_rules",
        "flag_transaction",
        "view_audit_logs",
        "view_unmasked_pii",
        "export_audit_logs",
        "manage_rate_limits",
    ],
}

SENSITIVE_ACTIONS = {"view_unmasked_pii", "export_audit_logs", "flag_transaction", "manage_rate_limits"}


class RBACManager:
    """Enforces least-privilege role permissions and logs every access check."""

    def __init__(self, audit_logger: Optional[AuditLogger] = None):
        self.audit_logger = audit_logger

    def has_permission(self, role: str, action: str) -> bool:
        role_key = role.value if isinstance(role, Role) else str(role)
        return action in PERMISSIONS.get(role_key, [])

    def check_access(
        self,
        actor_user: str,
        role: str,
        action: str,
        resource: str = "dashboard",
        mfa_verified: bool = False,
    ) -> Tuple[bool, str]:
        role_key = role.value if isinstance(role, Role) else str(role)
        if not self.has_permission(role_key, action):
            msg = f"Access denied: role '{role_key}' lacks permission '{action}'."
            if self.audit_logger:
                self.audit_logger.log_event(
                    actor_user, role_key, action, resource, "DENY", {"reason": "insufficient_role"}
                )
            return False, msg

        if action in SENSITIVE_ACTIONS and not mfa_verified:
            msg = f"Step-up 2FA required before executing sensitive action '{action}'."
            if self.audit_logger:
                self.audit_logger.log_event(
                    actor_user, role_key, action, resource, "STEP_UP_2FA_REQUIRED", {"reason": "mfa_pending"}
                )
            return False, msg

        if self.audit_logger:
            self.audit_logger.log_event(
                actor_user, role_key, action, resource, "ALLOW", {"mfa_verified": mfa_verified}
            )
        return True, f"Access granted for '{action}'."

    def require_permission(self, actor_user: str, role: str, action: str, resource: str = "dashboard", mfa_verified: bool = False):
        allowed, msg = self.check_access(actor_user, role, action, resource, mfa_verified)
        if not allowed:
            raise PermissionError(msg)


# ---------------------------------------------------------------------------
# 4. 2FA Simulation (HMAC-SHA256 TOTP-style, Prototype Only)
# ---------------------------------------------------------------------------

class TwoFactorSimulator:
    """
    Simulated step-up 2FA engine using time-windowed 6-digit HMAC-SHA256 OTP codes.
    Prototype simulation ONLY — no SMS/email/authenticator gateway is connected.
    """

    def __init__(self, step_seconds: int = 60, max_attempts: int = 3, audit_logger: Optional[AuditLogger] = None):
        self.step_seconds = step_seconds
        self.max_attempts = max_attempts
        self.audit_logger = audit_logger
        self._secrets: Dict[str, bytes] = {}
        self._used_codes: Dict[str, set] = defaultdict(set)
        self._failed_attempts: Dict[str, int] = defaultdict(int)
        self._locked_until: Dict[str, float] = {}

    def _get_secret(self, user_id: str) -> bytes:
        if user_id not in self._secrets:
            self._secrets[user_id] = secrets.token_bytes(20)
        return self._secrets[user_id]

    def _totp_for_counter(self, secret: bytes, counter: int) -> str:
        msg = struct.pack(">Q", counter)
        digest = hmac.new(secret, msg, hashlib.sha256).digest()
        offset = digest[-1] & 0x0F
        code_int = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
        return f"{code_int:06d}"

    def generate_challenge(self, user_id: str, role: str = "USER") -> Dict[str, Any]:
        """Generate a simulated 6-digit OTP and return metadata for UI display."""
        now = time.time()
        if now < self._locked_until.get(user_id, 0):
            rem = int(self._locked_until[user_id] - now)
            return {"locked": True, "retry_after_seconds": rem, "code": None}

        counter = int(now // self.step_seconds)
        code = self._totp_for_counter(self._get_secret(user_id), counter)
        expires_in = self.step_seconds - int(now % self.step_seconds)

        if self.audit_logger:
            self.audit_logger.log_event(
                user_id, role, "2fa_challenge_generated", "auth_simulator", "SUCCESS",
                {"note": "simulated_otp_only", "expires_in_sec": expires_in},
            )
        return {
            "locked": False,
            "code": code,
            "counter": counter,
            "expires_in_seconds": expires_in,
            "simulation_notice": "Simulated OTP generated locally (no external SMS/email sent).",
        }

    def verify_code(self, user_id: str, submitted_code: str, role: str = "USER") -> Tuple[bool, str]:
        """Verify a submitted 6-digit code with replay protection and lockout."""
        now = time.time()
        if now < self._locked_until.get(user_id, 0):
            rem = int(self._locked_until[user_id] - now)
            return False, f"2FA locked due to repeated failures. Retry in {rem}s."

        cleaned = "".join(ch for ch in str(submitted_code) if ch.isdigit())
        counter = int(now // self.step_seconds)
        secret = self._get_secret(user_id)

        # Allow current time step only (tight prototype window)
        expected = self._totp_for_counter(secret, counter)
        replay_key = f"{counter}:{cleaned}"

        if replay_key in self._used_codes[user_id]:
            if self.audit_logger:
                self.audit_logger.log_event(
                    user_id, role, "2fa_verify", "auth_simulator", "FAILURE", {"reason": "replay_detected"}
                )
            return False, "OTP already used (replay blocked). Generate a fresh challenge."

        if hmac.compare_digest(cleaned, expected):
            self._used_codes[user_id].add(replay_key)
            self._failed_attempts[user_id] = 0
            if self.audit_logger:
                self.audit_logger.log_event(
                    user_id, role, "2fa_verify", "auth_simulator", "SUCCESS", {"method": "simulated_totp"}
                )
            return True, "2FA simulation verified successfully."

        self._failed_attempts[user_id] += 1
        attempts = self._failed_attempts[user_id]
        if attempts >= self.max_attempts:
            self._locked_until[user_id] = now + 60
            self._failed_attempts[user_id] = 0
            msg = "Too many invalid OTP attempts. Locked for 60 seconds."
            status = "LOCKED"
        else:
            msg = f"Invalid OTP ({attempts}/{self.max_attempts} attempts used)."
            status = "FAILURE"

        if self.audit_logger:
            self.audit_logger.log_event(
                user_id, role, "2fa_verify", "auth_simulator", status, {"attempts": attempts}
            )
        return False, msg


# ---------------------------------------------------------------------------
# 5. Sliding-Window Rate Limiter
# ---------------------------------------------------------------------------

DEFAULT_RATE_LIMITS: Dict[str, Tuple[int, int]] = {
    # action_name: (max_requests, window_seconds)
    "scoring_query": (20, 60),
    "2fa_verify": (5, 60),
    "unmasked_pii_lookup": (5, 60),
    "audit_export": (3, 60),
}


class RateLimiter:
    """In-memory sliding-window rate limiter per (actor_user, action)."""

    def __init__(self, limits: Optional[Dict[str, Tuple[int, int]]] = None, audit_logger: Optional[AuditLogger] = None):
        self.limits = dict(limits or DEFAULT_RATE_LIMITS)
        self.audit_logger = audit_logger
        self._events: Dict[Tuple[str, str], deque] = defaultdict(deque)

    def _prune(self, key: Tuple[str, str], window_seconds: int, now: float):
        dq = self._events[key]
        cutoff = now - window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def allow(self, actor_user: str, action: str, role: str = "USER") -> Tuple[bool, Dict[str, Any]]:
        max_req, window_sec = self.limits.get(action, (30, 60))
        now = time.time()
        key = (str(actor_user), str(action))
        self._prune(key, window_sec, now)
        dq = self._events[key]

        if len(dq) >= max_req:
            retry_after = max(1, int(window_sec - (now - dq[0])))
            info = {
                "action": action,
                "used": len(dq),
                "limit": max_req,
                "window_seconds": window_sec,
                "remaining": 0,
                "retry_after_seconds": retry_after,
            }
            if self.audit_logger:
                self.audit_logger.log_event(
                    actor_user, role, f"rate_limit:{action}", "rate_limiter", "RATE_LIMITED", info
                )
            return False, info

        dq.append(now)
        info = {
            "action": action,
            "used": len(dq),
            "limit": max_req,
            "window_seconds": window_sec,
            "remaining": max_req - len(dq),
            "retry_after_seconds": 0,
        }
        return True, info

    def status(self, actor_user: str) -> List[Dict[str, Any]]:
        now = time.time()
        rows = []
        for action, (max_req, window_sec) in self.limits.items():
            key = (str(actor_user), action)
            self._prune(key, window_sec, now)
            used = len(self._events[key])
            rows.append({
                "action": action,
                "used": used,
                "limit": max_req,
                "remaining": max(0, max_req - used),
                "window_seconds": window_sec,
            })
        return rows
