"""
Unit tests for RBI-aligned security controls prototype (`src/security/rbi_security.py`).
"""

import os
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from security.rbi_security import (
    AuditLogger,
    RBACManager,
    RateLimiter,
    Role,
    TwoFactorSimulator,
    mask_account,
    mask_card,
    mask_email,
    mask_transaction_record,
)


def test_masking():
    assert mask_account("CC_0042") == "CC_**42"
    assert mask_card("4111-2222-3333-4444") == "XXXX-XXXX-XXXX-4444"
    assert mask_email("analyst@bank.in") == "a***@bank.in"
    masked = mask_transaction_record({"cc_num": "CC_0042", "balance_before": 1500.0, "amt": 250.0})
    assert masked["cc_num"] == "CC_**42"
    assert masked["balance_before"] == "***"
    assert masked["amt"] == 250.0
    print("[PASS] Data masking tests passed.")


def test_audit_log_hash_chain():
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "audit.jsonl")
        logger = AuditLogger(log_path)
        logger.log_event("u1", "VIEWER", "view_overview", "home", "ALLOW")
        logger.log_event("u2", "ADMIN", "view_unmasked_pii", "tx_1", "DENY")

        ok, count, msg = logger.verify_integrity()
        assert ok and count == 2, f"Expected valid chain of 2, got {(ok, count, msg)}"

        # Tamper with line 1 and confirm detection
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        tampered = content.replace("VIEWER", "ADMIN", 1)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(tampered)

        ok2, _, msg2 = logger.verify_integrity()
        assert not ok2, f"Expected tamper detection, got valid: {msg2}"
        print(f"[PASS] Audit hash chain & tamper detection passed ({msg2}).")


def test_rbac_and_2fa():
    with tempfile.TemporaryDirectory() as tmp:
        logger = AuditLogger(os.path.join(tmp, "audit.jsonl"))
        rbac = RBACManager(logger)
        tfa = TwoFactorSimulator(step_seconds=60, max_attempts=3, audit_logger=logger)

        # Viewer denied sensitive PII access
        ok, _ = rbac.check_access("u1", Role.VIEWER.value, "view_unmasked_pii", "tx_1", mfa_verified=True)
        assert not ok

        # Compliance Officer requires step-up 2FA for unmasked PII
        ok, msg = rbac.check_access("c1", Role.COMPLIANCE_OFFICER.value, "view_unmasked_pii", "tx_1", mfa_verified=False)
        assert not ok and "2FA" in msg

        # Generate and verify simulated OTP
        ch = tfa.generate_challenge("c1", Role.COMPLIANCE_OFFICER.value)
        assert not ch["locked"] and len(ch["code"]) == 6
        ok, _ = tfa.verify_code("c1", ch["code"], Role.COMPLIANCE_OFFICER.value)
        assert ok

        # Replay of same OTP must be blocked
        ok_replay, msg_replay = tfa.verify_code("c1", ch["code"], Role.COMPLIANCE_OFFICER.value)
        assert not ok_replay and "replay" in msg_replay.lower()

        # Compliance Officer now permitted with MFA verified
        ok, _ = rbac.check_access("c1", Role.COMPLIANCE_OFFICER.value, "view_unmasked_pii", "tx_1", mfa_verified=True)
        assert ok

        # Lockout after 3 bad attempts
        for _ in range(3):
            ok_bad, _ = tfa.verify_code("bad_user", "000000", "VIEWER")
            assert not ok_bad
        ch_locked = tfa.generate_challenge("bad_user", "VIEWER")
        assert ch_locked["locked"]
        print("[PASS] RBAC, 2FA simulation, replay protection, and lockout tests passed.")


def test_rate_limiter():
    with tempfile.TemporaryDirectory() as tmp:
        logger = AuditLogger(os.path.join(tmp, "audit.jsonl"))
        rl = RateLimiter(limits={"test_op": (2, 60)}, audit_logger=logger)

        ok1, _ = rl.allow("u1", "test_op", "ANALYST")
        ok2, _ = rl.allow("u1", "test_op", "ANALYST")
        ok3, info3 = rl.allow("u1", "test_op", "ANALYST")
        assert ok1 and ok2 and not ok3 and info3["remaining"] == 0

        logs = logger.read_logs()
        assert any(e["status"] == "RATE_LIMITED" for e in logs)
        print("[PASS] Rate limiter throttling & audit logging tests passed.")


if __name__ == "__main__":
    test_masking()
    test_audit_log_hash_chain()
    test_rbac_and_2fa()
    test_rate_limiter()
    print("ALL SECURITY MODULE TESTS PASSED.")
