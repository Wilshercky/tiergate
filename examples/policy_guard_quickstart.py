#!/usr/bin/env python3
"""Offline core-only Policy Document + standalone ToolGuard quickstart.

Runs with zero optional extras, zero network calls, and zero leftover files.

Optional YAML Policy Document support (`pip install "tiergate[yaml]"`):
    from tiergate.guard import load_tool_policy

    policy = load_tool_policy(
        "policy.yaml",
        functions=[lookup_order, issue_refund, drop_database],
    )
"""

from __future__ import annotations

import stat
import tempfile
from pathlib import Path

from tiergate.audit import AuditEvent, JsonlAuditSink
from tiergate.guard import ApprovalRequest, ToolGuard, ToolPolicyDeniedError, loads_tool_policy

_DEMO_KEY_SENTINEL = "demo-secret-key-999"

POLICY_JSON = """
{
  "schema_version": 1,
  "rules": {
    "lookup_order": {
      "verdict": "allow",
      "args": {"order_id": {"type": "str", "pattern": "^ORD-[0-9]{4}$"}}
    },
    "issue_refund": {
      "verdict": "require_approval",
      "args": {
        "order_id": {"type": "str", "min_length": 4, "max_length": 16},
        "amount_usd": {"type": "float", "gt": 0.0, "le": 500.0},
        "api_key": {"type": "str", "min_length": 4}
      }
    },
    "drop_database": {"verdict": "deny", "args": {}}
  }
}
"""


def lookup_order(order_id: str) -> dict[str, str]:
    """Read-only order lookup (allowed by policy)."""
    return {"order_id": order_id, "status": "paid"}


def issue_refund(order_id: str, amount_usd: float, api_key: str) -> dict[str, object]:
    """Mutating refund tool (requires human approval within TTL)."""
    del api_key
    return {"order_id": order_id, "amount_usd": amount_usd, "status": "refunded"}


def drop_database() -> dict[str, str]:
    """Destructive operation (explicitly denied by policy)."""
    return {"status": "dropped"}


def main() -> int:
    # Deterministic clock for repeatable offline TTL checks (60s approval window).
    now = [1_700_000_000.0]
    seen_requests: list[ApprovalRequest] = []
    delay_seconds = [5.0]

    def approve(req: ApprovalRequest) -> bool:
        seen_requests.append(req)
        now[0] += delay_seconds[0]
        return True

    # Core ~10-line flow: load Policy Document, wrap with ToolGuard + JsonlAuditSink.
    policy = loads_tool_policy(POLICY_JSON, functions=[lookup_order, issue_refund, drop_database])
    with tempfile.TemporaryDirectory(prefix="tiergate-guard-demo-") as tmp_dir:
        audit_path = Path(tmp_dir) / "audit.jsonl"
        with JsonlAuditSink(audit_path) as sink:
            guard = ToolGuard(
                policy,
                approval_handler=approve,
                approval_ttl_seconds=60.0,
                audit_sink=sink,
                clock=lambda: now[0],
            )
            allowed = guard.call(lookup_order, order_id="ORD-1001")
            refunded = guard.call(
                issue_refund, order_id="ORD-1001", amount_usd=49.5, api_key=_DEMO_KEY_SENTINEL
            )

            # Past-TTL approval fails closed with confirmation_expired.
            delay_seconds[0] = 61.0
            try:
                guard.call(
                    issue_refund, order_id="ORD-1001", amount_usd=49.5, api_key=_DEMO_KEY_SENTINEL
                )
            except ToolPolicyDeniedError as exc:
                expired_reason = exc.decision.reason_code.value
            else:
                raise RuntimeError("Expected confirmation_expired on stale approval")

            # Explicit deny fails closed with policy_denied.
            try:
                guard.call(drop_database)
            except ToolPolicyDeniedError as exc:
                denied_reason = exc.decision.reason_code.value
            else:
                raise RuntimeError("Expected policy_denied for drop_database")

        raw_jsonl = audit_path.read_text(encoding="utf-8")
        events = [AuditEvent.model_validate_json(line) for line in raw_jsonl.splitlines() if line]
        file_mode = oct(stat.S_IMODE(audit_path.stat().st_mode))
        if _DEMO_KEY_SENTINEL in raw_jsonl:
            raise RuntimeError("Secret leaked into JSONL audit trail")

    req0 = seen_requests[0]
    if _DEMO_KEY_SENTINEL in req0.readback_summary or req0.expires_at_utc is None:
        raise RuntimeError("ApprovalRequest redaction or TTL metadata check failed")

    print("TierGate Policy Document + ToolGuard Quickstart")
    print(f"allow: lookup_order -> {allowed}")
    print(f"approved: issue_refund -> {refunded}")
    print(f"redacted_readback: {req0.readback_summary} (sha256={req0.call_sha256[:12]}...)")
    print(f"expired: {expired_reason}")
    print(f"denied: {denied_reason}")
    print(f"audit_jsonl: {file_mode} ({len(events)} validated events, temp cleaned)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
