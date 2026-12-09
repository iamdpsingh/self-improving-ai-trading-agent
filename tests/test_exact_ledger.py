"""Independent accounting references: no calls to the strategy or simulation engine."""

import copy
import json
import subprocess
from datetime import UTC, datetime
from decimal import localcontext
from fractions import Fraction

import pytest
from fastapi.testclient import TestClient

from self_improving_trading_agent.api import create_app
from self_improving_trading_agent.ledger import load_ledger_json, reconcile_ledger
from self_improving_trading_agent.security import AgentDatabase, AuthStore, verify_audit_chain

NOW = datetime(2026, 12, 9, tzinfo=UTC)
WHEN = "2026-12-08T12:00:00Z"


def event(kind, sequence, **data):
    if kind == "dividend":
        data.setdefault("record_at", WHEN)
    return {
        "kind": kind,
        "event_id": f"e{sequence}",
        "sequence": sequence,
        "effective_at": WHEN,
        "published_at": WHEN,
        "captured_at": WHEN,
        "source_id": "fixture",
        "rights": "synthetic",
        **data,
    }


def tape(events, **kwargs):
    return {
        "schema_version": "research-ledger-request-v1",
        "base_currency": "USD",
        "as_of": "2026-12-08T13:00:00Z",
        "currency_scales": {"USD": 2},
        "instruments": [
            {"instrument": "ABC", "currency": "USD", "quantity_step": "0.1", "price_tick": "0.01"}
        ],
        "events": events,
        **kwargs,
    }


def policy(actor="researcher"):
    return {
        "schema_version": "research-ledger-policy-v1",
        "principal": actor,
        "permitted_sources": ["fixture"],
        "permitted_rights": ["synthetic"],
    }


def run(raw):
    return reconcile_ledger(raw, policy(), "researcher", now=NOW)["data"]


def example():
    return tape(
        [
            event("cash", 1, currency="USD", amount="1000.00"),
            event("fill", 2, instrument="ABC", quantity="2", price="100.00", fee="1.00"),
            event("fill", 3, instrument="ABC", quantity="-1", price="110.00", fee="0.50"),
            event("dividend", 4, instrument="ABC", per_unit="0.25"),
            event("mark", 5, instrument="ABC", price="105.00"),
        ]
    )


def test_hand_calculated_cash_fee_fifo_and_income():
    result = run(example())
    assert result["cash"] == {"USD": "908.75"}
    assert result["net_asset_value"] == "1013.75"
    assert result["realized_pnl"] == {"USD": "10.00"}
    assert result["fees"] == {"USD": "1.50"}
    assert result["dividend_income"] == {"USD": "0.25"}
    assert result["positions"][0]["unrealized_pnl"] == "5.00"
    assert result["positions"][0]["quantity"] == {"numerator": "1", "denominator": "1"}
    # Independent conservation reference uses Fraction and posted cents.
    assert Fraction(result["net_asset_value"]) == 1000 + 10 + 5 + Fraction(1, 4) - Fraction(3, 2)


def test_fifo_partial_close_not_average_cost():
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="2000"),
            event("fill", 2, instrument="ABC", quantity="1", price="100"),
            event("fill", 3, instrument="ABC", quantity="1", price="200"),
            event("fill", 4, instrument="ABC", quantity="-1.5", price="300"),
            event("mark", 5, instrument="ABC", price="300"),
        ]
    )
    result = run(raw)
    assert result["realized_pnl"] == {"USD": "250.00"}
    assert result["positions"][0]["signed_cost_basis"] == {"numerator": "100", "denominator": "1"}
    assert result["net_asset_value"] == "2300.00"


def test_short_cover_dividend_liability_and_mark():
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="1000"),
            event("fill", 2, instrument="ABC", quantity="-3", price="100", fee="1"),
            event("fill", 3, instrument="ABC", quantity="2", price="90", fee="2"),
            event("dividend", 4, instrument="ABC", per_unit="2"),
            event("mark", 5, instrument="ABC", price="80"),
        ],
        allow_shorts=True,
    )
    result = run(raw)
    assert result["cash"] == {"USD": "1115.00"}
    assert result["net_asset_value"] == "1035.00"
    assert result["realized_pnl"] == {"USD": "20.00"}
    assert result["dividend_income"] == {"USD": "-2.00"}
    assert result["positions"][0]["unrealized_pnl"] == "20.00"


def test_sign_flip_allocates_settled_cash_once():
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="1000"),
            event("fill", 2, instrument="ABC", quantity="1", price="100"),
            event("fill", 3, instrument="ABC", quantity="-3", price="110"),
            event("fill", 4, instrument="ABC", quantity="2", price="90"),
        ],
        allow_shorts=True,
    )
    result = run(raw)
    assert result["net_asset_value"] == "1050.00"
    assert result["realized_pnl"] == {"USD": "50.00"}
    assert result["positions"][0]["quantity"] == {"numerator": "0", "denominator": "1"}


def test_split_keeps_rational_basis_and_invalidates_old_mark():
    events = [
        event("cash", 1, currency="USD", amount="1000"),
        event("fill", 2, instrument="ABC", quantity="1", price="100"),
        event("mark", 3, instrument="ABC", price="100"),
        event("split", 4, instrument="ABC", factor="3"),
    ]
    result = run(tape(events))
    assert result["state"] == "UNAVAILABLE" and result["net_asset_value"] is None
    result = run(
        tape(
            [
                *events,
                event("fill", 5, instrument="ABC", quantity="-1", price="40"),
                event("mark", 6, instrument="ABC", price="40"),
            ]
        )
    )
    assert result["realized_pnl"] == {"USD": "6.67"}
    assert result["positions"][0]["signed_cost_basis"] == {"numerator": "200", "denominator": "3"}
    assert result["net_asset_value"] == "1020.00"


def test_currency_fx_valuation_and_unknown_fx():
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="1000"),
            event("cash", 2, currency="EUR", amount="100"),
            event("fx", 3, currency="EUR", base_per_unit="1.25"),
        ],
        currency_scales={"USD": 2, "EUR": 2},
    )
    assert run(raw)["net_asset_value"] == "1125.00"
    raw["events"].pop()
    result = run(raw)
    assert result["state"] == "UNAVAILABLE" and result["net_asset_value"] is None
    assert result["unavailable"] == ["missing_or_stale_fx:EUR"]


def test_exact_retry_no_double_cash_and_conflict_fails():
    raw = example()
    raw["events"].insert(1, copy.deepcopy(raw["events"][0]))
    result = run(raw)
    assert result["duplicate_retries"] == 1 and result["net_asset_value"] == "1013.75"
    raw["events"][1]["amount"] = "999"
    with pytest.raises(ValueError, match="Conflicting"):
        run(raw)


def test_precision_and_global_decimal_context_do_not_change_accounting():
    with localcontext() as ctx:
        ctx.prec = 5
        low = run(example())
    with localcontext() as ctx:
        ctx.prec = 60
        high = run(example())
    assert low == high


@pytest.mark.parametrize(
    "value", [100.0, float("inf"), "NaN", "1e3", "0.0000000000000000001", "9" * 35]
)
def test_financial_transport_rejects_floats_and_ambiguous_precision(value):
    raw = example()
    raw["events"][0]["amount"] = value
    with pytest.raises(ValueError):
        run(raw)


@pytest.mark.parametrize(
    "change",
    [
        {"quantity": "0"},
        {"quantity": "0.01"},
        {"price": "100.001"},
        {"fee": "0.001"},
        {"quantity": "-3"},
    ],
)
def test_units_settlement_and_short_permission(change):
    raw = example()
    raw["events"][1].update(change)
    with pytest.raises(ValueError):
        run(raw)


def test_insufficient_cash_duplicate_instrument_and_bad_split():
    raw = example()
    raw["events"][0]["amount"] = "100"
    with pytest.raises(ValueError, match="Negative cash"):
        run(raw)
    raw = example()
    raw["instruments"] *= 2
    with pytest.raises(ValueError, match="Duplicate instrument"):
        run(raw)
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="1000"),
            event("fill", 2, instrument="ABC", quantity="0.1", price="100"),
            event("split", 3, instrument="ABC", factor="0.5"),
        ]
    )
    with pytest.raises(ValueError, match="fractional"):
        run(raw)


def test_rights_and_principal_admission_before_calculation():
    raw = example()
    with pytest.raises(ValueError, match="permission"):
        reconcile_ledger(raw, policy(), "intruder", now=NOW)
    raw["events"].append({"source_id": "denied", "amount": "PRIVATE INVALID VALUE"})
    assert run(raw)["net_asset_value"] == "1013.75"
    raw["events"][0]["rights"] = "unknown"
    with pytest.raises(ValueError, match="rights"):
        run(raw)


def test_future_cutoff_capture_and_stale_marks():
    raw = example()
    raw["events"][-1]["published_at"] = "2026-12-08T14:00:00Z"
    assert run(raw)["state"] == "UNAVAILABLE"
    raw = example()
    raw["events"][0]["captured_at"] = "2027-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="Future capture"):
        run(raw)
    raw = example()
    raw["as_of"] = "2027-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="future ledger"):
        run(raw)
    raw = example()
    raw["max_mark_age_seconds"] = 1
    assert run(raw)["state"] == "UNAVAILABLE"


def test_event_ordering_and_unknown_contracts_reject():
    raw = example()
    raw["events"][1]["sequence"] = 1
    with pytest.raises(ValueError, match="sequence"):
        run(raw)
    raw = example()
    raw["events"][1]["instrument"] = "MISSING"
    with pytest.raises(ValueError, match="Unknown instrument"):
        run(raw)
    raw = example()
    raw["surprise"] = True
    with pytest.raises(ValueError):
        run(raw)


@pytest.mark.parametrize("content", ['{"events":[],"events":[]}', '{"v":NaN}', "x" * 2000001])
def test_strict_bounded_json_loader(tmp_path, content):
    file = tmp_path / "input.json"
    file.write_text(content)
    with pytest.raises(ValueError):
        load_ledger_json(file)


def test_api_uses_host_policy_and_rejects_viewer_before_execution(tmp_path, monkeypatch):
    root = tmp_path / "agent"
    tokens = AuthStore(root).initialize()
    import self_improving_trading_agent.api as api

    called = []
    original = api.reconcile_ledger

    def spy(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "reconcile_ledger", spy)
    with TestClient(create_app(str(root))) as client:

        def headers(role):
            return {"Authorization": "Bearer " + tokens[role]}

        assert (
            client.post(
                "/v1/ledger/reconcile", headers=headers("viewer"), json=example()
            ).status_code
            == 403
        )
        assert called == []
        assert (
            client.post(
                "/v1/ledger/reconcile", headers=headers("researcher"), json=example()
            ).status_code
            == 503
        )
        policies = root / "ledger-policies"
        policies.mkdir(mode=0o700)
        file = policies / "researcher.json"
        file.write_text(json.dumps(policy()))
        file.chmod(0o600)
        response = client.post(
            "/v1/ledger/reconcile", headers=headers("researcher"), json=example()
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"]["net_asset_value"] == "1013.75"
        assert response.headers["cache-control"] == "private, no-store"
        changed = example()
        changed["policy"] = policy("intruder")
        response = client.post("/v1/ledger/reconcile", headers=headers("researcher"), json=changed)
        assert response.status_code == 400 and "extra_forbidden" not in response.text
        file.chmod(0o666)
        assert (
            client.post(
                "/v1/ledger/reconcile", headers=headers("researcher"), json=example()
            ).status_code
            == 400
        )
    assert verify_audit_chain(AgentDatabase(root))["valid"]


def test_real_cli_reports_exact_money_and_redacts_bad_tape(tmp_path):
    raw = tmp_path / "tape.json"
    raw.write_text(json.dumps(example()))
    pol = tmp_path / "policy.json"
    pol.write_text(json.dumps(policy()))
    import sys

    command = [
        sys.executable,
        "-c",
        "from self_improving_trading_agent.cli import main;main()",
        "ledger-reconcile",
        "--file",
        str(raw),
        "--ledger-policy",
        str(pol),
        "--principal",
        "researcher",
        "--root",
        str(tmp_path / "state"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)  # noqa: S603 -- fixed interpreter/code and local fixture paths
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["data"]["net_asset_value"] == "1013.75"
    broken = example()
    broken["events"][0]["amount"] = "PRIVATE-INVALID-ACCOUNT-VALUE"
    raw.write_text(json.dumps(broken))
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)  # noqa: S603 -- fixed interpreter/code and local fixture paths
    assert result.returncode == 2
    assert "PRIVATE-INVALID" not in result.stderr and not result.stdout


def test_dividend_entitlement_uses_record_inventory_not_payment_inventory():
    raw = tape(
        [
            event("cash", 1, currency="USD", amount="1000"),
            event("fill", 2, instrument="ABC", quantity="2", price="100"),
            event("fill", 3, instrument="ABC", quantity="-1", price="100"),
            event("dividend", 4, instrument="ABC", per_unit="1", record_at="2026-12-08T12:00:01Z"),
            event("mark", 5, instrument="ABC", price="100"),
        ]
    )
    for index, e in enumerate(raw["events"]):
        when = f"2026-12-08T12:00:0{index}Z"
        e.update(effective_at=when, published_at=when, captured_at=when)
    assert run(raw)["dividend_income"] == {"USD": "2.00"}
    assert run(raw)["net_asset_value"] == "1002.00"
    raw["events"][3]["record_at"] = "2026-12-08T11:00:00Z"
    with pytest.raises(ValueError, match="record time"):
        run(raw)


def test_decimal_context_cannot_weaken_input_range():
    raw = example()
    raw["events"][0]["amount"] = "1000000000000000000.001"
    with localcontext() as ctx:
        ctx.prec = 5
        with pytest.raises(ValueError, match="precision/range"):
            run(raw)
