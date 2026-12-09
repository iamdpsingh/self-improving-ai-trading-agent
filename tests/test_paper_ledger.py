import copy
import json
import sys
from datetime import UTC, datetime, timedelta

import pytest

from self_improving_trading_agent.ledger import reconcile_ledger
from self_improving_trading_agent.paper_ledger import main, run

START = datetime(2026, 1, 1, tzinfo=UTC)
NOW = START + timedelta(days=1)


def event(kind, i, **kwargs):
    stamp = (START + timedelta(milliseconds=i)).isoformat()
    return {
        "kind": kind,
        "event_id": f"event-{i}",
        "source_id": "source-" + kind,
        "rights": "synthetic",
        "effective_at": stamp,
        "captured_at": stamp,
        "published_at": stamp,
        **kwargs,
    }


def quote(i, bid, ask, quantity, mark):
    return event("quote", i, bid=bid, ask=ask, bid_size=quantity, ask_size=quantity, mark=mark)


@pytest.fixture
def case():
    cutoff = (START + timedelta(seconds=3)).isoformat()
    request = {
        "schema_version": "exact-paper-v1",
        "as_of": cutoff,
        "starting_cash": "1000",
        "currency": "USD",
        "cash_places": 2,
        "instrument": {
            "instrument": "XYZ",
            "currency": "USD",
            "quantity_step": "1",
            "price_tick": ".01",
        },
        "inputs": [
            event("risk", 0, ready=True, valid_until=(START + timedelta(seconds=4)).isoformat()),
            event("order", 10, side="buy", quantity="3", limit="101"),
            quote(20, "99", "100", "8", "100"),
            quote(200, "99", "100", "2", "100"),
            quote(400, "100", "101", "1", "101"),
            event("order", 600, side="sell", quantity="1"),
            quote(800, "110", "111", "1", "111"),
        ],
    }
    request["instrument"]["price_tick"] = "0.01"
    policy = {
        "schema_version": "exact-paper-policy-v1",
        "principal": "researcher",
        "signal_sources": ["source-order"],
        "quote_sources": ["source-quote"],
        "risk_source": "source-risk",
        "permitted_rights": ["synthetic"],
        "maximum_starting_cash": "1000",
        "maximum_position": "4",
        "maximum_fill_notional": "250",
        "fee_bps": "10",
        "latency_ms": 100,
        "quote_age_seconds": 10,
    }
    return request, policy


def test_exact_cash_fees_realized_fifo_and_duplicate_retry(case):
    request, policy = case
    request["inputs"].insert(4, copy.deepcopy(request["inputs"][3]))
    out = run(request, policy, "researcher", now=NOW)
    assert out["ledger"]["cash"] == {"USD": "808.59"}
    assert out["ledger"]["fees"] == {"USD": "0.41"}
    assert out["ledger"]["realized_pnl"] == {"USD": "10.00"}
    assert out["ledger"]["net_asset_value"] == "1030.59"
    assert len(out["orders"]["event-10"]["fills"]) == 2
    assert [r["quote_id"] for r in out["orders"]["event-10"]["fills"]] == ["event-200", "event-400"]
    audited = reconcile_ledger(out["ledger_request"], out["ledger_policy"], "researcher", now=NOW)
    assert audited["output_sha256"] == out["ledger_output_sha256"]
    assert out == run(request, policy, "researcher", now=NOW)


def test_expired_risk_never_reactivates_an_old_order(case):
    request, policy = case
    request["inputs"][0]["valid_until"] = (START + timedelta(milliseconds=50)).isoformat()
    request["inputs"].insert(
        3, event("risk", 160, ready=True, valid_until=(START + timedelta(seconds=4)).isoformat())
    )
    out = run(request, policy, "researcher", now=NOW)
    assert out["orders"]["event-10"]["status"] == "CANCELLED_BY_RISK"
    assert out["orders"]["event-600"]["status"] == "REJECTED_BY_LIMIT"
    assert out["ledger"]["cash"] == {"USD": "1000.00"}


def test_malformed_denied_data_is_never_parsed_and_position_limit_stops_fill(case):
    request, policy = case
    request["inputs"].insert(1, {"kind": "quote", "source_id": "denied", "bid": "bad"})
    policy["maximum_position"] = "1"
    out = run(request, policy, "researcher", now=NOW)
    assert out["orders"]["event-10"]["status"] == "REJECTED_BY_LIMIT"
    assert out["ledger"]["cash"] == {"USD": "1000.00"}
    with pytest.raises(ValueError, match="permission"):
        run(request, policy, "unauthorized", now=NOW)
    policy["signal_sources"].append(policy["risk_source"])
    with pytest.raises(ValueError, match="Separate"):
        run(request, policy, "researcher", now=NOW)


def test_cli_redacts_conflicting_duplicate_and_processes_original(
    case, tmp_path, monkeypatch, capsys
):
    request, policy = case
    path = tmp_path / "tape.json"
    grants = tmp_path / "policy.json"
    path.write_text(json.dumps(request))
    grants.write_text(json.dumps(policy))
    monkeypatch.setattr(
        sys,
        "argv",
        ["paper", "--file", str(path), "--policy", str(grants), "--principal", "researcher"],
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "offline_simulated_fills"
    duplicate = {**request["inputs"][3], "ask": "102"}
    request["inputs"].insert(4, duplicate)
    path.write_text(json.dumps(request))
    assert main() == 2
    assert not capsys.readouterr().out
