"""Cash-only paper execution on an admitted quote tape with exact ledger reconciliation."""

import argparse
import sys
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Annotated, Literal

from pydantic import Field

from .ledger import (
    ID,
    Currency,
    Instrument,
    LedgerPolicy,
    Model,
    Nonnegative,
    Positive,
    Timestamp,
    _utc,
    canonical,
    digest,
    load_ledger_json,
    reconcile_ledger,
)

Rights = Literal["synthetic", "public", "licensed"]


class Input(Model):
    event_id: ID
    source_id: ID
    rights: Rights
    effective_at: Timestamp
    published_at: Timestamp
    captured_at: Timestamp


class Signal(Input):
    kind: Literal["order"]
    quantity: Positive
    side: Literal["buy", "sell"]
    limit: Positive | None = None


class Quote(Input):
    kind: Literal["quote"]
    bid: Positive
    ask: Positive
    bid_size: Nonnegative
    ask_size: Nonnegative
    mark: Positive


class Risk(Input):
    kind: Literal["risk"]
    ready: bool
    valid_until: Timestamp


class Tape(Model):
    schema_version: Literal["exact-paper-v1"]
    as_of: Timestamp
    starting_cash: Positive
    currency: Currency
    cash_places: Annotated[int, Field(ge=0, le=8)]
    instrument: Instrument
    inputs: Annotated[
        list[Annotated[Signal | Quote | Risk, Field(discriminator="kind")]],
        Field(min_length=1, max_length=1000),
    ]


class PaperPolicy(Model):
    schema_version: Literal["exact-paper-policy-v1"]
    principal: ID
    signal_sources: Annotated[list[ID], Field(min_length=1, max_length=1000)]
    quote_sources: Annotated[list[ID], Field(min_length=1, max_length=1000)]
    risk_source: ID
    permitted_rights: Annotated[list[Rights], Field(min_length=1)]
    maximum_starting_cash: Positive
    maximum_position: Positive
    maximum_fill_notional: Positive
    fee_bps: Annotated[Nonnegative, Field(le=1000)]
    latency_ms: Annotated[int, Field(ge=1, le=86400000)]
    quote_age_seconds: Annotated[int, Field(ge=1, le=3600)]


def run(raw, policy_raw, principal, *, now=None):
    policy = PaperPolicy.model_validate(policy_raw)
    if principal != policy.principal:
        raise ValueError("Paper research permission denied")
    if {policy.risk_source} & (set(policy.signal_sources) | set(policy.quote_sources)) or set(
        policy.signal_sources
    ) & set(policy.quote_sources):
        raise ValueError("Separate signal, market and risk authorities required")
    cutoff = _utc(raw.get("as_of"))
    clock = now or datetime.now(UTC)
    if clock.tzinfo is None or clock.utcoffset().total_seconds() or cutoff > clock:
        raise ValueError("Aware UTC cutoff required")
    envelopes = raw.get("inputs")
    if not isinstance(envelopes, list) or not 1 <= len(envelopes) <= 1000:
        raise ValueError("Bounded paper input tape required")
    permitted = {
        "order": set(policy.signal_sources),
        "quote": set(policy.quote_sources),
        "risk": {policy.risk_source},
    }
    inputs = []
    for item in envelopes:
        if not isinstance(item, dict) or not isinstance(item.get("kind"), str):
            raise ValueError("Invalid paper event envelope")
        if item.get("source_id") not in permitted.get(item["kind"], set()):
            continue
        if item.get("rights") not in policy.permitted_rights:
            raise ValueError("Unknown or ungranted data rights")
        captured = _utc(item.get("captured_at"))
        if captured > clock:
            raise ValueError("Future capture timestamp")
        if max(_utc(item.get("effective_at")), _utc(item.get("published_at")), captured) <= cutoff:
            inputs.append(item)
    tape = Tape.model_validate({**raw, "inputs": inputs})
    if (
        tape.instrument.currency != tape.currency
        or tape.starting_cash > policy.maximum_starting_cash
    ):
        raise ValueError("Unsupported currency or starting balance")
    order_count = sum(isinstance(item, Signal) for item in tape.inputs)
    quote_count = sum(isinstance(item, Quote) for item in tape.inputs)
    if order_count * quote_count > 50_000:
        raise ValueError("Paper matching budget exceeded")
    with localcontext(Context(prec=180)):
        return _simulate(tape, policy, principal, clock)


def _simulate(tape, policy, principal, clock):
    quantum = Decimal(1).scaleb(-tape.cash_places)

    def money(amount):
        return amount.quantize(quantum, rounding=ROUND_HALF_EVEN)

    if money(tape.starting_cash) != tape.starting_cash:
        raise ValueError("Starting cash exceeds settlement precision")
    cash = money(tape.starting_cash)
    units = Decimal(0)
    tick = tape.instrument.price_tick
    step = tape.instrument.quantity_step
    ledger = []
    orders = {}
    seen = {}
    risk = None
    last_at = None
    used = set()

    def post(parent, when, kind, **fields):
        if len(ledger) >= 10000:
            raise ValueError("Paper ledger event limit exceeded")
        identity = f"sim-{len(ledger) + 1}"
        ledger.append(
            {
                "kind": kind,
                "event_id": identity,
                "sequence": len(ledger) + 1,
                "effective_at": when.isoformat(),
                "published_at": parent.published_at.isoformat(),
                "captured_at": parent.captured_at.isoformat(),
                "source_id": parent.source_id,
                "rights": parent.rights,
                **fields,
            }
        )
        used.add(parent.source_id)
        return identity

    def ready(at):
        return risk is not None and risk.ready and at < risk.valid_until

    for item in tape.inputs:
        when = max(item.effective_at, item.published_at, item.captured_at)
        fingerprint = digest(item.model_dump(mode="json"))
        if item.event_id in seen:
            if seen[item.event_id] != fingerprint:
                raise ValueError("Conflicting repeated input ID")
            continue
        seen[item.event_id] = fingerprint
        if last_at is None:
            post(item, when, "cash", currency=tape.currency, amount=format(cash, "f"))
        elif when < last_at:
            raise ValueError("Nondecreasing system-known ordering required")
        last_at = when
        if not ready(when) or isinstance(item, Risk) and not item.ready:
            for order in orders.values():
                if order["status"] == "PENDING":
                    order["status"] = "CANCELLED_BY_RISK"
        if isinstance(item, Risk):
            risk = item
        elif isinstance(item, Signal):
            if item.quantity % step or item.limit is not None and item.limit % tick:
                raise ValueError("Order violates tick or lot")
            orders[item.event_id] = {
                "remaining": item.quantity,
                "order": item,
                "decision_at": when,
                "status": "PENDING" if ready(when) else "REJECTED_BY_RISK",
                "fills": [],
            }
        else:
            if (
                item.bid >= item.ask
                or any(x % tick for x in (item.bid, item.ask, item.mark))
                or any(x % step for x in (item.bid_size, item.ask_size))
            ):
                raise ValueError("Quote violates spread, tick or lot")
            if when - item.effective_at > timedelta(seconds=policy.quote_age_seconds):
                continue
            post(
                item,
                when,
                "mark",
                instrument=tape.instrument.instrument,
                price=format(item.mark, "f"),
            )
            liquidity = {"buy": item.ask_size, "sell": item.bid_size}
            for count, state in enumerate(orders.values()):
                if state["status"] != "PENDING":
                    continue
                if when - state["decision_at"] < timedelta(milliseconds=policy.latency_ms):
                    continue
                order = state["order"]
                buy = order.side == "buy"
                price = item.ask if buy else item.bid
                if order.limit is not None and (
                    price > order.limit if buy else price < order.limit
                ):
                    continue
                quantity = min(state["remaining"], liquidity[order.side])
                notional = money(quantity * price)
                fee = money(notional * policy.fee_bps / 10000)
                next_units = units + (quantity if buy else -quantity)
                next_cash = cash + (-notional if buy else notional) - fee
                if quantity == 0 or notional == 0:
                    continue
                if (
                    quantity * price > policy.maximum_fill_notional
                    or not 0 <= next_units <= policy.maximum_position
                    or next_cash < 0
                ):
                    state["status"] = "REJECTED_BY_LIMIT"
                    continue
                event_id = post(
                    item,
                    when,
                    "fill",
                    instrument=tape.instrument.instrument,
                    quantity=format(quantity if buy else -quantity, "f"),
                    price=format(price, "f"),
                    fee=format(fee, "f"),
                )
                state["fills"].append(
                    {"ledger_event_id": event_id, "quote_id": item.event_id, "fifo_index": count}
                )
                state["remaining"] -= quantity
                liquidity[order.side] -= quantity
                cash, units = next_cash, next_units
                if not state["remaining"]:
                    state["status"] = "FILLED"
    if not ready(tape.as_of):
        for state in orders.values():
            if state["status"] == "PENDING":
                state["status"] = "CANCELLED_BY_RISK"
    instrument = tape.instrument.model_dump()
    for field in ("quantity_step", "price_tick"):
        instrument[field] = format(instrument[field], "f")
    request = {
        "schema_version": "research-ledger-request-v1",
        "base_currency": tape.currency,
        "as_of": tape.as_of.isoformat(),
        "currency_scales": {tape.currency: tape.cash_places},
        "instruments": [instrument],
        "events": ledger,
        "max_mark_age_seconds": policy.quote_age_seconds,
    }
    audit_policy = LedgerPolicy.model_validate(
        {
            "schema_version": "research-ledger-policy-v1",
            "principal": principal,
            "permitted_sources": sorted(used),
            "permitted_rights": policy.permitted_rights,
        }
    )
    result = reconcile_ledger(request, audit_policy.model_dump(mode="json"), principal, now=clock)
    held = result["data"]["positions"][0]["quantity"]
    if Decimal(result["data"]["cash"][tape.currency]) != cash or units * int(
        held["denominator"]
    ) != int(held["numerator"]):
        raise ValueError("Independent ledger reconciliation failed")
    output = {
        "schema_version": "exact-paper-result-v1",
        "scope": "offline_simulated_fills",
        "orders": {
            key: {k: v for k, v in state.items() if k in {"remaining", "status", "fills"}}
            for key, state in orders.items()
        },
        "input_sha256": digest(tape.model_dump(mode="json")),
        "simulation_policy_sha256": digest(policy.model_dump(mode="json")),
        "ledger_request": request,
        "ledger_policy": audit_policy.model_dump(mode="json"),
        "ledger": result["data"],
        "ledger_output_sha256": result["output_sha256"],
    }
    if len(canonical(output).encode()) > 8_000_000:
        raise ValueError("Paper output budget exceeded")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("file", "policy", "principal"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        print(
            canonical(
                run(load_ledger_json(args.file), load_ledger_json(args.policy), args.principal)
            )
        )
        return 0
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError, RecursionError):
        print(
            "Paper replay rejected. Check the tape, entitlements and independent risk limits.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
