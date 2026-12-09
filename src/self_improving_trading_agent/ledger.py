"""Exact, independently replayable accounting for operator-supplied research executions.

This audits executions; it does not infer fills from exposure weights or authorize trades.
FIFO cost basis uses rational arithmetic. Monetary postings round HALF_EVEN once.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _money(value):
    if (
        not isinstance(value, str)
        or len(value) > 80
        or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", value)
    ):
        raise ValueError("Finite decimal string required")
    number = Decimal(value)
    if (
        len(number.as_tuple().digits) > 34
        or abs(number.as_tuple().exponent) > 18
        or number.copy_abs() > Decimal("1e18")
    ):
        raise ValueError("Financial precision/range exceeded")
    return number


def _utc(value):
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("Aware UTC timestamp required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset().total_seconds() != 0:
        raise ValueError("Aware UTC timestamp required")
    return result.astimezone(UTC)


Money = Annotated[Decimal, BeforeValidator(_money, json_schema_input_type=str)]
Positive = Annotated[Money, Field(gt=0)]
Nonnegative = Annotated[Money, Field(ge=0)]
Timestamp = Annotated[datetime, BeforeValidator(_utc, json_schema_input_type=str)]
ID = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*$")]
Currency = Annotated[str, Field(pattern=r"^[A-Z]{3}$")]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Instrument(Model):
    instrument: ID
    currency: Currency
    quantity_step: Positive
    price_tick: Positive


class Event(Model):
    event_id: ID
    sequence: Annotated[int, Field(ge=1, le=10000)]
    effective_at: Timestamp
    published_at: Timestamp
    captured_at: Timestamp
    source_id: ID
    rights: Literal["synthetic", "public", "licensed", "unknown"]


class Cash(Event):
    kind: Literal["cash"]
    currency: Currency
    amount: Money


class Fill(Event):
    kind: Literal["fill"]
    instrument: ID
    quantity: Money
    price: Positive
    fee: Nonnegative = Decimal(0)


class Mark(Event):
    kind: Literal["mark"]
    instrument: ID
    price: Positive


class Split(Event):
    kind: Literal["split"]
    instrument: ID
    factor: Positive


class Dividend(Event):
    kind: Literal["dividend"]
    instrument: ID
    per_unit: Nonnegative
    record_at: Timestamp


class FX(Event):
    kind: Literal["fx"]
    currency: Currency
    base_per_unit: Positive


TapeEvent = Annotated[Cash | Fill | Mark | Split | Dividend | FX, Field(discriminator="kind")]


class LedgerRequest(Model):
    schema_version: Literal["research-ledger-request-v1"]
    base_currency: Currency
    as_of: Timestamp
    currency_scales: Annotated[
        dict[Currency, Annotated[int, Field(ge=0, le=8)]], Field(min_length=1, max_length=20)
    ]
    instruments: Annotated[list[Instrument], Field(max_length=100)]
    events: Annotated[list[TapeEvent], Field(min_length=1, max_length=10000)]
    allow_shorts: bool = False
    allow_negative_cash: bool = False
    max_mark_age_seconds: Annotated[int, Field(ge=1, le=31536000)] = 604800


class LedgerPolicy(Model):
    schema_version: Literal["research-ledger-policy-v1"]
    principal: ID
    permitted_sources: Annotated[list[ID], Field(min_length=1, max_length=10000)]
    permitted_rights: list[Literal["synthetic", "public", "licensed"]]


def canonical(value):
    def encode(item):
        if isinstance(item, Decimal):
            return format(item, "f")
        if isinstance(item, datetime):
            return item.isoformat().replace("+00:00", "Z")
        if isinstance(item, BaseModel):
            return item.model_dump(mode="json")
        raise TypeError("Unsupported research-ledger value")

    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=encode)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def reconcile_ledger(raw, policy_raw, principal, *, now=None):
    """Filter entitlements/cutoffs first, then replay exact cash, FIFO lots and marks.

    Host policy/identity/UTC clock are trusted. Event availability is a source assertion;
    this function does not invent, verify or backdate provider capture receipts.
    """
    policy = LedgerPolicy.model_validate(policy_raw)
    if principal != policy.principal:
        raise ValueError("Ledger permission denied")
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("events"), list)
        or not 1 <= len(raw["events"]) <= 10000
    ):
        raise ValueError("Bounded event list required")
    cutoff = _utc(raw.get("as_of"))
    clock = now or datetime.now(UTC)
    if clock.tzinfo is None or clock.utcoffset().total_seconds() != 0 or cutoff > clock:
        raise ValueError("Invalid UTC clock or future ledger cutoff")
    admitted_raw = []
    for record in raw["events"]:
        if not isinstance(record, dict):
            raise ValueError("Invalid event envelope")
        if record.get("source_id") not in policy.permitted_sources:
            continue
        if record.get("rights") not in policy.permitted_rights:
            raise ValueError("Unknown or ungranted source rights")
        captured = _utc(record.get("captured_at"))
        if captured > clock:
            raise ValueError("Future capture timestamp")
        if (
            max(_utc(record.get("effective_at")), _utc(record.get("published_at")), captured)
            > cutoff
        ):
            continue
        admitted_raw.append(record)
    if not admitted_raw:
        raise ValueError("No eligible authorized ledger events")
    # Financial/domain fields are validated only after source admission.
    request = LedgerRequest.model_validate({**raw, "events": admitted_raw})
    eligible = request.events
    with localcontext() as ctx:
        ctx.prec = 180
        data = _replay(request, eligible)
    # Denied payloads are not included in computation, lineage or the admitted-input hash.
    admitted = {
        "request": request.model_dump(mode="json", exclude={"events"}),
        "events": [e.model_dump(mode="json") for e in eligible],
    }
    if len(canonical(data).encode()) > 8_000_000:
        raise ValueError("Ledger output budget exceeded")
    return {
        "schema_version": "research-ledger-result-v1",
        "generated_at": clock.isoformat().replace("+00:00", "Z"),
        "as_of": request.as_of.isoformat().replace("+00:00", "Z"),
        "input_sha256": digest(admitted),
        "policy_sha256": digest(policy_raw),
        "output_sha256": digest(data),
        "data": data,
    }


def _replay(request, events):
    instruments = {i.instrument: i for i in request.instruments}
    if len(instruments) != len(request.instruments):
        raise ValueError("Duplicate instrument definition")
    if request.base_currency not in request.currency_scales or any(
        i.currency not in request.currency_scales for i in request.instruments
    ):
        raise ValueError("Currency settlement scales required")
    cash = {c: Decimal(0) for c in request.currency_scales}
    lots = {i: [] for i in instruments}
    realized = {c: Fraction(0) for c in cash}
    fees = {c: Decimal(0) for c in cash}
    income = {c: Decimal(0) for c in cash}
    history = {key: [(events[0].effective_at, Fraction(0))] for key in instruments}
    marks = {}
    fx = {request.base_currency: (Decimal(1), request.as_of)}
    seen = {}
    sequence = 0
    previous = None
    trace = []
    head = "0" * 64
    duplicates = 0

    def rounded(value, currency):
        if currency not in cash:
            raise ValueError("Unknown currency")
        decimal = (
            Decimal(value.numerator) / Decimal(value.denominator)
            if isinstance(value, Fraction)
            else value
        )
        return decimal.quantize(
            Decimal(1).scaleb(-request.currency_scales[currency]), rounding=ROUND_HALF_EVEN
        )

    def units(value, step):
        return value % step == 0

    def position(key):
        return sum((q for q, _ in lots[key]), Fraction(0))

    def rational(value):
        return {"numerator": str(value.numerator), "denominator": str(value.denominator)}

    for event in events:
        encoded = digest(event.model_dump(mode="json"))
        if event.event_id in seen:
            if seen[event.event_id] != encoded:
                raise ValueError("Conflicting event retry")
            duplicates += 1
            continue
        if event.sequence <= sequence or (previous is not None and event.effective_at < previous):
            raise ValueError("Strict sequence and chronological effective times required")
        # Sequence gaps are allowed: authorization/cutoff filtering can omit other events.
        sequence = event.sequence
        previous = event.effective_at
        seen[event.event_id] = encoded
        if event.kind in {"fill", "mark", "split", "dividend"}:
            if event.instrument not in instruments:
                raise ValueError("Unknown instrument")
            spec = instruments[event.instrument]
            currency = spec.currency
        if event.kind == "cash":
            if event.amount != rounded(event.amount, event.currency):
                raise ValueError("Cash-flow precision exceeds settlement scale")
            cash[event.currency] += event.amount
        elif event.kind == "fx":
            if event.currency not in cash or (
                event.currency == request.base_currency and event.base_per_unit != 1
            ):
                raise ValueError("Invalid FX currency/convention")
            fx[event.currency] = (event.base_per_unit, event.effective_at)
        elif event.kind == "mark":
            if not units(event.price, spec.price_tick):
                raise ValueError("Mark violates price tick")
            marks[event.instrument] = (event.price, event.effective_at)
        elif event.kind == "fill":
            if (
                not event.quantity
                or not units(event.quantity, spec.quantity_step)
                or not units(event.price, spec.price_tick)
            ):
                raise ValueError("Fill violates quantity/tick contract")
            if event.fee != rounded(event.fee, currency):
                raise ValueError("Fee precision exceeds settlement scale")
            before = position(event.instrument)
            change = Fraction(event.quantity)
            if not request.allow_shorts and before + change < 0:
                raise ValueError("Short inventory is not permitted")
            amount = rounded(abs(event.quantity) * event.price, currency)
            cash[currency] += (-amount if change > 0 else amount) - event.fee
            fees[currency] += event.fee
            remaining = change
            remaining_basis = Fraction(amount)
            while (
                remaining
                and lots[event.instrument]
                and (lots[event.instrument][0][0] > 0) != (remaining > 0)
            ):
                old_qty, old_basis = lots[event.instrument][0]
                closed = min(abs(remaining), abs(old_qty))
                assigned = Fraction(amount) * closed / abs(change)
                old_assigned = old_basis * closed / abs(old_qty)
                realized[currency] += (
                    (assigned - old_assigned) if old_qty > 0 else (old_assigned - assigned)
                )
                remaining_basis -= assigned
                sign = 1 if old_qty > 0 else -1
                new_qty = old_qty - sign * closed
                remaining += sign * closed
                if new_qty:
                    lots[event.instrument][0] = (new_qty, old_basis - old_assigned)
                else:
                    lots[event.instrument].pop(0)
            if remaining:
                lots[event.instrument].append((remaining, remaining_basis))
            # A fill does not silently become a later executable or end-of-day market mark.
        elif event.kind == "split":
            updated = []
            for qty, basis in lots[event.instrument]:
                new_qty = qty * Fraction(event.factor)
                if (new_qty / Fraction(spec.quantity_step)).denominator != 1:
                    raise ValueError("Split needs unsupported fractional/cash-in-lieu settlement")
                updated.append((new_qty, basis))
            lots[event.instrument] = updated
            marks.pop(event.instrument, None)
        elif event.kind == "dividend":
            if not events[0].effective_at <= event.record_at <= event.effective_at:
                raise ValueError("Dividend record time is outside admitted inventory history")
            # Equal timestamps use tape sequence: entitlement immediately before this event.
            entitlement = next(
                q for when, q in reversed(history[event.instrument]) if when <= event.record_at
            )
            payment = rounded(entitlement * Fraction(event.per_unit), currency)
            cash[currency] += payment
            income[currency] += payment
        if event.kind in {"fill", "split"}:
            history[event.instrument].append((event.effective_at, position(event.instrument)))
        if any(abs(position(key)) > 10**30 for key in lots) or any(
            abs(v) > Decimal("1e40") for v in cash.values()
        ):
            raise ValueError("Derived ledger range exceeded")
        if not request.allow_negative_cash and any(v < 0 for v in cash.values()):
            raise ValueError("Negative cash is not permitted")
        receipt = {
            "event_id": event.event_id,
            "source_id": event.source_id,
            "event_sha256": encoded,
            "sequence": event.sequence,
            "cash": {k: format(v, "f") for k, v in cash.items()},
            "quantity": (
                {event.instrument: rational(position(event.instrument))}
                if hasattr(event, "instrument")
                else {}
            ),
        }
        head = digest({"previous": head, "receipt": receipt})
        trace.append({**receipt, "chain_sha256": head})
    unavailable = []
    total = Decimal(0)
    values = {}
    positions = []
    for currency, value in cash.items():
        values[currency] = value
    for key, spec in instruments.items():
        qty = position(key)
        mark = marks.get(key)
        basis = sum((basis if q > 0 else -basis for q, basis in lots[key]), Fraction(0))
        info = {
            "instrument": key,
            "currency": spec.currency,
            "quantity": rational(qty),
            "signed_cost_basis": rational(basis),
            "mark": None,
            "unrealized_pnl": None,
        }
        if qty:
            if (
                mark is None
                or (request.as_of - mark[1]).total_seconds() > request.max_mark_age_seconds
            ):
                unavailable.append("missing_or_stale_mark:" + key)
            else:
                value = Decimal(qty.numerator) / Decimal(qty.denominator) * mark[0]
                values[spec.currency] += value
                info["mark"] = format(mark[0], "f")
                info["unrealized_pnl"] = format(
                    rounded(Fraction(value) - basis, spec.currency), "f"
                )
        positions.append(info)
    for currency, value in values.items():
        if value == 0:
            continue
        quote = fx.get(currency)
        if (
            quote is None
            or (request.as_of - quote[1]).total_seconds() > request.max_mark_age_seconds
        ):
            unavailable.append("missing_or_stale_fx:" + currency)
        else:
            total += value * quote[0]
    return {
        "state": "UNAVAILABLE" if unavailable else "VALUED",
        "base_currency": request.base_currency,
        "net_asset_value": None
        if unavailable
        else format(rounded(total, request.base_currency), "f"),
        "cash": {k: format(v, "f") for k, v in cash.items()},
        "positions": positions,
        "realized_pnl": {k: format(rounded(v, k), "f") for k, v in realized.items()},
        "fees": {k: format(v, "f") for k, v in fees.items()},
        "dividend_income": {k: format(v, "f") for k, v in income.items()},
        "processed_events": len(trace),
        "duplicate_retries": duplicates,
        "unavailable": unavailable,
        "trace": trace,
        "trace_sha256": head,
        "conventions": {
            "cost_basis": "FIFO; exact rational lot basis, fees expensed separately",
            "settlement": "currency scales; HALF_EVEN per posting",
            "quantity": "rational numerator/denominator strings; declared lot steps",
            "valuation": "latest eligible explicit mark/FX; no zero-fill for missing evidence",
            "scope": "operator-supplied execution audit; no fill inference, routing, margin approval or automatic paper-state migration",
        },
    }


def load_ledger_json(path):
    """Bounded JSON reader for local host policy and research tapes."""
    from pathlib import Path

    with Path(path).open("rb") as handle:
        raw = handle.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Ledger byte budget exceeded")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate ledger JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("Nonfinite ledger JSON")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
