"""Customer & Order Specialist: retrieve verified facts without resolving them."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ...data_tools import (
    DataToolError,
    IdentityInfo,
    OrderBundle,
    ToolResult,
    get_order_bundle,
    verify_customer_identity,
)
from ..email_understanding.agent import EmailRequest, EmailUnderstandingResult


RequestLookupStatus = Literal[
    "not_needed",
    "missing_order_id",
    "ok",
    "not_found",
    "identity_mismatch",
    "ownership_mismatch",
    "ambiguous_data",
]

_ORDER_RELATED_INTENTS = {
    "order_status",
    "shipment_tracking",
    "return",
    "refund",
    "cancellation",
}


class OrderItemFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sku: str
    product_name: str
    quantity: int
    unit_price: float
    listed_price: float
    category: str
    returnable: bool


class ShipmentFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    courier: str
    tracking_number: str
    status: str
    dispatched_on: str | None
    delivered_on: str | None


class RefundFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    refund_id: str
    sku: str
    amount: float
    status: str
    created_on: str


class CustomerOrderFacts(BaseModel):
    """Order details already scoped to the verified email owner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    order_id: str
    order_date: str
    status: str
    items: tuple[OrderItemFacts, ...]
    shipments: tuple[ShipmentFacts, ...]
    refunds: tuple[RefundFacts, ...]


class CustomerOrderRequestFacts(BaseModel):
    """Lookup result linked to the original Agent 1 request ID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    order_id: str | None
    lookup_status: RequestLookupStatus
    facts: CustomerOrderFacts | None = None
    missing_information: tuple[str, ...] = ()


class CustomerOrderResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    email_id: str
    customer_first_name: str
    requests: tuple[CustomerOrderRequestFacts, ...]


class CustomerOrderError(RuntimeError):
    """Agent 1 or shared-tool results violate the expected input contract."""


def _order_facts(bundle: OrderBundle) -> CustomerOrderFacts:
    return CustomerOrderFacts(
        order_id=bundle.order_id,
        order_date=bundle.order_date,
        status=bundle.status,
        items=tuple(
            OrderItemFacts(
                sku=item.sku,
                product_name=item.product_name,
                quantity=item.quantity,
                unit_price=item.unit_price,
                listed_price=item.listed_price,
                category=item.category,
                returnable=item.returnable,
            )
            for item in bundle.items
        ),
        shipments=tuple(
            ShipmentFacts(
                courier=shipment.courier,
                tracking_number=shipment.tracking_number,
                status=shipment.status,
                dispatched_on=shipment.dispatched_on,
                delivered_on=shipment.delivered_on,
            )
            for shipment in bundle.shipments
        ),
        refunds=tuple(
            RefundFacts(
                refund_id=refund.refund_id,
                sku=refund.sku,
                amount=refund.amount,
                status=refund.status,
                created_on=refund.created_on,
            )
            for refund in bundle.refunds
        ),
    )


def _request_needs_order(request: EmailRequest) -> bool:
    # An explicit order ID can be useful for any request. Certain intents need
    # an order even when Agent 1 could not extract an ID, so report that gap.
    return bool(request.order_id and request.order_id.strip()) or request.intent in _ORDER_RELATED_INTENTS


def _missing_for_bundle(bundle: OrderBundle) -> tuple[str, ...]:
    missing: list[str] = []
    if not bundle.items:
        missing.append("order_items")
    if not bundle.shipments:
        missing.append("shipment_records")
    if not bundle.refunds:
        missing.append("refund_records")
    return tuple(missing)


def _lookup_outcome(
    request_id: str,
    order_id: str | None,
    result: ToolResult[OrderBundle],
) -> CustomerOrderRequestFacts:
    if result.status == "ok":
        if result.data is None:
            raise DataToolError("Order tool returned success without order facts")
        facts = _order_facts(result.data)
        return CustomerOrderRequestFacts(
            request_id=request_id,
            order_id=order_id,
            lookup_status="ok",
            facts=facts,
            missing_information=_missing_for_bundle(result.data),
        )

    unavailable = {
        "not_found": ("order_record",),
        "identity_mismatch": ("verified_identity",),
        "ownership_mismatch": ("order_ownership",),
        "ambiguous_data": ("unambiguous_order_record",),
    }.get(result.status)
    if unavailable is None:
        raise CustomerOrderError("Order tool returned an unsupported outcome")
    return CustomerOrderRequestFacts(
        request_id=request_id,
        order_id=order_id,
        lookup_status=result.status,
        facts=None,
        missing_information=unavailable,
    )


def run(
    email_id: str,
    understanding: EmailUnderstandingResult,
) -> ToolResult[CustomerOrderResult]:
    """Verify identity and retrieve only order facts needed by Agent 1 requests.

    Identity mismatch, missing identity records, and ambiguous identities are
    returned at the top level with no customer/order data. DataToolError and
    unexpected operational errors propagate instead of becoming empty success.
    """
    if not isinstance(understanding, EmailUnderstandingResult):
        raise TypeError("understanding must be an EmailUnderstandingResult")
    if email_id != understanding.email_id:
        raise CustomerOrderError("email_id does not match the email understanding result")
    request_ids = [request.request_id for request in understanding.requests]
    if len(request_ids) != len(set(request_ids)):
        raise CustomerOrderError("Email understanding contains duplicate request IDs")

    identity: ToolResult[IdentityInfo] = verify_customer_identity(email_id)
    if identity.status != "ok":
        return ToolResult(identity.status)
    if identity.data is None or not identity.data.customer_name.strip():
        raise DataToolError("Identity tool returned success without minimal identity data")

    order_cache: dict[str, ToolResult[OrderBundle]] = {}
    request_results: list[CustomerOrderRequestFacts] = []
    for request in understanding.requests:
        raw_order_id = request.order_id
        order_id = raw_order_id if raw_order_id and raw_order_id.strip() else None
        if not _request_needs_order(request):
            request_results.append(
                CustomerOrderRequestFacts(
                    request_id=request.request_id,
                    order_id=order_id,
                    lookup_status="not_needed",
                )
            )
            continue
        if order_id is None:
            request_results.append(
                CustomerOrderRequestFacts(
                    request_id=request.request_id,
                    order_id=None,
                    lookup_status="missing_order_id",
                    missing_information=("order_id",),
                )
            )
            continue
        if order_id not in order_cache:
            order_cache[order_id] = get_order_bundle(email_id, order_id)
        order_result = order_cache[order_id]
        if order_result.status == "identity_mismatch":
            # The order tool repeats identity verification. If its result no
            # longer agrees with the initial check, discard all accumulated
            # facts and return no customer information.
            return ToolResult("identity_mismatch")
        request_results.append(_lookup_outcome(request.request_id, order_id, order_result))

    return ToolResult(
        "ok",
        CustomerOrderResult(
            email_id=email_id,
            customer_first_name=identity.data.customer_name,
            requests=tuple(request_results),
        ),
    )


__all__ = [
    "CustomerOrderError",
    "CustomerOrderFacts",
    "CustomerOrderRequestFacts",
    "CustomerOrderResult",
    "OrderItemFacts",
    "RefundFacts",
    "RequestLookupStatus",
    "ShipmentFacts",
    "run",
]
