"""
tools.py — The three core tools available to the customer support agents.

These are stubs that simulate real backend calls. In production you'd
replace the bodies with actual DB queries, payment-processor calls, etc.
"""

from langchain_core.tools import tool


@tool
def check_order_status(order_id: str) -> str:
    """
    Look up the current status of an order by its ID.

    Args:
        order_id: The order identifier (e.g. "ORD-1234").

    Returns:
        A human-readable status string.
    """
    # Simulated order database
    fake_orders = {
        "ORD-1001": "Shipped — expected delivery 2026-03-25",
        "ORD-1002": "Processing — payment confirmed, preparing shipment",
        "ORD-1003": "Delivered — delivered on 2026-03-18",
        "ORD-1004": "Cancelled — refund issued on 2026-03-15",
    }

    status = fake_orders.get(order_id.upper())
    if status:
        return f"Order {order_id}: {status}"
    return f"Order {order_id} not found. Please double-check the order ID."


@tool
def process_refund(order_id: str, reason: str) -> str:
    """
    Initiate a refund for the given order.

    Args:
        order_id: The order to refund (e.g. "ORD-1234").
        reason:   A short description of why the refund is being requested.

    Returns:
        Confirmation message with a refund reference number.
    """
    # Simulate orders that are eligible for refunds
    refundable = {"ORD-1001", "ORD-1002", "ORD-1003"}

    if order_id.upper() not in refundable:
        return (
            f"Cannot process refund for {order_id}. "
            "Order not found or already refunded."
        )

    # In production: call payment processor API here
    refund_ref = f"REF-{order_id.upper()}-{abs(hash(reason)) % 10000:04d}"
    return (
        f"Refund initiated for {order_id}. "
        f"Reason: {reason}. "
        f"Reference number: {refund_ref}. "
        "Funds will appear in 3-5 business days."
    )


@tool
def escalate_to_human(issue: str) -> str:
    """
    Flag the conversation for review by a human support agent.

    Use this when the issue is complex, involves large amounts of money,
    is a legal/safety matter, or the customer is very upset.

    Args:
        issue: A concise summary of the problem that needs human attention.

    Returns:
        A ticket number and expected response time.
    """
    # In production: create a ticket in Zendesk / Linear / etc.
    ticket_id = f"TKT-{abs(hash(issue)) % 100000:05d}"
    return (
        f"Escalation ticket created: {ticket_id}. "
        f"Issue: {issue}. "
        "A human agent will respond within 2 business hours."
    )
