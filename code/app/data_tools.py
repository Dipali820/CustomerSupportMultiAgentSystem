"""Read-only tools for the UC4 assignment data pack.

Business outcomes are returned as :class:`ToolResult` values. Problems reading
or interpreting source data raise :class:`DataToolError` and are never treated
as missing records. All paths are rooted at ``DATA_DIR`` from ``app.__main__``.
"""

from __future__ import annotations

import re
import sqlite3
import stat
import sys
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from email.utils import parseaddr
from pathlib import Path
from typing import Generic, Iterator, Literal, TypeVar


ToolStatus = Literal[
    "ok",
    "not_found",
    "identity_mismatch",
    "ownership_mismatch",
    "ambiguous_data",
]
T = TypeVar("T")


@dataclass(frozen=True)
class ToolResult(Generic[T]):
    """A successful result or an expected business outcome."""

    status: ToolStatus
    data: T | None = None


class DataToolError(RuntimeError):
    """A source file, database, or data-format failure."""


@dataclass(frozen=True)
class EmailRecord:
    email_id: str
    sender: str
    recipient: str
    date: str
    subject: str
    body: str


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class HelpArticleHit:
    article_id: str
    title: str
    source_text: str
    relevance: float


@dataclass(frozen=True)
class IdentityInfo:
    """Minimal display information for an email verified to a customer."""

    customer_name: str


@dataclass(frozen=True)
class CustomerRecordInfo:
    """Minimal customer name returned for an Executive matching review."""

    customer_name: str


@dataclass(frozen=True)
class OrderItem:
    sku: str
    quantity: int
    unit_price: float
    product_name: str
    category: str
    listed_price: float
    returnable: bool


@dataclass(frozen=True)
class Shipment:
    courier: str
    tracking_number: str
    status: str
    dispatched_on: str | None
    delivered_on: str | None


@dataclass(frozen=True)
class Refund:
    refund_id: str
    sku: str
    amount: float
    status: str
    created_on: str


@dataclass(frozen=True)
class OrderBundle:
    order_id: str
    order_date: str
    status: str
    payment_method: str
    items: tuple[OrderItem, ...]
    shipments: tuple[Shipment, ...]
    refunds: tuple[Refund, ...]


_PORTAL_EMAIL: ContextVar[EmailRecord | None] = ContextVar("az4c_verified_portal_email", default=None)


@contextmanager
def portal_email_context(record: EmailRecord) -> Iterator[None]:
    """Expose one staff-verified local portal message to read-only tools.

    The record exists only in the current execution context; it is never
    written into assignment email files or the SQLite database.
    """
    if not isinstance(record, EmailRecord) or not record.email_id.startswith("PORTAL-"):
        raise ValueError("portal context requires a portal submission record")
    if not _sender_email(record.sender):
        raise ValueError("portal submission sender is invalid")
    token: Token[EmailRecord | None] = _PORTAL_EMAIL.set(record)
    try:
        yield
    finally:
        _PORTAL_EMAIL.reset(token)


_EMAIL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_EMAIL_HEADER = re.compile(
    r"^\*\*(Email ID|From|To|Date|Subject):\*\*\s*(.*?)\s*$", re.IGNORECASE
)
_ARTICLE_HEADING = re.compile(r"^#\s+(HA-[A-Za-z0-9_-]+):\s*(.+?)\s*$")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)

_REQUIRED_SCHEMA: dict[str, set[str]] = {
    "customers": {"customer_id", "name", "email"},
    "orders": {"order_id", "customer_id", "order_date", "status", "payment_method"},
    "order_items": {"order_id", "sku", "qty", "unit_price"},
    "products": {"sku", "name", "category", "price", "returnable"},
    "shipments": {"order_id", "courier", "tracking_no", "status", "dispatched_on", "delivered_on"},
    "refunds": {"refund_id", "order_id", "sku", "amount", "status", "created_on"},
}

_POLICY_FILES: dict[str, tuple[str, str]] = {
    "refund": ("RP", "docs/policies/refund_policy.md"),
    "escalation": ("EP", "docs/policies/escalation_policy.md"),
}


def _configured_data_dir() -> Path:
    """Read the existing CLI configuration without defining another setting."""
    running_main = sys.modules.get("__main__")
    if (
        getattr(getattr(running_main, "__spec__", None), "name", None) == "app.__main__"
        and hasattr(running_main, "DATA_DIR")
    ):
        return Path(running_main.DATA_DIR)

    # A lazy import also lets offline callers/tests replace the existing
    # app.__main__.DATA_DIR value without changing this module's configuration.
    from .__main__ import DATA_DIR

    return Path(DATA_DIR)


def _safe_data_file(relative_path: str) -> Path:
    root = _configured_data_dir().resolve()
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise DataToolError("Configured data path resolves outside DATA_DIR")
    return candidate


def _read_text(relative_path: str, description: str) -> str:
    path = _safe_data_file(relative_path)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataToolError(f"Could not read {description}") from exc


@contextmanager
def _database() -> Iterator[sqlite3.Connection]:
    path = _safe_data_file("data/store.sqlite")
    if not path.is_file():
        raise DataToolError("SQLite data file is missing")
    try:
        connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
    except (OSError, sqlite3.Error) as exc:
        raise DataToolError("Could not open SQLite data in read-only mode") from exc

    try:
        for table, required_columns in _REQUIRED_SCHEMA.items():
            columns = {
                row["name"]
                for row in connection.execute(f'PRAGMA table_info("{table}")')
            }
            if not required_columns.issubset(columns):
                raise DataToolError(f"SQLite schema is missing required columns in {table}")
        yield connection
    except sqlite3.Error as exc:
        raise DataToolError("SQLite query failed") from exc
    finally:
        connection.close()


def _email_path(email_id: str) -> Path:
    if not isinstance(email_id, str) or not _EMAIL_ID.fullmatch(email_id):
        raise ValueError("email_id must contain only letters, digits, underscores, or hyphens")
    directory = _safe_data_file("docs/emails")
    path = (directory / f"{email_id}.md").resolve()
    if not path.is_relative_to(directory):
        raise DataToolError("Email path resolves outside the email directory")
    return path


def _parse_email(email_id: str, text: str) -> EmailRecord:
    lines = text.splitlines(keepends=True)
    metadata: dict[str, str] = {}
    index = 0
    while index < len(lines):
        line = lines[index].rstrip("\r\n")
        if not line.strip():
            index += 1
            break
        match = _EMAIL_HEADER.match(line)
        if not match:
            raise DataToolError("Email document has malformed metadata")
        key = match.group(1).casefold()
        if key in metadata:
            raise DataToolError("Email document has duplicate metadata")
        metadata[key] = match.group(2)
        index += 1

    required = {"email id", "from", "to", "date", "subject"}
    if not required.issubset(metadata):
        raise DataToolError("Email document is missing required metadata")
    if metadata["email id"] != email_id:
        raise DataToolError("Email document ID does not match its filename")

    sender = metadata["from"].strip()
    recipient = metadata["to"].strip()
    if not sender or not recipient or not metadata["date"].strip():
        raise DataToolError("Email document contains empty required metadata")
    return EmailRecord(
        email_id=email_id,
        sender=sender,
        recipient=recipient,
        date=metadata["date"].strip(),
        subject=metadata["subject"],
        body="".join(lines[index:]),
    )


def read_email(email_id: str) -> ToolResult[EmailRecord]:
    """Read one email and preserve its complete body, including thread quotes."""
    portal_record = _PORTAL_EMAIL.get()
    if portal_record is not None and portal_record.email_id == email_id:
        return ToolResult("ok", portal_record)
    path = _email_path(email_id)
    try:
        file_mode = path.stat().st_mode
    except FileNotFoundError:
        return ToolResult("not_found")
    except OSError as exc:
        raise DataToolError("Could not inspect email document") from exc
    if not stat.S_ISREG(file_mode):
        return ToolResult("not_found")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataToolError("Could not read email document") from exc
    return ToolResult("ok", _parse_email(email_id, text))


def _article_from_file(path: Path) -> Document:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataToolError("Could not read help article") from exc
    first_line = text.splitlines()[0] if text.splitlines() else ""
    heading = _ARTICLE_HEADING.match(first_line)
    if not heading:
        raise DataToolError("Help article has malformed heading")
    article_id, title = heading.groups()
    if path.stem != article_id:
        raise DataToolError("Help article ID does not match its filename")
    return Document(article_id, title, text)


def search_help_articles(query: str, limit: int = 5) -> list[HelpArticleHit]:
    """Rank local help articles by deterministic query-word overlap."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 30:
        raise ValueError("limit must be an integer from 1 through 30")
    query_words = {word.casefold() for word in _WORD.findall(query)}
    if not query_words:
        return []

    directory = _safe_data_file("docs/help_articles")
    try:
        paths = sorted(directory.glob("*.md"))
    except OSError as exc:
        raise DataToolError("Could not list help articles") from exc
    if not directory.is_dir():
        raise DataToolError("Help article directory is missing")

    hits: list[HelpArticleHit] = []
    seen_ids: set[str] = set()
    for path in paths:
        if not path.resolve().is_relative_to(directory):
            raise DataToolError("Help article path resolves outside the article directory")
        article = _article_from_file(path)
        if article.document_id in seen_ids:
            raise DataToolError("Duplicate help article ID")
        seen_ids.add(article.document_id)
        title_words = {word.casefold() for word in _WORD.findall(article.title)}
        text_words = {word.casefold() for word in _WORD.findall(article.text)}
        title_matches = query_words & title_words
        all_matches = query_words & text_words
        if not all_matches:
            continue
        score = min(1.0, (3 * len(title_matches) + len(all_matches)) / (3 * len(query_words)))
        hits.append(HelpArticleHit(article.document_id, article.title, article.text, score))

    hits.sort(key=lambda hit: (-hit.relevance, hit.article_id))
    return hits[:limit]


def _read_document(relative_path: str, document_id: str, title: str) -> ToolResult[Document]:
    path = _safe_data_file(relative_path)
    if not path.is_file():
        raise DataToolError(f"Required document is missing: {document_id}")
    text = _read_text(relative_path, document_id)
    return ToolResult("ok", Document(document_id, title, text))


def read_policy(name: Literal["refund", "escalation"]) -> ToolResult[Document]:
    """Read one of the two allowlisted complete policy documents."""
    if not isinstance(name, str) or name not in _POLICY_FILES:
        raise ValueError("name must be 'refund' or 'escalation'")
    document_id, relative_path = _POLICY_FILES[name]
    title = "Refund and Order Changes Policy" if name == "refund" else "Escalation Policy"
    return _read_document(relative_path, document_id, title)


def read_tone_guide() -> ToolResult[Document]:
    """Read the complete tone guide or raise DataToolError on source failure."""
    return _read_document("docs/tone_guide.md", "TONE", "Customer Tone Guide")


def _sender_email(email: str) -> str | None:
    address = parseaddr(email)[1].strip()
    if address.count("@") != 1 or any(char.isspace() for char in address):
        return None
    local, domain = address.rsplit("@", 1)
    if not local or not domain or "." not in domain:
        return None
    return address.casefold()


def _identity_rows_for_sender(connection: sqlite3.Connection, sender: str) -> list[sqlite3.Row]:
    normalized_email = _sender_email(sender)
    if normalized_email is None:
        return []
    return list(
        connection.execute(
            "SELECT customer_id, name FROM customers "
            "WHERE lower(trim(email)) = ?",
            (normalized_email,),
        )
    )


def match_customer_sender(sender: str) -> ToolResult[IdentityInfo]:
    """Match a sender address to one customer record.

    This is a record lookup only; it does not authenticate control of the
    address and must not be treated as authorization to process a portal
    submission or retrieve order data.
    """
    result = lookup_customer_record(sender)
    if result.status != "ok" or result.data is None:
        return ToolResult(result.status)
    return ToolResult("ok", IdentityInfo(result.data.customer_name.split()[0]))


def lookup_customer_record(sender: str) -> ToolResult[CustomerRecordInfo]:
    """Match an email to one customer record without authenticating the sender.

    The full name is returned only for exactly one valid match so a trusted
    Executive can review the record. No order or contact details are exposed.
    """
    if not isinstance(sender, str):
        raise ValueError("sender must be a string")
    with _database() as connection:
        matches = _identity_rows_for_sender(connection, sender)
        if not matches:
            return ToolResult("identity_mismatch")
        if len(matches) != 1:
            return ToolResult("ambiguous_data")
        if not _customer_id_is_unique(connection, matches[0]["customer_id"]):
            return ToolResult("ambiguous_data")
        name = str(matches[0]["name"]).strip()
    if not name:
        raise DataToolError("Matched customer record has no usable name")
    return ToolResult("ok", CustomerRecordInfo(name))


def list_product_names() -> tuple[str, ...]:
    """Return product names from the trusted catalog for response safety checks."""
    with _database() as connection:
        rows = connection.execute("SELECT name FROM products ORDER BY name").fetchall()
    names = tuple(str(row["name"]).strip() for row in rows)
    if any(not name for name in names):
        raise DataToolError("Product catalog contains an empty name")
    return names


def _customer_id_is_unique(connection: sqlite3.Connection, customer_id: str) -> bool:
    count = connection.execute(
        "SELECT COUNT(*) FROM customers WHERE customer_id = ?", (customer_id,)
    ).fetchone()[0]
    return count == 1


def verify_customer_identity(email_id: str) -> ToolResult[IdentityInfo]:
    """Match an email sender to exactly one registered customer."""
    email_result = read_email(email_id)
    if email_result.status == "not_found":
        return ToolResult("not_found")
    assert email_result.data is not None
    return match_customer_sender(email_result.data.sender)


def get_order_bundle(email_id: str, order_id: str) -> ToolResult[OrderBundle]:
    """Return an order bundle only after sender identity and ownership checks."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string")
    email_result = read_email(email_id)
    if email_result.status == "not_found":
        return ToolResult("not_found")
    assert email_result.data is not None

    with _database() as connection:
        customers = _identity_rows_for_sender(connection, email_result.data.sender)
        if not customers:
            return ToolResult("identity_mismatch")
        if len(customers) != 1:
            return ToolResult("ambiguous_data")
        customer_id = customers[0]["customer_id"]
        if not _customer_id_is_unique(connection, customer_id):
            return ToolResult("ambiguous_data")

        # The only order-detail query is scoped by both requested ID and owner.
        orders = list(
            connection.execute(
                "SELECT order_id, customer_id, order_date, status, payment_method "
                "FROM orders WHERE order_id = ? AND customer_id = ?",
                (order_id, customer_id),
            )
        )
        if not orders:
            # Existence-only lookup classifies ownership mismatch without
            # retrieving another customer's order data.
            exists = connection.execute(
                "SELECT 1 FROM orders WHERE order_id = ? LIMIT 1", (order_id,)
            ).fetchone()
            return ToolResult("ownership_mismatch" if exists else "not_found")
        if len(orders) != 1:
            return ToolResult("ambiguous_data")
        order_id_rows = connection.execute(
            "SELECT COUNT(*) FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()[0]
        if order_id_rows != 1:
            return ToolResult("ambiguous_data")
        order = orders[0]

        raw_items = list(
            connection.execute(
                "SELECT sku, qty, unit_price FROM order_items WHERE order_id = ? ORDER BY sku",
                (order_id,),
            )
        )
        items: list[OrderItem] = []
        for item in raw_items:
            products = list(
                connection.execute(
                    "SELECT name, category, price, returnable FROM products WHERE sku = ?",
                    (item["sku"],),
                )
            )
            if not products:
                raise DataToolError("Order item references a missing product")
            if len(products) != 1:
                return ToolResult("ambiguous_data")
            product = products[0]
            items.append(
                OrderItem(
                    sku=item["sku"],
                    quantity=int(item["qty"]),
                    unit_price=float(item["unit_price"]),
                    product_name=product["name"],
                    category=product["category"],
                    listed_price=float(product["price"]),
                    returnable=bool(product["returnable"]),
                )
            )

        shipments = tuple(
            Shipment(
                courier=row["courier"],
                tracking_number=row["tracking_no"],
                status=row["status"],
                dispatched_on=row["dispatched_on"],
                delivered_on=row["delivered_on"],
            )
            for row in connection.execute(
                "SELECT courier, tracking_no, status, dispatched_on, delivered_on "
                "FROM shipments WHERE order_id = ? ORDER BY dispatched_on, tracking_no",
                (order_id,),
            )
        )
        refund_rows = list(
            connection.execute(
                "SELECT refund_id, sku, amount, status, created_on FROM refunds "
                "WHERE order_id = ? ORDER BY created_on, refund_id",
                (order_id,),
            )
        )
        refund_ids = [row["refund_id"] for row in refund_rows]
        if len(refund_ids) != len(set(refund_ids)):
            return ToolResult("ambiguous_data")
        refunds = tuple(
            Refund(
                refund_id=row["refund_id"],
                sku=row["sku"],
                amount=float(row["amount"]),
                status=row["status"],
                created_on=row["created_on"],
            )
            for row in refund_rows
        )

    return ToolResult(
        "ok",
        OrderBundle(
            order_id=order["order_id"],
            order_date=order["order_date"],
            status=order["status"],
            payment_method=order["payment_method"],
            items=tuple(items),
            shipments=shipments,
            refunds=refunds,
        ),
    )
