"""Synthetic data generation: invoices with ground truth and injected defects.

Everything here is fabricated from a seeded RNG. No real vendors, people or
documents are used.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

VENDORS = [
    "Northwind Industrial Supplies", "Contoso Logistics", "Fabrikam Office Goods",
    "Globex Maintenance Services", "Initech Cloud Hosting", "Umbrella Packaging Co",
    "Stark Electrical Components", "Wayne Facility Services",
]
ITEMS = [
    ("Safety gloves (box)", "18.50"), ("Cable ties (pack)", "6.25"),
    ("Server rack rail kit", "142.00"), ("Pallet wrap roll", "21.40"),
    ("LED panel light", "37.80"), ("Toner cartridge", "89.99"),
    ("Cloud storage (TB/month)", "23.00"), ("On-site inspection (hour)", "95.00"),
]
CURRENCIES = ["USD", "EUR", "GBP"]
DEFECTS = ["total_mismatch", "missing_vendor", "invalid_date"]
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class SynthInvoice:
    text: str
    truth: dict
    defect: str | None = None
    template: str = "A"
    meta: dict = field(default_factory=dict)


def _money(x: Decimal) -> str:
    return f"{x:.2f}"


def make_invoice(rng: random.Random, idx: int, defect: str | None = None) -> SynthInvoice:
    template = rng.choice("AB")
    vendor = rng.choice(VENDORS)
    currency = rng.choice(CURRENCIES)
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 540))
    number = f"INV-{d.year}-{1000 + idx:04d}"
    lines = []
    for name, price in rng.sample(ITEMS, rng.randint(1, 4)):
        qty = rng.randint(1, 12)
        lines.append((name, qty, Decimal(price), Decimal(price) * qty))
    subtotal = sum((ln[3] for ln in lines), Decimal("0"))
    tax_rate = Decimal(rng.choice(["0.05", "0.08", "0.19"]))
    tax = (subtotal * tax_rate).quantize(Decimal("0.01"))
    total = subtotal + tax
    truth = {
        "invoice_number": number, "vendor": vendor, "date": d.isoformat(),
        "currency": currency, "subtotal": _money(subtotal), "tax": _money(tax),
        "total": _money(total), "line_items": len(lines),
    }

    printed_total = total
    printed_vendor = vendor
    printed_date = d
    date_str_override = None
    if defect == "total_mismatch":
        printed_total = total + Decimal(rng.choice(["10.00", "25.50", "-12.00"]))
    elif defect == "missing_vendor":
        printed_vendor = None
    elif defect == "invalid_date":
        date_str_override = f"{d.year}-02-3{rng.randint(1, 9)}"

    item_lines = [f"  - {n} x {q} @ {_money(p)} = {_money(t)}" for n, q, p, t in lines]
    if template == "A":
        body = ["INVOICE", f"Invoice No: {number}"]
        if printed_vendor:
            body.append(f"Vendor: {printed_vendor}")
        body += [f"Date: {date_str_override or printed_date.isoformat()}", f"Currency: {currency}",
                 "Items:", *item_lines, f"Subtotal: {_money(subtotal)}", f"Tax: {_money(tax)}",
                 f"Total: {_money(printed_total)}"]
    else:
        human = date_str_override or f"{printed_date.day:02d} {_MONTHS[printed_date.month - 1]} {printed_date.year}"
        body = ["INVOICE", f"Invoice #: {number}"]
        if printed_vendor:
            body.append(f"Billed by: {printed_vendor}")
        body += [f"Issued: {human}", "Line items:", *item_lines, f"Subtotal: {_money(subtotal)}",
                 f"VAT: {_money(tax)}", f"Amount due: {currency} {_money(printed_total)}"]
    return SynthInvoice(text="\n".join(body) + "\n", truth=truth, defect=defect, template=template)


def make_dataset(n: int = 60, defect_rate: float = 0.3, seed: int = 7) -> list[SynthInvoice]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        defect = rng.choice(DEFECTS) if rng.random() < defect_rate else None
        out.append(make_invoice(rng, i, defect))
    return out
