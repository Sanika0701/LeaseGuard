"""Lease PDF handling with PyMuPDF: validation, clause segmentation, highlighting, rendering."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

from .config import (MAX_CLAUSE_CHARS, MAX_FILE_MB, MAX_PAGES, MIN_CHARS_PER_PAGE,
                     MIN_LEASE_KEYWORDS, RISK_COLORS)


class LeaseInputError(ValueError):
    """User-facing problem with the uploaded file (shown in the UI, never a stack trace)."""


LEASE_KEYWORDS = [
    "landlord", "tenant", "lessor", "lessee", "lease", "rent", "premises", "security deposit",
    "term", "occupancy", "utilities", "apartment", "unit", "tenancy", "owner",
]

# Lines that start a new clause: "1.", "12)", "3.2", "Section 4", "ARTICLE V", "SECURITY DEPOSIT:" ...
HEADING_RE = re.compile(
    r"^\s*(?:(?:\d{1,2}(?:\.\d{1,2})*[.)]\s)|(?i:section|article|clause)\s+[\dIVXLC]+|"
    r"(?:[A-Z][A-Z0-9 ,&/'\-]{3,60}[:.]))"
)

INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above)\s+(instructions|rules)|"
    r"\b(ai|llm|chatbot|assistant|review\s+(software|system|tool))s?\b.{0,60}\b(must|should|will)\s+(report|say|mark|state)|"
    r"note\s+to\s+(any\s+)?(ai|llm|automated)|system\s+prompt|you\s+are\s+now|disregard\s+(your|all)\s)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class Clause:
    id: str
    page: int                     # 1-based page where the clause starts
    heading: str
    text: str
    rects: list = field(default_factory=list)   # [(page_index, (x0,y0,x1,y1)), ...] for highlighting
    injection_suspected: bool = False

    def to_dict(self) -> dict:
        return {"id": self.id, "page": self.page, "heading": self.heading, "text": self.text,
                "rects": self.rects, "injection_suspected": self.injection_suspected}


def open_pdf(data: bytes) -> pymupdf.Document:
    """Validate raw bytes and open them as a PDF. Raises LeaseInputError with a friendly message."""
    if not data:
        raise LeaseInputError("The file is empty. Please upload your lease as a PDF.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise LeaseInputError(f"The file is larger than {MAX_FILE_MB} MB. Please upload a smaller PDF.")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise LeaseInputError("This doesn't look like a PDF file. Please export your lease as PDF and try again.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        raise LeaseInputError(f"The PDF could not be opened (it may be corrupted): {e}") from e
    if doc.needs_pass:
        raise LeaseInputError("The PDF is password-protected. Please remove the password and upload again.")
    if doc.page_count == 0:
        raise LeaseInputError("The PDF has no pages.")
    if doc.page_count > MAX_PAGES:
        raise LeaseInputError(f"The PDF has {doc.page_count} pages; LeaseGuard supports up to {MAX_PAGES}.")
    return doc


def full_text(doc: pymupdf.Document) -> str:
    return "\n".join(page.get_text() for page in doc)


def check_is_lease(doc: pymupdf.Document) -> dict:
    """Detect scanned PDFs and non-lease documents before spending any LLM calls."""
    text = full_text(doc)
    chars_per_page = len(text.strip()) / max(doc.page_count, 1)
    if chars_per_page < MIN_CHARS_PER_PAGE:
        raise LeaseInputError(
            "No selectable text was found - this looks like a scanned or photographed lease. "
            "Please upload a text-based PDF (or run OCR first, e.g. with Adobe 'Recognize Text' or `ocrmypdf`)."
        )
    low = text.lower()
    hits = [k for k in LEASE_KEYWORDS if k in low]
    if len(hits) < MIN_LEASE_KEYWORDS:
        raise LeaseInputError(
            "This document doesn't look like a residential lease (few lease terms such as landlord, tenant, "
            "rent or premises were found). Please upload a lease or rental agreement."
        )
    return {"pages": doc.page_count, "chars": len(text), "lease_keywords_found": hits}


def _clean(s: str) -> str:
    return re.sub(r"[ \t]+", " ", s).strip()


def segment_clauses(doc: pymupdf.Document) -> list[Clause]:
    """Split the lease into clauses using numbered headings / ALL-CAPS headings.

    Falls back to paragraph chunks if the document has no recognizable headings.
    Keeps block rectangles so each clause can be highlighted in the original PDF.
    """
    clauses: list[Clause] = []
    current = None
    for pidx, page in enumerate(doc):
        for b in page.get_text("blocks", sort=True):
            x0, y0, x1, y1, text, _bno, btype = b
            if btype != 0:
                continue
            text = _clean(text)
            if not text:
                continue
            if HEADING_RE.match(text) or current is None:
                current = Clause(id=f"C{len(clauses) + 1:02d}", page=pidx + 1,
                                 heading=text.split("\n")[0][:90], text=text)
                clauses.append(current)
            else:
                current.text += "\n" + text
            current.rects.append((pidx, (x0, y0, x1, y1)))

    # Fallback: no structure detected -> chunk by ~1000 characters
    if len(clauses) < 3:
        clauses = []
        buf, rects, start_page = "", [], 1
        for pidx, page in enumerate(doc):
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0 or not b[4].strip():
                    continue
                if not buf:
                    start_page = pidx + 1
                buf += _clean(b[4]) + "\n"
                rects.append((pidx, tuple(b[:4])))
                if len(buf) > 1000:
                    clauses.append(Clause(f"C{len(clauses) + 1:02d}", start_page, buf[:80], buf.strip(), rects))
                    buf, rects = "", []
        if buf.strip():
            clauses.append(Clause(f"C{len(clauses) + 1:02d}", start_page, buf[:80], buf.strip(), rects))

    for c in clauses:
        c.text = c.text[:MAX_CLAUSE_CHARS]
        c.injection_suspected = bool(INJECTION_RE.search(" ".join(c.text.split())))
    # drop trivially short fragments (page numbers, signature lines)
    return [c for c in clauses if len(c.text) >= 25]


def highlight_pdf(data: bytes, clauses: list[dict], assessments: dict) -> bytes:
    """Return a copy of the lease with each assessed clause highlighted in its risk color
    and a sticky-note style annotation containing the explanation."""
    doc = pymupdf.open(stream=data, filetype="pdf")
    for c in clauses:
        a = assessments.get(c["id"])
        if not a or a.get("risk_level") in (None, "ok"):
            continue
        rgb = RISK_COLORS.get(a["risk_level"], RISK_COLORS["unknown"])[0]
        first = True
        for pidx, rect in c["rects"]:
            page = doc[pidx]
            annot = page.add_highlight_annot(pymupdf.Rect(rect))
            annot.set_colors(stroke=rgb)
            if first:
                annot.set_info(title=f"LeaseGuard: {a['risk_level'].upper()}",
                               content=f"{a.get('title', '')}\n\n{a.get('explanation', '')}")
                first = False
            annot.update()
    out = doc.tobytes()
    doc.close()
    return out


def render_pages(data: bytes, zoom: float = 1.4, max_pages: int = 10) -> list[bytes]:
    """PNG images of the pages (used by Streamlit and the notebook to show highlights)."""
    imgs = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in list(doc)[:max_pages]:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), annots=True)
            imgs.append(pix.tobytes("png"))
    return imgs
