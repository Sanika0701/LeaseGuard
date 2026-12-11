"""Legal knowledge base: Massachusetts tenant law in ChromaDB.

Two sources are indexed:
1. SEED_CORPUS: short, hand-written summaries of the key Massachusetts rules, each tagged with
   its statute/regulation citation and an official URL. Always available, so the app works offline.
2. Any PDFs in `legal_docs/` (e.g. the Attorney General's Guide to Landlord and Tenant Rights),
   chunked by page. Download them with `download_official_guides()`.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

from .config import CHROMA_PATH, LAW_COLLECTION, MAX_RELEVANT_DISTANCE, TOP_K

AG_GUIDE_URL = "https://www.mass.gov/doc/2025-guide-to-landlord-tenant-rights-11182025/download"
C186_URL = "https://malegislature.gov/Laws/GeneralLaws/PartII/TitleI/Chapter186"
S15B_URL = "https://malegislature.gov/Laws/GeneralLaws/PartII/TitleI/Chapter186/Section15B"
CMR317_URL = "https://www.law.cornell.edu/regulations/massachusetts/940-CMR-3-17"
BROKER_URL = "https://www.mass.gov/info-details/frequently-asked-questions-about-residential-rental-brokers-fees"
SANITARY_URL = "https://www.mass.gov/regulations/105-CMR-41000-minimum-standards-of-fitness-for-human-habitation-state-sanitary-code-chapter-ii"

# Each entry: id, topic, citation, url, text (plain-English summary written for this project).
SEED_CORPUS = [
    {
        "id": "deposit_cap",
        "topic": "security deposit, upfront payments, move-in fees",
        "citation": "M.G.L. c.186 §15B(1)(b); 940 CMR 3.17(4)",
        "url": S15B_URL,
        "text": (
            "At or before the start of a tenancy, a Massachusetts landlord may require ONLY four payments: "
            "(1) first month's rent, (2) last month's rent at the same rate, (3) a security deposit that is no "
            "more than one month's rent, and (4) the actual cost of buying and installing a new lock and key. "
            "Any other upfront charge, such as an application fee, move-in fee, cleaning fee, pet fee or pet "
            "deposit, administrative fee or holding fee beyond these four items, is not allowed. A security "
            "deposit larger than one month's rent is illegal."
        ),
    },
    {
        "id": "deposit_account_receipt",
        "topic": "security deposit bank account and receipts",
        "citation": "M.G.L. c.186 §15B(2)-(3)",
        "url": S15B_URL,
        "text": (
            "The landlord must keep a security deposit in a separate, interest-bearing account in a bank "
            "located in Massachusetts, protected from the landlord's creditors. When the deposit is paid the "
            "landlord must give a receipt with the amount, date, the name of the person receiving it and a "
            "description of the unit. Within 30 days the landlord must give another receipt naming the bank, "
            "its address, the account number and the amount deposited. Landlords may not mix the deposit with "
            "their own money or use it for other purposes."
        ),
    },
    {
        "id": "statement_of_condition",
        "topic": "statement of condition at move-in",
        "citation": "M.G.L. c.186 §15B(2)(c)",
        "url": S15B_URL,
        "text": (
            "When a landlord takes a security deposit, they must give the tenant a written statement of the "
            "unit's present condition within 10 days after the tenancy starts (or after receiving the deposit). "
            "It must list existing damage, be signed by the landlord under the pains and penalties of perjury, "
            "and warn the tenant to review it. The tenant has 15 days to add their own list of damage and "
            "return it. The landlord cannot later deduct from the deposit for damage already listed."
        ),
    },
    {
        "id": "deposit_interest",
        "topic": "interest on security deposit and last month's rent",
        "citation": "M.G.L. c.186 §15B(2)(a), §15B(3)(b)",
        "url": S15B_URL,
        "text": (
            "A tenant earns interest on a security deposit held for one year or longer, and on last month's "
            "rent paid in advance. Interest is generally 5% per year, or the lower rate actually paid by the "
            "bank holding the deposit. The landlord must pay it (or let the tenant deduct it from rent) every "
            "year at the anniversary of the tenancy and give a statement of the interest owed."
        ),
    },
    {
        "id": "deposit_return",
        "topic": "return of security deposit, allowed deductions, normal wear and tear",
        "citation": "M.G.L. c.186 §15B(4)",
        "url": S15B_URL,
        "text": (
            "The landlord must return the security deposit, with interest, within 30 days after the tenancy "
            "ends. The ONLY allowed deductions are: unpaid rent, unpaid water charges that were billed "
            "lawfully, unpaid real estate tax increases owed under a valid tax escalator clause, and the "
            "reasonable cost of repairing damage caused by the tenant or guests that goes BEYOND reasonable "
            "wear and tear. Deductions for damage require an itemized list signed under the pains and "
            "penalties of perjury, with written evidence such as bills, invoices or estimates. A lease that "
            "sets a return deadline longer than 30 days is not enforceable."
        ),
    },
    {
        "id": "wear_and_tear",
        "topic": "normal wear and tear, cleaning, painting, carpet deductions",
        "citation": "M.G.L. c.186 §15B(4)(iii); AG Guide to Landlord and Tenant Rights",
        "url": AG_GUIDE_URL,
        "text": (
            "A landlord cannot keep any part of a security deposit for normal or reasonable wear and tear, "
            "meaning the ordinary deterioration that happens from living in a unit, such as faded paint, small "
            "nail holes, light scuffs, or carpet worn from normal use. A lease term that makes the tenant pay "
            "for ordinary wear and tear, or that automatically deducts fixed amounts for routine cleaning, "
            "repainting or carpet cleaning, conflicts with the deposit law and is not enforceable. A "
            "'non-refundable' security deposit or non-refundable fee taken out of the deposit is not allowed."
        ),
    },
    {
        "id": "deposit_penalties",
        "topic": "landlord penalties for security deposit violations, triple damages",
        "citation": "M.G.L. c.186 §15B(6)-(7)",
        "url": S15B_URL,
        "text": (
            "If a landlord does not hold the deposit in a separate account, does not give the required "
            "receipts or statement of condition, deducts amounts the law does not allow, or fails to return "
            "the deposit within 30 days, the landlord can lose the right to keep any of it and must return it "
            "immediately. In many violations the tenant may recover up to three times the deposit amount plus "
            "5% interest, court costs and reasonable attorney's fees."
        ),
    },
    {
        "id": "late_fees",
        "topic": "late fees, interest or penalty for late rent",
        "citation": "M.G.L. c.186 §15B(1)(c)",
        "url": S15B_URL,
        "text": (
            "A Massachusetts landlord may not charge interest or any penalty, such as a late fee, for late rent "
            "until the rent is at least 30 days overdue. A lease clause that charges a late fee after 5 or 10 "
            "days, or daily late charges before 30 days, conflicts with state law and cannot be enforced."
        ),
    },
    {
        "id": "broker_fees",
        "topic": "broker fee, real estate agent fee, finder's fee",
        "citation": "Massachusetts broker fee law (effective Aug 1, 2025); M.G.L. c.93A; AG Advisory",
        "url": BROKER_URL,
        "text": (
            "Since August 1, 2025, a broker's fee for a rental in Massachusetts must be paid by whoever hired "
            "the broker. If the landlord hired the broker or salesperson (for example to list and show the "
            "unit), the landlord pays the fee and cannot pass it to the tenant or make paying it a condition "
            "of signing the lease. A tenant only pays a broker fee if the tenant chose to hire that broker to "
            "work on the tenant's behalf. Charging a tenant an unlawful fee may violate the Consumer Protection "
            "Act, M.G.L. c.93A."
        ),
    },
    {
        "id": "landlord_entry",
        "topic": "landlord entry, access to the apartment, notice before entering",
        "citation": "M.G.L. c.186 §15B(1)(a); 940 CMR 3.17(6)(e)",
        "url": CMR317_URL,
        "text": (
            "A lease may allow the landlord to enter the unit only for limited reasons: to inspect it, make "
            "repairs, show it to prospective tenants, buyers or lenders, follow a court order, check a unit "
            "that appears abandoned, or near the end of the tenancy to inspect for damage that could be "
            "deducted from the deposit. A clause that lets the landlord enter at any time, for any reason, or "
            "without notice goes beyond what the law permits. Massachusetts law has no fixed hour count, but "
            "entry should be at reasonable times with reasonable advance notice except in emergencies."
        ),
    },
    {
        "id": "liability_waiver",
        "topic": "landlord not liable, waiver of claims, indemnify, hold harmless",
        "citation": "M.G.L. c.186 §15",
        "url": C186_URL,
        "text": (
            "Any lease provision that excuses the landlord from liability for injury, loss or damage caused by "
            "the landlord's own negligence, or that requires the tenant to indemnify or hold the landlord "
            "harmless for the landlord's negligence or legal violations, is against public policy and void. "
            "A tenant cannot sign away the right to sue for injuries caused by the landlord's failure to "
            "maintain the property."
        ),
    },
    {
        "id": "notice_waiver",
        "topic": "waiver of notice to quit, waiver of tenant rights",
        "citation": "M.G.L. c.186 §15A; 940 CMR 3.17(3)",
        "url": C186_URL,
        "text": (
            "A lease clause in which the tenant gives up the right to a notice to quit or other notices "
            "required by law before the tenancy can be ended is void. More generally, a residential lease may "
            "not contain terms that violate any law or make the tenant waive legal rights; including such "
            "terms is an unfair or deceptive practice under the Attorney General's regulations."
        ),
    },
    {
        "id": "attorney_fees",
        "topic": "attorney's fees clause, legal costs in disputes",
        "citation": "M.G.L. c.186 §20",
        "url": C186_URL,
        "text": (
            "If a residential lease says the landlord can recover attorney's fees and costs from the tenant "
            "when the tenant breaks the lease, the law automatically gives the tenant the same right to recover "
            "attorney's fees and costs if the landlord breaks the lease or the tenant wins. A one-sided fee "
            "clause is therefore made mutual by law, and a tenant cannot waive this reciprocal right."
        ),
    },
    {
        "id": "repairs_habitability",
        "topic": "repairs, maintenance, warranty of habitability, State Sanitary Code",
        "citation": "105 CMR 410 (State Sanitary Code); 940 CMR 3.17(1); AG Guide",
        "url": SANITARY_URL,
        "text": (
            "Landlords must keep rental units in compliance with the State Sanitary Code: working heat, hot "
            "water, plumbing, electrical systems, safe structure, weather-tight windows and doors, and freedom "
            "from serious pest infestations. This duty (the warranty of habitability) cannot be waived in a "
            "lease. A clause making the tenant responsible for all repairs, including heating, plumbing or "
            "structural repairs that the tenant did not cause, is not enforceable. A tenant can be made "
            "responsible for damage they or their guests cause."
        ),
    },
    {
        "id": "heat_utilities",
        "topic": "heat, hot water, electricity, who pays utilities",
        "citation": "105 CMR 410 (State Sanitary Code); AG Guide",
        "url": AG_GUIDE_URL,
        "text": (
            "The landlord must pay for heat, hot water and electricity unless a written lease or rental "
            "agreement clearly says the tenant pays, and then only if those services are separately metered "
            "for the tenant's unit. During the heating season (September 15 to June 15) the landlord must "
            "provide heat of at least 68°F during the day and 64°F at night. Shutting off utilities to "
            "pressure a tenant is illegal."
        ),
    },
    {
        "id": "water_billing",
        "topic": "water and sewer charges billed to tenant, submeter",
        "citation": "M.G.L. c.186 §22; AG Guide",
        "url": AG_GUIDE_URL,
        "text": (
            "A landlord may charge a tenant for water only if several conditions are all met: a submeter "
            "installed by a licensed plumber measures only that unit's water, required water-conserving "
            "fixtures are installed, and a written agreement signed before the tenancy says the tenant pays "
            "for water. Splitting the building's water bill among tenants, or charging a flat share without a "
            "submeter, is not allowed."
        ),
    },
    {
        "id": "self_help_eviction",
        "topic": "lockout, changing locks, removing belongings, eviction without court",
        "citation": "M.G.L. c.186 §14; M.G.L. c.184 §18; 940 CMR 3.17(5)",
        "url": C186_URL,
        "text": (
            "A landlord can only evict a tenant through a court case (summary process). Changing the locks, "
            "removing the tenant's belongings, shutting off utilities, or otherwise forcing a tenant out "
            "without a court judgment is illegal 'self-help' eviction, even if rent is unpaid and even if the "
            "lease says it is allowed. Tenants may recover damages for these violations."
        ),
    },
    {
        "id": "retaliation",
        "topic": "retaliation for complaints, tenant organizing",
        "citation": "M.G.L. c.186 §18",
        "url": C186_URL,
        "text": (
            "A landlord may not retaliate against a tenant for reporting code violations to the board of "
            "health, withholding rent lawfully, joining a tenants' organization or asserting legal rights. If "
            "the landlord tries to evict, raises rent, or changes terms within six months after such action, "
            "the law presumes it is retaliation unless the landlord proves otherwise."
        ),
    },
    {
        "id": "termination_notice",
        "topic": "ending a tenancy, notice to quit, tenant at will, nonpayment notice",
        "citation": "M.G.L. c.186 §11, §12",
        "url": C186_URL,
        "text": (
            "A tenancy at will (no fixed end date) is ended by written notice of at least 30 days or one full "
            "rental period, whichever is longer, ending on a rent due date. For nonpayment of rent the landlord "
            "may give a 14-day notice to quit. A fixed-term lease generally runs until its end date; the "
            "landlord cannot raise the rent during the term unless the lease contains a valid clause allowing it."
        ),
    },
    {
        "id": "lease_copy_contents",
        "topic": "copy of lease, required information in lease, landlord contact",
        "citation": "M.G.L. c.186 §15D; 940 CMR 3.17(3)(b)-(c)",
        "url": C186_URL,
        "text": (
            "The landlord must give the tenant a signed copy of the lease within 30 days after the tenant signs "
            "it; failing to do so can lead to a fine of up to $300 and a lease clause waiving this is void. "
            "A written lease must clearly state the names, addresses and phone numbers of the owner, the person "
            "responsible for maintenance, and the person authorized to receive notices and court papers."
        ),
    },
    {
        "id": "snow_removal",
        "topic": "snow and ice removal responsibility",
        "citation": "105 CMR 410; AG Guide",
        "url": AG_GUIDE_URL,
        "text": (
            "Landlords are generally responsible for keeping exits and common areas clear of snow and ice. A "
            "tenant can be made responsible for clearing snow and ice only from areas under the tenant's "
            "exclusive control (for example a private entrance or stairs used only by that tenant), and only if "
            "the written rental agreement clearly says so. Shifting snow removal for shared common areas onto "
            "one tenant is not allowed."
        ),
    },
    {
        "id": "discrimination",
        "topic": "housing discrimination, national origin, international students, families with children",
        "citation": "M.G.L. c.151B §4; federal Fair Housing Act",
        "url": AG_GUIDE_URL,
        "text": (
            "It is illegal to refuse to rent, set different terms, or charge different amounts because of "
            "race, color, religion, national origin, ancestry, sex, sexual orientation, gender identity, age, "
            "disability, marital status, military status, having children, or receiving public assistance or a "
            "housing voucher. For example, charging an international student a bigger deposit or extra fees "
            "because they are not a U.S. citizen raises national-origin concerns, and deposit limits apply to "
            "everyone regardless."
        ),
    },
    {
        "id": "lead_paint",
        "topic": "lead paint, children under six",
        "citation": "M.G.L. c.111 §197, §199A",
        "url": AG_GUIDE_URL,
        "text": (
            "If a child under six lives in a rental unit built before 1978, the owner must remove or cover lead "
            "paint hazards. A landlord may not refuse to rent to a family, or end a tenancy, because a young "
            "child would trigger lead-paint obligations. Landlords must give tenants lead disclosure forms."
        ),
    },
    {
        "id": "tax_escalator",
        "topic": "tax escalator clause, rent increase for property taxes",
        "citation": "M.G.L. c.186 §15C; 940 CMR 3.17(3)(a)",
        "url": C186_URL,
        "text": (
            "A clause making the tenant pay a share of property tax increases is valid only if it meets the "
            "statute's requirements, including stating the tenant's share as a percentage and limiting it to "
            "actual increases. Clauses that allow open-ended rent increases during a fixed lease without a "
            "clear formula are unfair under the Attorney General's regulations."
        ),
    },
    {
        "id": "practical_auto_renewal",
        "topic": "automatic renewal, notice to not renew, early termination, subletting (practical guidance)",
        "citation": "Practical guidance (no specific statute); see MassLegalHelp 'Read the Lease Carefully'",
        "url": "https://www.masslegalhelp.org/housing/moving",
        "text": (
            "Some leases automatically renew for a new term unless the tenant gives written notice a set number "
            "of days before the end date. Massachusetts has no statute banning these clauses, so they are not "
            "illegal by themselves, but long notice periods (60-90 days) are easy for students to miss. "
            "Tenants should calendar the deadline or negotiate a shorter one. Early termination fees, "
            "subletting bans and roommate-replacement rules are generally negotiable business terms; the key "
            "check is that they do not add hidden fees beyond what the law allows."
        ),
    },
]


# ---------------------------------------------------------------------------
# Embedding + vector store
# ---------------------------------------------------------------------------
def _embedding_function():
    from chromadb.utils import embedding_functions
    # all-MiniLM-L6-v2 (ONNX, runs on CPU, no API key)
    return embedding_functions.DefaultEmbeddingFunction()


def get_client(path: str = CHROMA_PATH):
    import chromadb
    return chromadb.PersistentClient(path=path)


def get_collection(client=None, embedding_function=None):
    client = client or get_client()
    return client.get_or_create_collection(
        name=LAW_COLLECTION,
        embedding_function=embedding_function or _embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def download_official_guides(dest: str = "legal_docs") -> list[str]:
    """Download the AG's 2025 Guide to Landlord and Tenant Rights (optional; needs internet)."""
    import requests
    Path(dest).mkdir(exist_ok=True)
    out = Path(dest) / "AG_Guide_Landlord_Tenant_Rights_2025.pdf"
    if out.exists():
        return [str(out)]
    try:
        r = requests.get(AG_GUIDE_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0 LeaseGuard student project"})
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            raise ValueError("response was not a PDF")
        out.write_bytes(r.content)
        return [str(out)]
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Could not download AG guide ({e}). The seed corpus will still work.")
        return []


def _chunk_pdf(path: str, chunk_chars: int = 1200, overlap: int = 150) -> list[dict]:
    import pymupdf
    chunks = []
    name = Path(path).stem
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc, start=1):
            text = " ".join(page.get_text().split())
            if len(text) < 80:
                continue
            start = 0
            while start < len(text):
                piece = text[start:start + chunk_chars]
                cid = hashlib.md5(f"{name}-{pno}-{start}".encode()).hexdigest()[:12]
                chunks.append({
                    "id": f"{name}-p{pno}-{cid}",
                    "topic": f"{name} page {pno}",
                    "citation": f"{name.replace('_', ' ')}, p.{pno}",
                    "url": AG_GUIDE_URL if "AG_Guide" in name else "",
                    "text": piece,
                })
                start += chunk_chars - overlap
    return chunks


def build_knowledge_base(pdf_dir: Optional[str] = "legal_docs", reset: bool = False,
                         client=None, embedding_function=None) -> dict:
    """Index the seed corpus (+ any PDFs in pdf_dir). Safe to call repeatedly (upsert)."""
    client = client or get_client()
    if reset:
        try:
            client.delete_collection(LAW_COLLECTION)
        except Exception:
            pass
    col = get_collection(client, embedding_function)
    docs = list(SEED_CORPUS)
    if pdf_dir and os.path.isdir(pdf_dir):
        for f in sorted(Path(pdf_dir).glob("*.pdf")):
            docs.extend(_chunk_pdf(str(f)))
    col.upsert(
        ids=[d["id"] for d in docs],
        documents=[f"{d['topic']}. {d['text']}" for d in docs],
        metadatas=[{"citation": d["citation"], "url": d["url"], "topic": d["topic"],
                    "kind": "seed" if d in SEED_CORPUS else "pdf"} for d in docs],
    )
    return {"total_chunks": col.count(), "seed": len(SEED_CORPUS), "pdf_chunks": len(docs) - len(SEED_CORPUS)}


def retrieve(query: str, k: int = TOP_K, collection=None) -> list[dict]:
    """Top-k law passages for a query, each with citation, url and a relevance flag."""
    col = collection or get_collection()
    res = col.query(query_texts=[query], n_results=k)
    out = []
    for i, doc_id in enumerate(res["ids"][0]):
        dist = float(res["distances"][0][i])
        meta = res["metadatas"][0][i]
        out.append({
            "id": doc_id,
            "text": res["documents"][0][i],
            "citation": meta.get("citation", ""),
            "url": meta.get("url", ""),
            "distance": round(dist, 3),
            "relevant": dist <= MAX_RELEVANT_DISTANCE,
        })
    return out
