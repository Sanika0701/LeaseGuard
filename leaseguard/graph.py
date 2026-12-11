"""LangGraph orchestration.

analysis graph:  ingest -> extract -> retrieve -> assess -> summarize
                   |  (bad input)
                   +--> END with a friendly error

chat graph:      guard --(off_topic/unsafe)--> decline
                       --(email_request)-----> draft_email
                       --(lease/tenant law)--> retrieve_context -> reason -> respond
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents, knowledge, pdf_utils
from .llm import LLMError


# ---------------------------------------------------------------------------
# Analysis graph
# ---------------------------------------------------------------------------
class AnalysisState(TypedDict, total=False):
    pdf_bytes: bytes
    error: Optional[str]
    doc_info: dict
    lease_text: str
    clauses: list[dict]
    facts: dict
    extracted: dict
    retrieved: dict
    assessments: dict
    summary: dict
    highlighted_pdf: bytes
    trace: Annotated[list, operator.add]       # every node appends its records
    timings: Annotated[dict, lambda a, b: {**a, **b}]


def _timed(name):
    def deco(fn):
        def wrapper(state):
            t0 = time.time()
            out = fn(state) or {}
            out.setdefault("timings", {})[name] = round(time.time() - t0, 2)
            return out
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


@_timed("ingest")
def ingest_node(state: AnalysisState):
    try:
        doc = pdf_utils.open_pdf(state["pdf_bytes"])
        info = pdf_utils.check_is_lease(doc)
        clauses = [c.to_dict() for c in pdf_utils.segment_clauses(doc)]
        text = pdf_utils.full_text(doc)
        doc.close()
        if not clauses:
            return {"error": "No clauses could be found in this lease."}
        return {"doc_info": info, "clauses": clauses, "lease_text": text, "error": None}
    except pdf_utils.LeaseInputError as e:
        return {"error": str(e)}


@_timed("extract")
def extract_node(state: AnalysisState):
    facts, t1 = agents.extract_facts(state["lease_text"])
    extracted, t2 = agents.extract_clauses(state["clauses"])
    return {"facts": facts, "extracted": extracted, "trace": t1 + t2}


@_timed("retrieve")
def retrieve_node(state: AnalysisState):
    col = knowledge.get_collection()
    retrieved = {}
    for c in state["clauses"]:
        ex = state["extracted"].get(c["id"], {})
        if ex.get("is_substantive", True) or c.get("injection_suspected"):
            retrieved[c["id"]] = agents.retrieve_for_clause(c, ex, collection=col)
    return {"retrieved": retrieved,
            "trace": [{"agent": "Legal Retriever", "model": "ChromaDB + MiniLM", "status": "ok",
                       "queries": len(retrieved)}]}


@_timed("assess")
def assess_node(state: AnalysisState):
    assessments, trace = agents.assess_all(state["clauses"], state["extracted"], state["retrieved"],
                                           state.get("facts", {}))
    return {"assessments": assessments, "trace": trace}


@_timed("summarize")
def summarize_node(state: AnalysisState):
    summary = agents.summarize(state["assessments"])
    highlighted = pdf_utils.highlight_pdf(state["pdf_bytes"], state["clauses"], state["assessments"])
    return {"summary": summary, "highlighted_pdf": highlighted}


def _after_ingest(state: AnalysisState) -> str:
    return "error" if state.get("error") else "ok"


def build_analysis_graph():
    g = StateGraph(AnalysisState)
    g.add_node("ingest", ingest_node)
    g.add_node("extract", extract_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("assess", assess_node)
    g.add_node("summarize", summarize_node)
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", _after_ingest, {"error": END, "ok": "extract"})
    g.add_edge("extract", "retrieve")
    g.add_edge("retrieve", "assess")
    g.add_edge("assess", "summarize")
    g.add_edge("summarize", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Chat graph
# ---------------------------------------------------------------------------
class ChatState(TypedDict, total=False):
    question: str
    history: list[dict]
    lease: Optional[dict]          # result of the analysis graph (clauses, assessments, facts) or None
    email_tone: str
    decision: dict
    law_docs: list[dict]
    lease_ctx: list[dict]
    reasoned: dict
    answer: str
    email: dict
    trace: Annotated[list, operator.add]


def guard_node(state: ChatState):
    decision, trace = agents.guard(state["question"], state.get("history", []), bool(state.get("lease")))
    return {"decision": decision, "trace": trace}


def decline_node(state: ChatState):
    return {"answer": agents.DECLINE_MSG}


def email_node(state: ChatState):
    lease = state.get("lease") or {}
    issues = [a for a in lease.get("assessments", {}).values() if a["risk_level"] in ("illegal", "unfair")]
    if not issues:
        return {"answer": "Upload and analyze a lease first - I draft the email from the clauses LeaseGuard flags."}
    email, trace = agents.draft_email(issues, lease.get("facts", {}), tone=state.get("email_tone") or
                                      "polite and collaborative", extra_request=state["question"])
    return {"email": email, "answer": f"**Subject:** {email['subject']}\n\n{email['body']}", "trace": trace}


def retrieve_context_node(state: ChatState):
    q = state["decision"]["standalone_question"]
    law_docs = knowledge.retrieve(q, k=5)
    lease = state.get("lease") or {}
    lease_ctx = agents.find_lease_clauses(q, lease.get("clauses", [])) if lease else []
    return {"law_docs": law_docs, "lease_ctx": lease_ctx,
            "trace": [{"agent": "Legal Retriever", "model": "ChromaDB + MiniLM", "status": "ok",
                       "hits": len(law_docs)}]}


def reason_node(state: ChatState):
    try:
        ans, trace = agents.reason(state["decision"]["standalone_question"], state["law_docs"],
                                   state["lease_ctx"], (state.get("lease") or {}).get("assessments"))
    except (LLMError, ValueError) as e:
        ans = {"answer_points": [], "citations": [], "lease_clauses_used": [], "insufficient_context": True,
               "confidence": 0.0}
        trace = [{"agent": "Legal Reasoner", "status": "error", "error": str(e)[:200]}]
    return {"reasoned": ans, "trace": trace}


def respond_node(state: ChatState):
    try:
        text, trace = agents.respond(state["decision"]["standalone_question"], state["reasoned"], state["law_docs"])
    except LLMError as e:
        pts = state["reasoned"].get("answer_points") or ["Sorry - the answer service is unavailable right now."]
        text, trace = "\n".join(f"- {p}" for p in pts), [{"agent": "Response Writer", "status": "error",
                                                          "error": str(e)[:200]}]
    return {"answer": text, "trace": trace}


def _route_intent(state: ChatState) -> str:
    intent = state["decision"]["intent"]
    if intent in ("off_topic", "unsafe"):
        return "decline"
    if intent == "email_request":
        return "email"
    return "answer"


def build_chat_graph():
    g = StateGraph(ChatState)
    g.add_node("guard", guard_node)
    g.add_node("decline", decline_node)
    g.add_node("draft_email", email_node)
    g.add_node("retrieve_context", retrieve_context_node)
    g.add_node("reason", reason_node)
    g.add_node("respond", respond_node)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", _route_intent,
                            {"decline": "decline", "email": "draft_email", "answer": "retrieve_context"})
    g.add_edge("retrieve_context", "reason")
    g.add_edge("reason", "respond")
    for n in ("decline", "draft_email", "respond"):
        g.add_edge(n, END)
    return g.compile()


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------
_ANALYSIS = None
_CHAT = None


def analyze_lease(pdf_bytes: bytes) -> dict[str, Any]:
    global _ANALYSIS
    _ANALYSIS = _ANALYSIS or build_analysis_graph()
    return _ANALYSIS.invoke({"pdf_bytes": pdf_bytes, "trace": [], "timings": {}})


def ask(question: str, history: Optional[list] = None, lease: Optional[dict] = None,
        email_tone: str = "polite and collaborative") -> dict[str, Any]:
    global _CHAT
    _CHAT = _CHAT or build_chat_graph()
    return _CHAT.invoke({"question": question, "history": history or [], "lease": lease,
                         "email_tone": email_tone, "trace": []})
