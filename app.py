# --- ChromaDB needs sqlite >= 3.35; Streamlit Cloud ships an older one. Swap in pysqlite3 if present. ---
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import time

import pandas as pd
import streamlit as st

st.set_page_config(page_title="LeaseGuard", page_icon="🛡️", layout="wide")

# API keys: Streamlit secrets (cloud) or environment variables (local)
for key in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
    except Exception:
        pass

from leaseguard import agents, knowledge, sample_data  # noqa: E402
from leaseguard.config import DISCLAIMER, MODEL_RATIONALE, MODELS, RISK_COLORS  # noqa: E402
from leaseguard.graph import build_analysis_graph, build_chat_graph  # noqa: E402
from leaseguard.pdf_utils import render_pages  # noqa: E402

RISK_EMOJI = {"illegal": "🔴", "unfair": "🟠", "caution": "🟡", "ok": "🟢", "unknown": "⚪"}
STAGE_LABELS = {"ingest": "Reading PDF", "extract": "Clause Extractor (Llama 3 / Groq)",
                "retrieve": "Legal Retriever (ChromaDB)", "assess": "Risk Analyst (Claude)",
                "summarize": "Scoring + highlighting"}


@st.cache_resource(show_spinner="Loading Massachusetts tenant-law knowledge base...")
def init():
    knowledge.build_knowledge_base(pdf_dir="legal_docs")
    return build_analysis_graph(), build_chat_graph()


analysis_graph, chat_graph = init()
ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("pdf_bytes", None)
ss.setdefault("messages", [])
ss.setdefault("trace", [])
ss.setdefault("email", None)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🛡️ LeaseGuard")
    st.caption("Check your Massachusetts lease before you sign.")
    missing = [k for k in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY") if not os.getenv(k)]
    if missing:
        st.warning("Missing API keys: " + ", ".join(missing) + ". Fallback models will be used where possible.")
    st.subheader("Model routing")
    st.dataframe(pd.DataFrame([{"task": t, "model": r["primary"].split("/")[-1], "why": MODEL_RATIONALE[t]}
                               for t, r in MODELS.items()]), hide_index=True, width="stretch")
    st.subheader("Agent trace")
    if ss.trace:
        df = pd.DataFrame(ss.trace)
        cols = [c for c in ["agent", "model", "latency_s", "cost_usd", "fallback_used", "status"] if c in df]
        st.dataframe(df[cols].tail(25), hide_index=True, width="stretch")
        if "cost_usd" in df:
            st.caption(f"Calls: {len(df)} · total cost ≈ ${df['cost_usd'].fillna(0).sum():.4f}")
    else:
        st.caption("Runs will appear here.")
    st.divider()
    st.caption(DISCLAIMER)

# ------------------------------------------------------------------ upload
st.header("Review a lease")
c1, c2 = st.columns([3, 1])
with c1:
    up = st.file_uploader("Upload your lease (PDF)", type=["pdf"])
with c2:
    st.write("")
    st.write("")
    if st.button("Use sample lease", width="stretch"):
        ss.pdf_bytes = sample_data.make_sample_lease()
        ss.result, ss.messages, ss.email = None, [], None
if up is not None:
    data = up.getvalue()
    if data != ss.pdf_bytes:
        ss.pdf_bytes, ss.result, ss.messages, ss.email = data, None, [], None

if ss.pdf_bytes and st.button("🔍 Analyze lease", type="primary"):
    state = {"pdf_bytes": ss.pdf_bytes, "trace": [], "timings": {}}
    final = dict(state)
    t0 = time.time()
    with st.status("Running LeaseGuard agents...", expanded=True) as status:
        for update in analysis_graph.stream(state, stream_mode="updates"):
            for node, out in update.items():
                out = out or {}
                if node == "ingest" and out.get("error"):
                    status.update(label="Could not analyze this file", state="error")
                st.write(f"✅ {STAGE_LABELS.get(node, node)} ({out.get('timings', {}).get(node, 0)}s)")
                for k, v in out.items():
                    if k == "trace":
                        final["trace"] = final.get("trace", []) + v
                    elif k == "timings":
                        final["timings"] = {**final.get("timings", {}), **v}
                    else:
                        final[k] = v
        if not final.get("error"):
            status.update(label=f"Done in {time.time() - t0:.1f}s", state="complete", expanded=False)
    ss.result = final
    ss.trace += final.get("trace", [])
    st.rerun()

res = ss.result
if res and res.get("error"):
    st.error(res["error"])
elif res:
    summ = res["summary"]
    counts = summ["counts"]
    m = st.columns(5)
    m[0].metric("Risk score", f"{summ['risk_score']}/100")
    m[1].metric("🔴 Illegal", counts.get("illegal", 0))
    m[2].metric("🟠 Unfair", counts.get("unfair", 0))
    m[3].metric("🟡 Caution", counts.get("caution", 0))
    m[4].metric("🟢 OK", counts.get("ok", 0))
    (st.error if summ["risk_score"] >= 50 else st.warning if summ["risk_score"] >= 20 else st.success)(summ["verdict"])

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Flagged clauses", "📄 Highlighted lease", "💬 Ask LeaseGuard",
                                      "✉️ Negotiation email"])
    with tab1:
        show_ok = st.toggle("Show OK clauses", value=False)
        order = {"illegal": 0, "unfair": 1, "caution": 2, "unknown": 3, "ok": 4}
        for c in sorted(res["clauses"], key=lambda c: order[res["assessments"].get(c["id"], {}).get("risk_level", "ok")]):
            a = res["assessments"].get(c["id"])
            if not a or (a["risk_level"] == "ok" and not show_ok):
                continue
            with st.expander(f"{RISK_EMOJI[a['risk_level']]} {a['risk_level'].upper()} · {a['title']} "
                             f"(p.{c['page']}, {c['id']})", expanded=a["risk_level"] == "illegal"):
                color = RISK_COLORS[a["risk_level"]][1]
                st.markdown(f"<div style='border-left:5px solid {color};padding:6px 12px;background:#fafafa;"
                            f"color:#222;font-size:0.92em'>{c['text']}</div>", unsafe_allow_html=True)
                st.markdown(f"**Why:** {a['explanation']}")
                if a.get("suggested_change"):
                    st.markdown(f"**Ask for:** {a['suggested_change']}")
                for cd in a.get("citation_details", []):
                    st.markdown(f"📚 [{cd['citation']}]({cd['url']})" if cd["url"] else f"📚 {cd['citation']}")
                st.caption(f"Confidence {a.get('confidence', 0):.0%} · grounded: {a.get('grounded')}")
    with tab2:
        hl = res.get("highlighted_pdf")
        if hl:
            st.download_button("⬇️ Download highlighted PDF", hl, "lease_highlighted.pdf", "application/pdf")
            for i, img in enumerate(render_pages(hl)):
                st.image(img, caption=f"Page {i + 1}", width="stretch")
    with tab3:
        st.caption('Try: "Can my landlord keep my deposit for normal wear and tear?" or "Is clause 4 legal?"')
        for msg in ss.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        q = st.chat_input("Ask about your lease or Massachusetts tenant law")
        if q:
            ss.messages.append({"role": "user", "content": q})
            lease = {k: res[k] for k in ("clauses", "assessments", "facts")}
            with st.spinner("Thinking..."):
                out = chat_graph.invoke({"question": q, "history": ss.messages[:-1], "lease": lease, "trace": []})
            ss.messages.append({"role": "assistant", "content": out.get("answer", "Sorry, something went wrong.")})
            ss.trace += out.get("trace", [])
            st.rerun()
    with tab4:
        issues = [a for a in res["assessments"].values() if a["risk_level"] in ("illegal", "unfair")]
        st.write(f"{len(issues)} clause(s) will be raised with the landlord.")
        tone = st.selectbox("Tone", ["polite and collaborative", "firm but respectful", "brief and direct"])
        name = st.text_input("Your name", value=res.get("facts", {}).get("tenant_name") or "")
        if st.button("Draft email"):
            with st.spinner("Drafting..."):
                email, tr = agents.draft_email(issues, res.get("facts", {}), tone=tone, tenant_name=name)
            ss.email, ss.trace = email, ss.trace + tr
        if ss.email:
            st.text_input("Subject", ss.email["subject"])
            body = st.text_area("Body", ss.email["body"], height=320)
            st.download_button("⬇️ Download email (.txt)", f"Subject: {ss.email['subject']}\n\n{body}", "email.txt")
else:
    st.info("Upload a lease or click **Use sample lease**, then press **Analyze lease**.")
