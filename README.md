# LeaseGuard

LeaseGuard is a multi-agent assistant that helps students, especially international students, review a rental lease before signing it. It checks the lease against Massachusetts tenant law, flags illegal or unfair clauses, answers questions about tenant rights, and drafts a negotiation email to the landlord.

Final project for IE 5374 Applied Generative AI, Northeastern University, Fall 2026.

**Live app:** https://leaseguard-ma.streamlit.app/

## What it does

- Upload a lease PDF (or use the built-in sample lease)
- Flags each clause as illegal, unfair, caution or OK, with a plain-English explanation and the relevant Massachusetts law
- Highlights the flagged clauses directly on the PDF
- Answers open-ended questions, e.g. "Can my landlord keep my deposit for normal wear and tear?"
- Drafts a polite email asking the landlord to change the problem clauses

## How it works

| Agent | Model | Job |
|---|---|---|
| Clause Extractor | GPT-OSS-120B (Groq) | Classifies clauses and pulls out key terms |
| Legal Retriever | ChromaDB | Finds relevant Massachusetts law passages |
| Risk Analyst | Claude Sonnet 5.5 | Scores each clause using only the retrieved law |
| Query Guard | GPT-OSS-20B (Groq) | Routes chat messages, blocks off-topic and prompt-injection attempts |
| Legal Reasoner | Claude Sonnet 5.5 | Answers questions from the sources |
| Response Writer / Email Drafter | GPT-4o-mini | Writes the final answer or email in simple English |

The agents are orchestrated with LangGraph, and all model calls go through LiteLLM, which handles routing and fallbacks. PDFs are parsed with PyMuPDF, and the UI is built with Streamlit.

## Run locally

```bash
git clone https://github.com/Sanika0701/LeaseGuard.git
cd LeaseGuard
pip install -r requirements.txt
```

Set your API keys:

```bash
export GROQ_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export OPENAI_API_KEY="..."
```

Then start the app:

```bash
streamlit run app.py
```

## Project structure

```
app.py               Streamlit interface
requirements.txt     Dependencies
leaseguard/
    config.py        Model routing and settings
    llm.py           LiteLLM wrapper (routing, fallbacks, logging)
    knowledge.py     Massachusetts law knowledge base and retrieval
    pdf_utils.py     PDF validation, clause splitting, highlighting
    agents.py        The agents
    graph.py         LangGraph workflows
    sample_data.py   Sample leases and test data
```

## Disclaimer

LeaseGuard gives general information about Massachusetts tenant law, not legal advice. For your specific situation, contact a lawyer, your school's legal services office, or the Massachusetts Attorney General's Office.

## Team

- [Name 1]
- [Name 2]
- [Name 3]
