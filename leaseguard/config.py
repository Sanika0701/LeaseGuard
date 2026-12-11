"""Central configuration: model routing, limits and risk weights.

Change model names here (or via environment variables) without touching agent code.
"""
import os

# ---------------------------------------------------------------------------
# Model routing table (LiteLLM model strings).
# Each task has a primary model plus ordered fallbacks used on error/timeout.
# ---------------------------------------------------------------------------
LLAMA_FAST = os.getenv("LG_LLAMA_FAST", "groq/openai/gpt-oss-20b")
LLAMA_BIG = os.getenv("LG_LLAMA_BIG", "groq/openai/gpt-oss-120b")
CLAUDE = os.getenv("LG_CLAUDE", "anthropic/claude-sonnet-5-5")
CLAUDE_SMALL = os.getenv("LG_CLAUDE_SMALL", "anthropic/claude-haiku-5-5")
GPT_MINI = os.getenv("LG_GPT_MINI", "gpt-4o-mini")

MODELS = {
    # Open-source, very fast: structure the lease into typed clauses + lease facts
    "extract": {"primary": LLAMA_BIG, "fallbacks": [LLAMA_FAST, GPT_MINI]},
    # Open-source, cheapest: classify user intent / guard against off-topic + injection
    "guard": {"primary": LLAMA_FAST, "fallbacks": [GPT_MINI]},
    # Closed-source, strongest reasoning: legal risk scoring grounded in retrieved law
    "risk": {"primary": CLAUDE, "fallbacks": [CLAUDE_SMALL, GPT_MINI]},
    # Closed-source reasoning for open-ended legal questions
    "reason": {"primary": CLAUDE, "fallbacks": [CLAUDE_SMALL, GPT_MINI]},
    # Closed-source, cheap + fluent: user-facing answers and negotiation emails
    "respond": {"primary": GPT_MINI, "fallbacks": [CLAUDE_SMALL, LLAMA_BIG]},
    "email": {"primary": GPT_MINI, "fallbacks": [CLAUDE_SMALL, LLAMA_BIG]},
}

MODEL_RATIONALE = {
    "extract": "GPT-OSS-120B on Groq: open-weight, very fast and cheap; extraction is pattern-matching, not deep reasoning.",
    "guard": "GPT-OSS-20B on Groq: small open-weight model; intent routing must not add latency to every chat turn.",
    "risk": "Claude: best at careful multi-step legal reasoning and following 'cite only these sources' constraints.",
    "reason": "Claude: same reasoning strengths for open-ended legal questions.",
    "respond": "GPT-4o-mini: cheap, fast, good at plain-English rewriting for non-native English speakers.",
    "email": "GPT-4o-mini: polite, well-formatted drafting at low cost.",
}

LLM_TIMEOUT = int(os.getenv("LG_LLM_TIMEOUT", "60"))   # seconds per call
LLM_RETRIES = int(os.getenv("LG_LLM_RETRIES", "1"))    # retries per model before fallback

# ---------------------------------------------------------------------------
# Input limits (edge-case handling)
# ---------------------------------------------------------------------------
MAX_FILE_MB = 15
MAX_PAGES = 40
MIN_CHARS_PER_PAGE = 60          # below this average -> probably a scanned PDF
MIN_LEASE_KEYWORDS = 4           # distinct lease keywords needed to accept a document
MAX_CLAUSE_CHARS = 2500
MAX_QUESTION_CHARS = 2000

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
CHROMA_PATH = os.getenv("LG_CHROMA_PATH", "chroma_db")
LAW_COLLECTION = "ma_tenant_law"
TOP_K = 4
MAX_RELEVANT_DISTANCE = 0.75     # cosine distance; above this a source is treated as not relevant

# ---------------------------------------------------------------------------
# Risk scoring
# ---------------------------------------------------------------------------
RISK_LEVELS = ["illegal", "unfair", "caution", "ok", "unknown"]
RISK_WEIGHTS = {"illegal": 25, "unfair": 10, "caution": 3, "ok": 0, "unknown": 2}
RISK_COLORS = {  # RGB 0-1 for PyMuPDF highlights, hex for UI
    "illegal": ((0.96, 0.42, 0.42), "#f26b6b"),
    "unfair": ((1.0, 0.68, 0.30), "#ffad4d"),
    "caution": ((1.0, 0.90, 0.35), "#ffe659"),
    "ok": ((0.55, 0.85, 0.55), "#8cd98c"),
    "unknown": ((0.75, 0.75, 0.75), "#bfbfbf"),
}

DISCLAIMER = (
    "LeaseGuard gives general legal information about Massachusetts tenant law, "
    "not legal advice. For your specific situation, contact a lawyer, your school's "
    "legal services office, or the Massachusetts Attorney General's Office."
)
