"""Chat UI: answer, cited job sheets, agent trace and usage for every question.

Run:  uv run streamlit run app.py
"""
import requests
import streamlit as st

from rag.agent import Assistant
from rag.config import AVAILABLE_APIS, BACKENDS, DEFAULT_BACKEND, key_source
from rag.tools import fiches

st.set_page_config(page_title="ROME career guidance", page_icon="🧭", layout="centered")

# A little CSS: source "chips" and a quieter page. Nothing else is restyled.
st.markdown("""
<style>
  #MainMenu, footer {visibility: hidden;}
  .chip {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
         border:1px solid rgba(128,128,128,.35); font-size:0.85rem;}
  .chip b {font-weight:600; margin-right:4px;}
  .muted {opacity:.65; font-size:0.85rem;}
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "Comment devenir notaire ?",
    "Assistante administrative, puis-je devenir secrétaire médicale ?",
    "Vers quels métiers peut évoluer un comptable ?",
    "J'aime l'informatique et la sécurité, quels métiers me conviendraient ?",
]


# ----------------------------------------------------------------------------
# Sidebar: model and retrieval settings
# ----------------------------------------------------------------------------
def installed_ollama_models() -> list[str]:
    """Models already pulled in Ollama (empty list if Ollama is not running)."""
    try:
        url = BACKENDS["ollama"]["base_url"].replace("/v1", "/api/tags")
        return sorted(m["name"].removesuffix(":latest") for m in requests.get(url, timeout=2).json()["models"])
    except Exception:
        return []


with st.sidebar:
    st.markdown("### 🧭 ROME career guidance")
    st.caption("541 France Travail job sheets (ROME v62) · domains M and K")

    options = ["ollama"] + AVAILABLE_APIS  # local first, then every API whose key is in .env
    labels = {"ollama": "Local (Ollama)", "openrouter": "OpenRouter API", "openai": "OpenAI API",
              "anthropic": "Anthropic API"}
    backend = st.radio("Model", options, index=options.index(DEFAULT_BACKEND) if DEFAULT_BACKEND in options else 0,
                       format_func=labels.get)
    if backend == "ollama":
        local = installed_ollama_models()
        default = BACKENDS["ollama"]["model"]
        model = st.selectbox("Local model", local, index=local.index(default) if default in local else 0) \
            if local else st.text_input("Local model", default)
        if not local:
            st.warning("Ollama is not responding: start the Ollama app.")
    else:
        model = BACKENDS[backend]["model"]
        st.caption(f"`{model}` · key: {key_source(backend)}")

    with st.expander("Advanced settings"):
        mode = st.selectbox("Retrieval", ["hybrid_rerank", "hybrid", "dense", "bm25"],
                            help="hybrid_rerank = BM25 + embeddings, RRF fusion, then reranker (best).")

    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Each question is answered on its own (no memory between questions).")


@st.cache_resource(show_spinner="Loading indexes and models…")
def get_assistant(backend: str, model: str, mode: str) -> Assistant:
    return Assistant(backend=backend, model=model, mode=mode)


# ----------------------------------------------------------------------------
# Rendering of one assistant answer
# ----------------------------------------------------------------------------
def render_answer(result: dict) -> None:
    st.markdown(result["answer"])
    if not result["in_corpus"]:
        st.caption("ℹ️ The assistant says this information is not in the corpus.")

    if result["sources"]:
        chips = "".join(
            f'<span class="chip"><b>{c}</b>{fiches()[c]["title"] if c in fiches() else "outside the corpus"}</span>'
            for c in result["sources"])
        st.markdown(chips, unsafe_allow_html=True)

    tools = ", ".join(t["name"] for t in result["tool_calls"]) or "none"
    st.markdown(
        f'<div class="muted">{result["latency_s"]} s · {result["tokens_in"]} → {result["tokens_out"]} tokens · '
        f'${result["cost_usd"]:.5f} · tools: {tools} · {result["model"]}</div>', unsafe_allow_html=True)

    with st.expander("Agent trace"):
        st.markdown("**Chunks retrieved by hybrid search**")
        st.code(", ".join(result["retrieved_chunks"]), language=None)
        for i, call in enumerate(result["tool_calls"], 1):
            st.markdown(f"**Tool call {i}: `{call['name']}`** `{call['arguments']}`")
            st.code(call["result_preview"][:800], language="json")
        if result["invalid_citations"]:
            st.warning(f"Rejected citations (never seen in the context): {result['invalid_citations']}")
        st.caption(f"Stop reason: {result['stop_reason']} · LLM calls: {result['llm_calls']}"
                   + (f" · JSON repaired ({result['validation_error'][:60]}…)" if result["validation_error"] else ""))


# ----------------------------------------------------------------------------
# Conversation
# ----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Read the new question first, so the welcome screen disappears as soon as one is asked.
question = st.chat_input("Ask about a job, in French (e.g. Comment devenir notaire ?)…") or st.session_state.pop("pending", None)

if not st.session_state.messages and not question:
    st.markdown("## What would you like to know about a job?")
    st.markdown('<p class="muted">Diplomas, working conditions, skills, career moves and career changes. '
                "Every answer cites its ROME job sheets. Ask in French: the job sheets are in French.</p>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["result"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the job sheets…"):
                result = get_assistant(backend, model, mode).ask(question)
        except Exception as e:  # e.g. Ollama not running, network error
            st.error(str(e))
            st.session_state.messages.pop()
            st.stop()
        render_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
