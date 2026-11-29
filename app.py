"""Minimal web UI: answer, sources, agent trace and usage.

Run:  uv run streamlit run app.py
"""
import streamlit as st

from rag.agent import Assistant
from rag.config import BACKENDS
from rag.tools import fiches

st.set_page_config(page_title="Assistant orientation ROME", page_icon="🧭", layout="wide")
st.title("🧭 Assistant d'orientation — fiches métiers ROME")
st.caption("Corpus : 541 fiches ROME (France Travail, v62 oct. 2026), domaines M (support à l'entreprise) et K (services à la personne).")

# Sidebar: choose model backend and retrieval mode (useful for the live demo comparison)
with st.sidebar:
    backend = st.radio("Modèle", list(BACKENDS), format_func=lambda b: f"{b} — {BACKENDS[b]['model']}")
    mode = st.selectbox("Recherche", ["hybrid_rerank", "hybrid", "dense", "bm25"])


@st.cache_resource  # load models only once per (backend, mode)
def get_assistant(backend: str, mode: str) -> Assistant:
    return Assistant(backend=backend, mode=mode)


question = st.text_input("Votre question", "Je suis assistante administrative, puis-je devenir secrétaire médicale ?")
if st.button("Demander", type="primary") and question:
    with st.spinner("Recherche et réflexion..."):
        result = get_assistant(backend, mode).ask(question)

    st.subheader("Réponse")
    st.write(result["answer"])
    if not result["in_corpus"]:
        st.info("L'assistant indique que la réponse n'est pas dans le corpus.")

    st.subheader("Sources citées")
    for code in result["sources"]:
        f = fiches().get(code)
        st.markdown(f"- **{code}** — {f['title'] if f else '(hors corpus)'}")
    if result["invalid_citations"]:
        st.warning(f"Citations rejetées (jamais vues dans le contexte) : {result['invalid_citations']}")

    cols = st.columns(5)
    cols[0].metric("Latence", f"{result['latency_s']} s")
    cols[1].metric("Tokens in/out", f"{result['tokens_in']}/{result['tokens_out']}")
    cols[2].metric("Coût", f"${result['cost_usd']:.5f}")
    cols[3].metric("Appels d'outils", result["n_tool_calls"])
    cols[4].metric("Arrêt", result["stop_reason"])

    with st.expander("Trace de l'agent"):
        st.write("Documents récupérés :", result["retrieved_doc_ids"])
        st.write("Chunks du contexte :", result["retrieved_chunks"])
        for call in result["tool_calls"]:
            st.code(f"{call['name']}({call['arguments']})\n→ {call['result_preview']}")
