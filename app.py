import streamlit as st
from datetime import datetime
from src.ensemble import OllamaEnsembleManager
from src.consensus import LexicalConsensusEngine
from src.retriever import WebRAGRetriever

# Configure browser tab title and wide enterprise layout
st.set_page_config(
    page_title="TrustShield AI: RAG + 4-Model Calibration Dashboard",
    layout="wide"
)

# Initialize backend engines inside Streamlit session state so they persist across interactions
if 'retriever' not in st.session_state:
    st.session_state.retriever = WebRAGRetriever(max_results=3)
if 'ensemble' not in st.session_state:
    st.session_state.ensemble = OllamaEnsembleManager()
if 'consensus' not in st.session_state:
    st.session_state.consensus = LexicalConsensusEngine()


def generate_audit_markdown(query: str, rag_enabled: bool, rag_context: str,
                            metrics: dict, worker_responses: dict,
                            resolution_mode: str, final_output: str) -> str:
    """
    Compiles a formal, timestamped Markdown audit report of the live inference run
    for enterprise compliance logs or academic defense documentation.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    worker_section = "\n".join(
        [f"### Worker Node: `{model}`\n> {response}\n" for model, response in worker_responses.items()]
    )

    report = f"""# TrustShield AI: Inference Calibration & Audit Report
**Generated:** {timestamp}  
**System Topology:** 3-Worker Ensemble (`Llama 3.2`, `Phi-3`, `Gemma 2`) + Impartial Judge (`Qwen 2.5`)  
**Live Wikipedia/Web RAG:** {"Enabled" if rag_enabled else "Disabled"}  

---

## 1. Executive Summary & Telemetry
* **User Query:** `{query}`
* **Worker Consensus Score:** `{metrics['confidence_score']}%`
* **Jaccard Disagreement Index:** `{1.0 - metrics['average_consensus']:.4f}`
* **Calibration Threshold:** `35.0%`
* **Pipeline Route:** **{resolution_mode}**

---

## 2. Final Verified Output (Qwen 2.5 Impartial Judge)
{final_output}

---

## 3. Retrieved Grounding Context (RAG)
```text
{rag_context if rag_context.strip() else "No external web/Wikipedia context injected for this query."}
```

---

## 4. Raw Worker Node Transcripts (Pre-Judge Audit)
{worker_section}
"""
    return report


# Dashboard Header & Value Proposition
st.title("TrustShield AI: RAG-Grounded Ensemble Calibration")
st.subheader("Enterprise inference guardrails combining Wikipedia/Web RAG, multi-model consensus, and a neuro-symbolic judge.")
st.markdown("---")

# Layout Split: Left column for Query Input, Right column for System Topology
col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.write("### 1. Enter Factual or Time-Sensitive Query")
    user_query = st.text_input(
        "Input a current event, logic trap, or factual benchmark to test RAG grounding and consensus:",
        placeholder="Who is the current president of South Korea?"
    )

    use_rag = st.checkbox("Enable Live Wikipedia & Web RAG Grounding (Recommended)", value=True)
    submit_button = st.button("Run Calibration & Audit Diagnostics", type="primary")

with col_right:
    st.write("### 2. Active 4-Node Local Topology")
    st.info(
        "**Grounding Layer:** Wikipedia API + DuckDuckGo Fallback\n\n"
        "**Worker Node A:** Llama 3.2 (1B) - Context Layer\n\n"
        "**Worker Node B:** Phi-3 (3.8B) - Structural Reasoning Layer\n\n"
        "**Worker Node C:** Gemma 2 (2B) - Linguistic Validation Layer\n\n"
        "**Impartial Judge:** Qwen 2.5 (3B) - Neuro-Symbolic & RAG Audit"
    )

# Execution Pipeline triggered when the user clicks the button
if submit_button and user_query:
    st.markdown("---")
    st.markdown("### 3. Live Diagnostic & Self-Correction Analytics")

    # Stage 1: Retrieve external facts if RAG is enabled
    if use_rag:
        with st.spinner("Stage 1/3: Retrieving real-time Wikipedia & web context..."):
            rag_context = st.session_state.retriever.fetch_context(user_query)
    else:
        rag_context = ""

    # Stage 2: Query the 3 worker models and compute Jaccard lexical consensus
    with st.spinner("Stage 2/3: Broadcasting query to worker nodes and computing consensus..."):
        raw_responses = st.session_state.ensemble.get_ensemble_responses(
            user_query,
            rag_context if use_rag else ""
        )
        metrics = st.session_state.consensus.evaluate_ensemble_consensus(raw_responses)

    # Stage 3: Invoke Independent Hybrid Judge (Qwen 2.5) for audit & recovery
    with st.spinner("Stage 3/3: Independent Judge (Qwen 2.5) auditing worker drafts..."):
        resolution = st.session_state.ensemble.resolve_and_synthesize(
            user_query=user_query,
            rag_context=rag_context if use_rag else "",
            worker_responses=raw_responses,
            is_calibrated=metrics['is_calibrated']
        )

    final_verified_answer = resolution["final_answer"]
    resolution_mode = resolution["resolution_mode"]

    # Render top-level executive KPIs
    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            label="Worker Consensus Score",
            value=f"{metrics['confidence_score']}%"
        )
    with metric_col2:
        st.metric(
            label="Jaccard Disagreement Index",
            value=f"{1.0 - metrics['average_consensus']:.4f}"
        )
    with metric_col3:
        route_label = "DIRECT PASS" if metrics['is_calibrated'] else "AUTO-RECOVERY"
        st.metric(label="Pipeline Route", value=route_label)

    # Display Verified Outcome Banner
    if metrics['is_calibrated']:
        st.success(
            f"### VERIFIED CONSENSUS ANSWER ({resolution_mode})\n\n"
            f"Worker models agreed ({metrics['confidence_score']}%) and passed audit by Qwen 2.5.\n\n"
            f"**Final Verified Answer:**\n\n{final_verified_answer}"
        )
    else:
        st.warning(
            f"### HALLUCINATION INTERCEPTED -> {resolution_mode.upper()}\n\n"
            f"**Initial Alert:** Worker models diverged ({metrics['confidence_score']}% consensus, below the 35.0% threshold). "
            f"Unverified worker drafts were overridden by the Hybrid Judge using verified evidence.\n\n"
            f"**Final Verified Answer:**\n\n{final_verified_answer}"
        )

    # Generate downloadable compliance audit report
    audit_report_md = generate_audit_markdown(
        query=user_query,
        rag_enabled=use_rag,
        rag_context=rag_context,
        metrics=metrics,
        worker_responses=raw_responses,
        resolution_mode=resolution_mode,
        final_output=final_verified_answer
    )

    st.download_button(
        label="Download Formal Audit Report (.md)",
        data=audit_report_md,
        file_name=f"trustshield_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown"
    )

    # Expandable Audit Tray for full system transparency
    with st.expander("View Retrieved RAG Sources & Raw Worker Transcripts"):
        st.markdown("#### Retrieved Wikipedia / Web Grounding Context:")
        if rag_context.strip():
            st.info(rag_context)
        else:
            st.write("No external web/Wikipedia context required or retrieved for this query.")

        st.markdown("#### Raw Worker Node Drafts (Pre-Judge):")
        for model_name, response_text in raw_responses.items():
            st.markdown(f"**Worker Node [{model_name}]:**")
            st.code(response_text)
