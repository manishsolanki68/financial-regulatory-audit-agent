"""Streamlit UI for the Autonomous Financial & Regulatory Audit Agent."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.agent import build_audit_agent
from src.hf_loader import load_hf_chunks
from src.ingest import HybridAuditIndex, get_sample_audit_chunks, parse_pdf_to_chunks
from src.math_engine import compute_core_audit_ratios

load_dotenv()

st.set_page_config(
    page_title="Autonomous Financial & Regulatory Audit Agent",
    page_icon="🏦",
    layout="wide",
)


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


@st.cache_resource
def load_base_chunks(hf_repo: str) -> tuple[list[dict], str]:
    hf_chunks = load_hf_chunks(repo_id=hf_repo or None, hf_token=get_secret("HF_TOKEN") or None)
    if hf_chunks:
        return hf_chunks, f"hf://{hf_repo}"
    return get_sample_audit_chunks(), "Built-in Illustrative Demo Corpus"


# Server-only secrets — never exposed in the browser UI
provider = "gemini"
model_name = "gemini-3.5-flash-lite"
api_key = get_secret("GOOGLE_API_KEY")
hf_repo = get_secret("HF_REPO_ID", "")

base_chunks, corpus_source = load_base_chunks(hf_repo)

if "uploaded_chunks" not in st.session_state:
    st.session_state["uploaded_chunks"] = []
if "uploaded_names" not in st.session_state:
    st.session_state["uploaded_names"] = []

with st.sidebar:
    st.header("Sample Audit Questions")
    sample_questions = [
        "Compare HDFC Bank's and Reliance Industries' FY2024-25 Net Profit and Revenue growth YoY using exact table figures and page citations.",
        "Extract HDFC Bank's Capital Adequacy Ratio (CRAR / Tier-1), Gross NPA, and Net NPA in FY2024-25 and verify the figures.",
        "Summarize the key prudential, capital, and compliance requirements in the IFSCA Banking Regulation Circular with exact page citations.",
    ]
    for idx, q_text in enumerate(sample_questions):
        if st.button(q_text[:68] + "...", key=f"audit_q_{idx}", use_container_width=True):
            st.session_state["active_question"] = q_text

    st.divider()
    st.header("Upload Custom PDFs")
    uploaded_files = st.file_uploader(
        "Add Annual Reports or Circulars (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Parse & Index Uploaded PDFs", use_container_width=True):
        new_chunks: list[dict] = []
        names: list[str] = []
        with st.spinner("Extracting tables & text with page metadata..."):
            for f in uploaded_files:
                parsed = parse_pdf_to_chunks(f.getvalue(), filename=f.name)
                new_chunks.extend(parsed)
                names.append(f.name)
        st.session_state["uploaded_chunks"] = new_chunks
        st.session_state["uploaded_names"] = names
        st.success(f"Indexed {len(new_chunks)} chunks from {len(names)} PDF(s).")

    if st.session_state["uploaded_names"]:
        st.caption("Active Custom PDFs: " + ", ".join(st.session_state["uploaded_names"]))
        if st.button("Reset to Demo Corpus", use_container_width=True):
            st.session_state["uploaded_chunks"] = []
            st.session_state["uploaded_names"] = []


active_chunks = st.session_state["uploaded_chunks"] or base_chunks
active_source = (
    f"{len(st.session_state['uploaded_names'])} Uploaded PDF(s)"
    if st.session_state["uploaded_chunks"]
    else corpus_source
)
hybrid_index = HybridAuditIndex(active_chunks)

st.title("Autonomous Financial & Regulatory Audit Agent")
st.caption("Hybrid Search (BM25 + Vector RRF) + LangGraph + Deterministic Python Math Engine")

m1, m2, m3 = st.columns(3)
m1.metric("Indexed Evidence Chunks", f"{len(active_chunks):,}")
m2.metric("Table Chunks Preserved", f"{sum(1 for c in active_chunks if c.get('content_type') == 'table'):,}")
m3.metric("Active Corpus", active_source)

if not st.session_state["uploaded_chunks"] and "Demo" in corpus_source:
    st.info(
        "Currently running on an **illustrative demo corpus** (clearly labeled `DEMO_*.pdf`) so you can test "
        "Hybrid RAG + Python Math immediately. Upload any real annual report or regulatory circular PDF in the sidebar to audit your own documents."
    )

tab_agent, tab_calc = st.tabs(
    ["1. Hybrid RAG & Math Audit Agent", "2. Deterministic Financial Ratio Checker"]
)

with tab_agent:
    question = st.text_input(
        "Enter an audit, financial ratio, or regulatory compliance question:",
        value=st.session_state.get("active_question", ""),
        placeholder="e.g., Compare Debt-to-Equity and Net Profit Margin of ApexBank vs SterlingFin...",
    )
    if st.button("Run Verified Audit", type="primary"):
        if not api_key:
            st.error("Missing GOOGLE_API_KEY in server secrets.")
        elif question.strip():
            with st.spinner("Running Hybrid Search (BM25 + Vector RRF), Python AST math, and audit synthesis..."):
                agent = build_audit_agent(
                    index=hybrid_index,
                    provider=provider,
                    api_key=api_key,
                    model_name=model_name,
                )
                result = agent.invoke({"question": question.strip()})

            st.subheader("Audit Memo")
            st.markdown(result.get("audit_report", "No audit report generated."))

            calcs = result.get("verified_calculations", [])
            if calcs:
                st.subheader("Verified Python Math Log")
                st.dataframe(pd.DataFrame(calcs), use_container_width=True)

            with st.expander("View Verified Sources, Hybrid Scores & Execution Trace"):
                for i, doc in enumerate(result.get("retrieved_chunks", []), start=1):
                    st.markdown(
                        f"**[SRC-{i}] `{doc['source']}` — Page {doc['page']} ({doc['content_type']})** "
                        f"| RRF: `{doc['rrf_score']}` · BM25: `{doc['bm25_score']}` · Vector: `{doc['vector_score']}`"
                    )
                    st.code(doc["text"], language="markdown")
                st.markdown("**Agent Execution Trace:**")
                for step in result.get("trace", []):
                    st.write(f"- {step}")

with tab_calc:
    st.subheader("Interactive Financial Ratio & Compliance Scorecard")
    c1, c2, c3, c4 = st.columns(4)
    rev = c1.number_input("Total Revenue", min_value=0.0, value=49120.0)
    pat = c2.number_input("Net Profit (PAT)", value=10290.0)
    debt = c3.number_input("Total Debt", min_value=0.0, value=74200.0)
    eq = c4.number_input("Shareholders Equity", min_value=0.01, value=51800.0)

    c5, c6, c7, c8 = st.columns(4)
    ca = c5.number_input("Current Assets", min_value=0.0, value=106800.0)
    cl = c6.number_input("Current Liabilities", min_value=0.01, value=76300.0)
    t1 = c7.number_input("Tier-1 Capital", min_value=0.0, value=48500.0)
    rwa = c8.number_input("Risk-Weighted Assets (RWA)", min_value=0.0, value=312000.0)

    if st.button("Compute Verified Ratios", type="primary"):
        out = compute_core_audit_ratios(rev, pat, debt, eq, ca, cl, t1, rwa)
        ratio_df = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in out["ratios"].items()]
        )
        st.dataframe(ratio_df, use_container_width=True)
        fig = px.bar(ratio_df, x="Metric", y="Value", title="Computed Financial & Capital Ratios", color="Metric")
        fig.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)

        if out["flags"]:
            for flag in out["flags"]:
                st.warning(flag)
        else:
            st.success("All computed ratios meet the illustrative benchmark thresholds.")
