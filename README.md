# Autonomous Financial & Regulatory Audit Agent

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Workflow-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![Hybrid Search](https://img.shields.io/badge/Hybrid_Search-BM25_%2B_RRF-1E3A8A)](https://github.com/dorianbrown/rank_bm25)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

An enterprise **Hybrid Document RAG & Deterministic Python Math Audit Agent** engineered for banking, consulting, and pharma regulatory compliance workflows. It parses multi-page PDF balance sheets into structured Markdown tables with exact page numbers, retrieves evidence via **BM25 + Vector Reciprocal Rank Fusion (RRF)**, and executes **all arithmetic in a safe Python AST sandbox** so LLMs never hallucinate financial ratios.

> **Live Demo:** [Open Live Streamlit App](https://financial-regulatory-audit-agent.streamlit.app/)  
> **Optional Hugging Face Corpus:** [Hugging Face Hub — financial-audit-rag-index](https://huggingface.co/manishsolanki68/financial-audit-rag-index)

## Indexed Real-World Corpus
- **HDFC Bank Annual Report FY2024-25** (Financial statements, CRAR, NPA tables)
- **Reliance Industries Annual Report FY2024-25** (Consolidated revenue, profit, balance sheet tables)
- **IFSCA Banking Regulation Circular** (Prudential & compliance requirements)

## App Preview

<img width="1360" height="603" alt="image" src="https://github.com/user-attachments/assets/7a33f668-09bc-42e7-b198-ca50abf9dd8b" />
<img width="1364" height="569" alt="image" src="https://github.com/user-attachments/assets/98e9ba2d-5a86-4832-9530-c109c0861b28" />
<img width="1357" height="511" alt="image" src="https://github.com/user-attachments/assets/0808d571-430d-4104-81f7-cce3deccf8f3" />
<img width="1349" height="559" alt="image" src="https://github.com/user-attachments/assets/893d201d-c8ed-4c1b-bd2a-739281182bd2" />
<img width="1358" height="562" alt="image" src="https://github.com/user-attachments/assets/c801397a-5b51-4278-b766-73e85005dac9" />
<img width="1356" height="532" alt="image" src="https://github.com/user-attachments/assets/80d5ccfc-4403-439a-bca6-cf708b6e8caf" />



## Architecture

```mermaid
flowchart LR
    PDF["Financial Reports & Regulatory Circular PDFs"] --> P["Table-Aware Parser (pdfplumber / Docling)"]
    P --> H["Hybrid Index (BM25 + Vector TF-IDF via RRF)"]
    Q["Audit / Compliance Question"] --> H
    H --> M["LangGraph Math Planner (Extract Raw Values Only)"]
    M --> AST["Safe Python AST Calculator (Zero LLM Arithmetic)"]
    AST --> R["Executive Audit Memo with Exact Page Citations"]
    R --> UI["Streamlit UI + Verified Sources & Math Log"]
```

## Key Engineering Highlights

- **Table-Aware Parsing (`src/ingest.py`)**: Extracts financial tables into Markdown with exact source filenames and page numbers attached as metadata, keeping balance-sheet rows intact. Supports live PDF uploads directly in Streamlit and optional **IBM Docling** parsing inside `notebooks/financial_audit_pipeline.ipynb`.
- **Hybrid Retrieval with RRF (`src/ingest.py`)**: Combines exact keyword/number retrieval (`rank_bm25`) with dense n-gram cosine similarity (`TfidfVectorizer`) using Reciprocal Rank Fusion so exact clauses and numeric figures surface reliably.
- **Zero-Hallucination Math Sandbox (`src/math_engine.py`)**: Uses Python's `ast` module to safely evaluate arithmetic formulas (blocking arbitrary code execution) and logs every verified formula + result for auditability.
- **LangGraph Audit Pipeline (`src/agent.py`)**: Orchestrates `retrieve_evidence -> plan_python_math -> execute_python_math -> draft_audit_report` using `gemini-3.5-flash-lite` (with Groq support).
- **Zero-Leak Deployment (`app.py`)**: Keeps API keys strictly server-side in Streamlit Secrets with a clean sidebar displaying only Sample Audit Questions and PDF uploads.

## Repository Structure

```text
financial-regulatory-audit-agent/
├── app.py                                      # Clean 2-tab Streamlit audit UI + live PDF upload
├── src/
│   ├── ingest.py                               # Table-aware PDF parser + BM25/TF-IDF RRF Hybrid Index
│   ├── math_engine.py                          # Safe AST Python calculator + compliance ratio engine
│   ├── agent.py                                # LangGraph Hybrid RAG + Python Math audit agent
│   └── hf_loader.py                            # Optional Hugging Face Hub chunk loader
├── notebooks/
│   └── financial_audit_pipeline.ipynb          # Optional Kaggle notebook (Docling + HF upload)
├── requirements.txt                            # Pinned lightweight production dependencies
└── .streamlit/
    ├── config.toml                             # Corporate navy theme
    └── secrets.toml.example                    # Secrets template
```

## Quickstart (Windows `cmd`)

```bat
git clone https://github.com/manishsolanki68/financial-regulatory-audit-agent.git
cd financial-regulatory-audit-agent
python -m venv venv
venv\Scriptsctivate
pip install -r requirements.txt
streamlit run app.py
```
