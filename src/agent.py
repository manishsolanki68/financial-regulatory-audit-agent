"""LangGraph Hybrid RAG + Deterministic Python Math Audit Agent (zero LLM arithmetic)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src.ingest import HybridAuditIndex
from src.math_engine import run_verified_calculations


class AuditState(TypedDict, total=False):
    question: str
    retrieved_chunks: list[dict[str, Any]]
    planned_calculations: list[dict[str, str]]
    verified_calculations: list[dict[str, Any]]
    audit_report: str
    trace: list[str]


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from string or Gemini 3.5 list-of-dict responses."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
        return {}


def get_llm(provider: str = "gemini", api_key: str | None = None, model_name: str | None = None):
    provider = provider.lower().strip()
    if provider == "groq":
        from langchain_groq import ChatGroq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY.")
        return ChatGroq(
            api_key=key,
            model=model_name or "llama-3.3-70b-versatile",
            temperature=0.0,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing GOOGLE_API_KEY / GEMINI_API_KEY.")
    return ChatGoogleGenerativeAI(
        google_api_key=key,
        model=model_name or "gemini-3.5-flash-lite",
        temperature=0.0,
    )


def build_audit_agent(
    index: HybridAuditIndex,
    provider: str = "gemini",
    api_key: str | None = None,
    model_name: str | None = None,
):
    llm = get_llm(provider=provider, api_key=api_key, model_name=model_name)

    def retrieve_evidence(state: AuditState) -> AuditState:
        trace = list(state.get("trace", []))
        docs = index.search(state["question"], top_k=6)
        trace.append(f"Hybrid RRF retrieval returned {len(docs)} evidence chunks")
        return {**state, "retrieved_chunks": docs, "trace": trace}

    def format_context(docs: list[dict[str, Any]]) -> str:
        blocks = []
        for i, doc in enumerate(docs, start=1):
            blocks.append(
                f"[SRC-{i}: {doc['source']}, Page {doc['page']} | {doc['content_type']}]\n{doc['text']}"
            )
        return "\n\n".join(blocks)

    def plan_python_math(state: AuditState) -> AuditState:
        trace = list(state.get("trace", []))
        context = format_context(state.get("retrieved_chunks", []))
        sys_prompt = (
            "You are a senior financial audit engineer. Extract exact numbers ONLY from the retrieved documents "
            "and plan deterministic Python arithmetic expressions for any ratios, growth rates, differences, "
            "or compliance checks needed to answer the question. Do NOT compute answers yourself. "
            'Return strict JSON: {"calculations": [{"label": "...", "expression": "(10290 / 49120) * 100", "unit": "%"}]} '
            'If no math is needed, return {"calculations": []}.'
        )
        user_msg = f"Evidence:\n{context}\n\nAudit Question: {state['question']}"
        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
        payload = extract_json_block(extract_text_content(resp.content))
        calcs = payload.get("calculations", [])
        trace.append(f"Planned {len(calcs)} deterministic Python math formulas")
        return {**state, "planned_calculations": calcs, "trace": trace}

    def execute_python_math(state: AuditState) -> AuditState:
        trace = list(state.get("trace", []))
        verified = run_verified_calculations(state.get("planned_calculations", []))
        ok_count = sum(1 for c in verified if c["status"] == "VERIFIED")
        trace.append(f"Python AST math engine verified {ok_count}/{len(verified)} calculations")
        return {**state, "verified_calculations": verified, "trace": trace}

    def draft_audit_report(state: AuditState) -> AuditState:
        trace = list(state.get("trace", []))
        context = format_context(state.get("retrieved_chunks", []))
        calc_json = json.dumps(state.get("verified_calculations", []), indent=2)

        sys_prompt = (
            "You are a Big-4 Financial & Regulatory Audit Lead. Write a concise, executive-ready audit memo "
            "using ONLY the retrieved evidence and the Python-verified calculations below. "
            "1. Attach exact citations like [Source: filename.pdf, Page X] after every figure and rule. "
            "2. Use ONLY the verified Python values for ratios/percentages—never invent or recompute numbers. "
            "3. End with a crisp **Compliance Status** verdict (Compliant / Watch / Non-Compliant) per rule checked."
        )
        user_msg = (
            f"Audit Question: {state['question']}\n\n"
            f"Retrieved Evidence:\n{context}\n\n"
            f"Python-Verified Calculations:\n{calc_json}"
        )
        resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
        report = extract_text_content(resp.content)
        trace.append("Citation-backed audit memo generated")
        return {**state, "audit_report": report, "trace": trace}

    graph = StateGraph(AuditState)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("plan_python_math", plan_python_math)
    graph.add_node("execute_python_math", execute_python_math)
    graph.add_node("draft_audit_report", draft_audit_report)

    graph.set_entry_point("retrieve_evidence")
    graph.add_edge("retrieve_evidence", "plan_python_math")
    graph.add_edge("plan_python_math", "execute_python_math")
    graph.add_edge("execute_python_math", "draft_audit_report")
    graph.add_edge("draft_audit_report", END)
    return graph.compile()
