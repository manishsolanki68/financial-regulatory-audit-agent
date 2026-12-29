"""Table-aware PDF ingestion and Hybrid Search (BM25 + TF-IDF cosine via Reciprocal Rank Fusion)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[.,/-][a-zA-Z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def table_to_markdown(table: list[list[str | None]]) -> str:
    """Convert an extracted PDF table into clean Markdown rows."""
    cleaned_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])


def parse_pdf_to_chunks(
    source: Path | bytes,
    filename: str,
    chunk_size: int = 1100,
    overlap: int = 150,
    max_pages: int = 80,
) -> list[dict[str, Any]]:
    """Extract text and structured Markdown tables per page with exact page metadata."""
    chunks: list[dict[str, Any]] = []
    pdf_ctx = pdfplumber.open(io.BytesIO(source)) if isinstance(source, bytes) else pdfplumber.open(str(source))

    with pdf_ctx as pdf:
        for page_num, page in enumerate(pdf.pages[:max_pages], start=1):
            raw_text = (page.extract_text() or "").strip()
            tables = page.extract_tables() or []

            table_mds: list[str] = []
            for tbl in tables:
                md = table_to_markdown(tbl)
                if md:
                    table_mds.append(md)

            if table_mds:
                combined_tables = "\n\n".join(table_mds)
                chunks.append(
                    {
                        "source": filename,
                        "page": page_num,
                        "content_type": "table",
                        "text": combined_tables[:2600],
                    }
                )

            if raw_text:
                step = max(chunk_size - overlap, 200)
                for start in range(0, len(raw_text), step):
                    snippet = raw_text[start : start + chunk_size].strip()
                    if len(snippet) >= 60:
                        chunks.append(
                            {
                                "source": filename,
                                "page": page_num,
                                "content_type": "text",
                                "text": snippet,
                            }
                        )
    return chunks


class HybridAuditIndex:
    """Combines BM25 exact keyword/number matching with TF-IDF vector similarity using RRF."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        corpus = [
            f"{c.get('source', '')} Page {c.get('page', 0)} {c.get('content_type', '')} {c.get('text', '')}"
            for c in chunks
        ]
        self.tokenized_corpus = [tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=25000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def search(self, query: str, top_k: int = 6, rrf_k: int = 60) -> list[dict[str, Any]]:
        if not self.chunks or self.bm25 is None or self.tfidf_matrix is None:
            return []

        q_tokens = tokenize(query)
        bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=float)
        vec_scores = cosine_similarity(self.vectorizer.transform([query]), self.tfidf_matrix).ravel()

        bm25_rank = np.argsort(bm25_scores)[::-1]
        vec_rank = np.argsort(vec_scores)[::-1]

        rrf_scores = np.zeros(len(self.chunks), dtype=float)
        for rank_pos, idx in enumerate(bm25_rank[:30], start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank_pos)
        for rank_pos, idx in enumerate(vec_rank[:30], start=1):
            rrf_scores[idx] += 1.0 / (rrf_k + rank_pos)

        top_indices = np.argsort(rrf_scores)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = dict(self.chunks[int(idx)])
            chunk["rrf_score"] = round(float(rrf_scores[int(idx)]), 4)
            chunk["bm25_score"] = round(float(bm25_scores[int(idx)]), 3)
            chunk["vector_score"] = round(float(vec_scores[int(idx)]), 3)
            results.append(chunk)
        return results


def get_sample_audit_chunks() -> list[dict[str, Any]]:
    """Illustrative demo dataset (clearly labeled) so the live app works before custom PDF uploads."""
    return [
        {
            "source": "DEMO_ApexBank_FY25_Summary.pdf",
            "page": 14,
            "content_type": "table",
            "text": (
                "| Metric (INR Crores) | FY2024 | FY2025 |\n"
                "| --- | --- | --- |\n"
                "| Total Revenue | 42800 | 49120 |\n"
                "| Net Interest Income | 19450 | 22310 |\n"
                "| Net Profit (PAT) | 8640 | 10290 |\n"
                "| Total Debt / Borrowings | 68500 | 74200 |\n"
                "| Shareholders Equity | 44100 | 51800 |\n"
                "| Tier-1 Capital | 41200 | 48500 |\n"
                "| Risk-Weighted Assets (RWA) | 285000 | 312000 |"
            ),
        },
        {
            "source": "DEMO_ApexBank_FY25_Summary.pdf",
            "page": 29,
            "content_type": "table",
            "text": (
                "| Liquidity & Asset Quality | FY2024 | FY2025 |\n"
                "| --- | --- | --- |\n"
                "| Current Assets | 92400 | 106800 |\n"
                "| Current Liabilities | 69200 | 76300 |\n"
                "| Gross NPA (%) | 1.92 | 1.74 |\n"
                "| Net NPA (%) | 0.54 | 0.46 |\n"
                "| Provision Coverage Ratio (%) | 71.9 | 73.6 |"
            ),
        },
        {
            "source": "DEMO_SterlingFin_FY25_Summary.pdf",
            "page": 11,
            "content_type": "table",
            "text": (
                "| Metric (INR Crores) | FY2024 | FY2025 |\n"
                "| --- | --- | --- |\n"
                "| Total Revenue | 28900 | 31450 |\n"
                "| Net Profit (PAT) | 4120 | 4380 |\n"
                "| Total Debt / Borrowings | 63200 | 71900 |\n"
                "| Shareholders Equity | 29400 | 31800 |\n"
                "| Current Assets | 44200 | 46100 |\n"
                "| Current Liabilities | 39800 | 42500 |\n"
                "| Tier-1 Capital | 25800 | 27200 |\n"
                "| Risk-Weighted Assets (RWA) | 228000 | 246000 |"
            ),
        },
        {
            "source": "DEMO_Regulatory_Capital_Circular.pdf",
            "page": 6,
            "content_type": "text",
            "text": (
                "Illustrative Regulatory Benchmark Clause 4.2 (Prudential Capital & Leverage): "
                "Banking and financial entities operating under this framework should maintain a "
                "minimum Tier-1 Capital Adequacy Ratio (Tier-1 Capital / RWA) of at least 11.50%. "
                "Entities falling below 11.50% must submit a board-approved capital restoration plan "
                "within 45 days. Recommended Debt-to-Equity ceiling for audit comfort is 2.00x; "
                "exceeding 2.00x triggers enhanced supervisory leverage review."
            ),
        },
        {
            "source": "DEMO_Regulatory_Capital_Circular.pdf",
            "page": 9,
            "content_type": "text",
            "text": (
                "Illustrative Regulatory Benchmark Clause 7.1 (Liquidity & Asset Quality): "
                "Institutions are expected to sustain a Current Ratio of at least 1.25x and keep "
                "Gross NPA below 3.00%. Any YoY deterioration of more than 50 bps in Gross NPA or "
                "a Net Profit Margin drop below 12.00% requires mandatory audit committee disclosure "
                "in the quarterly compliance filing."
            ),
        },
    ]
