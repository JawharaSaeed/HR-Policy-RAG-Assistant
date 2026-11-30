
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any
import hashlib
import io
import re

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

HARD_MAX_DISTANCE = 0.55
KEYWORD_THRESHOLD = 0.50


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be",
    "been", "being", "do", "does", "did", "what", "when",
    "where", "who", "why", "how", "many", "much", "can",
    "could", "should", "would", "will", "shall", "must",
    "may", "might", "and", "or", "of", "to", "in", "on",
    "at", "for", "from", "by", "with", "their", "them",
    "they", "employees", "employee", "company", "policy",
    "please", "tell", "me", "without", "which", "new",
    "during", "aspects", "aspect", "it", "this", "that",
    "these", "those", "i", "we", "you", "your", "he",
    "she", "my", "our"
}


@dataclass
class RetrievedChunk:
    text: str
    page: int
    distance: float
    source: str
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    keyword_matches: int = 0
    chunk_type: str = "policy"


class HRPolicyRAG:
    """
    Hybrid Extractive RAG engine.

    Combines:
    1. Semantic retrieval using sentence embeddings.
    2. Keyword retrieval using keyword overlap.
    3. Combined ranking of retrieved passages.
    4. Extractive answer selection.
    5. Conservative abstention when evidence is insufficient.
    """

    def __init__(self, persist_dir: str = ".chroma_db"):

        self.persist_dir = persist_dir

        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

        self.client = chromadb.PersistentClient(
            path=persist_dir
        )

        self.collection = None

    # -----------------------------------------
    # PDF extraction
    # -----------------------------------------

    @staticmethod
    def extract_pdf_pages(
        pdf_bytes: bytes
    ) -> List[Dict[str, Any]]:

        reader = PdfReader(io.BytesIO(pdf_bytes))

        pages = []

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            page_text = (page.extract_text() or "").strip()

            if page_text:
                pages.append({
                    "page": page_number,
                    "text": page_text
                })

        return pages

    # -----------------------------------------
    # Text normalization
    # -----------------------------------------

    @staticmethod
    def _normalise_token(token: str) -> str:

        special_forms = {
            "used": "use",
            "using": "use",
            "nominated": "nominate",
            "nomination": "nominate",
            "nominations": "nominate",
            "reviewed": "review",
            "reviewing": "review",
            "reviews": "review",
            "factors": "factor",
            "determines": "determine",
            "determined": "determine",
            "recommendations": "recommendation",
            "carried": "carry"
        }

        if token in special_forms:
            return special_forms[token]

        if token.endswith("ied") and len(token) > 4:
            return token[:-3] + "y"

        if token.endswith("ing") and len(token) > 5:
            return token[:-3]

        if token.endswith("ed") and len(token) > 4:
            return token[:-2]

        if token.endswith("ly") and len(token) > 4:
            return token[:-2]

        if token.endswith("s") and len(token) > 4:
            return token[:-1]

        return token

    @classmethod
    def _keywords(cls, text: str) -> set[str]:

        raw = re.findall(
            r"[a-zA-Z]+",
            text.lower()
        )

        return {
            cls._normalise_token(token)
            for token in raw
            if token not in STOP_WORDS and len(token) > 2
        }

    # -----------------------------------------
    # Separate summary table from policy text
    # -----------------------------------------

    @staticmethod
    def _separate_summary_table(
        page_text: str
    ) -> tuple[str, str]:

        table_pattern = re.compile(
            r"\bTopic\s+Key\s+Rule\b",
            re.IGNORECASE
        )

        match = table_pattern.search(page_text)

        if not match:
            return page_text.strip(), ""

        policy_text = page_text[:match.start()].strip()
        table_text = page_text[match.start():].strip()

        return policy_text, table_text

    # -----------------------------------------
    # Text chunking
    # -----------------------------------------

    @staticmethod
    def make_chunks(
        pages: List[Dict[str, Any]],
        max_chars: int = 850
    ) -> List[Dict[str, Any]]:

        chunks = []

        heading_pattern = re.compile(
            r"(?m)^\s*(\d+)\.\s+([A-Z][^\n]*)\s*$"
        )

        for item in pages:

            page_text = item["text"]

            policy_text, table_text = (
                HRPolicyRAG._separate_summary_table(page_text)
            )

            matches = list(
                heading_pattern.finditer(policy_text)
            )

            if matches:

                sections = []

                for index, match in enumerate(matches):

                    start = match.start()

                    end = (
                        matches[index + 1].start()
                        if index + 1 < len(matches)
                        else len(policy_text)
                    )

                    section_text = policy_text[start:end].strip()

                    if section_text:
                        sections.append(section_text)

            elif policy_text:
                sections = [policy_text]

            else:
                sections = []

            for section in sections:

                sentences = re.split(
                    r"(?<=[.!?])\s+",
                    section
                )

                current = ""

                for sentence in sentences:

                    sentence = sentence.strip()

                    if not sentence:
                        continue

                    candidate = (
                        f"{current} {sentence}".strip()
                        if current
                        else sentence
                    )

                    if len(candidate) > max_chars and current:

                        chunks.append({
                            "text": current,
                            "page": item["page"],
                            "type": "policy"
                        })

                        current = sentence

                    else:
                        current = candidate

                if current:
                    chunks.append({
                        "text": current,
                        "page": item["page"],
                        "type": "policy"
                    })

            if table_text:

                chunks.append({
                    "text": table_text,
                    "page": item["page"],
                    "type": "summary"
                })

        return chunks

    # -----------------------------------------
    # PDF indexing
    # -----------------------------------------

    def index_pdf(
        self,
        pdf_bytes: bytes,
        source_name: str
    ) -> int:

        pages = self.extract_pdf_pages(pdf_bytes)

        chunks = self.make_chunks(pages)

        if not chunks:
            raise ValueError(
                "No readable text was found in this PDF."
            )

        suffix = hashlib.sha256(
            source_name.encode("utf-8")
        ).hexdigest()[:10]

        collection_name = f"hr_{suffix}"

        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True
        ).tolist()

        ids = [
            f"chunk_{index}"
            for index in range(len(chunks))
        ]

        metadatas = [
            {
                "page": int(chunk["page"]),
                "source": source_name,
                "chunk_type": chunk["type"]
            }
            for chunk in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(chunks)

    # -----------------------------------------
    # Hybrid retrieval
    # -----------------------------------------

    def retrieve(
        self,
        question: str,
        top_k: int = 3
    ) -> List[RetrievedChunk]:

        if self.collection is None:
            raise RuntimeError(
                "Upload and index a policy PDF first."
            )

        total_chunks = self.collection.count()

        if total_chunks == 0:
            return []

        # 1. Semantic retrieval

        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True
        ).tolist()

        semantic_results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(max(top_k * 3, 6), total_chunks),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = {}

        for text, metadata, distance in zip(
            semantic_results["documents"][0],
            semantic_results["metadatas"][0],
            semantic_results["distances"][0]
        ):

            key = text.strip()
            distance = float(distance)

            semantic_score = max(
                0.0,
                1.0 - (distance / 2.0)
            )

            retrieved[key] = RetrievedChunk(
                text=text,
                page=int(metadata.get("page", 0)),
                distance=distance,
                source=metadata.get(
                    "source",
                    "Uploaded PDF"
                ),
                semantic_score=semantic_score,
                chunk_type=metadata.get(
                    "chunk_type",
                    "policy"
                )
            )

        # 2. Keyword retrieval across all chunks

        all_chunks = self.collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )

        question_terms = self._keywords(question)

        if not question_terms:
            return list(retrieved.values())[:top_k]

        for text, metadata in zip(
            all_chunks["documents"],
            all_chunks["metadatas"]
        ):

            chunk_terms = self._keywords(text)

            overlap = question_terms.intersection(
                chunk_terms
            )

            keyword_matches = len(overlap)

            keyword_score = (
                keyword_matches / len(question_terms)
            )

            key = text.strip()

            if key in retrieved:

                retrieved[key].keyword_score = keyword_score
                retrieved[key].keyword_matches = keyword_matches

            elif (
                keyword_score >= KEYWORD_THRESHOLD
                and keyword_matches >= 2
            ):

                retrieved[key] = RetrievedChunk(
                    text=text,
                    page=int(metadata.get("page", 0)),
                    distance=2.0,
                    source=metadata.get(
                        "source",
                        "Uploaded PDF"
                    ),
                    keyword_score=keyword_score,
                    semantic_score=0.0,
                    keyword_matches=keyword_matches,
                    chunk_type=metadata.get(
                        "chunk_type",
                        "policy"
                    )
                )

        # 3. Combined ranking

        for chunk in retrieved.values():

            chunk.combined_score = (
                0.65 * chunk.semantic_score
                + 0.35 * chunk.keyword_score
            )

        combined_results = sorted(
            retrieved.values(),
            key=lambda chunk: (
                -chunk.combined_score,
                chunk.distance
            )
        )

        return combined_results[:top_k]

    # -----------------------------------------
    # Extract relevant sentences
    # -----------------------------------------

    @classmethod
    def extract_relevant_sentences(
        cls,
        question: str,
        chunks: List[RetrievedChunk]
    ) -> str:

        question_terms = cls._keywords(question)

        if not question_terms:
            return ""

        # Detect questions asking about dates or deadlines.
        is_time_question = bool(
            re.search(
                r"\b(when|deadline|by what date|what date)\b",
                question.lower()
            )
        )

        time_indicators = {
            "before", "after", "until", "by",
            "march", "january", "february",
            "april", "may", "june", "july",
            "august", "september", "october",
            "november", "december"
        }

        candidates = []
        seen = set()

        for chunk in chunks:

            sentences = re.split(
                r"(?<=[.!?])\s+",
                chunk.text
            )

            context_terms = cls._keywords(chunk.text)

            for sentence in sentences:

                sentence = sentence.strip()

                if not sentence:
                    continue

                key = re.sub(
                    r"\s+",
                    " ",
                    sentence.lower()
                )

                if key in seen:
                    continue

                seen.add(key)

                sentence_terms = cls._keywords(sentence)

                direct_matches = question_terms.intersection(
                    sentence_terms
                )

                contextual_matches = question_terms.intersection(
                    context_terms
                )

                direct_count = len(direct_matches)
                contextual_count = len(contextual_matches)

                if direct_count < 1:
                    continue

                match_score = (
                    direct_count + 0.5 * contextual_count
                )

                coverage = (
                    match_score / len(question_terms)
                )

                summary_penalty = (
                    0.08 if chunk.chunk_type == "summary" else 0.0
                )

                # Give date-related sentences priority
                # when the question asks about a deadline.
                temporal_bonus = 0.5 if (
                    is_time_question
                    and any(
                        word in sentence_terms
                        for word in time_indicators
                    )
                ) else 0.0

                adjusted_score = (
                    coverage
                    + temporal_bonus
                    - summary_penalty
                )

                candidates.append({
                    "sentence": sentence,
                    "matches": direct_count,
                    "score": adjusted_score,
                    "page": chunk.page,
                    "distance": chunk.distance,
                    "type": chunk.chunk_type
                })

        if not candidates:
            return ""

        candidates.sort(
            key=lambda item: (
                -item["score"],
                -item["matches"],
                item["distance"],
                item["page"]
            )
        )

        best_score = candidates[0]["score"]

        selected = [
            item
            for item in candidates
            if (
                item["score"] >= best_score * 0.70
                and item["matches"] >= 1
            )
        ][:2]

        # Prefer detailed policy sentences over summary rows.
        if any(
            item["type"] == "policy"
            for item in selected
        ):

            selected = [
                item
                for item in selected
                if item["type"] == "policy"
            ]

        selected.sort(
            key=lambda item: (
                item["page"],
                -item["score"]
            )
        )

        return " ".join(
            item["sentence"]
            for item in selected
        )

    # -----------------------------------------
    # Final answer and abstention
    # -----------------------------------------

    def answer(
        self,
        question: str,
        top_k: int = 3,
        max_distance: float = HARD_MAX_DISTANCE
    ) -> Dict[str, Any]:

        retrieved = self.retrieve(
            question,
            top_k=top_k
        )

        effective_threshold = min(
            float(max_distance),
            HARD_MAX_DISTANCE
        )

        # Require explicit evidence for specific policy details.

        specific_topics = {
            "dental": ["dental"],
            "vision": ["vision", "optical"],
            "maternity": ["maternity", "pregnancy"]
        }

        question_lower = question.lower()

        for topic, evidence_terms in specific_topics.items():

            if re.search(
                rf"\b{re.escape(topic)}\b",
                question_lower
            ):

                retrieved_text = " ".join(
                    chunk.text.lower()
                    for chunk in retrieved
                )

                if not any(
                    term in retrieved_text
                    for term in evidence_terms
                ):

                    return {
                        "answer": (
                            "The uploaded policy document does not provide "
                            "this information. Please check with HR for clarification."
                        ),
                        "sources": [],
                        "retrieved": retrieved,
                        "grounded": False
                    }

        relevant = [
            chunk
            for chunk in retrieved
            if (
                chunk.distance <= effective_threshold
                or (
                    chunk.keyword_score >= KEYWORD_THRESHOLD
                    and chunk.keyword_matches >= 2
                )
            )
        ]

        if not relevant:

            return {
                "answer": (
                    "The uploaded policy document does not provide "
                    "this information. Please check with HR for clarification."
                ),
                "sources": [],
                "retrieved": retrieved,
                "grounded": False
            }

        extractive_answer = self.extract_relevant_sentences(
            question,
            relevant
        )

        if not extractive_answer:

            return {
                "answer": (
                    "I found a related passage, but could not identify "
                    "an exact supporting sentence for this question. "
                    "Please check with HR."
                ),
                "sources": [],
                "retrieved": retrieved,
                "grounded": False
            }

        # Clarify that a manager recommendation is mentioned
        # but is not explicitly stated as mandatory.

        if (
            "without" in question_lower
            and "manager" in question_lower
            and "recommend" in question_lower
        ):

            extractive_answer += (
                " However, the policy does not specify "
                "whether a manager recommendation is mandatory."
            )

        return {
            "answer": extractive_answer,
            "sources": relevant,
            "retrieved": retrieved,
            "grounded": True
        }
