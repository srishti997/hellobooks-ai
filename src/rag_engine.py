"""
rag_engine.py
Orchestrates the full RAG pipeline:
  User Question → Retrieve relevant chunks → Build prompt → LLM → Answer
Uses Anthropic's Claude API as the LLM.
"""

import os
import anthropic
from vector_store import VectorStore
from knowledge_base import Document

# Number of chunks to retrieve
TOP_K = 3

# Claude model to use
CLAUDE_MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are Hellobooks AI, an expert accounting and bookkeeping assistant.
You help small business owners, accountants, and finance teams understand accounting concepts clearly.

Guidelines:
- Answer questions using ONLY the provided context from the knowledge base.
- Be accurate, concise, and professional.
- Use examples and formulas where helpful.
- If the answer is not in the context, say: "I don't have enough information in my knowledge base to answer that. Please consult a certified accountant."
- Format numbers and formulas clearly using plain text formatting.
- Always be helpful and encouraging for people learning accounting.
"""


class RAGEngine:
    """
    Full Retrieval-Augmented Generation pipeline.
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Please set it before running the application."
            )
        self.client = anthropic.Anthropic(api_key=api_key)

    def answer(self, question: str, top_k: int = TOP_K) -> dict:
        """
        Full RAG pipeline for a single question.

        Returns:
            {
                "question": str,
                "answer": str,
                "sources": list[str],
                "retrieved_chunks": list[dict],
            }
        """
        # Step 1: Retrieve relevant chunks
        results = self.vector_store.search(question, top_k=top_k)

        if not results:
            return {
                "question": question,
                "answer": "I couldn't find relevant information in my knowledge base.",
                "sources": [],
                "retrieved_chunks": [],
            }

        # Step 2: Build context string
        context_parts = []
        sources = []
        retrieved_chunks = []

        for doc, score in results:
            context_parts.append(
                f"[Source: {doc.title}]\n{doc.content}"
            )
            sources.append(doc.source)
            retrieved_chunks.append({
                "title": doc.title,
                "source": doc.source,
                "score": round(score, 4),
                "preview": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
            })

        context = "\n\n---\n\n".join(context_parts)

        # Step 3: Build the prompt
        user_message = f"""Use the following accounting knowledge base context to answer the question.

CONTEXT:
{context}

QUESTION: {question}

Please provide a clear, accurate, and helpful answer based on the context above."""

        # Step 4: Call Claude
        response = self.client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": user_message}
            ],
        )

        answer_text = response.content[0].text

        return {
            "question": question,
            "answer": answer_text,
            "sources": list(set(sources)),
            "retrieved_chunks": retrieved_chunks,
        }
