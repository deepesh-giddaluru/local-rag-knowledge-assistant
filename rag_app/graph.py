
"""LangGraph orchestration for the Local RAG application."""

import os
from typing import TypedDict, List, Any, Dict, Tuple
from inspect import signature

import streamlit as st

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, END

from rag_app.config import (
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    TOP_K,
)

from rag_app.vector_store import retrieve_with_scores


# ============================================================
# 1. CONFIGURATION - LOCAL OLLAMA / CLOUD GEMINI
# ============================================================

MAX_GENERATION_ATTEMPTS = 2


def get_app_setting(name, default=None):
    """Read settings from environment variables or Streamlit secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


APP_MODE = get_app_setting("APP_MODE", "local").lower()


def get_llm():
    """Choose the language model based on application mode."""

    if APP_MODE == "cloud":
        api_key = get_app_setting("GOOGLE_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is missing from Streamlit secrets."
            )

        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0,
        )

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )


llm = get_llm()


# ============================================================
# 2. LANGGRAPH STATE
# ============================================================

class RAGState(TypedDict, total=False):
    question: str
    retrieved_documents: List[Document]
    retrieval_scores: List[float]
    is_relevant: bool
    answer: str
    sources: List[Dict[str, Any]]
    is_grounded: bool
    generation_attempts: int


# ============================================================
# 3. PROMPT TEMPLATES
# ============================================================

GRADE_PROMPT = ChatPromptTemplate.from_template(
    """
You are an evidence relevance evaluator for a knowledge assistant.

User Question:
{question}

Retrieved Document Chunk:
{context}

Determine whether this chunk contains useful evidence
for answering the user's question.

Evaluation rules:

1. Mark YES if the chunk contains a fact, instruction,
   policy statement, number, condition, or explanation
   that helps answer the question.

2. Recognize equivalent wording and related concepts.
   Exact keyword matching is NOT required.

3. A chunk can be relevant even if it answers only
   one part of a multi-part question.

4. For IT and security questions:
   - Protecting company information includes safe storage,
     authorized sharing, access permissions, and preventing
     unauthorized disclosure.
   - Reporting suspicious emails includes identifying,
     reporting, and handling suspected phishing messages.

5. For broad leave questions, annual leave and sick leave
   entitlement information may both be relevant.

6. Do not mark a chunk relevant based only on its title,
   document name, or general subject.

7. Do not assume that a policy exists just because the
   document discusses a related subject.
   For example, annual leave information does not establish
   a maternity leave policy.

8. Mark NO if the chunk contains no useful evidence
   for the question.

Respond with exactly one word:
YES or NO.
"""
)


GENERATION_PROMPT = ChatPromptTemplate.from_template(
    """
You are a precise company policy assistant.

Answer the user's question using ONLY the retrieved document context.

Question:
{question}

Document Context:
{context}

Instructions:

1. First identify the exact policy topic requested in the question.
2. Locate the matching section in the document context.
3. Use evidence ONLY from that matching section.
4. Do not select another section just because it contains similar words.
5. Extract the exact numbers, conditions and policy statements.
6. Never mix annual leave rules with sick leave rules.
7. If the question asks about annual leave, use section 2: Annual leave.
8. If the question asks about sick leave, use section 4: Sick leave.
9. Do not invent or assume information.
10. Keep the answer concise.
11. Do not explain your reasoning or describe the steps you followed to identify the section.
12. Do not add statements about unrelated sections.
13. Return only the final answer in natural language.

14. Before answering, verify that the retrieved context
    explicitly contains information about the exact topic
    requested by the user.

15. Do not treat general document relevance as evidence
    that the requested policy exists.

16. If the user asks about maternity leave but the context
    does not contain a maternity leave policy, do not
    provide annual leave or sick leave information.

17. If the requested policy or information is absent,
    respond exactly:
    "The available documents do not contain sufficient
    information to answer this question."

18. Never substitute a related policy for a missing policy.

Important:
The retrieved context may contain multiple policy sections.
Always prioritize the section that directly matches the user's question.

Provide the answer directly:
"""
)


VALIDATION_PROMPT = ChatPromptTemplate.from_template(
    """
You are an evidence validation evaluator.

Question:
{question}

Retrieved Evidence:
{context}

Generated Answer:
{answer}

Check the following:

1. Does the answer address the user's question?
2. Is every factual statement supported by the retrieved evidence?
3. Are the important facts directly related to the question
   stated correctly?
4. Does the answer avoid inventing or assuming information?

Important:
- Do not reject an answer because it omits unrelated information.
- Do not require the answer to summarize the entire document.
- Accept a concise answer if it correctly answers the question
  and all its factual claims are supported.
- Reject unsupported claims or assumptions.
- The answer must address the exact topic asked in the question.
- An answer about annual leave cannot answer a question about
  maternity leave.
- An answer about sick leave cannot answer a question about
  annual leave.
- If the requested information is absent, accept an appropriate
  insufficient-evidence response.
- Reject answers that substitute a different policy or topic.

Respond with exactly one word:
YES or NO.
"""
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_document_content(documents: List[Document]) -> str:
    """Combine retrieved document chunks into context."""

    if not documents:
        return ""

    return "\n\n".join(
        doc.page_content
        for doc in documents
        if doc.page_content
    )


def get_llm_decision(prompt: ChatPromptTemplate, **kwargs) -> bool:
    """Get a YES/NO decision from the selected LLM."""

    formatted_prompt = prompt.format(**kwargs)
    response = llm.invoke(formatted_prompt)

    decision = str(response.content).strip().upper()

    print("\n========== LLM DECISION DEBUG ==========")
    print("RAW RESPONSE:", repr(response.content))
    print("NORMALIZED DECISION:", repr(decision))
    print("========================================\n")

    return (
        decision == "YES"
        or decision.startswith("YES\n")
        or decision.startswith("YES.")
    )


def normalize_retrieval(
    result: Any,
) -> Tuple[List[Document], List[float]]:
    """Normalize common retrieval result formats."""

    documents = []
    scores = []

    if result is None:
        return documents, scores

    if isinstance(result, tuple) and len(result) == 2:

        docs_part, scores_part = result

        if isinstance(docs_part, list):
            if all(isinstance(doc, Document) for doc in docs_part):
                documents = docs_part

                if isinstance(scores_part, (list, tuple)):
                    scores = [
                        float(score) if score is not None else 0.0
                        for score in scores_part
                    ]

                return documents, scores

    if isinstance(result, list):

        for item in result:

            if isinstance(item, Document):
                documents.append(item)

            elif isinstance(item, tuple) and len(item) >= 2:

                doc, score = item[0], item[1]

                if isinstance(doc, Document):
                    documents.append(doc)
                    scores.append(
                        float(score) if score is not None else 0.0
                    )

            elif isinstance(item, dict):

                doc = item.get("document") or item.get("doc")

                if isinstance(doc, Document):
                    documents.append(doc)

                    score = item.get("score", 0.0)
                    scores.append(float(score or 0.0))

    return documents, scores


def retrieve_documents(question: str):
    """Call the existing retrieval function."""

    parameters = signature(retrieve_with_scores).parameters

    kwargs = {}

    if "top_k" in parameters:
        kwargs["top_k"] = TOP_K

    elif "k" in parameters:
        kwargs["k"] = TOP_K

    elif "limit" in parameters:
        kwargs["limit"] = TOP_K

    result = retrieve_with_scores(question, **kwargs)

    return normalize_retrieval(result)


def collect_sources(documents, scores=None):

    sources = []
    seen = set()

    scores = scores or []

    for index, doc in enumerate(documents):

        metadata = doc.metadata or {}

        source = (
            metadata.get("source")
            or metadata.get("file_path")
            or metadata.get("filename")
            or "Unknown source"
        )

        page = metadata.get("page")
        excerpt = doc.page_content[:300]

        distance = (
            scores[index]
            if index < len(scores)
            else None
        )

        source_info = {
            "source": str(source),
            "page": page,
            "excerpt": excerpt,
            "distance": distance,
        }

        key = (source_info["source"], page)

        if key not in seen:
            sources.append(source_info)
            seen.add(key)

    return sources


# ============================================================
# 5. RETRIEVAL NODE
# ============================================================

def retrieve_node(state: RAGState):

    question = state["question"]

    documents, scores = retrieve_documents(question)

    print("\n[LANGGRAPH] Retrieval completed.")
    print(f"[LANGGRAPH] Retrieved documents: {len(documents)}")
    print("\n========== RETRIEVED CHUNKS DEBUG ==========")

    for i, doc in enumerate(documents, start=1):
        print(f"\nCHUNK {i}")
        print("SOURCE:", doc.metadata.get("source"))
        print("PAGE:", doc.metadata.get("page"))
        print("CONTENT:")
        print(doc.page_content)

    print("============================================\n")

    return {
        "retrieved_documents": documents,
        "retrieval_scores": scores,
        "sources": collect_sources(documents),
    }


# ============================================================
# 6. DOCUMENT RELEVANCE GRADING NODE
# ============================================================

def grade_documents_node(state: RAGState):

    question = state["question"]
    documents = state.get("retrieved_documents", [])
    scores = state.get("retrieval_scores", [])

    if not documents:
        return {
            "is_relevant": False,
            "retrieved_documents": [],
            "retrieval_scores": [],
            "sources": [],
        }

    relevant_documents = []
    relevant_scores = []

    print("\n[LANGGRAPH] Starting individual document grading.")

    for index, doc in enumerate(documents):

        context = doc.page_content

        is_document_relevant = get_llm_decision(
            GRADE_PROMPT,
            question=question,
            context=context,
        )

        print(
            f"[LANGGRAPH] Document {index + 1}: "
            f"{is_document_relevant}"
        )

        if is_document_relevant:

            relevant_documents.append(doc)

            if index < len(scores):
                relevant_scores.append(scores[index])

    is_relevant = len(relevant_documents) > 0

    print(
        f"[LANGGRAPH] Relevant documents: "
        f"{len(relevant_documents)} / {len(documents)}"
    )

    return {
        "is_relevant": is_relevant,
        "retrieved_documents": relevant_documents,
        "retrieval_scores": relevant_scores,
        "sources": collect_sources(
            relevant_documents,
            relevant_scores,
        ),
    }


# ============================================================
# 7. GENERATION NODE
# ============================================================

def generate_node(state: RAGState):

    question = state["question"]
    documents = state.get("retrieved_documents", [])

    context = get_document_content(documents)

    print("\n========== DEBUG: CONTEXT SENT TO LLM ==========")
    print(context)
    print("================================================\n")

    if not context.strip():
        return {
            "answer": "No relevant document context was retrieved.",
            "generation_attempts": (
                state.get("generation_attempts", 0) + 1
            ),
        }

    prompt = GENERATION_PROMPT.format(
        question=question,
        context=context,
    )

    response = llm.invoke(prompt)

    print("\n========== GENERATED ANSWER ==========")
    print(response.content)
    print("=======================================\n")

    answer = str(response.content).strip()

    attempts = state.get("generation_attempts", 0) + 1

    print(f"[LANGGRAPH] Answer generated. Attempt: {attempts}")

    return {
        "answer": answer,
        "generation_attempts": attempts,
    }


# ============================================================
# 8. ANSWER VALIDATION NODE
# ============================================================

def validate_answer_node(state: RAGState):

    question = state["question"]
    answer = state.get("answer", "")
    documents = state.get("retrieved_documents", [])

    context = get_document_content(documents)

    if not answer.strip() or not context.strip():
        return {
            "is_grounded": False
        }

    is_grounded = get_llm_decision(
        VALIDATION_PROMPT,
        question=question,
        context=context,
        answer=answer,
    )

    print("\n========== VALIDATION DEBUG ==========")
    print("Generated answer:", state.get("answer"))
    print("Validation result:", is_grounded)
    print("======================================\n")

    print(f"[LANGGRAPH] Answer grounded: {is_grounded}")

    return {
        "is_grounded": is_grounded
    }


# ============================================================
# 9. FALLBACK NODE
# ============================================================

def fallback_node(state: RAGState):

    print("[LANGGRAPH] Executing fallback node.")

    attempts = state.get("generation_attempts", 0)

    if not state.get("is_relevant", False):

        message = (
            "The available documents do not contain sufficient "
            "information to answer this question."
        )

    elif attempts >= MAX_GENERATION_ATTEMPTS:

        message = (
            "I couldn't generate an answer that passed the "
            "evidence validation checks. Please try rephrasing "
            "your question or providing additional documents."
        )

    else:

        message = (
            "I couldn't generate a reliable answer from "
            "the available document context."
        )

    return {
        "answer": message,
        "is_grounded": False,
    }


# ============================================================
# 10. CONDITIONAL ROUTING
# ============================================================

def route_after_grading(state: RAGState):

    if state.get("is_relevant", False):
        return "generate"

    return "fallback"


def route_after_validation(state: RAGState):

    if state.get("is_grounded", False):
        return "end"

    attempts = state.get("generation_attempts", 0)

    if attempts < MAX_GENERATION_ATTEMPTS:
        return "retry"

    return "fallback"


# ============================================================
# 11. BUILD LANGGRAPH WORKFLOW
# ============================================================

def build_rag_graph():

    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve", retrieve_node)

    workflow.add_node(
        "grade_documents",
        grade_documents_node,
    )

    workflow.add_node("generate", generate_node)

    workflow.add_node(
        "validate_answer",
        validate_answer_node,
    )

    workflow.add_node("fallback", fallback_node)

    workflow.set_entry_point("retrieve")

    workflow.add_edge(
        "retrieve",
        "grade_documents",
    )

    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )

    workflow.add_edge(
        "generate",
        "validate_answer",
    )

    workflow.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {
            "end": END,
            "retry": "generate",
            "fallback": "fallback",
        },
    )

    workflow.add_edge(
        "fallback",
        END,
    )

    return workflow.compile()


# ============================================================
# 12. COMPILE GRAPH
# ============================================================

rag_graph = build_rag_graph()


# ============================================================
# 13. PUBLIC QUESTION-ANSWERING FUNCTION
# ============================================================

def ask_question(question: str) -> Dict[str, Any]:
    """Execute the complete LangGraph RAG pipeline."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    initial_state: RAGState = {
        "question": question.strip(),
        "retrieved_documents": [],
        "retrieval_scores": [],
        "is_relevant": False,
        "answer": "",
        "sources": [],
        "is_grounded": False,
        "generation_attempts": 0,
    }

    result = rag_graph.invoke(initial_state)

    return {
        "question": result.get("question", ""),
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "retrieval_scores": result.get("retrieval_scores", []),
        "is_relevant": result.get("is_relevant", False),
        "is_grounded": result.get("is_grounded", False),
        "generation_attempts": result.get(
            "generation_attempts", 0
        ),
    }
