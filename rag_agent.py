"""
rag_agent.py - Travel Planning RAG Agent using LangGraph

This module implements a Travel Planning RAG agent using LangGraph in a
teaching-friendly pattern:

    START
      |
    understand_question
      |
    search_index
      |
      +---> destination_specialist --------+
      |                                    |
      +---> itinerary_specialist ----------+---> pick_response_mode
      |                                    |            |
      +---> budget_specialist -------------+      (conditional)
                                                   /         \\
                                              quick        detailed
                                                |             |
                                         quick_answer   detailed_answer
                                                |             |
                                               END           END

WHAT THIS TEACHES:
1. State management with Pydantic
2. A dedicated `search_index` retrieval node
3. Parallel specialist nodes
4. Fan-in into one decision node
5. Conditional routing to different response styles

PROJECT DOMAIN:
- travel destination information
- itinerary and trip planning
- travel budgeting and tips

STUDENT: Rohan Sawant
USE CASE: Travel Planning Assistant
"""

from __future__ import annotations

import json
import operator
import os
from typing import Annotated

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, ConfigDict

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from ingestion import CHROMA_DB_DIR, EMBEDDING_MODEL


# ==========================================================================
# CONFIGURATION - students can experiment here
# ==========================================================================

# TOP_K increased to 5 so more travel content chunks are retrieved,
# giving richer context for destination and itinerary questions.
TOP_K = 5
LLM_MODEL = "gpt-4.1-mini"

# TEMPERATURE set to 0.2 to allow slightly more natural-sounding travel
# suggestions while still staying grounded in retrieved documents.
TEMPERATURE = 0.2


class TravelPlanningState(BaseModel):
    """
    Shared state that flows through the LangGraph application.

    Students can read this class top-to-bottom to understand what data each
    node produces and consumes.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_question: str = ""
    question_analysis: str = ""

    retrieved_documents: list[Document] = []
    retrieved_context: str = ""
    retrieved_sources: str = ""

    # Three travel specialist views (parallel nodes)
    destination_view: str = ""
    itinerary_view: str = ""
    budget_view: str = ""

    needs_detailed_answer: bool = False
    answer_reason: str = ""
    final_answer: str = ""

    messages: Annotated[list[str], operator.add] = []


llm = ChatOpenAI(model=LLM_MODEL, temperature=TEMPERATURE)


def build_embedding_model() -> HuggingFaceEmbeddings:
    """Create the local embedding model used to search Chroma."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_vector_store() -> Chroma:
    """Open the local Chroma vector database from disk."""
    if not os.path.exists(CHROMA_DB_DIR):
        raise FileNotFoundError(
            f"Vector database '{CHROMA_DB_DIR}/' was not found. Run ingestion.py first."
        )

    return Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=build_embedding_model(),
    )


def format_context(documents: list[Document]) -> str:
    """Combine retrieved chunks into one prompt-ready context string."""
    if not documents:
        return "No relevant context was retrieved from the travel documents."

    return "\n\n---\n\n".join(document.page_content for document in documents)


def format_sources(documents: list[Document]) -> str:
    """Format citation metadata into a readable source list."""
    if not documents:
        return "No sources retrieved."

    formatted_sources = []
    for index, document in enumerate(documents, start=1):
        source_file = document.metadata.get("source", "Unknown source")
        page_number = document.metadata.get("page", "?")
        page_label = page_number + 1 if isinstance(page_number, int) else page_number
        formatted_sources.append(f"[{index}] {source_file} (Page {page_label})")

    return "\n".join(formatted_sources)


def understand_question(state: TravelPlanningState) -> dict:
    """
    First node: interpret the user's travel question before retrieval.

    This gives students a clear example of a node that adds reasoning context
    before the search step.
    """
    response = llm.invoke(
        f"You are a helpful travel planning assistant.\n"
        f"The user asked: '{state.user_question}'.\n\n"
        f"In 2-3 short sentences, explain what the user seems to want.\n"
        f"Mention whether the question is mainly about destination information, "
        f"itinerary planning, travel safety, budgeting, packing tips, or a mix."
    )

    return {
        "question_analysis": response.content,
        "messages": [f"[understand_question] {response.content}"],
    }


def search_index(state: TravelPlanningState) -> dict:
    """
    Retrieval node: search the Chroma index for relevant travel content chunks.

    This is the key RAG retrieval step.
    """
    vector_store = load_vector_store()
    retrieved_documents = vector_store.similarity_search(state.user_question, k=TOP_K)

    retrieved_context = format_context(retrieved_documents)
    retrieved_sources = format_sources(retrieved_documents)

    print(f"[search_index] Found {len(retrieved_documents)} chunk(s)")
    return {
        "retrieved_documents": retrieved_documents,
        "retrieved_context": retrieved_context,
        "retrieved_sources": retrieved_sources,
        "messages": [f"[search_index] Retrieved {len(retrieved_documents)} chunk(s)"],
    }


def destination_specialist(state: TravelPlanningState) -> dict:
    """
    Parallel node: extract destination-specific information from retrieved context.

    Covers attractions, culture, climate, landmarks, and must-see places.
    """
    response = llm.invoke(
        f"You are a travel destination expert.\n"
        f"User question: '{state.user_question}'\n\n"
        f"Retrieved context:\n{state.retrieved_context}\n\n"
        f"Using only the retrieved context, summarize the most relevant information "
        f"about the destination: key attractions, culture, climate, local customs, "
        f"or must-see places. If the context does not contain useful destination "
        f"information, say that clearly in one short sentence."
    )

    return {
        "destination_view": response.content,
        "messages": ["[destination_specialist] Done"],
    }


def itinerary_specialist(state: TravelPlanningState) -> dict:
    """
    Parallel node: extract itinerary and logistics guidance from retrieved context.

    Covers day plans, travel routes, transport options, and trip structure.
    """
    response = llm.invoke(
        f"You are a travel itinerary planner.\n"
        f"User question: '{state.user_question}'\n\n"
        f"Retrieved context:\n{state.retrieved_context}\n\n"
        f"Using only the retrieved context, summarize the most relevant itinerary "
        f"advice: suggested day plans, travel routes, how to get around, how many "
        f"days to spend, or logistics tips. If the context does not contain useful "
        f"itinerary information, say that clearly in one short sentence."
    )

    return {
        "itinerary_view": response.content,
        "messages": ["[itinerary_specialist] Done"],
    }


def budget_specialist(state: TravelPlanningState) -> dict:
    """
    Parallel node: extract budgeting and cost information from retrieved context.

    Covers estimated costs, accommodation pricing, money-saving tips, and affordability.
    """
    response = llm.invoke(
        f"You are a travel budget advisor.\n"
        f"User question: '{state.user_question}'\n\n"
        f"Retrieved context:\n{state.retrieved_context}\n\n"
        f"Using only the retrieved context, summarize the most relevant budget "
        f"information: estimated costs, accommodation pricing, food expenses, "
        f"transport costs, or money-saving travel tips. If the context does not "
        f"contain useful budget information, say that clearly in one short sentence."
    )

    return {
        "budget_view": response.content,
        "messages": ["[budget_specialist] Done"],
    }


def pick_response_mode(state: TravelPlanningState) -> dict:
    """
    Fan-in decision node.

    It decides whether the final answer should be:
    - quick: concise travel tip or fact
    - detailed: structured travel planning response
    """
    response = llm.invoke(
        f"You are a response planner for a travel planning RAG assistant.\n\n"
        f"User question:\n{state.user_question}\n\n"
        f"Question analysis:\n{state.question_analysis}\n\n"
        f"DESTINATION VIEW:\n{state.destination_view}\n\n"
        f"ITINERARY VIEW:\n{state.itinerary_view}\n\n"
        f"BUDGET VIEW:\n{state.budget_view}\n\n"
        f"Choose whether the user needs a QUICK answer or a DETAILED answer.\n"
        f"Use DETAILED when the user asks for a travel plan, multi-day itinerary, "
        f"destination comparison, packing list, or step-by-step travel advice. "
        f"Use QUICK for straightforward travel facts or simple tips.\n\n"
        f"Reply strictly as JSON and nothing else:\n"
        f'{{"needs_detailed_answer": true, "reason": "one sentence"}}'
    )

    try:
        result = json.loads(response.content)
        needs_detailed_answer = bool(result["needs_detailed_answer"])
        answer_reason = str(result["reason"])
    except (json.JSONDecodeError, KeyError, TypeError):
        needs_detailed_answer = False
        answer_reason = "Could not parse planner output, defaulting to a quick answer."

    return {
        "needs_detailed_answer": needs_detailed_answer,
        "answer_reason": answer_reason,
        "messages": [f"[pick_response_mode] detailed={needs_detailed_answer}"],
    }


def quick_answer(state: TravelPlanningState) -> dict:
    """Create a short answer for straightforward travel questions."""
    response = llm.invoke(
        f"You are a helpful travel planning assistant.\n"
        f"Answer the user's travel question using only the information below.\n\n"
        f"User question:\n{state.user_question}\n\n"
        f"DESTINATION VIEW:\n{state.destination_view}\n\n"
        f"ITINERARY VIEW:\n{state.itinerary_view}\n\n"
        f"BUDGET VIEW:\n{state.budget_view}\n\n"
        f"SOURCES:\n{state.retrieved_sources}\n\n"
        f"Write a concise, traveller-friendly answer in a short paragraph or a few "
        f"bullets. If the context is insufficient, say so clearly. End with:\n"
        f"Sources:\n"
    )

    return {
        "final_answer": response.content,
        "messages": ["[quick_answer] Generated quick answer"],
    }


def detailed_answer(state: TravelPlanningState) -> dict:
    """Create a more structured travel planning response for deeper questions."""
    response = llm.invoke(
        f"You are a knowledgeable and supportive travel planning assistant.\n"
        f"Answer the user's question using only the information below.\n\n"
        f"User question:\n{state.user_question}\n\n"
        f"Question analysis:\n{state.question_analysis}\n\n"
        f"DESTINATION VIEW:\n{state.destination_view}\n\n"
        f"ITINERARY VIEW:\n{state.itinerary_view}\n\n"
        f"BUDGET VIEW:\n{state.budget_view}\n\n"
        f"SOURCES:\n{state.retrieved_sources}\n\n"
        f"Write a structured, traveller-friendly answer with these sections:\n"
        f"1. Main Answer\n"
        f"2. Practical Travel Tips\n"
        f"3. Limits or Missing Information\n"
        f"4. Sources\n\n"
        f"If the context is insufficient, say that clearly instead of inventing details."
    )

    return {
        "final_answer": response.content,
        "messages": ["[detailed_answer] Generated detailed answer"],
    }


def route_after_decision(state: TravelPlanningState) -> str:
    """Conditional router after the planner node."""
    if state.needs_detailed_answer:
        return "detailed"
    return "quick"


def build_travel_agent():
    """
    Build and compile the LangGraph Travel Planning application.

    Graph structure:
        START -> understand_question -> search_index
              -> destination_specialist
              -> itinerary_specialist
              -> budget_specialist
              -> pick_response_mode
              -> quick_answer OR detailed_answer
              -> END
    """
    graph = StateGraph(TravelPlanningState)

    graph.add_node("understand_question", understand_question)
    graph.add_node("search_index", search_index)
    graph.add_node("destination_specialist", destination_specialist)
    graph.add_node("itinerary_specialist", itinerary_specialist)
    graph.add_node("budget_specialist", budget_specialist)
    graph.add_node("pick_response_mode", pick_response_mode)
    graph.add_node("quick_answer", quick_answer)
    graph.add_node("detailed_answer", detailed_answer)

    graph.add_edge(START, "understand_question")
    graph.add_edge("understand_question", "search_index")

    graph.add_edge("search_index", "destination_specialist")
    graph.add_edge("search_index", "itinerary_specialist")
    graph.add_edge("search_index", "budget_specialist")

    graph.add_edge("destination_specialist", "pick_response_mode")
    graph.add_edge("itinerary_specialist", "pick_response_mode")
    graph.add_edge("budget_specialist", "pick_response_mode")

    graph.add_conditional_edges(
        "pick_response_mode",
        route_after_decision,
        {
            "quick": "quick_answer",
            "detailed": "detailed_answer",
        },
    )

    graph.add_edge("quick_answer", END)
    graph.add_edge("detailed_answer", END)

    return graph.compile()


def query_rag(question: str) -> str:
    """Run one user question through the Travel Planning LangGraph agent."""
    app = build_travel_agent()
    result = app.invoke(
        {
            "user_question": question,
            "messages": [],
        }
    )
    return result["final_answer"]


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    answer = query_rag("What are the best places to visit and how much budget should I plan for a week-long trip?")
    print()
    print(answer)
