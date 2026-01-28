"""
app.py — Chainlit chat application for RAG.

Run with:
    chainlit run app.py -w
"""

import chainlit as cl
from rag_engine import load_index, configure_settings
from config import LLM_PROVIDER, EMBEDDING_PROVIDER


@cl.on_chat_start
async def on_chat_start():
    """Initialize the RAG chat engine when a new session begins."""
    await cl.Message(content="Loading knowledge base... Please wait.").send()

    try:
        configure_settings()
        index = load_index()
    except Exception as e:
        await cl.Message(
            content=f"Failed to load the knowledge base.\n\n{e}"
        ).send()
        return

    chat_engine = index.as_chat_engine(chat_mode="context", similarity_top_k=3)
    cl.user_session.set("chat_engine", chat_engine)

    await cl.Message(
        content=f"Ready! Ask me anything about your documents.\n"
                f"Running on {LLM_PROVIDER} LLM with {EMBEDDING_PROVIDER} embeddings."
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle each user message and return the RAG response."""
    chat_engine = cl.user_session.get("chat_engine")

    if chat_engine is None:
        await cl.Message(
            content="Chat engine not initialized. Please refresh the page."
        ).send()
        return

    response = await chat_engine.achat(message.content)
    await cl.Message(content=str(response)).send()
