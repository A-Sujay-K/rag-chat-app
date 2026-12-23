# RAG Document Assistant

Ask questions about the indexed knowledge base and receive grounded, streaming answers backed by **Retrieval-Augmented Generation (RAG)**.

### How it works

1. Documents placed in `data/` are chunked, embedded, and indexed in ChromaDB
2. Your question retrieves the most relevant passages from the knowledge base
3. The assistant generates a concise answer grounded *only* in those passages
4. Click any cited source at the bottom of a reply to inspect the exact text in the side panel

### Tips

- **Be specific** — Ask targeted questions for sharper citations
- **Follow up naturally** — Your conversation stays isolated to your session
- **Verify sources** — Open the side panel references to confirm every answer

---

*Powered by LlamaIndex, ChromaDB, and Chainlit*
