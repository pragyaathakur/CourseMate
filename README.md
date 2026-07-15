# CourseMate — RAG System

CourseMate is a context-aware Retrieval-Augmented Generation (RAG) platform designed for secure, accurate, and hallucination-resistant document Q&A. The system ensures absolute reliability by enforcing strict architectural guardrails to prevent out-of-boundary knowledge leaking.

## 🚀 Features & Architecture

* **Deterministic Text Generation:** Implements strict system prompt guardrails using **Google Gemini 2.5 Flash** and LangChain to eliminate fabricated or out-of-boundary answers entirely.
* **Optimized Semantic Retrieval:** Features a token-aware `RecursiveCharacterTextSplitter` pipeline that maintains structural and contextual integrity during the document chunking process.
* **Diverse & Relevant Search:** Integrates a **Chroma DB** vector store utilizing **Maximal Marginal Relevance (MMR)** search configuration ($k = 4, \lambda = 0.5$) to perfectly balance information diversity with source relevance.
* **Interactive Dashboard:** Delivered via a lightweight, production-ready **Streamlit** user interface for frictionless document uploads and querying.

## 🛠️ Tech Stack

| Component | Technologies Used |
| :--- | :--- |
| **LLM Orchestration** | Python, LangChain, Google Gemini 2.5 Flash |
| **Vector Database** | Chroma DB |
| **Data Ingestion** | Token-Aware Recursive Text Splitters, Vector Embeddings |
| **Frontend UI** | Streamlit |
