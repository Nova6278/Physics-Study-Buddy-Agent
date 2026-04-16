# 🤖 B.Tech Physics Study Buddy

An intelligent, production-ready RAG (Retrieval-Augmented Generation) agent designed to act as a 24/7 study assistant for B.Tech Physics students. Built as the Capstone Project for the Agentic AI Hands-On Course 2026.

## 🎯 Problem Statement
Engineering students often require precise, syllabus-accurate explanations for complex physics concepts outside of class hours. Standard chatbots frequently hallucinate scientific formulas, which is a critical failure mode in academics. This project solves that by restricting the AI to a curated syllabus knowledge base, integrating a self-correction evaluation loop, and providing a deterministic calculator tool for numerical computations.

## ✨ Core Capabilities
1. **LangGraph StateGraph Architecture:** A modular 8-node graph separating routing, retrieval, evaluation, and tool execution.
2. **ChromaDB RAG:** Semantic retrieval using `all-MiniLM-L6-v2` embeddings over 12 highly specific syllabus documents.
3. **Self-Correcting Eval Loop:** The agent scores its own faithfulness to the context (0.0 to 1.0). If the score falls below 0.7, it automatically retries with a stricter system prompt to prevent hallucination.
4. **Deterministic Tool Use:** A safe Python `eval()` calculator with the `math` module integrated for evaluating trigonometric and logarithmic physics formulas.
5. **Sliding Window Memory:** Persistent conversation memory within a session, capped at the last 6 messages to prevent token overflow.
6. **Streamlit Deployment:** A clean, browser-based chat interface.

## 🛠️ Tech Stack
* **LLM:** Groq (LLAMA 3.3 70B Versatile)
* **Framework:** LangGraph (StateGraph, Memory Saver) & LangChain
* **Vector Database:** ChromaDB (In-memory)
* **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`)
* **Frontend UI:** Streamlit

## 📂 Project Structure
* `agent.py`: Contains the core LangGraph architecture, State TypedDict, and node functions.
* `capstone_streamlit.py`: The Streamlit web application script for the chat interface.
* `day13_capstone_RajdeepDey.ipynb`: The Google Colab/Jupyter notebook containing the RAG testing, evaluation suite, and RAGAS baseline metrics.
* `capstone_documentation.pdf`: Comprehensive project report including architecture flowcharts and testing results.
