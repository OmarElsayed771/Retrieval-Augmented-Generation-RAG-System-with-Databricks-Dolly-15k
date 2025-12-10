#  Retrieval-Augmented Generation (RAG) System with Databricks Dolly-15k

## 💡 Project Overview

This project implements a robust **Retrieval-Augmented Generation (RAG)** system using the **LangChain** framework. It leverages the extensive **Databricks Dolly-15k** dataset to build a specialized knowledge base, enabling a Large Language Model (LLM) to generate accurate, context-aware responses, minimizing the risk of hallucinations.

The system is built on modern MLOps principles, utilizing the **Groq API** for high-speed inference and **HuggingFace embeddings** for vectorization.

## ✨ Key Features

* **Custom Data Ingestion:** Loads unstructured text data directly from the Hugging Face `databricks/databricks-dolly-15k` dataset.
* **Vector Store:** Uses **ChromaDB** as the vector store, powered by the efficient `all-MiniLM-L6-v2` embedding model.
* **High-Speed LLM Inference:** Integrates with **Groq's** lightning-fast inference engine using the `llama-3.3-70b-versatile` model.
* **Source Citation:** Designed to return the relevant source context alongside the answer, ensuring transparency and factual accuracy.
* **Modular Architecture:** The pipeline is structured using **LangChain Expression Language (LCEL)** and modular functions for maintainability and scalability.

## 🛠️ Technology Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Framework** | LangChain | Orchestration and Chaining |
| **Vector Store** | ChromaDB | Storage and Retrieval of Embeddings |
| **Embedding Model** | HuggingFace (`all-MiniLM-L6-v2`) | Document Vectorization |
| **LLM Inference** | Groq | High-speed LLM interaction (`llama-3.3-70b-versatile`) |
| **Data Source** | Hugging Face (`databricks/databricks-dolly-15k`) | Knowledge Base Data |
| **Python** | 3.10+ | Core development language |

## 🚀 Getting Started

### 1. Installation

First, clone the repository and install the required Python packages.

```bash
git clone [https://github.com/OmarElsayed771/RAG-Dolly-15K-Project.git](https://github.com/OmarElsayed771/RAG-Dolly-15K-Project.git)
cd RAG-Dolly-15K-Project
pip install -r requirements.txt