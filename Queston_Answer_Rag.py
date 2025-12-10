# ----------------------------------------------------------------------
# 1. IMPORTS & CONFIGURATION
# ----------------------------------------------------------------------

# Required Libraries
import os
from typing import List, Dict, Any

# LangChain Components
from langchain_community.document_loaders import HuggingFaceDatasetLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.documents import Document

# --- Configuration Constants (Best Practice for Readability) ---
# NOTE: Replace 'gsk_...' and 'lsv2_pt_...' with your actual keys or use environment variables/secret management (preferred).
GROQ_API_KEY = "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"
LANGCHAIN_API_KEY = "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"
LANGCHAIN_TRACING_V2 = "true"

# Dataset and Embedding Configuration
DATASET_NAME = "databricks/databricks-dolly-15k"
PAGE_CONTENT_COLUMN = "context"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = 'cpu'  # Use 'cuda' if you have a GPU

# LLM Configuration
GROQ_MODEL_NAME = "llama-3.3-70b-versatile" # high-quality, and fast model
K_RETRIEVED_DOCS = 3 # Number of documents to retrieve

# Set Environment Variables
os.environ["GROQ_API_KEY"] = GROQ_API_KEY
os.environ["LANGCHAIN_TRACING_V2"] = LANGCHAIN_TRACING_V2
os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
# set parser
PARSER = StrOutputParser()

# 2.1 Data Loading and Chuncking

def load_and_chunk_data():
    """
    Loads data from the specified Hugging Face dataset and
    splits it into chuncks to be ready for embedding transformation
    """
    print(f"Loading dataset: {DATASET_NAME}")
    loader = HuggingFaceDatasetLoader(DATASET_NAME, PAGE_CONTENT_COLUMN)
    data = loader.load()

    print(f"Spliting {len(data)} documents into smaller chuncks")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators = ["\n\n", "\n", ".", "!", "?", " ", ""],
        length_function = len

    )
    docs = text_splitter.split_documents(data)
    print(f"Created {len(docs)} chuncks")
    return docs


# 2.2 Embedding and Vector Store Setup

def setup_vector_store(docs: List[Document]):
    """
    Initializes the HuggingFace embeddings and creates a Chroma vector store
    """
    print(f"Intializing embeddings with model: {EMBEDDING_MODEL_NAME}")
    hf_embeddings = HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL_NAME,
        model_kwargs={"device": EMBEDDING_DEVICE}
    )

    print("Creatimg Chroma vector store from documents")
    #Persist the vectorstore to disk in a real project to avoid re-embedding every time
    vectorstore = Chroma.from_documents(
        documents = docs, 
        embedding = hf_embeddings, 
        persist_directory = "./chroma_db"
    )
    print("Vector store created succissfully")

    return vectorstore



# 2.3 RAG Chain Construction

def setup_rag_chain(vectorstore):
    """
    Sets up the LLM, the retrieval component, the prompt, and the RAG chain
    """
    # 1. Retriever
    retriever = vectorstore.as_retriever(search_kwargs= {"k": K_RETRIEVED_DOCS})

    # 2. LLM
    llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0)# Use temperature=0 for more factual/deterministic answers

    # 3. Prompt Template
    prompt_template = ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template(
                """You are an AI helpful assistant and are responsible for answering questions strictly 
                based on the context provided below. Be concise and accurate.
                After your answer, provide the source metadata (e.g., source file/chunk ID) 
                from the retrieved context if available."""
            ),
            HumanMessagePromptTemplate.from_template(
                """
                Context:
                {context}

                Question:
                {question}
                """
            )
        ]

    )

    # 4. Context Formatting Function (Crucial for showing sources)
    # This function formats the retrieved documents to include their metadata.
    def format_docs(docs: List[Document]) -> str:
        # Concatenate content and add a simple source indicator
        return "\n\n---\n\n".join([f"**Content:** {doc.page_content}\n**Source:** {doc.metadata.get('source', 'N/A')}" for doc in docs])
    

    # 5. RAG Chain (USING LangChain Expression Language- LCEL)
    print("Constructing RAG Chain with LCEL...")

    rag_chain = (
        # Retrieves docs and formats them before passing to the LLM
        {"context": retriever |RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | PARSER

    )
    return rag_chain


# 2.4 Main Execution

def main():
    """
    Main function to run the RAG pipeline.
    """
    try:
        # Stage 1: Load and Process Data
        docs = load_and_chunk_data()
        
        # Stage 2: Create Vector Store
        vectorstore = setup_vector_store(docs)
        
        # Stage 3: Setup and Run RAG Chain
        rag_chain = setup_rag_chain(vectorstore)
        
        # Test Query
        question = "What is cheesemaking"
        print(f"\n--- INVOKING RAG CHAIN ---\nQuestion: {question}\n")
        
        # Use .invoke() for a single query
        response = rag_chain.invoke(question)
        
        # Print the final result
        print("✅ RAG Response:\n")
        print(response)

    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---\nError: {e}")
        # Add more sophisticated logging/error handling here for a production system

if __name__ == "__main__":
    main()


