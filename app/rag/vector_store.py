
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# ChromaDB configuration
COLLECTION_NAME = "finance_docs"

# Original embedding model from our Colab notebook
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


def get_embedding_model():
    """Initialize the HuggingFace embedding model."""

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    return embeddings


def create_vector_store(chunks):
    """Generate embeddings and store document chunks in ChromaDB."""

    if not chunks:
        raise ValueError("No document chunks provided.")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Connect to persistent ChromaDB storage
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Create or access the collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    # Initialize embedding model
    embeddings = get_embedding_model()

    # Connect LangChain to ChromaDB
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    # Add documents only if the collection is empty
    if collection.count() == 0:

        print("Generating embeddings for document chunks...")

        vector_store.add_documents(chunks)

        print(f"Stored {collection.count()} chunks in ChromaDB.")

    else:
        print(
            f"ChromaDB already contains {collection.count()} chunks."
        )

    return vector_store


def get_vector_store():
    """Load an existing ChromaDB collection."""

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "ChromaDB storage does not exist. "
            "Create the vector store first."
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception as error:
        raise ValueError(
            "Finance document collection not found. "
            "Create the vector store first."
        ) from error

    if collection.count() == 0:
        raise ValueError("The ChromaDB collection is empty.")

    embeddings = get_embedding_model()

    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
