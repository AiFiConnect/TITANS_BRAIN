import chromadb

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# -------------------------
# EMBEDDING MODEL
# -------------------------

Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# -------------------------
# LOAD ALL DOCUMENTS
# -------------------------

documents = SimpleDirectoryReader(
    input_dir="chat_logs",
    recursive=True
).load_data()

# -------------------------
# CREATE NEW VECTOR STORE
# -------------------------

client = chromadb.Client()
collection = client.get_or_create_collection("titans_memory")

vector_store = ChromaVectorStore(
    chroma_collection=collection
)

# -------------------------
# BUILD NEW INDEX
# -------------------------

index = VectorStoreIndex.from_documents(
    documents,
    vector_store=vector_store
)

# -------------------------
# SAVE TO titans_db
# -------------------------

index.storage_context.persist(persist_dir="./titans_db")

print("FULL TITANS CHUNKED index saved locally!")
