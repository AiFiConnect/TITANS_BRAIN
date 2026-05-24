import json
import re
import chromadb

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# -------------------------
# EMBEDDING + LOCAL LLM
# -------------------------

Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

Settings.llm = Ollama(
    model="mistral",
    request_timeout=120.0
)

# -------------------------
# LOAD VECTOR MEMORY
# -------------------------

client = chromadb.Client()
collection = client.get_or_create_collection("titans_memory")
vector_store = ChromaVectorStore(chroma_collection=collection)

storage_context = StorageContext.from_defaults(
    persist_dir="./titans_db",
    vector_store=vector_store
)

index = load_index_from_storage(storage_context)

query_engine = index.as_query_engine(
    llm=Settings.llm,
    similarity_top_k=5,
    response_mode="compact"
)

# -------------------------
# LOAD FACT MEMORY
# -------------------------

with open("titans_facts.json") as f:
    facts = json.load(f)

# -------------------------
# ASK LOOP
# -------------------------

while True:

    q = input("\nAsk TITANS: ").lower()
    q = re.sub(r"[^\w\s-]", "", q)

    if q == "exit":
        break

    handled = False

    for service in facts:
        if service in q:

            if "pm2" in q:
                print("\nAnswer:", facts[service]["pm2"])
                handled = True
                break

            elif "port" in q:
                print("\nAnswer:", facts[service]["port"])
                handled = True
                break

    if handled:
        continue

response = query_engine.query(
    "Answer using TITANS local knowledge even if unsure:\n" + q
)

if response.response:
    print("\nAnswer:", response.response)
else:
    print("\nAnswer: No explanation stored locally yet.")

