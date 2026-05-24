from fastapi import FastAPI
from pydantic import BaseModel
import json
import re
import chromadb

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

app = FastAPI()

class Question(BaseModel):
    question: str

Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

Settings.llm = Ollama(
    model="mistral",
    request_timeout=120.0
)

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

with open("titans_facts.json") as f:
    facts = json.load(f)

@app.post("/ask")
def ask(q: Question):

    question = q.question.lower()
    question = re.sub(r"[^\w\s-]", "", question)

    for service in facts:
        if service in question:

            if "pm2" in question:
                return {"answer": facts[service]["pm2"]}

            elif "port" in question:
                return {"answer": facts[service]["port"]}

    response = query_engine.query(
        "Answer using TITANS local knowledge even if unsure:\n" + question
    )

    if response.response:
        return {"answer": response.response}
    else:
        return {"answer": "No explanation stored locally yet."}

