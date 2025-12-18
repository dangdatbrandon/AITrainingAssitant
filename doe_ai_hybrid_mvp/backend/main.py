from fastapi import FastAPI
from vector_store import vector_store, load_documents
from pydantic import BaseModel
from faq_store import load_faqs, get_faq_answer
from gpt4all import GPT4All

app = FastAPI(title="DOE AI Hybrid Assistant")

# -------------------------
# Load documents and build FAISS
# -------------------------
documents = load_documents("documents")
vector_store.build_index(documents)

# -------------------------
# Load FAQs
# -------------------------
load_faqs("faqs/faq.json")

# -------------------------
# Load Offline LLM
# -------------------------
llm = GPT4All("orca-mini-3b-gguf2-q4_0.gguf")  # SAFE default model

class Query(BaseModel):
    question: str

def rag_answer(question, top_k=3, max_chars=2500, distance_threshold=1.2):
    retrieved_chunks, scores = vector_store.search(question, top_k)

    # ✅ HARD SAFETY GATE: NO STRONG MATCH → NO LLM
    if not scores or min(scores) > distance_threshold:
        return (
            "I'm sorry, that information is not available in the provided documents.",
            []
        )

    # ✅ SAFE CONTEXT LIMIT
    safe_context = ""
    for chunk in retrieved_chunks:
        if len(safe_context) + len(chunk) < max_chars:
            safe_context += chunk + "\n"
        else:
            break

    prompt = f"""
You are a DOE procedural assistant.
You MUST answer ONLY using the context below.
If the answer is not contained in the context, reply:
"I'm sorry, that information is not available in the provided documents."

Context:
{safe_context} 

Question:
{question}

Answer:
"""
    return llm.generate(prompt), retrieved_chunks

@app.post("/ask")
def ask(query: Query):
    # Step 1: FAQ routing
    faq_answer = get_faq_answer(query.question)
    if faq_answer:
        return {"mode": "FAQ", "response": faq_answer, "context": []}

    # Step 2: RAG fallback
    rag_resp, context = rag_answer(query.question)
    return {"mode": "RAG fallback", "response": rag_resp, "context": context}
