import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

faq_index = None
faq_questions = []
faq_answers = []

def load_faqs(faq_file="faqs/faq.json"):
    global faq_index, faq_questions, faq_answers
    with open(faq_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    faq_questions = [item["question"] for item in data]
    faq_answers = [item["answer"] for item in data]
    
    embeddings = model.encode(faq_questions).astype("float32")
    faq_index = faiss.IndexFlatL2(embeddings.shape[1])
    faq_index.add(embeddings)

def get_faq_answer(user_question, threshold=0.5):
    if not faq_index:
        return None
    q_vec = model.encode([user_question]).astype("float32")
    D, I = faq_index.search(q_vec, k=1)
    score = D[0][0]
    if score < threshold:
        return faq_answers[I[0][0]]
    return None
