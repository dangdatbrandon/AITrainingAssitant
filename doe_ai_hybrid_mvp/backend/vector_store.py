from sentence_transformers import SentenceTransformer
import faiss
import os
from PyPDF2 import PdfReader
import numpy as np

# load documents
def load_documents(doc_folder="documents"):
    docs = []
    for filename in os.listdir(doc_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(doc_folder, filename)
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            docs.append(text.strip())
    return docs

# simple in-memory FAISS index
class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.docs = []
        
    def build_index(self, documents):
        embeddings = self.model.encode(documents).astype("float32")
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)
        self.docs = documents

    def search(self, query, top_k=3):
        if self.index is None:
            return [], []

        query_vec = self.model.encode([query]).astype("float32")
        distances, indices = self.index.search(query_vec, top_k)

        docs = []
        scores = []
        for d, i in zip(distances[0], indices[0]):
            docs.append(self.docs[i])
            scores.append(float(d))

        return docs, scores

vector_store = VectorStore()
