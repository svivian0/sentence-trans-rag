import numpy as np
from sentence_transformers import SentenceTransformer

#define model
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

#creating a ficitional dataset of documents
docs = [
    "The quick brown fox jumps over the lazy dog.",
    "A fast, dark-colored fox leaps over a sleepy canine.",
    "The time to ask a refund is 7 days."
]

#vectorize the documents
doc_embeddings = model.encode(docs, normalize_embeddings=True)

def search(question, top_k=2):

    #vectorize the question
    question_embedding = model.encode(
        question, 
        normalize_embeddings=True
        )

    
    
