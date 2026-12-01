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

def search(question, top_k=2):#top_k take the most similar documents (2 is the number of documents to return)

    #vectorize the question
    question_embedding = model.encode(
        question, 
        normalize_embeddings=True
        )

    #compute cosine similarity 
    similarities = doc_embeddings @ question_embedding

    indices = np.argsort(similarities)[::-1][:top_k] #::-1 reverses the order of the array, so we get the most similar documents first
    
    #return of docs
    return [
        {
            "document":docs[i],
            "similarity":float(similarities[i])
        }

        for i in indices
    ]

question = input("Enter your question: ")
results = search(question) #create a list of the most similar documents to the question

for result in results: # loop through the results and print the document and its similarity score
    print(f"Document: {result['document']}")
    print(f"Similarity: {result['similarity']:.4f}") #the :.4f formats the similarity score to 4 decimal places

## create context - NEED A CONECTION TO LLM
#context = "\n".join(
#    result["document"] for result in results
#)

#prompt=f""" you are a comporative assistant, you may answer **only** based on the context provided. 
#If the answer is not there, you notify the user that the answer is not in the context. Context:{context} Question: {question}"""

#print(prompt)
