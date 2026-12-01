# Semantic Document Search

A small Python project that finds documents related to a question using Sentence Transformers and NumPy. It demonstrates the retrieval step used in Retrieval-Augmented Generation (RAG): it returns matching documents and similarity scores, without generating an answer with an LLM.

## Setup

Install Python 3 with `pip` and virtual environment support, then run these commands from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead.

The dependency file is named `requirements` (without a `.txt` extension). It installs NumPy and Sentence Transformers.

## Run

With the virtual environment active, start the main script:

```bash
python main.py
```

The first run needs an internet connection to download the `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` model. Later runs can reuse the cached model.

When prompted, enter a question, for example:

```text
Enter your question: How long do I have to ask for a refund?
```

The script prints the two most similar documents, each followed by its similarity score formatted to four decimal places. Higher scores indicate greater semantic similarity; scores are not probabilities.

## How it works

1. `main.py` defines three sample documents in the `docs` list.
2. The model converts the documents and your question into embedding vectors.
3. `normalize_embeddings=True` gives each vector an L2 norm of 1, so the dot product computes cosine similarity.
4. `np.argsort(similarities)[::-1][:top_k]` selects the indices of the highest similarity scores.
5. `search(question, top_k=2)` returns the matching documents and their scores.

To search your own content, edit the `docs` list. To change the number of results, update the call in `main.py`, for example:

```python
results = search(question, top_k=3)
```

The script accepts one question per run. Run it again to ask another question.

## Project files

- `main.py`: sample documents, embeddings, search function, and terminal prompt.
- `requirements`: Python dependencies.
- `README.md`: setup and usage instructions.
