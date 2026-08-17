"""
Ingestion: loads the rag-mini-wikipedia dataset, embeds the corpus locally
with sentence-transformers, and builds a minsearch VectorSearch index.

Other modules import `model`, `index`, `corpus`, and `qa` from here.
"""

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from minsearch import VectorSearch
from tqdm.auto import tqdm

qa_dict = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer")
corpus_dict = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus")

qa = qa_dict["test"]
corpus = corpus_dict["passages"]

model = SentenceTransformer("all-MiniLM-L6-v2")

batch_size = 50
vectors = []

for i in tqdm(range(0, len(corpus), batch_size)):
    batch = corpus[i:i + batch_size]["passage"]
    batch_vector = model.encode(batch)
    vectors.extend(batch_vector)

index = VectorSearch()
index.fit(vectors, corpus)

if __name__ == "__main__":
    print(f"Indexed {len(corpus)} passages.")