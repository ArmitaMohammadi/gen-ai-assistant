import csv
import pandas as pd
import ollama
import sqlite3
import json

# # Pull the embedding model if not already available
# import subprocess

# subprocess.run(["ollama", "pull", EMBEDDING_MODEL], check=True)

EMBEDDING_MODEL = 'embeddinggemma:300m'
dataset = pd.read_csv('../data/product_catalog.csv')

def load_vector_db(db_path="../data/product_catalog.db"):
    """Load SKU, description, and embedding vectors from SQLite database."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT sku, description, embedding FROM product_catalog", conn)
    conn.close()

    # Convert JSON string embeddings back to Python lists
    vector_db = []
    for _, row in df.iterrows():
        embedding = json.loads(row['embedding'])
        vector_db.append((row['sku'], row['description'], embedding))

    # print(f"Loaded {len(vector_db)} entries from {db_path}")
    return vector_db

def add_chunk_to_database(dataset):
  VECTOR_DB = []
  for i, row in dataset.iterrows():
    sku = row['sku']
    chunk = row['description']
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
    VECTOR_DB.append((sku, chunk, embedding))
    # print(f'Added chunk {i+1}/{len(dataset)} to the database')
  return VECTOR_DB

def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)


def retrieve(VECTOR_DB ,query, top_n=3):
  query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
  # temporary list to store (chunk, similarity) pairs
  similarities = []
  for sku, chunk, embedding in VECTOR_DB:
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((sku, chunk, similarity))
  # sort by similarity in descending order, because higher similarity means more relevant chunks
  similarities.sort(key=lambda x: x[1], reverse=True)
  # finally, return the top N most relevant chunks
  return similarities[:top_n]


if __name__ == "__main__":

    # Load the dataset and create the vector database
    # VECTOR_DB = add_chunk_to_database(dataset)

    # Or load from the existing database
    VECTOR_DB = load_vector_db("../data/product_catalog.db")

    input_query = input('Give me your request: ')
    # input = "I need brake pads for a 2019 Toyota Camry that are quiet and long-lasting"
    retrieved_knowledge = retrieve(VECTOR_DB, input_query)

    print('Retrieved knowledge:')
    for sku, chunk, similarity in retrieved_knowledge:
        print(f' - (similarity: {similarity:.2f}) {sku} {chunk}')