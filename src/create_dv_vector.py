import csv
import pandas as pd
import sqlite3
import ollama
import json
import os

def create_database():
    EMBEDDING_MODEL = 'embeddinggemma:300m'
    data_path = '../data/product_catalog.csv'
    db_path = '../data/product_catalog.db'

    # Load dataset
    dataset = pd.read_csv(data_path)

    # Remove old database if it exists
    if os.path.exists(db_path):
        os.remove(db_path)

    # Generate embeddings
    vector_db = []
    for i, row in dataset.iterrows():
        sku = row['sku']
        description = row['description']

        response = ollama.embed(model=EMBEDDING_MODEL, input=description)
        embedding = response['embeddings'][0]

        vector_db.append({
            'sku': sku,
            'description': description,
            'embedding': json.dumps(embedding)  # store as JSON string for SQLite
        })

        print(f'Processed {i+1}/{len(dataset)}: {sku}')

    # Save to SQLite
    conn = sqlite3.connect(db_path)
    pd.DataFrame(vector_db).to_sql('product_catalog', conn, if_exists='replace', index=False)
    conn.commit()
    conn.close()

    print(f"Database created successfully at {db_path}")

if __name__ == "__main__":
    create_database()
