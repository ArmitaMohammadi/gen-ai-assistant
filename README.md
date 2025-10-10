
# Project: AI-Powered Customer Query Assistant

## Objective
Parts Avatar wants to enhance our customer support and on-site search experience using Generative AI. We want to better understand customer feedback from reviews and help customers find the right products even when they don't know the exact part name.

Your goal is to build a prototype of an AI assistant with two core capabilities: sentiment analysis and semantic product search.

## Datasets
* `data/customer_reviews.csv`: A sample of customer reviews for various products.
* `data/product_catalog.csv`: A list of products we sell.


## Task 1 — Customer Review Understanding

**File:** `task_1.py`, `task_1_ollama.py`


### Multi-Topic Schema

To structure the analysis, a fixed schema captures the main aspects of the automotive e-commerce experience:

| Topic | Description |
|-------|--------------|
| Shipping experience | Delivery speed, packaging quality, or tracking accuracy |
| Product quality | Material strength, durability, or manufacturing quality |
| Product fitment | Whether the part fits the intended vehicle |
| Installation process | Ease or difficulty of installation |
| Value for money | Perceived fairness of price versus quality |
| Incorrect item | Receiving a completely wrong item |

This schema ensures interpretability and supports trend analysis, such as identifying which topics drive negative sentiment.

---

### Model Selection

Two complementary approaches were explored:

1. **Classification models** trained on review-style datasets (Amazon, Yelp) for sentiment polarity detection.  
2. **Zero-shot models** capable of identifying custom topics without fine-tuning.

After testing several Hugging Face models, **`facebook/bart-large-mnli`** was selected for both **topic detection** and **sentiment classification**.  
Using a single model simplified the pipeline and maintained consistent performance across topics.

---

### Sentence-Wise Analysis

Each review is divided into sentences since one review may cover multiple aspects.

For each sentence:

1. **Topic detection:** Identify mentioned topics (confidence ≥ 0.7).  
2. **Sentiment classification:** Assign a sentiment label (`positive`, `neutral`, `negative`) for each detected topic.

Results are then aggregated to the review level.  
If multiple sentences mention the same topic, a **majority vote** determines the final sentiment.  
The overall sentiment emphasizes **product quality** and **shipping experience** as key indicators of customer satisfaction.

---

### Workflow

1. Load `customer_reviews.csv`  
2. Split reviews into sentences  
3. Detect topics and classify sentiment  
4. Aggregate and export results to `customer_reviews_with_sentiment.csv`

---

### Using Language Models Directly with Ollama

Instead of relying on predefined Hugging Face pipelines, this version uses **Ollama** to run large language models like **Gemma 3** directly on the local machine.  
By interacting with the model through a structured prompt, it performs both topic detection and sentiment analysis in a single step.  
Running everything locally keeps customer data private, removes the need for external APIs, and benefits from GPU acceleration for faster, reproducible results.

#### Prompt Schema

```text
You are a converter. Read the customer review and return a SINGLE line of CSV with this schema:
{
  "overall_sentiment": "<positive | neutral | negative | mixed>",
  "topics": {
    "shipping_experience": "<positive | neutral | negative | n/a>",
    "product_quality": "<positive | neutral | negative | n/a>",
    "product_fit": "<positive | neutral | negative | n/a>",
    "product_installation": "<positive | neutral | negative | n/a>",
    "value_for_money": "<positive | neutral | negative | n/a>",
    "incorrect_item": "<positive | neutral | negative | n/a>"
  }
}
```


## Task 2 — Semantic Product Search

**File:** `task_2.py`


### Embeddings with Ollama

The model **`embeddinggemma:300m`** from **Ollama** is used to generate embeddings for both product descriptions and user queries.  
All processing happens **locally**, allowing high-quality semantic search without sending any data to external APIs.

---

### Two Implementation Approaches

#### 1. Direct Semantic Search (No Database)

In this version, product descriptions are embedded in real time and compared with the embedded query.  
The system computes similarity scores between the query vector and all product vectors, returning the top matches.  

This approach is simple and effective for **small catalogs** or prototyping,  
but performance decreases as the catalog grows since embeddings are recomputed each time.

#### 2. Vector Database (Precomputed Embeddings)

To improve scalability, a second approach stores **precomputed embeddings** in a lightweight **SQLite** vector database.  
Each product description is embedded once and saved for future lookups.  
When a new query arrives, only the query is embedded and compared to stored vectors.  

This makes retrieval much faster and suitable for **large-scale catalogs** or production environments.

---

### Workflow

1. Load `product_catalog.csv`  
2. Generate embeddings for product descriptions using Ollama  
3. Store vectors in a local SQLite database or in-memory structure  
4. Embed the user query and compute cosine similarity  
5. Return the top-matching SKUs based on similarity scores


## Limitations and Future Improvements

This prototype focuses on demonstrating the core ideas rather than full production readiness.  
There are a few key areas that would need improvement before deployment.

First, the models haven’t been rigorously evaluated — there are no defined validation or performance metrics yet.  
In a production setup, clear benchmarks such as accuracy, F1-score, or recall@k would be essential to measure quality and track improvements over time.

Second, the system currently runs on small sample data and relies on zero-shot models that haven’t been fine-tuned for the automotive domain.  
Training or adapting the models on larger, domain-specific datasets would improve both accuracy and reliability.

Finally, while running locally with Ollama ensures privacy, it can become slow or memory-intensive for large workloads.  
In production, a hybrid setup combining local processing with scalable cloud or database infrastructure would make the system faster and more robust.

## How to Run

### Create environment

```bash
conda create -n ai_assistant python=3.10 -y
conda activate ai_assistant
pip install -r requirements.txt
