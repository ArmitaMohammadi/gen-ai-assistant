import pandas as pd
from transformers import pipeline


customer_reviews = pd.read_csv("../data/customer_reviews.csv")
reviews = customer_reviews["review_text"].tolist()
batch_size = 16

topic_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
sentiment_model = pipeline("sentiment-analysis", model="MarieAngeA13/Sentiment-Analysis-BERT")

topics = ["shipping experience", "product quality", "product fit", "product installation", "value for money"]

results = []  # list of dicts to store outputs per review

def compute_overall(row):
    """
    Decide overall sentiment from topic results.
    Example rule:
    - If product_quality and shipping_experience are both negative → negative
    - If both positive → positive
    - Otherwise → mixed
    """
    pq = row.get("product quality")
    se = row.get("shipping experience")

    if pq == "negative" and se == "negative":
        return "negative"
    elif pq == "positive" and se == "positive":
        return "positive"
    else:
        return "mixed"
    
for batch_start in range(0, len(reviews), batch_size):
    batch = reviews[batch_start : batch_start + batch_size]

    # Step 1: Detect which topics are present
    topic_predictions = topic_model(batch, candidate_labels=topics, multi_label=True)

    # Step 2: For each review in this batch:
    for review_text, topic_pred in zip(batch, topic_predictions):

        result_row = {"review_text": review_text}

        # For each topic, check its probability
        for topic, score in zip(topic_pred["labels"], topic_pred["scores"]):
            if score > 0.5:  # threshold → topic mentioned
                # Build a contextualized prompt for the sentiment model
                contextual_text = f"{topic}: {review_text}"
                sentiment = sentiment_model(contextual_text)[0]["label"]
                result_row[topic] = sentiment
            else:
                result_row[topic] = "N/A"

        # Optional: Compute overall sentiment rule (e.g. weighted by key topics)
        result_row["overall_sentiment"] = compute_overall(result_row)

        results.append(result_row)

final_df = pd.DataFrame(results)
final_df.to_csv("../data/customer_reviews_with_sentiment.csv", index=False)



