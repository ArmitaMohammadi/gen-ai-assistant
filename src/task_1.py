import pandas as pd
from collections import Counter
from transformers import pipeline
import nltk

nltk.download("punkt", quiet=True)
from nltk.tokenize import sent_tokenize


INPUT_CSV = "../data/customer_reviews.csv"
OUTPUT_CSV = "../data/customer_reviews_with_sentiment.csv"
EVALUATE_THRESHOLD = 0.9
TOPIC_THRESHOLD = 0.7
TOPICS = ["shipping_experience", "product_quality", "product_fit", "product_installation", "value_for_money", "incorrect_item"]
evaluation_labels = ["positive", "negative", "neutral"]


def load_models():
    topic_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    sentiment_model = pipeline("sentiment-analysis", model="MarieAngeA13/Sentiment-Analysis-BERT")
    return topic_model, sentiment_model


def compute_overall(row):
    print(row)
    product_quality = next((d['product_quality'] for d in row if 'product_quality' in d), 'n/a')
    shipping_experience = next((d['shipping_experience'] for d in row if 'shipping_experience' in d), 'n/a')
    # product_quality = row.get("product quality")
    # shipping_experience = row.get("shipping experience")
    if product_quality == "negative" and shipping_experience == "negative":
        return "negative"
    if product_quality == "positive" and shipping_experience == "positive":
        return "positive"
    if product_quality == "N/A":
        return shipping_experience
    if shipping_experience == "N/A":
        return product_quality
    return "mixed"


def analyze_sentiment(sent_pipe, text, topic):
    contextual_text = f"{topic}: {text}"
    label = sent_pipe(contextual_text)[0]["label"].lower()
    if "pos" in label:
        return "positive"
    if "neg" in label:
        return "negative"
    return "neutral"



def detect_topic_using_model(topic_model, sentence):
    return topic_model(sentence, candidate_labels=TOPICS, multi_label=True)

def detect_sentiment_using_model(topic_model, sentence):
    return topic_model(sentence, candidate_labels=evaluation_labels)


def process_reviews(input_path, output_path):
    df = pd.read_csv(input_path)
    topic_model, sentiment_model = load_models()
    results = []

    for review_text in df["review_text"]:
        sentences = sent_tokenize(str(review_text))

        for sent in sentences:
            topic_preds = detect_topic_using_model(topic_model, sent)
            sentence_level = [{"review_text": review_text}]
            # Sentence-wise topic + sentiment
            print(sent, topic_preds)
            for topic, score in zip(topic_preds["labels"], topic_preds["scores"]):
                if score >= TOPIC_THRESHOLD:
                    sent = topic + ": " + sent
                    sentiment_preds = detect_sentiment_using_model(topic_model, sent)
                    for evaluation_label, score in zip(sentiment_preds["labels"], sentiment_preds["scores"]):
                        if score >= EVALUATE_THRESHOLD:
                            sentence_level.append({topic: evaluation_label})
                else:
                    sentence_level.append({topic: "N/A"})
            sentence_level.insert(1, {"overall_sentiment": compute_overall(sentence_level)})
            # print(sentence_level)
            # if {'topic': 'incorrect item', 'sentiment': 'positive'} in sentence_level:
            #     sentence_level.append({'topic': 'shipping & tracking experience', 'sentiment': 'negative'})

            # print(sentence_level)

        # Aggregate per review
        # review_result = {"review_text": review_text}
        # review_result["overall_sentiment"] = compute_overall(sentence_level)
        review_result = {"review_text": sentence_level}
        # review_result = {"review_text": review_text}
        # review_result.update(aggregate_sentiments(sentence_level))
        results.append(review_result)
        print("----")

    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Sentence-level results saved to {output_path}")


if __name__ == "__main__":
    INPUT_CSV = "../data/customer_reviews.csv"
    OUTPUT_CSV = "../data/customer_reviews_with_sentiment.csv"
    process_reviews(INPUT_CSV, OUTPUT_CSV)
