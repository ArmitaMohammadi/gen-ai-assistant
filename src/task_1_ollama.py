import csv
from http import client
import pandas as pd
from ollama import chat
from ollama import ChatResponse

# response: ChatResponse = chat(model='gemma3', messages=[
#   {
#     'role': 'user',
#     'content': 'Why is the sky blue?',
#   },
# ])
# # print(response['message']['content'])
# # or access fields directly from the response object
# print(response.message.content)


INPUT_CSV = "../data/customer_reviews.csv"
OUTPUT_CSV = "../data/customer_reviews_with_sentiment_ollama.csv"

PROMPT_TMPL = """
You are a converter. Read the customer review and return a SINGLE line of csv with this schema:

{{
  "overall_sentiment": "<one of: positive | neutral | negative | mixed>",
  "topics": {{
    "shipping_experience": "<one of: positive | neutral | negative | n/a>",
    "product_quality": "<one of: positive | neutral | negative | n/a>",
    "product_fit": "<one of: positive | neutral | negative | n/a>",
    "product_installation": "<one of: positive | neutral | negative | n/a>",
    "value_for_money": "<one of: positive | neutral | negative | n/a>",
    "incorrect_item": "<one of: positive | neutral | negative | n/a>"
  }}
}}

Rules:
- ALWAYS include all five topics exactly as keys above.
- If a topic is NOT mentioned, set its value to "n/a".
- Use "mixed" ONLY for overall_sentiment when evidence is clearly both positive and negative.
- No prose, no Markdown, no code fences. Output EXACTLY one minified object with topics as nested object.


Review:
{REVIEW_TEXT}
"""

customer_reviews = pd.read_csv("../data/customer_reviews.csv")
reviews = customer_reviews["review_text"].tolist()

out_path = "../data/tasl_1_ollama.csv"


with open(out_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["review_id", "review_text", "model_output"]) 
    for review_id, review_text in zip(customer_reviews["review_id"], customer_reviews["review_text"]):

      prompts = PROMPT_TMPL.replace("{REVIEW_TEXT}", review_text)

      response: ChatResponse = chat(model='gemma3', messages=[
        {
          'role': 'user',
          'content': prompts,
        },
      ])

      raw = (response.message.content or "").strip()
      writer.writerow([review_id, review_text, raw])