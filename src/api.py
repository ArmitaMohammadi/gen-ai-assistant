
# app.py — minimal “my GPT via API”
# from openai import OpenAI

# client = OpenAI(api_key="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")

# # export OPENAI_API_KEY = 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


# SYSTEM_INSTRUCTIONS = """
# You are MyProduct Assistant. Be brief, cite product SKUs when present, and use the sentiment schema
# (overall + topic labels: positive/neutral/negative/n/a). If a topic is not mentioned, return n/a.
# """

# # (Optional) If your GPT uses uploaded “Knowledge”
# # 1) Upload files once:
# # file = client.files.create(file=open("knowledge.pdf","rb"), purpose="assistants")
# # 2) Then reference them in the request via 'file_search' tool:

# resp = client.responses.create(
#     model="gpt-4.1-mini",  # pick a model for text tasks
#     input=[{
#         "role": "system",
#         "content": SYSTEM_INSTRUCTIONS
#     },{
#         "role": "user",
#         "content": "Classify this review: 'Feels cheaply made and they sent the wrong item.'"
#     }],
#     # Enable tools to mimic “Knowledge” in GPTs
#     tools=[{"type": "file_search"}],                 # uses your uploaded files
#     # You can scope to specific files if needed:
#     # tool_choice={"type":"file_search"},
#     # file_search={"max_num_results": 5},
# )

# print(resp.output_text)
import openai
import os

# Set your API key (replace with environment variable in production)
openai.api_key = os.getenv("OPENAI_API_KEY")

# Initialize the OpenAI client
client = openai.OpenAI()

# Define the messages for the chat completion
messages = [
    {"role": "system", "content": "You are a helpful and knowledgeable assistant."},
    {"role": "user", "content": "What is the capital of France?"}
]

try:
    # Make the API call
    response = client.chat.completions.create(
        model="gpt-4o",  # Specify the model to use
        messages=messages
    )

    # Print the model's response
    print(response.choices[0].message.content)

except openai.OpenAIError as e:
    print(f"An error occurred: {e}")