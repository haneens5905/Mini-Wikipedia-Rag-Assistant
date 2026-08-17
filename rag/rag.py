"""
Core RAG flow: retrieval, prompt building, and answer generation.

Depends on `model` and `index`, built in ingestion/ingest.py.
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))

from ingest import model, index

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
client = OpenAI()

INSTRUCTIONS = """
Your task is to answer questions from the user
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
"""

USER_PROMPT_TEMPLATE = """
Question:
{question}

Context:\n
{context} 
"""


def search(query, num_results=5):
    query_vector = model.encode(query)

    return index.search(
        query_vector,
        num_results=num_results
    )


def build_context(results):
    context = ""
    for r in results:
        context = context + r["passage"] + "\n\n"
    return context


def build_prompt(question, search_results):
    context = build_context(search_results)
    prompt = USER_PROMPT_TEMPLATE.format(question=question, context=context)
    return prompt.strip()


def llm(prompt):
    message_history = [
        {"role": "developer", "content": INSTRUCTIONS},
        {"role": "user", "content": prompt}
    ]

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=message_history,
    )

    return response.output_text


def rag(question):
    results = search(question)
    prompt = build_prompt(question, results)
    response = llm(prompt)
    return response