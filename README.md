# Mini Wikipedia RAG Assistant

A retrieval-augmented generation (RAG) system that answers general knowledge questions by searching a corpus of Wikipedia passages and generating grounded answers. Built as the capstone project for the LLM Zoomcamp 2026 course by DataTalks.Club.

## Problem

This project answers natural language questions using a knowledge base of Wikipedia passages, rather than relying solely on an LLM's own training knowledge. The goal is to demonstrate a complete RAG pipeline: retrieving relevant context for a question, generating an answer grounded in that context, and rigorously evaluating both the retrieval and generation steps rather than assuming they work.

A significant part of this project is the evaluation work, since a working pipeline is only half the picture. Both the retrieval quality and the generated answer quality are evaluated in detail below, including cases where the system did not perform well and why.

## Data

The knowledge base comes from the `rag-mini-wikipedia` dataset on Hugging Face (`rag-datasets/rag-mini-wikipedia`), a dataset built specifically for testing RAG systems:

- **Corpus**: 3,200 short Wikipedia passages, used as the searchable knowledge base
- **Question-answer set**: 918 question and answer pairs, used as ground truth for evaluation

The dataset loads directly through the Hugging Face `datasets` library with no manual downloading or cleaning required.

Note: this project intentionally does not use the DataTalks.Club course FAQ documents, since those are explicitly restricted from capstone use as they are the knowledge base used in the course's own lessons and homework.

## How it works

1. **Ingestion**: the 3,200 passages are embedded using a local sentence-transformers model (no API cost for this step).
2. **Retrieval**: a question is embedded the same way, and the most similar passages are retrieved from a vector index built with `minsearch`.
3. **Generation**: the retrieved passages are combined with the question into a prompt, sent to an LLM (`gpt-4.1-mini`), and a grounded answer is generated.
4. **Evaluation**: retrieval and generation are evaluated separately and in detail, described below.

## Evaluation

### Retrieval evaluation

Retrieval was evaluated using Hit Rate and Mean Reciprocal Rank (MRR) against the dataset's 918 question-answer pairs.

Since the dataset does not link each question to a specific source passage by ID, relevance was first checked using substring matching: whether the ground-truth answer text appears inside a retrieved passage. Because some answers are short and generic (for example "yes" or "eggs"), the evaluation set was filtered to 380 questions with more specific, distinctive answers, to avoid false positives from common words matching unrelated passages.

**Raw results (substring matching, 380 questions):**
- Hit Rate: 0.429
- MRR: 0.343

These numbers are lower than expected for a working retrieval system, and investigation showed why: substring matching also produces false negatives when a ground-truth answer is paraphrased differently than the source passage. For example, for the question "Had his thermometer 100 for the freezing point of water and 0 for the boiling point?", the ground truth answer is "Yes it had", and the retrieved passage states word for word "His thermometer had 100 for the freezing point of water and 0 for the boiling point" — a clear correct retrieval that scores as a miss under substring matching, purely because "yes it had" is not a phrase you would expect to find in the source text.

To get a more accurate picture, a random sample of 40 questions marked as "misses" was re-evaluated using an LLM judge, asked to determine whether any retrieved passage actually contained the information needed to answer the question, regardless of exact wording.

**LLM-judged re-evaluation of 40 sampled misses:**
- 27 out of 40 (67.5%) were judged as actually relevant

Applying this rate to all 217 original misses gives a corrected Hit Rate estimate of approximately 81.4%, which is much closer to expected performance for a working retrieval system, and notably close to the 81.9% Hit Rate achieved on the course's own Module 4 project (which used exact document ID matching rather than substring matching). This suggests the underlying retrieval is performing well, and the raw 0.429 figure primarily reflects a limitation of the evaluation method rather than the retrieval system itself.

### LLM answer evaluation

A random sample of 40 questions was run through the full RAG pipeline, and each generated answer was compared to the ground-truth answer using an LLM-as-judge, structured to return a "good" or "bad" verdict with reasoning.

To reduce the risk of self-preference bias, the judge used a different model (`gpt-5.4-mini`) than the one generating answers (`gpt-4.1-mini`).

**Result: 34 out of 40 (85%) judged "good"**

The 6 failing cases were manually reviewed and fall into distinct categories:

- **Search failures** (2 cases): no relevant passage was retrieved at all, and the system correctly responded "I don't know" rather than guessing.
- **Partial search failure** (1 case): related content was retrieved, but not the specific passage answering the question.
- **Chunking/context loss** (1 case): the correct passage was retrieved, but a pronoun ("He graduated in ecclesiastical law...") lost its antecedent because the sentence naming the person was in a different chunk. This is a known limitation of pre-chunked passage datasets rather than a retrieval or generation bug.
- **Likely ground-truth quality issue** (1 case): the generated answer was accurate and well-formed, but the dataset's own ground-truth answer was an oddly specific statistic that did not naturally follow from the question as phrased.
- **Generation imprecision** (1 case): the model paraphrased a specific list of reasons ("meat, eggs, and feathers") into a vaguer summary ("food and sport"), losing precision despite likely having the right context.

### A note on prompting and instructions

The system prompt explicitly instructs the model to respond "I don't know" if the answer is not present in the retrieved context. In testing, this instruction was not always followed: for a well-known fact (which U.S. president was first), the model answered correctly even though the retrieved passages only implied the fact rather than stating it directly, most likely drawing on its own training knowledge rather than the provided context. This is a documented, known limitation of prompt-based instructions in LLMs, and is precisely why a separate LLM-judge evaluation step is valuable: instructions alone cannot guarantee grounded behavior, so it needs to be checked for, not just assumed.

## Project structure

```
Mini-Wikipedia-Rag-Assistant/
  ingestion/               Scripts for embedding the corpus
  rag/                     Core retrieval and generation logic
  eval/                    Evaluation scripts (retrieval and LLM judge)
  notebooks/                Interface for running and testing the assistant
  requirements.txt
  README.md
  .env                      Local environment variables (not tracked in git)
```

## Setup

### Requirements

- Python 3.10 or higher
- An OpenAI API key

### Steps

1. Clone this repository:
   ```
   git clone https://github.com/haneens5905/Mini-Wikipedia-Rag-Assistant.git
   cd Mini-Wikipedia-Rag-Assistant
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root with your API key:
   ```
   OPENAI_API_KEY=your-key-here
   ```

4. The dataset loads automatically through the Hugging Face `datasets` library, no manual download needed:
   ```python
   from datasets import load_dataset

   qa = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer")["test"]
   corpus = load_dataset("rag-datasets/rag-mini-wikipedia", "text-corpus")["passages"]
   ```

5. Run the ingestion script to embed the corpus and build the search index:
   ```
   python ingestion/ingest.py
   ```

6. Open the notebook in `notebooks/` to ask questions and see the assistant in action.

## Technologies

- Python
- Hugging Face `datasets` for data loading
- `sentence-transformers` for local, cost-free embeddings
- `minsearch` for vector search
- OpenAI API for answer generation (`gpt-4.1-mini`) and LLM-as-judge evaluation (`gpt-5.4-mini`)
- Pydantic for structured LLM outputs (evaluation schemas)

## Status

This is a working version covering the core RAG pipeline, retrieval evaluation, and LLM answer evaluation in depth. Planned additions include user feedback collection and containerization.

## Acknowledgements

Built as part of the LLM Zoomcamp 2026 course by DataTalks.Club: https://github.com/DataTalksClub/llm-zoomcamp