# Mini Wikipedia RAG Assistant

A **retrieval-augmented generation (RAG)** system that answers general knowledge questions by searching a Wikipedia-based passage corpus and generating grounded, cited answers. Built as the capstone project for the **LLM Zoomcamp 2026** course by DataTalks.Club.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic" />
</p>

## Problem

General knowledge questions are quick to ask but slow to verify by hand, especially when the answer is buried inside a longer article.

This project builds an assistant that answers a question using **only information retrieved from a fixed corpus** of Wikipedia passages, rather than relying purely on the model's own memorized knowledge. The system is designed to be transparent about what it actually knows:

- It **retrieves** the passages it believes are relevant
- It **generates** an answer grounded in that context
- It says **"I don't know"** when the context doesn't support an answer

A particular focus of this project is **evaluation**. Two separate evaluation methods are used for retrieval quality, and their disagreement is investigated and explained rather than ignored — a mismatch between metrics is often more informative than either metric alone.

## Data

The knowledge base and evaluation set both come from one public, purpose-built dataset:

- Hugging Face dataset: [**rag-datasets/rag-mini-wikipedia**](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia)

| Part | Config / Split | Size | Role |
|---|---|---|---|
| Text corpus | `text-corpus` / `passages` | **3,200** passages (~316 chars avg) | Knowledge base |
| Question-answer pairs | `question-answer` / `test` | **918** pairs | Evaluation ground truth |

The two parts are **not linked by an explicit shared ID**. This was confirmed by manually sampling several question-answer pairs and searching the corpus for the answer text, which located a directly relevant passage each time.

Since corpus passages are already short, self-contained paragraphs, **no additional chunking was applied**.

> Note: the questions and answers are used only to *evaluate* the system — never to build the knowledge base itself.

## How it works

```mermaid
flowchart TD
    A["rag-mini-wikipedia corpus<br/>(3,200 passages)"] --> B["Embed locally<br/>(sentence-transformers)"]
    B --> C["minsearch<br/>Vector Index"]

    D["User question"] --> E["Embed question"]
    E --> F["Search vector index"]
    C --> F
    F --> G["Top-k retrieved passages"]

    G --> H["Build prompt<br/>(question + context)"]
    D --> H
    H --> I["LLM<br/>(gpt-4.1-mini)"]
    I --> J["Generated answer"]
```

1. **Ingestion** — the corpus is loaded from Hugging Face and embedded with a **local** `sentence-transformers` model. No API calls, no cost.
2. **Indexing** — embeddings are loaded into a `minsearch` vector index, making the corpus searchable by **meaning**, not just keywords.
3. **Retrieval** — an incoming question is embedded the same way, and the index returns the most relevant passages.
4. **Generation** — retrieved passages and the question are combined into a prompt and sent to an LLM, instructed to answer **only from context** or say it doesn't know.

## Evaluation

Evaluation is split into two parts, mirroring the retrieval-then-generation structure of the system itself.

### Retrieval evaluation

**Method 1 — Hit Rate and MRR (substring matching).** For each evaluable question, the top-5 retrieved passages were checked for whether the ground-truth answer text appeared inside them. Very short or generic answers (e.g. "yes," "eggs") produce unreliable matches, so those questions were excluded — leaving **380 of 918** questions.

- **Hit Rate: 0.429**
- **MRR: 0.343**

**A known limitation, investigated directly.** Substring matching only catches exact wording, producing:
- **False positives** — a common short answer appearing in an unrelated passage by coincidence
- **False negatives** — the correct passage was retrieved, but the answer was paraphrased, not quoted verbatim

One concrete example: for a question about Anders Celsius's original thermometer scale, the retrieved passage stated the fact **word-for-word**, but the ground-truth answer was phrased as "Yes it had" — which never appears as a substring in the passage. Recorded as a miss, despite retrieval working correctly.

**Method 2 — LLM-as-judge review of the misses.** To measure how much this was affecting the numbers, **40 questions** were sampled from the 217 recorded misses. For each, the actual retrieved passages were shown to an LLM judge, asked whether *any* of them contained the needed information, regardless of wording.

- **27 of 40 (67.5%)** were judged relevant
- Extrapolated across all misses: a **corrected Hit Rate of ~81%**
- This closely matches the **81.9% Hit Rate** from the same retrieval approach in Module 4 coursework (a different, ID-based dataset)

This consistency suggests real retrieval quality is considerably better than the raw substring-based Hit Rate alone suggests.

### LLM (answer) evaluation

A separate **40-question sample** was run through the full pipeline, and each generated answer was judged against the ground-truth answer by a **second LLM** — a different model from the one used for generation, to reduce self-preference bias.

- **Good: 34 of 40 (85%)**
- **Bad: 6 of 40 (15%)**

Each failure was read individually, not just counted:

- **2** genuine retrieval failures — nothing relevant found, system correctly said "I don't know"
- **1** partial retrieval failure — related but not directly relevant passages retrieved
- **1** pronoun-loss case — the correct passage was retrieved, but it referred to the answer only as "he," with the name given in a different, unretrieved sentence
- **1** likely ground-truth quality issue — the model's answer was accurate, but the dataset's reference answer was an oddly specific statistic
- **1** genuine generation imprecision — the model generalized a specific list into a vaguer summary

**A related finding on groundedness.** During manual testing, "who was the first president of America" was answered correctly — but the corpus was checked, and **none** of the retrieved passages actually state this fact directly. The correct answer came from the model's **own training knowledge**, not the retrieved context, despite being instructed otherwise. A concrete reminder that a correct answer doesn't guarantee groundedness.

## Monitoring

User feedback is collected directly through the notebook interface: after each answer is generated, the user is asked whether it was helpful (**y/n**), and the result is logged to `feedback.csv` in the project root, along with the question, the generated answer, and a timestamp.

```mermaid
flowchart TD
    A["User asks a question"] --> B["rag() generates answer"]
    B --> C["Answer shown to user"]
    C --> D{"User feedback: y / n"}
    D --> E["log_feedback()"]
    E --> F["feedback.csv"]
    F --> G["Feedback summary<br/>good vs bad counts"]
```

The logged feedback can be summarized at any time into a simple **good vs. bad** breakdown:

![Feedback Dashboard](monitoring/feedback_dashboard.png)

This is intentionally lightweight — a CSV log and a plotted summary — rather than a full dashboard tool like Grafana, since the priority for this version was depth of evaluation over monitoring infrastructure. The CSV format also makes it easy to extend later (e.g. plugging into a real dashboard) without changing how feedback is collected.

## Interface

The system runs through the Jupyter notebook in `notebooks/`, which walks through ingestion, retrieval, generation, and evaluation in order, and can be used to ask new questions interactively.

## Project structure

```
Mini-Wikipedia-Rag-Assistant/
  ingestion/               Scripts for loading and embedding the corpus
  rag/                     Core retrieval and generation logic
  eval/                    Evaluation scripts (retrieval and LLM-as-judge)
  monitoring/              Feedback log and dashboard chart
  notebooks/               Interface for running and testing the assistant
  requirements.txt
  README.md
  .env                     Local environment variables (not tracked in git)
```

## Setup

**Requirements:** Python 3.10+, an OpenAI API key

1. Clone this repository:
   ```
   git clone https://github.com/haneens5905/Mini-Wikipedia-Rag-Assistant.git
   cd Mini-Wikipedia-Rag-Assistant
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your-key-here
   ```

4. Open the notebook in `notebooks/` and run it in order. The dataset **downloads automatically** on first run — no manual data setup needed.

## Technologies

- **Python**
- **Hugging Face `datasets`** — loading the corpus and evaluation set
- **`sentence-transformers`** — local, cost-free embeddings
- **`minsearch`** — vector index
- **OpenAI API (Responses API)** — answer generation and LLM-as-judge evaluation
- **pandas** — evaluation result analysis

## Status

This version covers the core project requirements: a working retrieval and generation flow, two forms of retrieval evaluation, LLM-based answer evaluation with individually reviewed failure cases, and a notebook interface. **Monitoring and containerization are still under consideration** and may be added if time allows.

## Acknowledgements

Built as part of the **LLM Zoomcamp 2026** course by DataTalks.Club: https://github.com/DataTalksClub/llm-zoomcamp

Dataset: [rag-datasets/rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia)