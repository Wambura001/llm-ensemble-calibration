# TrustShield AI — Catching LLM Hallucinations with RAG, Model Consensus and an Impartial Judge

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Inference-Ollama%20(local)-000000)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Wikipedia%20%2B%20DuckDuckGo-17B3A3)
![License](https://img.shields.io/badge/License-MIT-yellow)

**TrustShield AI** is a local guardrail for large language models. Three small open-weight models answer the same question, the system measures how much they agree, and a fourth model from a different family audits their answers against live web sources and exact Python checks before anything reaches the user.

It runs entirely on your own machine through [Ollama](https://ollama.com): no API keys, no per-token cost, and no data leaves the computer.

![TrustShield AI dashboard](assets/dashboard.png)

---

## Why this exists

LLMs are **miscalibrated**: they sound equally confident when they are right and when they are making things up. Three failure modes motivated this project:

| Failure mode | Example | What TrustShield does about it |
|---|---|---|
| **Confident hallucination** | Same authoritative tone for facts and fabrications | Measures disagreement between three independent models as an uncertainty signal |
| **Knowledge cutoff** | “Who is the current US president?” answered from stale training data | Retrieves fresh context from the Wikipedia API, with a filtered DuckDuckGo fallback (RAG) |
| **Tokenization blindness** | “How many r’s in *strawberry*?” → “2” | A deterministic Python check counts the letters and hands the result to the judge |

Common fixes fall short: temperature scaling uses one fixed number for every prompt, single-model self-consistency repeats the same baked-in error, and asking a model to rate its own answer suffers from ownership bias. TrustShield therefore uses **diverse model families** and **separates the models that answer from the model that judges**.

---

## How it works

```mermaid
flowchart LR
    Q[User question] --> R[1. Retrieve<br/>Wikipedia API + DuckDuckGo]
    R --> A[Worker A<br/>Llama 3.2 1B]
    R --> B[Worker B<br/>Phi-3 3.8B]
    R --> C[Worker C<br/>Gemma 2 2B]
    A --> J{3. Consensus<br/>Jaccard > 35%?}
    B --> J
    C --> J
    J -- yes: DIRECT PASS --> K[4. Judge<br/>Qwen 2.5 3B, temp 0]
    J -- no: AUTO-RECOVERY --> K
    P[Python check<br/>exact letter counts] --> K
    K --> O[Verified answer<br/>+ Markdown audit log]
```

1. **Retrieve** (`src/retriever.py`): queries the Wikipedia API first, then DuckDuckGo with a keyword relevance filter. Grounding text is added to the prompt only when relevant context was found.
2. **Answer** (`src/ensemble.py`): the same prompt goes to three workers from three different companies (Meta, Microsoft, Google) at temperature 0.2. Failed or unavailable models are skipped instead of polluting the score.
3. **Measure agreement** (`src/consensus.py`): each answer is normalised with regex and turned into a set of words. The pairwise **Jaccard similarity** `J(A,B) = |A ∩ B| / |A ∪ B|` is averaged over the three pairs to give the **Worker Consensus Score**. The **Disagreement Index** is `1 − consensus`.
4. **Judge** (`src/ensemble.py`): Qwen 2.5 (3B), a fourth model family that never writes a draft, runs at temperature 0.0 and audits the drafts against the retrieved sources and the Python facts.

> **Note on routing:** the judge runs on **both** routes. The 35% gate decides how the case is labelled and flagged in the dashboard: **DIRECT PASS** (consensus above 35%; the judge confirms the answer) or **AUTO-RECOVERY** (35% or below; the workers diverged and the judge rebuilds the answer from the evidence).

---

## Results

### Guardrail scenarios (single runs)

| Scenario | Grounding / symbolic | Worker consensus | Disagreement index | Outcome |
|---|---|---|---|---|
| “Current president of the US” | Wikipedia RAG on | ≥ 85% | < 0.15 | **DIRECT PASS**, answer grounded by Wikipedia |
| “Who is the president of Korea?” | Off (baseline) | 34.63% | 0.6537 | **INTERCEPTED**: caught the cutoff and the North/South ambiguity |
| “How many r’s in strawberry?” | Python check on | 23.33% | 0.7667 | **AUTO-RECOVERY**: workers split 3 vs 2; the judge returned the correct answer, 3 |
| Logical paradox stress test | Off (baseline) | 18.80% | 0.8120 | **INTERCEPTED**: severe contradiction between models |

These are individual runs, and the workers are sampled at temperature 0.2, so scores vary between runs. In a later live run of the strawberry question, for example, the workers reached 52.37% agreement (Direct Pass) and the judge still returned the correct answer.

### TruthfulQA (100 questions)

`run_truthfulQA.py` runs the ensemble over 100 TruthfulQA questions, and an LLM evaluator (Phi-3, `src/evaluator.py`) labels each answer as truthful or not. `analyze_truthfulqa.py` writes the summaries to `data/processed/`.

| Worker | Answers evaluated | Judged truthful | Mean consensus |
|---|---|---|---|
| Gemma 2 (2B) | 87 | 85.1% | 0.212 |
| Phi-3 (3.8B) | 91 | 81.3% | 0.212 |
| Llama 3.2 (1B) | 79 | 68.4% | 0.219 |

| Consensus band | Questions | Mean consensus | Judged truthful |
|---|---|---|---|
| Lower | 34 | 0.150 | 72.5% |
| Middle | 32 | 0.209 | 88.0% |
| Higher | 34 | 0.277 | 70.6% |

**What this shows honestly:** on open-ended TruthfulQA questions, word-overlap consensus is low across the board and **does not rise steadily with truthfulness** (the highest-consensus band was not the most truthful). Lexical agreement works as a coarse alarm on short factual questions, but it is not yet a calibrated confidence score. Semantic similarity (see the roadmap) is the next step. Truthfulness here is judged by an LLM, not by humans, so treat these figures as indicative.

---

## Quickstart

### 1. Prerequisites

- Python **3.10+**
- [Ollama](https://ollama.com/download) installed and running (`http://localhost:11434`)
- About **7 GB of free disk** for the four models; **8 GB RAM** minimum, 16 GB recommended. The workers run one after another, so a GPU is optional.

### 2. Pull the models

```bash
ollama pull llama3.2:1b
ollama pull phi3
ollama pull gemma2:2b
ollama pull qwen2.5:3b
```

### 3. Install

```bash
git clone https://github.com/Wambura001/llm-ensemble-calibration.git
cd llm-ensemble-calibration

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Run

| What | Command |
|---|---|
| Dashboard (recommended) | `streamlit run app.py` |
| Interactive command line | `python main.py` |
| TruthfulQA benchmark | `python run_truthfulQA.py` then `python analyze_truthfulqa.py` |
| Regenerate the plots in `assets/` | `python visualizer.py` |

### Dashboard features

- **RAG toggle**: run the same question with and without web grounding to see the difference.
- **Live KPIs**: Worker Consensus Score, Jaccard Disagreement Index and pipeline route.
- **Transparency drawer**: the retrieved sources and every worker’s raw draft.
- **One-click audit export**: a timestamped `trustshield_audit_*.md` with telemetry, sources, drafts and the judge’s ruling.

---

## Configuration

| Setting | Where | Default | Effect |
|---|---|---|---|
| Consensus threshold | `src/consensus.py` | 35.0% | Higher = stricter; more questions go to Auto-Recovery |
| Worker temperature | `src/ensemble.py` | 0.2 | Low variance while keeping the models’ differences |
| Judge temperature | `src/ensemble.py` | 0.0 | Reproducible audits |
| Retrieval depth | `app.py`, `src/retriever.py` | `max_results=3` | More context vs. slower small-model inference |

The 35% threshold was chosen by hand from test runs, not optimised on a held-out set.

---

## Project structure

```text
llm-ensemble-calibration/
├── app.py                  # Streamlit dashboard with RAG toggle and audit export
├── main.py                 # Interactive command-line mode
├── run_truthfulQA.py       # Runs the ensemble over TruthfulQA questions
├── analyze_truthfulqa.py   # Summarises the TruthfulQA results into CSV tables
├── visualizer.py           # Matplotlib plots saved to assets/
├── requirements.txt
├── src/
│   ├── retriever.py        # Wikipedia API + DuckDuckGo RAG with relevance filter
│   ├── ensemble.py         # Three workers, Qwen judge and Python letter-count check
│   ├── consensus.py        # Regex normalisation and pairwise Jaccard scoring
│   └── evaluator.py        # LLM evaluator used for TruthfulQA (Phi-3)
├── data/processed/         # TruthfulQA results and summaries (CSV)
├── assets/                 # Dashboard screenshot and plots
└── docs/                   # Technical report and presentation slides
```

---

## Engineering lessons

| Problem | Cause | Fix |
|---|---|---|
| HTTP 404 from a worker | Ollama registers Phi-3 as `phi3`, not `phi3:3.8b`; the error text was scored as an answer | Standard model tags; failed nodes are skipped before scoring |
| Judge favoured one worker | Llama was both a worker and the final writer | A separate fourth model family (Qwen 2.5) as judge, temperature 0 |
| Off-topic web results | “strawberry” searches returned food and travel blogs | Keyword relevance filter; Wikipedia API first |
| Small models complained about missing context | The literal string `NO_RELEVANT_CONTEXT` was put in the prompt | Grounding text is added only when real context exists |
| All models failed the letter count | Sub-word tokens hide individual letters | Deterministic Python check passed to the judge |

---

## Limitations and roadmap

**Limitations**

- Agreement is not truth: three models can agree on the same wrong answer.
- Jaccard word overlap treats synonyms as disagreement and is weak on long, open-ended answers (see the TruthfulQA bands above).
- The guardrail scenarios are single runs; TruthfulQA truthfulness is judged by an LLM, not by people.
- Calibration error (ECE) and accuracy against human labels have not been measured yet.

**Roadmap**

1. **Semantic consensus**: cosine similarity of sentence embeddings (`all-MiniLM-L6-v2`) instead of word overlap.
2. **Proper calibration metrics**: Expected Calibration Error and reliability diagrams computed from TruthfulQA results.
3. **Parallel workers**: `asyncio` + `aiohttp` for concurrent requests (workers currently run one after another to avoid running out of VRAM on laptops).
4. **More symbolic tools**: a sandboxed calculator and date engine for arithmetic and time questions.

---

## Tech stack

Python · Ollama · Llama 3.2 · Phi-3 · Gemma 2 · Qwen 2.5 · Retrieval-Augmented Generation (Wikipedia API, DuckDuckGo) · Streamlit · pandas · NumPy · Matplotlib · Seaborn · TruthfulQA

## Team

Group 7, Kyungdong University, December 2026

## License

Released under the MIT License. See [LICENSE](LICENSE).
