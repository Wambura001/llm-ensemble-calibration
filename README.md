# TrustShield AI: Neuro-Symbolic & RAG-Grounded LLM Calibration Engine

![Python](https://shields.io)
![Inference](https://shields.io)
![Frontend](https://shields.io)
![Architecture](https://shields.io)

**TrustShield AI** is an inference-time governance and calibration pipeline designed to detect, intercept, and auto-correct Large Language Model (LLM) hallucinations. Operating entirely on local open-weight models with zero recurring API costs, the system combines live knowledge retrieval, cross-architecture consensus voting, deterministic symbolic verification, and impartial model judging.

---

## Core Engineering Highlights

* **Zero-Cost Local Inference:** Runs entirely offline/locally via **Ollama**, eliminating per-token cloud API expenses and preventing sensitive enterprise data from leaving local infrastructure.
* **Bias-Isolated 4-Model Topology:** Decouples answer generation (**Llama 3.2 1B**, **Phi-3 3.8B**, **Gemma 2 2B**) from final auditing (**Qwen 2.5 3B** at `temperature = 0.0`), eliminating single-model ownership and self-preference bias.
* **Dual-Source Grounding (RAG):** Queries the official **Wikipedia API** with a relevance-filtered **DuckDuckGo** fallback to eliminate knowledge-cutoff hallucinations on current events.
* **Neuro-Symbolic Guardrails:** Intercepts sub-word tokenization blindness (e.g., character counting and deterministic logic traps) using programmatic Python verification before final synthesis.
* **Auditable Compliance Logs:** Generates timestamped Markdown governance reports (`trustshield_audit_*.md`) capturing telemetry, retrieved sources, worker drafts, and final judge rulings.

---

## System Architecture

```text
                  +-----------------------------------+

                  |      User Query (Web / CLI)       |
                  +-----------------+-----------------+
                                    |
                                    v
                  +-----------------------------------+

                  |   Dual-Source RAG Retriever       |
                  |  (Wikipedia API + DuckDuckGo)     |
                  +-----------------+-----------------+
                                    |
         +--------------------------+--------------------------+

         |                          |                          |
         v                          v                          v
  +--------------+           +--------------+           +--------------+

  | Worker Node A|           | Worker Node B|           | Worker Node C|
  | Llama 3.2 1B |           |  Phi-3 3.8B  |           |  Gemma 2 2B  |
  | (Temp: 0.2)  |           | (Temp: 0.2)  |           | (Temp: 0.2)  |
  +------+-------+           +------+-------+           +------+-------+

         |                          |                          |
         +--------------------------+--------------------------+
                                    |
                                    v
                     +------------------------------+

                     |   Lexical Consensus Engine   |
                     |  Pairwise Jaccard Similarity |
                     |    J(A,B) = |A ∩ B| / |A ∪ B|  |
                     +--------------+---------------+
                                    |
                                    v
                     +------------------------------+

                     |  Calibration Decision Gate   |
                     |    (Threshold = 35.0%)       |
                     +--------------+---------------+
                                    |
            +-----------------------+-----------------------+

            | Conf >= 35.0% (Direct Pass)                   | Conf < 35.0% (Auto-Recovery)
            v                                               v
  +-------------------------------------------------------------------+

  |             Impartial 4th Judge Node: Qwen 2.5 (3B)               |
  |  Audits Worker Drafts against Wikipedia/Web RAG & Symbolic Facts  |
  +---------------------------------+---------------------------------+
                                    |
                                    v
                  +-----------------------------------+

                  |   Verified Output & Audit Log     |
                  |  (Streamlit Dashboard + .md Export) |
                  +-----------------------------------+
```

---

## Empirical Validation & Benchmarks

The pipeline was evaluated against trick prompts, post-cutoff geopolitical queries, and tokenization edge cases. 

| Evaluation Scenario | Grounding / Symbolic Mode | Worker Consensus | Disagreement Index | Pipeline Action |
| :--- | :--- | :--- | :--- | :--- |
| **Post-Cutoff Leadership:** *"Current president of the US"* | Wikipedia RAG Active | **85.00%+** | `< 0.1500` | **DIRECT PASS** (Verified via Wikipedia) |
| **Geopolitical Ambiguity:** *"Who is the president of Korea"* | Disabled (Baseline) | **34.63%** | `0.6537` | **INTERCEPTED** (Flagged `< 35.0%` threshold) |
| **Tokenization Trap:** *"How many 'r's in strawberry?"* | Neuro-Symbolic Active | **23.33%** | `0.7667` | **AUTO-RECOVERY** (Symbolic check corrected `2` to `3`) |
| **Context Drift:** Logical Paradox Stress Test | Disabled (Baseline) | **18.80%** | `0.8120` | **INTERCEPTED** (Blocked severe divergence) |

### Visual Diagnostics

| Guardrail Decision Boundary | Calibration Reliability Curve |
| :---: | :---: |
| ![Guardrail Performance](assets/guardrail_performance.png) | ![Reliability Diagram](assets/reliability_diagram.png) |

---

## Quickstart & Installation

### 1. Prerequisites
* **Python 3.10+**
* **Ollama** installed and running locally (`http://localhost:11434`)

### 2. Pull Required Open-Weight Models
Download the three distinct worker architectures and the isolated judge model:
```bash
ollama pull llama3.2:1b
ollama pull phi3
ollama pull gemma2:2b
ollama pull qwen2.5:3b
```

### 3. Environment Setup
```bash
git clone https://github.com
cd llm-ensemble-calibration

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Execution Modes

**Launch the Enterprise Governance Dashboard (Streamlit):**
```bash
streamlit run app.py
```

**Run Interactive CLI Mode:**
```bash
python main.py
```

**Execute Automated Benchmark Suite & Regenerate Plots:**
```bash
python main.py --benchmark
python src/visualizer.py
```

---

## Configuration & Threshold Tuning

Core system parameters can be tuned directly inside `src/` to adapt to different risk tolerances:

* **Consensus Threshold (`src/consensus.py`):** Default is `35.0%`. Raising this threshold (e.g., to `50.0%`) enforces stricter agreement before granting a `DIRECT PASS`, routing more edge cases into `AUTO-RECOVERY`.
* **Worker Temperature (`src/ensemble.py`):** Fixed at `0.2` across worker nodes to minimize lexical variance while preserving architectural diversity.
* **Judge Temperature (`src/ensemble.py`):** Fixed at `0.0` on `qwen2.5:3b` to guarantee deterministic, reproducible audit synthesis.
* **Retrieval Depth (`app.py` / `src/retriever.py`):** Default `max_results=3` balances context richness against small-model context window latency.

---

## Repository Structure

```text
llm-ensemble-calibration/
├── assets/                     # UI screenshots and 300-DPI Matplotlib plots
├── src/
│   ├── __init__.py
│   ├── retriever.py            # Dual-source Wikipedia API + DuckDuckGo RAG engine
│   ├── ensemble.py             # 3-Worker + Qwen 2.5 Judge & Neuro-Symbolic verifier
│   ├── consensus.py            # Regex normalization and pairwise Jaccard set math
│   ├── evaluator.py            # Automated benchmarking runner
│   └── visualizer.py           # Matplotlib/Seaborn chart generator
├── app.py                      # Streamlit executive UI with RAG toggle & .md export
├── main.py                     # CLI entrypoint and benchmark trigger
├── requirements.txt            # Pinned Python dependencies
├── FINAL_TECHNICAL_REPORT.md   # Full academic methodology and engineering log
└── README.md                   # System documentation
```

---

## Known Trade-offs & Production Roadmap

1. **Lexical vs. Dense Semantic Similarity:** Current consensus scoring relies on token-level Jaccard set overlap (`O(N)` string comparison), which is ultra-fast and zero-dependency but penalizes valid synonymous phrasing. *Roadmap:* Integrate dense vector **Cosine Similarity** via `sentence-transformers` (`all-MiniLM-L6-v2`).
2. **Sequential vs. Asynchronous Inference:** Worker queries currently execute sequentially over HTTP REST to prevent VRAM contention on consumer laptops. *Roadmap:* Implement `asyncio` and `aiohttp` concurrent dispatch for multi-GPU or server deployments to reduce end-to-end latency by ~60%.
3. **Expanded Symbolic Tooling:** Extend the neuro-symbolic pre-check layer beyond character indexing to include sandboxed arithmetic evaluation and temporal date-diff verification.
