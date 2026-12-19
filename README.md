# Hybrid RAG & Fine-Tuning for Customer Support

An end-to-end machine learning workflow comparing three progressively enhanced customer support generation systems built on open-source LLMs:

1. **Baseline Model** — Deterministic inference with a pre-trained instruction model (`Qwen/Qwen2.5-3B-Instruct`).
2. **Solution V1 (Naive RAG)** — Retrieval-assisted generation using `sentence-transformers/all-MiniLM-L6-v2` embeddings and ChromaDB over corporate Standard Operating Procedures (SOPs).
3. **Solution V2 (Hybrid RAG)** — QLoRA fine-tuned intent router (`./intent_lora_best`) integrated with scoped ChromaDB retrieval and SOP-grounded response synthesis.

---

## Business Problem & Architecture

General-purpose LLMs often hallucinate refund windows, invent policies, or misclassify messy/sarcastic customer queries. Naive semantic retrieval helps ground responses, but raw similarity search can still pull irrelevant SOPs when queries are ambiguous. Solution V2 addresses this by extracting structured JSON (`intent`, `category`) first and routing retrieval with those signals.

```text
Customer Query
   ├── Baseline (R0):  Qwen/Qwen2.5-3B-Instruct ─────────────────────────► Response
   ├── Naive RAG (R1): ChromaDB (all-MiniLM-L6-v2) + Base Model ────────► Grounded Response
   └── Hybrid V2 (R3): QLoRA Intent Router ─► Scoped ChromaDB RAG ─────► Grounded Response
```

---

## Data & Artifacts

* **Instruction-Tuning Dataset:** Derived from `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (cleaned to 1,000–5,000 valid records with normalized lowercase+strip deduplication), transformed into ChatML with strict JSON targets and label masking (`-100`).
* **Retrieval Knowledge Base:** Markdown SOP files (`refund_policy.md`, `shipping_delays.md`, `password_reset.md`, `technical_troubleshooting.md`, `escalation_matrix.md`).
* **Evaluation Splits:** Stratified train/validation/test partitions (with zero prompt overlap verified via set-intersection checks) plus an adversarial test subset filtered via regex for sentiment/hedging cues (e.g., `still`, `never`, `terrible`).
* **Fine-Tuning Artifacts (from NB6):** `Qwen/Qwen2.5-3B-Instruct` with 4-bit NF4 QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "v_proj"]`), `AdamW`, checkpoints (`./intent_lora_best/`, `./intent_lora/`), `training_log.csv`, `training_curves.png`, and `reproducibility.json`.

> Note: Large model weights (`.bin`, `.safetensors`), adapter checkpoints, and persisted vector DB directories are excluded from Git by default; evidence is captured via notebooks, logs, plots, and manifests.

---

## Repository Structure

```text
.
├── README.md
├── Project_Proposal_and_Methodology.pdf
├── Data_Understanding_and_EDA.ipynb
├── Data_Preparation.ipynb
├── Baseline_Model_Evaluation.ipynb
├── RAG_Implementation.ipynb
├── Solution_V1_RAG_Evaluation.ipynb
├── Fine_Tuning_Pipeline.ipynb
├── Solution_V2_FineTuned_RAG_Evaluation.ipynb
├── Comparative_Analysis_Report.pdf
└── sop_docs/
    ├── refund_policy.md
    ├── shipping_delays.md
    ├── password_reset.md
    ├── technical_troubleshooting.md
    └── escalation_matrix.md
```

---

## Evaluation Framework & Metrics

All runs (`R0` Base, `R1` RAG-Only, `R2` LoRA-Only, `R3` Hybrid V2) use consistent seeds, ChatML templates, and deterministic decoding (`do_sample=False`, `temperature=None`) where applicable:

* **Format Adherence Rate (%):** Syntactically valid JSON output from the intent router.
* **Intent Accuracy Rate (%):** Exact-match intent classification on held-out and adversarial slices.
* **ROUGE-1, ROUGE-L, BLEU:** Semantic alignment against SOP-grounded references.
* **Consistency Rate (%):** Stability across repeated deterministic generations.
* **Hallucination Frequency (%):** Rate of policy violations or unsupported claims.

---

## Setup & Usage

1. **Environment:** Python 3.10+ with a CUDA-capable GPU runtime (e.g., Google Colab T4).
2. **Install dependencies:**

   ```bash
   pip install -U torch transformers datasets accelerate peft bitsandbytes \
     sentence-transformers chromadb scikit-learn pandas numpy matplotlib seaborn \
     rouge-score nltk
   ```
3. **Execution order:**
   * **Stage 1–2:** Run EDA and Data Preparation notebooks; verify zero split leakage.
   * **Stage 3:** Run Baseline Evaluation, RAG Implementation (build `./chroma_db`), and Solution V1 Evaluation.
   * **Stage 4:** Run Fine-Tuning Pipeline (archive `./intent_lora_artifacts.zip` / Drive backup), Solution V2 Evaluation, and compile the Comparative Analysis Report.

---
