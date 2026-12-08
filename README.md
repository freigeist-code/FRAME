# FRAME
### Forensic Rhetorical and Argumentative Multi-layer Extractor

*A frame structures what the viewer sees without determining what they conclude.*

**Live demo:** [huggingface.co/spaces/freigeist-code/FRAME](https://huggingface.co/spaces/freigeist-code/FRAME)
**Model weights:** [huggingface.co/freigeist-code/FRAME-models](https://huggingface.co/freigeist-code/FRAME-models)

---

## Overview

FRAME is a three-layer NLP pipeline for surfacing candidate rhetorical techniques, logical fallacy patterns, and internal tensions in argumentative text. It was developed as a Master's thesis project (2026).

FRAME operates at the **Data** and **Information** layers of the DIKW (Data–Information–Knowledge–Wisdom) hierarchy. The system flags candidate patterns; it does not determine whether those patterns constitute manipulation or invalid reasoning in context. That judgment belongs to the reader.

---

## Architecture

```
Input text
    |
    +---> Layer 1: Rhetorical Technique Detection
    |         DistilBERT multi-label classifier
    |         SemEval 2020 Task 11 fine-tune
    |         14 technique categories, T=0.30
    |
    +---> Layer 2: Logical Fallacy Classification
    |         DistilBERT single-label classifier
    |         LOGIC dataset fine-tune
    |         13 fallacy categories, abstain T=0.45
    |
    +---> Layer 3: Potential Tension Detection
              Semantic similarity: all-MiniLM-L6-v2 (sim >= 0.20)
              NLI scoring: roberta-large-mnli (contra >= 0.55)
              Sentence-pair contradiction flagging
```

---

## Layer 1: Rhetorical Technique Detection

Fine-tunes DistilBERT (Sanh et al., 2019) as a multi-label classifier on the **SemEval 2020 Task 11** dataset (da San Martino et al., 2020), which provides span-level rhetorical technique annotations across 371 news articles.

**14 technique categories** (SemEval 2020 Task 11 taxonomy):
- Loaded Language
- Name-Calling / Labeling
- Repetition
- Doubt
- Exaggeration / Minimization
- Appeal to Fear / Prejudice
- Flag-Waving
- Causal Oversimplification
- Appeal to Authority
- Slogans
- Whataboutism / Straw Man / Red Herring
- Black-and-White Fallacy
- Thought-Terminating Clichés
- Bandwagon / Reductio ad Hitlerum

**Model:** DistilBERT base uncased + linear pre-classifier (768→768) + dropout (0.1) + multi-label classifier (768→14). BCE with logit loss, positive-class weighting for class imbalance.

**Validation performance:** micro-F1 = 0.4143 (article-level split; ~15% of articles held out with zero sentence overlap to training set).

**Checkpoint:** `best_model_article_split.pt`

---

## Layer 2: Logical Fallacy Classification

Fine-tunes DistilBERT (Sanh et al., 2019) as a single-label classifier on the **LOGIC dataset** (Jin et al., 2022), which provides sentence-level logical fallacy annotations across 13 categories.

**13 fallacy categories** (LOGIC dataset taxonomy):
- Ad Hominem
- Ad Populum
- Appeal to Emotion
- Circular Reasoning
- Equivocation
- Fallacy of Credibility
- Fallacy of Extension
- Fallacy of Logic
- Fallacy of Relevance
- False Causality
- False Dilemma
- Faulty Generalization
- Intentional

**Model:** DistilBERT base uncased + linear pre-classifier (768→768) + dropout (0.1) + classifier (768→13). Cross-entropy loss. Abstain threshold T = 0.45: sentences below maximum class confidence receive no label rather than a low-confidence assignment.

**Test performance:** macro-F1 = 0.5599 (LOGIC held-out test set). Majority-class baseline macro-F1 = 0.0260 — a 21.5× improvement. Macro-averaging is the primary metric because the LOGIC corpus is class-imbalanced and FRAME aims to surface candidates across all fallacy types.

**Checkpoint:** `best_model.pt`

---

## Layer 3: Potential Tension Detection

A two-step pipeline requiring no fine-tuning, using publicly available models.

**Step 1; Similarity filtering:** Sentences are encoded with **all-MiniLM-L6-v2** (Reimers & Gurevych, 2019) and cosine similarity is computed pairwise. Only sentence pairs with similarity ≥ 0.20 proceed to NLI scoring, ensuring topical relevance.

**Step 2; NLI scoring:** Candidate pairs are scored by **roberta-large-mnli** (Liu et al., 2019; Williams et al., 2018). Pairs where the CONTRADICTION class probability exceeds 0.55 are flagged as potential tensions and returned with confidence and similarity scores.

**Evaluation:** Precision = 1.00, Recall = 1.00 on a curated 4-pair evaluation set with known internal contradictions. This is a proof-of-concept evaluation; no large-scale labeled corpus for document-level contradiction detection is publicly available.

---

## Interface

Built with [Gradio](https://gradio.app/). The interface uses a custom parchment aesthetic (EB Garamond, CSS custom properties) with a dark mode toggle. Output is organized in three tabs (L1, L2, L3) with a summary bar. The methodology accordion provides in-app documentation of thresholds, datasets, and the DIKW boundary.

Non-authoritative language is used throughout: "surfaces," "flags," "candidate," "review recommended"

---

## Repository Structure

```
app.py              # Main Gradio application (all three layers)
requirements.txt    # Python dependencies
README.md           # This file
```

Model weights are hosted separately at [freigeist-code/FRAME-models](https://huggingface.co/freigeist-code/FRAME-models) and downloaded at runtime via `huggingface_hub`.

---

## Running Locally

```bash
git clone https://github.com/freigeist-code/FRAME.git
cd FRAME
pip install -r requirements.txt
python app.py
```

The app will download model weights from HuggingFace Hub on first run (~1.5 GB total including roberta-large-mnli). Subsequent runs use the local cache.

---

## Citations

**SemEval 2020 Task 11 (Layer 1 training data):**
> da San Martino, G., Barrón-Cedeño, A., Wachsmuth, H., Petrov, R., & Nakov, P. (2020). SemEval-2020 Task 11: Detection of Propaganda Techniques in News Articles. *Proceedings of the 14th International Workshop on Semantic Evaluation (SemEval-2020)*, 1377–1414. https://doi.org/10.18653/v1/2020.semeval-1.186

**LOGIC Dataset (Layer 2 training data):**
> Jin, Z., Lalwani, A., Vaidhya, T., Shen, X., Hou, Y., Shang, Z., Sachan, M., Mihalcea, R., & Schölkopf, B. (2022). Logical Fallacy Detection. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 7180–7198. https://doi.org/10.18653/v1/2022.findings-emnlp.532

**DistilBERT (L1 and L2 base model):**
> Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*. https://arxiv.org/abs/1910.01108

**RoBERTa / roberta-large-mnli (Layer 3 NLI model):**
> Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv preprint arXiv:1907.11692*. https://arxiv.org/abs/1907.11692

**MultiNLI (MNLI fine-tuning corpus for roberta-large-mnli):**
> Williams, A., Nangia, N., & Bowman, S. R. (2018). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. *Proceedings of NAACL-HLT 2018*, 1112–1122. https://doi.org/10.18653/v1/N18-1101

**Sentence Transformers / all-MiniLM-L6-v2 (Layer 3 similarity model):**
> Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *Proceedings of EMNLP-IJCNLP 2019*, 3982–3992. https://doi.org/10.18653/v1/D19-1410

---

## License

MIT

---

*Developed as a Master's project, 2026.*
