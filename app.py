import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import gradio as gr
import spaces
from huggingface_hub import hf_hub_download
from transformers import (
    DistilBertConfig,
    DistilBertModel,
    DistilBertTokenizerFast,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from sentence_transformers import SentenceTransformer
from nltk.tokenize import sent_tokenize
import nltk

warnings.filterwarnings("ignore")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Constants ─────────────────────────────────────────────────────────────────

HF_REPO = "freigeist-code/FRAME-models"

L1_MODEL_NAME  = "distilbert-base-uncased"
L1_THRESHOLD   = 0.30
L1_NUM_LABELS  = 14

L1_TECHNIQUE_NAMES = [
    "Loaded_Language", "Name_Calling,Labeling", "Repetition", "Doubt",
    "Exaggeration,Minimisation", "Appeal_to_fear-prejudice", "Flag-Waving",
    "Causal_Oversimplification", "Appeal_to_Authority", "Slogans",
    "Whataboutism,Straw_Men,Red_Herring", "Black-and-White_Fallacy",
    "Thought-terminating_Cliches", "Bandwagon,Reductio_ad_hitlerum",
]
assert len(L1_TECHNIQUE_NAMES) == L1_NUM_LABELS

L2_MODEL_NAME          = "distilbert-base-uncased"
L2_INFERENCE_THRESHOLD = 0.45
L2_NUM_CLASSES         = 13

L2_FALLACY_NAMES = [
    "ad hominem", "ad populum", "appeal to emotion", "circular reasoning",
    "equivocation", "fallacy of credibility", "fallacy of extension",
    "fallacy of logic", "fallacy of relevance", "false causality",
    "false dilemma", "faulty generalization", "intentional",
]
assert len(L2_FALLACY_NAMES) == L2_NUM_CLASSES

L3_NLI_MODEL        = "roberta-large-mnli"
L3_SIMILARITY_MODEL = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD    = 0.20
CONTRADICTION_THRESHOLD = 0.55

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model definitions ─────────────────────────────────────────────────────────

class FrameLayer1Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        config = DistilBertConfig.from_pretrained(L1_MODEL_NAME, output_attentions=False)
        self.distilbert     = DistilBertModel.from_pretrained(L1_MODEL_NAME, config=config)
        self.pre_classifier = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout        = nn.Dropout(0.1)
        self.classifier     = nn.Linear(config.hidden_size, L1_NUM_LABELS)

    def forward(self, input_ids, attention_mask):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls = torch.relu(self.pre_classifier(out.last_hidden_state[:, 0, :]))
        return self.classifier(self.dropout(cls))


class FrameLayer2Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        config = DistilBertConfig.from_pretrained(L2_MODEL_NAME, output_attentions=False)
        self.distilbert     = DistilBertModel.from_pretrained(L2_MODEL_NAME, config=config)
        self.pre_classifier = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout        = nn.Dropout(0.1)
        self.classifier     = nn.Linear(config.hidden_size, L2_NUM_CLASSES)

    def forward(self, input_ids, attention_mask):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls = torch.relu(self.pre_classifier(out.last_hidden_state[:, 0, :]))
        return self.classifier(self.dropout(cls))


def _load_ckpt(model, filename, label):
    print(f"  Downloading {label} from {HF_REPO} ...")
    path = hf_hub_download(repo_id=HF_REPO, filename=filename)
    state = torch.load(path, map_location=DEVICE)
    if "pre_classifier.weight" not in state:
        model.pre_classifier = nn.Identity()
    model.load_state_dict(state, strict=False)
    model.eval().to(DEVICE)
    print(f"    {label} ready")
    return model


# ── Load all models at startup ────────────────────────────────────────────────

print(f"Device: {DEVICE}")
print("Loading Layer 1 ...")
l1_model     = _load_ckpt(FrameLayer1Classifier(), "best_model_article_split.pt", "L1")
l1_tokenizer = DistilBertTokenizerFast.from_pretrained(L1_MODEL_NAME)

print("Loading Layer 2 ...")
l2_model     = _load_ckpt(FrameLayer2Classifier(), "best_model.pt", "L2")
l2_tokenizer = DistilBertTokenizerFast.from_pretrained(L2_MODEL_NAME)

print("Loading Layer 3 NLI model (roberta-large-mnli) ...")
nli_tokenizer = AutoTokenizer.from_pretrained(L3_NLI_MODEL)
nli_model     = AutoModelForSequenceClassification.from_pretrained(L3_NLI_MODEL)
nli_model.eval().to(DEVICE)

label2id          = {v: k for k, v in nli_model.config.id2label.items()}
CONTRADICTION_IDX = label2id["CONTRADICTION"]
print(f"  CONTRADICTION_IDX = {CONTRADICTION_IDX}  (runtime-derived)")

print("Loading Layer 3 sentence embedding model ...")
embed_model = SentenceTransformer(L3_SIMILARITY_MODEL)
print("All models ready.\n")

# ── Color palette and descriptions ───────────────────────────────────────────

TECHNIQUE_COLORS = {
    "Loaded_Language":                    "#FFD700",
    "Name_Calling,Labeling":              "#CD853F",
    "Repetition":                         "#DDA0DD",
    "Doubt":                              "#778899",
    "Exaggeration,Minimisation":          "#F0A500",
    "Appeal_to_fear-prejudice":           "#FF6B6B",
    "Flag-Waving":                        "#87CEEB",
    "Causal_Oversimplification":          "#90EE90",
    "Appeal_to_Authority":                "#98D8C8",
    "Slogans":                            "#E6A817",
    "Whataboutism,Straw_Men,Red_Herring": "#B0C4DE",
    "Black-and-White_Fallacy":            "#FFB6C1",
    "Thought-terminating_Cliches":        "#D2B48C",
    "Bandwagon,Reductio_ad_hitlerum":     "#BC8F8F",
}

TECHNIQUE_DESCS = {
    "Loaded_Language": "Words chosen for strong emotional effect beyond their literal meaning.",
    "Name_Calling,Labeling": "Attaching a negative label to a person or idea to dismiss it.",
    "Repetition": "Deliberate restatement of a phrase or claim to reinforce it.",
    "Doubt": "Questioning credibility or evidence without substantive basis.",
    "Exaggeration,Minimisation": "Presenting something as larger or smaller than evidence supports.",
    "Appeal_to_fear-prejudice": "Using anxiety or existing fears to persuade rather than reasoning.",
    "Flag-Waving": "Appealing to group identity, national pride, or in-group loyalty.",
    "Causal_Oversimplification": "Attributing a complex outcome to a single cause.",
    "Appeal_to_Authority": "Citing an authority figure as evidence without supporting reasoning.",
    "Slogans": "A brief, striking phrase used to promote a position without argumentation.",
    "Whataboutism,Straw_Men,Red_Herring": "Deflecting, misrepresenting, or distracting from the main argument.",
    "Black-and-White_Fallacy": "Presenting only two options when more alternatives exist.",
    "Thought-terminating_Cliches": "A phrase that discourages critical thinking with a pat answer.",
    "Bandwagon,Reductio_ad_hitlerum": "Arguing from popularity, or discrediting by Nazi association.",
}

FALLACY_DESCS = {
    "ad hominem": "Attacking the person rather than the argument.",
    "ad populum": "Arguing something is true because many believe it.",
    "appeal to emotion": "Using emotional manipulation rather than valid reasoning.",
    "circular reasoning": "Using the conclusion as a premise.",
    "equivocation": "Using a term in two different senses within one argument.",
    "fallacy of credibility": "Misusing a source's authority to support a claim.",
    "fallacy of extension": "Distorting a position beyond what was actually claimed.",
    "fallacy of logic": "An error in formal logical structure.",
    "fallacy of relevance": "Using reasoning not relevant to the conclusion.",
    "false causality": "Assuming the first event caused the second.",
    "false dilemma": "Presenting only two options when more exist.",
    "faulty generalization": "Drawing a broad conclusion from insufficient examples.",
    "intentional": "A deliberate rhetorical move that misuses logic to mislead.",
}

L2_ABSTAIN_MSG = "Unable to confidently assign a fallacy type"

# ── Inference ─────────────────────────────────────────────────────────────────

def l1_infer_passage(text, threshold=L1_THRESHOLD, max_len=512):
    sentences = sent_tokenize(text)
    sent_results = []
    for sent in sentences:
        enc = l1_tokenizer(sent, return_tensors="pt", max_length=max_len,
                           truncation=True, padding=True).to(DEVICE)
        with torch.no_grad():
            logits = l1_model(enc["input_ids"], enc["attention_mask"])
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
        detected = [(L1_TECHNIQUE_NAMES[i], float(probs[i]))
                    for i in range(len(probs)) if probs[i] >= threshold]
        detected.sort(key=lambda x: -x[1])
        sent_results.append((sent, detected))
    return sent_results


def l2_infer_passage(text, threshold=L2_INFERENCE_THRESHOLD, max_len=512):
    sentences = sent_tokenize(text)
    results = []
    for sent in sentences:
        enc = l2_tokenizer(sent, return_tensors="pt", max_length=max_len,
                           truncation=True, padding=True).to(DEVICE)
        with torch.no_grad():
            logits = l2_model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        max_idx, max_conf = int(probs.argmax()), float(probs.max())
        if max_conf < threshold:
            results.append((sent, L2_ABSTAIN_MSG, max_conf, True))
        else:
            results.append((sent, L2_FALLACY_NAMES[max_idx], max_conf, False))
    return results


def l3_infer_passage(text, sim_threshold=SIMILARITY_THRESHOLD,
                     contra_threshold=CONTRADICTION_THRESHOLD):
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        return [], False
    embeddings = embed_model.encode(sentences, normalize_embeddings=True)
    sim_matrix = np.dot(embeddings, embeddings.T)
    flagged = []
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            sim = float(sim_matrix[i, j])
            if sim < sim_threshold:
                continue
            enc = nli_tokenizer(sentences[i], sentences[j], return_tensors="pt",
                                truncation=True, max_length=512).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(nli_model(**enc).logits, dim=-1).squeeze().cpu().numpy()
            contra = float(probs[CONTRADICTION_IDX])
            if contra >= contra_threshold:
                flagged.append({
                    "sent_i": sentences[i], "sent_j": sentences[j],
                    "similarity": round(sim, 3), "contradiction": round(contra, 3),
                })
    return flagged, len(flagged) > 0

# ── HTML builders ─────────────────────────────────────────────────────────────

_S = "font-family:var(--fr-font,Georgia,serif);color:var(--fr-text,#1A1710);"
_M = "font-family:var(--fr-font,Georgia,serif);color:var(--fr-muted,#6B5F4A);"


def _excerpt(text, n=72):
    return text[:n].rstrip() + "…" if len(text) > n else text


def build_l1_html(sent_results):
    total = sum(len(d) for _, d in sent_results)
    if total == 0:
        return (
            "<div style='font-family:var(--fr-font,Georgia,serif);font-size:15px;"
            "line-height:1.9;padding:18px;border-radius:6px;"
            "border:1px solid var(--fr-border,#B4AE98);"
            "color:var(--fr-muted,#6B5F4A);font-style:italic;'>"
            "No rhetorical technique patterns detected above the confidence threshold "
            "in this passage.</div>"
        )
    parts = []
    for sent, detected in sent_results:
        sent_esc = sent.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if not detected:
            parts.append(f"<span style='color:var(--fr-text,#1A1710);'>{sent_esc} </span>")
        else:
            p_name, p_conf = detected[0]
            color = TECHNIQUE_COLORS.get(p_name, "#EEEEEE")
            display = p_name.replace("_", " ").replace(",", " / ")
            desc = TECHNIQUE_DESCS.get(p_name, "")
            multi = (f" <sup style='font-size:0.7em'>+{len(detected)-1}</sup>"
                     if len(detected) > 1 else "")
            title_text = (f"{display} - flagged ({p_conf:.0%}). {desc} "
                          f"Candidate instance - review recommended.")
            parts.append(
                f"<span style='background:{color};color:#1A1710;padding:2px 5px;"
                f"border-radius:3px;cursor:help;margin:1px;' title='{title_text}'>"
                f"{sent_esc}{multi}</span> "
            )
    inner = "".join(parts)
    return (
        "<div style='font-family:var(--fr-font,Georgia,serif);font-size:15px;"
        "line-height:1.9;padding:18px;border-radius:6px;"
        "border:1px solid var(--fr-border,#B4AE98);"
        "color:var(--fr-text,#1A1710);'>"
        + inner + "</div>"
    )


def build_l1_findings(sent_results):
    flagged = [(s, d) for s, d in sent_results if d]
    if not flagged:
        return (
            f"<div style='{_M}font-style:italic;font-size:0.9em;"
            f"padding:10px 0;border-top:1px solid var(--fr-border,#B4AE98);margin-top:14px;'>"
            f"No technique candidates flagged above threshold (T=0.30).</div>"
        )
    rows = []
    for sent, detections in flagged:
        pills = "".join(
            f"<span style='display:inline-block;margin:2px 4px 2px 0;"
            f"padding:2px 9px;border-radius:3px;font-size:0.82em;"
            f"background:rgba(107,22,38,0.08);border:1px solid var(--fr-border,#B4AE98);"
            f"color:var(--fr-text,#1A1710);'>"
            f"{name.replace('_',' ')} &nbsp;<b>{conf:.0%}</b></span>"
            for name, conf in sorted(detections, key=lambda x: -x[1])
        )
        rows.append(
            f"<div style='margin-bottom:12px;padding:8px 12px;"
            f"border-left:3px solid var(--fr-border,#B4AE98);'>"
            f"<div style='{_M}font-size:0.82em;font-style:italic;margin-bottom:5px;'>"
            f"&ldquo;{_excerpt(sent)}&rdquo;</div>"
            f"<div style='line-height:2.0;'>{pills}</div>"
            f"</div>"
        )
    return (
        f"<div style='margin-top:18px;padding-top:14px;"
        f"border-top:1px solid var(--fr-border,#B4AE98);'>"
        f"<div style='{_M}font-size:0.78em;text-transform:uppercase;"
        f"letter-spacing:0.09em;margin-bottom:12px;'>Technique candidates</div>"
        + "".join(rows) + "</div>"
    )


def build_l2_html(sent_results):
    has_flag = any(not abstained for _, _, _, abstained in sent_results)
    if not has_flag:
        return (
            "<div style='font-family:var(--fr-font,Georgia,serif);font-size:15px;"
            "line-height:1.9;padding:18px;border-radius:6px;"
            "border:1px solid var(--fr-border,#B4AE98);"
            "color:var(--fr-muted,#6B5F4A);font-style:italic;'>"
            "No logical fallacy patterns detected above the confidence threshold "
            "(T=0.45) in this passage.</div>"
        )
    L2_BASE = "200,100,0"
    parts = []
    for sent, label, conf, abstained in sent_results:
        sent_esc = sent.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if abstained:
            parts.append(f"<span style='color:var(--fr-text,#1A1710);'>{sent_esc} </span>")
        else:
            opacity = max(0.25, min(0.80, 0.25 + (conf - 0.45) * 1.0))
            bg = f"rgba({L2_BASE},{opacity:.2f})"
            border = f"rgba({L2_BASE},0.80)"
            desc = FALLACY_DESCS.get(label, "")
            title_text = (f"{label.title()} - flagged ({conf:.0%}). {desc} "
                          f"Candidate instance - review recommended.")
            parts.append(
                f"<span style='background:{bg};color:#1A1710;padding:2px 5px;"
                f"border-radius:3px;cursor:help;"
                f"border-bottom:2px solid {border};margin:1px;' title='{title_text}'>"
                f"{sent_esc}</span> "
            )
    inner = "".join(parts)
    return (
        "<div style='font-family:var(--fr-font,Georgia,serif);font-size:15px;"
        "line-height:1.9;padding:18px;border-radius:6px;"
        "border:1px solid var(--fr-border,#B4AE98);"
        "color:var(--fr-text,#1A1710);'>"
        + inner + "</div>"
    )


def build_l2_findings(sent_results):
    flagged = [(s, lbl, conf) for s, lbl, conf, abstained in sent_results if not abstained]
    if not flagged:
        return (
            f"<div style='{_M}font-style:italic;font-size:0.9em;"
            f"padding:10px 0;border-top:1px solid var(--fr-border,#B4AE98);margin-top:14px;'>"
            f"No fallacy candidates flagged above abstain threshold (T=0.45).</div>"
        )
    rows = []
    for sent, label, conf in flagged:
        conf_bar_w = int(conf * 100)
        rows.append(
            f"<div style='margin-bottom:12px;padding:8px 12px;"
            f"border-left:3px solid #C87040;'>"
            f"<div style='{_M}font-size:0.82em;font-style:italic;margin-bottom:6px;'>"
            f"&ldquo;{_excerpt(sent)}&rdquo;</div>"
            f"<div style='display:flex;align-items:center;gap:10px;'>"
            f"<span style='{_S}font-size:0.9em;'>{label}</span>"
            f"<div style='flex:1;max-width:120px;height:5px;"
            f"background:rgba(107,22,38,0.12);border-radius:3px;'>"
            f"<div style='width:{conf_bar_w}%;height:100%;"
            f"background:#C87040;border-radius:3px;'></div></div>"
            f"<span style='{_M}font-size:0.82em;'>{conf:.0%}</span>"
            f"</div></div>"
        )
    return (
        f"<div style='margin-top:18px;padding-top:14px;"
        f"border-top:1px solid var(--fr-border,#B4AE98);'>"
        f"<div style='{_M}font-size:0.78em;text-transform:uppercase;"
        f"letter-spacing:0.09em;margin-bottom:12px;'>Fallacy candidates</div>"
        + "".join(rows) + "</div>"
    )


def build_l3_html(flagged_pairs, contradictions_found):
    header = (
        "<div style='font-family:var(--fr-font,Georgia,serif);font-size:13px;"
        "padding:10px 16px;background:var(--fr-panel,#F5F2E8);"
        "color:var(--fr-muted,#6B5F4A);"
        "border:1px solid var(--fr-border,#B4AE98);border-bottom:none;"
        "border-radius:6px 6px 0 0;'>"
        f"<b style='color:var(--fr-text,#1A1710);'>Potential Tensions</b> "
        f"&mdash; NLI-based contradiction flagging "
        f"(sim&ge;{SIMILARITY_THRESHOLD}, contra&ge;{CONTRADICTION_THRESHOLD}). "
        "Flagged pairs are candidate tensions for review, not contradiction verdicts."
        "</div>"
    )
    if not flagged_pairs:
        body = (
            "<div style='font-family:var(--fr-font,Georgia,serif);font-size:15px;"
            "line-height:1.8;padding:18px;"
            "background:var(--fr-panel,#F5F2E8);"
            "border:1px solid var(--fr-border,#B4AE98);border-top:none;"
            "border-radius:0 0 6px 6px;"
            "color:var(--fr-muted,#6B5F4A);font-style:italic;'>"
            "No sentence pairs flagged above the operative thresholds in this passage. "
            "This does not rule out implicit or multi-step contradictions."
            "</div>"
        )
        return header + body
    cards = []
    for rank, pair in enumerate(flagged_pairs, 1):
        si = pair["sent_i"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        sj = pair["sent_j"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        cards.append(
            f"<div style='margin-bottom:14px;"
            f"border:1px solid var(--fr-border,#B4AE98);"
            f"border-left:3px solid var(--fr-accent,#6B1626);"
            f"border-radius:4px;overflow:hidden;'>"
            f"<div style='padding:8px 14px;"
            f"background:var(--fr-panel,#F5F2E8);"
            f"display:flex;justify-content:space-between;"
            f"font-family:var(--fr-font,Georgia,serif);font-size:0.9em;'>"
            f"<b style='color:var(--fr-accent,#6B1626);'>Potential Tension #{rank}</b>"
            f"<span style='color:var(--fr-muted,#6B5F4A);'>"
            f"Contradiction confidence: <b>{pair['contradiction']:.0%}</b>"
            f" &middot; Similarity: {pair['similarity']:.0%}</span></div>"
            f"<div style='display:flex;'>"
            f"<div style='flex:1;padding:12px 14px;"
            f"background:var(--fr-panel,#F5F2E8);"
            f"border-right:1px solid var(--fr-border,#B4AE98);"
            f"font-family:var(--fr-font,Georgia,serif);font-size:0.95em;line-height:1.6;'>"
            f"<div style='font-size:0.75em;color:var(--fr-muted,#6B5F4A);margin-bottom:4px;'>PASSAGE A</div>"
            f"<span style='color:var(--fr-text,#1A1710);'>{si}</span></div>"
            f"<div style='flex:1;padding:12px 14px;"
            f"background:var(--fr-panel,#F5F2E8);"
            f"font-family:var(--fr-font,Georgia,serif);font-size:0.95em;line-height:1.6;'>"
            f"<div style='font-size:0.75em;color:var(--fr-muted,#6B5F4A);margin-bottom:4px;'>PASSAGE B</div>"
            f"<span style='color:var(--fr-text,#1A1710);'>{sj}</span></div></div>"
            f"<div style='padding:6px 14px;font-size:0.8em;"
            f"color:var(--fr-muted,#6B5F4A);"
            f"background:var(--fr-panel,#F5F2E8);"
            f"border-top:1px solid var(--fr-border,#B4AE98);'>"
            f"These passages may be in conflict. Candidate tension; review recommended."
            f"</div></div>"
        )
    body = (
        "<div style='font-family:var(--fr-font,Georgia,serif);padding:16px;"
        "background:var(--fr-panel,#F5F2E8);"
        "border:1px solid var(--fr-border,#B4AE98);border-top:none;"
        "border-radius:0 0 6px 6px;'>"
        + "".join(cards) + "</div>"
    )
    return header + body


METHODOLOGY_NOTE = """
FRAME operates at the **Data** and **Information** layers of the DIKW hierarchy.
Flagged patterns are candidate findings, not final verdicts.
Whether a detected pattern constitutes manipulation or invalid reasoning in a specific
context is a judgment that belongs to the reader.

**Layer 1** uses a DistilBERT multi-label classifier fine-tuned on the SemEval 2020
Task 11 dataset (14 rhetorical technique categories, detection threshold T=0.30).

**Layer 2** uses a DistilBERT single-label classifier fine-tuned on the LOGIC dataset
(13 fallacy categories, abstain threshold T=0.45). Sentences where maximum class
confidence falls below T=0.45 produce no label as the system abstains rather than
assigning a low-confidence label.

**Layer 3** uses cosine similarity (all-MiniLM-L6-v2, threshold ≥0.20) to identify
topically related sentence pairs, then scores each pair with an NLI model
(roberta-large-mnli, contradiction threshold ≥0.55). Flagged pairs are candidate
tensions, not full confirmation of logical contradiction.

*A frame structures what the viewer sees without determining what they conclude.*
"""

# ── run_frame ─────────────────────────────────────────────────────────────────

@spaces.GPU(duration=120)
def run_frame(text: str):
    if not text or not text.strip():
        empty = (
            f"<div style='{_M}font-style:italic;padding:16px;'>"
            "Enter text above and click Analyze.</div>"
        )
        return empty, empty, empty, empty

    text = text.strip()

    l1_sent = l1_infer_passage(text)
    l1_html  = build_l1_html(l1_sent) + build_l1_findings(l1_sent)

    l2_sent = l2_infer_passage(text)
    l2_html  = build_l2_html(l2_sent) + build_l2_findings(l2_sent)

    l3_pairs, l3_found = l3_infer_passage(text)
    l3_html  = build_l3_html(l3_pairs, l3_found)

    l1_count = sum(1 for _, d in l1_sent if d)
    l2_count = sum(1 for _, _, _, a in l2_sent if not a)
    l3_count = len(l3_pairs)

    summary_html = (
        "<div style='font-family:var(--fr-font,Georgia,serif);font-size:13px;"
        "padding:8px 14px;background:var(--fr-panel,#F5F2E8);"
        "border-radius:4px;color:var(--fr-text,#1A1710);"
        "border:1px solid var(--fr-border,#B4AE98);'>"
        f"<b>Summary:</b> "
        f"L1 &mdash; {l1_count} sentence(s) with technique candidates &nbsp;|&nbsp; "
        f"L2 &mdash; {l2_count} sentence(s) with fallacy candidates &nbsp;|&nbsp; "
        f"L3 &mdash; {l3_count} potential tension(s) flagged"
        "<br><span style='font-size:0.85em;color:var(--fr-muted,#6B5F4A);'>"
        "FRAME surfaces candidate patterns; determination of manipulation or "
        "invalid reasoning remains with the user. (DIKW boundary)"
        "</span></div>"
    )
    return l1_html, l2_html, l3_html, summary_html


# ── CSS ───────────────────────────────────────────────────────────────────────

FRAME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&display=swap');

:root {
    --fr-bg:       #F0ECD8;
    --fr-panel:    #F5F2E8;
    --fr-text:     #1A1710;
    --fr-muted:    #6B5F4A;
    --fr-accent:   #6B1626;
    --fr-border:   #B4AE98;
    --fr-font:     'EB Garamond', Georgia, serif;
}
:root[data-frame-dark] {
    --fr-bg:       #1A1916;
    --fr-panel:    #252320;
    --fr-text:     #E4E0D0;
    --fr-muted:    #9A9484;
    --fr-accent:   #C84060;
    --fr-border:   #3E3C30;
}

body, .gradio-container, .gradio-container > .main, footer {
    background-color: var(--fr-bg) !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .wrap {
    background-color: var(--fr-panel) !important;
    border-color: var(--fr-border) !important;
}
.gradio-container { font-family: var(--fr-font) !important; }

.gradio-container textarea {
    background-color: var(--fr-bg) !important;
    color: var(--fr-text) !important;
    border-color: var(--fr-border) !important;
    font-family: var(--fr-font) !important;
    font-size: 1.05rem !important;
    line-height: 1.8 !important;
    caret-color: var(--fr-accent) !important;
}
.gradio-container textarea::placeholder { color: var(--fr-muted) !important; opacity: 0.7; }

.gradio-container span,
.gradio-container p,
.gradio-container label,
.gradio-container label *,
.gradio-container button,
.gradio-container button span,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container .prose,
.gradio-container .prose *,
.gradio-container .markdown,
.gradio-container .markdown *,
.gradio-container [role="tab"],
.gradio-container [role="tab"] span {
    color: var(--fr-text) !important;
    font-family: var(--fr-font) !important;
}

.gradio-container .label { color: var(--fr-text) !important; font-family: var(--fr-font) !important; }
.gradio-container .label * { color: var(--fr-text) !important; font-family: var(--fr-font) !important; }

span[style*="color:#1A1710"] { color: #1A1710 !important; }
:root[data-frame-dark] span[style*="color:#1A1710"] { color: #1A1710 !important; }

.gradio-container button.primary,
.gradio-container button[variant="primary"],
.gradio-container button.primary span,
.gradio-container button[variant="primary"] span {
    background: var(--fr-accent) !important;
    border-color: var(--fr-accent) !important;
    color: #F0ECD8 !important;
    font-size: 1.05rem !important;
    letter-spacing: 0.04em;
}

.fr-theme-btn button,
.fr-theme-btn button span {
    background: transparent !important;
    border: 1px solid var(--fr-border) !important;
    color: var(--fr-muted) !important;
    font-size: 0.9rem !important;
    padding: 4px 10px !important;
    min-width: 0 !important;
}

.gradio-container .tab-nav, .gradio-container [role="tablist"] {
    border-bottom-color: var(--fr-border) !important;
}
.gradio-container .tab-nav button,
.gradio-container .tab-nav button span {
    background: transparent !important;
    color: var(--fr-muted) !important;
    font-size: 0.95rem !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container .tab-nav button.selected span,
.gradio-container [role="tab"][aria-selected="true"],
.gradio-container [role="tab"][aria-selected="true"] span {
    color: var(--fr-accent) !important;
    border-bottom-color: var(--fr-accent) !important;
}

.gradio-container .accordion,
.gradio-container details,
.gradio-container details summary {
    background-color: var(--fr-panel) !important;
    border-color: var(--fr-border) !important;
    color: var(--fr-text) !important;
    font-family: var(--fr-font) !important;
}

:root[data-frame-dark] .gradio-container textarea {
    color: var(--fr-text) !important;
    background-color: var(--fr-bg) !important;
}
:root[data-frame-dark] .gradio-container input,
:root[data-frame-dark] .gradio-container select {
    color: var(--fr-text) !important;
    background: var(--fr-bg) !important;
}
:root[data-frame-dark] .gradio-container button.primary span,
:root[data-frame-dark] .gradio-container button[variant="primary"] span {
    color: #F0ECD8 !important;
}
:root[data-frame-dark] .gradio-container .label,
:root[data-frame-dark] .gradio-container .label * {
    color: var(--fr-text) !important;
}
"""

# ── Gradio layout ─────────────────────────────────────────────────────────────

with gr.Blocks(
    title="FRAME: Forensic Rhetorical and Argumentative Multi-layer Extractor",
    css=FRAME_CSS,
) as demo:

    with gr.Row(equal_height=True):
        with gr.Column(scale=10):
            gr.HTML(
                '<div style="padding:4px 0 8px;">'
                '<h1 style="font-family:var(--fr-font,\'EB Garamond\',Georgia,serif);'
                'color:var(--fr-text,#1A1710);font-size:1.8rem;font-weight:600;'
                'margin:0 0 2px;letter-spacing:-0.01em;">FRAME</h1>'
                '<p style="font-family:var(--fr-font,\'EB Garamond\',Georgia,serif);'
                'color:var(--fr-muted,#6B5F4A);font-size:0.95rem;margin:0;font-style:italic;">'
                'Forensic Rhetorical and Argumentative Multi-layer Extractor'
                ' &nbsp;&middot;&nbsp; '
                'A frame structures what the viewer sees without determining what they conclude.'
                '</p></div>'
            )
        with gr.Column(scale=0, min_width=90, elem_classes=["fr-theme-btn"]):
            theme_btn = gr.Button("◐", size="sm")

    theme_btn.click(
        fn=None,
        js="() => document.documentElement.toggleAttribute('data-frame-dark')"
    )

    text_input = gr.Textbox(
    label="Text to analyze",
    placeholder=(
        "Paste any argumentative or persuasive text here. "
        "FRAME surfaces candidate rhetorical and logical patterns; "
        "interpretation remains with you."
    ),
    lines=8,
    max_lines=20,
)
    with gr.Row(elem_id="fr-action-row"):
        summary_out = gr.HTML(
            value=(
                f"<div style='{_M}font-style:italic;font-size:13px;padding:6px 0;'>"
                "Enter text above and click Analyze.</div>"
            )
        )
        with gr.Column(scale=0, min_width=120):
            analyze_btn = gr.Button("Analyze", variant="primary")

    with gr.Tabs():
        with gr.Tab("Rhetorical Techniques (L1)"):
            gr.HTML(
                f"<div style='{_M}font-size:0.82em;padding:6px 0;'>"
                "Color-coded sentence-level highlights — hover for detail. "
                "Candidates listed below the passage. Review recommended."
                "</div>"
            )
            l1_out = gr.HTML(
                value=(
                    f"<div style='padding:16px;background:var(--fr-panel,#F5F2E8);"
                    f"border-radius:6px;border:1px solid var(--fr-border,#B4AE98);"
                    f"{_M}font-style:italic;'>Layer 1 output will appear here.</div>"
                )
            )

        with gr.Tab("Logical Fallacies (L2)"):
            gr.HTML(
                f"<div style='{_M}font-size:0.82em;padding:6px 0;'>"
                "Orange-toned highlights; opacity scales with confidence. "
                "Abstain threshold T=0.45. Candidates listed below the passage. Review recommended."
                "</div>"
            )
            l2_out = gr.HTML(
                value=(
                    f"<div style='padding:16px;background:var(--fr-panel,#F5F2E8);"
                    f"border-radius:6px;border:1px solid var(--fr-border,#B4AE98);"
                    f"{_M}font-style:italic;'>Layer 2 output will appear here.</div>"
                )
            )

        with gr.Tab("Potential Tensions (L3)"):
            gr.HTML(
                f"<div style='{_M}font-size:0.82em;padding:6px 0;'>"
                "Sentence pairs above similarity threshold (0.20) scored by NLI; "
                "pairs above contradiction threshold (0.55) flagged. "
                "Candidate tensions."
                "</div>"
            )
            l3_out = gr.HTML(
                value=(
                    f"<div style='padding:16px;background:var(--fr-panel,#F5F2E8);"
                    f"border-radius:6px;border:1px solid var(--fr-border,#B4AE98);"
                    f"{_M}font-style:italic;'>Layer 3 output will appear here.</div>"
                )
            )

    with gr.Accordion("Methodology note", open=False):
        gr.Markdown(METHODOLOGY_NOTE)

    analyze_btn.click(
        fn=run_frame,
        inputs=[text_input],
        outputs=[l1_out, l2_out, l3_out, summary_out],
    )
    text_input.submit(
        fn=run_frame,
        inputs=[text_input],
        outputs=[l1_out, l2_out, l3_out, summary_out],
    )

demo.launch()
