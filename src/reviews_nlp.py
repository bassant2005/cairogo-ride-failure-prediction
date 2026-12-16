"""
CairoGo — Reviews NLP Module (Task 7: Naive Bayes vs Linear SVM)
Phase 2.4 | Owner: Rahma Bahgat (Person B — ID: 20231056)

Compares Multinomial Naive Bayes (bag-of-words counts) against a linear SVM
(TF-IDF with unigrams + bigrams and balanced class weights) on
`reviews/reviews_labelled.csv` to predict `rating_label`, and extracts genuine
disagreement cases with grounded linguistic/model explanations.

Contract notes:
- Topic modelling is NOT part of this project.
- Raw review text must NEVER be embedded in `results.json` or printed in
  `team_analysis.ipynb` outputs; only `{review_id, nb_pred, svm_pred, why}`
  is exported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED: int = 42
LABEL_ORDER: Tuple[str, ...] = (
    "Very bad",
    "Bad",
    "Good",
    "Very good",
    "Excellent",
)
NEGATION_ONLY_TOKENS: Tuple[str, ...] = (
    "not",
    "no",
    "never",
    "neither",
    "nothing",
    "hardly",
    "barely",
    "cannot",
    "cant",
    "can't",
    "didn",
    "doesn",
    "don",
    "wasn",
    "weren",
    "wouldn",
    "couldn",
    "shouldn",
    "isn",
    "aren",
    "ain",
    "won",
)
CONTRAST_TOKENS: Tuple[str, ...] = (
    "but",
    "however",
    "although",
    "though",
    "despite",
    "unfortunately",
)
NEGATION_TOKENS: Tuple[str, ...] = NEGATION_ONLY_TOKENS + CONTRAST_TOKENS


def find_reviews_path(root: Optional[Path] = None) -> Path:
    """Locate `reviews_labelled.csv` relative to the project root."""
    repo_root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd().resolve()
    base_roots = []
    for candidate_root in [root, repo_root, cwd, cwd.parent]:
        if candidate_root is not None:
            resolved = Path(candidate_root).resolve()
            if resolved not in base_roots:
                base_roots.append(resolved)

    rel_paths = (
        Path("data") / "raw" / "common" / "reviews" / "reviews_labelled.csv",
        Path("CairoGo_common") / "reviews" / "reviews_labelled.csv",
        Path("reviews") / "reviews_labelled.csv",
    )
    candidates = [base / rel for base in base_roots for rel in rel_paths]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not locate reviews_labelled.csv. Checked: {candidates}"
    )


def load_reviews_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load `reviews_labelled.csv` and verify required columns and non-null values."""
    csv_path = find_reviews_path() if path is None else Path(path)
    df = pd.read_csv(csv_path)
    required = {"review_id", "text", "rating_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"reviews_labelled.csv missing required columns: {missing}")

    out = df[["review_id", "text", "rating_label"]].copy()
    out["review_id"] = out["review_id"].astype(str).str.strip()
    out["text"] = out["text"].fillna("").astype(str)
    out["rating_label"] = out["rating_label"].astype(str).str.strip()
    return out


def split_reviews(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split preserving class proportions."""
    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["rating_label"],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_nb_pipeline(alpha: float = 0.5, min_df: int = 3) -> Pipeline:
    """Build CountVectorizer (unigrams, English stop words) + MultinomialNB pipeline."""
    return Pipeline(
        [
            ("vect", CountVectorizer(stop_words="english", min_df=min_df)),
            ("clf", MultinomialNB(alpha=alpha)),
        ]
    )


def build_svm_pipeline(
    c: float = 0.3,
    min_df: int = 3,
    random_state: int = SEED,
) -> Pipeline:
    """Build TF-IDF (1-2 grams, sublinear TF) + balanced LinearSVC pipeline."""
    return Pipeline(
        [
            (
                "vect",
                TfidfVectorizer(
                    sublinear_tf=True,
                    ngram_range=(1, 2),
                    min_df=min_df,
                ),
            ),
            (
                "clf",
                LinearSVC(
                    C=c,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def _compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute accuracy, macro/weighted F1, and per-class report."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "classification_report": report,
        "confusion_matrix": cm,
    }


def train_and_evaluate(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    nb_alpha: float = 0.5,
    svm_c: float = 0.3,
    min_df: int = 3,
    random_state: int = SEED,
) -> Dict[str, Any]:
    """Fit Naive Bayes and Linear SVM on `train_df` and evaluate both on `val_df`."""
    nb_pipe = build_nb_pipeline(alpha=nb_alpha, min_df=min_df)
    svm_pipe = build_svm_pipeline(c=svm_c, min_df=min_df, random_state=random_state)

    nb_pipe.fit(train_df["text"], train_df["rating_label"])
    svm_pipe.fit(train_df["text"], train_df["rating_label"])

    nb_preds = nb_pipe.predict(val_df["text"])
    svm_preds = svm_pipe.predict(val_df["text"])
    y_val = val_df["rating_label"].to_numpy()

    present_labels = [lbl for lbl in LABEL_ORDER if lbl in set(y_val) | set(nb_preds) | set(svm_preds)]
    if not present_labels:
        present_labels = sorted(set(y_val))

    nb_metrics = _compute_metrics(y_val, nb_preds, present_labels)
    svm_metrics = _compute_metrics(y_val, svm_preds, present_labels)
    disagree_mask = nb_preds != svm_preds

    return {
        "nb_pipe": nb_pipe,
        "svm_pipe": svm_pipe,
        "nb_preds": nb_preds,
        "svm_preds": svm_preds,
        "labels": present_labels,
        "nb_metrics": nb_metrics,
        "svm_metrics": svm_metrics,
        "n_val": int(len(val_df)),
        "n_disagreements": int(disagree_mask.sum()),
        "disagreement_rate": round(float(disagree_mask.mean()), 4),
    }


def _top_features_from_row(
    row_vec: Any,
    vocab: np.ndarray,
    weight_diff: np.ndarray,
    top_n: int = 4,
) -> List[str]:
    """Extract top contributing vocabulary entries from a single sparse vector row."""
    nz = row_vec.nonzero()[1]
    if len(nz) == 0:
        return []
    vals = np.asarray(row_vec[:, nz].toarray()).ravel()
    scores = vals * weight_diff[nz]
    order = np.argsort(-scores)
    return [str(vocab[nz[i]]) for i in order if scores[i] > 0][:top_n]


def _detect_negations_from_row(
    text: str,
    svm_row: Any,
    svm_vocab: np.ndarray,
) -> List[str]:
    """Find negation/contrast tokens or bigrams present in the review text."""
    nz = svm_row.nonzero()[1]
    neg_bigrams = [
        str(svm_vocab[i])
        for i in nz
        if " " in str(svm_vocab[i]) and any(neg in str(svm_vocab[i]).split() for neg in NEGATION_TOKENS)
    ]
    if neg_bigrams:
        return neg_bigrams[:3]
    lower_tokens = set(text.lower().replace("'", " ").split())
    return [tok for tok in NEGATION_TOKENS if tok in lower_tokens][:3]


def find_disagreements(
    val_df: pd.DataFrame,
    nb_preds: Sequence[str],
    svm_preds: Sequence[str],
    nb_pipe: Pipeline,
    svm_pipe: Pipeline,
) -> pd.DataFrame:
    """Build a diagnostic table of all validation reviews where NB and SVM disagree."""
    nb_arr = np.asarray(nb_preds)
    svm_arr = np.asarray(svm_preds)
    mask = nb_arr != svm_arr
    dis_indices = np.where(mask)[0]
    if len(dis_indices) == 0:
        return pd.DataFrame()

    nb_vect: CountVectorizer = nb_pipe.named_steps["vect"]
    nb_clf: MultinomialNB = nb_pipe.named_steps["clf"]
    nb_vocab = nb_vect.get_feature_names_out()
    nb_classes = {c: i for i, c in enumerate(nb_clf.classes_)}

    svm_vect: TfidfVectorizer = svm_pipe.named_steps["vect"]
    svm_clf: LinearSVC = svm_pipe.named_steps["clf"]
    svm_vocab = svm_vect.get_feature_names_out()
    svm_classes = {c: i for i, c in enumerate(svm_clf.classes_)}

    dis_texts = val_df["text"].iloc[dis_indices]
    X_nb = nb_vect.transform(dis_texts)
    X_svm = svm_vect.transform(dis_texts)

    rows: List[Dict[str, Any]] = []
    for pos, idx in enumerate(dis_indices):
        row = val_df.iloc[int(idx)]
        text = str(row["text"])
        nb_p = str(nb_arr[idx])
        svm_p = str(svm_arr[idx])
        true_lbl = str(row["rating_label"])

        if nb_p in nb_classes and svm_p in nb_classes:
            nb_diff = nb_clf.feature_log_prob_[nb_classes[nb_p]] - nb_clf.feature_log_prob_[nb_classes[svm_p]]
            nb_toks = _top_features_from_row(X_nb[pos], nb_vocab, nb_diff, top_n=4)
        else:
            nb_toks = []

        if svm_p in svm_classes and nb_p in svm_classes:
            svm_diff = svm_clf.coef_[svm_classes[svm_p]] - svm_clf.coef_[svm_classes[nb_p]]
            svm_ngs = _top_features_from_row(X_svm[pos], svm_vocab, svm_diff, top_n=4)
        else:
            svm_ngs = []

        neg_hits = _detect_negations_from_row(text, X_svm[pos], svm_vocab)

        rows.append(
            {
                "review_id": str(row["review_id"]),
                "true_label": true_lbl,
                "nb_pred": nb_p,
                "svm_pred": svm_p,
                "nb_correct": bool(nb_p == true_lbl),
                "svm_correct": bool(svm_p == true_lbl),
                "word_count": int(len(text.split())),
                "nb_top_tokens": nb_toks,
                "svm_top_ngrams": svm_ngs,
                "negation_or_contrast": neg_hits,
                "has_bigram_signal": any(" " in ng for ng in svm_ngs),
            }
        )

    return pd.DataFrame(rows)


def _format_token_list(tokens: Iterable[str], fallback: str = "overall vocabulary") -> str:
    items = [f"'{t}'" for t in tokens if t]
    return ", ".join(items[:3]) if items else fallback


def _compose_explanation(row: pd.Series) -> str:
    """Generate a grounded, >=8-word explanation of why NB and SVM disagreed."""
    nb_p = str(row["nb_pred"])
    svm_p = str(row["svm_pred"])
    nb_toks = _format_token_list(row["nb_top_tokens"], "high-frequency unigrams")
    svm_ngs = _format_token_list(row["svm_top_ngrams"], "weighted n-grams")
    neg_hits = list(row["negation_or_contrast"])
    word_count = int(row["word_count"])

    neg_set = set(NEGATION_ONLY_TOKENS)
    contrast_set = set(CONTRAST_TOKENS)
    has_negation = any(any(w in neg_set for w in hit.split()) for hit in neg_hits)
    has_contrast = any(any(w in contrast_set for w in hit.split()) for hit in neg_hits)

    if has_negation:
        neg_bigrams = [h for h in neg_hits if " " in h]
        neg_str = _format_token_list(neg_bigrams or neg_hits)
        return (
            f"Naive Bayes removes English stop-words and evaluates unigrams ({nb_toks}) independently to predict {nb_p}, "
            f"whereas TF-IDF n-grams in LinearSVC preserve negation context ({neg_str}; {svm_ngs}) and assign {svm_p}."
        )

    if has_contrast:
        con_str = _format_token_list(neg_hits)
        return (
            f"In this {word_count}-word mixed review, MultinomialNB sums bag-of-words counts ({nb_toks}) toward {nb_p}, "
            f"while LinearSVC captures contrast cues ({con_str}) and sharp negative/nuanced phrases ({svm_ngs}) to predict {svm_p}."
        )

    if bool(row["has_bigram_signal"]):
        return (
            f"MultinomialNB relies on raw unigram frequencies ({nb_toks}) and majority class priors to output {nb_p}, "
            f"whereas LinearSVC weights discriminative TF-IDF bigrams ({svm_ngs}) with balanced class penalties to pick {svm_p}."
        )

    return (
        f"MultinomialNB favors {nb_p} via unigram counts ({nb_toks}) and training class priors, "
        f"while sublinear TF-IDF with class_weight='balanced' in LinearSVC amplifies rarer class terms ({svm_ngs}) to select {svm_p}."
    )


def select_curated_disagreements(
    disagreements_df: pd.DataFrame,
    n: int = 5,
) -> List[Dict[str, str]]:
    """Select `n` diverse disagreement cases covering distinct label pairs and mechanisms."""
    if len(disagreements_df) < n:
        raise ValueError(f"Expected at least {n} disagreements, found {len(disagreements_df)}.")

    df = disagreements_df.copy()
    df["pair"] = df["nb_pred"] + "->" + df["svm_pred"]
    # Prefer cases where at least one model is right, clean tokens, and negation/bigram signals appear
    contraction_fragments = {"didn", "doesn", "don", "wasn", "weren", "wouldn", "couldn", "shouldn", "isn", "aren", "ain", "won", "cant"}
    has_fragment = df["negation_or_contrast"].apply(
        lambda xs: any(any(w in contraction_fragments for w in str(x).split()) for x in xs)
    )
    df["priority"] = (
        df["svm_correct"].astype(int) * 3
        + df["nb_correct"].astype(int) * 2
        + df["negation_or_contrast"].apply(lambda x: 1 if len(x) > 0 else 0) * 2
        + df["has_bigram_signal"].astype(int)
        - has_fragment.astype(int) * 4
    )
    df = df.sort_values(["priority", "word_count", "review_id"], ascending=[False, True, True])

    selected_rows: List[pd.Series] = []
    seen_ids: set[str] = set()
    seen_pairs: set[str] = set()

    # Pass 1: maximize distinct (nb_pred, svm_pred) disagreement pairs
    for _, row in df.iterrows():
        rid = str(row["review_id"])
        pair = str(row["pair"])
        if rid in seen_ids or pair in seen_pairs:
            continue
        selected_rows.append(row)
        seen_ids.add(rid)
        seen_pairs.add(pair)
        if len(selected_rows) >= n:
            break

    # Pass 2: fill if fewer than n distinct pairs existed
    if len(selected_rows) < n:
        for _, row in df.iterrows():
            rid = str(row["review_id"])
            if rid in seen_ids:
                continue
            selected_rows.append(row)
            seen_ids.add(rid)
            if len(selected_rows) >= n:
                break

    curated: List[Dict[str, str]] = []
    for row in selected_rows[:n]:
        curated.append(
            {
                "review_id": str(row["review_id"]),
                "nb_pred": str(row["nb_pred"]),
                "svm_pred": str(row["svm_pred"]),
                "why": _compose_explanation(row),
            }
        )

    validate_disagreements_schema(curated, min_items=n)
    return curated


def validate_disagreements_schema(
    items: Sequence[Dict[str, Any]],
    min_items: int = 5,
) -> None:
    """Assert `review_disagreements` satisfies RESULTS_SCHEMA.md and check_submission.py."""
    if not isinstance(items, (list, tuple)) or len(items) < min_items:
        raise AssertionError(
            f"review_disagreements must contain at least {min_items} items, got {len(items) if hasattr(items, '__len__') else type(items)}."
        )

    seen_ids: set[str] = set()
    required_keys = {"review_id", "nb_pred", "svm_pred", "why"}
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise AssertionError(f"Item {idx} missing required keys {required_keys}: {item}")
        if "text" in item:
            raise AssertionError(f"Item {idx} must NOT include raw review 'text'.")
        rid = str(item["review_id"]).strip()
        if not rid or rid in seen_ids:
            raise AssertionError(f"Duplicate or empty review_id at item {idx}: {rid!r}")
        seen_ids.add(rid)

        nb_p = str(item["nb_pred"]).strip()
        svm_p = str(item["svm_pred"]).strip()
        if not nb_p or not svm_p or nb_p.lower() == svm_p.lower():
            raise AssertionError(f"Item {idx} is not a real disagreement: nb={nb_p!r}, svm={svm_p!r}")

        why_words = str(item["why"]).split()
        if len(why_words) < 8:
            raise AssertionError(f"Item {idx} explanation too short ({len(why_words)} words < 8).")
