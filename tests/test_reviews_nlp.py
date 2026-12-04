"""Unit and integration tests for src/reviews_nlp.py (Task 7 — Reviews NLP)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reviews_nlp import (
    find_disagreements,
    load_reviews_data,
    select_curated_disagreements,
    split_reviews,
    train_and_evaluate,
    validate_disagreements_schema,
)

REVIEWS_PATH = ROOT / "data" / "raw" / "common" / "reviews" / "reviews_labelled.csv"


def _make_synthetic_reviews() -> pd.DataFrame:
    """Build a small multi-class synthetic review dataset for fast unit tests."""
    templates = {
        "Excellent": [
            "Amazing experience, loved every single detail and fast friendly staff!",
            "Outstanding quality, super delicious and clean, best place in town.",
            "Perfect service, wonderful atmosphere, definitely five stars every time.",
            "Incredible experience and great value, highly recommended to everyone.",
            "Fantastic food, quick delivery, polite driver and spotless vehicle.",
        ],
        "Very good": [
            "Really good overall, comfortable ride and nice polite driver.",
            "Pretty solid experience, tasty food and quick polite service.",
            "Good value and pleasant staff, only a minor wait at pickup.",
            "Very nice trip, smooth driving and fair pricing overall.",
            "Enjoyed the service a lot, would gladly book again soon.",
        ],
        "Good": [
            "Decent enough, nothing extraordinary but got the job done fine.",
            "Average experience, food was okay though service felt slightly slow.",
            "It was fine overall, not great and not terrible either.",
            "Acceptable ride, driver arrived on time though car was noisy.",
            "Okay experience, reasonable price but nothing particularly special here.",
        ],
        "Bad": [
            "Disappointing service, long wait time and unhelpful driver attitude.",
            "Not worth the price, cold food and slow disorganized delivery.",
            "Poor experience, driver took a wrong turn and seemed annoyed.",
            "Below average quality, not good at all and quite overpriced.",
            "Frustrating wait, route was inefficient and communication was weak.",
        ],
        "Very bad": [
            "Terrible horrible experience, completely unacceptable rude driver and filthy car.",
            "Worst service ever, cancelled after waiting thirty minutes with no apology.",
            "Awful waste of money, never using this app again, total disaster.",
            "Disgusting quality and broken promise, rude staff ruined the evening.",
            "Absolutely dreadful ride, unsafe driving and zero customer support help.",
        ],
    }

    rows = []
    idx = 0
    for _repeat in range(4):
        for label, texts in templates.items():
            for txt in texts:
                rows.append(
                    {
                        "review_id": f"rev_{idx:04d}",
                        "text": txt,
                        "rating_label": label,
                    }
                )
                idx += 1
    return pd.DataFrame(rows)


class TestReviewsNlpUnit(unittest.TestCase):
    """Unit tests covering splitting, training, disagreement extraction, and schema rules."""

    def setUp(self) -> None:
        self.df = _make_synthetic_reviews()

    def test_split_reviews_is_stratified_and_disjoint(self) -> None:
        tr, va = split_reviews(self.df, test_size=0.2, random_state=42)
        self.assertEqual(len(tr) + len(va), len(self.df))
        self.assertTrue(set(tr["review_id"]).isdisjoint(set(va["review_id"])))
        self.assertEqual(set(tr["rating_label"]), set(self.df["rating_label"]))
        self.assertEqual(set(va["rating_label"]), set(self.df["rating_label"]))

    def test_train_and_evaluate_returns_valid_metrics(self) -> None:
        tr, va = split_reviews(self.df, test_size=0.25, random_state=42)
        res = train_and_evaluate(tr, va, min_df=1)
        for key in ("nb_metrics", "svm_metrics"):
            self.assertGreaterEqual(res[key]["accuracy"], 0.0)
            self.assertLessEqual(res[key]["accuracy"], 1.0)
            self.assertIn("macro_f1", res[key])
            self.assertIn("weighted_f1", res[key])

    def test_validate_disagreements_schema_rejects_invalid_entries(self) -> None:
        valid = [
            {
                "review_id": f"id_{i}",
                "nb_pred": "Very good",
                "svm_pred": "Good",
                "why": "Naive Bayes relies on unigram counts whereas TF-IDF bigrams in SVM detect hedging.",
            }
            for i in range(5)
        ]
        validate_disagreements_schema(valid)

        # Too few items
        with self.assertRaises(AssertionError):
            validate_disagreements_schema(valid[:4])

        # Same prediction (case-insensitive)
        same_pred = [dict(x) for x in valid]
        same_pred[0]["svm_pred"] = " very good "
        with self.assertRaises(AssertionError):
            validate_disagreements_schema(same_pred)

        # Explanation shorter than 8 words
        short_why = [dict(x) for x in valid]
        short_why[1]["why"] = "Too short explanation."
        with self.assertRaises(AssertionError):
            validate_disagreements_schema(short_why)

        # Forbidden raw text leaked into payload
        has_text = [dict(x) for x in valid]
        has_text[2]["text"] = "Raw review text should never appear here."
        with self.assertRaises(AssertionError):
            validate_disagreements_schema(has_text)


@unittest.skipUnless(REVIEWS_PATH.exists(), "reviews_labelled.csv not found.")
class TestReviewsNlpIntegration(unittest.TestCase):
    """Integration tests verifying Task 7 pipeline on real reviews_labelled.csv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_reviews_data(REVIEWS_PATH)
        cls.train_df, cls.val_df = split_reviews(cls.df, test_size=0.2, random_state=42)
        cls.res = train_and_evaluate(cls.train_df, cls.val_df)
        cls.dis_df = find_disagreements(
            cls.val_df,
            cls.res["nb_preds"],
            cls.res["svm_preds"],
            cls.res["nb_pipe"],
            cls.res["svm_pipe"],
        )

    def test_dataset_dimensions_and_models_exceed_random_baseline(self) -> None:
        self.assertEqual(len(self.df), 5500)
        self.assertEqual(len(self.train_df), 4400)
        self.assertEqual(len(self.val_df), 1100)
        self.assertGreater(self.res["nb_metrics"]["accuracy"], 0.45)
        self.assertGreater(self.res["svm_metrics"]["accuracy"], 0.45)
        self.assertGreaterEqual(len(self.dis_df), 5)

    def test_curated_disagreements_pass_submission_contract(self) -> None:
        curated = select_curated_disagreements(self.dis_df, n=5)
        validate_disagreements_schema(curated, min_items=5)
        val_ids = set(self.val_df["review_id"])
        for item in curated:
            self.assertIn(item["review_id"], val_ids)
            self.assertNotIn("text", item)


if __name__ == "__main__":
    unittest.main()
