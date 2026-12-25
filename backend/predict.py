import re
import string
from pathlib import Path
from typing import Any

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "evaluation_results"

MODEL_FILES = {
	"random_forest": ("Random Forest", "random_forest_model.pkl"),
	"naive_bayes": ("Naive Bayes", "naive_bayes_model.pkl"),
	"logistic_regression": ("Logistic Regression", "logistic_regression_model.pkl"),
	"linear_svm": ("Linear SVM", "linear_svm_model.pkl"),
}

RESULT_FILES = {
	"Random Forest": "random_forest_results.csv",
	"Naive Bayes": "naive_bayes_results.csv",
	"Logistic Regression": "logistic_regression_results.csv",
	"Linear SVM": "linear_svm_results.csv",
}


def clean_text(text: str) -> str:
	text = text.lower()
	text = re.sub(r"http\S+|www\S+", " ", text)
	text = re.sub(r"\S+@\S+", " ", text)
	text = text.translate(str.maketrans("", "", string.punctuation))
	return re.sub(r"\s+", " ", text).strip()


class SpamPredictor:
	def __init__(self) -> None:
		missing = [
			str(MODELS_DIR / filename)
			for _, filename in MODEL_FILES.values()
			if not (MODELS_DIR / filename).is_file()
		]
		vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"
		if not vectorizer_path.is_file():
			missing.append(str(vectorizer_path))
		if missing:
			raise FileNotFoundError("Missing trained model files: " + ", ".join(missing))

		self.vectorizer = joblib.load(vectorizer_path)
		self.models: dict[str, tuple[str, Any]] = {
			key: (name, joblib.load(MODELS_DIR / filename))
			for key, (name, filename) in MODEL_FILES.items()
		}

	@staticmethod
	def _spam_score(model: Any, features: Any) -> tuple[str, np.ndarray]:
		positive_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
		if hasattr(model, "predict_proba"):
			return "probability", model.predict_proba(features)[:, positive_index]

		scores = np.asarray(model.decision_function(features)).reshape(-1)
		if positive_index == 0:
			scores = -scores
		return "decision_margin", scores

	def _evidence(self, model: Any, cleaned: str, kind: str, baseline: float) -> dict[str, list[str]]:
		vocabulary = self.vectorizer.vocabulary_
		words = list(dict.fromkeys(re.findall(r"[a-z0-9]+", cleaned)))
		words = [word for word in words if word in vocabulary][:80]
		if not words:
			return {"spam": [], "ham": []}

		variants = [
			re.sub(r"\b" + re.escape(word) + r"\b", " ", cleaned).strip()
			for word in words
		]
		variants = [re.sub(r"\s+", " ", text) for text in variants]
		variant_features = self.vectorizer.transform(variants)
		_, scores = self._spam_score(model, variant_features)
		impacts = [(word, baseline - float(score)) for word, score in zip(words, scores)]
		meaningful = [(word, impact) for word, impact in impacts if abs(impact) > 1e-8]

		spam_terms = [word for word, _ in sorted(
			(item for item in meaningful if item[1] > 0), key=lambda item: item[1], reverse=True
		)[:3]]
		ham_terms = [word for word, _ in sorted(
			(item for item in meaningful if item[1] < 0), key=lambda item: item[1]
		)[:3]]
		return {"spam": spam_terms, "ham": ham_terms}

	@staticmethod
	def _risk_assessment(cleaned: str) -> dict[str, Any]:
		reward_language = any(phrase in cleaned for phrase in (
			"cash grant",
			"cash prize",
			"cash reward",
			"cash award",
			"randomly selected",
			"selected for a",
			"youve been selected",
			"dear winner",
			"you have won",
		))
		financial_details = any(phrase in cleaned for phrase in (
			"bank routing",
			"routing details",
			"routing number",
			"bank details",
			"bank account",
			"banking details",
			"account number",
		))
		request_context = any(phrase in cleaned for phrase in (
			"reply with",
			"send us",
			"provide",
			"submit",
			"share",
			"release your funds",
			"release funds",
		))

		if reward_language and financial_details and request_context:
			return {
				"level": "high",
				"signals": [
					"Unsolicited reward or selection language",
					"Request for sensitive bank or account details",
				],
			}
		return {"level": "none", "signals": []}

	def predict(self, email_text: str) -> dict[str, Any]:
		cleaned = clean_text(email_text)
		features = self.vectorizer.transform([cleaned])
		predictions = []
		spam_votes = 0

		for key, (name, model) in self.models.items():
			label = int(model.predict(features)[0])
			spam_votes += label
			score_kind, scores = self._spam_score(model, features)
			spam_score = float(scores[0])
			predictions.append({
				"key": key,
				"name": name,
				"prediction": "Spam" if label == 1 else "Ham",
				"label": label,
				"score_kind": score_kind,
				"spam_probability": spam_score if score_kind == "probability" else None,
				"decision_score": spam_score if score_kind == "decision_margin" else None,
				"evidence": self._evidence(model, cleaned, score_kind, spam_score),
			})

		ham_votes = len(predictions) - spam_votes
		if spam_votes == ham_votes:
			model_verdict = "Split decision"
		else:
			model_verdict = "Spam" if spam_votes > ham_votes else "Ham"

		risk_assessment = self._risk_assessment(cleaned)
		verdict = "Likely spam" if risk_assessment["level"] == "high" else model_verdict

		return {
			"verdict": verdict,
			"model_verdict": model_verdict,
			"risk_assessment": risk_assessment,
			"spam_votes": spam_votes,
			"ham_votes": ham_votes,
			"agreement": max(spam_votes, ham_votes),
			"model_count": len(predictions),
			"predictions": predictions,
			"explanation_note": (
				"Word hints show how each model's spam score changes when that word is removed. "
				"They indicate influence, not proof of intent or a causal explanation."
			),
		}


def load_metrics() -> list[dict[str, Any]]:
	import csv

	metrics = []
	for model_name, filename in RESULT_FILES.items():
		path = RESULTS_DIR / filename
		if not path.is_file():
			continue
		with path.open(newline="", encoding="utf-8-sig") as csv_file:
			row = next(csv.DictReader(csv_file), None)
		if row:
			metrics.append({
				"model": model_name,
				**{
					key: float(row[key])
					for key in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC")
					if row.get(key)
				},
			})
	return metrics
