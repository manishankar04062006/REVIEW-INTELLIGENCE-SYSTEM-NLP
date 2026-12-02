"""
Comprehensive NLP Pipeline for Review Intelligence
Techniques implemented:
1. NLTK: Tokenization, stop-word removal, and stemming
2. spaCy: Lemmatization and linguistic analysis
3. Scikit-learn TF-IDF: Numerical feature extraction
4. Machine Learning: Supervised sentiment classification
5. Aspect-Based Sentiment Analysis (ABSA): Topic & polarity extraction
"""

import re
import json
import importlib.util
import warnings
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

warnings.filterwarnings("ignore")

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT_DIR / "artifacts"

# Negation words that must be preserved during stop-word removal
NEGATION_WORDS = {
    "not", "no", "never", "neither", "hardly", "barely", "scarcely",
    "isn't", "wasn't", "aren't", "weren't", "haven't", "hasn't",
    "hadn't", "doesn't", "don't", "didn't", "cannot", "can't",
    "won't", "wouldn't", "shouldn't", "couldn't"
}

# Standard English stopwords fallback
DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "by", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "myself", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would",
    "you", "your", "yours", "yourself", "yourselves"
}


class NLPPipeline:
    """
    Unified NLP Processor for Customer Review Intelligence
    """

    def __init__(self):
        self._nltk_initialized = False
        self._spacy_initialized = False
        self.nltk_available = False
        self.stemmer = None
        self.stopwords = DEFAULT_STOPWORDS - NEGATION_WORDS
        self.spacy_available = False
        self.nlp = None
        self._ml_pipeline = None
        self._models = {}
        self._feature_names_cache = {}

    def _init_nltk(self):
        """Lazy-initialize NLTK components with fallbacks"""
        if self._nltk_initialized:
            return
        self._nltk_initialized = True
        self.nltk_available = False
        self.stemmer = None
        self.stopwords = DEFAULT_STOPWORDS - NEGATION_WORDS

        try:
            import nltk
            try:
                nltk.data.find("tokenizers/punkt")
            except LookupError:
                nltk.download("punkt", quiet=True)
                nltk.download("punkt_tab", quiet=True)

            try:
                from nltk.corpus import stopwords
                nltk_stops = set(stopwords.words("english"))
                self.stopwords = nltk_stops - NEGATION_WORDS
            except Exception:
                nltk.download("stopwords", quiet=True)
                try:
                    from nltk.corpus import stopwords
                    self.stopwords = set(stopwords.words("english")) - NEGATION_WORDS
                except Exception:
                    pass

            from nltk.stem import PorterStemmer
            self.stemmer = PorterStemmer()
            self.nltk_available = True
        except ImportError:
            # Fallback simple stemmer if NLTK not yet available
            self.nltk_available = False

    def _init_spacy(self):
        """Lazy-initialize spaCy lemmatizer only when a trained model is installed."""
        if self._spacy_initialized:
            return
        self._spacy_initialized = True
        self.spacy_available = False
        self.nlp = None

        # Avoid ~5s spacy import if no trained English pipeline package is installed
        if importlib.util.find_spec("en_core_web_sm") is None:
            return

        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
            self.spacy_available = self.nlp is not None
        except Exception:
            self.nlp = None
            self.spacy_available = False

    def get_available_models(self) -> Dict[str, str]:
        """Returns map of available direct model keys and human-friendly display names"""
        return {
            "best_model": "Best Model (Auto Selected)",
            "logistic_regression": "Logistic Regression (TF-IDF)",
            "linear_svc": "Linear SVC (Support Vector Machine)",
            "multinomial_nb": "Multinomial Naive Bayes",
            "ensemble": "Direct Model Consensus Ensemble"
        }

    def get_model(self, model_name: str = "best_model"):
        """Load and cache direct model on demand from artifacts"""
        import joblib

        if not model_name or model_name in ["best_model", "auto"]:
            best_info_path = ARTIFACT_DIR / "best_model.json"
            if best_info_path.exists():
                try:
                    info = json.loads(best_info_path.read_text(encoding="utf-8"))
                    model_key = info.get("model", "logistic_regression")
                except Exception:
                    model_key = "logistic_regression"
            else:
                model_key = "logistic_regression"
        else:
            model_key = model_name.lower().replace(" ", "_")

        if model_key in self._models and self._models[model_key] is not None:
            return model_key, self._models[model_key]

        model_file = ARTIFACT_DIR / f"{model_key}.joblib"
        if model_file.exists():
            try:
                loaded = joblib.load(model_file)
                self._models[model_key] = loaded
                return model_key, loaded
            except Exception:
                pass

        # Fallback to default pipeline
        return "logistic_regression", self._ml_pipeline

    def _load_best_model(self):
        """Load trained ML pipeline (TF-IDF + Classifier)"""
        try:
            best_key, model = self.get_model("best_model")
            self._ml_pipeline = model
            if model is not None:
                self._models[best_key] = model
        except Exception:
            self._ml_pipeline = None

    def tokenize(self, text: str) -> Dict[str, List[str]]:
        """
        NLTK Tokenization (sentence and word tokenization)
        """
        if not text or not text.strip():
            return {"sentences": [], "words": []}

        self._init_nltk()
        sentences = []
        words = []

        if self.nltk_available:
            try:
                from nltk.tokenize import sent_tokenize, word_tokenize
                sentences = sent_tokenize(text)
                words = word_tokenize(text)
            except Exception:
                pass

        if not sentences:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if not words:
            words = re.findall(r"\b[\w']+\b", text)

        return {
            "sentences": sentences,
            "words": words
        }

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Stop-Word Removal preserving sentiment negations
        """
        cleaned = []
        for word in tokens:
            w_lower = word.lower()
            if w_lower in NEGATION_WORDS:
                cleaned.append(word)
            elif w_lower not in self.stopwords and re.search(r"\w", word):
                cleaned.append(word)
        return cleaned

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        NLTK Stemming (PorterStemmer)
        """
        self._init_nltk()
        if self.stemmer:
            return [self.stemmer.stem(token.lower()) for token in tokens if re.search(r"\w", token)]
        
        # Rule-based fallback suffix stripper
        stemmed = []
        for token in tokens:
            t = token.lower()
            for suffix in ("ing", "ly", "ed", "es", "s"):
                if t.endswith(suffix) and len(t) > len(suffix) + 2:
                    t = t[:-len(suffix)]
                    break
            stemmed.append(t)
        return stemmed

    def lemmatize_text(self, text: str) -> List[Dict[str, str]]:
        """
        spaCy Lemmatization and POS analysis
        """
        self._init_spacy()
        results = []
        if self.spacy_available and self.nlp:
            doc = self.nlp(text)
            for token in doc:
                if not token.is_space and not token.is_punct:
                    results.append({
                        "token": token.text,
                        "lemma": token.lemma_,
                        "pos": token.pos_ if hasattr(token, "pos_") else "NOUN"
                    })
        else:
            # Linguistic heuristic fallback for lemmatization
            irregular_map = {
                "better": "good", "best": "good", "worse": "bad", "worst": "bad",
                "is": "be", "are": "be", "was": "be", "were": "be", "been": "be",
                "has": "have", "had": "have", "does": "do", "did": "do",
                "earphones": "earphone", "headphones": "headphone", "scratches": "scratch",
                "batteries": "battery", "features": "feature", "issues": "issue"
            }
            words = re.findall(r"\b[\w']+\b", text)
            for w in words:
                w_lower = w.lower()
                lemma = irregular_map.get(w_lower)
                if not lemma:
                    if w_lower.endswith("ies") and len(w_lower) > 4:
                        lemma = w_lower[:-3] + "y"
                    elif w_lower.endswith("es") and len(w_lower) > 3:
                        lemma = w_lower[:-2]
                    elif w_lower.endswith("s") and not w_lower.endswith("ss") and len(w_lower) > 3:
                        lemma = w_lower[:-1]
                    else:
                        lemma = w_lower
                results.append({
                    "token": w,
                    "lemma": lemma,
                    "pos": "PROPN" if w.istitle() else "WORD"
                })
        return results

    def predict_direct_model(self, text: str, model_name: str = "best_model") -> Dict[str, Any]:
        """
        Direct model inference on raw input text without database lookup.
        Supports individual models ('logistic_regression', 'linear_svc', 'multinomial_nb')
        or multi-model ensemble voting ('ensemble').
        """
        if not text or not text.strip():
            return {
                "model_key": model_name,
                "model_name": self.get_available_models().get(model_name, model_name),
                "sentiment": "Neutral",
                "score": 0,
                "confidence": 0.5,
                "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                "top_features": []
            }

        text = text.strip()
        sentiment_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}

        if model_name.lower() == "ensemble":
            model_keys = ["logistic_regression", "linear_svc", "multinomial_nb"]
            sub_results = []
            for k in model_keys:
                sub_res = self.predict_direct_model(text, model_name=k)
                sub_results.append(sub_res)

            scores = [r["score"] for r in sub_results]
            avg_score = sum(scores) / len(scores)
            pred_score = 1 if avg_score > 0.25 else (-1 if avg_score < -0.25 else 0)
            pred_sentiment = sentiment_map[pred_score]
            avg_conf = round(float(np.mean([r["confidence"] for r in sub_results])), 3)
            top_f = sub_results[0].get("top_features", [])

            return {
                "model_key": "ensemble",
                "model_name": "Direct Model Consensus Ensemble",
                "sentiment": pred_sentiment,
                "score": pred_score,
                "confidence": avg_conf,
                "probabilities": {
                    "Positive": round(sum(r["probabilities"]["Positive"] for r in sub_results) / len(sub_results), 3),
                    "Neutral": round(sum(r["probabilities"]["Neutral"] for r in sub_results) / len(sub_results), 3),
                    "Negative": round(sum(r["probabilities"]["Negative"] for r in sub_results) / len(sub_results), 3),
                },
                "ensemble_votes": {r["model_name"]: r["sentiment"] for r in sub_results},
                "top_features": top_f
            }

        actual_key, model = self.get_model(model_name)
        if model is None:
            from src.features.aspect_extraction import predict_aspect_sentiment
            fallback_sent = predict_aspect_sentiment(text)
            score_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
            return {
                "model_key": "rule_based_fallback",
                "model_name": "Rule-Based Lexicon (Direct Fallback)",
                "sentiment": fallback_sent,
                "score": score_map.get(fallback_sent, 0),
                "confidence": 0.80,
                "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                "top_features": []
            }

        try:
            pred = int(model.predict([text])[0])
            label = sentiment_map.get(pred, "Neutral")

            probabilities = {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33}
            confidence = 0.80

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([text])[0]
                classes = list(getattr(model, "classes_", [-1, 0, 1]))
                class_prob_map = {classes[i]: probs[i] for i in range(len(classes))}
                probabilities = {
                    "Positive": round(float(class_prob_map.get(1, 0.0)), 3),
                    "Neutral": round(float(class_prob_map.get(0, 0.0)), 3),
                    "Negative": round(float(class_prob_map.get(-1, 0.0)), 3)
                }
                confidence = round(float(max(probs)), 3)
            elif hasattr(model, "decision_function"):
                df = model.decision_function([text])[0]
                exp_df = np.exp(df - np.max(df))
                probs = exp_df / np.sum(exp_df)
                classes = list(getattr(model, "classes_", [-1, 0, 1]))
                class_prob_map = {classes[i]: probs[i] for i in range(len(classes))}
                probabilities = {
                    "Positive": round(float(class_prob_map.get(1, 0.0)), 3),
                    "Neutral": round(float(class_prob_map.get(0, 0.0)), 3),
                    "Negative": round(float(class_prob_map.get(-1, 0.0)), 3)
                }
                confidence = round(float(max(probs)), 3)

            classifier_name = type(model.named_steps.get("classifier", model)).__name__
            display_name = self.get_available_models().get(actual_key, classifier_name)
            top_features = self.get_tfidf_features(text, model_name=actual_key)

            return {
                "model_key": actual_key,
                "model_name": display_name,
                "sentiment": label,
                "score": pred,
                "confidence": confidence,
                "probabilities": probabilities,
                "top_features": top_features
            }
        except Exception:
            from src.features.aspect_extraction import predict_aspect_sentiment
            fallback_sent = predict_aspect_sentiment(text)
            score_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
            return {
                "model_key": actual_key,
                "model_name": "Direct Model Error Fallback",
                "sentiment": fallback_sent,
                "score": score_map.get(fallback_sent, 0),
                "confidence": 0.70,
                "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                "top_features": []
            }

    def predict_sentiment_ml(self, text: str, model_name: str = "best_model") -> Dict[str, Any]:
        """
        Backwards-compatible alias for direct model sentiment prediction
        """
        direct_res = self.predict_direct_model(text, model_name=model_name)
        return {
            "score": direct_res["score"],
            "sentiment": direct_res["sentiment"],
            "confidence": direct_res["confidence"],
            "model_used": direct_res["model_name"]
        }

    def get_tfidf_features(self, text: str, top_n: int = 8, model_name: str = "best_model") -> List[Dict[str, Any]]:
        """
        Extract top TF-IDF features for the review using chosen direct model
        """
        actual_key, model = self.get_model(model_name)
        if model and "tfidf" in model.named_steps:
            try:
                vectorizer = model.named_steps["tfidf"]
                tfidf_sparse = vectorizer.transform([text])
                feature_names = self._feature_names_cache.get(actual_key)
                if feature_names is None:
                    feature_names = vectorizer.get_feature_names_out()
                    self._feature_names_cache[actual_key] = feature_names

                scored_features = [
                    {"feature": str(feature_names[idx]), "weight": round(float(val), 4)}
                    for idx, val in zip(tfidf_sparse.indices, tfidf_sparse.data)
                ]
                scored_features.sort(key=lambda x: x["weight"], reverse=True)
                return scored_features[:top_n]
            except Exception:
                pass
        return []

    def predict_batch_direct_model(self, texts: List[str], model_name: str = "best_model") -> List[Dict[str, Any]]:
        """Fast vectorized batch inference across a list of review strings."""
        if not texts:
            return []

        if model_name.lower() == "ensemble":
            model_keys = ["logistic_regression", "linear_svc", "multinomial_nb"]
            sub_batches = [self.predict_batch_direct_model(texts, model_name=k) for k in model_keys]
            sentiment_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}
            results = []
            for per_model_items in zip(*sub_batches):
                avg_score = sum(r["score"] for r in per_model_items) / len(per_model_items)
                pred_score = 1 if avg_score > 0.25 else (-1 if avg_score < -0.25 else 0)
                pred_sentiment = sentiment_map[pred_score]
                avg_conf = round(sum(r["confidence"] for r in per_model_items) / len(per_model_items), 3)
                results.append({
                    "model_key": "ensemble",
                    "model_name": "Direct Model Consensus Ensemble",
                    "sentiment": pred_sentiment,
                    "score": pred_score,
                    "confidence": avg_conf,
                    "probabilities": {
                        "Positive": round(sum(r["probabilities"]["Positive"] for r in per_model_items) / len(per_model_items), 3),
                        "Neutral": round(sum(r["probabilities"]["Neutral"] for r in per_model_items) / len(per_model_items), 3),
                        "Negative": round(sum(r["probabilities"]["Negative"] for r in per_model_items) / len(per_model_items), 3),
                    },
                    "ensemble_votes": {r["model_name"]: r["sentiment"] for r in per_model_items},
                })
            return results

        actual_key, model = self.get_model(model_name)
        sentiment_map = {-1: "Negative", 0: "Neutral", 1: "Positive"}

        if model is None:
            return [self.predict_direct_model(t, model_name=model_name) for t in texts]

        try:
            clean_texts = [str(t).strip() if t is not None else "" for t in texts]
            if hasattr(model, "named_steps") and "tfidf" in model.named_steps and "classifier" in model.named_steps:
                X_vec = model.named_steps["tfidf"].transform(clean_texts)
                clf = model.named_steps["classifier"]
                preds = clf.predict(X_vec)
                classes = list(getattr(clf, "classes_", [-1, 0, 1]))
                if hasattr(clf, "predict_proba"):
                    probs_matrix = clf.predict_proba(X_vec)
                elif hasattr(clf, "decision_function"):
                    df = clf.decision_function(X_vec)
                    exp_df = np.exp(df - np.max(df, axis=1, keepdims=True))
                    probs_matrix = exp_df / np.sum(exp_df, axis=1, keepdims=True)
                else:
                    probs_matrix = None
                classifier_name = type(clf).__name__
            else:
                preds = model.predict(clean_texts)
                classes = list(getattr(model, "classes_", [-1, 0, 1]))
                if hasattr(model, "predict_proba"):
                    probs_matrix = model.predict_proba(clean_texts)
                elif hasattr(model, "decision_function"):
                    df = model.decision_function(clean_texts)
                    exp_df = np.exp(df - np.max(df, axis=1, keepdims=True))
                    probs_matrix = exp_df / np.sum(exp_df, axis=1, keepdims=True)
                else:
                    probs_matrix = None
                classifier_name = type(model).__name__

            display_name = self.get_available_models().get(actual_key, classifier_name)

            results = []
            for idx, pred_raw in enumerate(preds):
                pred = int(pred_raw)
                label = sentiment_map.get(pred, "Neutral")
                if probs_matrix is not None:
                    row_probs = probs_matrix[idx]
                    class_prob_map = {classes[i]: row_probs[i] for i in range(len(classes))}
                    probabilities = {
                        "Positive": round(float(class_prob_map.get(1, 0.0)), 3),
                        "Neutral": round(float(class_prob_map.get(0, 0.0)), 3),
                        "Negative": round(float(class_prob_map.get(-1, 0.0)), 3),
                    }
                    confidence = round(float(max(row_probs)), 3)
                else:
                    probabilities = {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33}
                    confidence = 0.80

                results.append({
                    "model_key": actual_key,
                    "model_name": display_name,
                    "sentiment": label,
                    "score": pred,
                    "confidence": confidence,
                    "probabilities": probabilities,
                })
            return results
        except Exception:
            return [self.predict_direct_model(t, model_name=model_name) for t in texts]

    def predict_all_models(self, text: str) -> List[Dict[str, Any]]:
        """Run inference across all available ML models on a single review."""
        model_keys = ["logistic_regression", "linear_svc", "multinomial_nb", "ensemble"]
        return [self.predict_direct_model(text, model_name=k) for k in model_keys]

    def _compute_text_stats(
        self,
        review: str,
        sentences: List[str],
        word_tokens: List[str],
        filtered_tokens: List[str],
        lemma_records: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Compute linguistic and pipeline funnel statistics for a single review."""
        alpha_words = [w for w in word_tokens if re.search(r"[A-Za-z0-9]", w)]
        avg_len = round(sum(len(w) for w in alpha_words) / max(1, len(alpha_words)), 2)
        neg_count = sum(1 for w in word_tokens if w.lower() in NEGATION_WORDS)
        pos_counts: Dict[str, int] = {}
        for rec in lemma_records:
            p = rec.get("pos", "WORD") or "WORD"
            pos_counts[p] = pos_counts.get(p, 0) + 1

        return {
            "char_count": len(review),
            "word_count": len(alpha_words),
            "raw_token_count": len(word_tokens),
            "filtered_token_count": len(filtered_tokens),
            "sentence_count": len(sentences),
            "avg_word_length": avg_len,
            "exclamation_count": review.count("!"),
            "question_count": review.count("?"),
            "negation_count": neg_count,
            "pos_distribution": pos_counts,
        }

    def full_nlp_analysis(
        self,
        review: str,
        model_name: str = "best_model",
        ai_provider: str = "auto",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes complete NLP pipeline, Direct Model prediction, Multi-Model comparison,
        and AI Prediction on a review.
        """
        if not review or not isinstance(review, str) or not review.strip():
            empty_dm = {
                "model_key": model_name,
                "model_name": self.get_available_models().get(model_name, model_name),
                "sentiment": "Neutral",
                "score": 0,
                "confidence": 0.5,
                "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                "top_features": []
            }
            return {
                "review": "",
                "cleaned_text": "",
                "sentences": [],
                "tokens": [],
                "filtered_tokens": [],
                "stemmed_tokens": [],
                "lemmatized_tokens": [],
                "tfidf_features": [],
                "text_stats": {
                    "char_count": 0,
                    "word_count": 0,
                    "raw_token_count": 0,
                    "filtered_token_count": 0,
                    "sentence_count": 0,
                    "avg_word_length": 0.0,
                    "exclamation_count": 0,
                    "question_count": 0,
                    "negation_count": 0,
                    "pos_distribution": {},
                },
                "direct_model": empty_dm,
                "all_models": [],
                "ai_prediction": {
                    "sentiment": "Neutral",
                    "polarity_score": 0.0,
                    "confidence": 0.5,
                    "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                    "summary": "No review text provided.",
                    "reasoning": "Empty input.",
                    "key_strengths": [],
                    "key_issues": [],
                    "suggestions": [],
                    "aspect_highlights": [],
                    "clause_scores": [],
                    "actionable_recommendation": "Provide customer review text.",
                    "engine": "AI Review Intelligence Engine",
                    "ai_api_used": "local",
                },
                "combined_consensus": {
                    "agreement": True,
                    "final_sentiment": "Neutral",
                    "confidence": 0.5,
                    "summary": "No input to evaluate."
                },
                "ml_sentiment": empty_dm,
                "aspects": []
            }

        # 1. Text Cleaning & NLTK Tokenization
        cleaned_text = clean_text(review)
        tok_res = self.tokenize(review)
        sentences = tok_res["sentences"]
        word_tokens = tok_res["words"]

        # 2. Stop-Word Removal
        filtered_tokens = self.remove_stopwords(word_tokens)

        # 3. NLTK Stemming
        stemmed_tokens = self.stem_tokens(filtered_tokens)

        # 4. spaCy Lemmatization & Linguistic Stats
        lemma_records = self.lemmatize_text(review)
        text_stats = self._compute_text_stats(review, sentences, word_tokens, filtered_tokens, lemma_records)

        # 5. Direct Model Prediction (Live Inference) & Multi-Model Comparison
        direct_model = self.predict_direct_model(review, model_name=model_name)
        all_models = self.predict_all_models(review)

        # 6. TF-IDF Top Features
        tfidf_features = direct_model.get("top_features") or self.get_tfidf_features(review, model_name=model_name)

        # 7. Aspect-Based Sentiment Analysis
        from src.features.aspect_extraction import analyze_review
        aspects = analyze_review(review)

        # 8. AI Prediction Engine (External AI API if configured, else Local AI Engine)
        from src.features.ai_predictor import ai_predictor
        ai_prediction = ai_predictor.analyze_review_ai(
            review,
            detected_aspects=aspects,
            ai_provider=ai_provider,
            api_key=api_key,
        )

        # 9. Combined Consensus Analysis
        is_agreement = (direct_model["sentiment"] == ai_prediction["sentiment"])
        consensus_sentiment = direct_model["sentiment"] if is_agreement else (
            ai_prediction["sentiment"] if ai_prediction["confidence"] >= direct_model["confidence"]
            else direct_model["sentiment"]
        )
        consensus_conf = round(
            float(0.5 * direct_model["confidence"] + 0.5 * ai_prediction["confidence"] + (0.05 if is_agreement else -0.05)),
            3
        )
        consensus = {
            "agreement": is_agreement,
            "final_sentiment": consensus_sentiment,
            "confidence": min(0.99, max(0.50, consensus_conf)),
            "summary": "Direct Model and AI Output in full alignment." if is_agreement else "Nuanced divergence between Direct Model and AI contextual analysis."
        }

        # Backward compatibility format for ml_sentiment
        ml_compat = {
            "score": direct_model["score"],
            "sentiment": direct_model["sentiment"],
            "confidence": direct_model["confidence"],
            "model_used": direct_model["model_name"]
        }

        return {
            "review": review,
            "cleaned_text": cleaned_text,
            "sentences": sentences,
            "tokens": word_tokens,
            "filtered_tokens": filtered_tokens,
            "stemmed_tokens": stemmed_tokens,
            "lemmatized_tokens": lemma_records,
            "tfidf_features": tfidf_features,
            "text_stats": text_stats,
            "direct_model": direct_model,
            "all_models": all_models,
            "ai_prediction": ai_prediction,
            "combined_consensus": consensus,
            "ml_sentiment": ml_compat,
            "aspects": aspects
        }


# Singleton instance for direct import
pipeline = NLPPipeline()


# -----------------------------------------------------------------------------
# Module-level convenience functions for direct import
# -----------------------------------------------------------------------------
AVAILABLE_MODELS = {
    "best_model": "Best Model (Auto Selected)",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear Support Vector Classifier",
    "multinomial_nb": "Multinomial Naive Bayes",
    "ensemble": "Ensemble (LR + NB + SVC)",
}

def predict_direct_model(text: str, model_name: str = "best_model"):
    return pipeline.predict_direct_model(text, model_name=model_name)

def predict_batch_direct_model(texts: List[str], model_name: str = "best_model"):
    return pipeline.predict_batch_direct_model(texts, model_name=model_name)

def predict_all_models(text: str):
    return pipeline.predict_all_models(text)

def full_nlp_analysis(
    review: str,
    model_name: str = "best_model",
    ai_provider: str = "auto",
    api_key: Optional[str] = None,
):
    return pipeline.full_nlp_analysis(
        review,
        model_name=model_name,
        ai_provider=ai_provider,
        api_key=api_key,
    )

def clean_text(text: str) -> str:
    import re
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s\'\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_lemmatize(text: str):
    return pipeline.lemmatize_text(text)

def get_aspect_sentiment_summary(text: str):
    from src.features.aspect_extraction import analyze_review
    return analyze_review(text)
