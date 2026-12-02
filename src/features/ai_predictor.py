"""
Advanced AI Review Intelligence Engine & AI Agent
Provides multi-dimensional sentiment prediction, contrastive clause reasoning,
aspect-level impact synthesis, class probabilities, interactive Q&A,
and actionable business recommendations.

Supports:
1. External AI APIs (Google Gemini API or OpenAI API) via .env, environment keys, or UI/request keys.
2. Built-in Local AI Agent (100% offline fallback with zero external dependency).
"""

import os
import re
import json
import math
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import httpx


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from project root .env into os.environ if not already set."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and not os.getenv(key):
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv_if_present()


def _softmax_probs(polarity_score: float, sentiment: str) -> Dict[str, float]:
    """Derive calibrated class probabilities from polarity score and predicted sentiment."""
    pos_raw = math.exp(2.2 * polarity_score + (0.6 if sentiment == "Positive" else 0.0))
    neg_raw = math.exp(-2.2 * polarity_score + (0.6 if sentiment == "Negative" else 0.0))
    neu_raw = math.exp(1.2 * (1.0 - min(1.0, abs(polarity_score) * 1.6)) + (0.6 if sentiment == "Neutral" else 0.0))
    total = pos_raw + neg_raw + neu_raw
    probs = {
        "Positive": round(pos_raw / total, 3),
        "Neutral": round(neu_raw / total, 3),
        "Negative": round(neg_raw / total, 3),
    }
    diff = round(1.0 - sum(probs.values()), 3)
    probs[sentiment] = round(max(0.0, probs[sentiment] + diff), 3)
    return probs


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"\b(?:but|however|yet|although|though|except|nevertheless)\b", flags=re.IGNORECASE)
_CONTRAST_CAPTURE_RE = re.compile(r"\b(but|however|yet|although|though|except|nevertheless)\b", flags=re.IGNORECASE)

_CLAUSE_NEG_WORDS = (
    "terrible", "awful", "broken", "damaged", "disconnect", "disconnecting",
    "waste", "regret", "useless", "scam", "defective", "horrible", "unusable",
    "bad", "poor", "slow", "disappointed", "fail", "fails", "failed",
)
_CLAUSE_POS_WORDS = (
    "excellent", "fantastic", "amazing", "love", "perfect", "superb",
    "wonderful", "outstanding", "exceptional", "flawless", "great", "good", "best",
)
_CLAUSE_NEG_RE = re.compile(r"\b(?:" + "|".join(_CLAUSE_NEG_WORDS) + r")\b")
_CLAUSE_POS_RE = re.compile(r"\b(?:" + "|".join(_CLAUSE_POS_WORDS) + r")\b")

_STRONG_NEG_PATTERNS = tuple(
    re.compile(r"\b" + w)
    for w in (
        "terrible", "awful", "broken", "damaged", "disconnect", "disconnecting",
        "waste", "regret", "useless", "scam", "defective", "horrible", "unusable",
    )
)
_STRONG_POS_PATTERNS = tuple(
    re.compile(r"\b" + w)
    for w in (
        "excellent", "fantastic", "amazing", "love", "perfect", "superb",
        "wonderful", "outstanding", "exceptional", "flawless",
    )
)


class AIPredictor:
    """
    Intelligent AI Review Agent and Sentiment Engine.
    Combines optional external LLM API (Gemini / OpenAI) with local
    intensity valence, contrastive discourse analysis, and aspect synthesis.
    """

    def __init__(self):
        self._sia = None
        self._sia_initialized = False

    def _init_analyzer(self):
        if self._sia_initialized:
            return
        self._sia_initialized = True
        try:
            import nltk
            try:
                from nltk.sentiment import SentimentIntensityAnalyzer
                self._sia = SentimentIntensityAnalyzer()
            except LookupError:
                nltk.download("vader_lexicon", quiet=True)
                from nltk.sentiment import SentimentIntensityAnalyzer
                self._sia = SentimentIntensityAnalyzer()
        except Exception:
            self._sia = None

    def _score_clause(self, clause_text: str) -> float:
        """Compute bounded polarity score [-1.0, 1.0] for an individual sentence or clause."""
        if not clause_text or not clause_text.strip():
            return 0.0
        self._init_analyzer()
        lower = clause_text.lower()
        score = 0.0
        if self._sia:
            try:
                score = float(self._sia.polarity_scores(clause_text).get("compound", 0.0))
            except Exception:
                score = 0.0

        neg_hits = len(set(_CLAUSE_NEG_RE.findall(lower)))
        pos_hits = len(set(_CLAUSE_POS_RE.findall(lower)))

        if neg_hits > pos_hits:
            score -= 0.25 * (neg_hits - pos_hits)
        elif pos_hits > neg_hits:
            score += 0.25 * (pos_hits - neg_hits)

        return round(max(-1.0, min(1.0, score)), 3)

    def _build_clause_trajectory(self, text: str) -> List[Dict[str, Any]]:
        """Split review into sentences/contrastive clauses and score each."""
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
        clauses: List[str] = []
        for sent in sentences:
            parts = _CLAUSE_SPLIT_RE.split(sent)
            for p in parts:
                cleaned = p.strip(" ,;:-")
                if cleaned:
                    clauses.append(cleaned)

        if not clauses:
            clauses = [text.strip()]

        trajectory = []
        for idx, cl in enumerate(clauses, start=1):
            pol = self._score_clause(cl)
            sent_lbl = "Positive" if pol >= 0.15 else ("Negative" if pol <= -0.15 else "Neutral")
            trajectory.append({
                "step": idx,
                "label": f"Part {idx}",
                "clause": cl,
                "polarity": pol,
                "sentiment": sent_lbl,
            })
        return trajectory

    def _extract_json_from_text(self, raw_text: str) -> Optional[Dict[str, Any]]:
        """Safely parse JSON object from LLM text response."""
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:
                    return None
        return None

    def _call_gemini_api(self, text: str, api_key: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Call Google Gemini REST API for structured AI review prediction and analysis."""
        prompt = (
            "Analyze this customer product review and respond ONLY with a valid JSON object "
            "containing these exact keys:\n"
            '  "sentiment": one of "Positive", "Negative", or "Neutral",\n'
            '  "polarity_score": float between -1.0 and 1.0,\n'
            '  "confidence": float between 0.5 and 0.99,\n'
            '  "probabilities": {"Positive": float, "Neutral": float, "Negative": float} (summing to 1.0),\n'
            '  "summary": 1-2 sentence executive summary,\n'
            '  "reasoning": concise explanation of why this sentiment applies,\n'
            '  "key_strengths": list of up to 4 short strings,\n'
            '  "key_issues": list of up to 4 short strings,\n'
            '  "suggestions": list of up to 4 actionable recommendations,\n'
            '  "actionable_recommendation": single combined recommendation string.\n\n'
            f"Customer Review:\n{text}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        last_err = None
        for model_name in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(url, json=payload)
                    if resp.status_code != 200:
                        last_err = f"Gemini HTTP {resp.status_code}: {resp.text[:160]}"
                        continue
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if not candidates:
                        last_err = "Gemini returned no candidates."
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(p.get("text", "") for p in parts)
                    parsed = self._extract_json_from_text(raw_text)
                    if parsed and parsed.get("sentiment") in {"Positive", "Negative", "Neutral"}:
                        parsed["engine"] = f"Google Gemini AI ({model_name})"
                        parsed["ai_api_used"] = "gemini"
                        return parsed, None
                    last_err = "Gemini response was not valid structured JSON."
            except Exception as exc:
                last_err = f"Gemini request error: {exc}"
        return None, last_err

    def _call_openai_api(self, text: str, api_key: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Call OpenAI Chat Completions REST API for structured AI review prediction and analysis."""
        prompt = (
            "Analyze this customer product review and return ONLY a valid JSON object with keys: "
            "sentiment ('Positive'|'Negative'|'Neutral'), polarity_score (-1.0 to 1.0), "
            "confidence (0.5 to 0.99), probabilities ({Positive, Neutral, Negative} summing to 1.0), "
            "summary, reasoning, key_strengths (array), key_issues (array), suggestions (array), "
            "actionable_recommendation (string).\n\n"
            f"Review:\n{text}"
        )
        url = "https://api.openai.com/v1/chat/completions"
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are an expert customer review intelligence AI."},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code != 200:
                    return None, f"OpenAI HTTP {resp.status_code}: {resp.text[:160]}"
                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                parsed = self._extract_json_from_text(raw_text)
                if parsed and parsed.get("sentiment") in {"Positive", "Negative", "Neutral"}:
                    parsed["engine"] = f"OpenAI AI ({model_name})"
                    parsed["ai_api_used"] = "openai"
                    return parsed, None
                return None, "OpenAI response was not valid structured JSON."
        except Exception as exc:
            return None, f"OpenAI request error: {exc}"

    def _normalize_external_result(
        self,
        ext: Dict[str, Any],
        detected_aspects: List[Dict[str, Any]],
        clause_scores: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Ensure external AI API output conforms to the standard schema."""
        sentiment = ext.get("sentiment", "Neutral")
        if sentiment not in {"Positive", "Negative", "Neutral"}:
            sentiment = "Neutral"
        polarity_score = round(max(-1.0, min(1.0, float(ext.get("polarity_score", 0.0)))), 3)
        confidence = round(max(0.5, min(0.99, float(ext.get("confidence", 0.85)))), 3)

        probs = ext.get("probabilities")
        if not isinstance(probs, dict) or not all(k in probs for k in ("Positive", "Neutral", "Negative")):
            probs = _softmax_probs(polarity_score, sentiment)
        else:
            total = sum(max(0.0, float(probs[k])) for k in ("Positive", "Neutral", "Negative")) or 1.0
            probs = {
                k: round(max(0.0, float(probs[k])) / total, 3)
                for k in ("Positive", "Neutral", "Negative")
            }

        aspect_highlights = [
            {
                "aspect": a.get("aspect", ""),
                "sentiment": a.get("sentiment", "Neutral"),
                "clause": a.get("sentence", "").strip(),
                "impact": "High" if a.get("sentiment") in ["Positive", "Negative"] else "Medium",
            }
            for a in detected_aspects
        ]

        suggestions = ext.get("suggestions") or ["Continue monitoring customer review feedback."]
        actionable_rec = ext.get("actionable_recommendation") or " | ".join(suggestions[:3])

        return {
            "sentiment": sentiment,
            "polarity_score": polarity_score,
            "confidence": confidence,
            "probabilities": probs,
            "summary": ext.get("summary", ""),
            "reasoning": ext.get("reasoning", ""),
            "key_strengths": (ext.get("key_strengths") or [])[:4],
            "key_issues": (ext.get("key_issues") or [])[:4],
            "suggestions": suggestions[:4],
            "aspect_highlights": aspect_highlights,
            "clause_scores": clause_scores,
            "actionable_recommendation": actionable_rec,
            "engine": ext.get("engine", "External AI API"),
            "ai_api_used": ext.get("ai_api_used", "external"),
            "ai_api_error": None,
        }

    def analyze_review_ai(
        self,
        review: str,
        detected_aspects: Optional[List[Dict[str, Any]]] = None,
        ai_provider: str = "auto",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes AI prediction directly on input text.
        Uses external AI API (Gemini / OpenAI) when configured or requested,
        and always falls back cleanly to the built-in AI Agent.
        """
        if not review or not isinstance(review, str) or not review.strip():
            return {
                "sentiment": "Neutral",
                "polarity_score": 0.0,
                "confidence": 0.5,
                "probabilities": {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33},
                "summary": "No text provided for AI prediction.",
                "reasoning": "Input review was empty or whitespace.",
                "key_strengths": [],
                "key_issues": [],
                "suggestions": [],
                "aspect_highlights": [],
                "clause_scores": [],
                "actionable_recommendation": "Awaiting customer feedback text.",
                "engine": "Built-in AI Review Agent",
                "ai_api_used": "local",
                "ai_api_error": None,
            }

        text = review.strip()

        if detected_aspects is None:
            try:
                from src.features.aspect_extraction import analyze_review
                detected_aspects = analyze_review(text)
            except Exception:
                detected_aspects = []

        clause_scores = self._build_clause_trajectory(text)

        provider = (ai_provider or "auto").lower().strip()
        clean_key = api_key.strip().strip('"').strip("'") if api_key else ""
        gemini_key = (clean_key if provider == "gemini" and clean_key else "") or os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = (clean_key if provider == "openai" and clean_key else "") or os.getenv("OPENAI_API_KEY", "").strip()

        if provider == "auto" and clean_key:
            if clean_key.startswith("AIza"):
                gemini_key = clean_key
            elif clean_key.startswith("sk-"):
                openai_key = clean_key

        api_error = None
        if provider != "local":
            if provider == "gemini" and not gemini_key:
                api_error = "Gemini selected, but no GEMINI_API_KEY was provided. Used Built-in AI Agent."
            elif provider == "openai" and not openai_key:
                api_error = "OpenAI selected, but no OPENAI_API_KEY was provided. Used Built-in AI Agent."

            if provider in ("auto", "gemini") and gemini_key:
                ext, err = self._call_gemini_api(text, gemini_key)
                if ext:
                    return self._normalize_external_result(ext, detected_aspects, clause_scores)
                api_error = err

            if provider in ("auto", "openai") and openai_key:
                ext, err = self._call_openai_api(text, openai_key)
                if ext:
                    return self._normalize_external_result(ext, detected_aspects, clause_scores)
                api_error = err

        # Local Built-in AI Agent
        self._init_analyzer()
        vader_scores = {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
        if self._sia:
            try:
                vader_scores = self._sia.polarity_scores(text)
            except Exception:
                pass

        clauses = _CONTRAST_CAPTURE_RE.split(text)
        has_contrast = len(clauses) > 1

        pos_aspects = [a for a in detected_aspects if a.get("sentiment") == "Positive"]
        neg_aspects = [a for a in detected_aspects if a.get("sentiment") == "Negative"]

        vader_compound = vader_scores.get("compound", 0.0)
        lower_text = text.lower()

        strong_neg_hits = sum(1 for pat in _STRONG_NEG_PATTERNS if pat.search(lower_text))
        strong_pos_hits = sum(1 for pat in _STRONG_POS_PATTERNS if pat.search(lower_text))

        adjusted_score = vader_compound
        if strong_neg_hits > strong_pos_hits:
            adjusted_score -= 0.3 * (strong_neg_hits - strong_pos_hits)
        elif strong_pos_hits > strong_neg_hits:
            adjusted_score += 0.3 * (strong_pos_hits - strong_neg_hits)

        if detected_aspects:
            aspect_delta = (len(pos_aspects) - len(neg_aspects)) / max(len(detected_aspects), 1)
            adjusted_score = 0.5 * adjusted_score + 0.5 * aspect_delta

        if has_contrast:
            trailing_clause = clauses[-1].lower()
            if any(a.get("sentiment") == "Negative" for a in detected_aspects if a.get("aspect") in trailing_clause):
                adjusted_score = min(adjusted_score, -0.25)
            elif any(a.get("sentiment") == "Positive" for a in detected_aspects if a.get("aspect") in trailing_clause):
                adjusted_score = max(adjusted_score, 0.25)

        polarity_score = round(max(-1.0, min(1.0, adjusted_score)), 3)

        if polarity_score >= 0.15:
            sentiment = "Positive"
            confidence = round(min(0.98, 0.65 + abs(polarity_score) * 0.35), 3)
        elif polarity_score <= -0.15:
            sentiment = "Negative"
            confidence = round(min(0.98, 0.65 + abs(polarity_score) * 0.35), 3)
        else:
            sentiment = "Neutral"
            confidence = round(min(0.92, 0.60 + (1.0 - abs(polarity_score)) * 0.25), 3)

        probabilities = _softmax_probs(polarity_score, sentiment)

        reasoning_points = []
        if pos_aspects and not neg_aspects:
            pos_names = ", ".join(f"'{a['aspect']}'" for a in pos_aspects[:3])
            reasoning_points.append(f"Strongly positive feedback across {pos_names}.")
        elif neg_aspects and not pos_aspects:
            neg_names = ", ".join(f"'{a['aspect']}'" for a in neg_aspects[:3])
            reasoning_points.append(f"Customer dissatisfaction centered around {neg_names}.")
        elif pos_aspects and neg_aspects:
            pos_names = ", ".join(f"'{a['aspect']}'" for a in pos_aspects[:2])
            neg_names = ", ".join(f"'{a['aspect']}'" for a in neg_aspects[:2])
            if has_contrast:
                reasoning_points.append(
                    f"Mixed review: praise for {pos_names} is offset by issues with {neg_names}."
                )
            else:
                reasoning_points.append(
                    f"Mixed experience: positive remarks on {pos_names} alongside concern over {neg_names}."
                )
        else:
            if sentiment == "Positive":
                reasoning_points.append("Favorable language and satisfaction signals without major complaints.")
            elif sentiment == "Negative":
                reasoning_points.append("Negative phrasing indicating frustration or unmet expectations.")
            else:
                reasoning_points.append("Balanced or matter-of-fact tone without strong emotional polarity.")

        reasoning = " ".join(reasoning_points)

        if sentiment == "Positive":
            if has_contrast and neg_aspects:
                summary = f"Overall positive impression, with improvement opportunities in {' & '.join([a['aspect'] for a in neg_aspects[:2]])}."
            else:
                summary = "Satisfied customer review praising product quality and overall experience."
        elif sentiment == "Negative":
            if pos_aspects:
                summary = f"Overall dissatisfied due to issues in {' & '.join([a['aspect'] for a in neg_aspects[:2]])}, despite liking {' & '.join([a['aspect'] for a in pos_aspects[:2]])}."
            else:
                summary = "Critical customer feedback highlighting product or service shortcomings."
        else:
            summary = "Neutral feedback with balanced pros and cons or descriptive observations."

        recommendations = []
        if neg_aspects:
            aspect_set = {a["aspect"] for a in neg_aspects}
            if "connectivity" in aspect_set:
                recommendations.append("Investigate wireless/Bluetooth stability and firmware disconnect logs.")
            if "battery" in aspect_set:
                recommendations.append("Review battery life performance and charging reliability.")
            if "price" in aspect_set:
                recommendations.append("Evaluate pricing competitiveness and perceived value.")
            if "quality" in aspect_set or "durability" in aspect_set:
                recommendations.append("Inspect build materials and quality assurance standards.")
            if "delivery" in aspect_set:
                recommendations.append("Review shipping speed and packaging protection.")
            if "service" in aspect_set:
                recommendations.append("Improve customer support response speed and resolution quality.")
            if "sound" in aspect_set:
                recommendations.append("Audit audio tuning, clarity, and speaker/microphone quality.")
            if "comfort" in aspect_set:
                recommendations.append("Assess ergonomics and wearing comfort.")
            if "performance" in aspect_set:
                recommendations.append("Check responsiveness and reliability under load.")

        if not recommendations:
            if sentiment == "Positive":
                recommendations.append("Highlight positive customer feedback in product testimonials.")
            elif sentiment == "Negative":
                recommendations.append("Follow up with customer support to resolve the issue and prevent churn.")
            else:
                recommendations.append("Track similar neutral reviews to spot emerging product trends.")

        actionable_recommendation = " | ".join(recommendations)

        key_strengths = []
        for a in pos_aspects:
            asp_cap = a.get("aspect", "").capitalize()
            key_strengths.append(f"Good {asp_cap}: {a.get('sentence', '').strip()[:70]}")
        if not key_strengths and sentiment == "Positive":
            key_strengths = ["Overall positive customer experience", "High user satisfaction"]
        elif not key_strengths:
            key_strengths = ["No prominent strengths highlighted"]

        key_issues = []
        for a in neg_aspects:
            asp_cap = a.get("aspect", "").capitalize()
            key_issues.append(f"{asp_cap} issue: {a.get('sentence', '').strip()[:70]}")
        if not key_issues and sentiment == "Negative":
            key_issues = ["General product/service dissatisfaction", "Unmet customer expectations"]
        elif not key_issues:
            key_issues = ["No major issues mentioned"]

        suggestions = recommendations if recommendations else ["Maintain current product quality standards."]

        aspect_highlights = [
            {
                "aspect": a.get("aspect", ""),
                "sentiment": a.get("sentiment", "Neutral"),
                "clause": a.get("sentence", "").strip(),
                "impact": "High" if a.get("sentiment") in ["Positive", "Negative"] else "Medium",
            }
            for a in detected_aspects
        ]

        return {
            "sentiment": sentiment,
            "polarity_score": polarity_score,
            "confidence": confidence,
            "probabilities": probabilities,
            "summary": summary,
            "reasoning": reasoning,
            "key_strengths": key_strengths[:4],
            "key_issues": key_issues[:4],
            "suggestions": suggestions[:4],
            "aspect_highlights": aspect_highlights,
            "clause_scores": clause_scores,
            "actionable_recommendation": actionable_recommendation,
            "engine": "Built-in AI Review Agent",
            "ai_api_used": "local",
            "ai_api_error": api_error,
        }

    def ask_agent(
        self,
        review: str,
        question: str,
        ai_result: Optional[Dict[str, Any]] = None,
        ai_provider: str = "auto",
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive AI Agent Q&A about a customer review."""
        if not question or not question.strip():
            return {"answer": "Please enter a question for the AI Agent.", "engine": "Built-in AI Review Agent"}

        if ai_result is None:
            ai_result = self.analyze_review_ai(review, ai_provider=ai_provider, api_key=api_key)

        provider = (ai_provider or "auto").lower().strip()
        clean_key = api_key.strip().strip('"').strip("'") if api_key else ""
        gemini_key = (clean_key if provider == "gemini" and clean_key else "") or os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = (clean_key if provider == "openai" and clean_key else "") or os.getenv("OPENAI_API_KEY", "").strip()

        if provider == "auto" and clean_key:
            if clean_key.startswith("AIza"):
                gemini_key = clean_key
            elif clean_key.startswith("sk-"):
                openai_key = clean_key

        prompt = (
            f"Customer Review: {review}\n"
            f"Predicted Sentiment: {ai_result.get('sentiment')} (Polarity: {ai_result.get('polarity_score')})\n\n"
            f"User Question: {question}\n\n"
            "Provide a clear, concise, helpful answer grounded in this review."
        )

        if provider != "local":
            if provider in ("auto", "gemini") and gemini_key:
                for model_name in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
                    try:
                        with httpx.Client(timeout=15.0) as client:
                            resp = client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                            if resp.status_code == 200:
                                candidates = resp.json().get("candidates", [])
                                if candidates:
                                    ans = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []))
                                    if ans.strip():
                                        return {"answer": ans.strip(), "engine": f"Google Gemini AI ({model_name})"}
                    except Exception:
                        continue

            if provider in ("auto", "openai") and openai_key:
                model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
                try:
                    with httpx.Client(timeout=15.0) as client:
                        resp = client.post(
                            "https://api.openai.com/v1/chat/completions",
                            headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                            json={
                                "model": model_name,
                                "messages": [
                                    {"role": "system", "content": "You are a helpful customer review analysis AI assistant."},
                                    {"role": "user", "content": prompt},
                                ],
                            },
                        )
                        if resp.status_code == 200:
                            ans = resp.json()["choices"][0]["message"]["content"]
                            if ans.strip():
                                return {"answer": ans.strip(), "engine": f"OpenAI AI ({model_name})"}
                except Exception:
                    pass

        # Built-in AI Agent smart contextual reply
        q_low = question.lower()
        sent = ai_result.get("sentiment", "Neutral")
        conf = round(float(ai_result.get("confidence", 0.5)) * 100, 1)
        strengths = "; ".join(ai_result.get("key_strengths", []))
        issues = "; ".join(ai_result.get("key_issues", []))
        recs = ai_result.get("actionable_recommendation", "")

        if any(w in q_low for w in ("why", "reason", "explain", "sentiment")):
            answer = f"The review is predicted as **{sent}** ({conf}% confidence). {ai_result.get('reasoning', '')}"
        elif any(w in q_low for w in ("issue", "problem", "bad", "negative", "complaint", "fix", "improve", "recommend", "action")):
            answer = f"**Key Issues:** {issues}\n\n**Recommended Actions:** {recs}"
        elif any(w in q_low for w in ("good", "strength", "positive", "like", "pro")):
            answer = f"**Key Strengths:** {strengths}\n\n**Summary:** {ai_result.get('summary', '')}"
        elif any(w in q_low for w in ("reply", "respond", "response", "customer")):
            if sent == "Positive":
                answer = "Suggested Reply: \"Thank you so much for your positive feedback! We're glad you enjoyed the experience and appreciate your support.\""
            elif sent == "Negative":
                answer = f"Suggested Reply: \"Thank you for sharing your feedback. We're sorry to hear about your experience ({issues}). Our support team would love to help resolve this quickly.\""
            else:
                answer = "Suggested Reply: \"Thank you for your honest review! We appreciate your feedback and will keep working to make your experience even better.\""
        else:
            answer = (
                f"**AI Agent Summary ({sent}, {conf}% confidence):** {ai_result.get('summary', '')}\n\n"
                f"• **Strengths:** {strengths}\n"
                f"• **Issues:** {issues}\n"
                f"• **Recommendation:** {recs}"
            )

        return {"answer": answer, "engine": "Built-in AI Review Agent"}


# Singleton instance
ai_predictor = AIPredictor()


def generate_ai_review_insights(
    review_text: str,
    detected_aspects: Optional[List[Dict[str, Any]]] = None,
    ai_provider: str = "auto",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience helper to generate AI-driven review insights."""
    return ai_predictor.analyze_review_ai(
        review_text,
        detected_aspects=detected_aspects,
        ai_provider=ai_provider,
        api_key=api_key,
    )


def ask_ai_agent(
    review_text: str,
    question: str,
    ai_result: Optional[Dict[str, Any]] = None,
    ai_provider: str = "auto",
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience helper for interactive AI Agent Q&A."""
    return ai_predictor.ask_agent(
        review=review_text,
        question=question,
        ai_result=ai_result,
        ai_provider=ai_provider,
        api_key=api_key,
    )
