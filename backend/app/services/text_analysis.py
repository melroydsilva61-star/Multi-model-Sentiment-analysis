import re
import threading
import time
from collections import Counter
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import settings

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMOTION_ALIASES = {"joy": "happiness"}
EMOTION_LABELS = ["happiness", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]
CUE_WORDS = {
    "positive": {"love", "great", "excellent", "amazing", "wonderful", "happy", "good", "best", "enjoy", "fantastic"},
    "negative": {"hate", "awful", "terrible", "bad", "worst", "sad", "angry", "fear", "disgust", "horrible", "disappointed"},
}
SARCASM_MARKERS = ("yeah right", "sure sure", "as if", "totally", "obviously", "what a surprise", "just great")
NEGATORS = {"not", "never", "no", "cannot", "isn't", "wasn't", "don't", "doesn't", "didn't", "hardly", "barely"}
CONTRASTS = {"but", "however", "although", "though", "yet", "still"}
WORD_RE = re.compile(r"[A-Za-z][A-Za-z']+")
STOP_WORDS = {
    "the", "a", "an", "and", "or", "is", "it", "this", "that", "was", "were", "are", "to", "of", "in",
    "on", "for", "with", "i", "you", "he", "she", "they", "we", "my", "your", "its", "so", "very", "at",
}


class ModelNotAvailableError(RuntimeError):
    pass


class TextAnalysisEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, tuple[Any, Any, torch.device]] = {}

    def _load(self, name: str, model_id: str) -> tuple[Any, Any, torch.device]:
        with self._lock:
            if name not in self._models:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=False)
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=False).to(device)
                    model.eval()
                    self._models[name] = (tokenizer, model, device)
                except Exception as exc:
                    raise ModelNotAvailableError(f"Could not load {name} model '{model_id}': {exc}") from exc
            return self._models[name]

    def _scores(self, name: str, model_id: str, texts: list[str]) -> list[dict[str, float]]:
        tokenizer, model, device = self._load(name, model_id)
        encoded = tokenizer(texts, return_tensors="pt", truncation=True, max_length=512, padding=True).to(device)
        with torch.no_grad():
            logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()
        id2label = model.config.id2label
        return [{str(id2label[i]).lower(): float(score) for i, score in enumerate(row)} for row in probs]

    def _chunks(self, text: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        length = 0
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > settings.max_chunk_chars:
                words: list[str] = []
                word_len = 0
                for word in sentence.split():
                    if word_len + len(word) + 1 > settings.max_chunk_chars and words:
                        chunks.append(" ".join(words))
                        words, word_len = [], 0
                    words.append(word)
                    word_len += len(word) + 1
                if words:
                    chunks.append(" ".join(words))
                continue
            if current and length + len(sentence) + 1 > settings.max_chunk_chars:
                chunks.append(" ".join(current))
                current, length = [], 0
            current.append(sentence)
            length += len(sentence) + 1
        if current:
            chunks.append(" ".join(current))
        return chunks or [text.strip()]

    def _aggregate(self, rows: list[dict[str, float]], labels: set[str]) -> dict[str, float]:
        result = {label: 0.0 for label in labels}
        for row in rows:
            for label in labels:
                result[label] += row.get(label, 0.0)
        count = max(len(rows), 1)
        return {label: score / count for label, score in result.items()}

    def _tokens(self, text: str) -> list[str]:
        return WORD_RE.findall(text.lower())

    def _context_flags(self, text: str) -> dict[str, bool]:
        lower = text.lower()
        tokens = self._tokens(lower)
        negations = bool(NEGATORS.intersection(tokens))
        contrasts = bool(CONTRASTS.intersection(tokens))
        sarcasm = bool(negations and any(word in lower for word in ("great", "wonderful", "love", "amazing", "fantastic"))) or any(
            marker in lower for marker in SARCASM_MARKERS
        )
        return {"negation_detected": negations, "contrast_detected": contrasts, "possible_sarcasm": sarcasm}

    def _evidence(self, text: str, tokens: list[str]) -> list[str]:
        counts = Counter(tokens)
        evidence = [word for word, _ in counts.most_common(12) if len(word) > 2 and word not in STOP_WORDS][:5]
        words = text.split()
        for size in (2, 3):
            for index in range(len(words) - size + 1):
                phrase = " ".join(words[index : index + size]).strip(".,!?:;\"'").lower()
                if any(cue in phrase.split() for cues in CUE_WORDS.values() for cue in cues):
                    evidence.append(phrase)
        unique: list[str] = []
        for item in evidence:
            if item not in unique:
                unique.append(item)
        return unique[:12]

    def _sentences(self, text: str) -> list[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
        return sentences or [text.strip()]

    def _emotion_segments(self, sentences: list[str]) -> list[str]:
        segments: list[str] = []
        for sentence in sentences:
            parts = [p.strip(" ,;:-") for p in re.split(r"\b(?:but|however|although|though|yet|while|and then)\b|,(?=\s+(?:and|so|then)\b)|[;]", sentence, flags=re.IGNORECASE) if p.strip(" ,;:-")]
            parts = [p for p in parts if len(self._tokens(p)) >= 3]
            segments.extend(parts if len(parts) > 1 else [sentence])
        return segments or sentences

    def _normalize_label(self, label: str) -> str:
        return EMOTION_ALIASES.get(label.lower(), label.lower())

    def _normalize_scores(self, row: dict[str, float], labels: list[str]) -> dict[str, float]:
        scores = {label: max(0.0, float(row.get(label, 0.0))) for label in labels}
        total = sum(scores.values())
        if total <= 0:
            return {label: (1.0 if label == "neutral" else 0.0) for label in labels}
        return {label: scores[label] / total for label in labels}

    def analyze(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty.")
        if len(cleaned) > settings.max_text_chars:
            raise ValueError(f"Text exceeds {settings.max_text_chars} characters.")

        started = time.perf_counter()
        chunks = self._chunks(cleaned)
        sentences = self._sentences(cleaned)
        sentiment_rows = self._scores("sentiment", SENTIMENT_MODEL, chunks)
        clause_texts: list[str] = []
        for chunk in chunks:
            parts = [part for part in re.split(r"\b(?:but|however|although|though|yet)\b", chunk, flags=re.IGNORECASE) if part.strip()]
            clause_texts.extend(parts if len(parts) > 1 else [])
        clause_rows = self._scores("sentiment", SENTIMENT_MODEL, clause_texts) if clause_texts else []
        emotion_segments = self._emotion_segments(sentences)
        emotion_rows_raw = self._scores("emotion", EMOTION_MODEL, emotion_segments)

        sentiment_scores = self._aggregate(sentiment_rows, {"positive", "negative", "neutral"})
        sentiment = max(sentiment_scores, key=sentiment_scores.get)
        confidence = sentiment_scores[sentiment]
        top_two = sorted(sentiment_scores.values(), reverse=True)[:2]
        margin = top_two[0] - top_two[1]
        chunk_labels = {max(row, key=row.get) for row in sentiment_rows}
        mixed = bool(len(chunks) > 1 and len(chunk_labels) > 1)
        clause_labels = {max(row, key=row.get) for row in clause_rows}
        mixed = mixed or bool(len(clause_labels) > 1)
        mixed = mixed or 0.20 <= margin < 0.35

        emotion_rows: list[dict[str, float]] = []
        for row in emotion_rows_raw:
            mapped_row: dict[str, float] = {label: 0.0 for label in EMOTION_LABELS}
            for label, score in row.items():
                mapped_row[self._normalize_label(label)] = max(mapped_row.get(self._normalize_label(label), 0.0), float(score))
            emotion_rows.append(self._normalize_scores(mapped_row, EMOTION_LABELS))

        segment_breakdown: list[dict[str, Any]] = []
        distribution_acc = {label: 0.0 for label in EMOTION_LABELS}
        mean_acc = {label: 0.0 for label in EMOTION_LABELS}
        for text_segment, row in zip(emotion_segments, emotion_rows):
            ranked_row = sorted(row.items(), key=lambda item: item[1], reverse=True)
            top_label, top_score = ranked_row[0]
            second_score = ranked_row[1][1] if len(ranked_row) > 1 else 0.0
            margin_row = top_score - second_score
            is_ambiguous = top_label != "neutral" and (top_score < 0.45 or margin_row < 0.12)
            if top_label == "neutral" and top_score < 0.55 and ranked_row[1][0] != "neutral" and ranked_row[1][1] >= 0.30:
                top_label, top_score = ranked_row[1]
                is_ambiguous = True
            display_label = "ambiguous" if is_ambiguous else top_label
            weight = 1.0
            if not is_ambiguous:
                distribution_acc[top_label] += weight
            for label in EMOTION_LABELS:
                mean_acc[label] += row[label]
            segment_breakdown.append({
                "text": text_segment,
                "dominant_emotion": display_label,
                "confidence": round(top_score, 4),
                "scores": {label: round(row[label], 4) for label in EMOTION_LABELS},
            })

        seg_count = max(len(emotion_rows), 1)
        mean_scores = {label: mean_acc[label] / seg_count for label in EMOTION_LABELS}
        dist_total = sum(distribution_acc.values())
        if dist_total <= 0:
            emotion_distribution = {label: (1.0 if label == "neutral" else 0.0) for label in EMOTION_LABELS}
        else:
            emotion_distribution = {label: distribution_acc[label] / dist_total for label in EMOTION_LABELS}

        ranked = sorted(mean_scores.items(), key=lambda item: item[1], reverse=True)
        ranked_non_neutral = [(label, score) for label, score in ranked if label != "neutral"]
        dominant_emotion = ranked[0][0]
        if dist_total > 0:
            dominant_emotion = max(EMOTION_LABELS, key=lambda label: (emotion_distribution.get(label, 0.0), mean_scores.get(label, 0.0)))
            dist_ranked = sorted(((l, emotion_distribution[l]) for l in EMOTION_LABELS), key=lambda x: x[1], reverse=True)
            top_share, second_share = dist_ranked[0][1], dist_ranked[1][1]
            if top_share > 0 and (top_share - second_share) < 0.10 and top_share < 0.40:
                dominant_emotion = "mixed"
        elif ranked_non_neutral and ranked_non_neutral[0][1] >= 0.18:
            dominant_emotion = ranked_non_neutral[0][0]

        dominant_confidence = mean_scores.get(dominant_emotion, max(mean_scores.values()) if mean_scores else 0.0)

        emotions = [
            {
                "label": label,
                "score": round(emotion_distribution[label], 4),
                "distribution": round(emotion_distribution[label], 4),
                "model_confidence": round(mean_scores[label], 4),
                "confidence": round(mean_scores[label], 4),
            }
            for label, _ in ranked
            if emotion_distribution.get(label, 0.0) > 0 or mean_scores[label] >= 0.05
        ]

        flags = self._context_flags(cleaned)
        adjusted_sentiment = sentiment
        if flags["contrast_detected"] and len(chunks) == 1 and sentiment_scores[sentiment] < 0.75:
            adjusted_sentiment = "mixed" if mixed else sentiment
        if flags["possible_sarcasm"] and confidence < 0.80:
            adjusted_sentiment = "mixed"

        tokens = self._tokens(cleaned)
        result = {
            "sentiment": adjusted_sentiment,
            "sentiment_scores": {label: round(score, 4) for label, score in sentiment_scores.items()},
            "confidence": round(confidence, 4),
            "mixed_sentiment": mixed or adjusted_sentiment == "mixed",
            "emotion": dominant_emotion,
            "emotions": emotions,
            "emotion_scores": {label: round(mean_scores[label], 4) for label in EMOTION_LABELS},
            "emotion_distribution": {label: round(emotion_distribution[label], 4) for label in EMOTION_LABELS},
            "dominant_emotion": dominant_emotion,
            "emotion_confidence": round(dominant_confidence, 4),
            "emotion_segments": segment_breakdown,
            "emotion_distribution_method": "Share of analyzed sentence/clause segments whose top predicted emotion is dominant (ambiguous segments excluded from share). Model confidence is the mean model probability per emotion across segments.",
            "evidence": self._evidence(cleaned, tokens),
            "context": flags,
            "chunks_analyzed": len(chunks),
            "sentences_analyzed": len(sentences),
            "segments_analyzed": len(emotion_segments),
            "models": {"sentiment": SENTIMENT_MODEL, "emotion": EMOTION_MODEL},
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        return result


engine = TextAnalysisEngine()
