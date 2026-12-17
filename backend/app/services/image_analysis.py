import io
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageStat, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.config import OCR_CACHE_DIR, settings
from app.services import text_analysis

CONTENT_MODEL = "facebook/convnext-tiny-224"
FACE_MODEL = "trpakov/vit-face-expression"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
POSITIVE_LABEL_TERMS = {
    "wedding", "happy", "smile", "flower", "sun", "beach", "celebration", "cake", "garden", "park",
    "puppy", "kitten", "rainbow", "balloon", "festival", "trophy", "love",
}
NEGATIVE_LABEL_TERMS = {
    "grave", "cemetery", "accident", "war", "fire", "flood", "wreck", "broken", "corrosion", "bandage",
    "damage", "crash", "sad", "cry", "mourning", "ruin", "destruction", "blood",
}
SCENE_GROUPS = {
    "people": {"person", "man", "woman", "child", "boy", "girl", "face", "human"},
    "animals": {"dog", "cat", "bird", "horse", "animal", "puppy", "kitten", "fish", "bear", "wolf"},
    "vehicles": {"car", "truck", "bus", "bicycle", "motorcycle", "aircraft", "boat", "train", "vehicle"},
    "nature": {"tree", "mountain", "river", "lake", "beach", "flower", "forest", "grass", "sun", "sky"},
    "food": {"cake", "bread", "pizza", "fruit", "apple", "orange", "food", "plate", "sandwich"},
    "indoor/objects": {"chair", "table", "sofa", "lamp", "book", "keyboard", "monitor", "bottle", "clock"},
}
FACE_LABEL_MAP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happiness",
    "neutral": "neutral",
    "sad": "sadness",
    "surprise": "surprise",
}
FACE_TO_SENTIMENT = {
    "happiness": "positive",
    "neutral": "neutral",
    "surprise": "neutral",
    "anger": "negative",
    "sadness": "negative",
    "fear": "negative",
    "disgust": "negative",
}
LIMITATIONS = [
    "Facial expressions are visual estimates, not evidence of a person's true internal feelings.",
    "ImageNet labels identify likely visual objects; they are not a complete caption or scene understanding.",
    "OCR accuracy depends on image quality; extracted text is displayed exactly as recognised.",
    "Combined sentiment is reported only when at least two independent signals agree.",
]


class ImageValidationError(ValueError):
    pass


class ImageTooLargeError(ImageValidationError):
    pass


class ImageModelError(RuntimeError):
    pass


class ImageAnalysisEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vision_cache: dict[str, tuple[Any, Any, torch.device]] = {}
        self._ocr_reader: Any = None
        self._face_cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))

    def _load_vision(self, name: str, model_id: str) -> tuple[Any, Any, torch.device]:
        with self._lock:
            if name not in self._vision_cache:
                try:
                    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=False)
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model = AutoModelForImageClassification.from_pretrained(model_id, local_files_only=False).to(device)
                    model.eval()
                    self._vision_cache[name] = (processor, model, device)
                except Exception as exc:
                    raise ImageModelError(f"Could not load {name} model '{model_id}': {exc}") from exc
            return self._vision_cache[name]

    def _vision_scores(self, name: str, model_id: str, images: list[Image.Image], top_k: int = 5) -> list[list[dict[str, Any]]]:
        if not images:
            return []
        processor, model, device = self._load_vision(name, model_id)
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
        id2label = model.config.id2label
        results: list[list[dict[str, Any]]] = []
        for row in probabilities:
            ranked = sorted(enumerate(row), key=lambda item: item[1], reverse=True)[:top_k]
            results.append([
                {"label": str(id2label.get(index, index)), "confidence": round(float(score), 4)}
                for index, score in ranked
            ])
        return results

    def _validate_upload(self, filename: str, content_type: str | None, data: bytes) -> tuple[Image.Image, np.ndarray, str]:
        if not data:
            raise ImageValidationError("Uploaded file is empty.")
        if len(data) > settings.max_image_bytes:
            raise ImageTooLargeError(f"Image exceeds {settings.max_image_bytes // (1024 * 1024)} MB limit.")
        extension = Path(filename or "").suffix.lower().lstrip(".")
        if extension not in ALLOWED_EXTENSIONS:
            raise ImageValidationError("Only JPG, JPEG, PNG and WEBP images are supported.")
        if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
            raise ImageValidationError(f"Unsupported content type: {content_type}.")
        try:
            with Image.open(io.BytesIO(data)) as probe:
                probe.verify()
            with Image.open(io.BytesIO(data)) as opened:
                image = opened.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(f"Invalid image file: {exc}") from exc
        if image.width * image.height > settings.max_image_pixels:
            raise ImageValidationError("Image resolution is too large.")
        cv_image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if cv_image is None:
            raise ImageValidationError("Image could not be decoded for face and OCR analysis.")
        return image, cv_image, extension

    def _visual_context(self, labels: list[dict[str, Any]]) -> list[str]:
        hints: list[str] = []
        lower_labels = " ".join(item["label"].lower() for item in labels)
        for category, terms in SCENE_GROUPS.items():
            if any(term in lower_labels for term in terms):
                hints.append(category)
        return hints or ["No dominant scene category inferred"]

    @staticmethod
    def _label_matches(label: str, terms: set[str]) -> bool:
        lower = label.lower()
        return any(term in lower for term in terms)

    def _visual_sentiment(self, image: Image.Image, labels: list[dict[str, Any]]) -> dict[str, Any]:
        score = 0.0
        evidence: list[str] = []
        for item in labels:
            if self._label_matches(item["label"], POSITIVE_LABEL_TERMS):
                score += 0.35 * item["confidence"]
                evidence.append(f"Positive visual label: {item['label']}")
            if self._label_matches(item["label"], NEGATIVE_LABEL_TERMS):
                score -= 0.35 * item["confidence"]
                evidence.append(f"Negative visual label: {item['label']}")
        brightness = ImageStat.Stat(image.convert("L")).mean[0] / 255
        saturation = ImageStat.Stat(image.convert("HSV")).mean[1] / 255
        if brightness > 0.62 and saturation > 0.35:
            score += 0.18
            evidence.append("Bright, saturated colour distribution")
        elif brightness < 0.30:
            score -= 0.18
            evidence.append("Dark, low-brightness colour distribution")
        if score > 0.12:
            label = "positive"
        elif score < -0.12:
            label = "negative"
        else:
            label = "neutral"
            evidence.append("No strong visual sentiment cue detected")
        confidence = round(min(0.92, 0.42 + abs(score)), 4)
        return {"label": label, "confidence": confidence, "evidence": evidence[:6]}

    def _detect_faces(self, image: Image.Image, cv_image: np.ndarray) -> list[dict[str, Any]]:
        if self._face_cascade.empty():
            raise ImageModelError("OpenCV Haar face detector is unavailable.")
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        detected = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
        face_boxes = [] if isinstance(detected, tuple) else detected.tolist()
        faces = sorted(face_boxes, key=lambda box: box[0])[: settings.max_faces]
        crops: list[Image.Image] = []
        boxes: list[dict[str, int]] = []
        for x, y, width, height in faces:
            pad_x, pad_y = int(width * 0.15), int(height * 0.15)
            crop_box = (
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(image.width, x + width + pad_x),
                min(image.height, y + height + pad_y),
            )
            crops.append(image.crop(crop_box))
            boxes.append({"x": x, "y": y, "width": width, "height": height})
        if not crops:
            return []
        predictions = self._vision_scores("face", FACE_MODEL, crops, top_k=7)
        results: list[dict[str, Any]] = []
        for box, scores in zip(boxes, predictions):
            mapped: dict[str, float] = {}
            for item in scores:
                label = FACE_LABEL_MAP.get(item["label"], item["label"])
                mapped[label] = max(mapped.get(label, 0.0), item["confidence"])
            ranked = sorted(mapped.items(), key=lambda item: item[1], reverse=True)
            results.append({
                "box": box,
                "dominant_expression": ranked[0][0],
                "confidence": round(ranked[0][1], 4),
                "scores": [{"label": label, "confidence": round(score, 4)} for label, score in ranked],
            })
        return results

    def _load_ocr(self) -> Any:
        with self._lock:
            if self._ocr_reader is None:
                try:
                    import easyocr

                    self._ocr_reader = easyocr.Reader(
                        ["en"],
                        gpu=torch.cuda.is_available(),
                        model_storage_directory=str(OCR_CACHE_DIR),
                        verbose=False,
                    )
                except Exception as exc:
                    raise ImageModelError(f"Could not load EasyOCR: {exc}") from exc
            return self._ocr_reader

    def _ocr_analysis(self, cv_image: np.ndarray) -> dict[str, Any]:
        try:
            reader = self._load_ocr()
            raw = reader.readtext(cv_image, detail=1, paragraph=False)
            segments = [
                {"text": str(text).strip(), "confidence": round(float(confidence), 4)}
                for _, text, confidence in raw
                if str(text).strip() and float(confidence) >= 0.20
            ]
            if not segments:
                return {"status": "no_text_detected", "engine": "EasyOCR", "text": "", "segments": [], "sentiment": None}
            text = " ".join(segment["text"] for segment in segments)
            if len(text.strip()) < 3:
                return {"status": "no_text_detected", "engine": "EasyOCR", "text": text, "segments": segments, "sentiment": None}
            average_confidence = round(sum(segment["confidence"] for segment in segments) / len(segments), 4)
            if average_confidence < 0.30:
                return {
                    "status": "low_confidence",
                    "engine": "EasyOCR",
                    "text": text,
                    "segments": segments[:20],
                    "average_confidence": average_confidence,
                    "sentiment": None,
                }
            analysed = text_analysis.engine.analyze(text)
            return {
                "status": "success",
                "engine": "EasyOCR",
                "text": text,
                "segments": segments[:20],
                "average_confidence": average_confidence,
                "sentiment": {
                    "label": analysed["sentiment"],
                    "confidence": analysed["confidence"],
                    "mixed": analysed["mixed_sentiment"],
                    "emotions": analysed["emotions"][:4],
                    "evidence": analysed["evidence"][:8],
                },
            }
        except ImageModelError as exc:
            return {"status": "unavailable", "engine": "EasyOCR", "text": "", "segments": [], "sentiment": None, "error": str(exc)}
        except Exception as exc:
            return {"status": "failed", "engine": "EasyOCR", "text": "", "segments": [], "sentiment": None, "error": str(exc)}

    @staticmethod
    def _combine(visual: dict[str, Any], faces: list[dict[str, Any]], ocr: dict[str, Any]) -> dict[str, Any]:
        sources: list[tuple[str, float, str]] = []
        visual_label = visual["sentiment"]["label"]
        visual_confidence = visual["sentiment"]["confidence"]
        if visual_confidence >= 0.45:
            sources.append((visual_label, visual_confidence, "visual cues"))
        if faces:
            best = max(faces, key=lambda face: face["confidence"])
            sentiment = FACE_TO_SENTIMENT.get(best["dominant_expression"], "neutral")
            if best["confidence"] >= 0.45:
                sources.append((sentiment, best["confidence"], "facial expression"))
        ocr_sentiment = ocr.get("sentiment")
        if ocr_sentiment and ocr_sentiment["confidence"] >= 0.45:
            sources.append((ocr_sentiment["label"], ocr_sentiment["confidence"], "extracted text"))
        counts = Counter(source[0] for source in sources)
        if counts and counts.most_common(1)[0][1] >= 2:
            label = counts.most_common(1)[0][0]
            matching = [source for source in sources if source[0] == label]
            confidence = round(sum(source[1] for source in matching) / len(matching), 4)
            return {
                "label": label,
                "confidence": confidence,
                "sufficient_evidence": True,
                "basis": [f"{name}: {score:.0%}" for _, score, name in sources],
                "note": "Combined from agreeing independent signals.",
            }
        return {
            "label": "insufficient_evidence",
            "confidence": 0.0,
            "sufficient_evidence": False,
            "basis": [f"{name}: {score:.0%}" for _, score, name in sources],
            "note": "Signals did not agree strongly enough for a combined result.",
        }

    def analyze(self, filename: str, content_type: str | None, data: bytes) -> dict[str, Any]:
        started = time.perf_counter()
        image, cv_image, extension = self._validate_upload(filename, content_type, data)
        labels = self._vision_scores("content", CONTENT_MODEL, [image])[0]
        visual = {
            "model": CONTENT_MODEL,
            "labels": labels,
            "description": "Top image labels: " + ", ".join(f"{item['label']} ({item['confidence']:.0%})" for item in labels[:3]),
            "scene_hints": self._visual_context(labels),
            "sentiment": self._visual_sentiment(image, labels),
        }
        faces = self._detect_faces(image, cv_image)
        facial = {
            "model": FACE_MODEL,
            "detector": "OpenCV Haar cascade",
            "faces_detected": len(faces),
            "predictions": faces,
            "note": "Estimates visible expressions only; they do not reveal true internal feelings.",
        }
        ocr = self._ocr_analysis(cv_image)
        return {
            "filename": filename,
            "extension": extension,
            "content_type": content_type or "unknown",
            "size_bytes": len(data),
            "dimensions": {"width": image.width, "height": image.height},
            "visual": visual,
            "facial": facial,
            "ocr": ocr,
            "combined": self._combine(visual, faces, ocr),
            "limitations": LIMITATIONS,
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
        }


engine = ImageAnalysisEngine()
