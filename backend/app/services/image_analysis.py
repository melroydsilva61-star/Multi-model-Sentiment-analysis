import io
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import to_tensor
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.config import OCR_CACHE_DIR, OPENCV_MODEL_DIR, settings
from app.services import text_analysis

CONTENT_MODEL = "facebook/convnext-tiny-224"
FACE_MODEL = "trpakov/vit-face-expression"
DETECTION_MODEL = "torchvision/ssdlite320_mobilenet_v3_large"
YUNET_MODEL_ID = "opencv/face_detection_yunet"
YUNET_MODEL_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_PATH = OPENCV_MODEL_DIR / YUNET_MODEL_FILE
OBJECT_CONFIDENCE_THRESHOLD = 0.35
OBJECT_NMS_THRESHOLD = 0.45
FACE_DETECTION_THRESHOLD = 0.75
FACE_NMS_THRESHOLD = 0.30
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
COCO_CATEGORIES = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta["categories"]
SCENE_KEYWORDS = {
    "indoor": {"chair", "couch", "sofa", "bed", "dining table", "book", "laptop", "keyboard", "mouse", "monitor", "tv", "bottle", "cup", "sink", "toilet", "vase"},
    "outdoor": {"car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "traffic light", "stop sign", "bench", "tree", "grass", "sky"},
    "people": {"person"},
    "animals": {"dog", "cat", "horse", "cow", "sheep", "bird", "fish", "rabbit", "bear", "zebra", "giraffe"},
    "vehicles": {"car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat", "train", "traffic light"},
    "food": {"apple", "banana", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "bowl", "fork", "knife", "spoon"},
    "nature": {"tree", "grass", "sky", "bird", "cat", "dog", "horse", "sheep", "cow", "potted plant"},
}
CLUE_LABELS = {
    "celebration": {"cake", "balloon", "party"},
    "work/study": {"laptop", "book", "keyboard", "monitor", "desk"},
    "travel": {"car", "train", "airplane", "boat", "bus", "suitcase"},
    "pet/animal": {"dog", "cat", "horse", "bird", "fish"},
    "dining": {"bowl", "plate", "fork", "knife", "spoon", "pizza", "sandwich", "cake"},
}
NON_HUMAN_ANIMALS = {"dog", "cat", "horse", "cow", "sheep", "bird", "fish", "rabbit", "bear", "zebra", "giraffe"}
VISUAL_POSITIVE_LABELS = {"cake", "flower", "potted plant"}
VISUAL_NEGATIVE_LABELS: set[str] = set()
LIMITATIONS = [
    "Facial expressions are visual estimates, not evidence of a person's true internal feelings.",
    "Object detections are COCO-class localizations; ImageNet labels are kept only as secondary classification evidence.",
    "Scene and activity descriptions are supported only by detected objects, visible text and image statistics.",
    "OCR accuracy depends on image quality; extracted text is displayed exactly as recognised.",
    "Combined sentiment is reported only when independent signals agree with sufficient confidence.",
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
        self._detector: Any = None
        self._face_cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        self._profile_cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"))
        self._yunet: Any = None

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
                image = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(f"Invalid image file: {exc}") from exc
        if image.width * image.height > settings.max_image_pixels:
            raise ImageValidationError("Image resolution is too large.")
        cv_image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        return image, cv_image, extension

    def _load_detector(self) -> Any:
        with self._lock:
            if self._detector is None:
                try:
                    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
                    model = ssdlite320_mobilenet_v3_large(weights=weights)
                    model.eval()
                    self._detector = (model, weights.meta["categories"])
                except Exception as exc:
                    raise ImageModelError(f"Could not load object detector '{DETECTION_MODEL}': {exc}") from exc
            return self._detector

    def _detect_objects(self, image: Image.Image) -> list[dict[str, Any]]:
        model, categories = self._load_detector()
        tensor = to_tensor(image)
        with torch.no_grad():
            outputs = model([tensor])[0]
        boxes = outputs["boxes"].cpu().numpy().astype(float)
        labels = outputs["labels"].cpu().numpy().astype(int)
        scores = outputs["scores"].cpu().numpy().astype(float)
        keep = scores >= OBJECT_CONFIDENCE_THRESHOLD
        boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
        if not len(scores):
            return []
        indices: list[int] = []
        for label in np.unique(labels):
            class_indices = np.where(labels == label)[0]
            class_scores = scores[class_indices]
            for index in class_indices[np.argsort(class_scores)[::-1]]:
                x1, y1, x2, y2 = boxes[index]
                area = max(0.0, (x2 - x1) * (y2 - y1))
                redundant = False
                for chosen in indices:
                    if labels[chosen] != label:
                        continue
                    cx1, cy1, cx2, cy2 = boxes[chosen]
                    inter_x = max(0.0, min(x2, cx2) - max(x1, cx1))
                    inter_y = max(0.0, min(y2, cy2) - max(y1, cy1))
                    union = area + max(0.0, (cx2 - cx1) * (cy2 - cy1)) - inter_x * inter_y
                    if union > 0 and inter_x * inter_y / union > OBJECT_NMS_THRESHOLD:
                        redundant = True
                        break
                if not redundant:
                    indices.append(int(index))
        results: list[dict[str, Any]] = []
        for index in indices:
            x1, y1, x2, y2 = boxes[index]
            results.append({
                "label": str(categories[int(labels[index])]),
                "confidence": round(float(scores[index]), 4),
                "box": {
                    "x": round(float(x1)),
                    "y": round(float(y1)),
                    "width": round(float(x2 - x1)),
                    "height": round(float(y2 - y1)),
                },
            })
        return sorted(results, key=lambda item: item["confidence"], reverse=True)[: settings.max_faces * 2]

    def _dedupe_labels(self, labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        results: list[dict[str, Any]] = []
        for item in labels:
            key = " ".join(item["label"].lower().replace("-", " ").replace("_", " ").split())
            if key in seen:
                continue
            seen.add(key)
            results.append(item)
        return results

    def _visual_context(self, labels: list[dict[str, Any]]) -> list[str]:
        hints: list[str] = []
        names = {item["label"].lower() for item in labels}
        for category, terms in SCENE_KEYWORDS.items():
            if names.intersection(terms):
                hints.append(category)
        return hints or ["no reliable scene category inferred"]

    def _visual_sentiment(self, image: Image.Image, objects: list[dict[str, Any]], faces: list[dict[str, Any]], ocr_sentiment: dict[str, Any] | None) -> dict[str, Any]:
        score = 0.0
        evidence: list[str] = []
        signals: list[dict[str, Any]] = []
        if faces:
            best = max(faces, key=lambda face: face["confidence"])
            sentiment = FACE_TO_SENTIMENT.get(best["dominant_expression"])
            if sentiment and best["confidence"] >= 0.60:
                weight = (best["confidence"] - 0.50) * 0.8
                score += {"positive": weight, "negative": -weight, "neutral": 0.0}[sentiment]
                evidence.append(f"Facial expression: {best['dominant_expression']} ({best['confidence']:.0%})")
                signals.append({"source": "facial expression", "label": sentiment, "confidence": best["confidence"]})
        names = {item["label"].lower() for item in objects}
        for label in names.intersection(VISUAL_POSITIVE_LABELS):
            score += 0.08
            evidence.append(f"Contextual object: {label}")
            signals.append({"source": "object context", "label": "positive", "confidence": 0.55})
        if ocr_sentiment and ocr_sentiment.get("confidence", 0) >= 0.55:
            text_sentiment = ocr_sentiment["label"]
            if text_sentiment in {"positive", "negative"}:
                score += 0.30 if text_sentiment == "positive" else -0.30
                evidence.append(f"Visible text sentiment: {text_sentiment} ({ocr_sentiment['confidence']:.0%})")
                signals.append({"source": "visible text", "label": text_sentiment, "confidence": ocr_sentiment["confidence"]})
        brightness = ImageStat.Stat(image.convert("L")).mean[0] / 255
        saturation = ImageStat.Stat(image.convert("HSV")).mean[1] / 255
        if brightness > 0.62 and saturation > 0.35:
            score += 0.06
            evidence.append("Bright, saturated colour distribution")
        elif brightness < 0.30:
            score -= 0.06
            evidence.append("Dark, low-brightness colour distribution")
        if score > 0.15:
            label = "positive"
        elif score < -0.15:
            label = "negative"
        else:
            label = "neutral"
            evidence.append("No strong independent visual sentiment evidence")
        confidence = round(min(0.95, 0.50 + abs(score)), 4) if signals else round(0.50 + abs(score), 4)
        return {
            "label": label,
            "confidence": confidence,
            "evidence": evidence[:8],
            "signals": signals,
            "uncertain": not bool(signals),
            "note": "Confidence is heuristic evidence strength, not a calibrated classifier probability.",
        }

    def _load_yunet(self, width: int, height: int) -> Any:
        with self._lock:
            if self._yunet is None:
                if not YUNET_MODEL_PATH.exists():
                    try:
                        from huggingface_hub import hf_hub_download

                        hf_hub_download(YUNET_MODEL_ID, YUNET_MODEL_FILE, local_dir=str(OPENCV_MODEL_DIR))
                    except Exception as exc:
                        raise ImageModelError(f"Could not download YuNet face detector: {exc}") from exc
                try:
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(YUNET_MODEL_PATH),
                        "",
                        (width, height),
                        score_threshold=FACE_DETECTION_THRESHOLD,
                        nms_threshold=FACE_NMS_THRESHOLD,
                        top_k=5000,
                    )
                except Exception as exc:
                    raise ImageModelError(f"Could not load YuNet face detector: {exc}") from exc
            self._yunet.setInputSize((width, height))
            return self._yunet

    def _face_boxes(self, cv_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        height, width = cv_image.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        try:
            detector = self._load_yunet(width, height)
            ok, detected = detector.detect(cv_image)
            if ok and detected is not None:
                for row in detected:
                    boxes.append((int(row[0]), int(row[1]), int(row[2]), int(row[3])))
        except ImageModelError:
            pass
        if boxes:
            return self._merge_boxes(boxes, width, height)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        min_side = min(height, width)
        min_size = max(20, min_side // 40)
        for cascade in (self._face_cascade, self._profile_cascade):
            if cascade.empty():
                continue
            found = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(min_size, min_size))
            found = [] if isinstance(found, tuple) else found.tolist()
            boxes.extend((int(x), int(y), int(w), int(h)) for x, y, w, h in found)
        return self._merge_boxes(boxes, width, height)

    @staticmethod
    def _inside_box(face: tuple[int, int, int, int], boxes: list[dict[str, int]]) -> bool:
        fx, fy, fw, fh = face
        fcx, fcy = fx + fw / 2, fy + fh / 2
        for box in boxes:
            bx, by, bw, bh = box["x"], box["y"], box["width"], box["height"]
            if bx <= fcx <= bx + bw and by <= fcy <= by + bh and fw * fh <= 4 * bw * bh:
                return True
        return False

    @staticmethod
    def _merge_boxes(boxes: list[tuple[int, int, int, int]], width: int, height: int) -> list[tuple[int, int, int, int]]:
        chosen: list[tuple[int, int, int, int]] = []
        for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
            x, y, w, h = box
            if w < 16 or h < 16:
                continue
            cx, cy = x + w / 2, y + h / 2
            duplicate = False
            for ox, oy, ow, oh in chosen:
                if abs(cx - (ox + ow / 2)) < 0.45 * max(w, ow) and abs(cy - (oy + oh / 2)) < 0.45 * max(h, oh):
                    duplicate = True
                    break
            if not duplicate:
                chosen.append((max(0, x), max(0, y), min(width - x, w), min(height - y, h)))
        return chosen[: settings.max_faces]

    def _detect_faces(self, image: Image.Image, cv_image: np.ndarray, objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faces = self._face_boxes(cv_image)
        animal_boxes = [item["box"] for item in objects if item["label"].lower() in NON_HUMAN_ANIMALS]
        faces = [box for box in faces if not self._inside_box(box, animal_boxes)]
        crops: list[Image.Image] = []
        boxes: list[dict[str, int]] = []
        for x, y, width, height in faces:
            pad_x, pad_y = int(width * 0.12), int(height * 0.12)
            crop_box = (
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(image.width, x + width + pad_x),
                min(image.height, y + height + pad_y),
            )
            crop = image.crop(crop_box)
            if crop.width < 8 or crop.height < 8:
                continue
            crops.append(crop)
            boxes.append({"x": x, "y": y, "width": width, "height": height})
        if not crops:
            return []
        predictions = self._vision_scores("face", FACE_MODEL, crops, top_k=7)
        person_boxes = [item["box"] for item in objects if item["label"].lower() == "person"]
        results: list[dict[str, Any]] = []
        for index, (box, scores) in enumerate(zip(boxes, predictions), start=1):
            mapped: dict[str, float] = {}
            for item in scores:
                label = FACE_LABEL_MAP.get(item["label"].lower(), item["label"].lower())
                mapped[label] = max(mapped.get(label, 0.0), item["confidence"])
            ranked = sorted(mapped.items(), key=lambda item: item[1], reverse=True)
            uncertain = ranked[0][1] < 0.55 or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.10)
            if uncertain and not self._inside_box((box["x"], box["y"], box["width"], box["height"]), person_boxes):
                continue
            results.append({
                "face_id": len(results) + 1,
                "box": box,
                "dominant_expression": "uncertain" if uncertain else ranked[0][0],
                "confidence": round(ranked[0][1], 4),
                "scores": [{"label": label, "confidence": round(score, 4)} for label, score in ranked],
                "note": "Observable facial-expression estimate only; not an internal emotional state.",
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
    def _combine(
        visual: dict[str, Any],
        faces: list[dict[str, Any]],
        ocr: dict[str, Any],
        scene: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        sources: list[dict[str, Any]] = []
        for signal in visual["sentiment"]["signals"]:
            sources.append({**signal, "group": signal["source"]})
        if faces:
            best = max(faces, key=lambda face: face["confidence"])
            if best["dominant_expression"] in FACE_TO_SENTIMENT and best["confidence"] >= 0.55:
                sources.append({
                    "source": "facial expression",
                    "group": "facial expression",
                    "label": FACE_TO_SENTIMENT[best["dominant_expression"]],
                    "confidence": best["confidence"],
                })
        ocr_sentiment = ocr.get("sentiment")
        if ocr_sentiment and ocr_sentiment["confidence"] >= 0.55:
            sources.append({"source": "extracted text", "group": "extracted text", "label": ocr_sentiment["label"], "confidence": ocr_sentiment["confidence"]})
        scene_cue = scene.get("sentiment_cue")
        if scene_cue:
            sources.append({"source": scene_cue["description"], "group": "scene context", "label": scene_cue["sentiment"], "confidence": scene_cue["confidence"]})
        if objects and scene.get("category") in {"celebration", "work/study", "dining"}:
            sources.append({
                "source": "object-supported scene context",
                "group": "scene context",
                "label": "positive" if scene["category"] == "celebration" else "neutral",
                "confidence": min(0.65, max(item["confidence"] for item in objects)),
            })
        groups: dict[str, dict[str, Any]] = {}
        for source in sources:
            current = groups.get(source["group"])
            if current is None or source["confidence"] > current["confidence"]:
                groups[source["group"]] = source
        votes = list(groups.values())
        counts = Counter(source["label"] for source in votes)
        basis = [f"{source['source']}: {source['label']} ({source['confidence']:.0%})" for source in votes]
        if counts and counts.most_common(1)[0][1] >= 2:
            label = counts.most_common(1)[0][0]
            matching = [source for source in votes if source["label"] == label]
            confidence = round(sum(source["confidence"] for source in matching) / len(matching), 4)
            conflicts = [f"{source['source']}: {source['label']}" for source in votes if source["label"] != label]
            return {
                "label": label,
                "confidence": confidence,
                "sufficient_evidence": True,
                "basis": basis,
                "conflicting_signals": conflicts,
                "signal_groups": list(groups.keys()),
                "note": "Combined from at least two independent agreeing evidence groups.",
            }
        return {
            "label": "insufficient_evidence",
            "confidence": 0.0,
            "sufficient_evidence": False,
            "basis": basis,
            "conflicting_signals": [f"{source['source']}: {source['label']}" for source in votes],
            "signal_groups": list(groups.keys()),
            "note": "Independent signals did not agree strongly enough for a combined interpretation.",
        }

    def _scene_understanding(self, objects: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
        names = {item["label"].lower() for item in objects}
        category_hits: list[str] = []
        for category, terms in SCENE_KEYWORDS.items():
            if names.intersection(terms):
                category_hits.append(category)
        clues: list[str] = []
        for clue, terms in CLUE_LABELS.items():
            if names.intersection(terms):
                clues.append(clue)
        if not category_hits:
            category = "uncertain"
            description = "No reliable scene category could be inferred from localized objects."
        else:
            category = ", ".join(category_hits)
            parts = []
            if "person" in names:
                parts.append("people are visible")
            if "animals" in category_hits:
                parts.append("animals are visible")
            if clues:
                parts.append("context suggests " + ", ".join(clues))
            parts.append("the setting appears consistent with " + ", ".join(category_hits))
            description = "; ".join(part.capitalize() for part in parts) + "."
        sentiment_cue = None
        if "celebration" in clues:
            sentiment_cue = {"description": "celebration context", "sentiment": "positive", "confidence": 0.62}
        return {
            "category": category,
            "description": description,
            "evidence": sorted(names)[:12],
            "contextual_clues": clues,
            "supporting_classification_labels": [item["label"] for item in labels[:3]],
            "sentiment_cue": sentiment_cue,
        }

    def analyze(self, filename: str, content_type: str | None, data: bytes) -> dict[str, Any]:
        started = time.perf_counter()
        image, cv_image, extension = self._validate_upload(filename, content_type, data)
        objects = self._detect_objects(image)
        classification_labels = self._dedupe_labels(self._vision_scores("content", CONTENT_MODEL, [image])[0])
        supported_labels = [item for item in classification_labels if item["confidence"] >= 0.20]
        faces = self._detect_faces(image, cv_image, objects)
        ocr = self._ocr_analysis(cv_image)
        scene = self._scene_understanding(objects, supported_labels)
        visual = {
            "model": DETECTION_MODEL,
            "classification_model": CONTENT_MODEL,
            "labels": objects,
            "classification_labels": supported_labels,
            "weak_classification_labels": [
                item for item in classification_labels if item["confidence"] < 0.20
            ],
            "description": (
                "Localized objects: " + ", ".join(f"{item['label']} ({item['confidence']:.0%})" for item in objects[:3])
                if objects else "No objects met the detection confidence threshold."
            ),
            "scene_hints": self._visual_context(objects),
            "sentiment": self._visual_sentiment(image, objects, faces, ocr.get("sentiment")),
            "confidence_threshold": OBJECT_CONFIDENCE_THRESHOLD,
            "note": "Label percentages are object-detection confidences, not image area or calibrated certainty.",
        }
        facial = {
            "model": FACE_MODEL,
            "detector": "OpenCV YuNet with Haar fallback",
            "faces_detected": len(faces),
            "predictions": faces,
            "note": "Estimates visible expressions only; they do not reveal true internal feelings.",
        }
        return {
            "filename": filename,
            "extension": extension,
            "content_type": content_type or "unknown",
            "size_bytes": len(data),
            "dimensions": {"width": image.width, "height": image.height},
            "visual": visual,
            "scene": scene,
            "facial": facial,
            "ocr": ocr,
            "combined": self._combine(visual, faces, ocr, scene, objects),
            "limitations": LIMITATIONS,
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
        }


engine = ImageAnalysisEngine()
