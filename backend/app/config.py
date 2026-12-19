import os

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent
MODEL_CACHE_DIR = ROOT_DIR / "models" / "huggingface"
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OCR_CACHE_DIR = ROOT_DIR / "models" / "easyocr"
OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OPENCV_MODEL_DIR = ROOT_DIR / "models" / "opencv"
OPENCV_MODEL_DIR.mkdir(parents=True, exist_ok=True)
TORCH_CACHE_DIR = ROOT_DIR / "models" / "torch"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("EASYOCR_MODULE_PATH", str(OCR_CACHE_DIR))


class Settings(BaseSettings):
    app_name: str = "Multimodal Sentiment & Emotion Intelligence System"
    api_prefix: str = "/api"
    database_path: Path = ROOT_DIR / "data" / "sentiment.db"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    max_text_chars: int = 10000
    max_chunk_chars: int = 1200
    max_image_bytes: int = 12 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_faces: int = 10


    model_config = SettingsConfigDict(env_file=".env", env_prefix="APP_", extra="ignore")


settings = Settings()
