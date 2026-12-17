import json
from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.db import models
from app.db.database import get_db
from app.services import image_analysis, text_analysis

router = APIRouter()


class AnalysisCreate(BaseModel):
    modality: str
    input_type: str
    result: str | None = None


class AnalysisRead(BaseModel):
    id: int
    modality: str
    input_type: str
    status: str
    result: str | None
    created_at: datetime | None

    class Config:
        from_attributes = True


@router.post('/analyses', response_model=AnalysisRead, status_code=201)
def create_analysis(payload: AnalysisCreate, db: Session = Depends(get_db)):
    item = models.Analysis(
        modality=payload.modality,
        input_type=payload.input_type,
        status='pending',
        result=payload.result,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@router.get('/analyses', response_model=list[AnalysisRead])
def list_analyses(db: Session = Depends(get_db)):
    return db.query(models.Analysis).order_by(models.Analysis.id.desc()).all()


class TextAnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=settings.max_text_chars)


@router.post('/text/analyze')
def analyze_text(payload: TextAnalysisRequest, db: Session = Depends(get_db)):
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail='Text must not be empty.')
    try:
        result = text_analysis.engine.analyze(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except text_analysis.ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Text analysis failed: {exc}') from exc

    record = models.Analysis(
        modality='text',
        input_type='text',
        status='completed',
        result=json.dumps(result),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {'id': record.id, **result}


@router.post('/image/analyze')
def analyze_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    try:
        data = file.file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Could not read uploaded file: {exc}') from exc
    try:
        result = image_analysis.engine.analyze(file.filename or 'upload', file.content_type, data)
    except image_analysis.ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except image_analysis.ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except image_analysis.ImageModelError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f'Image analysis failed: {exc}') from exc

    record = models.Analysis(
        modality='image',
        input_type=file.content_type or 'image',
        status='completed',
        result=json.dumps(result),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {'id': record.id, **result}
