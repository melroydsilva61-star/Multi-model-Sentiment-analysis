from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import models
from app.db.database import get_db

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
