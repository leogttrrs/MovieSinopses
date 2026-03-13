from typing import Optional, List
from sqlmodel import Field, SQLModel, JSON
from datetime import datetime


class MovieBase(SQLModel):
    tmdb_id: int = Field(index=True, unique=True)
    title: str
    original_synopsis: str
    ai_synopsis: Optional[str] = None
    ai_genre: Optional[str] = None

    tmdb_genre: Optional[str] = None
    ml_genre: Optional[str] = None


class Movie(MovieBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    embedding: List[float] = Field(default=[], sa_type=JSON)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MovieCreate(MovieBase):
    pass