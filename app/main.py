from fastapi import FastAPI, Depends, HTTPException
from sqlmodel import Session, select
from .database import create_db_and_tables, get_session
from .models import Movie
from .services import tmdb_service, ai_service, ml_service

app = FastAPI(title="CineAI Integration")


@app.on_event("startup")
def on_startup():
    create_db_and_tables()


@app.post("/movies/process")
def process_movie(movie_name: str, session: Session = Depends(get_session)):
    tmdb_data = tmdb_service.get_movie_details(movie_name)
    if not tmdb_data:
        raise HTTPException(status_code=404, detail="Filme não encontrado no TMDB")

    existing = session.exec(select(Movie).where(Movie.tmdb_id == tmdb_data['tmdb_id'])).first()
    if existing:
        return {"message": "Filme já está na base", "movie": existing}

    print(f"Processando filme: {tmdb_data['title']}...")

    ai_synopsis = ai_service.generate_improved_synopsis(tmdb_data['title'], tmdb_data['overview'])
    gemini_genre = ai_service.classify_genre_local(ai_synopsis)
    real_genre = tmdb_data.get('genres')

    vector = ai_service.get_embedding(ai_synopsis)
    predicted_genre = ml_service.predict_genre(vector)

    new_movie = Movie(
        tmdb_id=tmdb_data['tmdb_id'],
        title=tmdb_data['title'],
        original_synopsis=tmdb_data['overview'],
        ai_synopsis=ai_synopsis,
        ai_genre=gemini_genre,
        tmdb_genre=real_genre,
        ml_genre=predicted_genre,
        embedding=vector
    )

    session.add(new_movie)
    session.commit()
    session.refresh(new_movie)

    return new_movie


@app.post("/admin/train")
def train_model(session: Session = Depends(get_session)):
    movies = session.exec(select(Movie)).all()

    result = ml_service.train_classifier(movies)

    return {"message": result}


@app.get("/movies/{movie_id}/spoiler")
def get_spoiler(movie_id: int, session: Session = Depends(get_session)):
    movie = session.get(Movie, movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Filme não encontrado na base local")

    spoiler_text = ai_service.generate_spoiler_summary(movie.title)
    return {"movie": movie.title, "spoiler_summary": spoiler_text}


@app.get("/movies/{movie_id}/similar")
def get_recommendations(movie_id: int, session: Session = Depends(get_session)):
    target_movie = session.get(Movie, movie_id)
    if not target_movie:
        raise HTTPException(status_code=404, detail="Filme não encontrado")

    all_movies = session.exec(select(Movie).where(Movie.id != movie_id)).all()

    recommendations = ai_service.find_similar_movies(target_movie.embedding, all_movies)

    return {"movie": target_movie.title, "similar_in_db": recommendations}