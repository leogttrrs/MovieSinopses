import requests
import os
from fastapi import HTTPException

# Carrega a chave do ambiente
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"


def get_movie_details(movie_name: str):
    """
    Busca um filme pelo nome na API do TMDB.
    Retorna um dicionário com ID, Título, Sinopse e Data.
    """
    if not TMDB_API_KEY:
        raise HTTPException(status_code=500, detail="TMDB API Key não configurada.")

    # 1. Endpoint de Busca (Search)
    search_url = f"{BASE_URL}/search/movie"
    params = {
        "api_key": TMDB_API_KEY,
        "query": movie_name,
        "language": "pt-BR",  # Força resultados em português
        "page": 1
    }

    try:
        response = requests.get(search_url, params=params, timeout=10)
        response.raise_for_status()  # Levanta erro se der 400/500
        data = response.json()
    except requests.RequestException as e:
        print(f"Erro ao conectar no TMDB: {e}")
        return None

    if not data.get('results'):
        return None

    # Pega o primeiro resultado da busca (o mais provável)
    first_result = data['results'][0]

    movie_id = first_result['id']
    details_url = f"{BASE_URL}/movie/{movie_id}"

    try:
        resp_details = requests.get(details_url, params={"api_key": TMDB_API_KEY, "language": "pt-BR"})
        data_details = resp_details.json()

        # Pega o nome dos gêneros e junta numa string (ex: "Ação, Ficção")
        genres = ", ".join([g['name'] for g in data_details.get('genres', [])])
    except:
        genres = "Desconhecido"

    return {
        "tmdb_id": first_result['id'],
        "title": first_result['title'],
        "overview": first_result['overview'],
        "release_date": first_result.get('release_date'),
        "genres": genres  # <--- NOVO CAMPO
    }