import google.generativeai as genai
from sentence_transformers import SentenceTransformer, util
import os
import time

# 1. Configura a API do Google Gemini
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)
    # Trocamos para 'gemini-pro' que é a versão estável mais comum
    model = genai.GenerativeModel('gemini-2.5-flash')
else:
    print("ALERTA: GEMINI_API_KEY não encontrada no .env")
    model = None

# 2. Mantemos o modelo de Embeddings LOCAL (CPU)
# Isso garante que a busca por similaridade continue funcionando grátis e offline
print("Carregando modelo de Vetores local (CPU)... aguarde...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
print("Modelo carregado!")


def generate_improved_synopsis(title: str, original_overview: str) -> str:
    """Usa o Gemini para reescrever a sinopse."""
    if not model:
        return "[ERRO] Chave Gemini não configurada."

    prompt = f"""
    Atue como um crítico de cinema especializado.
    Filme: {title}
    Sinopse original base: {original_overview}

    Sua tarefa: Escreva uma sinopse comercial, cativante e bem escrita em Português do Brasil.
    Melhore o texto original, corrigindo erros e tornando-o mais atrativo.
    NÃO invente fatos que não existem no filme. Máximo de 5 linhas.
    """

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"[ERRO GEMINI] Não foi possível gerar: {str(e)}"


def generate_spoiler_summary(title: str) -> str:
    """Usa o Gemini para contar o final do filme."""
    if not model:
        return "[ERRO] Chave Gemini não configurada."

    prompt = f"Faça um resumo curto do filme '{title}', mas foque em contar o FINAL e os PLOT TWISTS principais. Avise que tem spoilers."

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"[ERRO GEMINI] {str(e)}"


def classify_genre_local(synopsis: str) -> str:
    """
    Agora podemos usar o Gemini também para classificar o gênero,
    já que ele é 'inteligente' o suficiente para isso.
    """
    if not model:
        return "Gênero Desconhecido (Sem API)"

    lista_generos = "Ação, Drama, Comédia, Terror, Ficção Científica, Romance, Fantasia"

    prompt = f"""
    Analise a sinopse abaixo e classifique em APENAS UMA categoria desta lista: {lista_generos}.
    Responda APENAS com a palavra da categoria.
    Sinopse: {synopsis}
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except:
        return "Gênero não identificado"


def get_embedding(text: str) -> list:
    """
    ESTE CONTINUA REAL E LOCAL!
    Usa a biblioteca sentence-transformers na sua CPU.
    """
    return embedding_model.encode(text).tolist()


def find_similar_movies(current_embedding: list, all_movies_in_db: list):
    """
    Cálculo matemático local (Cosseno).
    """
    if not all_movies_in_db:
        return []

    results = []
    for movie in all_movies_in_db:
        if not movie.embedding:
            continue

        score = util.cos_sim(current_embedding, movie.embedding)[0][0].item()

        results.append({
            "title": movie.title,
            "score": round(score, 4)
        })

    results = sorted(results, key=lambda x: x['score'], reverse=True)
    return results[:3]