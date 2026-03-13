import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Variáveis globais para simular persistência do modelo em memória
# Em produção, salvaríamos isso em arquivos .pkl
MODELO_ATUAL = None
ENCODER_ATUAL = None


def train_classifier(movies_list):
    """
    Recebe uma lista de filmes do banco e treina o modelo.
    """
    global MODELO_ATUAL, ENCODER_ATUAL

    # 1. Prepara os dados
    # X = Embeddings (Características matemáticas)
    # y = Gêneros (O que queremos prever)
    X = []
    y = []

    for movie in movies_list:
        if movie.embedding and movie.tmdb_genre:
            X.append(movie.embedding)
            y.append(movie.tmdb_genre.split(',')[0].strip())  # Pega só o primeiro gênero principal

    if len(X) < 2:
        return "Dados insuficientes para treino (mínimo 2 filmes)."

    # 2. Converte textos (Ação, Comédia) em números (0, 1)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 3. Treina o Classificador (Regressão Logística)
    clf = LogisticRegression(random_state=42)
    clf.fit(X, y_encoded)

    # 4. Salva na memória
    MODELO_ATUAL = clf
    ENCODER_ATUAL = le

    return f"Modelo treinado com {len(X)} filmes! Classes aprendidas: {list(le.classes_)}"


def predict_genre(embedding_vector):
    """
    Usa o modelo treinado para adivinhar o gênero baseado no vetor.
    """
    global MODELO_ATUAL, ENCODER_ATUAL

    if not MODELO_ATUAL:
        return "Modelo não treinado"

    # O sklearn espera uma lista de listas (matriz), então colocamos [vetor]
    vector_np = np.array([embedding_vector])

    # Faz a previsão numérica (ex: 0)
    prediction_index = MODELO_ATUAL.predict(vector_np)[0]

    # Converte de volta para texto (ex: "Ação")
    prediction_text = ENCODER_ATUAL.inverse_transform([prediction_index])[0]

    return prediction_text