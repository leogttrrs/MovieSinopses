import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("ERRO: Chave GEMINI_API_KEY não encontrada no .env")
else:
    genai.configure(api_key=api_key)

    print(f"Consultando modelos disponíveis para a chave: {api_key[:5]}...")

    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"- {m.name}")
    except Exception as e:
        print(f"Erro ao conectar: {e}")