print("DEBUG BH: 1. Iniciando bert_helper...")
import os

# Desactivar CUDA para evitar crasheos silenciosos de PyTorch con tarjetas gráficas incompatibles
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
print("DEBUG BH: 2. CUDA desactivado en bert_helper.")

from sentence_transformers import SentenceTransformer
print("DEBUG BH: 3. SentenceTransformer importado.")
import numpy as np
print("DEBUG BH: 3.5. Numpy importado en bert_helper.")
from config import Config
print("DEBUG BH: 4. Config importado en bert_helper.")

class BERTEmbedder:
    _model = None

    @classmethod
    def get_model(cls):
        if cls._model is None:
            print(f"Loading BERT model: {Config.BERT_MODEL}...")
            # Forzar 'cpu' por defecto para evitar incompatibilidades de CUDA con PyTorch
            device = os.environ.get("BERT_DEVICE", "cpu")
            print(f"Using device: {device}")
            cls._model = SentenceTransformer(Config.BERT_MODEL, device=device)
            print("BERT model loaded successfully.")
        return cls._model

    @classmethod
    def get_embedding(cls, text):
        """Genera un embedding para un único texto. Retorna una lista de floats."""
        model = cls.get_model()
        if isinstance(text, list):
            return cls.get_embeddings_batch(text)
        
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    @classmethod
    def get_embeddings_batch(cls, texts):
        """Genera embeddings para una lista de textos. Retorna una lista de listas de floats."""
        model = cls.get_model()
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
