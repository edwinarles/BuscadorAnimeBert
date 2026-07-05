import os
import sys
import numpy as np

# Desactivar CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Cambiar el path para importar localmente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import Database, db
from search_system import SearchEngine
from search_system.bert_helper import BERTEmbedder
from utils import normalizar_texto

def run():
    print("Iniciando check_system...")
    Database.init_db()
    
    # 1. Verificar colección 'animes'
    total = db.db.animes.count_documents({})
    con_emb = db.db.animes.count_documents({"embedding": {"$exists": True}})
    print(f"Total animes en MongoDB: {total}")
    print(f"Animes con embedding en MongoDB: {con_emb}")
    
    # 2. Verificar embeddings.npy
    npy_path = os.path.join(os.path.dirname(__file__), "..", "embeddings.npy")
    if os.path.exists(npy_path):
        emb_array = np.load(npy_path)
        print(f"embeddings.npy cargado. Shape: {emb_array.shape}, type: {emb_array.dtype}")
    else:
        print("embeddings.npy NO existe en la raíz del proyecto!")
        
    # 3. Cargar motor de búsqueda y ver qué pasa
    print("\nCargando SearchEngine...")
    SearchEngine.load_data()
    print(f"SearchEngine.ids length: {len(SearchEngine.ids)}")
    print(f"SearchEngine.index is None: {SearchEngine.index is None}")
    if SearchEngine.index:
        print(f"SearchEngine.index.ntotal: {SearchEngine.index.ntotal}")
        
    # 4. Probar búsqueda
    test_query = "naruto ninja boy"
    print(f"\nProbando búsqueda con: '{test_query}'")
    norm_q = normalizar_texto(test_query)
    print(f"Query normalizada: '{norm_q}'")
    
    vector = BERTEmbedder.get_embedding(norm_q)
    print(f"Vector embedding obtenido. Type: {type(vector)}, len: {len(vector) if vector is not None else 'None'}")
    
    results = SearchEngine.search(vector, query_text=test_query, top_k=5)
    print(f"Resultados de búsqueda (cantidad: {len(results)}):")
    for idx, res in enumerate(results):
        print(f"  {idx+1}. ID: {res.get('id')}, Title: {res.get('main_title')}, Score: {res.get('similarity_score')}")

if __name__ == "__main__":
    run()
