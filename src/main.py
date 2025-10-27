import pandas as pd
from sentence_transformers import SentenceTransformer, util
import unicodedata

from categorias import categorias
from clasificadores import clasificar


# =========================
# 1. Cargar modelo y dataset
# =========================
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
file_path = '../data/dataset_desercion_final.csv'
df = pd.read_csv(file_path)

# =========================
# 2. Embeddings por categoría
# =========================
categoria_info = {}
for cat, ejemplos in categorias.items():
    ejemplos_emb = model.encode(ejemplos, convert_to_tensor=True)
    promedio_emb = ejemplos_emb.mean(dim=0)
    categoria_info[cat] = {
        "ejemplos": ejemplos,
        "embeddings": ejemplos_emb,
        "promedio": promedio_emb
    }

# =========================
# 3. Clasificar todas las descripciones
# =========================
def normalizar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn')
    return texto.strip()

textos = df["descripcion"].fillna("").tolist()

resultados = [
    clasificar(texto, model, categoria_info, normalizar_texto)
    for texto in textos
]

# =========================
# 4. Agregar resultados al DataFrame
# =========================
df["categoria_semantica"] = [r[0] for r in resultados]
df["similitud"] = [r[1] for r in resultados]
df["ejemplo_referencia"] = [r[2] for r in resultados]
df["descripcion_clasificada"] = [r[3] for r in resultados]

# =========================
# 5. Reporte rápido
# =========================
print("\n📊 Distribución de categorías:")
print(df["categoria_semantica"].value_counts())

total = len(df)
no_categorizados = (df["categoria_semantica"] == "OTRO").sum()
print(
    f"\nSe analizaron {total} descripciones: "
    f"{total - no_categorizados} clasificadas, "
    f"{no_categorizados} sin categoría ('OTRO')"
)

# =========================
# 6. Guardar resultado limpio
# =========================
df_final = df.drop(columns=["similitud", "ejemplo_referencia", "descripcion_clasificada", "descripcion"])
df_final.to_csv("../data/dataset_clasificado.csv", index=False)
print("\n✅ Archivo guardado como 'dataset_clasificado.csv'")