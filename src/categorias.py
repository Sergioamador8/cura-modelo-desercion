# src/categorias.py

import unicodedata
from sentence_transformers import SentenceTransformer

# =========================
# Modelo
# =========================
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# =========================
# Función para normalizar texto
# =========================
def normalizar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = ''.join(
        c for c in unicodedata.normalize('NFD', texto)
        if unicodedata.category(c) != 'Mn'
    )
    return texto.strip()

# =========================
# Categorías semánticas
# =========================
categorias = {
    "BAJA": [
        "dio de baja", "abandono escolar", "dejó de asistir", "deserción escolar"
    ],
    "PROBLEMAS FAMILIARES": [
        "problemas familiares", "madre enferma", "padre se separó", "conflicto familiar",
        "dejo de asistir a clases, problemas familiares","decisión familiar"
    ],
    "INASISTENCIA": [
        "no asistió", "faltó constantemente", "ausentismo", "no vino a clases", "ausent"
    ],
    "PROBLEMAS ECONÓMICOS": [
        "no tiene dinero", "problemas económicos", "padre perdió su empleo", "no puede pagar"
    ],
    "PROBLEMAS FAMILIARES Y ECONÓMICOS": [
        "problemas familiares y económicos", "situación económica y familiar complicada"
    ],
    "NO INSCRITO": [
        "no se inscribió", "no está registrado", "no pertenece al plantel", "no se reinscribió",
        "no está en la lista","ya no se inscribio","promovido no inscrito",
        "no inscrito en esta escuela", "inscripción en otra escuela",
        "promovido pero no volvió","baja por no inscripción","baja por no inscripción al ciclo"
    ],
    "NO QUIERE ESTUDIAR": [
        "no quiso seguir", "ya no quiere estudiar", "no desea continuar", "pérdida de interés"
    ],
    "MATERIAS REPROBADAS": [
        "reprobó materias", "no aprobó", "reprobación académica", "no pasó ninguna materia",
        "materias reprobadas","reprobado","no se recuperó",
        "no se recupero","no se recuperó en periodo de regularización"
    ],
    "CAMBIO DE DOMICILIO": [
        "se cambió de ciudad", "cambio de residencia", "se mudó a otro estado",
        "migración", "cambio de domicilio","extranjero"
    ],
    "REPETICIÓN": [
        "repetidor", "repite el grado", "reprobó el año y repite", "alumno repetidor"
    ],
    "PROBLEMAS DE PERSONALIDAD": [
        "problemas psicológicos", "depresión", "conducta inapropiada", "problemas emocionales",
        "faltas al reglamento","irrespetuoso","problema grupal",
        "MUESTRA DIFICULTAD DE ADAPTACION A LA ESCUELA, CONSTANTES FALTAS, DESINTERES ACADÉMICO, INDISCIPLINA Y DIFICULTAD PARA SEGUIR REGLAS"
    ],
    "GRADUACION": [
        "terminó su ciclo escolar", "egresado", "culminó estudios", "graduado",
        "promovido","guardado","promoción","promocion",
        "graduación","graduacion","baja por promoción","baja por promocion",
        " egresado","baja promo"
    ],
    "TRASLADO": [
        "se cambió de escuela", "traslado a otro plantel", "ahora está en otra institución",
        "cambio de escuela","cambio a escu"
    ],
    "SALUD": [
        "problemas de salud", "enfermedad", "enfermo", "salud"
    ],
    "DEFUNCIÓN": [
        "muerte del alumno", "defunción", "baja por muerte", "muerte"
    ],
    "MIGRACIÓN": [
        "migración", "extranjero"
    ]
}

# =========================
# Embeddings por categoría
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