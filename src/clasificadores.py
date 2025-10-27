from sentence_transformers import util
from src.categorias import model, categoria_info, normalizar_texto

def clasificar(
    texto,
    threshold=0.39,
    threshold_baja=0.39,
    threshold_inasistencia=0.48,
    threshold_graduacion=0.30
):
    if not isinstance(texto, str) or not texto.strip():
        return "OTRO", 0, None, None

    texto_norm = normalizar_texto(texto)

    # Reglas personalizadas por coincidencias exactas
    if (
        "no inscrito" in texto_norm
        or "promovido no inscrito" in texto_norm
        or "inscripcion en otra escuela" in texto_norm
    ):
        return "NO INSCRITO", 1.0, "regla personalizada", texto

    emb = model.encode(texto_norm, convert_to_tensor=True)
    mejor_cat, mejor_sim, mejor_ejemplo = "OTRO", 0, None
    original_text = texto

    for cat, info in categoria_info.items():
        sim_prom = util.cos_sim(emb, info["promedio"]).item()
        if sim_prom > mejor_sim:
            mejor_cat, mejor_sim = cat, sim_prom

        sims_ejemplos = util.cos_sim(emb, info["embeddings"]).squeeze()
        idx = sims_ejemplos.argmax().item()
        if sims_ejemplos[idx].item() > mejor_sim:
            mejor_cat = cat
            mejor_sim = sims_ejemplos[idx].item()
            mejor_ejemplo = info["ejemplos"][idx]

    # Reglas de umbrales por categoría
    if mejor_cat == "BAJA" and mejor_sim < threshold_baja:
        return "OTRO", mejor_sim, mejor_ejemplo, original_text
    elif mejor_cat == "INASISTENCIA" and mejor_sim < threshold_inasistencia:
        return "OTRO", mejor_sim, mejor_ejemplo, original_text
    elif mejor_cat == "GRADUACION" and mejor_sim < threshold_graduacion:
        return "OTRO", mejor_sim, mejor_ejemplo, original_text
    elif mejor_sim < threshold:
        return "OTRO", mejor_sim, mejor_ejemplo, original_text

    return mejor_cat, mejor_sim, mejor_ejemplo, original_text