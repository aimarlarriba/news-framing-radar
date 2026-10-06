"""
03_multi_tema_ejes.py
Experimento Multitema: Valida la proyeccion semantica en 3 escenarios informativos
diferentes (Vivienda, Inmigracion, Territorial/Amnistia) y demuestra el funcionamiento
de Ejes Universales frente a Ejes Tematicos.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


def normalizar(v: np.ndarray) -> np.ndarray:
    norma = np.linalg.norm(v)
    return v if norma == 0 else v / norma


def crear_vector_eje(polo_positivo: str, polo_negativo: str, modelo: SentenceTransformer) -> np.ndarray:
    v_pos = modelo.encode(polo_positivo, normalize_embeddings=True)
    v_neg = modelo.encode(polo_negativo, normalize_embeddings=True)
    return normalizar(v_pos - v_neg)


def proyectar_en_eje(embedding_texto: np.ndarray, vector_eje: np.ndarray) -> float:
    return float(np.dot(embedding_texto, vector_eje))


# Dataset de prueba con 3 temas informativos de alta polarizacion
TEMAS = {
    "1. Vivienda y Alquileres": {
        "eje_especifico": {
            "nombre": "Regulación vs Libre Mercado",
            "polo_neg": "derecho a la vivienda, topar alquileres, freno a la especulación, proteger inquilinos, vivienda digna",
            "polo_pos": "seguridad jurídica, libre mercado de alquiler, fomento de oferta privada, propiedad privada, freno a la okupación"
        },
        "noticias": [
            {"medio": "elDiario.es", "titular": "La presión de los fondos buitre asfixia a los inquilinos mientras las ciudades reclaman topar los precios del alquiler."},
            {"medio": "El País", "titular": "El Gobierno propone medidas para limitar el precio del alquiler y garantizar el derecho ciudadano a un techo digno."},
            {"medio": "Agencia EFE (Neutro)", "titular": "El Ministerio de Vivienda reúne a las comunidades autónomas para debatir la aplicación de las zonas de mercado tensionado."},
            {"medio": "El Mundo", "titular": "El fracaso de la ley de vivienda desploma la oferta de pisos en alquiler y dispara la inseguridad de los propietarios."},
            {"medio": "ABC", "titular": "La permisividad ante la okupación y el intervencionismo de precios hunden el mercado inmobiliario español."}
        ]
    },
    "2. Inmigración y Fronteras": {
        "eje_especifico": {
            "nombre": "Enfoque Humanitario vs Seguridad Fronteriza",
            "polo_neg": "derechos humanos, acogida solidaria de migrantes, integración social, ayuda humanitaria, salvar vidas",
            "polo_pos": "control fronterizo estricto, efecto llamada, freno a la inmigración ilegal, expulsión, seguridad nacional y orden público"
        },
        "noticias": [
            {"medio": "elDiario.es", "titular": "Las ONG alertan del hacinamiento en los centros de acogida y reclaman un reparto solidario urgente de menores migrantes."},
            {"medio": "El País", "titular": "El Ejecutivo defiende un pacto de Estado por una acogida digna e integradora de refugiados respetando los derechos humanos."},
            {"medio": "Agencia EFE (Neutro)", "titular": "El Congreso debate la reforma de la Ley de Extranjería para regular el traslado entre comunidades de menores extranjeros."},
            {"medio": "El Mundo", "titular": "La crisis migratoria desborda las capacidades de Canarias ante la pasividad de Moncloa para frenar el efecto llamada."},
            {"medio": "ABC", "titular": "La avalancha de pateras y el descontrol fronterizo saturan las islas y ponen en jaque la seguridad ciudadana."}
        ]
    },
    "3. Política Territorial y Amnistía": {
        "eje_especifico": {
            "nombre": "Convivencia vs Quiebra del Estado de Derecho",
            "polo_neg": "reconciliación política, desjudicialización del conflicto, normalización institucional, diálogo y convivencia democrática",
            "polo_pos": "chantaje independentista, impunidad penal, traición al Estado de derecho, quiebra constitucional, cesión ante el separatismo"
        },
        "noticias": [
            {"medio": "elDiario.es", "titular": "La amnistía abre una nueva etapa de convivencia y deja atrás una década de judicialización del conflicto catalán."},
            {"medio": "El País", "titular": "El Gobierno reivindica la desinflamación política en Catalunya y defiende el perdón institucional como vía hacia la reconciliación."},
            {"medio": "Agencia EFE (Neutro)", "titular": "El Tribunal Supremo eleva una cuestión de inconstitucionalidad sobre la ley de amnistía aprobada por el Parlamento."},
            {"medio": "El Mundo", "titular": "El Ejecutivo claudica ante el chantaje separatista y dinamita la igualdad de los españoles ante la ley."},
            {"medio": "ABC", "titular": "Sánchez consuma el indulto masivo a los líderes del procés a cambio de los siete votos necesarios para su investidura."}
        ]
    }
}


def main():
    print("=" * 80)
    print("      EVALUACIÓN MULTITEMA: ¿FUNCIONA IGUAL DE BIEN EN DISTINTOS TEMAS?     ")
    print("=" * 80)

    nombre_modelo = "paraphrase-multilingual-MiniLM-L12-v2"
    print(f"\nCargando Sentence-BERT ({nombre_modelo})...")
    modelo = SentenceTransformer(nombre_modelo)

    # 1. Definimos un Eje UNIVERSAL de Tono (Conflicto vs Solución/Calma)
    # Este eje NO cambia para ningun tema; es 100% fijo y automatico.
    polo_universal_calma = "acuerdo, solucion institucional, estabilidad, procedimiento legal, dialogo pacífico, normalidad"
    polo_universal_alarma = "crisis grave, colapso inminente, caos, amenaza, quiebra, desborde total, alarma social"
    eje_universal_alarma = crear_vector_eje(polo_universal_alarma, polo_universal_calma, modelo)

    for nombre_tema, datos in TEMAS.items():
        print(f"\n{'#' * 80}")
        print(f" >>> TEMA: {nombre_tema}")
        print(f"{'#' * 80}")

        # Eje tematico específico
        spec = datos["eje_especifico"]
        eje_tematico = crear_vector_eje(spec["polo_pos"], spec["polo_neg"], modelo)

        noticias = datos["noticias"]
        titulares = [n["titular"] for n in noticias]
        embeddings = modelo.encode(titulares, normalize_embeddings=True)

        print(f"Eje X (Temático): {spec['nombre']}")
        print(f"Eje Y (Universal): Calma/Institucional (-) <---> Alarma/Conflicto (+)")
        print("-" * 80)
        print(f"{'Medio':<22} | {'Score Temático (-Izq / +Der)':<30} | {'Alarma Universal (-Calma / +Alarma)'}")
        print("-" * 80)

        resultados = []
        for i, n in enumerate(noticias):
            emb = embeddings[i]
            score_x = proyectar_en_eje(emb, eje_tematico)
            score_y = proyectar_en_eje(emb, eje_universal_alarma)
            resultados.append((n["medio"], score_x, score_y, n["titular"]))
            print(f"{n['medio']:22} | {score_x:+10.4f}                     | {score_y:+10.4f}")

        # Comprobacion de ordenación
        resultados.sort(key=lambda r: r[1])
        print("\nRanking en el eje ideológico/temático (de más progresista/social a más conservador/crítico):")
        for rank, (m, sx, sy, t) in enumerate(resultados, 1):
            print(f"  {rank}. [{m:<20}] X: {sx:+.3f} | Alarma: {sy:+.3f} -> \"{t[:55]}...\"")


if __name__ == "__main__":
    main()
