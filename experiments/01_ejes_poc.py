import numpy as np
from sentence_transformers import SentenceTransformer


def normalizar(v: np.ndarray) -> np.ndarray:
    """Devuelve el vector unitario (norma L2 = 1)."""
    norma = np.linalg.norm(v)
    return v if norma == 0 else v / norma


def crear_vector_eje(polo_positivo: str, polo_negativo: str, modelo: SentenceTransformer) -> np.ndarray:
    """
    Construye el vector director unitario de un eje semántico:
    v_eje = normalizar(v_positivo - v_negativo)
    """
    v_pos = modelo.encode(polo_positivo, normalize_embeddings=True)
    v_neg = modelo.encode(polo_negativo, normalize_embeddings=True)
    return normalizar(v_pos - v_neg)


def proyectar_en_eje(embedding_texto: np.ndarray, vector_eje: np.ndarray) -> float:
    """
    Calcula la proyección escalar (producto punto) del texto sobre el eje.
    Valores > 0 indican cercanía al polo positivo.
    Valores < 0 indican cercanía al polo negativo.
    """
    return float(np.dot(embedding_texto, vector_eje))


def main():
    print("=" * 75)
    print("   RADAR DE ENCUADRE MEDIATICO - EXPERIMENTO DE EJES SEMANTICOS   ")
    print("=" * 75)

    nombre_modelo = "paraphrase-multilingual-MiniLM-L12-v2"
    print(f"\n[1/4] Cargando encoder semantico: {nombre_modelo}...")
    modelo = SentenceTransformer(nombre_modelo)

    print("[2/4] Construyendo ejes semanticos...")
    # Eje 1: Modelo Económico / Fiscal
    # Negativo: Redistribución / Estado de bienestar
    # Positivo: Asfixia impositiva / Alivio al contribuyente
    polo_eco_neg = "justicia fiscal, redistribucion de la riqueza, blindaje del estado del bienestar, progresividad tributaria"
    polo_eco_pos = "sablazo fiscal, asfixia a empresas, subida de impuestos, confiscatorio, excesivo gasto publico"
    eje_economico = crear_vector_eje(polo_eco_pos, polo_eco_neg, modelo)

    # Eje 2: Tono y Encuadre Moral (Framing)
    # Negativo: Cuidado, ayuda, solidaridad, proteccion
    # Positivo: Alarma, daño, amenaza, perjuicio, castigo
    polo_tono_neg = "proteccion social, ayuda ciudadana, apoyo a familias vulnerables, solidaridad, estabilidad"
    polo_tono_pos = "amenaza economica, castigo a las familias, ruina, asfixia, incertidumbre y crispacion"
    eje_tono = crear_vector_eje(polo_tono_pos, polo_tono_neg, modelo)

    # Titulares sobre el MISMO suceso (Reforma fiscal del gobierno)
    noticias = [
        {
            "medio": "elDiario.es",
            "titular": "Hacienda pacta un paquete tributario progresivo para blindar la sanidad publica y que las grandes rentas aporten mas."
        },
        {
            "medio": "El Pais",
            "titular": "El Gobierno aprueba una reforma fiscal centrada en la proteccion de las clases trabajadoras y el estado del bienestar."
        },
        {
            "medio": "Agencia EFE (Neutro)",
            "titular": "El Congreso inicia la tramitacion del proyecto de ley con las nuevas medidas fiscales para el proximo ejercicio."
        },
        {
            "medio": "El Mundo",
            "titular": "El Ejecutivo asesta un nuevo hachazo fiscal a la clase media y a los autonomos para sufragar el gasto politico."
        },
        {
            "medio": "ABC",
            "titular": "Sanchez ahoga a empresas y familias con un castigo tributario historico en pleno frenazo de la economia."
        }
    ]

    print("\n[3/4] Generando embeddings de los titulares...")
    titulares = [n["titular"] for n in noticias]
    embeddings_titulares = modelo.encode(titulares, normalize_embeddings=True)

    print("\n[4/4] Resultados de la Proyeccion:")
    print("-" * 75)
    print(f"{'Medio':<22} | {'Score Fiscal (-Prog / +Lib)':<28} | {'Score Tono (-Apoyo / +Alarma)'}")
    print("-" * 75)

    resultados = []
    for i, n in enumerate(noticias):
        emb = embeddings_titulares[i]
        score_eco = proyectar_en_eje(emb, eje_economico)
        score_tono = proyectar_en_eje(emb, eje_tono)
        resultados.append((n["medio"], score_eco, score_tono, n["titular"]))
        print(f"{n['medio']:22} | {score_eco:+10.4f}                   | {score_tono:+10.4f}")

    print("-" * 75)
    print("\nOrdenacion resultante en el Eje Fiscal (de mayor redistribucion a mayor critica fiscal):")
    resultados_ordenados = sorted(resultados, key=lambda x: x[1])
    for rank, (m, sc_eco, sc_tono, tit) in enumerate(resultados_ordenados, 1):
        print(f"  {rank}. [{m:20}] Fiscal: {sc_eco:+.3f} | Tono: {sc_tono:+.3f}")
        print(f"     \"{tit}\"")


if __name__ == "__main__":
    main()
