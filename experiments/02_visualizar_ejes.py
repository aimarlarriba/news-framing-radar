"""
02_visualizar_ejes.py
Genera una representacion grafica 2D (Matplotlib) del espacio de encuadre mediatico.
Eje X: Posicion Fiscal / Ideologica (Redistribucion <---> Alivio Fiscal)
Eje Y: Tono / Framing Moral (Proteccion <---> Alarma y Castigo)
"""

import os
import matplotlib.pyplot as plt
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


def graficar_radar(resultados, ruta_salida="experiments/plots/radar_encuadre_poc.png"):
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 8), dpi=150)

    # Lineas de referencia centrales (origen neutro)
    ax.axhline(0, color="#888888", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.axvline(0, color="#888888", linestyle="--", linewidth=1.2, alpha=0.7)

    # Colores por medio
    paleta_colores = {
        "elDiario.es": "#008080",       # Turquesa oscuro
        "El Pais": "#2b5c8f",           # Azul editorial
        "Agencia EFE (Neutro)": "#6c757d",  # Gris fáctico
        "El Mundo": "#d9534f",          # Rojo editorial
        "ABC": "#8b0000"                # Granate
    }

    # Dibujamos cada medio
    for item in resultados:
        medio = item["medio"]
        x = item["x"]
        y = item["y"]
        titular = item["titular"]
        color = paleta_colores.get(medio, "#333333")

        # Punto
        ax.scatter(x, y, color=color, s=160, zorder=5, edgecolors="black", linewidths=1.2)

        # Etiqueta con el nombre del medio y el titular resumido
        texto_etiqueta = f" {medio}\n \"{titular[:48]}...\""
        desplazamiento_y = 0.02 if y >= 0 else -0.04
        desplazamiento_x = 0.01 if x >= 0 else -0.01
        
        ax.annotate(
            texto_etiqueta,
            (x, y),
            xytext=(x + desplazamiento_x, y + desplazamiento_y),
            fontsize=9.5,
            fontweight="semibold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.3", fc="#fdfdfd", ec=color, lw=1, alpha=0.85)
        )

    # Etiquetas de los cuadrantes
    ax.text(-0.30, 0.40, "CUADRANTE: Progresismo + Alarma\n(Poco frecuente en este evento)",
            fontsize=8.5, color="#777777", style="italic", alpha=0.8)
    ax.text(0.06, 0.40, "CUADRANTE: Crítica Fiscal + Alarma/Castigo\n(Encuadre de asfixia y amenaza)",
            fontsize=8.5, color="#a94442", style="italic", alpha=0.9)
    ax.text(-0.30, -0.22, "CUADRANTE: Redistribución + Protección\n(Encuadre de escudo y justicia social)",
            fontsize=8.5, color="#31708f", style="italic", alpha=0.9)
    ax.text(0.06, -0.22, "CUADRANTE: Alivio Fiscal + Apoyo\n(Encuadre de estímulo económico)",
            fontsize=8.5, color="#777777", style="italic", alpha=0.8)

    # Limites y margenes
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(-0.25, 0.45)

    # Etiquetas de ejes
    ax.set_xlabel("← [Más Redistribución / Escudo Social]    EJE FISCAL E IDEOLÓGICO    [Más Crítica Fiscal / Liberal] →",
                  fontsize=10.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("← [Protección / Apoyo Social]    EJE DE TONO Y FRAMING    [Alarma / Amenaza / Castigo] →",
                  fontsize=10.5, fontweight="bold", labelpad=10)

    ax.set_title("Radar de Encuadre Mediático: Cobertura Comparada de un Mismo Evento\n(Proyección Semántica sobre Ejes Latentes con SBERT)",
                 fontsize=12.5, fontweight="bold", pad=15)

    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

    plt.savefig(ruta_salida, dpi=200)
    plt.close()
    print(f"[OK] Gráfica generada y guardada con éxito en: {ruta_salida}")


def main():
    nombre_modelo = "paraphrase-multilingual-MiniLM-L12-v2"
    print(f"Cargando modelo '{nombre_modelo}'...")
    modelo = SentenceTransformer(nombre_modelo)

    # Definir Ejes
    polo_eco_neg = "justicia fiscal, redistribucion de la riqueza, blindaje del estado del bienestar, progresividad tributaria"
    polo_eco_pos = "sablazo fiscal, asfixia a empresas, subida de impuestos, confiscatorio, excesivo gasto publico"
    eje_economico = crear_vector_eje(polo_eco_pos, polo_eco_neg, modelo)

    polo_tono_neg = "proteccion social, ayuda ciudadana, apoyo a familias vulnerables, solidaridad, estabilidad"
    polo_tono_pos = "amenaza economica, castigo a las familias, ruina, asfixia, incertidumbre y crispacion"
    eje_tono = crear_vector_eje(polo_tono_pos, polo_tono_neg, modelo)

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

    titulares = [n["titular"] for n in noticias]
    embeddings = modelo.encode(titulares, normalize_embeddings=True)

    datos_grafica = []
    for i, n in enumerate(noticias):
        x = proyectar_en_eje(embeddings[i], eje_economico)
        y = proyectar_en_eje(embeddings[i], eje_tono)
        datos_grafica.append({
            "medio": n["medio"],
            "titular": n["titular"],
            "x": x,
            "y": y
        })

    graficar_radar(datos_grafica)


if __name__ == "__main__":
    main()
