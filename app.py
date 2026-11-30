"""
===============================================================================
 Sistema Adaptativo de Predicción y Alerta Temprana Académica
===============================================================================
Proyecto de Matemáticas Aplicadas.

Qué hace:
    Predice las notas futuras de un estudiante (escala chilena 10–70) y detecta
    riesgo de reprobación.

Qué NO es:
    No usa IA generativa (LLMs). Usa Machine Learning matemático supervisado
    (regresión por mínimos cuadrados con numpy) combinado con un "cerebro
    híbrido" de reglas heurísticas calibradas con casos reales.

Estructura del archivo:
    1. Constantes de calibración
    2. Motor matemático (funciones puras, testeables sin Streamlit)
    3. Cerebro híbrido (selección de la predicción)
    4. Capa adaptativa (ADN Académico)
    5. Visualización (Matplotlib)
    6. Interfaz Streamlit (main)

Ejecutar localmente:
    pip install -r requirements.txt
    streamlit run app.py
===============================================================================
"""

from __future__ import annotations

import io
import json
from decimal import ROUND_HALF_UP, Decimal
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")  # Backend sin ventana: necesario en servidores (Streamlit Cloud)
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (ejes con números enteros)
import numpy as np
import streamlit as st

# =============================================================================
# 1. CONSTANTES DE CALIBRACIÓN
# =============================================================================
NOTA_MIN = 10.0            # Nota mínima de la escala chilena
NOTA_MAX = 70.0            # Nota máxima (techo)
NOTA_APROBACION = 40.0     # Nota de aprobación
NOTA_EXIMICION = 55.0      # Nota de eximición

PESO_PARCIALES = 0.75      # Modalidad examen: las parciales valen 75%
PESO_EXAMEN = 0.25         # ... y el examen final 25%

# Regla 1 – Ramo cerrado / mínimo esfuerzo
UMBRAL_RAMO_CERRADO = 42.0   # Puntos acumulados que "aseguran" la aprobación
PESO_LIVIANO = 15.0          # Una evaluación de <= 15% se considera liviana
PISO_MIN_ESFUERZO = 39.0     # Nota observada en el caso real (40, 57, 50 -> 39)

# Regla 2 – Efecto rescate
UMBRAL_CAIDA = 50.0          # Última nota bajo 50 = caída
UMBRAL_BUEN_HISTORIAL = 60.0 # Promedio previo >= 60 = buen alumno

# Regla 3 – Parábola en la cima
UMBRAL_CIMA = 67.0
PESO_PESADO = 25.0           # Una evaluación de >= 25% se considera pesada

# Regla 4 – Subida brusca
UMBRAL_SUBIDA_BRUSCA = 6.0

# Semáforo / volatilidad
UMBRAL_VOLATILIDAD = 6.0     # RMSE >= 6 pts => alumno "montaña rusa"
MARGEN_MINIMO = 3.0          # Margen de error mínimo (≈ error medio de la validación, 2.7 pts).
                             # Con 2–3 notas el RMSE sale casi 0 y daría una falsa precisión.

# Regla 1b – Rebote dentro del ramo (uso de emergencia: el alumno carga solo este ramo)
UMBRAL_RECUPERACION = 60.0   # Tras una nota < 40, llegar a >= 60 cuenta como recuperación

# Capa adaptativa (ADN Académico)
UMBRAL_NOTA_BAJA = 40.0      # Nota "baja" (reprobada)
UMBRAL_REBOTE = 68.0         # Rebote fuerte = llegar a 68–70 tras una nota baja
FACTOR_IMPULSO_MIN = 0.15    # +15 %
FACTOR_IMPULSO_MAX = 0.20    # +20 %


# =============================================================================
# 1.b DATASET DE VALIDACIÓN REAL (13 casos empíricos)
# =============================================================================
# - "notas": notas ya rendidas (en orden)
# - "pesos": ponderaciones de TODAS las evaluaciones del ramo (rendidas + pendientes).
#            Si no suman 100 (ej. un "bloque" de 50%), se normalizan proporcionalmente.
# - "reales": lo que el estudiante sacó realmente en las evaluaciones pendientes.
# - "examen": True => modalidad 75% parciales / 25% examen; el examen es lo pendiente.
# - "historial_demo": historial de ejemplo para demostrar la capa adaptativa (ADN).
CASOS_VALIDACION = [
    {"nombre": "Caso 1 · Subida gradual al techo",
     "notas": [65, 66, 70], "pesos": [20, 30, 30, 20], "reales": [70], "examen": False},
    {"nombre": "Caso 2 · Subida brusca y regresión a la media",
     "notas": [55, 62, 70], "pesos": [20, 30, 30, 20], "reales": [62], "examen": False},
    {"nombre": "Caso 3 · Techo + prueba final pesada 35%",
     "notas": [68, 70, 70], "pesos": [20, 10, 35, 35], "reales": [66], "examen": False},
    {"nombre": "Caso 4 · Desaceleración y vértice cuadrático",
     "notas": [60, 68, 70], "pesos": [20, 35, 35, 10], "reales": [66], "examen": False},
    {"nombre": "Caso 5 · Predicción doble + cierre liviano 10%",
     "notas": [68, 70], "pesos": [20, 35, 35, 10], "reales": [70, 70], "examen": False},
    {"nombre": "Caso 6 · 5 evaluaciones con pesos mixtos (bloque 50%)",
     "notas": [56, 64, 61], "pesos": [5, 20, 5, 5, 15], "reales": [64, 54], "examen": False},
    {"nombre": "Caso 7 · Efecto rebote en U (bloque 80%)",
     "notas": [70, 50, 70], "pesos": [20, 10, 10, 30, 10], "reales": [67, 64], "examen": False},
    {"nombre": "Caso 8 · Caída brusca y efecto rescate",
     "notas": [70, 63, 46], "pesos": [25, 25, 25, 25], "reales": [60], "examen": False},
    {"nombre": "Caso 9 · Desaceleración suave en cima",
     "notas": [57, 67, 70], "pesos": [20, 25, 30, 25], "reales": [64], "examen": False},
    {"nombre": "Caso 10 · Ciclo oscilante en diente de sierra",
     "notas": [48, 56, 43, 61], "pesos": [15, 15, 15, 15, 20, 20], "reales": [53, 60], "examen": False},
    {"nombre": "Caso 11 · Montaña rusa severa (capa adaptativa)",
     "notas": [35, 67, 70, 37], "pesos": [10, 20, 20, 20, 10, 20], "reales": [68, 70], "examen": False,
     # Historial de ejemplo (distinto al propio caso, para no validar con la respuesta):
     # un ramo anterior donde el alumno rebotó a 68–70 tras notas bajo 40.
     "historial_demo": [{"ramo": "Ramo anterior (demo)", "notas": [30, 68, 70, 38, 69]}]},
    {"nombre": "Caso 12 · Examen final 75/25 con caída pre-examen",
     "notas": [64, 68, 70, 45], "pesos": [20, 30, 30, 20], "reales": [61], "examen": True},
    {"nombre": "Caso 13 · Ramo ya aprobado + cierre liviano 10%",
     "notas": [40, 57, 50], "pesos": [20, 30, 40, 10], "reales": [39], "examen": False},
]


# =============================================================================
# 2. MOTOR MATEMÁTICO
# =============================================================================
def recortar(valor):
    """Límite de dominio: toda predicción queda entre 10 y 70."""
    return np.clip(valor, NOTA_MIN, NOTA_MAX)


def estado_ramo(notas, pesos) -> dict:
    """
    Calcula el estado actual de un ramo.

    notas: lista de notas (0 = pendiente)
    pesos: lista de ponderaciones en % (deben sumar 100)

    Devuelve:
        puntos_acum     -> puntos ya ganados en la nota final (Σ nota·peso/100)
        prom_actual     -> promedio ponderado SOLO de lo rendido
        peso_rendido    -> % ya evaluado
        peso_pendiente  -> % que falta
        rendidas        -> máscara booleana de evaluaciones rendidas
    """
    notas = np.asarray(notas, dtype=float)
    pesos = np.asarray(pesos, dtype=float)
    rendidas = notas > 0

    peso_rendido = float(pesos[rendidas].sum())
    peso_pendiente = float(pesos[~rendidas].sum())
    puntos_acum = float(np.sum(notas[rendidas] * pesos[rendidas]) / 100.0)
    prom_actual = puntos_acum * 100.0 / peso_rendido if peso_rendido > 0 else float("nan")

    return {
        "puntos_acum": puntos_acum,
        "prom_actual": prom_actual,
        "peso_rendido": peso_rendido,
        "peso_pendiente": peso_pendiente,
        "rendidas": rendidas,
    }


def nota_necesaria(puntos_acum: float, peso_pendiente: float, objetivo: float) -> float:
    """
    Nota mínima (pareja) que hay que sacar en TODO lo pendiente para llegar al objetivo.

        objetivo = puntos_acum + x · (peso_pendiente / 100)
        =>  x = (objetivo - puntos_acum) / (peso_pendiente / 100)
    """
    if peso_pendiente <= 0:
        return float("nan")
    return (objetivo - puntos_acum) / (peso_pendiente / 100.0)


def ajustar_modelos(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Ajusta los tres modelos de regresión por mínimos cuadrados.

    - Lineal (grado 1):     y = m·x + c           -> np.polyfit(x, y, 1)
    - Cuadrático (grado 2): y = a·x² + b·x + c    -> np.polyfit(x, y, 2)
    - Logarítmico:          y = a·ln(x) + b       -> np.polyfit(ln(x), y, 1)

    Además calcula el "Error de Pitágoras" (RMSE): distancia euclidiana
    promedio entre las notas reales y la recta de tendencia.
        RMSE = sqrt( mean( (y_real - y_lineal)² ) )
    """
    modelos: dict = {"lineal": None, "cuadratica": None, "log": None, "rmse": 0.0}
    n = len(x)

    if n >= 2:
        modelos["lineal"] = np.polyfit(x, y, 1)
        modelos["log"] = np.polyfit(np.log(x), y, 1)  # x empieza en 1 => ln(x) >= 0
        y_lineal = np.polyval(modelos["lineal"], x)
        modelos["rmse"] = float(np.sqrt(np.mean((y - y_lineal) ** 2)))

    if n >= 3:
        modelos["cuadratica"] = np.polyfit(x, y, 2)

    return modelos


def f_lineal(coef):
    return lambda xx: np.polyval(coef, xx)


def f_cuadratica(coef):
    return lambda xx: np.polyval(coef, xx)


def f_log(coef):
    a, b = coef
    return lambda xx: a * np.log(xx) + b


# =============================================================================
# 3. CEREBRO HÍBRIDO CALIBRADO
# =============================================================================
def detectar_rebote_en_ramo(y: np.ndarray) -> Optional[np.ndarray]:
    """
    Rebote DENTRO del ramo actual (no requiere historial guardado).

    Pensado para el uso real de emergencia: el alumno solo carga el ramo que le va mal.
    Si la última nota es < 40 y antes, en el mismo ramo, hubo otra nota < 40 seguida de
    una recuperación (>= 60), devuelve las notas de esa recuperación. Si no, None.

    Ej: 35, 67, 70, 37 -> la recuperación tras el 35 fue [67, 70].
    """
    if len(y) < 3 or y[-1] >= UMBRAL_NOTA_BAJA:
        return None
    # Se busca la caída anterior más reciente (sin contar la última nota)
    for i in range(len(y) - 3, -1, -1):
        if y[i] < UMBRAL_NOTA_BAJA and y[i + 1] >= UMBRAL_RECUPERACION:
            return np.asarray(y[i + 1:-1], dtype=float)
    return None


def predecir(notas, pesos, adn: Optional[dict] = None) -> dict:
    """
    Selecciona la predicción para las evaluaciones pendientes según el orden de
    prioridad de las reglas calibradas y aplica la capa adaptativa (ADN).

    Devuelve un diccionario con la regla aplicada, su explicación, las
    posiciones futuras (x_fut), las predicciones y la curva elegida (para graficar).
    """
    notas = np.asarray(notas, dtype=float)
    pesos = np.asarray(pesos, dtype=float)
    est = estado_ramo(notas, pesos)
    rendidas = est["rendidas"]

    # Eje X: posición de cada evaluación dentro del ramo (1, 2, 3, ...)
    x_todas = np.arange(1, len(notas) + 1, dtype=float)
    x = x_todas[rendidas]
    y = notas[rendidas]
    x_fut = x_todas[~rendidas]
    pesos_fut = pesos[~rendidas]

    modelos = ajustar_modelos(x, y)
    resultado = {
        "estado": est,
        "modelos": modelos,
        "x": x,
        "y": y,
        "x_fut": x_fut,
        "pred": np.array([]),
        "pred_base": np.array([]),
        "regla": "Sin pendientes",
        "explicacion": "Todas las evaluaciones están rendidas: la nota final ya es definitiva.",
        "curva": None,  # función x -> y de la curva seleccionada
        "impulso_adn": 0.0,
        # Margen de confianza: RMSE, pero nunca menor que MARGEN_MINIMO
        "margen": max(modelos["rmse"], MARGEN_MINIMO),
    }

    if len(x_fut) == 0:
        return resultado

    if len(y) == 0:
        resultado["regla"] = "Sin datos"
        resultado["explicacion"] = "Aún no hay notas rendidas: ingresa al menos una para predecir."
        return resultado

    prom = est["prom_actual"]
    constante = lambda valor: (lambda xx: np.full_like(np.asarray(xx, dtype=float), valor))

    curva: Optional[Callable] = None
    regla = ""
    explicacion = ""

    necesaria_exim = nota_necesaria(est["puntos_acum"], est["peso_pendiente"], NOTA_EXIMICION)
    recuperacion = detectar_rebote_en_ramo(y)

    # ---- Regla 1: Ramo cerrado / mínimo esfuerzo ---------------------------
    if (
        est["puntos_acum"] >= UMBRAL_RAMO_CERRADO
        and est["peso_pendiente"] <= PESO_LIVIANO
        and necesaria_exim > NOTA_MAX
    ):
        regla = "1 · Ramo cerrado / mínimo esfuerzo"
        explicacion = (
            f"Ya acumulas {est['puntos_acum']:.1f} pts (aprobación asegurada), lo pendiente pesa "
            f"solo {est['peso_pendiente']:.0f}% y la eximición es imposible "
            f"(necesitarías {necesaria_exim:.0f}). Se proyecta una baja de esfuerzo hacia el piso de aprobación."
        )
        curva = constante(PISO_MIN_ESFUERZO)

    # ---- Regla 1b: Rebote dentro del ramo ----------------------------------
    elif recuperacion is not None:
        regla = "1b · Rebote dentro del ramo"
        explicacion = (
            f"Tu última nota ({y[-1]:.0f}) está bajo 40, pero en este mismo ramo ya te recuperaste "
            f"de otra nota baja (subiste a {', '.join(f'{v:.0f}' for v in recuperacion)}). "
            f"Se asume que repetirás tu patrón: la predicción se ancla en el promedio de esa "
            f"recuperación ({np.mean(recuperacion):.1f})."
        )
        curva = constante(float(np.mean(recuperacion)))

    # ---- Regla 2: Efecto rescate -------------------------------------------
    elif len(y) >= 2 and y[-1] < UMBRAL_CAIDA and np.mean(y[:-1]) >= UMBRAL_BUEN_HISTORIAL:
        regla = "2 · Efecto rescate"
        explicacion = (
            f"La última nota ({y[-1]:.0f}) cayó bajo {UMBRAL_CAIDA:.0f}, pero tu historial previo era bueno "
            f"(promedio {np.mean(y[:-1]):.1f}). Se descarta la caída libre y se ancla la predicción en tu "
            f"promedio ponderado actual ({prom:.1f}) — regresión a la media por estudio de emergencia."
        )
        curva = constante(prom)

    # ---- Regla 3: Parábola en la cima --------------------------------------
    elif (
        len(y) >= 3
        and modelos["cuadratica"] is not None
        and modelos["cuadratica"][0] < 0
        and y[-1] >= UMBRAL_CIMA
        and ((y[-1] - y[-2]) < (y[-2] - y[-3]) or pesos_fut.max() >= PESO_PESADO)
    ):
        regla = "3 · Parábola en la cima"
        explicacion = (
            f"La parábola es cóncava (a = {modelos['cuadratica'][0]:.2f} < 0) y ya estás en la cima "
            f"({y[-1]:.0f}) con desaceleración o una prueba pesada por delante: se usa el ajuste cuadrático "
            f"(el vértice anticipa una leve baja)."
        )
        curva = f_cuadratica(modelos["cuadratica"])

    # ---- Regla 4: Subida brusca --------------------------------------------
    elif (
        len(y) >= 3
        and (y[-1] - y[-2]) >= UMBRAL_SUBIDA_BRUSCA
        and (y[-2] - y[-3]) >= UMBRAL_SUBIDA_BRUSCA
    ):
        regla = "4 · Subida brusca"
        explicacion = (
            f"Las dos últimas subidas fueron fuertes (+{y[-2] - y[-3]:.0f} y +{y[-1] - y[-2]:.0f}). "
            f"Para no sobreestimar, se promedia 50% curva logarítmica + 50% promedio actual ({prom:.1f})."
        )
        log_fn = f_log(modelos["log"])
        curva = lambda xx, _f=log_fn, _p=prom: 0.5 * recortar(_f(xx)) + 0.5 * _p

    # ---- Regla 5: Estabilización logarítmica -------------------------------
    elif len(y) >= 2 and (y[-1] >= y[-2] or pesos_fut.max() <= PESO_LIVIANO):
        regla = "5 · Estabilización logarítmica"
        explicacion = (
            "Subida gradual o evaluación final liviana: la curva logarítmica modela la "
            "desaceleración natural al acercarse al techo de 70."
        )
        curva = f_log(modelos["log"])

    # ---- Respaldo: tendencia lineal ----------------------------------------
    elif len(y) >= 2:
        regla = "Respaldo · Tendencia lineal"
        explicacion = (
            f"Ninguna regla especial aplica: se extrapola la recta de tendencia "
            f"(pendiente {modelos['lineal'][0]:+.2f} pts por evaluación)."
        )
        curva = f_lineal(modelos["lineal"])

    # ---- Respaldo: una sola nota -------------------------------------------
    else:
        regla = "Respaldo · Promedio actual"
        explicacion = "Con una sola nota no hay tendencia: se proyecta tu promedio actual."
        curva = constante(prom)

    pred_base = recortar(curva(x_fut))
    pred = pred_base.copy()

    # ---- Capa adaptativa: ADN Académico ------------------------------------
    # (No se aplica si ya se usó la regla 1b: esa regla ya modela el rebote.)
    impulso = 0.0
    if adn and adn.get("activo") and y[-1] < UMBRAL_NOTA_BAJA and recuperacion is None:
        impulso = adn["factor"]
        pred = recortar(pred_base * (1.0 + impulso))
        explicacion += (
            f" 🧬 ADN Académico: tu historial muestra rebotes fuertes tras notas bajas, "
            f"así que se aplica un impulso de +{impulso * 100:.0f}%."
        )

    resultado.update(
        pred=pred,
        pred_base=pred_base,
        regla=regla,
        explicacion=explicacion,
        curva=curva,
        impulso_adn=impulso,
    )
    return resultado


def nota_final_proyectada(notas, pesos, pred) -> float:
    """Nota final = puntos ya acumulados + Σ (predicción · peso pendiente / 100)."""
    notas = np.asarray(notas, dtype=float)
    pesos = np.asarray(pesos, dtype=float)
    est = estado_ramo(notas, pesos)
    pesos_fut = pesos[~est["rendidas"]]
    if len(pred) == 0:
        return est["puntos_acum"]
    return est["puntos_acum"] + float(np.sum(np.asarray(pred) * pesos_fut) / 100.0)


def semaforo(final_proy: float, rmse: float, necesaria_aprob: float, hay_pendientes: bool):
    """
    Semáforo de alerta temprana.
        🔴 Rojo     -> riesgo de reprobación (proyección < 40 o aprobar ya es imposible)
        🟡 Amarillo -> riesgo moderado (margen menor que el error) o alta volatilidad
        🟢 Verde    -> seguro
    """
    if not hay_pendientes:
        if final_proy >= NOTA_APROBACION:
            return "verde", "Ramo cerrado y APROBADO."
        return "rojo", "Ramo cerrado y REPROBADO."

    if necesaria_aprob > NOTA_MAX:
        return "rojo", "Aprobar ya es matemáticamente imposible con lo que queda."
    if final_proy < NOTA_APROBACION:
        return "rojo", "Riesgo de reprobación: la proyección queda bajo 40."
    if final_proy - max(rmse, 3.0) < NOTA_APROBACION:
        return "amarillo", "Riesgo moderado: el margen sobre 40 es menor que tu error de Pitágoras."
    if rmse >= UMBRAL_VOLATILIDAD:
        return "amarillo", "Alta volatilidad (alumno “montaña rusa”): tus notas oscilan mucho."
    return "verde", "Seguro: la proyección supera cómodamente la aprobación."


# =============================================================================
# 4. CAPA ADAPTATIVA – ADN ACADÉMICO
# =============================================================================
def calcular_adn(historial: list) -> dict:
    """
    Analiza los ramos guardados y calcula:
      - Factor de Rebote: proporción de veces que, tras una nota < 40,
        la siguiente nota llegó a 68–70.
      - Consistencia histórica: RMSE promedio de los ramos guardados.

    Si el alumno rebota fuertemente (ratio >= 50 %), se activa un impulso
    adaptativo entre +15 % y +20 % (escala lineal según el ratio).
    """
    eventos, rebotes, rmses = 0, 0, []
    for ramo in historial:
        n = [float(v) for v in ramo.get("notas", []) if float(v) > 0]
        for actual, siguiente in zip(n[:-1], n[1:]):
            if actual < UMBRAL_NOTA_BAJA:
                eventos += 1
                if siguiente >= UMBRAL_REBOTE:
                    rebotes += 1
        if len(n) >= 3:
            rmses.append(ajustar_modelos(np.arange(1, len(n) + 1, dtype=float), np.array(n))["rmse"])

    ratio = rebotes / eventos if eventos else 0.0
    activo = eventos >= 1 and ratio >= 0.5
    factor = 0.0
    if activo:
        factor = FACTOR_IMPULSO_MIN + (FACTOR_IMPULSO_MAX - FACTOR_IMPULSO_MIN) * (ratio - 0.5) / 0.5

    return {
        "eventos": eventos,
        "rebotes": rebotes,
        "ratio": ratio,
        "activo": activo,
        "factor": factor,
        "rmse_hist": float(np.mean(rmses)) if rmses else None,
        "n_ramos": len(historial),
    }


def evaluaciones_desde(notas_par, pesos_par, examen: float, modo_examen: bool):
    """
    Unifica todo en una sola lista de evaluaciones con pesos sobre la nota final.

    - Si los porcentajes no suman 100 (ej. un bloque de 50%), se normalizan
      proporcionalmente para que sumen 100.
    - En modo examen: cada parcial pesa (p% · 0.75) y el examen 25%.
    """
    pesos_par = np.asarray(pesos_par, dtype=float)
    pesos_par = pesos_par * 100.0 / pesos_par.sum()
    notas_par = [float(v) for v in notas_par]
    if modo_examen:
        notas = notas_par + [float(examen)]
        pesos = list(pesos_par * PESO_PARCIALES) + [PESO_EXAMEN * 100]
        etiquetas = [f"E{i + 1}" for i in range(len(notas_par))] + ["Examen"]
    else:
        notas = notas_par
        pesos = list(pesos_par)
        etiquetas = [f"E{i + 1}" for i in range(len(notas_par))]
    return notas, pesos, etiquetas


def evaluar_caso(caso: dict, adn_usuario: Optional[dict] = None) -> dict:
    """
    Ejecuta el cerebro híbrido sobre un caso de validación y compara con lo real.
    El caso 11 usa su historial de ejemplo para activar la capa adaptativa.
    """
    n_par = len(caso["pesos"])
    notas_par = caso["notas"] + [0] * (n_par - len(caso["notas"]))
    if caso["examen"]:
        notas_par = caso["notas"]
    notas, pesos, _ = evaluaciones_desde(notas_par, caso["pesos"], 0, caso["examen"])

    adn = calcular_adn(caso["historial_demo"]) if "historial_demo" in caso else adn_usuario
    # (Sin adn_usuario, los casos sin historial_demo se evalúan sin capa adaptativa.)
    res = predecir(notas, pesos, adn)
    reales = np.asarray(caso["reales"], dtype=float)
    errores = np.abs(res["pred"] - reales)
    return {
        "res": res,
        "pred": res["pred"],
        "reales": reales,
        "errores": errores,
        "dentro_rmse": errores <= res["margen"],
    }


# =============================================================================
# 4.b MODO INSTITUCIÓN (procesamiento de un Excel con todo un curso)
# =============================================================================
# Formato del Excel (2 hojas):
#   Hoja "Notas":         Alumno | Ramo | E1 | E2 | ... | E8 | Examen
#   Hoja "Ponderaciones": Ramo   | E1 | E2 | ... | E8 | Examen (SI / NO)
# - Celda vacía o 0 = evaluación pendiente.
# - Se aceptan notas en escala 10–70 o 1.0–7.0 (las de 1.0–7.0 se multiplican por 10).
# - El número de evaluaciones de cada ramo = columnas con % en "Ponderaciones".
import pandas as pd  # noqa: E402  (viene instalado con Streamlit)

MAX_COLUMNAS_EVAL = 8
ORDEN_SEMAFORO = {"rojo": 0, "amarillo": 1, "verde": 2}
ETIQUETA_SEMAFORO = {"rojo": "🔴 Rojo", "amarillo": "🟡 Amarillo", "verde": "🟢 Verde"}


def _buscar_hoja(hojas: dict, nombre: str):
    """Busca una hoja sin importar mayúsculas ni espacios."""
    for clave, df in hojas.items():
        if str(clave).strip().lower() == nombre.lower():
            return df
    return None


def _normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """'e1 ', 'Alumno' -> 'E1', 'ALUMNO' para poder buscarlas de forma flexible."""
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def leer_nota(valor) -> float:
    """Convierte una celda del Excel a nota 10–70 (0 = pendiente)."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)) or str(valor).strip() == "":
        return 0.0
    nota = float(str(valor).replace(",", "."))
    if nota == 0:
        return 0.0
    if 1.0 <= nota <= 7.0:          # escala decimal chilena
        nota *= 10
    if nota < NOTA_MIN or nota > NOTA_MAX:
        raise ValueError(f"nota fuera de rango ({valor})")
    return nota


def es_si(valor) -> bool:
    return str(valor).strip().upper() in {"SI", "SÍ", "S", "YES", "1", "TRUE", "X"}


def procesar_curso(hojas: dict):
    """
    Aplica el cerebro híbrido a cada fila (alumno + ramo) del Excel.

    Devuelve:
        filas    -> lista de dicts para la tabla de resultados
        detalles -> {"Alumno · Ramo": (resultado_predecir, etiquetas)}
        errores  -> lista de textos con los problemas encontrados
    """
    errores: list = []
    df_notas = _buscar_hoja(hojas, "Notas")
    df_pond = _buscar_hoja(hojas, "Ponderaciones")
    if df_notas is None or df_pond is None:
        return [], {}, ["El Excel debe tener dos hojas llamadas 'Notas' y 'Ponderaciones'."]

    df_notas = _normalizar_columnas(df_notas)
    df_pond = _normalizar_columnas(df_pond)
    for col, hoja, df in (("ALUMNO", "Notas", df_notas), ("RAMO", "Notas", df_notas),
                          ("RAMO", "Ponderaciones", df_pond)):
        if col not in df.columns:
            return [], {}, [f"Falta la columna '{col.title()}' en la hoja '{hoja}'."]

    # ---- Ponderaciones por ramo --------------------------------------------
    ponderaciones = {}
    for _, fila in df_pond.iterrows():
        if pd.isna(fila["RAMO"]):
            continue
        ramo = str(fila["RAMO"]).strip()
        pesos = []
        for i in range(1, MAX_COLUMNAS_EVAL + 1):
            v = fila.get(f"E{i}")
            if v is not None and not pd.isna(v) and float(v) > 0:
                pesos.append(float(v))
        if len(pesos) < 2:
            errores.append(f"Ramo '{ramo}': necesita al menos 2 evaluaciones con % en 'Ponderaciones'.")
            continue
        examen = es_si(fila.get("EXAMEN", "NO"))
        ponderaciones[ramo.lower()] = {"nombre": ramo, "pesos": pesos, "examen": examen}

    # ---- Una predicción por alumno y ramo ----------------------------------
    filas, detalles = [], {}
    for num, fila in df_notas.iterrows():
        if pd.isna(fila["ALUMNO"]) or pd.isna(fila["RAMO"]):
            continue
        alumno = str(fila["ALUMNO"]).strip()
        ramo_key = str(fila["RAMO"]).strip().lower()
        linea = num + 2  # fila visible en Excel (encabezado = fila 1)
        if ramo_key not in ponderaciones:
            errores.append(f"Fila {linea} ({alumno}): el ramo '{fila['RAMO']}' no está en 'Ponderaciones'.")
            continue
        info = ponderaciones[ramo_key]
        try:
            notas_par = [leer_nota(fila.get(f"E{i + 1}")) for i in range(len(info["pesos"]))]
            nota_ex = leer_nota(fila.get("EXAMEN")) if info["examen"] else 0.0
        except ValueError as e:
            errores.append(f"Fila {linea} ({alumno}): {e}. Usa notas 10–70 o 1.0–7.0.")
            continue

        notas, pesos, etiquetas = evaluaciones_desde(notas_par, info["pesos"], nota_ex, info["examen"])
        res = predecir(notas, pesos)
        est = res["estado"]
        if len(res["y"]) == 0:
            errores.append(f"Fila {linea} ({alumno}): no tiene notas rendidas.")
            continue

        hay_pendientes = len(res["x_fut"]) > 0
        final = nota_final_proyectada(notas, pesos, res["pred"])
        nec = nota_necesaria(est["puntos_acum"], est["peso_pendiente"], NOTA_APROBACION)
        color, mensaje = semaforo(final, res["modelos"]["rmse"], nec, hay_pendientes)

        if np.isnan(nec):
            texto_nec = "—"
        elif nec > NOTA_MAX:
            texto_nec = "Imposible"
        else:
            texto_nec = f"{max(nec, NOTA_MIN):.1f}"

        clave = f"{alumno} · {info['nombre']}"
        detalles[clave] = (res, etiquetas)
        filas.append({
            "Estado": ETIQUETA_SEMAFORO[color],
            "Alumno": alumno,
            "Ramo": info["nombre"],
            "Promedio actual": round(est["prom_actual"], 1),
            "Nota final proyectada": round(final, 1),
            "Nota (1–7)": a_decimal(final),
            "Necesita para 40": texto_nec,
            "Próxima predicción": round(float(res["pred"][0]), 1) if hay_pendientes else None,
            "Margen ±": round(res["margen"], 1),
            "Regla": res["regla"],
            "Alerta": mensaje,
            "_orden": ORDEN_SEMAFORO[color],
            "_clave": clave,
        })

    return filas, detalles, errores


def plantilla_excel() -> bytes:
    """Genera un Excel de ejemplo (alumnos anónimos) con el formato esperado."""
    notas = pd.DataFrame([
        ["Alumno 01", "Cálculo I", 65, 66, 70, None, None],
        ["Alumno 02", "Cálculo I", 55, 62, 70, None, None],
        ["Alumno 03", "Cálculo I", 40, 35, 38, None, None],
        ["Alumno 04", "Cálculo I", 70, 63, 46, None, None],
        ["Alumno 05", "Cálculo I", 48, 52, None, None, None],
        ["Alumno 06", "Cálculo I", 30, 42, 37, None, None],
        ["Alumno 07", "Cálculo I", 60, 68, 70, None, None],
        ["Alumno 01", "Programación", 64, 68, 70, 45, None],
        ["Alumno 02", "Programación", 50, 45, 42, 40, None],
        ["Alumno 03", "Programación", 38, 41, 35, None, None],
        ["Alumno 04", "Programación", 6.5, 6.8, 7.0, 6.9, None],   # escala 1.0–7.0
        ["Alumno 05", "Programación", 55, 58, 60, 62, None],
        ["Alumno 06", "Programación", 45, 60, 38, 52, None],
    ], columns=["Alumno", "Ramo", "E1", "E2", "E3", "E4", "Examen"])
    pond = pd.DataFrame([
        ["Cálculo I", 20, 30, 30, 20, "NO"],
        ["Programación", 25, 25, 25, 25, "SI"],
    ], columns=["Ramo", "E1", "E2", "E3", "E4", "Examen"])

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        notas.to_excel(writer, sheet_name="Notas", index=False)
        pond.to_excel(writer, sheet_name="Ponderaciones", index=False)
    return buffer.getvalue()


def resultados_excel(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Resultados", index=False)
    return buffer.getvalue()


# =============================================================================
# 5. VISUALIZACIÓN
# =============================================================================
def graficar(res: dict, etiquetas: list, meta: float):
    """Gráfico con puntos reales, tendencia, curva elegida, predicción y ± RMSE."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x, y, x_fut, pred = res["x"], res["y"], res["x_fut"], res["pred"]
    rmse = res["margen"]  # RMSE con margen mínimo
    n_total = len(etiquetas)
    xx = np.linspace(1, n_total, 200)

    # Líneas de referencia
    ax.axhline(NOTA_APROBACION, color="#d62728", ls="--", lw=1.2, label="Aprobación (40)")
    ax.axhline(NOTA_MAX, color="#2ca02c", ls="--", lw=1.2, label="Techo (70)")
    if meta != NOTA_APROBACION:
        ax.axhline(meta, color="#9467bd", ls=":", lw=1.2, label=f"Meta ({meta:.0f})")

    # Línea de tendencia lineal
    if res["modelos"]["lineal"] is not None:
        ax.plot(xx, recortar(np.polyval(res["modelos"]["lineal"], xx)),
                color="gray", ls="--", lw=1, alpha=0.8, label="Tendencia lineal")

    # Curva seleccionada por el cerebro híbrido
    if res["curva"] is not None and len(x_fut) > 0:
        x_curva = np.linspace(1, x_fut.max(), 200)
        ax.plot(x_curva, recortar(res["curva"](x_curva)), color="#ff7f0e", lw=2,
                label=f"Curva elegida ({res['regla'].split('·')[-1].strip()})")

    # Notas reales
    ax.scatter(x, y, s=70, color="#1f77b4", zorder=5, label="Notas reales")

    # Predicción + barra de error de Pitágoras
    if len(pred) > 0:
        ax.errorbar(x_fut, pred, yerr=rmse, fmt="none", ecolor="#d62728",
                    elinewidth=2, capsize=6, alpha=0.6, zorder=4,
                    label=f"± margen ({rmse:.1f} pts)")
        ax.scatter(x_fut, pred, marker="*", s=320, color="#d62728", zorder=6,
                   edgecolor="black", linewidth=0.6, label="Predicción")
        for xf, p in zip(x_fut, pred):
            ax.annotate(f"{p:.0f}", (xf, p), textcoords="offset points",
                        xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(np.arange(1, n_total + 1))
    ax.set_xticklabels(etiquetas)
    ax.set_ylim(5, 78)
    ax.set_ylabel("Nota (10–70)")
    ax.set_title("Trayectoria y predicción")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.9)
    fig.tight_layout()
    return fig


COLOR_ESTADO = {"rojo": "#dc3c3d", "amarillo": "#fbb315", "verde": "#0aac23"}
TEXTO_SOBRE_ESTADO = {"rojo": "white", "amarillo": "#0b0b0b", "verde": "white"}


def graficar_semaforo_por_ramo(df: pd.DataFrame):
    """Barras horizontales apiladas: cuántos alumnos hay en cada estado, por ramo."""
    ramos = sorted(df["Ramo"].unique())
    fig, ax = plt.subplots(figsize=(6, 0.7 * len(ramos) + 1.6))
    izquierda = np.zeros(len(ramos))
    for estado in ("rojo", "amarillo", "verde"):
        conteo = np.array([((df["Ramo"] == r) & (df["_orden"] == ORDEN_SEMAFORO[estado])).sum()
                           for r in ramos])
        ax.barh(ramos, conteo, left=izquierda, color=COLOR_ESTADO[estado],
                edgecolor="white", linewidth=2, height=0.6,
                label=ETIQUETA_SEMAFORO[estado].split(" ", 1)[1])
        for j, c in enumerate(conteo):
            if c > 0:
                ax.text(izquierda[j] + c / 2, j, str(c), ha="center", va="center",
                        color=TEXTO_SOBRE_ESTADO[estado], fontsize=10, fontweight="bold")
        izquierda += conteo
    ax.set_xlabel("N° de alumnos")
    ax.set_title("Semáforo por ramo", loc="left", fontsize=11)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def graficar_distribucion(df: pd.DataFrame):
    """Histograma de la nota final proyectada del curso, con la línea de aprobación."""
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(df["Nota final proyectada"], bins=np.arange(10, 75, 5), color="#4c78a8",
            edgecolor="white", linewidth=2)
    ax.axvline(NOTA_APROBACION, color="#dc3c3d", ls="--", lw=1.5)
    ax.text(NOTA_APROBACION + 0.8, ax.get_ylim()[1] * 0.92, "Aprobación (40)",
            color="#dc3c3d", fontsize=9)
    ax.set_xlim(10, 70)
    ax.set_xlabel("Nota final proyectada")
    ax.set_ylabel("N° de alumnos")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Distribución de notas proyectadas", loc="left", fontsize=11)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# =============================================================================
# 6. INTERFAZ STREAMLIT
# =============================================================================
COLORES_SEMAFORO = {
    "verde": ("#e6f4ea", "#1e8e3e", "🟢"),
    "amarillo": ("#fef7e0", "#b06000", "🟡"),
    "rojo": ("#fce8e6", "#c5221f", "🔴"),
}


def a_decimal(nota: float) -> str:
    """
    Convierte una nota 10–70 a la escala chilena 1.0–7.0 con redondeo oficial
    (desde 5 hacia arriba): 65.5 -> 6.6, 39.5 -> 4.0. Python redondea distinto
    por defecto (round(6.55, 1) puede dar 6.5), por eso se usa Decimal.
    """
    valor = Decimal(str(round(float(nota), 6))) / Decimal(10)
    return str(valor.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def caption_decimal(columna, nota: float, prefijo: str = "Nota "):
    """Texto pequeño bajo una tarjeta st.metric con el equivalente 1.0–7.0."""
    if nota is None or np.isnan(nota):
        return
    columna.caption(f"{prefijo}{a_decimal(nota)}")


def fmt(nota: float, decimal: bool) -> str:
    """Formatea una nota; opcionalmente agrega el equivalente 1.0–7.0."""
    if nota is None or np.isnan(nota):
        return "—"
    texto = f"{nota:.1f}"
    if decimal:
        texto += f" ({a_decimal(nota)})"
    return texto


def texto_necesaria(valor: float, decimal: bool) -> str:
    if np.isnan(valor):
        return "—"
    if valor > NOTA_MAX:
        return "Imposible"
    if valor <= NOTA_MIN:
        return f"≤ {fmt(NOTA_MIN, decimal)} ✔"
    return fmt(valor, decimal)


def pesos_por_defecto(n: int) -> list:
    """Reparte 100% en n partes enteras (ej: 3 -> 33, 33, 34)."""
    base = [100 // n] * n
    base[-1] += 100 - sum(base)
    return base


OPCION_MANUAL = "— Ingreso manual —"
MAX_EVAL = 8


def inicializar_estado():
    """Valores iniciales de los widgets (se guardan en session_state por su key)."""
    st.session_state.setdefault("historial", [])
    st.session_state.setdefault("n_eval", 4)
    st.session_state.setdefault("modo_examen", False)
    st.session_state.setdefault("nota_examen", 0)
    defaults = pesos_por_defecto(st.session_state.n_eval)
    for i in range(MAX_EVAL):
        st.session_state.setdefault(f"nota_{i}", 0)
        st.session_state.setdefault(f"peso_{i}", defaults[i] if i < len(defaults) else 0)


def al_cambiar_n_eval():
    """Al cambiar el número de evaluaciones, se reparten los % en partes iguales."""
    defaults = pesos_por_defecto(st.session_state.n_eval)
    for i, p in enumerate(defaults):
        st.session_state[f"peso_{i}"] = p


def cargar_caso():
    """Callback del selector: rellena notas, %, n° de evaluaciones y modo examen."""
    nombre = st.session_state.selector_caso
    if nombre == OPCION_MANUAL:
        return
    caso = next(c for c in CASOS_VALIDACION if c["nombre"] == nombre)
    n = len(caso["pesos"])
    st.session_state.n_eval = n
    st.session_state.modo_examen = caso["examen"]
    st.session_state.nota_examen = 0
    for i in range(MAX_EVAL):
        st.session_state[f"nota_{i}"] = int(caso["notas"][i]) if i < len(caso["notas"]) else 0
        st.session_state[f"peso_{i}"] = int(caso["pesos"][i]) if i < n else 0
    # Caso 11: se carga un historial de ejemplo para demostrar la capa adaptativa
    if "historial_demo" in caso:
        for ramo in caso["historial_demo"]:
            if ramo not in st.session_state.historial:
                st.session_state.historial.append(dict(ramo))


def caso_cargado(cfg: dict) -> Optional[dict]:
    """Devuelve el caso seleccionado solo si las entradas no se han modificado después."""
    nombre = st.session_state.get("selector_caso", OPCION_MANUAL)
    if nombre == OPCION_MANUAL:
        return None
    caso = next(c for c in CASOS_VALIDACION if c["nombre"] == nombre)
    n = len(caso["pesos"])
    notas_esperadas = caso["notas"] + ([] if caso["examen"] else [0] * (n - len(caso["notas"])))
    coincide = (
        cfg["modo_examen"] == caso["examen"]
        and cfg["notas"] == [float(v) for v in notas_esperadas]
        and cfg["pesos"] == [float(v) for v in caso["pesos"]]
        and cfg["examen"] == 0
    )
    return caso if coincide else None


def entradas_sidebar():
    """Construye la barra lateral y devuelve la configuración del ramo."""
    sb = st.sidebar
    sb.header("⚙️ Configuración del ramo")

    sb.selectbox("🧪 Cargar Caso Real de Validación",
                 [OPCION_MANUAL] + [c["nombre"] for c in CASOS_VALIDACION],
                 key="selector_caso", on_change=cargar_caso,
                 help="Rellena automáticamente uno de los 13 casos reales para demostrar el modelo.")

    meta = sb.number_input("🎯 Meta", min_value=10, max_value=70, value=40, step=1,
                           help="40 = aprobar, 55 = eximición")
    modo_examen = sb.checkbox("📝 Examen Final (75% / 25%)", key="modo_examen",
                              help="Las parciales valen 75% de la nota final y el examen 25%.")
    decimal = sb.checkbox("Mostrar escala 1.0–7.0", value=False)
    n_eval = sb.slider("Número de evaluaciones" + (" parciales" if modo_examen else ""),
                       min_value=3, max_value=MAX_EVAL, key="n_eval", on_change=al_cambiar_n_eval)

    sb.caption("Nota **0 = pendiente**. Los porcentajes deberían sumar **100%**"
               + (" (dentro del 75% de parciales)." if modo_examen else ".")
               + " Si representan un bloque (ej. 50%), se normalizan proporcionalmente.")

    notas, pesos = [], []
    for i in range(n_eval):
        c1, c2 = sb.columns(2)
        notas.append(c1.number_input(f"Nota E{i + 1}", min_value=0, max_value=70,
                                     step=1, key=f"nota_{i}"))
        pesos.append(c2.number_input(f"% E{i + 1}", min_value=0, max_value=100,
                                     step=1, key=f"peso_{i}"))

    examen = 0
    if modo_examen:
        examen = sb.number_input("Nota Examen Final (0 = pendiente)", min_value=0,
                                 max_value=70, step=1, key="nota_examen")

    return {
        "meta": float(meta),
        "modo_examen": modo_examen,
        "decimal": decimal,
        "notas": [float(v) for v in notas],
        "pesos": [float(v) for v in pesos],
        "examen": float(examen),
    }


def construir_evaluaciones(cfg: dict):
    """Arma la lista unificada de evaluaciones a partir de la barra lateral."""
    return evaluaciones_desde(cfg["notas"], cfg["pesos"], cfg["examen"], cfg["modo_examen"])


def validar(cfg: dict) -> list:
    errores = []
    todas = cfg["notas"] + ([cfg["examen"]] if cfg["modo_examen"] else [])
    if any(0 < n < NOTA_MIN for n in todas):
        errores.append("Las notas van de 10 a 70 (usa 0 para marcar una evaluación pendiente).")
    if any(p == 0 for p in cfg["pesos"]):
        errores.append("Hay evaluaciones con 0%: asigna un porcentaje o reduce el número de evaluaciones.")
    return errores


def tab_prediccion(cfg: dict, adn: dict):
    notas, pesos, etiquetas = construir_evaluaciones(cfg)
    res = predecir(notas, pesos, adn)
    est = res["estado"]
    dec = cfg["decimal"]
    rmse = res["modelos"]["rmse"]
    hay_pendientes = len(res["x_fut"]) > 0

    if len(res["y"]) == 0:
        st.info("👈 Ingresa al menos una nota en la barra lateral para comenzar, "
                "o carga un caso real de validación 🧪.")
        return

    suma = sum(cfg["pesos"])
    if abs(suma - 100) > 1e-6:
        st.warning(f"Los porcentajes suman {suma:.0f}% (bloque parcial): se normalizaron "
                   f"proporcionalmente para que sumen 100%.")

    nec_meta = nota_necesaria(est["puntos_acum"], est["peso_pendiente"], cfg["meta"])
    nec_aprob = nota_necesaria(est["puntos_acum"], est["peso_pendiente"], NOTA_APROBACION)
    final_proy = nota_final_proyectada(notas, pesos, res["pred"])

    margen = res["margen"]

    # ---- Tarjetas de métricas (con equivalente decimal 1.0–7.0 debajo) -----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Promedio actual", fmt(est["prom_actual"], False),
              help=f"Promedio ponderado de lo rendido ({est['peso_rendido']:.0f}% del ramo).")
    caption_decimal(c1, est["prom_actual"])

    c2.metric(f"Nota necesaria (meta {cfg['meta']:.0f})", texto_necesaria(nec_meta, False),
              help="Nota pareja que necesitas en todo lo pendiente para alcanzar la meta.")
    if not np.isnan(nec_meta):
        if nec_meta > NOTA_MAX:
            c2.caption("Sobre 7.0")
        else:
            caption_decimal(c2, max(nec_meta, NOTA_MIN))

    c3.metric("Riesgo Pitágoras", f"± {margen:.1f} pts",
              help=(f"Error de Pitágoras (RMSE) respecto a la recta de tendencia: {rmse:.1f} pts. "
                    f"Con pocas notas el RMSE sale artificialmente bajo, por eso se usa un margen "
                    f"mínimo de ± {MARGEN_MINIMO:.0f} pts (error medio observado en la validación)."))
    c3.caption(f"± {margen / 10:.1f} en escala 1–7"
               + (" · margen mínimo" if margen > rmse else ""))

    c4.metric("Nota final proyectada", fmt(final_proy, False),
              delta=f"{final_proy - NOTA_APROBACION:+.1f} vs 40")
    caption_decimal(c4, final_proy)

    # ---- Semáforo -----------------------------------------------------------
    color, mensaje = semaforo(final_proy, rmse, nec_aprob, hay_pendientes)
    fondo, borde, icono = COLORES_SEMAFORO[color]
    st.markdown(
        f"""<div style="background:{fondo};border-left:6px solid {borde};
        padding:0.8rem 1rem;border-radius:8px;margin:0.5rem 0 1rem 0;">
        <b style="color:{borde};font-size:1.1rem;">{icono} Alerta temprana: {color.upper()}</b><br>
        <span style="color:#333;">{mensaje}</span></div>""",
        unsafe_allow_html=True,
    )

    # ---- Regla aplicada y predicciones -------------------------------------
    st.markdown(f"**🧠 Regla aplicada:** {res['regla']}")
    st.caption(res["explicacion"])

    if hay_pendientes:
        filas = []
        for xf, p, pb in zip(res["x_fut"], res["pred"], res["pred_base"]):
            idx = int(xf) - 1
            fila = {
                "Evaluación": etiquetas[idx],
                "Peso en nota final": f"{pesos[idx]:.2f}%",
                "Predicción": fmt(p, dec),
                "Nota (1–7)": a_decimal(p),
                "Rango (± margen)": f"{recortar(p - margen):.0f} – {recortar(p + margen):.0f}",
            }
            if res["impulso_adn"] > 0:
                fila["Sin ADN"] = fmt(pb, dec)
            filas.append(fila)
        st.dataframe(filas, hide_index=True, use_container_width=True)

        # ---- Simulador "¿y si saco...?" ------------------------------------
        mostrar_simulador(notas, pesos, etiquetas, res, cfg["meta"])

    # ---- Comparación con la realidad (si se cargó un caso de validación) ---
    caso = caso_cargado(cfg)
    if caso is not None and hay_pendientes:
        reales = np.asarray(caso["reales"], dtype=float)
        errores = np.abs(res["pred"] - reales)
        pares = " · ".join(f"predicho {p:.0f} vs real {r:.0f} (error {e:.1f})"
                           for p, r, e in zip(res["pred"], reales, errores))
        st.success(f"🧪 **{caso['nombre']}** — {pares}")

    # ---- Desglose examen ----------------------------------------------------
    if cfg["modo_examen"]:
        mostrar_desglose_examen(cfg, res, dec)

    # ---- Gráfico ------------------------------------------------------------
    fig = graficar(res, etiquetas, cfg["meta"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ---- Detalle matemático -------------------------------------------------
    with st.expander("🔢 Ver modelos matemáticos ajustados"):
        m = res["modelos"]
        if m["lineal"] is not None:
            st.latex(rf"\text{{Lineal: }} y = {m['lineal'][0]:.3f}x {m['lineal'][1]:+.3f}")
            st.latex(rf"\text{{Logarítmica: }} y = {m['log'][0]:.3f}\ln(x) {m['log'][1]:+.3f}")
        if m["cuadratica"] is not None:
            a, b, c = m["cuadratica"]
            st.latex(rf"\text{{Cuadrática: }} y = {a:.3f}x^2 {b:+.3f}x {c:+.3f}")
            if a != 0:
                st.caption(f"Vértice de la parábola en x = {-b / (2 * a):.2f}")
        st.latex(rf"\text{{RMSE}} = \sqrt{{\tfrac{{1}}{{n}}\sum (y_i - \hat y_i)^2}} = {m['rmse']:.2f}")
        if m["lineal"] is None:
            st.caption("Se necesitan al menos 2 notas para ajustar regresiones.")

    # ---- Guardar en historial ----------------------------------------------
    with st.expander("💾 Guardar este ramo en mi historial (ADN Académico)"):
        nombre = st.text_input("Nombre del ramo", key="nombre_guardar", placeholder="Ej: Cálculo I")
        if st.button("Guardar ramo"):
            st.session_state.historial.append({
                "ramo": nombre.strip() or f"Ramo {len(st.session_state.historial) + 1}",
                "notas": [n for n in notas if n > 0],
            })
            st.success("Ramo guardado. Revisa la pestaña 🧬 ADN Académico.")
            st.rerun()


def mostrar_desglose_examen(cfg: dict, res: dict, dec: bool):
    """Desglose 75% parciales / 25% examen."""
    st.subheader("📝 Desglose Examen Final (75% / 25%)")
    n_par = len(cfg["notas"])
    notas_par = np.array(cfg["notas"])
    pesos_par = np.array(cfg["pesos"], dtype=float)
    pesos_par = pesos_par * 100.0 / pesos_par.sum()  # normaliza si es un bloque parcial

    # Completar parciales pendientes con las predicciones
    notas_proy = notas_par.copy()
    for xf, p in zip(res["x_fut"], res["pred"]):
        if int(xf) <= n_par:
            notas_proy[int(xf) - 1] = p
    prom_par = float(np.sum(notas_proy * pesos_par) / 100.0)
    parciales_completas = np.all(notas_par > 0)

    if cfg["examen"] > 0:
        nota_ex, etiqueta_ex = cfg["examen"], "Examen (rendido)"
    else:
        pred_ex = res["pred"][res["x_fut"] == n_par + 1]
        nota_ex, etiqueta_ex = float(pred_ex[0]), "Examen (predicho)"

    nec_ex = (cfg["meta"] - PESO_PARCIALES * prom_par) / PESO_EXAMEN

    c1, c2, c3 = st.columns(3)
    c1.metric("Promedio parciales" + ("" if parciales_completas else " (proy.)"),
              fmt(prom_par, False), help=f"Aporta {PESO_PARCIALES * prom_par:.1f} pts (75%)")
    caption_decimal(c1, prom_par)
    c2.metric(etiqueta_ex, fmt(nota_ex, False), help=f"Aporta {PESO_EXAMEN * nota_ex:.1f} pts (25%)")
    caption_decimal(c2, nota_ex)
    c3.metric(f"Necesitas en examen (meta {cfg['meta']:.0f})", texto_necesaria(nec_ex, False))
    if nec_ex > NOTA_MAX:
        c3.caption("Sobre 7.0")
    else:
        caption_decimal(c3, max(nec_ex, NOTA_MIN))

    final = PESO_PARCIALES * prom_par + PESO_EXAMEN * nota_ex
    st.markdown(
        f"Nota final = 0.75 × {prom_par:.1f} + 0.25 × {nota_ex:.1f} = "
        f"**{fmt(final, False)}** (Nota {a_decimal(final)})"
    )


def mostrar_simulador(notas, pesos, etiquetas, res: dict, meta: float):
    """
    Simulador "¿y si saco...?": el alumno mueve la nota de cada evaluación pendiente
    y ve al instante su nota final. Parte desde la predicción del modelo.
    """
    st.subheader("🎛️ Simulador: ¿y si saco...?")
    st.caption("Mueve las notas pendientes para ver cómo cambia tu nota final. "
               "Parten en la predicción del modelo.")

    # La key incluye las notas actuales: si cambian las entradas, el simulador se reinicia
    firma = "_".join(f"{n:.0f}" for n in notas) + "_" + "_".join(f"{p:.1f}" for p in pesos)

    simuladas = []
    columnas = st.columns(min(len(res["x_fut"]), 4))
    for k, (xf, p) in enumerate(zip(res["x_fut"], res["pred"])):
        idx = int(xf) - 1
        col = columnas[k % len(columnas)]
        valor = col.slider(f"{etiquetas[idx]} ({pesos[idx]:.1f}%)", min_value=10, max_value=70,
                           value=int(round(float(p))), step=1, key=f"sim_{idx}_{firma}")
        col.caption(f"Nota {a_decimal(valor)}")
        simuladas.append(valor)

    final_sim = nota_final_proyectada(notas, pesos, simuladas)
    if final_sim >= meta:
        icono, texto = "🟢", f"Con esas notas alcanzas tu meta de {meta:.0f}."
    elif final_sim >= NOTA_APROBACION:
        icono, texto = "🟡", f"Apruebas, pero no alcanzas tu meta de {meta:.0f}."
    else:
        icono, texto = "🔴", "Con esas notas reprobarías el ramo."

    c1, c2 = st.columns([1, 2])
    c1.metric("Nota final simulada", f"{final_sim:.1f}",
              delta=f"{final_sim - NOTA_APROBACION:+.1f} vs 40")
    caption_decimal(c1, final_sim)
    c2.markdown(f"### {icono}\n{texto}")


def tab_adn():
    st.subheader("🧬 ADN Académico (memoria del estudiante)")
    st.caption(
        "Guarda tus ramos anteriores para que el sistema aprenda tu patrón. Si sueles rebotar "
        "a 68–70 después de una nota bajo 40, las próximas predicciones tras una nota baja "
        "recibirán un impulso adaptativo de +15% a +20%."
    )

    # Ingreso manual de un ramo anterior
    with st.form("form_ramo", clear_on_submit=True):
        c1, c2 = st.columns([1, 2])
        nombre = c1.text_input("Ramo", placeholder="Ej: Física I")
        texto = c2.text_input("Notas en orden (separadas por coma)", placeholder="35, 67, 70, 37, 68, 70")
        if st.form_submit_button("➕ Agregar al historial"):
            try:
                valores = [float(v) for v in texto.replace(";", ",").split(",") if v.strip()]
                if not valores or any(v < NOTA_MIN or v > NOTA_MAX for v in valores):
                    raise ValueError
                st.session_state.historial.append(
                    {"ramo": nombre.strip() or f"Ramo {len(st.session_state.historial) + 1}",
                     "notas": valores})
                st.success("Ramo agregado.")
            except ValueError:
                st.error("Ingresa notas válidas entre 10 y 70 separadas por coma.")

    historial = st.session_state.historial
    adn = calcular_adn(historial)

    if historial:
        st.dataframe(
            [{"Ramo": r["ramo"], "Notas": ", ".join(f"{n:.0f}" for n in r["notas"])} for r in historial],
            hide_index=True, use_container_width=True,
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Ramos guardados", adn["n_ramos"])
    c2.metric("Factor de rebote", f"{adn['rebotes']}/{adn['eventos']}" if adn["eventos"] else "—",
              help="Rebotes a ≥68 después de una nota <40.")
    c3.metric("Consistencia histórica",
              f"± {adn['rmse_hist']:.1f} pts" if adn["rmse_hist"] is not None else "—",
              help="RMSE promedio de tus ramos anteriores.")

    if adn["activo"]:
        st.success(f"Impulso adaptativo ACTIVO: +{adn['factor'] * 100:.0f}% sobre la predicción base "
                   f"cuando tu última nota sea menor a 40.")
    else:
        st.info("Impulso adaptativo inactivo (no hay evidencia suficiente de rebotes fuertes).")

    # Persistencia: session_state se borra al recargar, así que se ofrece exportar/importar
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Exportar historial (JSON)",
                       data=json.dumps(historial, ensure_ascii=False, indent=2),
                       file_name="historial_academico.json", mime="application/json",
                       disabled=not historial)
    archivo = c2.file_uploader("⬆️ Importar historial", type="json", label_visibility="collapsed")
    if archivo is not None and st.session_state.get("_ultimo_import") != archivo.name:
        try:
            datos = json.load(archivo)
            st.session_state.historial = [
                {"ramo": str(r["ramo"]), "notas": [float(n) for n in r["notas"]]} for r in datos
            ]
            st.session_state["_ultimo_import"] = archivo.name
            st.rerun()
        except Exception:
            st.error("El archivo no tiene el formato esperado.")
    if c3.button("🗑️ Borrar historial", disabled=not historial):
        st.session_state.historial = []
        st.rerun()


def tab_validacion():
    """
    Corre los 13 casos reales y muestra qué tan cerca estuvo el modelo.
    No usa el historial del usuario, para que el resultado sea siempre reproducible.
    """
    st.subheader("🧪 Validación con 13 casos reales")
    st.caption(
        "Cada caso se ingresa con las notas que el estudiante tenía en ese momento; el modelo "
        "predice las evaluaciones pendientes y se compara con lo que realmente sacó. "
        "El caso 11 usa un historial de ejemplo para activar la capa adaptativa (ADN)."
    )

    filas, todos_errores, todos_dentro, todos_reales, todas_preds = [], [], [], [], []
    errores_promedio, errores_ultima = [], []
    for caso in CASOS_VALIDACION:
        ev = evaluar_caso(caso)
        # Líneas base (predictores ingenuos) para comparar el valor real del modelo
        errores_promedio += list(np.abs(ev["res"]["estado"]["prom_actual"] - ev["reales"]))
        errores_ultima += list(np.abs(caso["notas"][-1] - ev["reales"]))
        todos_reales.append(ev["reales"])
        todas_preds.append(ev["pred"])
        todos_errores += list(ev["errores"])
        todos_dentro += list(ev["dentro_rmse"])
        filas.append({
            "Caso": caso["nombre"],
            "Notas": ", ".join(str(n) for n in caso["notas"]),
            "Regla": ev["res"]["regla"],
            "Predicción": ", ".join(f"{p:.0f}" for p in ev["pred"]),
            "Real": ", ".join(f"{r:.0f}" for r in ev["reales"]),
            "Error abs.": ", ".join(f"{e:.1f}" for e in ev["errores"]),
            "± margen": f"{ev['res']['margen']:.1f}",
        })

    errores = np.array(todos_errores)
    c1, c2, c3 = st.columns(3)
    c1.metric("Error medio absoluto (MAE)", f"{errores.mean():.2f} pts")
    c2.metric("Predicciones a ≤ 5 pts", f"{np.mean(errores <= 5) * 100:.0f}%",
              help=f"{int(np.sum(errores <= 5))} de {len(errores)} notas predichas.")
    c3.metric("Dentro del rango ± margen", f"{np.mean(todos_dentro) * 100:.0f}%")

    # ---- Comparación contra líneas base ------------------------------------
    st.markdown("#### ¿Predice mejor que un método simple?")
    st.caption(
        "Una predicción solo aporta valor si le gana a métodos ingenuos. Se compara el error "
        "del modelo con dos líneas base: repetir la última nota y repetir el promedio actual."
    )
    mae_modelo = float(errores.mean())
    mae_prom = float(np.mean(errores_promedio))
    mae_ultima = float(np.mean(errores_ultima))
    comparacion = [
        {"Método": "Repetir la última nota", "Error medio (pts)": round(mae_ultima, 2)},
        {"Método": "Repetir el promedio actual", "Error medio (pts)": round(mae_prom, 2)},
        {"Método": "ProyectaNotas (modelo híbrido)", "Error medio (pts)": round(mae_modelo, 2)},
    ]
    st.dataframe(comparacion, hide_index=True, use_container_width=True)
    st.success(f"El modelo reduce el error en {(1 - mae_modelo / mae_prom) * 100:.0f}% frente a "
               f"usar el promedio y en {(1 - mae_modelo / mae_ultima) * 100:.0f}% frente a "
               f"repetir la última nota.")
    st.caption("⚠️ Estos 13 casos también se usaron para definir las reglas, así que el error real "
               "con alumnos nuevos probablemente sea algo mayor (ver Limitaciones).")

    st.markdown("#### Detalle por caso")
    st.dataframe(filas, hide_index=True, use_container_width=True)

    # Gráfico: predicho vs real (la diagonal es la predicción perfecta)
    reales = np.concatenate(todos_reales)
    preds = np.concatenate(todas_preds)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([35, 72], [35, 72], color="gray", ls="--", lw=1, label="Predicción perfecta")
    ax.fill_between([35, 72], [30, 67], [40, 77], color="gray", alpha=0.12, label="± 5 pts")
    ax.scatter(reales, preds, s=60, color="#1f77b4", edgecolor="black", zorder=3)
    ax.set_xlim(35, 72)
    ax.set_ylim(35, 72)
    ax.set_xlabel("Nota real")
    ax.set_ylabel("Nota predicha")
    ax.set_title("Predicho vs real (13 casos)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def tab_institucion():
    """Modo Institución: sube un Excel con un curso y ve el semáforo de cada alumno."""
    st.subheader("🏫 Modo Institución")
    st.caption(
        "Sube un Excel con las notas de un curso y ProyectaNotas calcula la predicción y el "
        "semáforo de cada alumno, ordenados del mayor al menor riesgo."
    )
    st.info("🔒 Las notas son datos personales. Usa nombres anonimizados para probar y pide "
            "autorización a la institución antes de usar datos reales. La app no guarda los archivos.")

    c1, c2 = st.columns([1, 2])
    c1.download_button("⬇️ Descargar plantilla Excel", data=plantilla_excel(),
                       file_name="plantilla_proyectanotas.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c2.expander("📋 Formato del Excel"):
        st.markdown(
            """
**Hoja `Notas`:** `Alumno | Ramo | E1 | E2 | … | E8 | Examen`
**Hoja `Ponderaciones`:** `Ramo | E1 | E2 | … | E8 | Examen (SI/NO)`

- Celda vacía o 0 = evaluación pendiente.
- Notas en escala 10–70 o 1.0–7.0.
- Cada ramo usa las columnas que tengan % en `Ponderaciones`.
- Si el ramo tiene examen (SI), las E1…En valen 75% y el examen 25%.
"""
        )

    archivo = st.file_uploader("Sube el Excel del curso", type=["xlsx"])
    if archivo is None:
        st.caption("👆 Puedes probar con la plantilla: trae 13 filas de ejemplo con alumnos anónimos.")
        return

    try:
        hojas = pd.read_excel(archivo, sheet_name=None)
    except Exception:
        st.error("No se pudo leer el archivo. Verifica que sea un Excel (.xlsx) válido.")
        return

    filas, detalles, errores = procesar_curso(hojas)
    if errores:
        with st.expander(f"⚠️ {len(errores)} fila(s) con problemas (no se incluyeron)",
                         expanded=not filas):
            for e in errores:
                st.write("•", e)
    if not filas:
        st.error("No hay filas válidas para analizar.")
        return

    df = pd.DataFrame(filas).sort_values(["_orden", "Nota final proyectada"]).reset_index(drop=True)

    # ---- Filtros (en una fila) ---------------------------------------------
    f1, f2 = st.columns(2)
    ramos_sel = f1.multiselect("Ramo", sorted(df["Ramo"].unique()), default=sorted(df["Ramo"].unique()))
    estados = list(ETIQUETA_SEMAFORO.values())
    estados_sel = f2.multiselect("Estado", estados, default=estados)
    vista = df[df["Ramo"].isin(ramos_sel) & df["Estado"].isin(estados_sel)]
    if vista.empty:
        st.warning("Ningún alumno coincide con los filtros.")
        return

    # ---- Resumen -------------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registros analizados", len(vista))
    m2.metric("🔴 Riesgo de reprobación", int((vista["_orden"] == 0).sum()))
    m3.metric("🟡 Riesgo moderado", int((vista["_orden"] == 1).sum()))
    m4.metric("🟢 Seguros", int((vista["_orden"] == 2).sum()))

    g1, g2 = st.columns(2)
    for col, fig in ((g1, graficar_semaforo_por_ramo(vista)), (g2, graficar_distribucion(vista))):
        col.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ---- Tabla ordenada por riesgo -------------------------------------------
    st.markdown("#### Alumnos ordenados por riesgo")
    visibles = vista.drop(columns=["_orden", "_clave"])
    st.dataframe(visibles, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Descargar resultados (Excel)", data=resultados_excel(visibles),
                       file_name="resultados_proyectanotas.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # ---- Detalle de un alumno -------------------------------------------------
    st.markdown("#### 🔍 Detalle de un alumno")
    clave = st.selectbox("Alumno · Ramo", vista["_clave"].tolist())
    res, etiquetas = detalles[clave]
    st.markdown(f"**🧠 Regla aplicada:** {res['regla']}")
    st.caption(res["explicacion"])
    fig = graficar(res, etiquetas, NOTA_APROBACION)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("La alerta es una estimación con margen de error: úsala para iniciar una "
               "conversación de apoyo con el estudiante, no para etiquetarlo.")


def tab_metodologia():
    st.subheader("📘 Metodología")
    st.markdown(
        """
**No es IA generativa.** El sistema usa *Machine Learning supervisado (regresión por mínimos
cuadrados)* con `numpy` y un cerebro de reglas calibradas con casos reales.

**Modelos**
- **Lineal** `np.polyfit(x, y, 1)` → pendiente: ¿subes o bajas?
- **Cuadrático** `np.polyfit(x, y, 2)` → concavidad y vértice (cima de la parábola).
- **Logarítmico** `a·ln(x) + b` → desaceleración realista cerca del techo 70.
- **Error de Pitágoras (RMSE)** `sqrt(mean((y − ŷ)²))` → consistencia del alumno y banda de confianza.

**Cerebro híbrido (orden de prioridad)**
1. *Ramo cerrado*: ≥42 pts acumulados, lo pendiente pesa ≤15% y la eximición es imposible → ~39.
1b. *Rebote dentro del ramo*: la última nota es <40, pero en el mismo ramo ya hubo una nota <40
   seguida de una recuperación (≥60) → promedio de esa recuperación. No requiere historial.
2. *Efecto rescate*: última nota <50 con historial ≥60 → promedio ponderado actual.
3. *Parábola en la cima*: a<0, última ≥67 y desaceleración o prueba ≥25% → cuadrática.
4. *Subida brusca*: dos subidas ≥6 pts → 50% logarítmica + 50% promedio actual.
5. *Estabilización*: subida gradual o prueba ≤15% → logarítmica.
6. *Respaldo*: tendencia lineal. Todo se recorta a [10, 70].

**Capa adaptativa:** el ADN Académico aplica +15% a +20% cuando tu historial muestra rebotes
fuertes (68–70) después de notas bajo 40. Es opcional: la regla 1b detecta el rebote sin historial.

**Margen de error:** se usa el RMSE, pero nunca menos de ± 3 pts. Con 2–3 notas el RMSE sale casi
cero y daría una precisión falsa; 3 pts es el error medio observado en la validación.
"""
    )

    st.subheader("⚠️ Limitaciones")
    st.markdown(
        """
- **Pocos datos.** Las reglas se definieron y validaron con 13 casos reales. Como son los mismos
  casos, el error de la pestaña Validación es optimista: con alumnos nuevos probablemente sea mayor.
- **Pocas notas por ramo.** Con 3 notas la parábola pasa exactamente por todos los puntos, así que
  el ajuste siempre "se ve perfecto". Por eso se usa un margen mínimo de ± 3 pts.
- **Factores que el modelo no ve:** dificultad de cada prueba, cambios de profesor, salud,
  trabajo o problemas personales. Una caída sin señales previas no se puede anticipar
  (ej. caso 6: se esperaba ~68 y la nota real fue 54).
- **Reglas calibradas con un solo caso.** Algunos umbrales (piso 39, regla 1b) se apoyan en un
  único caso real y deben confirmarse con más datos.

**Trabajo futuro:** reunir casos reales nuevos (de otros alumnos y ramos), validar con casos que el
modelo no haya visto (validación cruzada) y recién entonces ajustar los parámetros.
"""
    )

    st.subheader("🤝 Uso ético")
    st.markdown(
        """
- La predicción es una **estimación con margen de error**, no un resultado seguro.
- En una institución, la alerta debe llevar a **una conversación de apoyo** con el estudiante,
  nunca a etiquetarlo, sancionarlo o decidir por él.
- Las notas son **datos personales**: usar nombres anonimizados al probar, no compartir los
  archivos y contar con autorización de la institución antes de usar datos reales.
- La aplicación **no guarda** los archivos subidos: solo existen mientras la sesión está abierta.
"""
    )


def main():
    st.set_page_config(page_title="ProyectaNotas", page_icon="📈", layout="wide")

    # Memoria del estudiante y valores iniciales de los widgets
    inicializar_estado()

    st.title("📈 ProyectaNotas: Sistema predictivo y de alerta temprana académica")
    st.caption("Regresión matemática + reglas calibradas · Escala chilena 10–70 · Aprobación 40")

    cfg = entradas_sidebar()
    errores = validar(cfg)
    adn = calcular_adn(st.session_state.historial)

    t1, t2, t3, t4, t5 = st.tabs(["📊 Predicción", "🏫 Modo Institución", "🧬 ADN Académico",
                                  "🧪 Validación", "📘 Metodología"])
    with t1:
        if errores:
            for e in errores:
                st.error(e)
        else:
            tab_prediccion(cfg, adn)
    with t2:
        tab_institucion()
    with t3:
        tab_adn()
    with t4:
        tab_validacion()
    with t5:
        tab_metodologia()


if __name__ == "__main__":
    main()
