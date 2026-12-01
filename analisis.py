"""
===============================================================================
 PROYECTO FINAL INTEGRADOR - INC-2505 Analisis y Exploracion de Datos
 Motor analitico (Unidades 1 a 5), desacoplado de la interfaz.
===============================================================================
 Alumno : Torres Hernandez Dorian Idari   -   No. de control: 23680452
 Docente: Aristides Caballero Alfaro
 Instituto Tecnologico de Cuautla - TecNM

 Situacion: centro de distribucion de ultima milla. Se analiza la telemetria
 de 240 jornadas de reparto para (a) diferenciar la flota por tipo de ruta y
 (b) evaluar si el nuevo sistema de ruteo asistido reduce el tiempo por
 entrega.

 Este modulo corre solo:   python analisis.py
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.stattools import durbin_watson

# ---------------------------------------------------------------------------
# Parametros del estudio. Una sola semilla gobierna todo el proyecto.
# ---------------------------------------------------------------------------
SEMILLA = 42
N_JORNADAS = 360
N_SEMANAS = 8
ALPHA = 0.05

ETIQUETA_MANUAL = "Manual"
ETIQUETA_ASISTIDO = "Asistido"

# Perfiles operativos latentes: (n, media_paq, sd_paq, media_km, sd_km, p_asistido)
# La ultima columna es la fuente del sesgo de asignacion: el sistema asistido
# se desplego primero en zonas urbanas.
PERFILES_LATENTES = [
    ("Zona compacta",  120, 148.0, 16.0,  32.0,  7.0, 0.70),
    ("Zona intermedia", 120,  84.0, 14.0,  88.0, 16.0, 0.50),
    ("Zona extendida",  120,  38.0, 10.0, 186.0, 24.0, 0.30),
]

# Modelo de tiempo (minutos de jornada)
T_BASE = 35.0           # alistamiento en el centro de distribucion
T_POR_KM = 2.00         # minutos de traslado por kilometro
T_POR_PAQUETE = 2.20    # minutos por parada de entrega
AHORRO_KM_ASISTIDO = 0.06       # mejor secuencia de paradas
AHORRO_PAQUETE_ASISTIDO = 0.35  # efecto real del sistema, por entrega
T_RUIDO = 18.0

# Modelo de combustible (litros)
C_BASE = 1.50
C_POR_KM = 0.085
C_POR_PAQUETE = 0.022   # penalizacion de arranque y paro
C_RUIDO = 0.90

# Suciedad inyectada (problemas de calidad del dataset)
PCT_MINUTOS_FALTANTES = 0.06    # la terminal no cerro el registro de la jornada
N_DESPACHO_CORRUPTO = 9         # el despachador cargo el tanque, no solo la jornada

VARIABLES_AGRUPAMIENTO = ["paquetes_entregados", "km_recorridos"]

NOMBRES_SEGMENTO = ["Urbano denso", "Suburbano mixto", "Rural disperso"]

POLITICAS = {
    "Urbano denso": "Micro-hub de barrio con reparto a pie y bici-carga eléctrica",
    "Suburbano mixto": "Van estándar con optimización de secuencia de paradas",
    "Rural disperso": "Consolidación en puntos de retiro y visitas en días alternos",
}


# ===========================================================================
#  UNIDAD 1 — Situacion y datos
# ===========================================================================

def generar_datos_crudos() -> pd.DataFrame:
    """Telemetria cruda de 240 jornadas, con los problemas de calidad incluidos.

    El sorteo usa numpy.random.default_rng, cuyo flujo de bits es estable entre
    versiones. (El generador de DuckDB cambio de comportamiento entre versiones
    mayores, de modo que no sirve para fijar un entregable publicado.)
    """
    rng = np.random.default_rng(SEMILLA)
    filas = []

    for nombre_latente, n, mp, sp, mk, sk, p_asist in PERFILES_LATENTES:
        paquetes = np.maximum(8.0, rng.normal(mp, sp, n))
        kilometros = np.maximum(5.0, rng.normal(mk, sk, n))
        asistido = rng.random(n) < p_asist

        for paq, km, asis in zip(paquetes, kilometros, asistido):
            a = 1.0 if asis else 0.0
            minutos = (
                T_BASE
                + (T_POR_KM - AHORRO_KM_ASISTIDO * a) * km
                + (T_POR_PAQUETE - AHORRO_PAQUETE_ASISTIDO * a) * paq
                + rng.normal(0.0, T_RUIDO)
            )
            combustible = (
                C_BASE + C_POR_KM * km + C_POR_PAQUETE * paq + rng.normal(0.0, C_RUIDO)
            )
            filas.append({
                "perfil_latente": nombre_latente,
                "paquetes_entregados": round(float(paq)),
                "km_recorridos": round(float(km), 1),
                "minutos_jornada": round(float(minutos), 1),
                "combustible_l": round(max(0.3, float(combustible)), 2),
                "sistema_ruteo": ETIQUETA_ASISTIDO if asis else ETIQUETA_MANUAL,
            })

    df = pd.DataFrame(filas)
    df = df.sample(frac=1.0, random_state=SEMILLA).reset_index(drop=True)
    df.insert(0, "jornada_id", range(1, len(df) + 1))
    df.insert(1, "semana", rng.integers(1, N_SEMANAS + 1, len(df)))

    # --- Problema de calidad 1: registros de tiempo que nunca se cerraron ----
    df["_minutos_reales"] = df["minutos_jornada"]   # solo para auditar al final
    n_faltantes = int(round(PCT_MINUTOS_FALTANTES * len(df)))
    idx_faltantes = rng.choice(df.index, size=n_faltantes, replace=False)
    df.loc[idx_faltantes, "minutos_jornada"] = np.nan

    # --- Problema de calidad 2: despacho de combustible mal atribuido --------
    # En esas jornadas el operador llenó el tanque completo y el sistema cargó
    # todo el despacho a la jornada, no solo lo consumido en la ruta.
    df["_combustible_real"] = df["combustible_l"]   # solo para auditar al final
    idx_despacho = rng.choice(df.index, size=N_DESPACHO_CORRUPTO, replace=False)
    # Un llenado de tanque es una cantidad fija (~52-70 L), no proporcional a
    # la ruta: por eso delata el error aunque la jornada haya sido corta.
    df.loc[idx_despacho, "combustible_l"] = np.round(
        rng.uniform(52.0, 70.0, N_DESPACHO_CORRUPTO), 2
    )

    # Bitacora de auditoria: se usa SOLO para verificar al final, nunca para analizar.
    df["_fue_imputado"] = False
    df.loc[idx_faltantes, "_fue_imputado"] = True
    df["_despacho_corrupto"] = False
    df.loc[idx_despacho, "_despacho_corrupto"] = True

    return df


def descripcion_variables() -> pd.DataFrame:
    """Diccionario de datos: tipo, unidad y origen de cada variable."""
    return pd.DataFrame([
        ("jornada_id", "Entero (identificador)", "—",
         "Folio interno de la jornada. No identifica al repartidor."),
        ("semana", "Entero ordinal", "semana 1–8",
         "Semana de operación en que ocurrió la jornada."),
        ("paquetes_entregados", "Cuantitativa discreta", "paquetes",
         "Conteo de entregas exitosas, del sistema de rastreo de guías."),
        ("km_recorridos", "Cuantitativa continua", "kilómetros",
         "Distancia del viaje reportada por la terminal GPS del vehículo."),
        ("minutos_jornada", "Cuantitativa continua", "minutos",
         "Tiempo entre la salida y el retorno al centro de distribución."),
        ("combustible_l", "Cuantitativa continua", "litros",
         "Consumo de la jornada, del registro de despacho de combustible."),
        ("sistema_ruteo", "Cualitativa nominal", "Manual / Asistido",
         "Si la ruta se planeó a mano o con el nuevo sistema de ruteo asistido."),
    ], columns=["Variable", "Tipo", "Unidad", "Origen"])


# ===========================================================================
#  UNIDAD 2 — Estadistica descriptiva y exploratoria
# ===========================================================================

def resumen_descriptivo(serie: pd.Series) -> dict:
    """Media, mediana, desviacion estandar y rango de una variable."""
    s = pd.to_numeric(serie, errors="coerce").dropna()
    if s.empty:
        return {}
    return {
        "n": int(s.size),
        "media": float(s.mean()),
        "mediana": float(s.median()),
        "desv_std": float(s.std(ddof=1)),
        "minimo": float(s.min()),
        "maximo": float(s.max()),
        "rango": float(s.max() - s.min()),
        "q1": float(s.quantile(0.25)),
        "q3": float(s.quantile(0.75)),
    }


def tabla_descriptiva(df: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    filas = []
    for col in columnas:
        r = resumen_descriptivo(df[col])
        if r:
            filas.append({"Variable": col, "n": r["n"], "Media": r["media"],
                          "Mediana": r["mediana"], "Desv. estándar": r["desv_std"],
                          "Mínimo": r["minimo"], "Máximo": r["maximo"], "Rango": r["rango"]})
    return pd.DataFrame(filas).round(3)


def limites_tukey(serie: pd.Series, factor: float = 1.5) -> tuple[float, float, float, float]:
    """Regla de Tukey: devuelve (Q1, Q3, limite_inferior, limite_superior)."""
    s = pd.to_numeric(serie, errors="coerce").dropna()
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    return q1, q3, q1 - factor * iqr, q3 + factor * iqr


def detectar_atipicos(df: pd.DataFrame, columna: str, factor: float = 1.5) -> pd.DataFrame:
    """Jornadas que caen fuera de los bigotes de Tukey para una variable."""
    _, _, lim_inf, lim_sup = limites_tukey(df[columna], factor)
    serie = pd.to_numeric(df[columna], errors="coerce")
    mascara = (serie < lim_inf) | (serie > lim_sup)
    return df.loc[mascara.fillna(False)].copy()


def tabla_tukey(df: pd.DataFrame, columnas: list[str], factor: float = 1.5) -> pd.DataFrame:
    """Aplica la regla de Tukey a cada variable y cuenta los atipicos."""
    filas = []
    for col in columnas:
        q1, q3, li, ls = limites_tukey(df[col], factor)
        s = pd.to_numeric(df[col], errors="coerce")
        n_bajo = int((s < li).sum())
        n_alto = int((s > ls).sum())
        filas.append({
            "Variable": col, "Q1": q1, "Q3": q3, "IQR": q3 - q1,
            "Límite inferior": li, "Límite superior": ls,
            "Atípicos bajos": n_bajo, "Atípicos altos": n_alto,
            "Total atípicos": n_bajo + n_alto,
        })
    return pd.DataFrame(filas).round(3)


# ===========================================================================
#  UNIDAD 3 — Preparacion y limpieza
# ===========================================================================

@dataclass
class Bitacora:
    """Registro auditable de cada transformacion aplicada al dataset."""
    minutos_faltantes: int = 0
    mediana_imputada: float = 0.0
    litros_recortados: int = 0
    limite_inferior_l: float = 0.0
    limite_superior_l: float = 0.0
    pasos: list[str] = field(default_factory=list)


def winsorizar_combustible(df_crudo: pd.DataFrame, factor_tukey: float = 1.5
                           ) -> tuple[pd.DataFrame, Bitacora]:
    """Etapa 1 de la limpieza: capping del consumo contra los bigotes de Tukey."""
    df = df_crudo.copy()
    bit = Bitacora()

    q1, q3, lim_inf, lim_sup = limites_tukey(df["combustible_l"], factor_tukey)
    mascara = (df["combustible_l"] < lim_inf) | (df["combustible_l"] > lim_sup)
    fuera = mascara.sum()
    df["_fue_recortado"] = mascara
    df["combustible_l"] = df["combustible_l"].clip(lower=lim_inf, upper=lim_sup).round(2)
    bit.litros_recortados = int(fuera)
    bit.limite_inferior_l = lim_inf
    bit.limite_superior_l = lim_sup
    bit.pasos.append(
        f"Winsorización de combustible_l a los bigotes de Tukey "
        f"[{lim_inf:.2f}, {lim_sup:.2f}] L: {int(fuera)} jornadas recortadas."
    )
    return df, bit


def imputar_minutos(df: pd.DataFrame, bit: Bitacora,
                    por_segmento: bool = True) -> pd.DataFrame:
    """Etapa 2: imputacion por mediana del tiempo de jornada.

    Se ejecuta DESPUES del agrupamiento a proposito. K-Means solo usa paquetes
    y kilometros, que no tienen faltantes, de modo que los segmentos ya estan
    disponibles cuando toca rellenar el tiempo. Eso permite usar la mediana del
    propio segmento en lugar de la mediana global: los tres regimenes de ruta
    duran cosas muy distintas y una sola mediana para todos sesga el relleno.
    """
    salida = df.copy()
    faltantes = int(salida["minutos_jornada"].isna().sum())
    mediana_global = float(salida["minutos_jornada"].median())

    if por_segmento and "segmento" in salida.columns:
        medianas = salida.groupby("segmento")["minutos_jornada"].transform("median")
        salida["minutos_jornada"] = salida["minutos_jornada"].fillna(medianas)
        detalle = "mediana de su propio segmento"
    else:
        detalle = f"mediana global ({mediana_global:.1f} min)"

    # Red de seguridad por si algun segmento quedara sin mediana
    salida["minutos_jornada"] = salida["minutos_jornada"].fillna(mediana_global).round(1)

    bit.minutos_faltantes = faltantes
    bit.mediana_imputada = mediana_global
    bit.pasos.append(
        f"Imputación por {detalle} de minutos_jornada: "
        f"{faltantes} valores faltantes completados."
    )
    return salida


def derivar_variables(df: pd.DataFrame, bit: Bitacora | None = None) -> pd.DataFrame:
    """Indicadores operativos que se construyen sobre los datos ya limpios."""
    salida = df.copy()
    salida["densidad_entrega"] = (salida["paquetes_entregados"] / salida["km_recorridos"]).round(4)
    salida["min_por_entrega"] = (salida["minutos_jornada"] / salida["paquetes_entregados"]).round(4)
    salida["litros_por_entrega"] = (salida["combustible_l"] / salida["paquetes_entregados"]).round(4)
    if bit is not None:
        bit.pasos.append(
            "Variables derivadas: densidad_entrega (paq/km), min_por_entrega y "
            "litros_por_entrega."
        )
    return salida


def comparar_imputacion(df_con_segmento: pd.DataFrame) -> pd.DataFrame:
    """Mide el error de cada estrategia de imputacion contra el valor real.

    Esto solo es posible porque el dataset es simulado y se conserva el tiempo
    original de las jornadas que luego se marcaron como faltantes. En un caso
    real el valor verdadero no existe: esta tabla es la justificación de por
    qué se adoptó la mediana por segmento.
    """
    faltantes = df_con_segmento[df_con_segmento["_fue_imputado"]].copy()
    if faltantes.empty:
        return pd.DataFrame()

    reales = faltantes["_minutos_reales"].astype(float)
    mediana_global = float(df_con_segmento["minutos_jornada"].median())
    por_seg = df_con_segmento.groupby("segmento")["minutos_jornada"].median()
    estimado_seg = faltantes["segmento"].map(por_seg).astype(float)

    def _errores(est):
        e = (est - reales).abs()
        return float(e.mean()), float(np.sqrt(np.mean((est - reales) ** 2)))

    eam_g, rmse_g = _errores(pd.Series(mediana_global, index=reales.index))
    eam_s, rmse_s = _errores(estimado_seg)

    return pd.DataFrame([
        {"Estrategia": "Mediana global", "Jornadas imputadas": len(faltantes),
         "Error absoluto medio (min)": round(eam_g, 2), "RMSE (min)": round(rmse_g, 2)},
        {"Estrategia": "Mediana por segmento", "Jornadas imputadas": len(faltantes),
         "Error absoluto medio (min)": round(eam_s, 2), "RMSE (min)": round(rmse_s, 2)},
    ])


def estandarizar(df: pd.DataFrame, columnas: list[str]) -> tuple[np.ndarray, StandardScaler]:
    """Estandarizacion z-score. Indispensable antes de K-Means."""
    escalador = StandardScaler()
    X = escalador.fit_transform(df[columnas])
    return X, escalador


# ===========================================================================
#  UNIDAD 4 — Analisis inferencial
# ===========================================================================

@dataclass
class ResultadoPruebaT:
    etiqueta: str
    n_a: int
    n_b: int
    media_a: float
    media_b: float
    diferencia: float
    t: float
    gl: float
    p_valor: float
    ic_inf: float
    ic_sup: float
    d_cohen: float
    p_levene: float
    p_shapiro_a: float
    p_shapiro_b: float
    valida: bool = True

    @property
    def rechaza(self) -> bool:
        return self.p_valor < ALPHA


def prueba_t_sistemas(df: pd.DataFrame, columna: str = "min_por_entrega",
                      etiqueta: str = "Todas las rutas") -> ResultadoPruebaT | None:
    """Prueba t de dos muestras independientes: Manual vs Asistido.

    Se usa la correccion de Welch, que no supone varianzas iguales: es la
    opcion segura cuando los grupos tienen tamanos y dispersiones distintas.
    """
    a = df.loc[df["sistema_ruteo"] == ETIQUETA_MANUAL, columna].dropna().to_numpy()
    b = df.loc[df["sistema_ruteo"] == ETIQUETA_ASISTIDO, columna].dropna().to_numpy()
    if len(a) < 3 or len(b) < 3:
        return None

    t_stat, p_bilateral = stats.ttest_ind(a, b, equal_var=False)
    diferencia = float(a.mean() - b.mean())   # Manual - Asistido = ahorro

    # Grados de libertad de Welch-Satterthwaite
    va, vb = a.var(ddof=1), b.var(ddof=1)
    na, nb = len(a), len(b)
    err = np.sqrt(va / na + vb / nb)
    gl = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    t_critico = stats.t.ppf(1 - ALPHA / 2, gl)

    s_combinada = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    d = diferencia / s_combinada if s_combinada > 0 else np.nan

    return ResultadoPruebaT(
        etiqueta=etiqueta,
        n_a=na, n_b=nb,
        media_a=float(a.mean()), media_b=float(b.mean()),
        diferencia=diferencia,
        t=float(t_stat), gl=float(gl), p_valor=float(p_bilateral),
        ic_inf=float(diferencia - t_critico * err),
        ic_sup=float(diferencia + t_critico * err),
        d_cohen=float(d),
        p_levene=float(stats.levene(a, b).pvalue),
        p_shapiro_a=float(stats.shapiro(a).pvalue) if 3 <= na <= 5000 else np.nan,
        p_shapiro_b=float(stats.shapiro(b).pvalue) if 3 <= nb <= 5000 else np.nan,
    )


@dataclass
class ResultadoRegresion:
    x: str
    y: str
    n: int
    pendiente: float
    intercepto: float
    r_pearson: float
    p_pearson: float
    r2: float
    r2_ajustado: float
    rmse: float
    ic_pendiente: tuple[float, float]
    p_shapiro_residuos: float
    durbin_watson: float
    p_breusch_pagan: float
    modelo: object = None


def regresion_simple(df: pd.DataFrame, x: str, y: str) -> ResultadoRegresion | None:
    """Regresion lineal simple por minimos cuadrados, con Pearson y diagnostico."""
    datos = df[[x, y]].dropna()
    if len(datos) < 5:
        return None

    xv = datos[x].to_numpy(dtype=float)
    yv = datos[y].to_numpy(dtype=float)

    modelo = sm.OLS(yv, sm.add_constant(xv)).fit()
    residuos = modelo.resid
    r, p_r = stats.pearsonr(xv, yv)
    ic = modelo.conf_int(alpha=ALPHA)[1]

    try:
        from statsmodels.stats.diagnostic import het_breuschpagan
        p_bp = float(het_breuschpagan(residuos, modelo.model.exog)[1])
    except Exception:
        p_bp = float("nan")

    return ResultadoRegresion(
        x=x, y=y, n=len(datos),
        pendiente=float(modelo.params[1]),
        intercepto=float(modelo.params[0]),
        r_pearson=float(r), p_pearson=float(p_r),
        r2=float(modelo.rsquared), r2_ajustado=float(modelo.rsquared_adj),
        rmse=float(np.sqrt(np.mean(residuos ** 2))),
        ic_pendiente=(float(ic[0]), float(ic[1])),
        p_shapiro_residuos=float(stats.shapiro(residuos).pvalue) if len(residuos) <= 5000 else np.nan,
        durbin_watson=float(durbin_watson(residuos)),
        p_breusch_pagan=p_bp,
        modelo=modelo,
    )


# ===========================================================================
#  UNIDAD 5 — Tecnica de exploracion: K-Means
# ===========================================================================

def seleccionar_k(X: np.ndarray, k_min: int = 2, k_max: int = 6) -> tuple[int, list[int], list[float]]:
    """Elige k por coeficiente de silueta. Devuelve (k_optimo, rango, puntajes)."""
    rango = list(range(k_min, k_max + 1))
    puntajes = []
    for k in rango:
        etiquetas = KMeans(n_clusters=k, random_state=SEMILLA, n_init=10).fit_predict(X)
        puntajes.append(float(silhouette_score(X, etiquetas)))
    return rango[int(np.argmax(puntajes))], rango, puntajes


def agrupar(df: pd.DataFrame, X: np.ndarray, escalador: StandardScaler,
            k: int) -> tuple[pd.DataFrame, np.ndarray, KMeans]:
    """Entrena K-Means definitivo y bautiza los segmentos a partir de los datos."""
    modelo = KMeans(n_clusters=k, random_state=SEMILLA, n_init=10).fit(X)
    salida = df.copy()
    salida["cluster"] = modelo.labels_
    centroides = escalador.inverse_transform(modelo.cluster_centers_)

    # Las etiquetas numericas de K-Means son arbitrarias: el nombre de negocio
    # se deriva de la densidad de entrega, no del numero de cluster.
    sumas = salida.groupby("cluster")[["paquetes_entregados", "km_recorridos"]].sum()
    orden = (sumas["paquetes_entregados"] / sumas["km_recorridos"]).sort_values(ascending=False)
    nombres = NOMBRES_SEGMENTO[:k] if k <= len(NOMBRES_SEGMENTO) else \
        [f"Segmento {i + 1}" for i in range(k)]
    mapa = dict(zip(orden.index, nombres))
    salida["segmento"] = salida["cluster"].map(mapa)
    salida["politica"] = salida["segmento"].map(POLITICAS).fillna("Por definir")
    return salida, centroides, modelo


def perfilar_segmentos(df: pd.DataFrame) -> pd.DataFrame:
    """Perfilamiento de negocio en unidades reales, resuelto con SQL en DuckDB."""
    con = duckdb.connect(database=":memory:")
    con.register("rutas", df)
    perfil = con.execute("""
        SELECT
            segmento,
            COUNT(*)                                              AS jornadas,
            ROUND(AVG(paquetes_entregados), 1)                    AS paquetes_prom,
            ROUND(AVG(km_recorridos), 1)                          AS km_prom,
            ROUND(AVG(minutos_jornada), 1)                        AS minutos_prom,
            ROUND(SUM(paquetes_entregados) * 1.0
                  / SUM(km_recorridos), 3)                        AS densidad_paq_km,
            ROUND(SUM(minutos_jornada) * 1.0
                  / SUM(paquetes_entregados), 3)                  AS min_por_entrega,
            ROUND(SUM(combustible_l) * 1.0
                  / SUM(paquetes_entregados), 4)                  AS litros_por_entrega,
            ROUND(100.0 * SUM(CASE WHEN sistema_ruteo = 'Asistido'
                                   THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_asistido
        FROM rutas
        GROUP BY segmento
        ORDER BY densidad_paq_km DESC;
    """).df()
    con.close()
    perfil["politica"] = perfil["segmento"].map(POLITICAS).fillna("Por definir")
    return perfil


# ===========================================================================
#  Comparacion antes / despues de la limpieza (U3, nivel "Completo")
# ===========================================================================

def comparar_limpieza(df_crudo: pd.DataFrame, df_limpio: pd.DataFrame) -> pd.DataFrame:
    """Cuantifica como cambia cada resultado al limpiar el dataset."""
    filas = []

    crudo_l = df_crudo["combustible_l"]
    limpio_l = df_limpio["combustible_l"]
    filas.append(("Media de combustible_l", crudo_l.mean(), limpio_l.mean(), "L"))
    filas.append(("Desv. estándar de combustible_l", crudo_l.std(ddof=1),
                  limpio_l.std(ddof=1), "L"))
    filas.append(("Máximo de combustible_l", crudo_l.max(), limpio_l.max(), "L"))

    # El tiempo de jornada: antes solo se podia calcular con los registros completos
    filas.append(("Jornadas con tiempo utilizable",
                  float(df_crudo["minutos_jornada"].notna().sum()),
                  float(df_limpio["minutos_jornada"].notna().sum()), "jornadas"))
    filas.append(("Media de minutos_jornada",
                  float(df_crudo["minutos_jornada"].mean()),
                  float(df_limpio["minutos_jornada"].mean()), "min"))
    filas.append(("Desv. estándar de minutos_jornada",
                  float(df_crudo["minutos_jornada"].std(ddof=1)),
                  float(df_limpio["minutos_jornada"].std(ddof=1)), "min"))

    # Regresion combustible ~ km, antes y despues
    base = df_crudo.dropna(subset=["km_recorridos", "combustible_l"])
    r_crudo, _ = stats.pearsonr(base["km_recorridos"], base["combustible_l"])
    r_limpio, _ = stats.pearsonr(df_limpio["km_recorridos"], df_limpio["combustible_l"])
    filas.append(("Pearson r (km ↔ combustible)", r_crudo, r_limpio, "—"))

    m_crudo = sm.OLS(base["combustible_l"].to_numpy(),
                     sm.add_constant(base["km_recorridos"].to_numpy())).fit()
    m_limpio = sm.OLS(df_limpio["combustible_l"].to_numpy(),
                      sm.add_constant(df_limpio["km_recorridos"].to_numpy())).fit()
    filas.append(("Pendiente de la regresión", float(np.asarray(m_crudo.params)[1]),
                  float(np.asarray(m_limpio.params)[1]), "L/km"))
    filas.append(("R² de la regresión", m_crudo.rsquared, m_limpio.rsquared, "—"))
    filas.append(("RMSE de la regresión",
                  float(np.sqrt(np.mean(m_crudo.resid ** 2))),
                  float(np.sqrt(np.mean(m_limpio.resid ** 2))), "L"))

    tabla = pd.DataFrame(filas, columns=["Indicador", "Datos crudos", "Datos limpios", "Unidad"])
    tabla["Cambio"] = tabla["Datos limpios"] - tabla["Datos crudos"]
    return tabla.round(4)


# ===========================================================================
#  Orquestador: ejecuta el pipeline completo U1 -> U5
# ===========================================================================

@dataclass
class Resultados:
    """Todo lo que el tablero necesita, calculado una sola vez."""
    crudo: pd.DataFrame
    datos: pd.DataFrame                 # limpio, segmentado y con derivadas
    bitacora: Bitacora
    rango_k: list[int]
    puntajes_silueta: list[float]
    k_optimo: int
    silueta: float
    centroides: np.ndarray
    escalador: StandardScaler
    perfil: pd.DataFrame
    t_global: ResultadoPruebaT | None
    t_por_segmento: list[ResultadoPruebaT]
    regresion: ResultadoRegresion | None
    regresion_sensibilidad: ResultadoRegresion | None
    tabla_limpieza: pd.DataFrame
    tabla_imputacion: pd.DataFrame
    ari_auditoria: float


def ejecutar_pipeline(factor_tukey: float = 1.5) -> Resultados:
    """Corre el estudio completo en el orden en que se justifica cada paso."""
    crudo = generar_datos_crudos()

    # U3-a: capping del combustible (no toca las variables de agrupamiento)
    base, bitacora = winsorizar_combustible(crudo, factor_tukey)

    # U5: K-Means sobre paquetes y kilometros, que no tienen faltantes
    X, escalador = estandarizar(base, VARIABLES_AGRUPAMIENTO)
    k_opt, rango, puntajes = seleccionar_k(X)
    segmentado, centroides, _ = agrupar(base, X, escalador, k_opt)

    # U3-b: ya con los segmentos disponibles, se imputa el tiempo
    tabla_imputacion = comparar_imputacion(
        imputar_minutos(segmentado, Bitacora(), por_segmento=True)
    )
    datos = imputar_minutos(segmentado, bitacora, por_segmento=True)
    datos = derivar_variables(datos, bitacora)

    # U4: inferencia
    t_global = prueba_t_sistemas(datos, etiqueta="Todas las rutas juntas")
    t_segmentos = []
    for seg in datos["segmento"].drop_duplicates():
        r = prueba_t_sistemas(datos[datos["segmento"] == seg], etiqueta=str(seg))
        if r:
            t_segmentos.append(r)
    t_segmentos.sort(key=lambda r: NOMBRES_SEGMENTO.index(r.etiqueta)
                     if r.etiqueta in NOMBRES_SEGMENTO else 99)

    regresion = regresion_simple(datos, "km_recorridos", "combustible_l")

    # Sensibilidad: el mismo ajuste excluyendo las jornadas que hubo que
    # recortar. Mide cuánta distorsión deja el capping en el resultado final.
    sin_recorte = datos[~datos["_fue_recortado"]] if "_fue_recortado" in datos.columns else datos
    regresion_sens = regresion_simple(sin_recorte, "km_recorridos", "combustible_l")

    return Resultados(
        crudo=crudo, datos=datos, bitacora=bitacora,
        rango_k=rango, puntajes_silueta=puntajes,
        k_optimo=k_opt, silueta=max(puntajes),
        centroides=centroides, escalador=escalador,
        perfil=perfilar_segmentos(datos),
        t_global=t_global, t_por_segmento=t_segmentos,
        regresion=regresion, regresion_sensibilidad=regresion_sens,
        tabla_limpieza=comparar_limpieza(crudo, datos),
        tabla_imputacion=tabla_imputacion,
        ari_auditoria=float(adjusted_rand_score(datos["perfil_latente"], datos["cluster"])),
    )


# ===========================================================================
#  Ejecucion directa: python analisis.py
# ===========================================================================

def _linea(titulo: str) -> None:
    print("\n" + "=" * 78)
    print(titulo)
    print("=" * 78)


def main() -> None:
    res = ejecutar_pipeline()
    crudo, datos = res.crudo, res.datos

    _linea("UNIDAD 1 — Situacion y datos")
    print(f"Jornadas registradas        : {len(crudo)}")
    print(f"Faltantes en minutos_jornada: {int(crudo['minutos_jornada'].isna().sum())}")
    print(f"Reparto del sistema de ruteo:\n{crudo['sistema_ruteo'].value_counts().to_string()}")

    _linea("UNIDAD 2 — Estadistica descriptiva (datos crudos)")
    numericas = ["paquetes_entregados", "km_recorridos", "minutos_jornada", "combustible_l"]
    print(tabla_descriptiva(crudo, numericas).to_string(index=False))
    print("\nRegla de Tukey (1.5 x IQR):")
    print(tabla_tukey(crudo, numericas).to_string(index=False))
    atip = detectar_atipicos(crudo, "combustible_l")
    print(f"\nAtipicos de combustible detectados: {len(atip)} "
          f"(despachos mal atribuidos: {int(atip['_despacho_corrupto'].sum())} "
          f"de {N_DESPACHO_CORRUPTO})")

    _linea("UNIDAD 3 — Preparacion y limpieza")
    for paso in res.bitacora.pasos:
        print(" •", paso)
    print("\nError de cada estrategia de imputacion (medido contra el valor real):")
    print(res.tabla_imputacion.to_string(index=False))
    print("\nAntes y despues de la limpieza:")
    print(res.tabla_limpieza.to_string(index=False))

    _linea("UNIDAD 4 — Analisis inferencial")
    t = res.t_global
    print("[Comparacion ingenua: todas las rutas juntas]")
    print(f"  Manual   n={t.n_a:3d}  media={t.media_a:7.3f} min/entrega")
    print(f"  Asistido n={t.n_b:3d}  media={t.media_b:7.3f} min/entrega")
    print(f"  Diferencia = {t.diferencia:.3f}   t={t.t:.3f}  gl={t.gl:.1f}  p={t.p_valor:.3e}")
    print(f"  IC 95% = [{t.ic_inf:.3f}, {t.ic_sup:.3f}]   d de Cohen = {t.d_cohen:.3f}")

    print("\n[Comparacion estratificada por segmento]")
    for r in res.t_por_segmento:
        marca_sig = "SI" if r.rechaza else "no"
        print(f"  {r.etiqueta:17s} dif={r.diferencia:6.3f}  "
              f"IC95=[{r.ic_inf:6.3f}, {r.ic_sup:6.3f}]  p={r.p_valor:.3e}  "
              f"n={r.n_a}/{r.n_b}  significativo={marca_sig}")

    g = res.regresion
    print("\n[Regresion lineal simple: combustible_l ~ km_recorridos]")
    print(f"  combustible = {g.intercepto:.4f} + {g.pendiente:.5f} * km")
    print(f"  Pearson r = {g.r_pearson:.4f} (p={g.p_pearson:.2e})   R2 = {g.r2:.4f}")
    print(f"  IC 95% de la pendiente = [{g.ic_pendiente[0]:.5f}, {g.ic_pendiente[1]:.5f}]")
    print(f"  RMSE = {g.rmse:.4f} L   Shapiro(residuos) p = {g.p_shapiro_residuos:.4f}")
    print(f"  Durbin-Watson = {g.durbin_watson:.3f}   Breusch-Pagan p = {g.p_breusch_pagan:.4f}")
    gs = res.regresion_sensibilidad
    if gs:
        print(f"  [sensibilidad] excluyendo las {g.n - gs.n} jornadas recortadas: "
              f"r={gs.r_pearson:.4f}  R2={gs.r2:.4f}  pendiente={gs.pendiente:.5f}")

    _linea("UNIDAD 5 — K-Means")
    for k, s_ in zip(res.rango_k, res.puntajes_silueta):
        print(f"  k={k} -> silueta {s_:.4f}" + ("   <- seleccionado" if k == res.k_optimo else ""))
    print()
    print(res.perfil.drop(columns=["politica"]).to_string(index=False))
    print(f"\nAuditoria posterior — ARI contra los perfiles latentes: {res.ari_auditoria:.4f}")
    print("\nPolitica asignada a cada segmento:")
    for _, fila in res.perfil.iterrows():
        print(f"  {fila['segmento']:17s} -> {fila['politica']}")


if __name__ == "__main__":
    main()
