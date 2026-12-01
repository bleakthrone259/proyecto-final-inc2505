"""
===============================================================================
 PROYECTO FINAL INTEGRADOR - INC-2505 Analisis y Exploracion de Datos
 Tablero de Streamlit: una seccion por unidad del programa.
===============================================================================
 Alumno : Torres Hernandez Dorian Idari  -  No. de control: 23680452
 Docente: Aristides Caballero Alfaro
 Instituto Tecnologico de Cuautla - TecNM

 Ejecutar en local:
     pip install -r requirements.txt
     streamlit run app.py
 La app queda en http://localhost:8501
===============================================================================
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import analisis as an
import graficas as g

st.set_page_config(
    page_title="Última milla · Proyecto final INC-2505",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Carga del estudio. Se calcula una sola vez por sesion.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Ejecutando el análisis…")
def cargar(factor_tukey: float) -> an.Resultados:
    return an.ejecutar_pipeline(factor_tukey=factor_tukey)


@st.cache_data(show_spinner=False)
def silueta_para(k: int, factor_tukey: float) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Reagrupa con un k elegido por el usuario, sin tocar el resultado oficial."""
    res = cargar(factor_tukey)
    X, escalador = an.estandarizar(res.datos, an.VARIABLES_AGRUPAMIENTO)
    datos, centroides, modelo = an.agrupar(res.datos, X, escalador, k)
    from sklearn.metrics import silhouette_score
    return datos, centroides, float(silhouette_score(X, modelo.labels_))


def mostrar(fig) -> None:
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def enumerar(nombres: list[str]) -> str:
    """Une una lista en español: 'A', 'A y B', 'A, B y C'."""
    nombres = list(nombres)
    if not nombres:
        return "—"
    if len(nombres) == 1:
        return nombres[0]
    return ", ".join(nombres[:-1]) + " y " + nombres[-1]


# ---------------------------------------------------------------------------
# Barra lateral: controles
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Proyecto final · INC-2505")
    st.caption(
        "**Torres Hernández Dorian Idari**  \n"
        "No. de control 23680452  \n"
        "Análisis y Exploración de Datos  \n"
        "Docente: Arístides Caballero Alfaro  \n"
        "Instituto Tecnológico de Cuautla · TecNM"
    )
    st.divider()

    st.markdown("#### Filtros de exploración")
    st.caption("Afectan las vistas exploratorias de la Unidad 2 y la tabla de datos.")

    factor_tukey = st.slider(
        "Factor de la regla de Tukey", min_value=1.0, max_value=3.0,
        value=1.5, step=0.1,
        help="1.5 es el valor clásico. Subirlo vuelve la regla más permisiva "
             "y detecta menos jornadas atípicas.",
    )

res = cargar(factor_tukey)
datos = res.datos

with st.sidebar:
    segmentos_sel = st.multiselect(
        "Segmentos", options=an.NOMBRES_SEGMENTO,
        default=an.NOMBRES_SEGMENTO,
    )
    sistemas_sel = st.multiselect(
        "Sistema de ruteo", options=[an.ETIQUETA_MANUAL, an.ETIQUETA_ASISTIDO],
        default=[an.ETIQUETA_MANUAL, an.ETIQUETA_ASISTIDO],
    )
    semana_min, semana_max = st.slider(
        "Semanas de operación", min_value=1, max_value=an.N_SEMANAS,
        value=(1, an.N_SEMANAS),
    )
    st.divider()
    st.caption(
        "Las Unidades 3, 4 y 5 siempre se calculan sobre el conjunto completo: "
        "las conclusiones publicadas no deben cambiar según lo que se filtre."
    )

filtrado = datos[
    datos["segmento"].isin(segmentos_sel)
    & datos["sistema_ruteo"].isin(sistemas_sel)
    & datos["semana"].between(semana_min, semana_max)
]


# ---------------------------------------------------------------------------
# Encabezado e indicadores
# ---------------------------------------------------------------------------
st.title("Segmentación de rutas de última milla y evaluación del ruteo asistido")
st.markdown(
    "**Pregunta de decisión:** ¿cómo debe diferenciarse la flota según el tipo de ruta, "
    "y el nuevo sistema de ruteo asistido realmente reduce el tiempo por entrega lo "
    "suficiente para justificar su despliegue a toda la operación?"
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Jornadas analizadas", f"{len(datos)}",
          help="Cada fila es un repartidor en un día de operación.")
k2.metric("Segmentos detectados", f"k = {res.k_optimo}",
          help=f"Elegido por coeficiente de silueta ({res.silueta:.3f}).")
k3.metric("Ahorro aparente", f"{res.t_global.diferencia:.2f} min",
          delta="comparación ingenua", delta_color="off",
          help="Diferencia global sin considerar el tipo de ruta.")

demostrables = [r for r in res.t_por_segmento if r.rechaza]
if demostrables:
    promedio_real = float(np.mean([r.diferencia for r in demostrables]))
    k4.metric("Ahorro demostrable", f"{promedio_real:.2f} min",
              delta=f"en {len(demostrables)} de {len(res.t_por_segmento)} segmentos",
              delta_color="off",
              help="Promedio de los segmentos donde la diferencia resultó significativa.")
    k5.metric("Factor de sobreestimación",
              f"{res.t_global.diferencia / promedio_real:.1f}×",
              delta="la cifra global exagera", delta_color="inverse",
              help="Cuántas veces la comparación ingenua exagera el beneficio real.")

st.divider()

u1, u2, u3, u4, u5, u6 = st.tabs([
    "1 · Situación y datos",
    "2 · Estadística descriptiva",
    "3 · Preparación y limpieza",
    "4 · Análisis inferencial",
    "5 · Agrupamiento K-Means",
    "6 · Conclusión y recomendación",
])


# ===========================================================================
#  UNIDAD 1 — Situacion y datos
# ===========================================================================
with u1:
    st.header("Situación propia y descripción del conjunto de datos")

    izq, der = st.columns([3, 2])
    with izq:
        st.subheader("Contexto del problema")
        st.markdown(
            "Un centro de distribución metropolitano opera con una **flota homogénea**: "
            "todas las rutas se atienden con la misma camioneta de carga, sin importar si "
            "el repartidor entrega 150 paquetes en ocho cuadras o 35 paquetes repartidos "
            "en 200 kilómetros de camino rural.\n\n"
            "Al mismo tiempo, la empresa está desplegando un **sistema de ruteo asistido** "
            "que calcula automáticamente la secuencia de paradas. El despliegue empezó por "
            "las zonas urbanas y avanza de forma desigual.\n\n"
            "La gerencia de operaciones tiene un presupuesto de renovación limitado y "
            "necesita responder dos preguntas que hoy nadie sabe contestar:\n\n"
            "1. **¿Cuántos tipos de ruta existen realmente en la operación?** Nadie etiquetó "
            "nunca las rutas: no hay una columna que diga *urbana* o *rural*. Esa "
            "clasificación es lo que hay que descubrir en los datos.\n"
            "2. **¿El ruteo asistido reduce el tiempo por entrega?** Y si lo reduce, "
            "¿lo suficiente para justificar extenderlo a toda la operación?"
        )

        st.subheader("Por qué este conjunto de datos sirve para responderla")
        st.markdown(
            "La unidad de observación —una jornada de reparto— es exactamente la unidad en "
            "la que se toma la decisión: se asigna un vehículo y una política a una ruta, no "
            "a un paquete ni a un cliente. Las dos variables de volumen (`paquetes_entregados` "
            "y `km_recorridos`) determinan el **costo por entrega**, que es el criterio "
            "económico de la decisión de flota, y su cociente —paquetes por kilómetro— resume "
            "el régimen operativo en un solo número.\n\n"
            "Para la segunda pregunta, `sistema_ruteo` registra el tratamiento y "
            "`minutos_jornada` el resultado, con observaciones de ambos grupos en las mismas "
            "ocho semanas, lo que permite una comparación directa.\n\n"
            "**Lo que este conjunto no puede responder:** no contiene ventanas horarias "
            "comprometidas, peso o volumen de la carga, ni tiempo de conducción separado del "
            "tiempo detenido. Por eso el estudio llega hasta recomendar un esquema de flota, "
            "no hasta dimensionar el tamaño exacto de cada vehículo."
        )

    with der:
        st.subheader("Consideración ética y de privacidad")
        st.warning(
            "Esta telemetría describe la jornada de **personas trabajadoras**, no de "
            "máquinas. El mismo dato que sirve para planear la flota sirve para vigilar y "
            "sancionar a un repartidor, y ese es el riesgo principal del proyecto."
        )
        st.markdown(
            "**Protocolo de manejo adoptado:**\n\n"
            "1. **Seudonimización.** El conjunto no contiene nombre, número de empleado ni "
            "identificador del repartidor. La llave es `jornada_id`, un folio de la ruta, no "
            "de la persona.\n"
            "2. **Sin trazas de ubicación.** Se conserva la distancia total recorrida, nunca "
            "el recorrido punto por punto, que permitiría reconstruir dónde estuvo alguien a "
            "cada hora.\n"
            "3. **Limitación de propósito.** El resultado se entrega agregado por segmento "
            "para decidir **esquema de flota y política de entrega**. Queda explícitamente "
            "fuera de alcance usarlo para calificar, rankear o sancionar desempeño "
            "individual.\n"
            "4. **Umbral de agregación.** No se publica ningún indicador de un grupo con "
            "menos de 20 jornadas, para que no se pueda inferir a una sola persona.\n"
            "5. **Transparencia.** El personal debe saber qué se mide y para qué, y el "
            "resultado del análisis debe estar disponible para quien aparece en los datos.\n\n"
            "**Un riesgo que el análisis sí introduce:** al segmentar rutas se crean "
            "categorías que podrían volverse etiquetas sobre las personas asignadas a ellas. "
            "Por eso los segmentos se nombran por su **régimen operativo** y no por ningún "
            "atributo de quien las atiende."
        )

    st.divider()
    st.subheader("Diccionario de datos")
    st.dataframe(an.descripcion_variables(), use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Jornadas registradas", f"{len(res.crudo)}")
    c2.metric("Semanas de operación", f"{an.N_SEMANAS}")
    c3.metric("Variables medidas", "6")

    st.caption(
        "Conjunto de datos propio, construido para esta situación. Es una simulación "
        "determinista: la semilla está fija, de modo que las cifras del tablero son "
        "reproducibles y auditables."
    )

    with st.expander("Ver una muestra de los datos crudos, tal como llegan"):
        st.dataframe(
            res.crudo.drop(columns=[c for c in res.crudo.columns if c.startswith("_")])
            .head(15),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Obsérvense desde ya dos problemas: celdas vacías en `minutos_jornada` y "
            "valores de `combustible_l` imposibles para una sola jornada."
        )


# ===========================================================================
#  UNIDAD 2 — Estadistica descriptiva y exploratoria
# ===========================================================================
with u2:
    st.header("Estadística descriptiva y exploratoria")
    numericas = ["paquetes_entregados", "km_recorridos", "minutos_jornada", "combustible_l"]

    st.subheader("Medidas de tendencia central y de dispersión")
    st.dataframe(an.tabla_descriptiva(res.crudo, numericas),
                 use_container_width=True, hide_index=True)
    st.caption(
        "Calculadas sobre los datos **crudos**, antes de cualquier limpieza: es el "
        "retrato del problema tal como llega."
    )

    st.markdown(
        "**Lectura.** En `paquetes_entregados` y `km_recorridos` la media y la mediana se "
        "separan de forma notoria, señal de una distribución que no es simétrica. En "
        "`combustible_l` la separación es extrema y el máximo queda muy lejos del tercer "
        "cuartil: ahí hay algo que no es variación normal de la operación."
    )

    st.divider()
    st.subheader("Histograma y diagrama de caja")

    col_sel = st.selectbox(
        "Variable a explorar", options=numericas, index=3,
        format_func=lambda c: c.replace("_", " ").capitalize(),
    )
    _, _, li, ls = an.limites_tukey(res.crudo[col_sel], factor_tukey)

    h1, h2 = st.columns(2)
    with h1:
        mostrar(g.histograma(res.crudo, col_sel,
                             col_sel.replace("_", " ").capitalize(), (li, ls)))
    with h2:
        mostrar(g.caja_por_grupo(
            filtrado if not filtrado.empty else datos, col_sel, "segmento",
            col_sel.replace("_", " ").capitalize(), an.NOMBRES_SEGMENTO))

    st.divider()
    st.subheader(f"Regla de Tukey (factor {factor_tukey:g} × IQR)")
    st.latex(r"\text{Límites} = \left[\, Q_1 - k\cdot IQR,\;\; Q_3 + k\cdot IQR \,\right]"
             r"\qquad IQR = Q_3 - Q_1")
    st.dataframe(an.tabla_tukey(res.crudo, numericas, factor_tukey),
                 use_container_width=True, hide_index=True)

    atipicos = an.detectar_atipicos(res.crudo, "combustible_l", factor_tukey)
    st.markdown(
        f"**Anomalías propias de este problema.** Con el factor actual la regla marca "
        f"**{len(atipicos)} jornadas** por su consumo de combustible. Al revisarlas una por "
        f"una no son rutas pesadas: son jornadas en las que el operador **llenó el tanque "
        f"completo** y el sistema cargó todo el despacho a esa ruta en lugar de solo lo "
        f"consumido. Se delatan porque un llenado es una cantidad casi fija (alrededor de "
        f"52 a 70 litros) y aparece lo mismo en rutas largas que en cortas."
    )
    if not atipicos.empty:
        st.dataframe(
            atipicos[["jornada_id", "semana", "paquetes_entregados", "km_recorridos",
                      "combustible_l", "sistema_ruteo"]].head(12),
            use_container_width=True, hide_index=True,
        )

    st.info(
        "**Un límite de la regla que conviene reconocer.** Tukey no marca ni un solo valor "
        "en `paquetes_entregados`, `km_recorridos` ni `minutos_jornada`. No es que esas "
        "variables estén impecables: es que su distribución tiene **tres modas** —los tres "
        "regímenes de ruta— y eso ensancha el rango intercuartílico hasta que los bigotes "
        "quedan fuera del rango posible de los datos. La regla supone una distribución "
        "aproximadamente unimodal; cuando no lo es, pierde sensibilidad. En `combustible_l` "
        "sí funciona porque ahí la contaminación es un bloque separado del resto."
    )

    st.divider()
    st.subheader("Comparación de la distribución entre subgrupos")

    c1, c2 = st.columns(2)
    with c1:
        mostrar(g.caja_por_grupo(datos, "min_por_entrega", "segmento",
                                 "Minutos por entrega", an.NOMBRES_SEGMENTO))
    with c2:
        mostrar(g.caja_por_grupo(datos, "min_por_entrega", "sistema_ruteo",
                                 "Minutos por entrega",
                                 [an.ETIQUETA_MANUAL, an.ETIQUETA_ASISTIDO]))

    perfil = res.perfil
    mas_caro = perfil.iloc[-1]
    mas_barato = perfil.iloc[0]
    st.success(
        f"**Conclusión accionable de la exploración.** Las dos cajas de la izquierda no se "
        f"traslapan: el tiempo por entrega de **{mas_caro['segmento']}** "
        f"({mas_caro['min_por_entrega']:.2f} min) y el de **{mas_barato['segmento']}** "
        f"({mas_barato['min_por_entrega']:.2f} min) pertenecen a mundos operativos "
        f"distintos, con una razón de "
        f"{mas_caro['min_por_entrega'] / mas_barato['min_por_entrega']:.1f} a 1. "
        f"Tratar a toda la flota con un solo estándar de productividad no tiene sentido: "
        f"el primer entregable para operaciones es **una meta de tiempo por entrega "
        f"distinta para cada tipo de ruta**.\n\n"
        f"La caja de la derecha parece decir que el ruteo asistido es mucho más rápido. "
        f"Esa lectura es una trampa, y la Unidad 4 muestra por qué."
    )


# ===========================================================================
#  UNIDAD 3 — Preparacion y limpieza
# ===========================================================================
with u3:
    st.header("Preparación y limpieza del conjunto de datos")

    st.subheader("Bitácora de transformaciones")
    for i, paso in enumerate(res.bitacora.pasos, start=1):
        st.markdown(f"**{i}.** {paso}")

    st.markdown(
        "**Por qué este orden y no otro.** El recorte del combustible va primero porque la "
        "imputación usa una mediana como relleno: si se imputara antes de recortar, esa "
        "mediana vendría calculada sobre datos todavía contaminados."
    )

    st.divider()
    st.subheader("Técnica 1 · Winsorización (capping) del consumo de combustible")
    st.markdown(
        "Los valores fuera de los bigotes de Tukey no se eliminan —perder la jornada "
        "completa descartaría también sus kilómetros y sus paquetes, que son correctos— "
        "sino que se **recortan al límite**. Se conserva la fila y se acota el daño."
    )
    mostrar(g.antes_despues(res.crudo, datos))

    st.markdown(
        "**Qué se ve.** En el panel izquierdo los nueve despachos mal atribuidos jalan la "
        "recta y hunden el ajuste. En el derecho la nube recupera su forma lineal. Pero "
        "fíjese en la **fila horizontal de puntos** del panel derecho: son esas mismas nueve "
        "jornadas, ahora todas apiladas en el valor del límite. El recorte quitó lo peor, "
        "no las volvió correctas. Esa distorsión residual se cuantifica en la Unidad 4."
    )

    st.divider()
    st.subheader("Técnica 2 · Imputación por mediana del tiempo de jornada")
    st.markdown(
        f"**{res.bitacora.minutos_faltantes} jornadas** llegaron sin tiempo registrado "
        f"porque la terminal nunca cerró el registro. Descartarlas sesgaría el análisis, así "
        f"que se rellenan con una mediana —robusta a los valores extremos, a diferencia de "
        f"la media—.\n\n"
        f"**La decisión fina:** ¿la mediana de qué conjunto? La mediana global trata por "
        f"igual a una ruta urbana y a una rural, que duran cosas muy distintas. Como el "
        f"agrupamiento de la Unidad 5 solo usa paquetes y kilómetros —variables que **no "
        f"tienen faltantes**— los segmentos ya están disponibles cuando toca imputar, y se "
        f"puede usar la mediana del propio segmento.\n\n"
        f"Como este conjunto es simulado y se conservó el tiempo original de esas jornadas, "
        f"la elección no se argumenta: **se mide**."
    )
    st.dataframe(res.tabla_imputacion, use_container_width=True, hide_index=True)

    if len(res.tabla_imputacion) == 2:
        eam_g = float(res.tabla_imputacion.iloc[0]["Error absoluto medio (min)"])
        eam_s = float(res.tabla_imputacion.iloc[1]["Error absoluto medio (min)"])
        st.success(
            f"Imputar con la mediana del segmento baja el error absoluto medio de "
            f"**{eam_g:.1f} a {eam_s:.1f} minutos** por jornada imputada, una reducción del "
            f"**{100 * (eam_g - eam_s) / eam_g:.0f}%**. Esa es la estrategia adoptada. "
            f"En un caso real el valor verdadero no existe y esta comparación no se puede "
            f"hacer; por eso se documenta aquí como justificación del método."
        )

    st.divider()
    st.subheader("Técnica 3 · Estandarización z-score")
    st.latex(r"z = \frac{x - \mu}{\sigma}")
    st.markdown(
        "K-Means agrupa por **distancia euclidiana**, y esa distancia suma los cuadrados de "
        "las diferencias en todos los ejes. El eje con números más grandes domina la suma, "
        "así que sin estandarizar el resultado dependería de la unidad en que venga cada "
        "variable: los mismos kilómetros expresados en metros darían otra partición. La "
        "estandarización lleva ambas variables a media 0 y desviación 1, y vuelve el "
        "agrupamiento **invariante a la unidad de medida**."
    )
    X_demo, _ = an.estandarizar(datos, an.VARIABLES_AGRUPAMIENTO)
    demo = pd.DataFrame(X_demo, columns=[c + "_z" for c in an.VARIABLES_AGRUPAMIENTO])
    d1, d2 = st.columns([2, 3])
    with d1:
        st.dataframe(
            pd.DataFrame({
                "Variable": [c + "_z" for c in an.VARIABLES_AGRUPAMIENTO],
                "Media": demo.mean().round(10).to_numpy(),
                "Desv. estándar": demo.std(ddof=0).round(10).to_numpy(),
            }), use_container_width=True, hide_index=True)
    with d2:
        st.dataframe(demo.head(5).round(4), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Cómo cambia el resultado al limpiar")
    st.dataframe(res.tabla_limpieza, use_container_width=True, hide_index=True)

    fila_r = res.tabla_limpieza[res.tabla_limpieza["Indicador"].str.contains("Pearson")]
    if not fila_r.empty:
        r_antes = float(fila_r.iloc[0]["Datos crudos"])
        r_despues = float(fila_r.iloc[0]["Datos limpios"])
        st.success(
            f"**El efecto no es cosmético.** Nueve filas de 360 —el **2.5% del conjunto**— "
            f"bastaban para mover la correlación entre kilómetros y combustible de "
            f"**{r_antes:.3f} a {r_despues:.3f}**, y el R² de la regresión de "
            f"{float(res.tabla_limpieza[res.tabla_limpieza['Indicador'].str.contains('R²')].iloc[0]['Datos crudos']):.3f} "
            f"a {float(res.tabla_limpieza[res.tabla_limpieza['Indicador'].str.contains('R²')].iloc[0]['Datos limpios']):.3f}. "
            f"Sin la limpieza, un analista habría concluido que el consumo de combustible "
            f"apenas depende de la distancia recorrida, que es falso."
        )


# ===========================================================================
#  UNIDAD 4 — Analisis inferencial
# ===========================================================================
with u4:
    st.header("Análisis inferencial")

    st.subheader("Prueba t de Student: ¿el ruteo asistido reduce el tiempo por entrega?")
    st.markdown(
        "**Hipótesis.** Sea $\\mu_M$ el tiempo medio por entrega con ruteo manual y "
        "$\\mu_A$ el del ruteo asistido:"
    )
    st.latex(r"H_0:\ \mu_M - \mu_A = 0 \qquad\text{frente a}\qquad H_1:\ \mu_M - \mu_A \neq 0")
    st.markdown(
        f"Nivel de significancia $\\alpha = {an.ALPHA}$. Se usa la **corrección de Welch**, "
        f"que no supone varianzas iguales entre los dos grupos: es la opción segura cuando "
        f"difieren en tamaño y dispersión, como aquí."
    )

    t = res.t_global
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Media · {an.ETIQUETA_MANUAL}", f"{t.media_a:.3f} min", help=f"n = {t.n_a}")
    m2.metric(f"Media · {an.ETIQUETA_ASISTIDO}", f"{t.media_b:.3f} min", help=f"n = {t.n_b}")
    m3.metric("Diferencia", f"{t.diferencia:.3f} min")
    m4.metric("Valor p", f"{t.p_valor:.2e}",
              delta="Se rechaza H₀" if t.rechaza else "No se rechaza H₀",
              delta_color="off")

    st.markdown(
        f"**Resultado de la comparación global:** $t = {t.t:.3f}$ con "
        f"${t.gl:.1f}$ grados de libertad, $p = {t.p_valor:.2e}$. El intervalo de confianza "
        f"al 95% de la diferencia es **[{t.ic_inf:.3f}, {t.ic_sup:.3f}] minutos por "
        f"entrega**, y como no contiene al cero, se rechaza $H_0$. La *d* de Cohen vale "
        f"{t.d_cohen:.3f}, un tamaño de efecto mediano.\n\n"
        f"Leído sin más, esto diría que el ruteo asistido ahorra más de cuatro minutos en "
        f"cada entrega y que debería desplegarse de inmediato a toda la operación. "
        f"**Esa conclusión sería un error**, y el agrupamiento de la Unidad 5 permite "
        f"demostrarlo."
    )

    st.divider()
    st.subheader("El problema: el tratamiento no se repartió al azar")
    cc1, cc2 = st.columns([2, 3])
    with cc1:
        mostrar(g.composicion_sistema(datos))
    with cc2:
        st.markdown(
            "El sistema asistido **no se asignó al azar**: se desplegó primero en las zonas "
            "urbanas, que son precisamente las rutas con el menor tiempo por entrega de toda "
            "la operación por razones que nada tienen que ver con el software —muchas "
            "entregas concentradas en pocas cuadras—.\n\n"
            "El resultado es que el grupo *Asistido* está lleno de rutas que ya eran rápidas "
            "antes de instalar nada, y el grupo *Manual* cargado de rutas rurales que son "
            "lentas por su geografía. La comparación global no está midiendo el software: "
            "está midiendo **la composición de cada grupo**.\n\n"
            "Esto es una **variable de confusión** de manual, y es la razón por la que "
            "correlación no implica causalidad. La forma de controlarla con los datos "
            "disponibles es **comparar solo dentro de cada segmento**, donde las rutas sí "
            "son comparables entre sí."
        )

    st.divider()
    st.subheader("La comparación correcta: estratificada por segmento")
    mostrar(g.efecto_con_intervalos(res.t_global, res.t_por_segmento))

    tabla_t = pd.DataFrame([{
        "Ámbito": r.etiqueta,
        f"n {an.ETIQUETA_MANUAL}": r.n_a,
        f"n {an.ETIQUETA_ASISTIDO}": r.n_b,
        "Diferencia (min)": round(r.diferencia, 3),
        "IC 95% inferior": round(r.ic_inf, 3),
        "IC 95% superior": round(r.ic_sup, 3),
        "Valor p": f"{r.p_valor:.3e}",
        "¿Significativa?": "Sí" if r.rechaza else "No",
    } for r in [res.t_global] + res.t_por_segmento])
    st.dataframe(tabla_t, use_container_width=True, hide_index=True)

    no_sig = [r for r in res.t_por_segmento if not r.rechaza]
    if demostrables:
        st.success(
            f"**El beneficio existe, pero es mucho menor que el que aparentaba.** Dentro de "
            f"los segmentos donde la muestra alcanza para concluir, el ahorro real ronda los "
            f"**{np.mean([r.diferencia for r in demostrables]):.2f} minutos por entrega**, "
            f"frente a los **{t.diferencia:.2f} minutos** de la comparación global: la cifra "
            f"ingenua **exagera el efecto unas "
            f"{t.diferencia / np.mean([r.diferencia for r in demostrables]):.0f} veces**."
        )
    for r in no_sig:
        st.warning(
            f"**{r.etiqueta}: no concluyente.** La diferencia estimada es "
            f"{r.diferencia:.2f} min/entrega, pero el intervalo de confianza va de "
            f"{r.ic_inf:.2f} a {r.ic_sup:.2f} — **contiene al cero**, de modo que los datos "
            f"son compatibles tanto con un ahorro como con una pérdida. La causa es el "
            f"tamaño de muestra: solo {r.n_b} de las {r.n_a + r.n_b} jornadas de este "
            f"segmento usaron ruteo asistido, porque ahí el despliegue apenas comienza. "
            f"**No se puede afirmar que el sistema funcione en este segmento, pero tampoco "
            f"que no funcione.**"
        )

    st.divider()
    st.subheader("Regresión lineal simple y coeficiente de correlación de Pearson")
    reg = res.regresion
    st.markdown(
        "Segunda pregunta inferencial, de planeación de costos: **¿cuánto combustible "
        "predice la distancia recorrida?** Es la relación que permite presupuestar el gasto "
        "de una ruta antes de operarla."
    )

    r1, r2 = st.columns([3, 2])
    with r1:
        mostrar(g.dispersion_ols(datos, "km_recorridos", "combustible_l",
                                 "Kilómetros recorridos", "Combustible (L)"))
    with r2:
        st.metric("r de Pearson", f"{reg.r_pearson:.4f}",
                  help=f"Valor p = {reg.p_pearson:.2e}")
        st.metric("Coeficiente de determinación R²", f"{reg.r2:.4f}")
        st.metric("Pendiente", f"{reg.pendiente:.5f} L/km",
                  help=f"IC 95%: [{reg.ic_pendiente[0]:.5f}, {reg.ic_pendiente[1]:.5f}]")
        st.metric("Error típico (RMSE)", f"{reg.rmse:.3f} L")
        st.latex(rf"\hat{{y}} = {reg.intercepto:.4f} + {reg.pendiente:.5f}\,x")

    st.markdown(
        f"**Interpretación.** La correlación de Pearson es "
        f"**r = {reg.r_pearson:.4f}** (p = {reg.p_pearson:.1e}): una asociación positiva "
        f"fuerte y estadísticamente significativa. El R² indica que la distancia explica el "
        f"**{100 * reg.r2:.1f}%** de la variación del consumo.\n\n"
        f"La pendiente dice que **cada kilómetro adicional cuesta "
        f"{reg.pendiente:.4f} litros**, con un intervalo de confianza al 95% de "
        f"[{reg.ic_pendiente[0]:.4f}, {reg.ic_pendiente[1]:.4f}] L/km. El intercepto de "
        f"{reg.intercepto:.2f} L no es ruido: recoge el consumo que no depende de la "
        f"distancia —el arranque y paro en cada parada de entrega—, que es justamente lo "
        f"que encarece las rutas urbanas."
    )

    with st.expander("Verificación de supuestos del modelo y limitaciones", expanded=True):
        s1, s2, s3 = st.columns(3)
        s1.metric("Shapiro-Wilk (residuos)", f"p = {reg.p_shapiro_residuos:.4f}",
                  delta="Normalidad rechazada" if reg.p_shapiro_residuos < an.ALPHA
                  else "Compatible con normalidad", delta_color="off")
        s2.metric("Durbin-Watson", f"{reg.durbin_watson:.3f}",
                  delta="Sin autocorrelación" if 1.5 < reg.durbin_watson < 2.5
                  else "Revisar autocorrelación", delta_color="off")
        s3.metric("Breusch-Pagan", f"p = {reg.p_breusch_pagan:.4f}",
                  delta="Varianza constante" if reg.p_breusch_pagan >= an.ALPHA
                  else "Heterocedasticidad", delta_color="off")

        mostrar(g.residuos(reg))

        st.markdown(
            f"**Qué dicen los diagnósticos.**\n\n"
            f"- **Durbin-Watson = {reg.durbin_watson:.3f}**, muy cerca de 2: no hay "
            f"autocorrelación entre los residuos, como corresponde a observaciones "
            f"independientes.\n"
            f"- **Breusch-Pagan p = {reg.p_breusch_pagan:.4f}**: no hay evidencia suficiente "
            f"de heterocedasticidad al 5%.\n"
            f"- **Shapiro-Wilk p = {reg.p_shapiro_residuos:.4f}**: la normalidad de los "
            f"residuos **se rechaza**, y el histograma muestra por qué —la curva observada no "
            f"coincide con la normal teórica—. La causa es conocida y no es un error de "
            f"cálculo: el modelo usa solo la distancia, pero el consumo también depende del "
            f"**número de paradas**, que no está en el modelo. Es una **variable omitida**, y "
            f"su huella queda en los residuos."
        )

        if res.regresion_sensibilidad is not None:
            rs = res.regresion_sensibilidad
            st.markdown(
                f"**Análisis de sensibilidad al recorte.** Las {reg.n - rs.n} jornadas "
                f"winsorizadas en la Unidad 3 quedaron fijadas en el valor del límite, que "
                f"no es su consumo verdadero. Repitiendo el mismo ajuste sin ellas, la "
                f"correlación sube de **{reg.r_pearson:.4f} a {rs.r_pearson:.4f}** y el R² de "
                f"**{reg.r2:.4f} a {rs.r2:.4f}**.\n\n"
                f"Esa brecha es la **distorsión que el capping deja**: la winsorización "
                f"rescató la fila y evitó perder sus kilómetros y paquetes, pero para esas "
                f"nueve jornadas el dato de combustible sigue siendo inventado. Para un "
                f"presupuesto de combustible conviene usar el modelo sin ellas; para "
                f"cualquier análisis que necesite la jornada completa, el conjunto "
                f"winsorizado es el correcto."
            )

        st.error(
            "**Correlación no implica causalidad.** Dos advertencias sobre lo que este "
            "análisis *no* demuestra:\n\n"
            "1. La asociación entre kilómetros y combustible es fuerte, pero el modelo no "
            "prueba que la distancia sea la única causa del gasto: el número de paradas "
            "también influye y está omitido.\n"
            "2. Más importante: la diferencia de tiempo entre ruteo manual y asistido "
            "proviene de datos **observacionales**, no de un experimento. Las rutas no se "
            "asignaron al azar a cada sistema. Estratificar por segmento controla la "
            "confusión que se pudo medir, pero **no descarta otras** —por ejemplo, que los "
            "repartidores con más experiencia hayan recibido primero el sistema nuevo—. "
            "Para una afirmación causal haría falta asignar el sistema al azar entre rutas "
            "comparables."
        )


# ===========================================================================
#  UNIDAD 5 — K-Means
# ===========================================================================
with u5:
    st.header("Técnica de exploración: agrupamiento K-Means")

    st.markdown(
        "Nadie etiquetó nunca las rutas, así que la clasificación hay que **descubrirla**. "
        "K-Means parte las jornadas en *k* grupos minimizando la distancia de cada una al "
        "centro de su grupo. El problema es que *k* hay que decidirlo de antemano."
    )

    st.subheader("Selección de k mediante coeficiente de silueta")
    st.markdown(
        "Para cada jornada *i* se comparan dos cantidades: **a(i)**, su distancia promedio a "
        "las demás jornadas de su propio grupo (cohesión), y **b(i)**, su distancia promedio "
        "a las del grupo vecino más cercano (separación)."
    )
    st.latex(r"s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, 1]")
    st.markdown(
        "Cercano a **+1** la jornada está bien clasificada y lejos de los vecinos; cercano a "
        "**0** cae en la frontera; **negativo** sugiere que quedó en el grupo equivocado. El "
        "puntaje del modelo es el promedio sobre las 360 jornadas, y se elige el *k* que lo "
        "maximiza."
    )

    cs1, cs2 = st.columns([3, 2])
    with cs1:
        mostrar(g.curva_silueta(res.rango_k, res.puntajes_silueta, res.k_optimo))
    with cs2:
        st.dataframe(
            pd.DataFrame({"k": res.rango_k,
                          "Silueta promedio": np.round(res.puntajes_silueta, 4)}),
            use_container_width=True, hide_index=True)
        st.metric("k seleccionado", f"{res.k_optimo}",
                  delta=f"silueta {res.silueta:.4f}", delta_color="off")

    st.markdown(
        f"**Por qué k = {res.k_optimo}.** La curva sube de k = 2 a k = {res.k_optimo}, "
        f"alcanza ahí su máximo y después cae de forma sostenida. Esa caída tiene una "
        f"lectura concreta: con k = {res.k_optimo + 1} o más, el algoritmo se ve obligado a "
        f"**partir en dos un grupo que es uno solo**, lo que acerca cada jornada a la "
        f"frontera de su nuevo vecino y hunde el puntaje. Con k = 2, en cambio, fusiona dos "
        f"regímenes distintos y aun así obtiene un puntaje decente "
        f"({res.puntajes_silueta[0]:.3f}), lo que recuerda que **un valor aceptable no "
        f"garantiza que el número de grupos sea el correcto**: lo que decide es la "
        f"comparación entre candidatos."
    )

    with st.expander("Probar otro valor de k y ver cómo cambia la segmentación"):
        k_manual = st.slider("Número de clústeres", min_value=2, max_value=6,
                             value=int(res.k_optimo))
        datos_k, centroides_k, sil_k = silueta_para(k_manual, factor_tukey)
        e1, e2 = st.columns([3, 2])
        with e1:
            mostrar(g.segmentos_y_centroides(datos_k, centroides_k, an.VARIABLES_AGRUPAMIENTO))
        with e2:
            st.metric("Silueta con este k", f"{sil_k:.4f}",
                      delta=f"{sil_k - res.silueta:+.4f} frente al óptimo")
            st.dataframe(
                datos_k["segmento"].value_counts().rename_axis("Segmento")
                .reset_index(name="Jornadas"),
                use_container_width=True, hide_index=True)
            if k_manual != res.k_optimo:
                st.caption(
                    "Con un k distinto del óptimo los grupos dejan de corresponder a "
                    "regímenes operativos reales; los nombres de negocio solo aplican "
                    f"en k = {res.k_optimo}."
                )

    st.divider()
    st.subheader("Segmentación final y perfilamiento de negocio")

    p1, p2 = st.columns([3, 2])
    with p1:
        mostrar(g.segmentos_y_centroides(datos, res.centroides, an.VARIABLES_AGRUPAMIENTO))
    with p2:
        mostrar(g.barras_segmento(res.perfil, "densidad_paq_km",
                                  "Densidad de entrega (paquetes por km)"))

    st.markdown(
        "**Cómo se nombran los segmentos.** Las etiquetas que devuelve K-Means (`0`, `1`, "
        "`2`) son arbitrarias: el grupo que hoy es el `0` puede salir como el `2` si cambia "
        "la semilla o la versión de la biblioteca. Por eso los nombres de negocio no se "
        "asignan a mano por número de clúster, sino que se **derivan de los datos**: los "
        "grupos se ordenan por su densidad de entrega y el nombre se asigna según esa "
        "posición."
    )

    st.dataframe(
        res.perfil[["segmento", "jornadas", "paquetes_prom", "km_prom", "minutos_prom",
                    "densidad_paq_km", "min_por_entrega", "litros_por_entrega",
                    "pct_asistido"]],
        use_container_width=True, hide_index=True,
    )

    st.caption(
        f"Auditoría posterior al modelado: el índice de Rand ajustado contra los perfiles "
        f"que generaron los datos vale **{res.ari_auditoria:.4f}** (1.0 sería recuperación "
        f"perfecta). Esa columna nunca entró al escalamiento, ni a la selección de k, ni al "
        f"entrenamiento."
    )

    st.divider()
    st.subheader("Una acción distinta para cada segmento")

    for _, fila in res.perfil.iterrows():
        seg = fila["segmento"]
        color = {"Urbano denso": "🔵", "Suburbano mixto": "🟠", "Rural disperso": "🟣"}.get(seg, "⚪")
        with st.container(border=True):
            enc, cuerpo = st.columns([1, 3])
            with enc:
                st.markdown(f"### {color} {seg}")
                st.metric("Densidad de entrega", f"{fila['densidad_paq_km']:.2f} paq/km")
                st.metric("Tiempo por entrega", f"{fila['min_por_entrega']:.2f} min")
                st.metric("Combustible por entrega", f"{fila['litros_por_entrega']:.3f} L")
            with cuerpo:
                st.markdown(f"**Acción recomendada: {fila['politica']}**")
                if seg == "Urbano denso":
                    st.markdown(
                        f"Es el régimen de mayor densidad de toda la operación: "
                        f"{fila['paquetes_prom']:.0f} paquetes en apenas "
                        f"{fila['km_prom']:.0f} km. El vehículo pasa más tiempo detenido que "
                        f"en movimiento, y la camioneta de carga resulta contraproducente: "
                        f"estorba en calles estrechas, paga estacionamiento y el repartidor "
                        f"pierde minutos maniobrando en cada parada.\n\n"
                        f"La distancia diaria cabe de sobra en la autonomía de una "
                        f"bici-carga eléctrica, y el micro-hub elimina el viaje de ida y "
                        f"vuelta al centro de distribución. **Es también el segmento donde "
                        f"el ruteo asistido ya demostró su beneficio**, así que aquí la "
                        f"inversión en software está justificada por los datos."
                    )
                elif seg == "Suburbano mixto":
                    st.markdown(
                        f"Es el régimen para el que la flota actual fue diseñada, y los "
                        f"números lo confirman: ni la densidad justifica un micro-hub ni la "
                        f"dispersión obliga a consolidar. "
                        f"{fila['paquetes_prom']:.0f} paquetes en {fila['km_prom']:.0f} km "
                        f"es precisamente el punto de equilibrio de una van estándar.\n\n"
                        f"**Aquí la ganancia no está en cambiar el vehículo sino en el "
                        f"ruteo**, y es el segundo segmento donde el sistema asistido mostró "
                        f"un efecto significativo. La recomendación es no tocar la flota y "
                        f"concentrar el esfuerzo en la secuencia de paradas."
                    )
                else:
                    st.markdown(
                        f"Es el segmento **más caro por paquete** por un margen amplio: "
                        f"{fila['min_por_entrega']:.1f} minutos y "
                        f"{fila['litros_por_entrega']:.3f} litros por entrega. Cada entrega "
                        f"carga con kilómetros de traslado que no se reparten entre nadie "
                        f"más.\n\n"
                        f"Es el único segmento donde la respuesta correcta **no es cambiar "
                        f"el vehículo sino el modelo de entrega**: consolidar la demanda en "
                        f"puntos de retiro y reducir la frecuencia de visita acerca la "
                        f"mercancía a un punto común en lugar de recorrer la dispersión casa "
                        f"por casa.\n\n"
                        f"Con solo {fila['pct_asistido']:.0f}% de cobertura del ruteo "
                        f"asistido, **aquí no hay evidencia suficiente** sobre el software: "
                        f"antes de decidir, hay que extender el piloto."
                    )


# ===========================================================================
#  UNIDAD 6 — Conclusion y recomendacion
# ===========================================================================
with u6:
    st.header("Conclusión y recomendación")

    st.subheader("La historia que cuentan los datos")
    st.markdown(
        f"El proyecto empezó con una nube de **{len(datos)} jornadas sin etiquetar** y dos "
        f"preguntas de operación. Terminó con tres decisiones distintas y una advertencia "
        f"que vale más que las tres.\n\n"
        f"**Primero, la operación no es una sino tres.** El coeficiente de silueta "
        f"seleccionó **k = {res.k_optimo}** con un puntaje de {res.silueta:.3f}. Los tres "
        f"regímenes difieren en su densidad de entrega por un factor de "
        f"**{res.perfil.iloc[0]['densidad_paq_km'] / res.perfil.iloc[-1]['densidad_paq_km']:.0f} "
        f"a 1** — una diferencia invisible si solo se miran los promedios de cada variable "
        f"por separado. Esa es la base para dejar de tratar a toda la flota con un solo "
        f"estándar.\n\n"
        f"**Segundo, la limpieza no fue un trámite.** Nueve filas de {len(datos)} —el 2.5% "
        f"del conjunto— bastaban para que la correlación entre distancia y combustible "
        f"pareciera débil cuando es fuerte. Un analista que hubiera saltado ese paso habría "
        f"presupuestado mal el combustible de toda la operación.\n\n"
        f"**Tercero, y es el hallazgo principal: la cifra que parecía la mejor noticia del "
        f"proyecto era un espejismo.** La comparación global decía que el ruteo asistido "
        f"ahorra **{res.t_global.diferencia:.2f} minutos por entrega**. Al comparar dentro "
        f"de cada segmento —donde las rutas sí son comparables— el ahorro real resulta ser "
        f"de alrededor de "
        f"{np.mean([r.diferencia for r in demostrables]) if demostrables else float('nan'):.2f} "
        f"minutos. La diferencia no estaba en el software: estaba en que el software se "
        f"instaló primero donde las rutas ya eran rápidas."
    )

    st.divider()
    st.subheader("Recomendación a la gerencia de operaciones")

    with st.container(border=True):
        st.markdown(
            f"**1. Diferenciar la flota en tres esquemas, no en uno.** Cada segmento recibe "
            f"la política detallada en la Unidad 5. El criterio de asignación es la densidad "
            f"de entrega, no la zona geográfica nominal: una colonia puede contener rutas de "
            f"dos regímenes distintos.\n\n"
            f"**2. Priorizar el presupuesto por costo por entrega, no por tamaño.** "
            f"*{res.perfil.iloc[-1]['segmento']}* concentra el gasto por paquete más alto "
            f"({res.perfil.iloc[-1]['litros_por_entrega']:.3f} L y "
            f"{res.perfil.iloc[-1]['min_por_entrega']:.1f} min por entrega) con solo "
            f"{res.perfil.iloc[-1]['jornadas']} jornadas. Ahí cada peso invertido rinde más "
            f"que repartiendo el presupuesto de forma pareja.\n\n"
            f"**3. No escalar el ruteo asistido con base en la cifra global.** El beneficio "
            f"está demostrado en {enumerar([r.etiqueta for r in demostrables])}, "
            f"y es real pero modesto. Presupuestar con los "
            f"{res.t_global.diferencia:.2f} minutos de la comparación global llevaría a "
            f"prometer un ahorro que la operación no va a entregar.\n\n"
            f"**4. Extender el piloto antes de decidir en el segmento rural.** Con "
            f"{res.perfil.iloc[-1]['pct_asistido']:.0f}% de cobertura, el intervalo de "
            f"confianza de ese segmento es demasiado ancho para concluir nada. La acción "
            f"concreta es llevar la cobertura a un nivel comparable al urbano durante dos "
            f"meses y repetir la prueba.\n\n"
            f"**5. Si se quiere una respuesta causal, hace falta un experimento.** La "
            f"recomendación más honesta del estudio: asignar el sistema **al azar** entre "
            f"rutas del mismo segmento durante un periodo acotado. Es la única forma de "
            f"separar el efecto del software del efecto de dónde se instaló."
        )

    st.divider()
    st.subheader("Hasta dónde llega este estudio")
    st.markdown(
        "- **El conjunto es simulado**, construido para esta situación con una semilla fija. "
        "Los métodos y el código funcionan igual sobre telemetría real, pero las cifras "
        "concretas describen este conjunto, no una operación existente.\n"
        "- **K-Means supone grupos aproximadamente esféricos y de tamaño comparable.** Se "
        "cumple aquí por construcción; en datos reales conviene contrastar el resultado con "
        "un método que no haga ese supuesto, como DBSCAN o agrupamiento jerárquico.\n"
        "- **Faltan variables que un planeador de rutas consideraría**: ventanas horarias "
        "comprometidas, peso y volumen de la carga, estacionalidad, y la separación entre "
        "tiempo de conducción y tiempo detenido.\n"
        "- **Nueve jornadas conservan un valor de combustible winsorizado**, que no es su "
        "consumo verdadero. El análisis de sensibilidad de la Unidad 4 cuantifica esa "
        "distorsión.\n"
        "- **Ninguna conclusión de este tablero debe usarse para evaluar a un repartidor "
        "individual.** El diseño del estudio no lo permite y el protocolo ético lo excluye "
        "de forma expresa."
    )

    st.divider()
    st.subheader("Conjunto de datos segmentado")
    columnas_entrega = ["jornada_id", "semana", "paquetes_entregados", "km_recorridos",
                        "minutos_jornada", "combustible_l", "sistema_ruteo",
                        "densidad_entrega", "min_por_entrega", "litros_por_entrega",
                        "segmento", "politica"]
    entregable = datos[columnas_entrega]
    st.dataframe(entregable.head(20), use_container_width=True, hide_index=True)
    st.download_button(
        "Descargar el conjunto completo (CSV)",
        data=entregable.to_csv(index=False).encode("utf-8"),
        file_name="rutas_segmentadas_23680452.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Proyecto final · Análisis y Exploración de Datos (INC-2505) · Unidades 1 a 6  \n"
    "Torres Hernández Dorian Idari — No. de control 23680452 · "
    "Docente: Arístides Caballero Alfaro · Instituto Tecnológico de Cuautla, TecNM"
)
