# Segmentación de rutas de última milla y evaluación del ruteo asistido

**Proyecto final integrador — Unidades 1 a 6**
Análisis y Exploración de Datos (INC-2505)
Instituto Tecnológico de Cuautla · TecNM

**Alumno:** Torres Hernández Dorian Idari — No. de control **23680452**
**Docente:** Arístides Caballero Alfaro

---

## La pregunta de decisión

Un centro de distribución metropolitano opera con una flota homogénea y está desplegando
un sistema de ruteo asistido que empezó por las zonas urbanas. La gerencia necesita saber
dos cosas:

1. **¿Cuántos tipos de ruta existen realmente en la operación?** Nadie etiquetó nunca las
   rutas: esa clasificación hay que descubrirla en los datos.
2. **¿El ruteo asistido reduce el tiempo por entrega lo suficiente para justificar
   extenderlo a toda la operación?**

## El hallazgo principal

| Indicador | Valor |
|---|---|
| Jornadas analizadas | 360 |
| Segmentos detectados (silueta) | k = 3 (0.713) |
| Ahorro **aparente** del ruteo asistido | 4.31 min por entrega |
| Ahorro **demostrable** dentro de cada segmento | ≈ 0.34 min por entrega |
| Factor de sobreestimación de la cifra global | **12.5×** |

El sistema asistido no se asignó al azar: se instaló primero en las rutas urbanas, que ya
eran las más rápidas de la operación por su geografía. La comparación global no estaba
midiendo el software sino la composición de cada grupo. Al estratificar por los segmentos
que encontró K-Means, el beneficio real resulta ser una fracción del aparente — y en el
segmento rural la muestra todavía no alcanza para concluir nada.

## Cómo cubre la rúbrica

| # | Unidad | Qué hay en el tablero |
|---|---|---|
| 1 | Situación y datos | Situación propia, diccionario de datos con tipos y origen, protocolo ético de 5 puntos y justificación de por qué el dataset responde la pregunta |
| 2 | Descriptiva y exploratoria | Media, mediana, desviación estándar y rango; histograma y diagrama de caja; regla de Tukey con factor ajustable; comparación de distribuciones entre subgrupos |
| 3 | Preparación y limpieza | Winsorización por Tukey, imputación por mediana (global contra estratificada, **medida** contra el valor real) y estandarización z-score, con tabla de antes y después |
| 4 | Análisis inferencial | Prueba t de Welch con IC al 95%, estratificada; regresión lineal simple con r de Pearson, verificación de supuestos y análisis de sensibilidad |
| 5 | K-Means | Selección de k por coeficiente de silueta, perfilamiento de negocio en SQL y una acción distinta para cada segmento |
| 6 | Dashboard | Publicado en línea, con elementos interactivos, narrativa de datos y recomendación sustentada |

## Estructura

```
.
├── app.py                 # Tablero de Streamlit: una pestaña por unidad
├── analisis.py            # Motor analítico U1–U5, desacoplado de la interfaz
├── graficas.py            # Las gráficas del tablero
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml        # Tema visual
```

El motor analítico corre y se valida sin levantar la interfaz:

```bash
python analisis.py
```

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

La app queda en **http://localhost:8501**

## Desplegar en Streamlit Community Cloud

1. Subir este repositorio a GitHub como **público**.
2. Entrar a <https://share.streamlit.io> e iniciar sesión con GitHub.
3. **Create app** → repositorio, rama `main`, archivo principal `app.py`.
4. Personalizar la URL y pulsar **Deploy**.

El primer despliegue tarda unos minutos porque instala SciPy, statsmodels y scikit-learn.
Cada `push` a `main` redespliega automáticamente.

## Nota de reproducibilidad

El conjunto se genera con `numpy.random.default_rng(42)`, cuyo flujo de bits es estable
entre versiones. Se eligió por encima de `setseed()` de DuckDB —que se usó en las prácticas
anteriores del curso— porque el generador pseudoaleatorio de DuckDB cambió de comportamiento
entre versiones mayores, y un entregable publicado no puede depender de qué versión instale
el servidor. DuckDB se conserva como motor analítico: el perfilamiento de segmentos de la
Unidad 5 se resuelve en SQL.

## Aviso sobre el uso de los datos

Este análisis describe jornadas de trabajo de personas. El conjunto está seudonimizado, no
contiene trazas de ubicación y se entrega agregado por segmento. **Ninguna conclusión de
este tablero debe usarse para evaluar, calificar o sancionar a un repartidor individual**:
el diseño del estudio no lo permite y el protocolo ético documentado en la Unidad 1 lo
excluye de forma expresa.
