"""
===============================================================================
 PROYECTO FINAL INTEGRADOR - INC-2505
 Capa de visualizacion del tablero.
===============================================================================
 Alumno: Torres Hernandez Dorian Idari  -  No. de control: 23680452

 Criterios de diseno aplicados en todas las graficas:
   - Tres colores categoricos en orden fijo, nunca ciclados. Verificados para
     daltonismo: el par mas cercano queda en dE = 17.3 bajo deuteranopia y
     19.9 bajo protanopia, contra un piso recomendado de 8.
   - Un solo eje por grafica: nunca dos escalas verticales en el mismo panel.
   - Cromo recesivo: rejilla tenue, sin marcos, ejes en tinta apagada.
   - Separador de 2 px entre marcas que se tocan o se enciman.
   - Leyenda presente y etiquetas directas selectivas: la identidad nunca
     depende solo del color.
===============================================================================
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from analisis import ETIQUETA_ASISTIDO, ETIQUETA_MANUAL, NOMBRES_SEGMENTO

# --- Paleta ----------------------------------------------------------------
AZUL, NARANJA, VINO = "#2a78d6", "#eb6834", "#a3326b"
SUPERFICIE, TINTA, TINTA_2 = "#fcfcfb", "#0b0b0b", "#52514e"
MUTADO, REJILLA, EJE, NEUTRO = "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
VERDE_OK, ROJO_AL = "#2f7d58", "#c0392b"

COLOR_SEGMENTO = dict(zip(NOMBRES_SEGMENTO, [AZUL, NARANJA, VINO]))
COLOR_SISTEMA = {ETIQUETA_MANUAL: MUTADO, ETIQUETA_ASISTIDO: AZUL}


def _estilo(ax, titulo: str = "", xl: str = "", yl: str = "") -> None:
    ax.set_facecolor(SUPERFICIE)
    ax.figure.set_facecolor(SUPERFICIE)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
        ax.spines[lado].set_linewidth(1.0)
    ax.grid(True, color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTADO, labelsize=9, length=0)
    if titulo:
        ax.set_title(titulo, color=TINTA, fontsize=12, fontweight="bold", pad=10, loc="left")
    ax.set_xlabel(xl, color=TINTA_2, fontsize=10)
    ax.set_ylabel(yl, color=TINTA_2, fontsize=10)


def _leyenda(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(TINTA_2)
    return leg


def _figura(ancho=7.2, alto=4.4):
    fig, ax = plt.subplots(figsize=(ancho, alto), dpi=120)
    fig.patch.set_facecolor(SUPERFICIE)
    return fig, ax


def _color_segmento(nombre: str) -> str:
    return COLOR_SEGMENTO.get(nombre, MUTADO)


# ===========================================================================
#  UNIDAD 2 — Histograma con los limites de Tukey
# ===========================================================================

def histograma(df: pd.DataFrame, columna: str, etiqueta: str,
               limites: tuple[float, float] | None = None):
    fig, ax = _figura()
    serie = pd.to_numeric(df[columna], errors="coerce").dropna()

    ax.hist(serie, bins=26, color=AZUL, alpha=0.32,
            edgecolor=SUPERFICIE, linewidth=1.5, zorder=2)

    media, mediana = float(serie.mean()), float(serie.median())
    ax.axvline(media, color=TINTA, linewidth=2.0, zorder=4, label=f"Media = {media:.2f}")
    ax.axvline(mediana, color=NARANJA, linewidth=2.0, linestyle="--", zorder=4,
               label=f"Mediana = {mediana:.2f}")

    if limites is not None:
        for lim, texto in zip(limites, ("Límite inferior de Tukey", "Límite superior de Tukey")):
            if np.isfinite(lim) and serie.min() <= lim <= serie.max() * 1.25:
                ax.axvline(lim, color=ROJO_AL, linewidth=1.6, linestyle=":", zorder=3,
                           label=texto)

    _estilo(ax, f"Distribución de {etiqueta}", etiqueta, "Frecuencia (jornadas)")
    _leyenda(ax, loc="upper right")
    fig.tight_layout()
    return fig


# ===========================================================================
#  UNIDAD 2 — Diagrama de caja comparativo entre subgrupos
# ===========================================================================

def caja_por_grupo(df: pd.DataFrame, columna: str, grupo: str,
                   etiqueta: str, orden: list[str] | None = None):
    fig, ax = _figura()

    categorias = orden or list(pd.unique(df[grupo].dropna()))
    categorias = [c for c in categorias if (df[grupo] == c).any()]
    datos = [pd.to_numeric(df.loc[df[grupo] == c, columna], errors="coerce").dropna().to_numpy()
             for c in categorias]
    datos = [d for d in datos if d.size > 0]
    if not datos:
        _estilo(ax, f"{etiqueta} por {grupo}", "", etiqueta)
        return fig

    cajas = ax.boxplot(
        datos, patch_artist=True, widths=0.5,
        medianprops=dict(color=TINTA, linewidth=2.0),
        whiskerprops=dict(color=EJE, linewidth=1.4),
        capprops=dict(color=EJE, linewidth=1.4),
        flierprops=dict(marker="o", markersize=4.5, markerfacecolor=MUTADO,
                        markeredgecolor=SUPERFICIE, alpha=0.8),
    )
    for caja, cat in zip(cajas["boxes"], categorias):
        col = COLOR_SEGMENTO.get(cat) or COLOR_SISTEMA.get(cat) or AZUL
        caja.set_facecolor(col)
        caja.set_alpha(0.30)
        caja.set_edgecolor(col)
        caja.set_linewidth(2.0)

    # La media de cada grupo, marcada aparte de la mediana
    for i, serie in enumerate(datos, start=1):
        ax.scatter([i], [float(np.mean(serie))], s=64, marker="D",
                   color=TINTA, edgecolor=SUPERFICIE, linewidth=1.5, zorder=5)
    ax.scatter([], [], s=64, marker="D", color=TINTA, edgecolor=SUPERFICIE,
               linewidth=1.5, label="Media del grupo")

    ax.set_xticks(range(1, len(categorias) + 1))
    ax.set_xticklabels(categorias)
    _estilo(ax, f"{etiqueta} por {grupo.replace('_', ' ')}", "", etiqueta)
    plt.setp(ax.get_xticklabels(), color=TINTA_2, fontsize=10)
    _leyenda(ax, loc="upper right")
    fig.tight_layout()
    return fig


# ===========================================================================
#  UNIDAD 3 — Antes y despues de la limpieza
# ===========================================================================

def antes_despues(df_crudo: pd.DataFrame, df_limpio: pd.DataFrame,
                  x: str = "km_recorridos", y: str = "combustible_l"):
    fig, ejes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=120, sharex=True)
    fig.patch.set_facecolor(SUPERFICIE)

    for ax, datos, titulo, color in (
        (ejes[0], df_crudo, "Antes: datos crudos", ROJO_AL),
        (ejes[1], df_limpio, "Después: datos limpios", VERDE_OK),
    ):
        base = datos[[x, y]].dropna()
        ax.scatter(base[x], base[y], s=34, color=color, alpha=0.55,
                   edgecolor=SUPERFICIE, linewidth=1.0, zorder=3)
        if len(base) >= 5:
            modelo = sm.OLS(base[y].to_numpy(),
                            sm.add_constant(base[x].to_numpy())).fit()
            malla = np.linspace(base[x].min(), base[x].max(), 120)
            ax.plot(malla, np.asarray(modelo.params)[0] + np.asarray(modelo.params)[1] * malla,
                    color=TINTA, linewidth=2.0, zorder=4)
            r, _ = stats.pearsonr(base[x], base[y])
            ax.annotate(f"r = {r:.3f}\n$R^2$ = {modelo.rsquared:.3f}",
                        xy=(0.03, 0.95), xycoords="axes fraction", va="top",
                        fontsize=10, fontweight="bold", color=TINTA, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor=SUPERFICIE,
                                  edgecolor="none", alpha=0.88))
        _estilo(ax, titulo, "Kilómetros recorridos", "Combustible (L)" if ax is ejes[0] else "")

    # Misma escala vertical en ambos paneles para que la comparacion sea honesta
    tope = max(df_crudo[y].max(), df_limpio[y].max()) * 1.05
    for ax in ejes:
        ax.set_ylim(0, tope)
    fig.tight_layout()
    return fig


# ===========================================================================
#  UNIDAD 4 — Dispersion con ajuste OLS y banda de confianza
# ===========================================================================

def dispersion_ols(df: pd.DataFrame, x: str, y: str,
                   etiqueta_x: str, etiqueta_y: str, colorear_segmento: bool = True):
    fig, ax = _figura(7.6, 4.8)
    base = df[[x, y] + (["segmento"] if "segmento" in df.columns else [])].dropna()

    if colorear_segmento and "segmento" in base.columns:
        for seg in NOMBRES_SEGMENTO:
            sub = base[base["segmento"] == seg]
            if sub.empty:
                continue
            ax.scatter(sub[x], sub[y], s=38, color=_color_segmento(seg),
                       edgecolor=SUPERFICIE, linewidth=1.2, alpha=0.88,
                       zorder=3, label=seg)
    else:
        ax.scatter(base[x], base[y], s=38, color=AZUL, edgecolor=SUPERFICIE,
                   linewidth=1.2, alpha=0.88, zorder=3)

    if len(base) >= 5:
        xv = base[x].to_numpy(dtype=float)
        yv = base[y].to_numpy(dtype=float)
        modelo = sm.OLS(yv, sm.add_constant(xv)).fit()
        malla = np.linspace(xv.min(), xv.max(), 160)
        pred = modelo.get_prediction(sm.add_constant(malla)).summary_frame(alpha=0.05)
        ax.fill_between(malla, pred["mean_ci_lower"], pred["mean_ci_upper"],
                        color=TINTA, alpha=0.10, zorder=1, label="Banda de confianza 95%")
        ax.plot(malla, pred["mean"], color=TINTA, linewidth=2.0, zorder=2,
                label="Ajuste por mínimos cuadrados")
        r, _ = stats.pearsonr(xv, yv)
        ax.annotate(f"r de Pearson = {r:.4f}\n$R^2$ = {modelo.rsquared:.4f}",
                    xy=(0.98, 0.06), xycoords="axes fraction", ha="right",
                    fontsize=10, fontweight="bold", color=TINTA)

    _estilo(ax, f"{etiqueta_y} frente a {etiqueta_x}", etiqueta_x, etiqueta_y)
    _leyenda(ax, loc="upper left")
    fig.tight_layout()
    return fig


def residuos(resultado) -> "plt.Figure":
    """Histograma de residuos del modelo contra la normal teorica."""
    fig, ax = _figura(7.2, 4.0)
    res = np.asarray(resultado.modelo.resid, dtype=float)

    ax.hist(res, bins=24, density=True, color=AZUL, alpha=0.30,
            edgecolor=SUPERFICIE, linewidth=1.5, zorder=2)
    if len(res) >= 5 and np.std(res) > 0:
        malla = np.linspace(res.min(), res.max(), 220)
        ax.plot(malla, stats.gaussian_kde(res)(malla), color=AZUL,
                linewidth=2.0, zorder=3, label="Densidad observada")
        ax.plot(malla, stats.norm.pdf(malla, 0.0, float(np.std(res, ddof=1))),
                color=TINTA, linewidth=1.8, linestyle="--", zorder=4,
                label="Normal teórica N(0, σ²)")
    ax.axvline(0.0, color=EJE, linewidth=1.4, zorder=1)

    _estilo(ax, "Distribución de los residuos del modelo",
            "Residuo = valor real − valor predicho (L)", "Densidad")
    _leyenda(ax, loc="upper right")
    fig.tight_layout()
    return fig


# ===========================================================================
#  UNIDAD 4 — El grafico clave: ingenuo contra estratificado
# ===========================================================================

def efecto_con_intervalos(t_global, t_segmentos):
    """Diagrama de bosque: estimacion puntual e intervalo de confianza al 95%.

    Es la grafica que sostiene toda la conclusion del proyecto: muestra de un
    vistazo que la diferencia global se desploma al comparar dentro de cada
    segmento.
    """
    fig, ax = _figura(8.2, 4.4)

    filas = []
    if t_global is not None:
        filas.append((t_global.etiqueta, t_global, TINTA))
    for r in t_segmentos:
        filas.append((r.etiqueta, r, _color_segmento(r.etiqueta)))

    posiciones = np.arange(len(filas))[::-1]

    ax.axvline(0.0, color=EJE, linewidth=1.6, zorder=1)
    for pos, (nombre, r, color) in zip(posiciones, filas):
        significativo = r.rechaza
        ax.plot([r.ic_inf, r.ic_sup], [pos, pos], color=color, linewidth=2.6,
                solid_capstyle="round", alpha=0.95, zorder=3)
        ax.scatter([r.diferencia], [pos], s=135,
                   color=color if significativo else SUPERFICIE,
                   edgecolor=color, linewidth=2.2, zorder=4)
        ax.annotate(f"{r.diferencia:.2f}", xy=(r.diferencia, pos), xytext=(0, 13),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    fontweight="bold", color=TINTA)

    ax.set_yticks(posiciones)
    ax.set_yticklabels([n for n, _, _ in filas])
    _estilo(ax, "Ahorro estimado por el ruteo asistido, con intervalo de confianza al 95%",
            "Minutos por entrega ahorrados (Manual − Asistido)", "")
    plt.setp(ax.get_yticklabels(), color=TINTA_2, fontsize=10)
    ax.grid(axis="y", visible=False)

    ax.scatter([], [], s=110, color=TINTA, edgecolor=TINTA, linewidth=2.0,
               label="Diferencia significativa (p < 0.05)")
    ax.scatter([], [], s=110, color=SUPERFICIE, edgecolor=TINTA, linewidth=2.0,
               label="No significativa")
    # Fuera del área de datos: dentro chocaría con el intervalo más ancho
    _leyenda(ax, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.margins(y=0.18)
    fig.tight_layout()
    return fig


# ===========================================================================
#  UNIDAD 5 — Seleccion de k y segmentacion final
# ===========================================================================

def curva_silueta(rango_k, puntajes, k_optimo):
    fig, ax = _figura(7.2, 4.0)
    ax.plot(list(rango_k), puntajes, color=AZUL, linewidth=2.0, marker="o",
            markersize=9, markeredgecolor=SUPERFICIE, markeredgewidth=1.8, zorder=3)
    mejor = max(puntajes)
    ax.scatter([k_optimo], [mejor], s=210, color=NARANJA, edgecolor=SUPERFICIE,
               linewidth=2.0, zorder=4, label=f"Óptimo seleccionado (k = {k_optimo})")
    ax.annotate(f"{mejor:.4f}", xy=(k_optimo, mejor), xytext=(0, 18),
                textcoords="offset points", ha="center", fontsize=10,
                fontweight="bold", color=TINTA)
    _estilo(ax, "Selección de k mediante coeficiente de silueta",
            "Número de clústeres (k)", "Silueta promedio")
    ax.set_xticks(list(rango_k))
    ax.set_ylim(min(puntajes) - 0.04, mejor + 0.08)
    _leyenda(ax, loc="upper right")
    fig.tight_layout()
    return fig


def segmentos_y_centroides(df: pd.DataFrame, centroides: np.ndarray,
                           columnas: list[str]):
    fig, ax = _figura(8.0, 5.0)
    x, y = columnas

    presentes = [s for s in NOMBRES_SEGMENTO if (df["segmento"] == s).any()]
    for seg in presentes:
        sub = df[df["segmento"] == seg]
        ax.scatter(sub[x], sub[y], s=42, color=_color_segmento(seg),
                   edgecolor=SUPERFICIE, linewidth=1.3, alpha=0.88,
                   zorder=3, label=seg)

    for seg in presentes:
        cluster = int(df.loc[df["segmento"] == seg, "cluster"].iloc[0])
        cx, cy = centroides[cluster]
        ax.scatter([cx], [cy], s=340, marker="X", color=_color_segmento(seg),
                   edgecolor=TINTA, linewidth=1.9, zorder=5)
        ax.annotate(f"({cx:.0f}, {cy:.0f})", xy=(cx, cy), xytext=(0, -26),
                    textcoords="offset points", ha="center", fontsize=8.5,
                    fontweight="bold", color=TINTA, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=SUPERFICIE,
                              edgecolor="none", alpha=0.88))
    ax.scatter([], [], s=140, marker="X", color=MUTADO, edgecolor=TINTA,
               linewidth=1.4, label="Centroide (ruta promedio)")

    _estilo(ax, "Segmentación final de las rutas",
            "Paquetes entregados por jornada", "Kilómetros recorridos")
    _leyenda(ax, loc="upper right")
    fig.tight_layout()
    return fig


def barras_segmento(perfil: pd.DataFrame, columna: str, etiqueta: str, formato: str = "{:.2f}"):
    """Barras horizontales de un indicador por segmento, con etiqueta directa."""
    fig, ax = _figura(7.2, 3.6)
    pos = np.arange(len(perfil))[::-1]
    colores = [_color_segmento(s) for s in perfil["segmento"]]

    ax.barh(pos, perfil[columna], height=0.55, color=colores,
            edgecolor=SUPERFICIE, linewidth=2.0, zorder=3)
    tope = float(perfil[columna].max())
    for p, (_, fila) in zip(pos, perfil.iterrows()):
        ax.text(fila[columna] + tope * 0.02, p, formato.format(fila[columna]),
                va="center", fontsize=10, fontweight="bold", color=TINTA)

    ax.set_yticks(pos)
    ax.set_yticklabels(list(perfil["segmento"]))
    _estilo(ax, etiqueta, etiqueta, "")
    ax.set_xlim(0, tope * 1.22)
    plt.setp(ax.get_yticklabels(), color=TINTA_2, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def composicion_sistema(df: pd.DataFrame):
    """Porcentaje de jornadas con ruteo asistido en cada segmento.

    Es la grafica que hace visible el sesgo de asignacion: el sistema no se
    repartio parejo entre los tres tipos de ruta.
    """
    fig, ax = _figura(7.2, 3.6)
    presentes = [s for s in NOMBRES_SEGMENTO if (df["segmento"] == s).any()]
    pct = [100.0 * (df.loc[df["segmento"] == s, "sistema_ruteo"] == ETIQUETA_ASISTIDO).mean()
           for s in presentes]
    pos = np.arange(len(presentes))[::-1]

    ax.barh(pos, pct, height=0.55, color=[_color_segmento(s) for s in presentes],
            edgecolor=SUPERFICIE, linewidth=2.0, zorder=3)
    for p, v in zip(pos, pct):
        ax.text(v + 1.6, p, f"{v:.1f}%", va="center", fontsize=10,
                fontweight="bold", color=TINTA)

    ax.set_yticks(pos)
    ax.set_yticklabels(presentes)
    _estilo(ax, "Cobertura del ruteo asistido en cada segmento",
            "Porcentaje de jornadas con ruteo asistido", "")
    ax.set_xlim(0, 100)
    plt.setp(ax.get_yticklabels(), color=TINTA_2, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
