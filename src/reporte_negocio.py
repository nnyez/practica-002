"""Reporte ejecutivo de ventas: 3 figuras + presentación PDF de 3 diapositivas.

Uso: python src/reporte_negocio.py
Genera resultados/reporte/figuras/*.png y resultados/reporte/reporte_negocio.pdf
"""

from pathlib import Path
import shutil
import subprocess

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RAIZ = next(p for p in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]
            if (p / "datos" / "ventas_features.csv").exists())
SALIDA = RAIZ / "resultados" / "reporte"
FIGURAS = SALIDA / "figuras"

NUM = ["mes", "dia_del_mes", "dia_semana", "es_fin_de_semana", "es_feriado", "semana_del_periodo",
       "ventas_dia_anterior", "ventas_hace_7_dias", "promedio_movil_7d", "stock_en_momento", "dias_para_expirar"]
CAT = ["categoria", "product_id"]
TARGET = "cantidad_vendida"

TINTA, MUTED, GRIS, FONDO = "#14213d", "#6b7280", "#d6dbe4", "#ffffff"
COLORES = ["#1b6ef3", "#00a889", "#f2a007"]
FDS, FERIADO = "#eef2f8", "#fdeccd"


def cargar():
    df = pd.read_csv(RAIZ / "datos" / "ventas_features.csv", encoding="utf-8-sig", parse_dates=["fecha_venta"])
    return df.sort_values(["fecha_venta", "product_id"]).reset_index(drop=True)


def estilo():
    plt.rcParams.update({
        "font.family": ["Open Sans", "DejaVu Sans"], "font.size": 11,
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "axes.edgecolor": GRIS,
        "axes.labelsize": 11.5, "axes.labelcolor": MUTED, "axes.titlecolor": TINTA,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "axes.grid": False, "grid.color": GRIS, "grid.linewidth": 0.8, "legend.frameon": False,
        "figure.dpi": 200, "savefig.facecolor": FONDO, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
    })


def limpiar(ax, grid="y"):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#eef1f6", linewidth=1)
        ax.set_axisbelow(True)


def miles(valor, _=None):
    return f"{valor:,.0f}"


MESES = {"Jan": "ene", "Feb": "feb", "Mar": "mar", "Apr": "abr", "May": "may", "Jun": "jun",
         "Jul": "jul", "Aug": "ago", "Sep": "sep", "Oct": "oct", "Nov": "nov", "Dec": "dic"}


DIAS = {"Monday": "lun", "Tuesday": "mar", "Wednesday": "mié", "Thursday": "jue",
        "Friday": "vie", "Saturday": "sáb", "Sunday": "dom"}


def dia_mes(valor, _=None):
    fecha = matplotlib.dates.num2date(valor)
    return f"{fecha.day} {MESES[fecha.strftime('%b')]}"


def dia_semana_mes(valor, _=None):
    fecha = matplotlib.dates.num2date(valor)
    return f"{DIAS[fecha.strftime('%A')]} {fecha.day}"


def top3(df):
    tot = df.groupby("nombre")[TARGET].sum().sort_values(ascending=False)
    return tot, tot.index[:3].tolist()


def fig_concentracion(df):
    tot, elegidos = top3(df)
    promedio = float(tot.mean())
    parte = tot[elegidos]

    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    y = np.arange(3)[::-1]
    barras = ax.barh(y, parte.values, height=0.5, color=COLORES, zorder=3)
    for barra, valor, mult in zip(barras, parte.values, parte.values / promedio):
        ax.text(barra.get_width() + tot.max() * 0.02, barra.get_y() + barra.get_height() / 2,
                f"{valor:,.0f}", va="center", ha="left", fontsize=13, color=TINTA, fontweight=700)
        ax.text(tot.max() * 1.35, barra.get_y() + barra.get_height() / 2,
                f"{mult:.1f}× el promedio", va="center", ha="right", fontsize=10.5, color=MUTED)

    ax.set_yticks(y, parte.index, fontsize=12.5, color=TINTA, fontweight=700)
    ax.set_xlim(0, tot.max() * 1.36)
    ax.set_ylim(-0.6, 2.6)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(miles))
    ax.set_xlabel("Unidades vendidas en 60 días (litros, paquetes y docenas)")
    limpiar(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ruta = FIGURAS / "concentracion_top3.png"
    fig.savefig(ruta)
    plt.close(fig)

    participacion = float(parte.sum() / tot.sum())
    return ruta, elegidos, participacion, parte.values / promedio


def fig_enero(df, elegidos):
    enero = df[df["mes"] == 1]
    tabla = enero.pivot_table(index="fecha_venta", columns="nombre", values=TARGET)[elegidos]
    fines = enero.groupby("fecha_venta")["es_fin_de_semana"].max().loc[lambda s: s == 1].index
    feriados = enero.groupby("fecha_venta")["es_feriado"].max().loc[lambda s: s == 1].index
    tope = tabla.max().max() * 1.1

    fig, ejes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(10.6, 5.3))
    fig.subplots_adjust(hspace=0.42)
    for ax, color, nombre in zip(ejes, COLORES, elegidos):
        for dia in fines:
            ax.axvspan(dia - pd.Timedelta(hours=12), dia + pd.Timedelta(hours=12), color=FDS, zorder=0, lw=0)
        for dia in feriados:
            ax.axvspan(dia - pd.Timedelta(hours=12), dia + pd.Timedelta(hours=12), color=FERIADO, zorder=0, lw=0)
        ax.plot(tabla.index, tabla[nombre], color=color, lw=1.9, zorder=3)
        ax.set_title(nombre, loc="left", color=color, fontsize=12, fontweight=700, pad=3)
        ax.set_ylim(0, tope)
        limpiar(ax)

    ejes[0].legend(handles=[Patch(facecolor=FDS, edgecolor="#c9d4e4", lw=0.8, label="fin de semana"),
                            Patch(facecolor=FERIADO, edgecolor="#e9cf96", lw=0.8, label="feriado")],
                   loc="lower right", bbox_to_anchor=(1, 1.01), fontsize=9.5, handlelength=1.1,
                   handleheight=1.0, labelcolor=MUTED, ncol=2, columnspacing=1.4, borderaxespad=0.0)
    ejes[-1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=4))
    ejes[-1].xaxis.set_major_formatter(dia_semana_mes)
    ejes[1].set_ylabel("Unidades por día")
    ejes[-1].set_xlim(tabla.index.min() - pd.Timedelta(hours=12), tabla.index.max() + pd.Timedelta(hours=12))
    ruta = FIGURAS / "tendencia_enero.png"
    fig.savefig(ruta)
    plt.close(fig)

    media = enero[enero["nombre"].isin(elegidos)].groupby(["nombre", "es_fin_de_semana"])[TARGET].mean()
    return ruta, float((media.xs(1, level=1) / media.xs(0, level=1) - 1).mean())


def fig_prediccion(df_crudo):
    df = df_crudo.dropna(subset=NUM + [TARGET]).reset_index(drop=True)
    X = pd.get_dummies(df[NUM + CAT], columns=CAT, drop_first=True, dtype=float)
    corte = df["fecha_venta"].quantile(0.8)
    prueba = df["fecha_venta"] > corte
    y_test = df.loc[prueba, TARGET]
    modelo = joblib.load(RAIZ / "resultados" / "modelos" / "svr_mejor.joblib")
    pred = pd.Series(modelo.predict(X[prueba]), index=y_test.index).clip(lower=0)
    assert len(y_test) and np.isfinite(pred).all()
    met = {"rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
           "mae": float(mean_absolute_error(y_test, pred)),
           "r2": float(r2_score(y_test, pred))}

    diario_real = df.groupby("fecha_venta")[TARGET].sum()
    diario_real = diario_real.loc[diario_real.index >= corte - pd.Timedelta(days=13)]
    diario_pred = pred.groupby(df.loc[prueba, "fecha_venta"]).sum()
    diario_pred = pd.concat([diario_real.loc[[corte]], diario_pred])  # el modelo arranca en el último dato real

    feriados = df.groupby("fecha_venta")["es_feriado"].max().loc[lambda s: s == 1].index

    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    for dia in feriados:
        ax.axvspan(dia - pd.Timedelta(hours=12), dia + pd.Timedelta(hours=12), color=FERIADO, zorder=0, lw=0)
    ax.axvline(corte, color=GRIS, lw=1.2, ls=(0, (2, 3)), zorder=1)
    ax.plot(diario_real.index, diario_real.values, color=TINTA, lw=2.6, marker="o", ms=5.5,
            label="Venta real", zorder=3)
    ax.plot(diario_pred.index, diario_pred.values, color=COLORES[0], lw=2.6, marker="o", ms=5.5,
            label="Modelo", ls=(0, (5, 2)), zorder=4)
    ax.fill_between(diario_pred.index, diario_real.reindex(diario_pred.index), diario_pred.values,
                    color=COLORES[0], alpha=0.09, zorder=2)
    ax.set_ylim(min(diario_real.min(), diario_pred.min()) * 0.9,
                max(diario_real.max(), diario_pred.max()) * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(miles))
    ax.set_ylabel("Unidades por día · 10 productos")
    ax.legend(ncol=2, fontsize=11, loc="upper left", labelcolor=TINTA, handlelength=2.2, borderaxespad=0.2)
    if len(feriados):
        centro = feriados[0] + pd.Timedelta(hours=24 * len(feriados) / 2)
        ax.annotate("feriado", (centro, 0.955), xycoords=("data", "axes fraction"),
                    ha="center", va="center", fontsize=9.5, color="#a9781a", fontweight=600)
    ax.annotate("histórico", (corte, 0.965), xycoords=("data", "axes fraction"), xytext=(-8, 0),
                textcoords="offset points", ha="right", va="top", fontsize=9.5, color=MUTED)
    ax.annotate("pronóstico", (corte, 0.965), xycoords=("data", "axes fraction"), xytext=(8, 0),
                textcoords="offset points", ha="left", va="top", fontsize=9.5, color=MUTED,
                fontweight=600)
    ax.set_xlim(diario_real.index.min() - pd.Timedelta(hours=8),
                diario_real.index.max() + pd.Timedelta(hours=8))
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(dia_mes)
    limpiar(ax)

    ruta = FIGURAS / "prediccion_vs_real.png"
    fig.savefig(ruta)
    plt.close(fig)
    return ruta, met


def html(kpis):
    elegidos, participacion, multiplos, alza, met, figuras = kpis
    filas = "".join(f"<td>{n}<br><b>{m:.1f}×</b></td>" for n, m in zip(elegidos, multiplos))
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Reporte ejecutivo de ventas</title>
<style>
@page {{ size: 13.333in 7.5in; margin: 0; }}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: "Open Sans", "DejaVu Sans", sans-serif; color: {TINTA}; background: #fff; }}
.slide {{ width: 13.333in; height: 7.5in; padding: 0.6in 0.9in 0.45in; page-break-after: always;
          display: flex; flex-direction: column; }}
.slide:last-child {{ page-break-after: auto; }}
.kicker {{ font-size: 10pt; letter-spacing: .16em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
h1 {{ font-size: 24pt; font-weight: 700; line-height: 1.18; margin: .05in 0 .06in; letter-spacing: -.01em; }}
h1 span {{ color: {COLORES[0]}; }}
figure {{ flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }}
figure img {{ max-width: 100%; max-height: 4.5in; }}
.nota {{ font-size: 12.5pt; color: #2f3b52; border-left: 3px solid {COLORES[0]}; padding-left: .16in;
         line-height: 1.45; }}
.pie {{ margin-top: auto; padding-top: .1in; display: flex; justify-content: space-between;
        font-size: 8.5pt; color: {MUTED}; }}
</style></head><body>

<section class="slide">
  <div class="kicker">1 · Surtido · ene–mar 2022</div>
  <h1>Tres productos concentran <span>{participacion*100:.0f}% de las ventas</span></h1>
  <figure><img src="figuras/{figuras[0].name}"></figure>
  <p class="nota">Cada uno vende entre {min(multiplos):.1f} y {max(multiplos):.1f} veces el producto promedio:
  son los que no pueden faltar en góndola ni en almacén.</p>
  <div class="pie"><span>Unidades vendidas en 60 días · 10 productos del catálogo</span><span>1 / 3</span></div>
</section>

<section class="slide">
  <div class="kicker">2 · Comportamiento · enero 2022</div>
  <h1>El fin de semana mueve <span>{alza*100:.0f}% más</span> de venta</h1>
  <figure><img src="figuras/{figuras[1].name}"></figure>
  <p class="nota">Los tres suben en las mismas fechas —fines de semana y feriados—: es tráfico de la tienda,
  no de un producto. Por eso el surtido se prepara antes del viernes.</p>
  <div class="pie"><span>Venta de cada día de enero · 3 productos del catálogo</span><span>2 / 3</span></div>
</section>

<section class="slide">
  <div class="kicker">3 · Pronóstico · últimos 10 días</div>
  <h1>El modelo reproduce el <span>ritmo semanal</span></h1>
  <figure><img src="figuras/{figuras[2].name}"></figure>
  <p class="nota">Error medio de {met["mae"]:.0f} unidades por producto y día: sirve para planear inventario,
  no para fijar metas. Los feriados del 28 de febrero y 1 de marzo quedan fuera de su alcance.</p>
  <div class="pie"><span>SVR RBF, C=10 · split 80/20 · RMSE {met["rmse"]:.1f} · R² {met["r2"]:.2f} · 10 días de prueba</span><span>3 / 3</span></div>
</section>

</body></html>"""


def main():
    FIGURAS.mkdir(parents=True, exist_ok=True)
    estilo()
    df = cargar()
    assert df["nombre"].nunique() == 10 and not df[TARGET].isna().any()

    ruta1, elegidos, participacion, multiplos = fig_concentracion(df)
    ruta2, alza = fig_enero(df, elegidos)
    ruta3, met = fig_prediccion(df)

    destino = SALIDA / "reporte_negocio.html"
    destino.write_text(html((elegidos, participacion, multiplos, alza, met, [ruta1, ruta2, ruta3])),
                       encoding="utf-8")

    pdf = SALIDA / "reporte_negocio.pdf"
    weasy = shutil.which("weasyprint")
    if weasy:
        subprocess.run([weasy, str(destino), str(pdf)], check=True)
    for ruta in (ruta1, ruta2, ruta3):
        assert ruta.exists() and ruta.stat().st_size > 20_000, ruta
    assert 0.3 < participacion < 0.5 and alza > 0.5  # concentración y efecto fin de semana medidos
    print(f"Figuras: {FIGURAS}\nPresentación: {pdf if weasy else destino}")
    print(f"Top 3: {elegidos} · {participacion*100:.0f}% · alza fin de semana {alza*100:.0f}% · {met}")


if __name__ == "__main__":
    main()
