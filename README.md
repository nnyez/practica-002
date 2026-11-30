# Práctica 002 — SVM de regresión (SVR) para predecir ventas

Resumen del proyecto de la práctica de **Aprendizaje Automático**. El objetivo es
desarrollar, optimizar y evaluar un modelo **SVM de regresión (SVR)** sobre el dataset de
ventas de la práctica 001, además de exponer una función de predicción para un sample
nuevo y cerrar con conclusiones y referencias en APA 7.

> **Estado:** completo. R1–R4 están aprobadas y promovidas en `src/svr_ventas.ipynb`
> (portada y secciones 1–12). Las auditorías están en
> `src/jose/docs/auditoria_r2-v2.md`, `src/geovanni/docs/auditoria_r3-v1.md` y
> `src/diana/docs/auditoria_r4-v2.md`. El avance de cada rol está en
> [Estado por rol](#estado-por-rol).
> La guía de desarrollo está en [`docs/plan_desarrollo_svr_4_personas.md`](docs/plan_desarrollo_svr_4_personas.md)
> y su versión PDF en [`docs/plan_desarrollo_svr_4_personas.pdf`](docs/plan_desarrollo_svr_4_personas.pdf).

---

## Objetivo

Aplicar SVR al dataset de ventas retail, comparar distintos **kernels** y valores de
**penalización `C`**, optimizar los hiperparámetros con `GridSearchCV`, conservar los
**17 experimentos** en MLflow y registrar **solo dos modelos finalistas** (`champion` y
`challenger`) para elegir producción. Incluye una función `predecir_venta()` probada con dos
casos distintos.

## Alcance

| Ítem | Incluido |
|---|---|
| 3.1 Desarrollo y optimización del modelo | Sí |
| 3.2 Función de predicción para un sample nuevo | Sí |
| 3.4 Conclusiones y referencias APA 7 | Sí |
| Justificación de predicciones (SHAP, PDP/ICE, permutation importance) | **No** |
| Random Forest y árboles de decisión | **No** |

## Dataset

Se reutiliza el dataset de la práctica 001:

- **Archivo obligatorio:** `datos/ventas_features.csv` (600 filas, 22 columnas).
- **Contenido:** 10 productos × 60 días (enero–marzo de 2022), con variables de calendario,
  lags de ventas, promedio móvil, stock y días para expirar.
- **Variable objetivo:** `cantidad_vendida` (continua, unidades por día).
- **Origen:** dataset construido en la práctica 001 a partir del dataset público de Kaggle
  *Retail Store Inventory Forecasting*.

## Enfoque técnico

| Decisión | Valor |
|---|---|
| Modelo | `SVR` de scikit-learn |
| Kernels | `linear`, `rbf`, `poly`, `sigmoid` |
| Penalización `C` | `0.1`, `1`, `10`, `100` |
| Optimización | `GridSearchCV` 5-fold sobre C, epsilon, gamma y degree |
| Variables | 11 numéricas + `categoria` y `product_id` one-hot (25 columnas; 5 duplicadas por decisión del equipo, ver sección 3.6 del notebook) |
| Escalado | `StandardScaler` en X y en y (`TransformedTargetRegressor`) |
| Split | Temporal 80/20 por fecha |
| Métricas | RMSE (principal), MAE, R², MAPE (%) |
| Tracking | MLflow local con SQLite (`mlflow.db`) y Model Registry |
| Experimentos | 17 runs por ejecución (16 del barrido + 1 de `GridSearchCV`) |
| Modelos finales | 2 versiones por ejecución: `champion` y `challenger`; solo 2 `.joblib` |
| Semilla | `random_state=42` |

## Resultados esperados

Valores medidos previamente sobre este dataset, útiles como referencia:

| Modelo | RMSE | MAE | R² |
|---|---:|---:|---:|
| Baseline ingenuo (`promedio_movil_7d`) | 41.72 | 31.42 | — |
| SVR linear, C=1, split temporal | 26.27 | 20.12 | 0.768 |
| SVR RBF, C=10, split aleatorio | 22.42 | 16.68 | 0.848 |
| LSTM de la práctica 001 (referencia) | 23.19 | 17.30 | — |

> Estos valores se midieron durante la planificación con configuraciones distintas a la
> final (una fila usa split aleatorio y otra selección de columnas); son una referencia
> orientativa. La tabla consolidada de la sección 8 del notebook, generada desde el
> registry, es la fuente definitiva.

### Resultados finales (secciones 7–8)

| Modelo | RMSE | MAE | R² | MAPE (%) |
|---|---:|---:|---:|---:|
| `champion` (`rbf`, C=10, `epsilon`=0.1, `gamma`=0.01) | 26.90 | 20.18 | 0.756 | 12.47 |
| `challenger` (`linear`, C=1) | 26.27 | 20.12 | 0.768 | 12.30 |
| Baseline ingenuo (`promedio_movil_7d`) | 41.72 | 31.42 | 0.414 | 18.39 |

El `champion` se eligió por el menor RMSE de validación cruzada (19.04), no por test. El
`challenger` es el mejor lineal por CV (20.74) y obtiene un RMSE de test ligeramente menor
(26.27); se conserva como alternativa simple y de otra familia. Sobre 100 filas y 10 días, el
error típico queda en torno a 20 unidades por producto y día, con 74 % de los residuos dentro
de ±RMSE.

La conclusión es que un SVR simple alcanza un desempeño comparable al LSTM de la práctica
anterior con mucha menor complejidad.

## Entregables

| Archivo | Descripción |
|---|---|
| `src/svr_ventas.ipynb` | Notebook único con datos, modelo, MLflow, evaluación y predicción |
| `src/svr_ventas.html` | Exportación del notebook para entrega |
| `src/reporte_negocio.py` | Genera el reporte ejecutivo: 3 figuras y PDF de 3 diapositivas |
| `resultados/reporte/` | Reporte ejecutivo en HTML y PDF |
| `mlflow.db` + `mlartifacts/` | Tracking de 17 runs por ejecución y registry con 2 versiones finalistas (locales, ignorados en Git) |
| `resultados/modelos/` | Los 2 `.joblib` finalistas, para usar sin MLflow |
| `resultados/resultados_experimentos.csv` | Métricas de los 17 experimentos |
| `resultados/resultados_modelos.csv` | Tabla de los 2 finalistas con alias y archivo |
| `resultados/tabla_variables.csv` | Variables usadas y excluidas, con el motivo de cada exclusión |
| `resultados/figuras/` | Figuras de EDA, comparación y evaluación |
| `requirements.txt` | Dependencias del entorno con versiones fijas |
| `requirements-lock.txt` | Resolución completa del entorno (`pip freeze`) |
| `docs/entorno.md` | Guía de instalación y verificación del entorno |

## Estructura del repositorio

```text
practica-002/
├── datos/
│   ├── ventas_features.csv            # dataset principal
│   ├── sales_history.csv              # ventas crudas (trazabilidad)
│   └── inventory.csv                  # catálogo de productos
├── docs/
│   ├── entorno.md                     # instalación y verificación del entorno
│   ├── guia.md                        # enunciado de la práctica
│   ├── guia.docx                      # enunciado original
│   ├── plan_desarrollo_svr_4_personas.md
│   └── plan_desarrollo_svr_4_personas.pdf
├── src/
│   ├── migue/
│   │   ├── practica-002-v1/           # entrega v1 de R1 (histórico)
│   │   ├── practica-002-v2/           # entrega v2 de R1 (histórico)
│   │   ├── practica-002-v3/           # entrega v3 de R1 (histórico)
│   │   └── practica-002-v4/           # entrega v4 de R1 (aprobada)
│   ├── jose/
│   │   ├── docs/                      # retroalimentación r2-v1 y auditoría r2-v2
│   │   ├── practica-002-v1/           # entrega v1 de R2 (histórico)
│   │   └── practica-002-v2/           # entrega v2 de R2 (aprobada)
│   ├── geovanni/
│   │   ├── docs/                      # auditoría r3-v1
│   │   └── practica-002-v1/           # entrega v1 de R3 (aprobada)
│   ├── diana/
│   │   ├── docs/                      # auditoría r4-v2
│   │   └── practica-002-v2/           # entrega v2 de R4 (aprobada)
│   ├── svr_ventas.ipynb               # integración final (portada y secciones 1–12; R1–R4)
│   ├── svr_ventas.html                # exportación del notebook
│   └── reporte_negocio.py             # reporte ejecutivo (figuras + PDF)
├── resultados/
│   ├── resultados_experimentos.csv    # 17 experimentos con métricas y run id
│   ├── resultados_modelos.csv         # 2 finalistas: champion y challenger
│   ├── tabla_variables.csv            # variables usadas y excluidas (R1)
│   ├── modelos/                       # 2 .joblib (champion y challenger)
│   ├── reporte/                       # reporte ejecutivo en HTML y PDF
│   └── figuras/                       # 4 del EDA (R1) y 7 de evaluación y barrido (R3)
├── mlflow.db                          # registry SQLite (ignorado en Git)
├── mlartifacts/                       # artefactos de los runs (ignorado en Git)
├── .python-version                    # 3.12.7
├── .gitignore
├── .gitattributes
├── datos.sha256                       # huellas de los CSV
├── requirements.txt                   # dependencias con versión fija
└── requirements-lock.txt              # resolución completa del entorno
```

## Equipo y roles

| Rol | Responsabilidad | Carga |
|---|---|---:|
| R1 — Datos y EDA | Dataset, features, split y control de fuga | 8 h |
| R2 — Modelado y MLflow | Pipeline SVR, barrido, GridSearch, tracking y dashboard | 12 h |
| R3 — Evaluación y predicción | Métricas, figuras, `predecir_venta()` y HTML | 9 h |
| R4 — Conclusiones y documentación | Conclusiones, APA y revisión final | 6 h |

El detalle de tareas, entregables y criterios de aceptación está en la sección 5 del plan.

### Estado por rol

| Rol | Secciones de `src/svr_ventas.ipynb` | Estado |
|---|---|---|
| R1 — Datos y EDA | 1 Configuración, 2 Datos y EDA, 3 Features y split | Listo (v4 aprobada y promovida) |
| R2 — Modelado y MLflow | 4 Pipeline SVR, 5 Barrido kernels × C, 6 Optimización | Listo (v2 aprobada y promovida) |
| R3 — Evaluación y predicción | 7 Evaluación, 8 Resultados consolidados, 9 Función de predicción | Listo (v1 aprobada y promovida) |
| R2 — Dashboard MLflow | 10 GenAI: trazas, dataset de evaluación y scorers | Listo (nuevo requerimiento) |
| R4 — Conclusiones y documentación | 0 Portada, 11 Conclusiones, 12 Referencias | Listo (v2 aprobada con cambios y promovida) |

R1 entrega, para que nadie los modifique: `X_train`, `X_test`, `y_train`, `y_test`,
`COLUMNAS` (25 columnas), `df` (limpio, 530 filas), `SEED` y `guardar()`. La revisión de
fuga y los hallazgos para el equipo están en las secciones 3.5 y 3.6 del notebook.

R2 entrega `construir_svr()`, `mejor_modelo` y el modelo registrado `svr_ventas`: 17 runs
experimentales por ejecución (16 del barrido + 1 de `GridSearchCV`), más 1 evaluation run de
GenAI, pero solo **dos versiones finalistas**:
`champion` (`rbf`, C=10, `epsilon`=0.1, `gamma`=0.01) y `challenger` (`linear`, C=1). Los
otros 15 runs se conservan como experimentos en MLflow, sin modelo registrado ni `.joblib`.
`resultados/modelos/` contiene exactamente `svr_mejor.joblib` y `svr_lineal.joblib`; las
métricas quedan separadas en `resultados_experimentos.csv` (17 filas) y
`resultados_modelos.csv` (2 finalistas). La selección por CV frente a test está en la sección
6.3, la justificación de los finalistas en 8.4 y la aprobación del control de fuga de R1 en
la sección 4.1.

R3 entrega la evaluación de ambos finalistas cargados del registry, las tablas consolidadas,
las tres figuras de evaluación y `predecir_venta(nuevo_sample, version="champion")`. La opción
`version` acepta `champion`, `challenger` o una versión numérica del registry; por defecto usa
el alias `champion`. La función alinea las
columnas con `COLUMNAS`, deriva
`categoria` desde `product_id` con el catálogo, rechaza combinaciones inconsistentes, rellena
las categóricas ausentes con 0 y devuelve la predicción redondeada. Los dos casos
demostrativos (demanda alta y baja) y las pruebas límite están en la sección 9; el contrato
completo se documenta en 9.1. La sección 8.4 compara y justifica los dos finalistas de
producción: `rbf`, C=10 (champion por CV) y `linear`, C=1 (alternativa simple de otra familia).

La sección 10 usa la parte **GenAI de MLflow**: cada predicción de `predecir_venta()` se
instrumenta con `@mlflow.trace`, 30 predicciones de test forman un dataset de evaluación con
la venta real, y `mlflow.genai.evaluate` corre scorers deterministas —error relativo y
plausibilidad al 25 %— con su evaluation run en MLflow. Si hay un motor LLM configurado en
`MLFLOW_GENAI_JUDGE_MODEL`, se añade un juez LLM (`make_judge`) que valora de 1 a 5 la
plausibilidad de cada predicción. Con esto la interfaz de GenAI muestra las trazas en la
pestaña **Traces**, el evaluation run en **Evaluation runs** y los datos de uso y calidad en
**Dashboard**. Además, el experimento `svr_ventas_gridsearch` conserva 72 runs planos (más 1 de resumen), y el
run del champion incluye once figuras, cinco tablas, el dataset vinculado y la guía
`documentacion/uso_modelo.md`.

## Reproducción

```bash
# 1. Verificar que los datos son los mismos
sha256sum -c datos.sha256

# 2. Crear el entorno (Python 3.12.7)
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check

# 3. Registrar el kernel de Jupyter
python -m ipykernel install --user --name svr-ventas --display-name "Python (svr-ventas)"

# 4. Ejecutar el notebook
MPLBACKEND=Agg jupyter nbconvert --to notebook --execute --inplace src/svr_ventas.ipynb

# 5. Exportar a HTML
jupyter nbconvert --to html src/svr_ventas.ipynb

# 6. Ver runs y versiones del modelo
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

El detalle de versiones, verificación y problemas frecuentes está en
[`docs/entorno.md`](docs/entorno.md).

## Documentación

- [`docs/entorno.md`](docs/entorno.md): instalación, versiones y verificación del entorno.
- [`docs/guia.md`](docs/guia.md): enunciado resumido de la práctica.
- [`docs/guia.docx`](docs/guia.docx): guía oficial completa.
- [`docs/plan_desarrollo_svr_4_personas.md`](docs/plan_desarrollo_svr_4_personas.md): plan de
  desarrollo con decisiones, roles, cronograma y guía técnica.
- [`docs/plan_desarrollo_svr_4_personas.pdf`](docs/plan_desarrollo_svr_4_personas.pdf):
  versión PDF del plan (19 páginas, A4).
- [`src/jose/docs/auditoria_r2-v2.md`](src/jose/docs/auditoria_r2-v2.md): auditoría de la
  entrega de R2 (secciones 4–6), con la reproducción independiente de las métricas.
- [`src/geovanni/docs/auditoria_r3-v1.md`](src/geovanni/docs/auditoria_r3-v1.md): auditoría de
  la entrega de R3 (secciones 7–9), con la reproducción de las métricas y el estado de los P2.
- [`src/diana/docs/auditoria_r4-v2.md`](src/diana/docs/auditoria_r4-v2.md): auditoría de la
  entrega de R4 (portada y secciones 10–11), con la verificación de las cifras y el estado de
  los puntos de la v1.

## Referencias principales

- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing, 14*(3), 199–222.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Raschka, S. (2017). *Python machine learning* (2.ª ed.). Packt Publishing.
- Zaharia, M., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.
