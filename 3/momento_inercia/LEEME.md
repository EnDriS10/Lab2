# L3-1 Momento de inercia y momento angular — procesado PASCO (Run 1 y Run 2)

## Notebooks (ya ejecutados)
- `01_analisis_run1.ipynb` y `02_analisis_run2.ipynb`: **mismo código**; solo cambia la línea `RUN = 'run1' | 'run2'` de la celda de configuración.
  Incluye: recorte automático, derivadas (Savitzky-Golay), α por regresión lineal de ω(t) (error de pendiente y R²) + comprobaciones parábola y log-log,
  I experimental, fricción seca (7c), equilibrio y justificación de excluir 5 g (7d), gráficas I vs masa (con/sin fricción, con/sin 5 g, con valor esperado).
- `03_comparacion_runs.ipynb`: compara Run 1 vs Run 2, media de ambas, tablas a) pesos b) α c) I exp d) I esperado, gráficas de comparación.
- `ejecutar_todo.py`: re-ejecuta los tres.

## Carpetas (cada etapa separada por run)
- data/input/run1|run2/          datos originales PASCO
- data/raw/run1|run2/            .dat crudos por run
- data/procesados/run1|run2/     .dat procesados (t, θ, ω, α, s, v, a_lin, ajustes)
- data/resultados/run1|run2/     regresiones, inercias, friccion/, config_y_resultados.json
- data/resultados/comparacion/   tablas Run 1 vs Run 2 vs media
- figuras/run1|run2/{runs,resumen,control_calidad}/
- figuras/comparacion/

## Criterios
- Error de un array de datos = desviación típica (ddof = 1).
- Radio de enrollado r = 15 mm. Radios: disco 47.5 mm, anillo 22.5 / 38.5 mm (diámetros ±0.1 mm → radio ±0.05 mm).
- Teoría (sin sensor): disco ½MR², anillo ½M(R1²+R2²).
- Excluidos de medias/gráficas: 5 g (rozamiento domina; Run 1) y disco 25 g de la Run 2 (anómalo: α mayor que la de 30 g; z = −14).
- Run 2 pegadas como texto (disco 25, 30, 40, 45, 50; anillo 40, 45, 50): se guardó desde el reposo previo hasta justo tras el choque.

## Informes (diciembre 2026)
- `informe/`: informe con **solo la Run 1** (scripts `run1_datos.py`, `tablas_informe.py`, `fig_informe.py`, `mano_analisis.py`; ejecutar desde la raíz, en ese orden, y `latexmk -pdf informe.tex` dentro de `informe/`).
- `informe_BothRuns/`: versión anterior con las dos series (Run 1 y Run 2); sus scripts escriben en `informe_BothRuns/`.
- Nota: `informe/` usa r = 14 mm para la polea (constante `R` en `informe/run1_datos.py`, que recalcula I, τ_f, m_eq y los criterios de exclusión a partir de α); `informe_BothRuns/` usa r = 15 mm.

- informe/: versión del usuario (hasta Montaje) + Resultados/Discusión actualizados: se elimina el estadístico z y la columna σ_sist de las tablas; la incertidumbre del radio de la polea se discute cualitativamente.
