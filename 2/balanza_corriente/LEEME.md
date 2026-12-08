# Balanza de corriente (L2-1)
Desde esta carpeta:
    python codigo/extraer_datos.py      # lee data/balanza_def.xlsx -> data/*.csv, parametros.json
    python codigo/analisis_balanza.py   # ajustes, figuras (informe/figs), tablas (informe/tex), numeros.tex
    cd informe && latexmk -pdf informe.tex
