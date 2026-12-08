"""Re-ejecuta todo: mismo código para Run 1 y Run 2 (solo cambia RUN) y luego la comparación."""
import subprocess
for nb in ('01_analisis_run1', '02_analisis_run2', '03_comparacion_runs'):
    subprocess.run(['jupyter', 'nbconvert', '--to', 'notebook', '--execute', f'{nb}.ipynb', '--output', f'{nb}.ipynb',
                    '--ExecutePreprocessor.timeout=900'], check=True)
