"""Extrae los datos CRUDOS (lecturas de la balanza) y los parámetros del Excel a CSV/JSON.
Uso (desde la raíz del proyecto):  python codigo/extraer_datos.py"""
import json, openpyxl, csv
wb = openpyxl.load_workbook('data/balanza_def.xlsx', data_only=True)
def col(ws, c, r0, r1): return [ws[f'{c}{r}'].value for r in range(r0, r1 + 1)]
def save(name, header, *cols):
    with open(f'data/{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(zip(*cols))
P = {}
for hoja, tag, last in (('P1 Día 1', 'p1_d1', 20),):
    ws = wb[hoja]; save(tag, ['L_cm', 'masa_g'], col(ws, 'A', 15, last), col(ws, 'C', 15, last))
    P[tag] = dict(m0_g=ws['B6'].value, I_A=ws['B7'].value, dI=ws['B8'].value, dL=ws['B9'].value, res_balanza_g=ws['B10'].value)
ws = wb['P2 Día 1']; save('p2_d1', ['I_A', 'masa_g'], col(ws, 'A', 15, 22), col(ws, 'B', 15, 22))
P['p2_d1'] = dict(m0_g=ws['B6'].value, L_m=ws['B7'].value, dI=ws['B8'].value, dL=ws['B9'].value, res_balanza_g=ws['B10'].value)
for hoja, tag, last in (('P4 Día 1', 'p4_d1', 31),):
    ws = wb[hoja]; save(tag, ['theta_deg', 'masa_g'], col(ws, 'A', 17, last), col(ws, 'C', 17, last))
    P[tag] = dict(m0_g=ws['B6'].value, I_A=ws['B7'].value, N=ws['B8'].value, l_m=ws['B9'].value, dI=ws['B10'].value, dl=ws['B11'].value, res_balanza_g=ws['B12'].value)
P['g'] = wb['P1 Día 1']['B5'].value
json.dump(P, open('data/parametros.json', 'w'), indent=1); print(json.dumps(P, indent=1))
