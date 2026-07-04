"""
Pipeline principal — Estimación de SoH por ancho de meseta (Fortech Circular)

Uso:
    python pipeline.py

Requiere: resultados_raw.pkl (baterías ya parseadas de los .xls del equipo Fuguang).
Genera: reporte_clasificacion_soh.xlsx con el SoH estimado y la categoría de cada batería.

Para incorporar baterías nuevas: agregarlas al pickle con el mismo formato
(dict con llaves: curva [DataFrame Time_seg/Voltage(V)/Current(A)/Capacity(AH)],
n_baterias, battery_model, quimica, soh_real, archivo) y volver a correr.
El sistema re-aprende la curva ideal y mejora con cada batería nueva.
"""
import pickle
import pandas as pd
from soh_ica import SistemaSoH, normalizar_modelo, CAP_NOMINAL_MODELO


def cargar_baterias(path_pkl):
    with open(path_pkl, 'rb') as f:
        resultados = pickle.load(f)
    # Filtrar a las químicas con modelo de capacidad nominal conocido
    return [r for r in resultados
            if r.get('n_baterias', 0) > 0
            and normalizar_modelo(r['battery_model']) in CAP_NOMINAL_MODELO]


def generar_reporte(baterias, sistema, salida_xlsx):
    filas = []
    for r in baterias:
        soh, alerta = sistema.estimar(r)
        filas.append({
            'Archivo': r['archivo'],
            'Modelo': r['battery_model'],
            'Química': r['quimica'],
            'SoH estimado (%)': round(soh, 1) if soh is not None else None,
            'Categoría': sistema.categorizar(soh),
            'SoH equipo (%)': round(r['soh_real'], 1),
            'Alerta': alerta if alerta else 'OK',
        })
    df = pd.DataFrame(filas).sort_values('SoH estimado (%)', na_position='first')
    df.to_excel(salida_xlsx, index=False)
    return df


if __name__ == '__main__':
    baterias = cargar_baterias('../dataset/resultados_raw.pkl')
    print(f"Baterías cargadas: {len(baterias)}")

    sistema = SistemaSoH()
    sistema.aprender(baterias)
    print(f"Modelos con curva ideal: {list(sistema.ancho_meseta_ideal.keys())}")

    df = generar_reporte(baterias, sistema, '../reports/reporte_clasificacion_soh.xlsx')
    print(f"Reporte generado con {len(df)} baterías.")
    ok = (df['Alerta'] == 'OK').sum()
    print(f"Estimadas con confianza: {ok} | Con alerta: {len(df)-ok}")
