"""
Prueba de validación del proyecto de estimación de SoH (Fortech Circular / IE0435)
Luis Enrique Pereira Barrantes

Este script es autocontenido: corre el pipeline físico y el benchmark de
aprendizaje automático sobre los datos reales incluidos en el proyecto, e
imprime los resultados junto con el criterio esperado según el informe.

Uso:
    cd tests
    python test_modelo.py

No requiere argumentos ni archivos externos: usa dataset/resultados_raw.pkl,
que ya trae las 22 baterías NMC (Hyundai Kona) parseadas de los reportes del
equipo Fuguang IDCE de Fortech.
"""
import sys
import os
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from soh_ica import SistemaSoH, normalizar_modelo, CAP_NOMINAL_MODELO
from modelo_ml import benchmark

DATASET = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'resultados_raw.pkl')

# Tolerancias razonables: los resultados exactos dependen de la semilla del
# Random Forest y de detalles numéricos menores, pero deben caer cerca de lo
# reportado en el informe (columna MAE, validación leave-one-out).
MAE_ESPERADO = {
    'baseline':      (18.0, 22.0),   # ~19.8 %
    'fisico':        (3.5, 7.0),     # ~5.0 %
    'ridge':         (2.5, 5.5),     # ~3.8 %
    'random_forest': (2.5, 5.5),     # ~3.75 %
}


def cargar_baterias():
    with open(DATASET, 'rb') as f:
        resultados = pickle.load(f)
    return [r for r in resultados
            if r.get('n_baterias', 0) > 0
            and normalizar_modelo(r['battery_model']) in CAP_NOMINAL_MODELO]


def test_carga_datos():
    baterias = cargar_baterias()
    print(f"[1/3] Baterías NMC cargadas: {len(baterias)}")
    assert len(baterias) >= 20, "Se esperaban al rededor de 22 baterías NMC en el dataset"
    return baterias


def test_estimador_fisico(baterias):
    print("\n[2/3] Estimador físico (ancho de meseta) — SistemaSoH")
    sistema = SistemaSoH()
    sistema.aprender(baterias)
    ok, alerta = 0, 0
    for r in baterias:
        soh, msg = sistema.estimar(r)
        if soh is None:
            alerta += 1
        else:
            ok += 1
    print(f"      Estimadas con confianza: {ok} | Con alerta (esperado en baterías "
          f"que llegaron muy descargadas): {alerta}")
    assert ok >= 10, "Muy pocas baterías con estimación confiable, algo cambió en los datos"


def test_benchmark_ml(baterias):
    print("\n[3/3] Benchmark de aprendizaje automático (leave-one-out)")
    resultados = benchmark(baterias)
    print(f"      {'Modelo':<16}{'MAE (%)':>10}   Rango esperado (informe)")
    for nombre, mae in resultados.items():
        lo, hi = MAE_ESPERADO[nombre]
        estado = "OK" if lo <= mae <= hi else "FUERA DE RANGO"
        print(f"      {nombre:<16}{mae:>9.2f}%   [{lo}, {hi}]  {estado}")
        assert lo <= mae <= hi, f"MAE de '{nombre}' fuera del rango esperado: {mae:.2f}%"

    assert resultados['random_forest'] < resultados['baseline'], \
        "El modelo de ML debería superar claramente al baseline ingenuo"
    assert resultados['random_forest'] <= resultados['fisico'], \
        "El modelo multivariable debería igualar o mejorar al estimador físico de 1 variable"


if __name__ == '__main__':
    print("=" * 60)
    print("Validación del proyecto de estimación de SoH — Fortech Circular")
    print("=" * 60)
    baterias = test_carga_datos()
    test_estimador_fisico(baterias)
    test_benchmark_ml(baterias)
    print("\n" + "=" * 60)
    print("Todas las pruebas pasaron correctamente.")
    print("=" * 60)
