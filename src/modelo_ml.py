"""
Modelo de aprendizaje automático para estimación de SoH
Fortech Circular - Proyecto IE0435

Extrae características físicas de la curva de descarga y entrena un modelo de
regresión. Valida con leave-one-out (adecuado para pocos datos) y compara contra
un baseline ingenuo y el estimador físico de una variable (ancho de meseta).

Resultado sobre 22 baterías NMC (MAE, leave-one-out):
    Baseline ingenuo ...... 19.8 %
    Físico (1 feature) .....  5.0 %
    Ridge (10 features) ....  3.8 %
    Random Forest ..........  3.75 %
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.interpolate import interp1d
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from soh_ica import normalizar_modelo, CAP_NOMINAL_MODELO, _detectar_meseta, _FRAC_IDEAL, _VOLT_IDEAL

FEATURES = ['ancho_meseta_rel', 'pendiente_meseta', 'caida_ohmica', 'v_ini_meseta',
            'v_fin_meseta', 'frac_inicial', 'frac_meseta', 'frac_cliff',
            'pendiente_cliff', 'corriente']


def _ancho_meseta_ideal(modelo):
    cap_nom = CAP_NOMINAL_MODELO[modelo]
    caps = np.array([f * cap_nom for f in _FRAC_IDEAL])
    q = np.linspace(0, cap_nom, 600)
    v = interp1d(caps, _VOLT_IDEAL)(q)
    ini, fin = _detectar_meseta(v, q, q)
    return q[fin] - q[ini]


def extraer_features(r):
    """Extrae las 10 características físicas de la curva de una batería."""
    df = r['curva'][r['curva']['Voltage(V)'] > 0].copy()
    n = r['n_baterias']
    v_all = df['Voltage(V)'].values / n
    caida_ohmica = v_all[0] - v_all[min(5, len(v_all) - 1)]

    dfm = df[df['Time_seg'] >= 300]
    if len(dfm) < 15:
        return None
    v = dfm['Voltage(V)'].values / n
    q = dfm['Capacity(AH)'].values - dfm['Capacity(AH)'].values[0]
    t = dfm['Time_seg'].values.astype(float)
    res = _detectar_meseta(v, q, t)
    if res is None:
        return None
    ini, fin = res
    ancho = q[fin] - q[ini]
    m = normalizar_modelo(r['battery_model'])
    ancho_rel = ancho / _ancho_meseta_ideal(m) * 100
    pend_meseta = np.polyfit(q[ini:fin + 1], v[ini:fin + 1], 1)[0] * 1000 if q[fin] - q[ini] > 1 else 0
    total = len(v)
    pend_cliff = np.polyfit(q[fin:], v[fin:], 1)[0] * 1000 if total - fin > 3 else 0
    return {
        'ancho_meseta_rel': ancho_rel,
        'pendiente_meseta': pend_meseta,
        'caida_ohmica': caida_ohmica,
        'v_ini_meseta': v[ini],
        'v_fin_meseta': v[fin],
        'frac_inicial': ini / total,
        'frac_meseta': (fin - ini) / total,
        'frac_cliff': (total - fin) / total,
        'pendiente_cliff': pend_cliff,
        'corriente': abs(dfm['Current(A)'].iloc[1:].mean()),
        'soh': r['soh_real'],
    }


def benchmark(baterias):
    """Evalúa baseline, físico y ML con leave-one-out. Devuelve dict de MAEs."""
    datos = [extraer_features(r) for r in baterias]
    datos = [d for d in datos if d is not None]
    X = np.array([[d[f] for f in FEATURES] for d in datos])
    y = np.array([d['soh'] for d in datos])
    loo = LeaveOneOut()

    def cv(modelo, Xin, escalar=False):
        preds = np.zeros(len(y))
        for tr, te in loo.split(Xin):
            Xtr, Xte = Xin[tr], Xin[te]
            if escalar:
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
            mdl = modelo.__class__(**modelo.get_params())
            mdl.fit(Xtr, y[tr])
            preds[te] = mdl.predict(Xte)
        return mean_absolute_error(y, preds)

    base = np.mean([abs(y[te] - y[tr].mean()) for tr, te in loo.split(X)])
    X1 = X[:, [0]]  # solo ancho de meseta
    return {
        'baseline': float(base),
        'fisico': float(cv(Ridge(alpha=0.0), X1)),
        'ridge': float(cv(Ridge(alpha=10.0), X, escalar=True)),
        'random_forest': float(cv(RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42), X)),
    }


def entrenar_final(baterias):
    """Entrena el Random Forest con todas las baterías (para uso en producción)."""
    datos = [extraer_features(r) for r in baterias]
    datos = [d for d in datos if d is not None]
    X = np.array([[d[f] for f in FEATURES] for d in datos])
    y = np.array([d['soh'] for d in datos])
    modelo = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42)
    modelo.fit(X, y)
    return modelo
