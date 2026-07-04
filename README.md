# Estimación de SoH en baterías EV por ancho de la etapa transitoria

Proyecto 2 — IE0435 Inteligencia Artificial Aplicada a la Ingeniería Eléctrica, UCR
Luis Enrique Pereira Barrantes · I Ciclo 2026 · en colaboración con Fortech Circular

## Qué hace

Estima el **State of Health (SoH)** de baterías de vehículo eléctrico a partir de la
forma de su curva de descarga, sin necesidad de cargarlas al 100% ni de esperar una
medición de referencia completa. Clasifica cada batería en una categoría de
aprovechamiento (reutilizable, uso limitado, revisar, descarte).

## La idea en una línea

Una batería sana mantiene la **meseta** (etapa transitoria lineal) de su descarga por
mucha capacidad; una degradada la tiene corta. Medir el ancho de esa meseta —y
compararlo con el de una curva ideal de referencia— da el SoH, de forma robusta al
estado de carga con que la batería llegó. Correlación observada: **0.98** (NMC).

## El componente de aprendizaje automático

A partir de ese hallazgo físico se construye un modelo de ML que extrae **diez
características** de cada curva (ancho de meseta, pendiente, caída óhmica, forma del
cliff, duraciones de las etapas...) y estima el SoH. Validado con **leave-one-out**
(lo correcto con pocos datos), los resultados en MAE son:

| Modelo | MAE |
|---|---|
| Baseline ingenuo (promedio) | 19.8 % |
| Físico: ancho de meseta (1 feature) | 5.0 % |
| Ridge (10 features) | 3.8 % |
| Random Forest (10 features) | **3.75 %** |

Lo interesante: el análisis de importancia muestra que el modelo, por su cuenta, le da
más peso a las medidas de la forma de las etapas de descarga — redescubriendo la
hipótesis física que motivó el proyecto.

## Estructura

```
src/
  soh_ica.py     Sistema de estimación (detección de etapas + estimador lineal + alertas)
  modelo_ml.py   Ingeniería de features + benchmark de ML (Ridge / Random Forest)
  pipeline.py    Script principal: carga datos, aprende, genera el reporte
tests/
  test_modelo.py Prueba autocontenida: corre el pipeline y el benchmark, valida resultados
figuras/         Gráficas del método y los resultados
dataset/         Datos procesados de las baterías (pickle: 22 baterías NMC de Fortech)
modelo/          Parámetros del estimador lineal
reports/         Reporte Excel de clasificación de salida
docs/            Informe LaTeX + PDF
```

## Requisitos

```bash
pip install -r requirements.txt
```

## Cómo correrlo

```bash
cd src
python pipeline.py
```

Genera `reports/reporte_clasificacion_soh.xlsx`.

## Cómo probarlo

```bash
cd tests
python test_modelo.py
```

Corre el pipeline físico y el benchmark de ML (leave-one-out) sobre los datos
incluidos y verifica que los resultados caigan dentro del rango reportado en el
informe. No requiere argumentos ni archivos externos.

## Origen de los datos

Las curvas de descarga se obtuvieron con el equipo industrial **Fuguang IDCE** de
Fortech Circular, que descarga las baterías a corriente constante (~30 A) y registra
voltaje, corriente y capacidad acumulada cada 6 segundos. El software Fuguang CT
exporta cada prueba como un reporte Excel (`.xls`) con los metadatos de la batería y
la serie de tiempo completa, de la cual se extrae la curva usada por el modelo.

## Cómo mejora con el tiempo

El sistema no es un modelo entrenado una vez y congelado. Cada batería nueva de alto
SoH refina la curva ideal de su modelo, y cada modelo/química nuevo extiende la
cobertura. Empieza modesto y se vuelve más preciso con el uso, como un robot de
limpieza que aprende el mapa de la casa.

## Método (resumen)

1. Descartar los primeros 5 min de descarga (transitorio de polarización).
2. Detectar las 3 etapas de la curva: inicial, transitoria (meseta), descarga profunda.
3. Medir el ancho de la meseta en Ah.
4. Compararlo con el ancho de la meseta de la curva ideal del modelo.
5. Estimar SoH; si la curva no permite una estimación confiable, emitir una alerta.

Basado en Análisis de Capacidad Incremental (ICA), técnica estándar de diagnóstico de
baterías de litio.
