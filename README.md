# Proyecto de Optimización

Selección del mejor subconjunto de variables con penalización L0 y pérdida MAE, resuelta
como programa lineal entero mixto y comparada contra una referencia exhaustiva.

## Datasets

| dataset | n | p | respuesta | ground truth | licencia |
|---|---|---|---|---|---|
| `synthetic` | 40 (configurable) | 12 (configurable) | `y` | sí | — |
| `diabetes` | 442 | 10 (55 con interacciones) | `y` | no | dominio público (Efron et al., 2004) |
| `prostate` | 97 | 8 | `lpsa` | no | GPL-2 (paquete ElemStatLearn), dato público |
| `parkinsons` | 5875 | 19 | `motor_UPDRS` | no | CC BY 4.0 (UCI ML Repository, id 189) |
| `riboflavin` | 71 | 4088 | `y` | no | GPL (paquete R `hdi`) |

El *ground truth* (soporte y coeficientes verdaderos) solo existe en el dataset sintético;
en los reales se desconoce, así que el reporte los marca con `-` en lugar de `no`.


## Ejecución de experimentos

```bash
pip install -r requirements.txt
python run_experiment.py --dataset <nombre> [opciones]
```

`<nombre>` puede ser `synthetic` (por defecto), `diabetes`, `prostate`, `parkinsons` o
`riboflavin`.

| opción | qué hace |
|---|---|
| `--dataset <nombre>` | de dónde salen las instancias |
| `--dataset-args KEY=VALUE` | opción extra del dataset, repetible (p. ej. `interactions=true` para `diabetes`) |
| `--k <n>` | tamaño del soporte elegido (por defecto 3) |
| `--cardinality {<=,==}` | si el soporte es de tamaño exacto o a lo sumo `k` |
| `--coupling {indicator,bigm}` | cómo se acoplan los coeficientes con el soporte |
| `--solver {all,gurobi,cplex,scipy,reference}` | qué solvers correr (por defecto `all`) |
| `--time-limit <s>` | presupuesto de tiempo por solver, en segundos (por defecto 120) |
| `--test-size <n>` | filas reservadas para prueba (por defecto 0) |
| `--docs <ruta>` | dónde escribir el informe (por defecto `extra/docs.txt`); `--no-write` no lo escribe |

```bash
# instancia sintética de 100 observaciones y 20 variables
python run_experiment.py --dataset synthetic --n 100 --p 20 --k 3

# dataset real con todos los solvers
python run_experiment.py --dataset diabetes --k 3

# caso de alta dimensionalidad (P >> N)
python run_experiment.py --dataset riboflavin --k 3 --time-limit 60

# solo la referencia exhaustiva, sin escribir el informe
python run_experiment.py --dataset parkinsons --solver reference --no-write
```
