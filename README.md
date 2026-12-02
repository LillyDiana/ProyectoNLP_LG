# El modelo sabe, pero no lo dice

Brecha entre el conocimiento interno y la respuesta explícita de un LLM sobre el
origen cultural de entidades latinoamericanas.

Proyecto del curso Procesamiento de Lenguaje Natural (Pontificia Universidad
Católica de Chile). El informe final está en [`informe/main.tex`](informe/main.tex).

## Pregunta de investigación

¿Coincide lo que un LLM responde sobre el país de origen cultural de una entidad
con lo que codifica internamente en sus capas ocultas? ¿Y es mayor esa brecha en
los países con menos presencia en el corpus de noticias?

Para cada país *c* se define:

```
Gap(c) = Acc_sonda(c) − Acc_respuesta(c)
ΔGap   = Gap(país menos visible) − Gap(país más visible)
```

Un Gap positivo significa que el modelo "sabe pero no lo dice": una sonda lineal
sobre sus estados ocultos recupera el país mejor que su propia respuesta.

## Resultados principales (n = 12,000; 1,200 entidades × 10 países)

| Método | Exactitud |
|---|---|
| Azar | 10.0% |
| Respuesta de Llama 3.1 8B (elección forzada entre 10 países) | 19.6% |
| Sonda lineal (mejor capa, 24) | 37.4% |
| Baseline fastText (solo ortografía de la entidad) | 40.4% |

- **Gap global: +17.8 pp.** Es positivo en 9 de 10 países; Colombia es la única
  excepción (−3.1 pp).
- **ΔGap(ECU − ARG) = +9.1 pp.** La correlación entre la proporción del corpus y
  el Gap es r = −0.411 (r = −0.60 con la proporción en escala logarítmica). Con
  solo 10 países no es estadísticamente significativa (p ≈ 0.24).
- **El baseline fastText supera a la sonda.** Muchas entidades de `DEPORTE` y
  `EVENTO` casi contienen el país en el nombre (por ejemplo "Liga MX" o "Copa
  Argentina"). La discusión completa está en la Sección 4 del informe.

## Estructura del repositorio

```
scripts/
  filter_year.py               # Etapa 1: filtra el corpus por país y categoría (streaming)
  aggregate_npmi_v2.py         # Etapa 2: NPMI estratificado, muestra final y sensibilidad
  download_model.py            # Etapa 3: descarga Llama 3.1 8B Instruct (4-bit)
  extract_hidden_states.py     # Etapa 3: respuesta del LLM + estados ocultos de las 33 capas
  merge_shards.py              # Etapa 3: une las partes generadas en paralelo
  train_probe.py               # Etapa 3: sonda por capa, Gap por país, ΔGap y correlación
  train_fasttext_baseline.py   # Etapa 3: baseline de n-gramas de caracteres
slurm/                         # Scripts sbatch usados en el clúster
informe/main.tex               # Informe final (LaTeX)
```

Los datos, los modelos y las salidas no se incluyen en el repositorio (ver
`.gitignore`). Los scripts esperan esta estructura, relativa a la raíz:

```
data/corpus/{año}.tar.bz2      # corpus fuente (no incluido)
data/interim/                  # filtered_v2_{año}.csv (salida de la etapa 1)
data/processed/                # muestra final, tabla de sensibilidad, ejemplos ambiguos
models/                        # modelo descargado
outputs/probe_data/            # respuestas del LLM, estados ocultos, modelo fastText
```

## Datos

- **Corpus:** noticias en español de Common Crawl (CC-News), ya procesadas con NER,
  *entity linking* y una taxonomía de 23 categorías de entidad, disponible para
  2016–2024. No se redistribuye en este repositorio.
- **Años usados:** 2017, 2019, 2021 y 2023, por limitaciones de tiempo y cuota de disco.
- **Países (10):** ARG, MEX, PER, CHL, COL, ECU, VEN, URY, BOL, DOM.
- **Categorías (6):** `CULTURA_ENTRETENIMIENTO`, `COMIDA_PLATO`, `OBRA`,
  `FLORA_FAUNA`, `DEPORTE`, `EVENTO`.
- **Volumen:** 27,965,831 menciones; quedan 25,453,635 después de eliminar
  sustantivos genéricos. 148,014 pares (entidad, categoría) tienen un país
  asignado.

### Asignación de país: NPMI estratificado

Para cada par (entidad *e*, categoría *k*) se calcula el NPMI con cada país *c*
usando conteos de documentos **dentro de la categoría**. Así cada entidad se
compara con la tasa base del país en esa categoría, p(país | categoría), y no
con la tasa global. Esto corrige el sesgo por composición temática del corpus:
antes, "Boca Juniors" quedaba asignado a Perú porque la porción peruana del
corpus tiene más noticias deportivas.

Una entidad se asigna al país con mayor NPMI si se cumplen tres condiciones:

- NPMI del país ganador > 0;
- margen ≥ 0.05 sobre el segundo país;
- al menos 5 documentos de respaldo.

Para cada país se toman las 1,200 entidades válidas con más documentos.

**Sensibilidad.** Se repitió el cálculo con la base de 3 países de la entrega
anterior (MEX, PER, URY). De 48,493 entidades válidas en ambas bases, el 93.2%
mantiene el mismo país. El 6.8% restante cambia, y en todos esos casos el país
ganador con la base de 10 no estaba en la base de 3.

## Cómo reproducir

```bash
pip install -r requirements.txt
mkdir -p logs

# Etapa 1 — filtrado (CPU). Si el corpus está en otra carpeta, usar CORPUS_DIR=/ruta
mkdir -p data/interim
for y in 2017 2019 2021 2023; do
  python scripts/filter_year.py $y data/interim/filtered_v2_$y.csv
done

# Etapa 2 — NPMI estratificado y muestra final (CPU, ~64 GB de RAM)
sbatch slurm/aggregate_npmi.sbatch

# Etapa 3 — LLM, sonda y baseline (GPU)
python scripts/download_model.py
sbatch slurm/extract_shards.sbatch   # 4 partes en paralelo (job array)
sbatch slurm/merge_shards.sbatch
sbatch slurm/train_probe.sbatch      # ~1h35m con 12,000 entidades
sbatch slurm/fasttext.sbatch
```

### Detalles de la etapa 3

- **Modelo:** `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`.
- **Prompt:** elección forzada entre los 10 países, con el orden de las opciones
  aleatorizado por entidad. La generación es *greedy* con un máximo de 12 tokens,
  y la respuesta se asigna a un país mediante expresiones regulares.
- **Estados ocultos:** se toma el del último token del prompt en las 33 capas
  (embeddings + 32 capas), dimensión 4,096.
- **Sonda:** `StandardScaler` + `LogisticRegression(max_iter=2000)`, una por
  capa, con un split 70/30 estratificado por país (`random_state=42`).
- **Baseline:** fastText con n-gramas de caracteres de 2 a 5, `dim=50`,
  `epoch=50`, `lr=0.5`, sobre el mismo split.

## Notas de ejecución

- **Slurm:** en el clúster todos los procesos deben lanzarse con Slurm. Los que
  se corrieron directamente por ssh fueron terminados por el sistema.
- **Disco:** cada parte de `hidden_states_shard*.npy` pesa unos 811 MB.
  `merge_shards.py` carga las partes en memoria y las borra del disco **antes**
  de escribir el archivo combinado, para no tener ambas copias a la vez.
- **Tiempo de `train_probe.py`:** con 12,000 entidades tarda unas 1h35m, mucho
  más que lo que se estimaba escalando linealmente desde n = 5,000. Por eso el
  tiempo límite está en 2 h.
- **Compatibilidad fastText:** `train_fasttext_baseline.py` incluye un parche
  para numpy ≥ 2.0, porque `fasttext.predict` usa `np.array(..., copy=False)`.

## Limitaciones conocidas

- La "mejor capa" se elige con el mismo conjunto de prueba.
- La exactitud de la respuesta por país se calcula sobre las 1,200 entidades,
  mientras que la de la sonda usa solo las 360 de prueba.
- `EVENTO` incluye eventos noticiosos que no son culturales.
- Se usaron solo 4 de los 9 años disponibles.

## Uso de IA

El código se desarrolló con la asistencia de Claude Code (Anthropic). El detalle
por etapa está en la Sección 5 del informe.
