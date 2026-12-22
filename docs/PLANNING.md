# PLANNING — RAG against the machine

> Plan de ejecución del proyecto completo, mandatory + los cinco bonus.
> Cada tarea tiene un criterio de aceptación verificable. No se pasa a la siguiente fase sin cerrar la anterior.
> Estado vivo: `docs/PROJECT_STATE.json`. Teoría: `docs/THEORY.md`. Subject: `docs/rag.md`. Próximos pasos: `docs/NEXT_STEPS.md`.
> Todos estos documentos viven en `docs/`; el `README.md` obligatorio está en la raíz del repositorio.

---

## Índice

0. [Cómo usar este plan](#0-cómo-usar-este-plan)
1. [Resumen ejecutivo y calendario](#1-resumen-ejecutivo-y-calendario)
2. [Mapa de dependencias](#2-mapa-de-dependencias)
3. [Fase 0 — Bootstrap y Common Instructions (Cap. V)](#3-fase-0--bootstrap-y-common-instructions-cap-v)
4. [Fase 1 — VI.1 Indexing the codebase](#4-fase-1--vi1-indexing-the-codebase)
5. [Fase 2 — VI.2 Retrieval](#5-fase-2--vi2-retrieval)
6. [Fase 3 — VI.3 Answer generation](#6-fase-3--vi3-answer-generation)
7. [Fase 4 — VI.4 Data Models](#7-fase-4--vi4-data-models)
8. [Fase 5 — VI.5 Output](#8-fase-5--vi5-output)
9. [Fase 6 — VI.6 Command-Line Interface](#9-fase-6--vi6-command-line-interface)
10. [Fase 7 — VI.7 End-to-end walkthrough](#10-fase-7--vi7-end-to-end-walkthrough)
11. [Fase 8 — VII Evaluation y performance](#11-fase-8--vii-evaluation-y-performance)
12. [Fase 9 — VIII README](#12-fase-9--viii-readme)
13. [Fase 10 — IX Bonus Part](#13-fase-10--ix-bonus-part)
14. [Fase 11 — X Submission, recode y defensa](#14-fase-11--x-submission-recode-y-defensa)
15. [Fase 12 — Hardening final](#15-fase-12--hardening-final)
16. [Calendario día a día](#16-calendario-día-a-día)
17. [Definition of Done](#17-definition-of-done)
18. [Dashboard de métricas](#18-dashboard-de-métricas)
19. [Comandos de referencia](#19-comandos-de-referencia)
20. [Riesgos y mitigaciones](#20-riesgos-y-mitigaciones)
21. [Recode drills y guion de defensa](#21-recode-drills-y-guion-de-defensa)
22. [Documentación de optimizaciones e ingesta web (solo diseño)](#22-documentación-de-optimizaciones-e-ingesta-web-solo-diseño)

---

## 0. Cómo usar este plan

### 0.1 Reglas

1. **Una tarea, un commit, un test.** Si una tarea no se puede verificar, se subdivide.
2. **Mandatory primero.** No se empieza un bonus hasta que el flujo VI.7 completo funcione con thresholds.
3. **Medir antes de optimizar.** Cada cambio de retrieval se evalúa con `evaluate` y, si es posible, con la moulinette.
4. **No romper el default.** Todo bonus va detrás de un flag; el comando sin flags debe seguir funcionando y pasando el mandatory.
5. **Actualizar `PROJECT_STATE.json`** al cerrar cada tarea importante.
6. **No hardcodear** paths, IDs, respuestas ni thresholds por pregunta.

### 0.2 Nomenclatura

- `[ ]` pendiente, `[~]` en curso, `[x]` hecho.
- Cada tarea: **Objetivo → Pasos → Aceptación → Test → Estimación**.
- Las estimaciones son para una persona con experiencia media; ajústalas.

### 0.3 Criterio de “terminado”

Una tarea está terminada cuando:

- el código está tipado y documentado,
- los tests relevantes pasan,
- `make lint` pasa,
- el criterio de aceptación se cumplió,
- `PROJECT_STATE.json` refleja el cambio.

---

## 1. Resumen ejecutivo y calendario

### 1.1 Esfuerzo estimado

| Bloque | Horas | Días |
|---|---|---|
| Bootstrap + Common Instructions | 4–6 | 0.5 |
| Modelos + chunkers + índice | 18–22 | 2.5 |
| Retrieval + tuning | 16–20 | 2 |
| Generación + CLI + outputs | 10–14 | 1.5 |
| End-to-end + evaluación + performance | 8–10 | 1 |
| README + hardening | 6–8 | 1 |
| Bonus 1–5 | 16–20 | 2 |
| Recode + defensa | 4–6 | 0.5 |
| **Total** | **82–106 h** | **11–13 días** |

Plan realista: **12 días de 6–8 h**. Si trabajas a tiempo completo, 8–10 días.

### 1.2 Hitos

| Hito | Criterio | Fecha objetivo |
|---|---|---|
| M0 — Repo limpio | `uv sync`, `make lint`, `make setup-data` funcionan | Día 1 |
| M1 — Índice | 13k chunks, <5 min, spans válidos | Día 3 |
| M2 — Retrieval | `search` y `search_dataset` funcionan, baseline medido | Día 5 |
| M3 — Mandatory verde | docs ≥80 %, code ≥50 %, moulinette válida | Día 7 |
| M4 — Respuestas | `answer` y `answer_dataset` grounded | Día 8 |
| M5 — README + edge cases | checklist completo | Día 9 |
| M6 — Bonus 1–2 | semantic + hybrid demostrables | Día 10 |
| M7 — Bonus 3–5 | incremental + cache + API | Día 11 |
| M8 — Defensa | demo de 8 min ensayada | Día 12 |

### 1.3 Orden de implementación

```text
Bootstrap
  └─> Modelos pydantic
        └─> Chunkers (Python, Markdown, texto)
              └─> Tokenizer
                    └─> BM25 + persistencia
                          └─> Retrieval single
                                └─> Retrieval batch
                                      └─> Evaluación + tuning
                                            └─> Generación
                                                  └─> CLI completa
                                                        └─> E2E + README + hardening
                                                              └─> Bonus 1 → 2 → 4 → 3 → 5
                                                                    └─> Recode + defensa
```

---

## 2. Mapa de dependencias

```text
[0] Bootstrap
 │
 ├── [4] Modelos pydantic ──────────────┐
 │                                      │
 ├── [1] Indexing                         │
 │    ├── 1.1 walker                      │
 │    ├── 1.2 offsets ────────────────────┤
 │    ├── 1.3 Chunk model                 │
 │    ├── 1.4-1.6 Python chunker          │
 │    ├── 1.7-1.8 Markdown chunker        │
 │    ├── 1.9 text chunker                │
 │    ├── 1.10 tokenizer                  │
 │    ├── 1.11 BM25 build                 │
 │    ├── 1.12 persistencia               │
 │    └── 1.13 CLI index                  │
 │                                        │
 ├── [2] Retrieval <──────────────────────┘
 │    ├── 2.1 BM25 search
 │    ├── 2.2 query tokenize
 │    ├── 2.3 top-k
 │    ├── 2.4 diversificación
 │    ├── 2.5 expansión
 │    └── 2.6-2.8 CLI/batch
 │
 ├── [8] Evaluación <── [2]
 │
 ├── [3] Generación <── [2] + [4]
 │
 ├── [6] CLI completa <── [1][2][3][5]
 │
 ├── [7] E2E <── [6]
 │
 └── [10] Bonus <── [7] mandatory verde
       ├── B1 semántico
       ├── B2 hybrid <── B1
       ├── B4 cache
       ├── B3 incremental
       └── B5 API
```

Regla: si una tarea bloquea a tres o más, hazla primero aunque sea aburrida (offsets, modelos, persistencia).

---

## 3. Fase 0 — Bootstrap y Common Instructions (Cap. V)

### 0.1 Liberar disco y verificar entorno

- [x] **Objetivo:** asegurar que hay espacio para torch + modelo + imágenes.
- **Pasos:** `df -h`, `docker system df`, borrar caches viejas, imágenes no usadas, `.venv` viejos.
- **Aceptación:** ≥ 8 GB libres (ideal 15 GB).
- **Test:** `df -h .` y `docker system df`.
- **Estimación:** 20 min.

> Estado actual: ~110 GB libres. **Resuelto**, ya no es bloqueante. La imagen CPU ocupa 3.11 GB y el cache de Hugging Face cabe sin problema.

### 0.2 Crear el layout de datos

- [x] **Objetivo:** reproducir el layout exigido por VI.7.1.
- **Pasos:**
  ```bash
  make setup-data   # idempotente, copia corpus y los 4 JSON públicos
  ```
- **Aceptación:** `data/raw/vllm-0.10.1` tiene 2585 archivos regulares; los 4 JSON están en `data/datasets/`.
- **Test:** `find data/raw/vllm-0.10.1 -type f | wc -l` y `ls data/datasets/*/`.
- **Estimación:** 15 min.

> Estado actual: **hecho** (`make setup-data` verificado: 2585 archivos, ~26 MB).

### 0.3 `pyproject.toml` + `uv.lock`

- [x] **Objetivo:** dependencias completas y reproducibles.
- **Pasos:** revisar `pyproject.toml`; regenerar el lock dentro del contenedor con `make lock` si cambia una dependencia.
- **Aceptación:** `uv.lock` existe y la imagen construye con `--frozen`; imports de torch/transformers/fastapi funcionan dentro del contenedor.
- **Test:**
  ```bash
  make run ARGS="version"
  make shell   # dentro: uv run python -c "import torch, transformers, pydantic, fire, tqdm, fastapi; print('ok')"
  ```
- **Estimación:** 30–60 min (descarga).

> Estado actual: **hecho**. `make install`, `make lint` y `make test` funcionan; el host no necesita `uv` ni Python.

### 0.4 Dependencias de desarrollo

- [x] **Objetivo:** flake8, mypy, pytest, build.
- **Pasos:** verificar `[dependency-groups].dev`; todo se ejecuta dentro de la imagen.
- **Aceptación:** `make lint` y `make test` funcionan.
- **Test:** `make lint && make test`.
- **Estimación:** 10 min.

### 0.5 `.gitignore` y `.dockerignore`

- [x] **Objetivo:** no commitear datos, modelos, caches ni outputs.
- **Pasos:** verificar que `data/raw/`, `data/processed/`, `data/output/`, `data/datasets/`, `.venv/`, caches y binarios están ignorados.
- **Aceptación:** `git status` no muestra `data/raw/`, `data/processed/` ni `.venv/`.
- **Test:** `git status --short`.
- **Estimación:** 10 min.

### 0.6 Dockerfile

- [x] **Objetivo:** imagen CPU reproducible, no-root, con caches.
- **Pasos:** revisar el Dockerfile; `make docker-build`.
- **Aceptación:** build OK; `make run ARGS="version"` OK; UID/GID del host respetados.
- **Test:** `make docker-build` y `make run ARGS="version"`.
- **Estimación:** 45–90 min (descarga/build).

> Estado actual: **hecho**. Imagen `rag-against-the-machine:latest` (3.11 GB) con torch 2.14.1+cpu y usuario con UID/GID 1000.

### 0.7 Makefile

- [x] **Objetivo:** reglas obligatorias + utilidades, todo dentro de Docker.
- **Pasos:** revisar targets `install`, `run`, `debug`, `clean`, `lint`, `lint-strict`, `test`, `setup-data`; probar `make help`.
- **Aceptación:** el host solo necesita `make` y `docker`; `make install`, `make lint` y `make clean` funcionan.
- **Test:** `make help`, `make run ARGS="--help"`.
- **Estimación:** 20 min.

> Estado actual: **hecho**. El Makefile es 100% container-only y añade `index`, `stats`, `show-chunk`, `test-index` y `test-bonus`.

### 0.8 `src/` esqueleto

- [x] **Objetivo:** paquete importable y CLI mínima.
- **Pasos:** `src/__init__.py`, `src/__main__.py`, `src/cli.py` con `fire.Fire`.
- **Aceptación:** `make run ARGS="--help"` muestra ayuda sin traceback.
- **Test:** `make run ARGS="--help"`.
- **Estimación:** 20 min.

> Estado actual: **hecho**, con la estructura completa por módulos (solo docstrings por ahora).

### 0.9 `AGENTS.md` + `PROJECT_STATE.json`

- [x] **Objetivo:** reanudación automática entre sesiones.
- **Pasos:** ambos viven en `docs/`; verificar que el JSON parsea.
- **Aceptación:** `python -m json.tool docs/PROJECT_STATE.json` OK.
- **Test:** comando anterior.
- **Estimación:** 5 min.

### 0.10 Fixtures de test

- [ ] **Objetivo:** corpus pequeño y controlado para tests.
- **Pasos:** crear `tests/fixtures/corpus/` con:
  - `docs/feature.md` (headings, fences, tabla),
  - `vllm/module.py` (funciones, clase, decorador, constante),
  - `broken.py` (sintaxis inválida),
  - `unicode.md` (acentos, emoji),
  - `empty.md`,
  - `long_line.py` (línea > 2000).
- **Aceptación:** los fixtures existen y son pequeños (< 20 KB total).
- **Test:** `pytest tests/test_fixtures.py` (smoke).
- **Estimación:** 20 min.

> Estado actual: existe `tests/fixtures/README.md` con el contrato; los archivos se crean al implementar los chunkers.

### 0.11 Smoke test de Common Instructions

- [x] **Objetivo:** verificar flake8/mypy/pytest desde el minuto cero.
- **Pasos:** `make lint`, `make test`.
- **Aceptación:** todo verde.
- **Test:** `make lint && make test`.
- **Estimación:** 20 min.

> Estado actual: **hecho** (luego de mover los docs se re-verifica; `make lint` pasa con 61 archivos y `make test` con 10 tests).

---

## 4. Fase 1 — VI.1 Indexing the codebase

> Requisito: indexar el corpus en ≤ 5 min, con chunking Python y Markdown/texto, y persistir el índice.

### 1.0 Guía paso a paso sin tecnicismos (qué clases crear, en qué archivo y por qué)

> Esta sección es la versión explicada para empezar a programar. No es código: es el orden de trabajo y el papel de cada pieza.

**La idea en una frase.** Indexar es como preparar los ficheros de una biblioteca: primero se decide qué trozos de texto merecen una ficha, luego se anota en cada ficha de qué palabras habla y dónde está exactamente ese trozo, y al final se guardan todas las fichas ordenadas para poder buscar rápido después.

#### Paso 1 — Preparar las herramientas de texto

**Archivos:** `src/utils/io.py` y `src/utils/text.py`.

No son clases, son funciones pequeñas que usarán todos los demás pasos:

- leer un archivo siempre igual, como texto y sin romperse con caracteres raros;
- saber en qué posición empieza cada línea;
- convertir las posiciones que da el analizador de Python a posiciones reales dentro del texto;
- recortar un rango para que nunca se salga del archivo ni supere el límite de tamaño.

**Por qué primero:** si estas posiciones están mal, todo lo demás estará mal. Es la base que hace que un resultado diga exactamente “estas líneas de este archivo”.

**Cómo saber que está bien:** los tests de `tests/test_offsets.py` deben reconstruir el texto original con acentos, emojis, saltos de línea de Windows y archivos vacíos.

#### Paso 2 — Crear la clase `Chunk`

**Archivo:** `src/chunking/base.py`.

`Chunk` representa un trozo de un archivo. Debe guardar:

- de qué archivo sale;
- dónde empieza y dónde termina dentro de ese archivo;
- el texto de ese trozo;
- de qué tipo es (Python, Markdown o texto normal);
- opcionalmente, el nombre de la función o clase y la ruta de apartados del documento;
- un identificador estable, para que el mismo trozo tenga siempre el mismo nombre.

**Qué debe comprobar al construirse:** que el inicio es menor que el final, que el final no se pasa del tamaño del archivo y que el trozo no supera `max_chunk_size`. Si algo no cuadra, debe dar un error claro en lugar de guardar datos inválidos.

**Por qué:** es el contrato central. Los trozos son lo único que se guarda y lo único que luego se devuelve como fuente.

#### Paso 3 — Crear la clase `CorpusWalker`

**Archivo:** `src/indexing/walker.py`.

Su única misión es recorrer la carpeta del corpus y devolver una lista ordenada de archivos que se pueden leer como texto. Debe saltarse imágenes, binarios, `.git`, entornos virtuales y cachés. Para cada archivo devuelve su ruta lógica (la que empieza por `data/raw/vllm-0.10.1/`), su ruta real y su tamaño.

**Por qué:** si el recorrido no es ordenado, dos ejecuciones producen índices distintos y los tests se vuelven impredecibles. Además, la ruta lógica es parte de la salida que corrige la moulinette y no se puede cambiar.

**Cómo saber que está bien:** `tests/test_walker.py`, incluyendo el recuento real de 2585 archivos.

#### Paso 4 — Crear los tres chunkers

**Archivos:** `src/chunking/python_chunker.py`, `src/chunking/markdown_chunker.py` y `src/chunking/text_chunker.py`.

Son tres formas distintas de cortar, y por eso el subject exige al menos dos:

- `PythonChunker`: lee el archivo con el analizador de Python y corta por imports, constantes, funciones y clases. Si una clase es enorme, la parte por métodos; si una función es enorme, por bloques de instrucciones; si una línea es gigante, por caracteres. Si el archivo no es Python válido, corta por líneas en vez de rendirse.
- `MarkdownChunker`: corta por títulos, párrafos, listas y tablas. Debe ignorar los `#` que están dentro de bloques de código. Guarda la “ruta de títulos” (por ejemplo “Serving > OpenAI”) solo para mejorar la búsqueda, sin cambiar el texto original.
- `TextChunker`: es el comodín para `.txt`, `.yaml`, `.json`, `.sh`, `.cu`, `.h`, etc. Archivos pequeños enteros; archivos grandes por ventanas de líneas con un poco de solape.

**Por qué tres:** el código, la documentación y los archivos de configuración tienen estructuras distintas. Cortarlos igual empeora la búsqueda.

**Cómo saber que está bien:** cada chunker tiene su test y todos deben cumplir que ningún trozo pasa de 2000 caracteres y que el rango reconstruye exactamente el texto guardado.

#### Paso 5 — Crear la clase `Tokenizer`

**Archivo:** `src/indexing/tokenizer.py`.

Convierte un texto en la lista de palabras que se usarán para buscar. Debe entender nombres de programación: `trust_remote_code` también produce `trust`, `remote` y `code`; `Qwen3ForCausalLM` produce partes útiles; los números y las rutas también cuentan. Quita palabras vacías del inglés (“the”, “of”…) pero nunca destruye identificadores.

**Por qué:** la misma función debe usarse al indexar y al buscar. Si una usa una regla y la otra usa otra, las puntuaciones no significan nada.

**Cómo saber que está bien:** `tests/test_tokenizer.py` con una tabla de casos reales del corpus.

#### Paso 6 — Crear la clase `BM25Index`

**Archivo:** `src/indexing/lexical.py`.

Es el “buscador” matemático. Para cada palabra guarda en qué trozos aparece y cuántas veces. También guarda cuántos trozos hay, la longitud media y un peso que hace que las palabras raras valgan más que las comunes. Con eso puede puntuar una pregunta y ordenar los trozos de más a menos relevante.

Debe guardar los parámetros `k1` y `b` para que el índice se pueda cargar y usar exactamente igual que cuando se construyó. No se usa una librería externa de BM25: se implementa aquí para controlar el tokenizer, los pesos y la persistencia.

**Por qué:** es el corazón del mandatory. El subject exige TF-IDF o BM25 implementado por nosotros. El scoring de `search` se vectoriza con NumPy para acumular todos los postings de un término en un array, sin cambiar el formato persistido ni los scores.

**Cómo saber que está bien:** `tests/test_bm25.py` compara las puntuaciones con un cálculo hecho a mano sobre un corpus diminuto.

#### Paso 7 — Crear la clase `IndexStore`

**Archivo:** `src/indexing/store.py`. **Estado:** terminado y en verde. La implementación se reparte en `constants.py`, `validation.py`, `hashing.py`, `artifacts.py` y `manifest.py`; `store.py` conserva la API pública y el swap atómico. Ningún módulo supera las 500 líneas.

Se encarga de guardar y cargar el índice:

- `chunks.jsonl`: un trozo por línea, con su ruta y su rango exactos;
- `bm25.json.gz`: los datos del buscador BM25, en JSON comprimido con gzip;
- `manifest.json`: versión del formato, parámetros usados, número de trozos, huellas SHA-256 por archivo, checksums de los artefactos, fingerprint global y estadísticas.

Debe escribir primero en un directorio temporal y luego intercambiarlo con su sitio final, guardando el índice anterior como respaldo por si el intercambio falla. El manifest se escribe el último: es la marca de que la generación está completa. Al cargar, comprueba que el índice existe, que la versión coincide, que los tamaños y checksums de los artefactos son correctos, que el número de trozos es coherente y que el fingerprint se puede recalcular desde el manifest; si algo no cuadra, explica qué pasa sin enseñar un error técnico gigante.

**Por qué:** sin un guardado fiable no se puede separar “indexar” de “buscar”, y el evaluador espera que el índice se cree una vez y se reutilice.

**Decisión de formato (D015):** se midieron JSON plano, JSON gzip y pickle sobre el corpus local (26.944 chunks, índice BM25 de 20,27 MB en JSON plano). Gzip nivel 1 ocupa 6,84 MB y tarda 1,12 s; nivel 6 ocupa 5,77 MB y tarda 3,86 s; nivel 9 ocupa 5,72 MB y tarda 20,46 s. Pickle ocupa 17,19 MB y no aporta velocidad de carga frente a gzip. Se elige `bm25.json.gz` con nivel 1: el índice se escribe una vez y se lee muchas, así que ahorrar ~2,7 s en cada guardado importa más que ~1 MB de disco, y sigue siendo portable y auditable.

**Decisión de fingerprint (D016):** SHA-256 sobre un JSON canónico con los hashes de contenido por archivo ordenados más `format_version`, `chunker_version`, `max_chunk_size`, `k1`, `b` y la configuración del tokenizer (versión, digest de stopwords y opciones de stemming). No incluye `created_at`: reindexar el mismo corpus con la misma configuración produce el mismo fingerprint, lo que lo hace válido como clave de caché, base del indexado incremental y dato de `/health`.

**Cómo saber que está bien:** `tests/test_store.py` cubre round-trip exacto de chunks, postings y manifest; layout; hashes y tamaños por archivo; fingerprint estable/cambiante; índice vacío; fallo antes y durante el swap; recuperación de backup; manifest corrupto o truncado; versión no soportada; fingerprint, `n_chunks`, `n_files`, checksum, gzip y parámetros BM25 incoherentes.

#### Paso 8 — Crear la clase `Indexer`

> **Tutorial extendido:** firmas, imports, contratos, tests y errores en
> [`TUTORIAL_STEP8_9.md`](TUTORIAL_STEP8_9.md).

**Archivo:** `src/indexing/indexer.py`.

**Estado:** terminado. `Indexer` y `IndexResult` implementados; 13 casos en `tests/test_indexer.py` cubren generación, spans, determinismo, equivalencia secuencial/paralela, ranking, validación y corpus ausente/vacío.

Es el director del proceso. No hace el trabajo fino: pide a `prepare_corpus` los chunks, los conteos de términos y las huellas de cada archivo; construye el `BM25Index` con `build_from_counts` y lo entrega al `IndexStore`. Muestra barras de progreso con `tqdm` y al final imprime cuántos archivos, cuántos trozos y cuánto tiempo ha tardado.

**Por qué:** tener un solo director evita que la CLI se llene de lógica y permite probar el proceso completo con un corpus pequeño. El pipeline medido de extremo a extremo tarda **~15 s** en el corpus completo (26.948 chunks en Docker), y la ejecución real de cierre midió **2,31 s** con caché caliente, muy por debajo del límite obligatorio de 5 minutos.

**Cómo implementarlo, paso a paso y sin tecnicismos:**

1. **Recibir la petición.** `Indexer(corpus_dir, index_dir, max_chunk_size=2000, workers=None)` guarda de dónde leer y dónde escribir. Valida que `max_chunk_size` esté entre 1 y 2000; si no, lanza un error claro antes de tocar nada.
2. **Preparar las reglas.** Crea un `Tokenizer` con la configuración por defecto. Ese mismo tokenizer se usará al buscar, y su configuración entra en el fingerprint del índice.
3. **Leer y cortar el corpus una sola vez.** Llama a `prepare_corpus(corpus_dir, tokenizer, max_chunk_size=..., workers=...)`. Devuelve tres cosas alineadas: la lista de trozos, la frecuencia de términos de cada trozo y el hash de cada archivo. Los trozos salen siempre en el mismo orden, así que el índice es determinista.
4. **Construir el buscador.** Crea `BM25Index()` y llama a `build_from_counts(prepared.term_counts)`. No hace falta volver a tokenizar: los conteos ya vienen de la etapa anterior.
5. **Guardar la generación.** Llama a `IndexStore(index_dir).save(chunks=prepared.chunks, bm25=bm25, files=prepared.files, tokenizer_config=tokenizer.config())`. El guardado es atómico: si algo falla, el índice anterior sigue intacto.
6. **Informar.** Devuelve un resumen con `n_files`, `n_chunks`, `elapsed_seconds` y el `manifest` para que la CLI lo imprima. No imprimir dentro del `Indexer` salvo los mensajes de progreso: así se puede probar sin capturar stdout.
7. **Fallar bien.** Si el corpus no existe, está vacío o no contiene archivos indexables, lanza `FileNotFoundError` o `ValueError` con una instrucción accionable. Nunca dejes un índice a medias ni un traceback sin contexto.
8. **Probar con un corpus diminuto.** En `tests/test_indexer.py`, crea dos o tres archivos temporales, indexa, carga con `IndexStore.load()` y comprueba que los spans, los chunks y el ranking de una query coinciden con los esperados. Añade un caso de corpus vacío y otro de `max_chunk_size` inválido.

#### Paso 9 — Conectar la línea de comandos

**Archivo:** `src/cli.py`.

**Estado:** terminado. `index`, `stats` y `show_chunk` están implementados y cubiertos por `tests/test_cli.py`; `inspect_chunks` se conserva.

Añadir tres métodos a `RagCLI`:

- `index(max_chunk_size=2000, corpus_dir=..., index_dir=...)`: valida el tamaño, llama al `Indexer` y termina con un resumen.
- `stats()`: lee el índice y muestra archivos, trozos, longitud media y parámetros.
- `show_chunk(...)`: imprime el texto exacto de un trozo por su identificador o por archivo y posición.

**Por qué:** el subject exige que todo se pueda usar desde la terminal con Python Fire, y `make index` solo debe ser un envoltorio de ese comando.

#### Paso 10 — Crear `ChunkInspector`

**Archivo:** `src/indexing/inspection.py`.

Es una clase de solo lectura que usan `stats` y `show_chunk`. Sirve para depurar: comprobar que un trozo empieza y termina donde debe, ver los términos más frecuentes y confirmar que las rutas son las correctas. Nunca modifica el índice.

**Estado:** terminado. La vista previa (`inspect_chunks`) construye chunks y BM25 en memoria; `stats` y `show_chunk` trabajan sobre el índice persistido mediante `format_stored_index_summary`, `find_chunk` y `format_chunk_detail`, sin modificar nada.

#### Orden recomendado y comprobaciones

| Orden | Qué implementar | Archivo | Comprobación |
|---|---|---|---|
| 1 | Lectura, offsets y ventanas | `src/utils/io.py`, `src/utils/text.py` | `make test-index` (offsets) |
| 2 | Modelo `Chunk` | `src/chunking/base.py` | `tests/test_chunk.py` |
| 3 | Recorrido del corpus | `src/indexing/walker.py` | `tests/test_walker.py` (2585 archivos) |
| 4 | Chunker de Python | `src/chunking/python_chunker.py` | `tests/test_python_chunker.py` |
| 5 | Chunker de Markdown | `src/chunking/markdown_chunker.py` | `tests/test_markdown_chunker.py` |
| 6 | Chunker de texto | `src/chunking/text_chunker.py` | `tests/test_text_chunker.py` |
| 7 | Tokenizer | `src/indexing/tokenizer.py` | `tests/test_tokenizer.py` |
| 8 | BM25 | `src/indexing/lexical.py` | `tests/test_bm25.py` |
| 9 | Guardado y carga | `src/indexing/store.py` + `manifest.py`, `artifacts.py` | `tests/test_store.py` |
| 10 | Director del proceso | `src/indexing/indexer.py` | `tests/test_indexer.py` |
| 11 | Comandos `index`, `stats`, `show_chunk` | `src/cli.py` | `make index` y `make stats` |
| 12 | Inspección y vista previa | `src/indexing/inspection.py` | `tests/test_inspect.py` |

**Regla de oro:** no se pasa al paso siguiente sin que el anterior tenga su test en verde. Si un test falla por los offsets, no se arregla “más tarde” en el retrieval: se arregla ahí mismo.

**Cuándo se considera terminada la Fase 1:** `make index` crea `data/processed/` en menos de 5 minutos, `make stats` muestra números coherentes, `make show-chunk` devuelve el texto exacto y todos los trozos cumplen `last - first <= 2000`.

### 1.1 Corpus walker

- [ ] **Objetivo:** recorrer `data/raw` de forma determinista y filtrar extensiones.
- **Pasos:**
  - `Path(corpus_dir).rglob("*")`, ordenar por path.
  - Filtrar archivos y extensiones permitidas.
  - Ignorar `.git`, `__pycache__`, `.venv`, binarios, imágenes.
  - Devolver `(path, rel_path, size)`.
- **Aceptación:** 2585 archivos regulares detectados (recuento real verificado); ningún binario; orden estable.
- **Test:** `tests/test_walker.py` con fixtures y conteo real.
- **Estimación:** 45 min.

### 1.2 Utilidades de offsets y lectura

- [ ] **Objetivo:** leer texto y calcular posiciones de línea/carácter de forma consistente.
- **Pasos:**
  - `read_text(path) -> str` con `encoding="utf-8", errors="replace"`.
  - `line_starts(text) -> list[int]` con `keepends=True`.
  - `ast_col_to_char(line, byte_col)`.
  - `clamp_span(text, first, last, max_size)`.
- **Aceptación:** tests con ASCII, acentos, emoji, CRLF, archivo vacío.
- **Test:** `tests/test_offsets.py`.
- **Estimación:** 45 min.

### 1.3 Modelo `Chunk` y validación

- [ ] **Objetivo:** representar un chunk con invariantes.
- **Pasos:**
  - `@dataclass(frozen=True)` o pydantic interno.
  - Campos: `chunk_id`, `file_path`, `first`, `last`, `text`, `lang`, `symbol`, `breadcrumb`, `tf`, `length`.
  - `__post_init__` valida `0 <= first < last`, `last - first <= max_chunk_size`, `text == original[first:last]` (si se pasa el original).
  - `chunk_id` estable por hash.
- **Aceptación:** construir un chunk inválido lanza `ValueError`.
- **Test:** `tests/test_chunk.py`.
- **Estimación:** 30 min.

### 1.4 AST → offsets

- [ ] **Objetivo:** convertir posiciones de `ast` a índices de carácter.
- **Pasos:**
  - `pos_to_char(text, line_starts, lineno, byte_col)`.
  - Test con un archivo con un comentario acentuado antes de una función.
  - Verificar que `text[start:end]` empieza en `def`/`class`/`@`.
- **Aceptación:** offsets correctos en archivos Unicode.
- **Test:** `tests/test_ast_offsets.py`.
- **Estimación:** 45 min.

### 1.5 Python chunker: nodos principales

- [x] **Objetivo:** chunking por funciones, clases, imports y constantes.
- **Pasos:**
  - `ast.parse(text)`.
  - Recorrer `tree.body`.
  - Calcular spans con decoradores.
  - Emitir chunks ≤ `max_chunk_size`.
  - Agrupar nodos pequeños consecutivos.
  - Adjuntar al siguiente bloque el contexto no blanco: cabecera del módulo, comentarios entre definiciones y comentario inline de la línea del nodo.
- **Aceptación:** un archivo de fixture produce chunks que empiezan en `def`/`class` o en el comentario que los documenta, y no superan 2000 caracteres.
- **Estado:** implementado. Los huecos de cobertura del corpus bajaron de 1.642 archivos a 20 (BOM/whitespace inicial y un newline final).
- **Test:** `tests/test_python_chunker.py`.
- **Estimación:** 2 h.

### 1.6 Python chunker: oversize y fallback

- [x] **Objetivo:** no perder archivos grandes o inválidos.
- **Pasos:**
  - Clase enorme → métodos por separado + cabecera.
  - Función enorme → statements agrupados.
  - Línea enorme → ventana de caracteres.
  - `SyntaxError` → ventana de líneas con overlap 120.
  - Validar todos los spans.
- **Aceptación:** ningún chunk > 2000; archivo inválido produce chunks; no crash.
- **Estado:** implementado dentro de `src/chunking/python_chunker.py`.
- **Test:** fixtures `broken.py`, `long_line.py`; property test.
- **Estimación:** 1.5 h.

### 1.7 Markdown chunker: parser de estructura

- [ ] **Objetivo:** detectar headings y fences correctamente.
- **Pasos:**
  - Front matter.
  - Headings `#` a `######` fuera de fences.
  - Breadcrumb de headings.
  - Fences ``` y ~~~.
- **Aceptación:** un `#` dentro de un fence no se detecta como heading.
- **Test:** `tests/test_markdown_parser.py`.
- **Estimación:** 1.5 h.

### 1.8 Markdown chunker: empaquetado

- [ ] **Objetivo:** chunks por sección/párrafo ≤ 2000.
- **Pasos:**
  - Sección ≤ max → un chunk.
  - Sección grande → párrafos/listas/tablas agrupados.
  - Párrafo > max → ventana.
  - Breadcrumb en `search_text`, no en el span.
- **Aceptación:** chunks cubren ≥ 90 % del archivo; spans exactos; headings incluidos.
- **Test:** `tests/test_markdown_chunker.py` + golden.
- **Estimación:** 2 h.

### 1.9 Text/config chunker

- [x] **Objetivo:** cubrir `.txt`, `.rst`, `.yaml`, `.toml`, `.json`, `.sh`, `.cu`, `.h`, etc.
- **Pasos:**
  - Archivo ≤ max → un chunk.
  - Si no, empaquetar párrafos completos (runs de líneas no vacías) hasta `max_chunk_size`.
  - Párrafo > max → ventana por líneas con overlap 120.
  - JSON minificado → ventana de caracteres.
  - Extensiones no soportadas → skip con log.
- **Aceptación:** archivos de fixture se indexan; binarios se ignoran; los párrafos no se parten si caben.
- **Estado:** implementado. El empaquetado por párrafos sustituyó las ventanas ciegas; los separadores en blanco no se indexan.
- **Test:** `tests/test_text_chunker.py`.
- **Estimación:** 45 min.

### 1.10 Tokenizer code-aware

- [x] **Objetivo:** tokens que preservan identificadores y capturan partes.
- **Pasos:**
  - NFKC, lower.
  - Regex de identificadores/números.
  - Split snake_case/camelCase/kebab.
  - Token completo + partes.
  - Stopwords naturales.
  - Stemming ligero opcional.
  - Tokens de path/símbolo/breadcrumb.
- **Aceptación:** `trust_remote_code`, `Qwen3ForCausalLM`, `FP8_MIN` producen tokens esperados.
- **Test:** `tests/test_tokenizer.py` (26 tests, todos en verde).
- **Estimación:** 1.5 h.

> Estado actual: **terminado y verificado**. `Tokenizer` implementa el contrato completo y los 26 tests pasan.

**Contrato de la clase `Tokenizer`:**

```python
class Tokenizer:
    DEFAULT_STOPWORDS: ClassVar[frozenset[str]]
    stopwords: frozenset[str]
    use_stemming: bool
    min_stem_length: int

    def __init__(
        self,
        *,
        stopwords: Iterable[str] | None = None,
        use_stemming: bool = False,
        min_stem_length: int = 6,
    ) -> None: ...

    def tokenize(self, text: str) -> list[str]: ...
    def tokenize_query(self, text: str) -> list[str]: ...
    def tokenize_chunk(self, chunk: Chunk) -> list[str]: ...
    @staticmethod
    def split_identifier(token: str) -> list[str]: ...
```

- `__init__`: guarda `stopwords` (las de por defecto más las extra), `use_stemming` y `min_stem_length`; valida que `min_stem_length >= 1`.
- `tokenize`: normaliza NFKC, extrae identificadores/números, conserva el token completo y sus partes, elimina stopwords y devuelve una lista con duplicados para que BM25 calcule `tf`.
- `tokenize_query`: usa el mismo núcleo y deduplica preservando el orden de aparición.
- `tokenize_chunk`: tokeniza `chunk.search_text` para incluir cuerpo, ruta, símbolo y breadcrumb.
- `split_identifier`: separa `snake_case`, `camelCase` y `kebab-case`; devuelve las partes en minúsculas sin filtrar stopwords.

### 1.11 Construcción del índice BM25

- [x] **Objetivo:** postings, df, doc_lengths, avgdl.
- **Pasos:**
  - `Counter` por chunk.
  - `postings[term].append((idx, tf))`.
  - `df[term] += 1`.
  - `avgdl`.
  - Precalcular IDF.
  - Guardar `k1`, `b`, `fingerprint`.
- **Aceptación:** índice construido sobre fixtures; scores BM25 correctos vs cálculo manual.
- **Implementado:** `BM25Index` en `src/indexing/lexical.py`, exportado desde `src.indexing`; `k1`/`b` viven en la instancia y se serializan con `to_dict`/`from_dict` para que el manifest los persista en el paso 1.12. `search` usa NumPy: cachea cada posting list como arrays de índices y frecuencias, acumula los scores en un `ndarray` float64 y ordena con `np.lexsort` (score descendente, índice ascendente). `score()` conserva el camino escalar para depuración. Benchmark local con 199 preguntas: 28,4 s → 1,9 s (14,8x), rankings idénticos.
- **Test:** `tests/test_bm25.py` (61 casos).
- **Estimación:** 1.5 h.

### 1.12 Persistencia y manifest

- [x] **Objetivo:** guardar/cargar el índice de forma atómica y validada.
- **Pasos:**
  - `chunks.jsonl`, `bm25.json.gz`, `manifest.json`.
  - Escritura atómica (staging + swap con backup).
  - Manifest con versión, config, stats, hashes por archivo y checksums.
  - Carga con validación de versión, tamaños, checksums, `n_chunks`, fingerprint y parámetros BM25.
- **Aceptación:** guardar/cargar reproduce el mismo índice; un manifest corrupto da error claro.
- **Test:** `tests/test_store.py` (35 casos).
- **Implementado:** `IndexStore`, `IndexManifest`, `ArtifactInfo`, `FileFingerprint`, `LoadedIndex`, `hash_file`, `fingerprint_file` y `compute_fingerprint`, exportados desde `src.indexing`. La lógica vive en `src/indexing/store.py` (IndexStore y swap atómico), `manifest.py` (manifest, fingerprints y hashes), `artifacts.py` (filas de chunks, JSON canónico y gzip), `validation.py` (validadores), `hashing.py` (SHA-256) y `constants.py` (versiones y nombres). `atomic_write_bytes` añadido a `src/utils/io.py` para escribir el gzip de forma atómica. `Tokenizer.config()` y `TOKENIZER_VERSION` añadidos para que el fingerprint cubra los cambios de tokenización.
- **Estimación:** 2 h.

### 1.13 CLI `index`

- [x] **Objetivo:** `uv run python -m src index --max_chunk_size 2000`.
- **Pasos:**
  - Fire command.
  - tqdm en chunking y tokenizing.
  - Logs de resumen: archivos, chunks, tiempo.
  - Manejo de `corpus_dir`/`index_dir`.
  - Validar `max_chunk_size` (1..2000).
- **Aceptación:** indexa el corpus real; salida `Indexed N chunks under data/processed/`; < 5 min.
- **Test:** ejecución real + `tests/test_cli.py` con fixtures.
- **Implementado:** salida real en Docker (Python 3.12) `Indexed 26948 chunks from 2777 files under data/processed in 2.31s`; en Python 3.10 el mismo corpus da 26944 chunks. 11 casos de CLI cubren index/stats/show_chunk y errores.
- **Estimación:** 1.5 h.

### 1.14 Benchmark de indexación

- [x] **Objetivo:** medir y optimizar.
- **Pasos:**
  - Cronometrar walk, chunk, tokenize, build, save.
  - Perfilar con cProfile.
  - Optimizar el cuello.
  - Registrar tiempos en `PROJECT_STATE.json`.
- **Aceptación:** < 300 s; objetivo interno ~15 s sin embeddings.
- **Test:** 3 ejecuciones y media.
- **Implementado:** desglose conservador ~15–16 s (`prepare_corpus` 6,8–8,3 s, BM25 1,85–1,90 s, save 6,2 s); ejecución final real 2,31 s en Docker con caché caliente.
- **Estimación:** 1.5 h.

### 1.15 Tests de chunkers

- [x] **Objetivo:** invariantes y cobertura.
- **Pasos:**
  - Property test: spans válidos, tamaño, reconstrucción.
  - Golden files.
  - Unicode, CRLF, vacío, inválido, línea larga, fences.
- **Aceptación:** 100 % de los invariantes; sin falsos positivos.
- **Test:** `make test`.
- **Estimación:** 1.5 h.

### 1.16 Inspección del índice

- [x] **Objetivo:** poder depurar sin abrir binarios.
- **Pasos:**
  - Comando `stats` (nº archivos, chunks, avgdl, top terms).
  - Comando `show-chunk --chunk-id` o `--path --offset`.
- **Aceptación:** `stats` muestra datos coherentes; `show-chunk` imprime el texto y el span.
- **Test:** manual + test.
- **Implementado:** `stats` informa del manifest (incluido `n_files`) y de las estadísticas BM25; `show_chunk` acepta id o path+offset y `--raw`.
- **Estimación:** 45 min.

### Criterio de salida de Fase 1

- [x] Índice real generado en `data/processed/`.
- [x] `< 5 min`, objetivo interno `~15 s` (medido 2,31 s en Docker).
- [x] Todos los chunks ≤ 2000 y spans válidos.
- [x] Chunkers Python y Markdown distintos y testeados.
- [x] `index` maneja corpus vacío, `max_chunk_size` inválido y directorio inexistente sin traceback.

---

## 5. Fase 2 — VI.2 Retrieval

> Requisito: top-k sources, single y batch, ≥80 % docs / ≥50 % code recall@5.

### 2.1 `BM25.search`

- [ ] **Objetivo:** scoring y top-k correctos.
- **Pasos:**
  - Iterar posting lists de términos únicos.
  - Acumular scores.
  - IDF precalculado.
  - `heapq.nlargest`.
  - Desempate determinista.
- **Aceptación:** scores coinciden con cálculo manual en fixture; k=0 vacío.
- **Test:** `tests/test_bm25_search.py`.
- **Estimación:** 1 h.

### 2.2 Tokenización de query

- [ ] **Objetivo:** misma normalización que index, sin metadata.
- **Pasos:**
  - Reutilizar tokenizer.
  - Eliminar stopwords.
  - Preservar identificadores.
  - Query vacía → `[]`.
- **Aceptación:** queries con `_`, camelCase y Unicode funcionan.
- **Test:** `tests/test_query_tokenizer.py`.
- **Estimación:** 30 min.

### 2.3 Búsqueda single

- [ ] **Objetivo:** `search(query, k) -> list[MinimalSource]`.
- **Pasos:**
  - Cargar índice.
  - Tokenizar.
  - BM25.
  - Mapear a `MinimalSource`.
  - Validar spans.
- **Aceptación:** top-k ordenado, sin duplicados, ≤ 2000.
- **Test:** fixture + corpus real.
- **Estimación:** 1 h.

### 2.4 Agregación por archivo y diversificación

- [ ] **Objetivo:** evitar que un archivo acapare el top-k.
- **Pasos:**
  - `file_score = max + λ * sum(top)`.
  - Cap por archivo (2–3).
  - Dedup por solapamiento.
  - Relajar si faltan resultados.
- **Aceptación:** con un fixture donde un archivo domina, el top-k incluye otros archivos.
- **Test:** `tests/test_diversify.py`.
- **Estimación:** 1.5 h.

### 2.5 Expansión de spans

- [ ] **Objetivo:** aumentar IoU sin pasar de 2000.
- **Pasos:**
  - Expandir a target 600–1000.
  - Respetar límites de línea/archivo.
  - No solapar con otro chunk emitido.
  - Clamp a max_chunk_size.
- **Aceptación:** spans expandidos válidos; IoU con GT mejora en un fixture.
- **Test:** `tests/test_expand.py`.
- **Estimación:** 1 h.

### 2.6 Path/symbol boosts

- [ ] **Objetivo:** mejorar preguntas que citan archivos o símbolos.
- **Pasos:**
  - Indexar tokens de path/symbol.
  - Peso configurable (0–1).
  - Evaluar con y sin boost.
- **Aceptación:** ablations documentadas; no degrada code.
- **Test:** `tests/test_boost.py` + evaluate.
- **Estimación:** 1.5 h.

### 2.7 CLI `search`

- [ ] **Objetivo:** `uv run python -m src search "..." --k 5`.
- **Pasos:**
  - Fire command.
  - Imprimir `path [first:last]` por línea.
  - Opción `--json`.
  - Errores controlados.
- **Aceptación:** salida coincide con el formato del subject; k=0 no crash.
- **Test:** `tests/test_cli_search.py`.
- **Estimación:** 1 h.

### 2.8 `search_dataset`

- [x] **Objetivo:** batch sobre un JSON.

> Implementado con `SearchPipeline` + `RagCLI.search_dataset`; verificado con 15 tests y ejecución real de 100 preguntas en ~4 s.
- **Pasos:**
  - Cargar `RagDataset` (answered o unanswered).
  - tqdm.
  - Buscar cada `question`.
  - Construir `StudentSearchResults`.
  - Guardar en `save_directory/<basename>.json`.
  - Validar antes de guardar.
- **Aceptación:** 100 preguntas procesadas; JSON válido; < 45 s (mitad del budget).
- **Test:** fixtures + real.
- **Estimación:** 1.5 h.

### 2.9 Benchmark de retrieval

- [ ] **Objetivo:** medir 200 queries.
- **Pasos:**
  - Cargar índice una vez.
  - Medir 200 queries.
  - Medir p50/p95.
  - Registrar.
- **Aceptación:** < 90 s; ideal < 10 s.
- **Test:** script `bench.py`.
- **Estimación:** 45 min.

### 2.10 Baseline de recall

- [ ] **Objetivo:** saber dónde estás.
- **Pasos:**
  - `search_dataset` docs y code.
  - `evaluate` y moulinette.
  - Registrar recall@1/3/5/10.
- **Aceptación:** tabla baseline en `PROJECT_STATE.json`.
- **Test:** ambos datasets.
- **Estimación:** 1 h.

### 2.11 Tuning grid

- [ ] **Objetivo:** subir docs ≥80 y code ≥50 con margen.
- **Pasos:**
  - Grid de `max_chunk_size`, `k1`, `b`, path/symbol weight, cap, expansion.
  - Una variable a la vez.
  - Train/holdout.
  - Registrar en CSV.
- **Aceptación:** mejor config con docs ≥85, code ≥60 (margen para el privado).
- **Test:** evaluate + moulinette.
- **Estimación:** 4–6 h.

### 2.12 Análisis de errores

- [ ] **Objetivo:** entender los fallos, no solo tunear.
- **Pasos:**
  - Categorizar 20 fallos.
  - Ver si el archivo correcto está en top-50/100.
  - Ajustar chunking/ranking.
- **Aceptación:** informe breve en `data/error_analysis.md`.
- **Test:** revisión manual.
- **Estimación:** 1.5 h.

### 2.13 Índices separados / router (opcional)

- [ ] **Objetivo:** mejorar si docs/code compiten.
- **Pasos:**
  - Índice docs y code.
  - Query classification suave.
  - Fusionar.
- **Aceptación:** mejora medible o se descarta.
- **Test:** evaluate.
- **Estimación:** 2 h.

### 2.14 Tests de retrieval

- [ ] **Objetivo:** evitar regresiones.
- **Pasos:**
  - Scores manuales.
  - k=0, query vacía, índice vacío.
  - Dedup, cap, expansión.
- **Aceptación:** suite verde.
- **Test:** `make test`.
- **Estimación:** 1 h.

### 2.15 Freeze del baseline

- [ ] **Objetivo:** congelar la config mandatory.
- **Pasos:**
  - Guardar config en `PROJECT_STATE.json`.
  - No cambiarla sin nueva evaluación.
- **Aceptación:** mandatory reproducible.
- **Test:** rerun desde cero.
- **Estimación:** 30 min.

### Criterio de salida de Fase 2

- [ ] `search` y `search_dataset` funcionan.
- [ ] docs ≥80 %, code ≥50 % (ideal 85/60).
- [ ] 200 queries < 90 s.
- [ ] Sin duplicados ni spans inválidos.
- [ ] Edge cases de retrieval sin traceback.

---

## 6. Fase 3 — VI.3 Answer generation

> Requisito: Qwen3-0.6B, contexto fundamentado, JSON válido.

### 3.1 Carga perezosa del modelo

- [ ] **Objetivo:** cargar Qwen3 solo cuando se necesita.
- **Pasos:**
  - `AutoTokenizer`, `AutoModelForCausalLM`.
  - `torch.set_num_threads`.
  - Cache de proceso.
  - Manejo de error de descarga.
- **Aceptación:** `search` no carga el modelo; `answer` sí.
- **Test:** medir imports/tiempos.
- **Estimación:** 1.5 h.

### 3.2 Lectura de spans para contexto

- [ ] **Objetivo:** convertir `MinimalSource` en texto.
- **Pasos:**
  - Leer archivo con la misma función que index.
  - Validar offsets.
  - Clamp a 2000.
  - Cache por archivo en batch.
- **Aceptación:** textos coinciden con `text[first:last]`; archivo ausente se salta con warning.
- **Test:** `tests/test_context.py`.
- **Estimación:** 1 h.

### 3.3 Prompt builder

- [ ] **Objetivo:** construir un prompt grounded y con presupuesto.
- **Pasos:**
  - System prompt.
  - Numerar sources con path/offsets.
  - Truncar por tokens.
  - `apply_chat_template(enable_thinking=False)`.
- **Aceptación:** prompt no supera el budget; no incluye `...`.
- **Test:** `tests/test_prompt.py`.
- **Estimación:** 1.5 h.

### 3.4 Generación

- [ ] **Objetivo:** generar respuesta determinista.
- **Pasos:**
  - `model.generate` greedy.
  - `max_new_tokens`.
  - Limpiar tokens de entrada.
  - `torch.inference_mode()`.
- **Aceptación:** respuesta no vacía; sin thinking; tiempo razonable.
- **Test:** integración con modelo real (marcada slow).
- **Estimación:** 2 h.

### 3.5 CLI `answer`

- [ ] **Objetivo:** `answer "query" --k 5`.
- **Pasos:**
  - Retrieve + generate.
  - Imprimir answer y sources.
  - Opción `--json`.
- **Aceptación:** salida legible; k=0 responde “no sources”.
- **Test:** fixture + real.
- **Estimación:** 1 h.

### 3.6 `answer_dataset`

- [ ] **Objetivo:** generar respuestas para todo un dataset.
- **Pasos:**
  - Cargar `StudentSearchResults`.
  - Leer spans.
  - Generar (batch 1).
  - Construir `MinimalAnswer`.
  - Guardar `StudentSearchResultsAndAnswer`.
  - tqdm.
- **Aceptación:** 100 preguntas; JSON válido; conserva `question_id`, `question`, `sources`.
- **Test:** fixture + real.
- **Estimación:** 2 h.

### 3.7 Fallback y validación

- [ ] **Objetivo:** no romper el JSON si el modelo falla.
- **Pasos:**
  - Modelo no disponible → respuesta extractiva.
  - Salida vacía → fallback.
  - Thinking leak → strip.
  - Validar `answer` no vacío.
- **Aceptación:** todos los casos producen JSON válido.
- **Test:** `tests/test_answer_fallback.py`.
- **Estimación:** 1 h.

### 3.8 Iteración de prompt

- [ ] **Objetivo:** mejorar grounding sin sobreajustar.
- **Pasos:**
  - 20 preguntas manuales.
  - Rúbrica relevancia/grounding/citas/concisión.
  - Ajustar system prompt y formato.
- **Aceptación:** ≥70 % respuestas “buenas” en la rúbrica.
- **Test:** revisión manual documentada.
- **Estimación:** 2 h.

### 3.9 Performance y memoria

- [ ] **Objetivo:** que 100 respuestas no tarden una eternidad ni hagan OOM.
- **Pasos:**
  - Medir tiempo por respuesta.
  - Ajustar `max_new_tokens`, contexto, threads.
  - Probar bf16 vs fp32.
- **Aceptación:** tiempo aceptable para la demo; sin OOM.
- **Test:** benchmark.
- **Estimación:** 1.5 h.

### 3.10 Tests de generación sin modelo real

- [ ] **Objetivo:** tests rápidos con un fake.
- **Pasos:**
  - Inyectar un `Generator` falso.
  - Verificar prompt, formato, fallback.
- **Aceptación:** suite rápida sin descargar Qwen.
- **Test:** `tests/test_generation_fake.py`.
- **Estimación:** 1 h.

### Criterio de salida de Fase 3

- [ ] `answer` y `answer_dataset` funcionan.
- [ ] Respuestas citan sources y no inventan paths.
- [ ] Modelo no se carga en index/search.
- [ ] JSON válido en todos los casos.

---

## 7. Fase 4 — VI.4 Data Models

> Requisito: pydantic para todos los contratos.

### 4.1 Implementar modelos exactos

- [ ] **Objetivo:** copiar los modelos del subject sin cambios.
- **Pasos:** `src/models.py` con los 8 modelos.
- **Aceptación:** imports y campos exactos.
- **Test:** `tests/test_models.py`.
- **Estimación:** 30 min.

### 4.2 Validadores de spans

- [ ] **Objetivo:** rechazar sources inválidos.
- **Pasos:**
  - `first >= 0`, `last > first`, `last-first <= max`.
  - `file_path` no vacío.
- **Aceptación:** un source >2000 lanza `ValidationError`.
- **Test:** tests de validación.
- **Estimación:** 30 min.

### 4.3 Serialización

- [ ] **Objetivo:** JSON estable y UTF-8.
- **Pasos:**
  - `model_dump_json(indent=2)`.
  - `ensure_ascii=False`.
  - Escritura atómica.
- **Aceptación:** JSON parsea y conserva acentos.
- **Test:** roundtrip.
- **Estimación:** 30 min.

### 4.4 Uso en el pipeline

- [ ] **Objetivo:** no usar dicts sueltos.
- **Pasos:**
  - `RagDataset` al cargar.
  - `StudentSearchResults` al guardar.
  - `StudentSearchResultsAndAnswer`.
- **Aceptación:** todos los outputs pasan por pydantic.
- **Test:** integración.
- **Estimación:** 45 min.

### 4.5 Manejo de errores de validación

- [ ] **Objetivo:** mensajes claros, sin traceback.
- **Pasos:**
  - Capturar `ValidationError`.
  - Reportar pregunta/campo.
- **Aceptación:** dataset malformado → error controlado.
- **Test:** `tests/test_dataset_validation.py`.
- **Estimación:** 30 min.

---

## 8. Fase 5 — VI.5 Output

> Requisito: JSON conforme a los modelos, en las rutas correctas.

### 5.1 Output de search

- [ ] **Objetivo:** `StudentSearchResults`.
- **Pasos:** construir, validar, guardar.
- **Aceptación:** coincide con el ejemplo del subject.
- **Test:** golden JSON.
- **Estimación:** 30 min.

### 5.2 Output de answer

- [ ] **Objetivo:** `StudentSearchResultsAndAnswer`.
- **Pasos:** añadir `answer` a cada `MinimalAnswer`.
- **Aceptación:** conserva sources y k.
- **Test:** golden JSON.
- **Estimación:** 30 min.

### 5.3 Validación previa a guardar

- [ ] **Objetivo:** ningún output inválido llega a disco.
- **Pasos:**
  - Validar pydantic.
  - Validar `len(sources) <= k`.
  - Validar spans.
  - Abortar con mensaje claro.
- **Aceptación:** un source inválido no se escribe.
- **Test:** test de fallo.
- **Estimación:** 30 min.

### 5.4 Nombres y directorios

- [ ] **Objetivo:** respetar `save_directory` y basename.
- **Pasos:**
  - `mkdir(parents=True, exist_ok=True)`.
  - `Path(save_directory) / Path(dataset_path).name`.
  - No hardcodear.
- **Aceptación:** dos datasets con el mismo nombre en scopes distintos no se pisan.
- **Test:** temp dirs.
- **Estimación:** 20 min.

### 5.5 Tests de contrato

- [ ] **Objetivo:** verificar con la moulinette.
- [ ] **Pasos:** generar outputs reales; ejecutar moulinette.
- **Aceptación:** `Student data is valid: True`.
- **Test:** ambos datasets.
- **Estimación:** 1 h.

### 5.6 Roundtrip

- [ ] **Objetivo:** leer tus propios outputs.
- **Pasos:**
  - `RagDataset.model_validate_json` sobre un answer output (con extra fields).
  - `StudentSearchResultsAndAnswer.model_validate_json`.
- **Aceptación:** roundtrip sin pérdida.
- **Test:** tests.
- **Estimación:** 30 min.

---

## 9. Fase 6 — VI.6 Command-Line Interface

> Requisito: Fire, todos los comandos, edge cases, tqdm.

### 6.1 Clase `RagCLI`

- [ ] **Objetivo:** un método por comando.
- **Pasos:** `src/cli.py`; `fire.Fire(RagCLI)`.
- **Aceptación:** `python -m src --help` lista comandos.
- **Test:** subprocess.
- **Estimación:** 30 min.

### 6.2 `index`

- [ ] **Objetivo:** comando completo.
- **Pasos:** args `max_chunk_size`, `corpus_dir`, `index_dir`, `incremental`, `semantic`.
- **Aceptación:** funciona con defaults y con args.
- **Test:** fixtures.
- **Estimación:** 30 min.

### 6.3 `search`

- [ ] **Objetivo:** single query.
- **Pasos:** `query`, `k`, `--json`.
- **Aceptación:** formato del subject.
- **Test:** fixtures.
- **Estimación:** 20 min.

### 6.4 `search_dataset`

- [x] **Objetivo:** batch.
- **Pasos:** `dataset_path`, `k`, `save_directory`.
- **Aceptación:** JSON y progreso.
- **Test:** fixtures.
- **Estimación:** 30 min.

### 6.5 `answer`

- [ ] **Objetivo:** single answer.
- **Pasos:** `query`, `k`, `--json`.
- **Aceptación:** answer + sources.
- **Test:** fake model.
- **Estimación:** 20 min.

### 6.6 `answer_dataset`

- [ ] **Objetivo:** batch answers.
- **Pasos:** `student_search_results_path`, `save_directory`.
- **Aceptación:** JSON completo.
- **Test:** fixtures.
- **Estimación:** 30 min.

### 6.7 `evaluate`

- [ ] **Objetivo:** recall local.
- **Pasos:** `student_search_results_path`, `dataset_path`, `k`.
- **Aceptación:** imprime recall@1/3/5/10.
- **Test:** datos sintéticos con recall conocido.
- **Estimación:** 45 min.

### 6.8 Manejo de errores y exit codes

- [ ] **Objetivo:** nunca traceback.
- **Pasos:**
  - Validar args.
  - `RagError` → stderr + exit 1.
  - `KeyboardInterrupt` → 130.
  - `--debug` para traceback.
- **Aceptación:** matriz de edge cases sin traceback.
- **Test:** subprocess.
- **Estimación:** 1.5 h.

### 6.9 Edge cases CLI

- [ ] **Objetivo:** cubrir los del subject.
- **Pasos:** query vacía, k=0, k negativo, dataset inexistente, JSON malformado, índice ausente, save dir inexistente, permisos.
- **Aceptación:** todos controlados.
- **Test:** `tests/test_cli_edge_cases.py`.
- **Estimación:** 1.5 h.

### 6.10 Ayuda y documentación

- [ ] **Objetivo:** `--help` útil.
- **Pasos:** docstrings en métodos; Fire las muestra.
- **Aceptación:** cada comando explica args.
- **Test:** manual.
- **Estimación:** 20 min.

### 6.11 tqdm

- [ ] **Objetivo:** progreso en operaciones largas.
- **Pasos:** index (chunking/tokenizing), search_dataset, answer_dataset.
- **Aceptación:** barras visibles; no ensucian stdout JSON.
- **Test:** manual.
- **Estimación:** 30 min.

### 6.12 Tests subprocess

- [ ] **Objetivo:** verificar el contrato real `python -m src`.
- **Pasos:** `subprocess.run` con fixtures y `cwd`.
- **Aceptación:** todos los comandos devuelven 0/1 esperado.
- **Test:** `tests/test_cli_subprocess.py`.
- **Estimación:** 1 h.

### Criterio de salida de Fase 6

- [ ] Los 6 comandos obligatorios funcionan.
- [ ] `python -m src --help` OK.
- [ ] Edge cases sin traceback.
- [ ] tqdm en index y batches.

---

## 10. Fase 7 — VI.7 End-to-end walkthrough

> Requisito: layout exacto y flujo index → search_dataset → moulinette → answer_dataset.

### 7.1 Layout del repositorio

- [ ] **Objetivo:** cumplir VI.7.1.
- **Pasos:** verificar `src/`, `pyproject.toml`, `uv.lock`, `README.md`, `data/raw`, `data/processed`, `data/datasets`, `data/output`.
- **Aceptación:** árbol exacto.
- **Test:** `tree -L 3` revisado.
- **Estimación:** 20 min.

### 7.2 Target `setup-data`

- [ ] **Objetivo:** reproducir datos desde `tools/`.
- **Pasos:** Make target idempotente.
- **Aceptación:** funciona en repo limpio.
- **Test:** borrar `data/` y ejecutar.
- **Estimación:** 30 min.

### 7.3 Pipeline script

- [ ] **Objetivo:** ejecutar el flujo completo con un comando.
- **Pasos:** `scripts/run_pipeline.sh` o target `make pipeline`.
- **Aceptación:** index + search + answer + evaluate.
- **Test:** ejecución limpia.
- **Estimación:** 45 min.

### 7.4 Moulinette local

- [ ] **Objetivo:** validar con el binario real.
- **Pasos:** extraer `tools/moulinette.zip`, `chmod +x`, ejecutar.
- **Aceptación:** `Student data is valid: True` y recall.
- **Test:** docs + code.
- **Estimación:** 1 h.

### 7.5 Reproducibilidad en entorno limpio

- [ ] **Objetivo:** `uv sync` desde cero.
- **Pasos:** borrar `.venv`, `uv sync --all-groups`, pipeline.
- **Aceptación:** funciona sin pasos ocultos.
- **Test:** contenedor o usuario nuevo.
- **Estimación:** 1 h.

### 7.6 Pipeline en Docker

- [ ] **Objetivo:** mismo flujo dentro del contenedor.
- **Pasos:** `make docker-build`, `make docker-run ARGS="index ..."`.
- **Aceptación:** index/search funcionan con volúmenes.
- **Test:** ejecución Docker.
- **Estimación:** 1 h.

### 7.7 README de comandos

- [ ] **Objetivo:** documentar el flujo exacto.
- **Pasos:** copiar comandos de VI.7.2 y adaptarlos.
- **Aceptación:** un evaluador puede seguirlos.
- **Test:** revisión.
- **Estimación:** 30 min.

### Criterio de salida de Fase 7

- [ ] Flujo completo sin intervención manual.
- [ ] Moulinette válida.
- [ ] Docker funciona.
- [ ] Reproducible en limpio.

---

## 11. Fase 8 — VII Evaluation y performance

> Requisito: recall@k, IoU, thresholds, tiempos.

### 8.1 Implementar IoU y recall

- [ ] **Objetivo:** métrica local fiable.
- **Pasos:** `src/evaluation.py`; soportar multi-source.
- **Aceptación:** tests con casos conocidos (0 %, 50 %, 100 %).
- **Test:** `tests/test_evaluation.py`.
- **Estimación:** 1 h.

### 8.2 `evaluate` CLI

- [ ] **Objetivo:** reportar recall.
- **Pasos:** cargar student + GT; emparejar; imprimir.
- **Aceptación:** salida clara; k configurable.
- **Test:** fixtures.
- **Estimación:** 30 min.

### 8.3 Validación de outputs

- [ ] **Objetivo:** detectar inválidos antes de evaluar.
- **Pasos:** k, spans, paths, duplicados.
- **Aceptación:** mensajes accionables.
- **Test:** casos inválidos.
- **Estimación:** 30 min.

### 8.4 Baseline público

- [ ] **Objetivo:** medir el estado inicial.
- **Pasos:** docs + code; tabla.
- **Aceptación:** registrado.
- **Test:** ejecución.
- **Estimación:** 30 min.

### 8.5 Tuning

- [ ] **Objetivo:** superar thresholds con margen.
- **Pasos:** grid y holdout.
- **Aceptación:** docs ≥85, code ≥60.
- **Test:** moulinette.
- **Estimación:** 4–6 h.

### 8.6 Holdout

- [ ] **Objetivo:** detectar overfitting.
- **Pasos:** split 70/30; comparar.
- **Aceptación:** diferencia <5 pts.
- **Test:** script.
- **Estimación:** 1 h.

### 8.7 Bench de performance

- [ ] **Objetivo:** medir index y 200 queries.
- **Pasos:** 3 runs; media.
- **Aceptación:** <300 s y <90 s.
- **Test:** bench.
- **Estimación:** 1 h.

### 8.8 Profiling y optimización

- [ ] **Objetivo:** arreglar el cuello.
- **Pasos:** cProfile, optimizar, repetir.
- **Aceptación:** mejora medible.
- **Test:** bench.
- **Estimación:** 2 h.

### 8.9 Dashboard

- [ ] **Objetivo:** tener números a mano.
- **Pasos:** `data/experiments.csv` + `PROJECT_STATE.json`.
- **Aceptación:** actualizado.
- **Test:** revisión.
- **Estimación:** 30 min.

### 8.10 Freeze mandatory

- [ ] **Objetivo:** no tocar la config sin evaluar.
- **Pasos:** commit/tag `mandatory-v1`.
- **Aceptación:** reproducible.
- **Test:** rerun.
- **Estimación:** 20 min.

### Criterio de salida de Fase 8

- [ ] docs ≥80, code ≥50 (ideal 85/60).
- [ ] Index <5 min, 200 queries <90 s.
- [ ] Moulinette válida.
- [ ] Holdout razonable.
- [ ] Números en `PROJECT_STATE.json`.

---

## 12. Fase 9 — VIII README

> Requisito: README en inglés, primera línea exacta, secciones obligatorias.

### 9.1 Esqueleto y primera línea

- [ ] **Objetivo:** cumplir el formato.
- **Pasos:**
  ```markdown
  *This project has been created as part of the 42 curriculum by agalvan-.*
  ```
- **Aceptación:** primera línea exacta, en cursiva, en inglés.
- **Test:** `head -1 README.md`.
- **Estimación:** 10 min.

### 9.2 Description

- [ ] **Objetivo:** explicar qué es y por qué.
- **Pasos:** 2–4 párrafos; pipeline; objetivo.
- **Aceptación:** un lector externo entiende el proyecto.
- **Test:** revisión por peer.
- **Estimación:** 45 min.

### 9.3 Instructions

- [ ] **Objetivo:** instalación y ejecución.
- **Pasos:** requisitos, `uv sync`, `make setup-data`, `make index`, comandos, Docker.
- **Aceptación:** reproducible paso a paso.
- **Test:** seguir en limpio.
- **Estimación:** 1 h.

### 9.4 Resources + AI usage

- [ ] **Objetivo:** referencias y uso de IA.
- **Pasos:** papers, docs, tutoriales; describir herramientas y para qué.
- **Aceptación:** sección honesta y específica.
- **Test:** revisión.
- **Estimación:** 45 min.

### 9.5 System architecture

- [ ] **Objetivo:** diagrama y módulos.
- **Pasos:** ASCII/diagrama; data flow; persistencia.
- **Aceptación:** coincide con el código.
- **Test:** revisión.
- **Estimación:** 1 h.

### 9.6 Chunking strategy

- [ ] **Objetivo:** explicar Python vs Markdown.
- **Pasos:** AST, headings, límites, overlap, offsets.
- **Aceptación:** justificado con datos.
- **Test:** revisión.
- **Estimación:** 45 min.

### 9.7 Retrieval method

- [ ] **Objetivo:** explicar BM25, tokenización, boosts, hybrid.
- **Pasos:** fórmulas, parámetros, ranking, diversificación.
- **Aceptación:** defensor puede explicarlo.
- **Test:** preguntas.
- **Estimación:** 1 h.

### 9.8 Performance analysis

- [ ] **Objetivo:** tablas de recall y tiempos.
- **Pasos:** docs/code, ablations, index/search.
- **Aceptación:** números reales, no inventados.
- **Test:** reproducir.
- **Estimación:** 1 h.

### 9.9 Design decisions + challenges

- [ ] **Objetivo:** mostrar criterio.
- **Pasos:** decisiones, alternativas, problemas y soluciones.
- **Aceptación:** 5–8 decisiones clave.
- **Test:** revisión.
- **Estimación:** 1 h.

### 9.10 Example usage

- [ ] **Objetivo:** comandos copy-paste.
- **Pasos:** search, dataset, answer, evaluate, API, bonus.
- **Aceptación:** todos funcionan.
- **Test:** ejecutar.
- **Estimación:** 45 min.

---

## 13. Fase 10 — IX Bonus Part

> Los bonus solo cuentan si el mandatory está 100 % validado. Cada bonus: flag, demo, test, README.

### 10.1 Bonus 1 — Semantic embeddings

#### 10.1.1 Dependencia y modelo

- [ ] **Objetivo:** cargar `all-MiniLM-L6-v2` en CPU.
- **Pasos:** `SentenceTransformer`, cache, batch.
- **Aceptación:** codifica un texto; dimensión 384.
- **Test:** smoke.
- **Estimación:** 30 min.

#### 10.1.2 Embeddings de chunks

- [ ] **Objetivo:** matriz alineada con chunks.
- **Pasos:** `encode(search_text, normalize=True)`; guardar `.npy` + ids.
- **Aceptación:** `shape == (n, 384)`; norma ~1.
- **Test:** `tests/test_semantic.py`.
- **Estimación:** 1 h.

#### 10.1.3 Búsqueda semántica

- [ ] **Objetivo:** top-k por cosine.
- **Pasos:** `embeddings @ q`; argpartition.
- **Aceptación:** k=0 vacío; scores ordenados.
- **Test:** fixture.
- **Estimación:** 45 min.

#### 10.1.4 Integración CLI

- [ ] **Objetivo:** `index --semantic`, `search --method semantic`.
- **Pasos:** flags; default off; warning si falta.
- **Aceptación:** mandatory intacto sin flag.
- **Test:** ambos modos.
- **Estimación:** 45 min.

#### 10.1.5 Benchmark y evaluación

- [ ] **Objetivo:** medir coste y recall.
- **Pasos:** index time, recall docs/code.
- **Aceptación:** <5 min; tabla.
- **Test:** evaluate.
- **Estimación:** 1 h.

#### 10.1.6 Demo

- [ ] **Objetivo:** query donde semantic gana.
- **Pasos:** documentar.
- **Aceptación:** reproducible.
- **Estimación:** 30 min.

### 10.2 Bonus 2 — Hybrid retrieval

#### 10.2.1 RRF

- [ ] **Objetivo:** fusionar rankings.
- **Pasos:** `1/(60+rank)`; union de candidatos.
- **Aceptación:** orden correcto en fixture.
- **Test:** `tests/test_hybrid.py`.
- **Estimación:** 1 h.

#### 10.2.2 Candidatos profundos

- [ ] **Objetivo:** top-N por método.
- **Pasos:** `N=max(50,5*k)`; dedup.
- **Aceptación:** no pierde el top-1 lexical.
- **Test:** fixture.
- **Estimación:** 30 min.

#### 10.2.3 Flag `--method`

- [ ] **Objetivo:** lexical/semantic/hybrid.
- **Pasos:** validar; default lexical.
- **Aceptación:** todos funcionan.
- **Test:** CLI.
- **Estimación:** 30 min.

#### 10.2.4 Tuning

- [ ] **Objetivo:** mejorar docs sin dañar code.
- **Pasos:** RRF vs weighted; α; N.
- **Aceptación:** mejora medible.
- **Test:** evaluate.
- **Estimación:** 2 h.

#### 10.2.5 Demo

- [ ] **Objetivo:** mostrar fusión.
- **Pasos:** query y ranking.
- **Aceptación:** reproducible.
- **Estimación:** 30 min.

### 10.3 Bonus 3 — Incremental indexing

#### 10.3.1 Manifest con hashes

- [ ] **Objetivo:** sha256/size/mtime por archivo.
- **Pasos:** guardar en manifest.
- **Aceptación:** hashes estables.
- **Test:** fixture.
- **Estimación:** 1 h.

#### 10.3.2 Diff

- [ ] **Objetivo:** added/modified/deleted/unchanged.
- **Pasos:** comparar stat y hash.
- **Aceptación:** detección correcta.
- **Test:** tests.
- **Estimación:** 1 h.

#### 10.3.3 Reindexar solo cambiados

- [ ] **Objetivo:** no leer el resto.
- **Pasos:** cargar chunks viejos; re-chunk changed; conservar unchanged.
- **Aceptación:** `changed=1 reused=2873`.
- **Test:** demo.
- **Estimación:** 2 h.

#### 10.3.4 Postings/df

- [ ] **Objetivo:** índice consistente.
- **Pasos:** eliminar viejos, añadir nuevos, recalcular avgdl.
- **Aceptación:** búsqueda refleja el cambio.
- **Test:** test.
- **Estimación:** 1.5 h.

#### 10.3.5 Embeddings incrementales

- [ ] **Objetivo:** re-embed solo changed.
- **Pasos:** mapping chunk_id→row; compactar.
- **Aceptación:** matriz consistente.
- **Test:** test.
- **Estimación:** 1.5 h.

#### 10.3.6 Invalidación de cache

- [ ] **Objetivo:** fingerprint cambia.
- **Pasos:** hash manifest; cache key.
- **Aceptación:** no resultados obsoletos.
- **Test:** demo.
- **Estimación:** 45 min.

#### 10.3.7 Demo y tests

- [ ] **Objetivo:** demostrar speedup.
- **Pasos:** full vs incremental; cambio real.
- **Aceptación:** incremental <10 % del full.
- **Test:** benchmark.
- **Estimación:** 1 h.

### 10.4 Bonus 4 — Caching

#### 10.4.1 LRU de tokenización

- [ ] **Objetivo:** queries repetidas.
- **Pasos:** `lru_cache`.
- **Aceptación:** hit medible.
- **Test:** unit.
- **Estimación:** 30 min.

#### 10.4.2 Cache SQLite de queries

- [ ] **Objetivo:** persistente entre procesos.
- **Pasos:** schema, get/set, WAL.
- **Aceptación:** segunda ejecución más rápida.
- **Test:** test.
- **Estimación:** 1.5 h.

#### 10.4.3 Clave y fingerprint

- [ ] **Objetivo:** no servir resultados obsoletos.
- **Pasos:** hash(query,k,method,alpha,fingerprint).
- **Aceptación:** cambio de índice invalida.
- **Test:** test.
- **Estimación:** 45 min.

#### 10.4.4 Cache de respuestas

- [ ] **Objetivo:** API más rápida.
- **Pasos:** cache answer por query+contexto.
- **Aceptación:** segunda respuesta instantánea.
- **Test:** API.
- **Estimación:** 1 h.

#### 10.4.5 Purga y límites

- [ ] **Objetivo:** no crecer infinito.
- **Pasos:** max entries, TTL, purge.
- **Aceptación:** tamaño acotado.
- **Test:** test.
- **Estimación:** 45 min.

#### 10.4.6 Demo

- [ ] **Objetivo:** cold vs warm.
- **Pasos:** tiempos.
- **Aceptación:** diferencia clara.
- **Test:** benchmark.
- **Estimación:** 30 min.

### 10.5 Bonus 5 — Local HTTP API

**Camino canónico:** `make serve` sobre el `Dockerfile` y el `Makefile` existentes. **Capa opcional:** `compose.yaml` con healthcheck, `restart`, límites de CPU/RAM, montaje read-only del índice y un servicio `indexer` one-shot bajo el perfil `tools`. Compose no sustituye a Docker ni es un requisito del subject; se usa para la demo del bonus y para enseñar una topología más cercana a producción. Ver `make compose-up`, `make compose-down`, `make compose-logs`, `make compose-index` y `make compose-config`.

#### 10.5.1 App y lifespan

- [ ] **Objetivo:** cargar índice una vez.
- **Pasos:** FastAPI, `lifespan`, estado.
- **Aceptación:** `/health` 200.
- **Test:** TestClient.
- **Estimación:** 1 h.

#### 10.5.2 `/search`

- [ ] **Objetivo:** GET y POST.
- **Pasos:** query, k, method; validación.
- **Aceptación:** JSON válido.
- **Test:** TestClient.
- **Estimación:** 1 h.

#### 10.5.3 `/answer`

- [ ] **Objetivo:** generar respuesta.
- **Pasos:** retrieve + generate; lock.
- **Aceptación:** answer grounded.
- **Test:** fake model.
- **Estimación:** 1 h.

#### 10.5.4 Errores y concurrencia

- [ ] **Objetivo:** no 500 por edge cases.
- **Pasos:** 422/503; lock de modelo.
- **Aceptación:** tests.
- **Test:** TestClient.
- **Estimación:** 45 min.

#### 10.5.5 Tests y demo curl

- [ ] **Objetivo:** demostrar.
- **Pasos:** `uvicorn`, curl, `/docs`.
- **Aceptación:** comandos reproducibles.
- **Test:** manual.
- **Estimación:** 1 h.

#### 10.5.6 README del bonus

- [ ] **Objetivo:** documentar endpoints.
- **Pasos:** tabla y ejemplos.
- **Aceptación:** claro.
- **Test:** revisión.
- **Estimación:** 30 min.

### Criterio de salida de Fase 10

- [ ] Cada bonus tiene flag, test, benchmark y demo.
- [ ] Default mandatory sigue verde.
- [ ] README documenta los 5.
- [ ] `PROJECT_STATE.json` actualizado.

---

## 14. Fase 11 — X Submission, recode y defensa

### 11.1 Limpieza del repo

- [ ] **Objetivo:** no commitear datos/modelos/outputs.
- **Pasos:** `.gitignore`, `git status`, `git clean -ndX`.
- **Aceptación:** repo < few MB sin `data/`.
- **Test:** `du -sh .git`.
- **Estimación:** 30 min.

### 11.2 Lock y reproducibilidad

- [ ] **Objetivo:** `uv.lock` actualizado.
- **Pasos:** `uv lock`, `uv sync --frozen`.
- **Aceptación:** funciona en limpio.
- **Test:** contenedor.
- **Estimación:** 30 min.

### 11.3 README final

- [ ] **Objetivo:** todas las secciones.
- **Pasos:** checklist de VIII.
- **Aceptación:** completo en inglés.
- **Test:** revisión.
- **Estimación:** 1 h.

### 11.4 Recode drills

- [ ] **Objetivo:** estar listo para cambios en vivo.
- **Pasos:** los 15 drills de §21.
- **Aceptación:** cada uno <15 min.
- **Test:** cronómetro.
- **Estimación:** 2 h.

### 11.5 Guion de defensa

- [ ] **Objetivo:** demo de 8 min.
- **Pasos:** §21.
- **Aceptación:** ensayado.
- **Test:** cronómetro.
- **Estimación:** 1 h.

### 11.6 Auditoría final

- [ ] **Objetivo:** checklist 100 %.
- **Pasos:** §17.
- **Aceptación:** todo marcado.
- **Test:** revisión.
- **Estimación:** 1 h.

---

## 15. Fase 12 — Hardening final

### 12.1 Matriz de edge cases

- [ ] Query vacía, solo espacios, sin sentido.
- [ ] `k=0`, negativo, enorme.
- [ ] Dataset inexistente, malformado, campos faltantes.
- [ ] Índice inexistente, corrupto, vacío.
- [ ] Corpus vacío, archivo borrado.
- [ ] `save_directory` inexistente, sin permisos.
- [ ] Source con `first == last`, `last > len`, >2000.
- [ ] Unicode/emoji en query y paths.
- [ ] `question_id` duplicado.
- [ ] Answered dataset en search.
- [ ] Modelo no disponible, respuesta vacía.
- [ ] API JSON malformado, k inválido, timeout.

**Aceptación:** todos controlados, sin traceback.

### 12.2 Fuzz de CLI

- [ ] **Objetivo:** args aleatorios no rompen.
- **Pasos:** script que lanza comandos con args raros y verifica exit codes.
- **Aceptación:** ningún traceback.
- **Test:** `tests/test_fuzz_cli.py`.
- **Estimación:** 1 h.

### 12.3 Índice corrupto

- [ ] **Objetivo:** recuperación segura.
- **Pasos:** truncar `chunks.jsonl`, corromper pickle, borrar manifest.
- **Aceptación:** mensaje “reindex” y exit 1.
- **Test:** tests.
- **Estimación:** 45 min.

### 12.4 Modelo no disponible

- [ ] **Objetivo:** no romper answer_dataset.
- **Pasos:** simular excepción de carga; fallback.
- **Aceptación:** JSON válido.
- **Test:** test.
- **Estimación:** 45 min.

### 12.5 Concurrencia API

- [ ] **Objetivo:** requests simultáneas.
- **Pasos:** `TestClient` con hilos; lock.
- **Aceptación:** sin corrupción.
- **Test:** test.
- **Estimación:** 1 h.

### 12.6 Memoria

- [ ] **Objetivo:** no OOM.
- **Pasos:** medir RSS en index/search/answer; liberar modelo.
- **Aceptación:** <8 GB pico.
- **Test:** `/usr/bin/time -v`.
- **Estimación:** 45 min.

### 12.7 Unicode y paths raros

- [ ] **Objetivo:** offsets correctos.
- **Pasos:** fixtures con acentos, emoji, espacios, `#`, paréntesis.
- **Aceptación:** spans válidos.
- **Test:** tests.
- **Estimación:** 45 min.

### 12.8 Permisos

- [ ] **Objetivo:** errores claros.
- **Pasos:** directorio read-only; archivo sin permiso.
- **Aceptación:** mensaje, exit 1.
- **Test:** manual.
- **Estimación:** 30 min.

### 12.9 Query larga

- [ ] **Objetivo:** no explotar.
- **Pasos:** 10k chars; truncar tokens.
- **Aceptación:** resultados o vacío, sin crash.
- **Test:** test.
- **Estimación:** 30 min.

### 12.10 IDs duplicados

- [ ] **Objetivo:** no colapsar.
- **Pasos:** preservar cada pregunta; no dict por ID.
- **Aceptación:** output conserva todas.
- **Test:** test.
- **Estimación:** 30 min.

### 12.11 Sin red

- [ ] **Objetivo:** index/search funcionan offline.
- **Pasos:** modelo cacheado; `HF_HUB_OFFLINE=1`.
- **Aceptación:** solo answer requiere modelo.
- **Test:** test.
- **Estimación:** 30 min.

### 12.12 Revisión de seguridad

- [ ] **Objetivo:** no ejecutar código del corpus.
- **Pasos:** no `eval`, no `exec`, no importar archivos; pickle solo local.
- **Aceptación:** revisión.
- **Test:** grep.
- **Estimación:** 30 min.

---

## 16. Calendario día a día

> Ajusta según tu velocidad. La regla es no avanzar con un hito roto.

### Día 1 — Bootstrap

- [ ] 0.1 disco
- [ ] 0.2 layout
- [ ] 0.3 uv lock/sync
- [ ] 0.5 gitignore
- [ ] 0.8 esqueleto src
- [ ] 0.10 fixtures
- [ ] 0.11 smoke lint

**Salida:** `uv sync`, `make lint`, `python -m src --help` OK.

### Día 2 — Modelos + offsets + chunkers

- [ ] Fase 4 completa (modelos)
- [ ] 1.1 walker
- [ ] 1.2 offsets
- [ ] 1.3 Chunk
- [ ] 1.4 AST offsets
- [ ] 1.5 Python chunker

**Salida:** chunks Python válidos en fixtures.

### Día 3 — Índice

- [ ] 1.6 oversize/fallback
- [ ] 1.7–1.8 Markdown
- [ ] 1.9 texto
- [x] 1.10 tokenizer
- [ ] 1.11 BM25 build
- [ ] 1.12 persistencia
- [ ] 1.13 CLI index

**Salida:** índice real <5 min.

### Día 4 — Retrieval básico

- [ ] 2.1 BM25 search
- [ ] 2.2 query tokenizer
- [ ] 2.3 single
- [ ] 2.4 diversificación
- [ ] 2.5 expansión
- [ ] 2.7 CLI search

**Salida:** `search` devuelve top-k sensato.

### Día 5 — Batch + baseline

- [ ] 2.8 search_dataset
- [ ] 2.9 bench
- [ ] 2.10 baseline
- [ ] 2.14 tests

**Salida:** recall medido, JSON válido.

### Día 6 — Tuning

- [ ] 2.6 boosts
- [ ] 2.11 grid
- [ ] 2.12 error analysis
- [ ] 2.13 router (opcional)

**Salida:** docs ≥85, code ≥60.

### Día 7 — Mandatory verde

- [ ] 8.1–8.4 evaluación
- [ ] 7.1–7.5 E2E
- [ ] moulinette
- [ ] 5.5 contrato

**Salida:** mandatory validado.

### Día 8 — Generación

- [ ] 3.1–3.4 modelo/prompt
- [ ] 3.5–3.6 answer
- [ ] 3.7 fallback
- [ ] 3.8 prompt iteration

**Salida:** answer_dataset con JSON válido.

### Día 9 — CLI + README + hardening

- [ ] 6.8–6.12 edge cases
- [ ] Fase 9 README
- [ ] 12.1–12.4 hardening

**Salida:** demo mandatory completa.

### Día 10 — Bonus 1 + 2

- [ ] 10.1 semantic
- [ ] 10.2 hybrid
- [ ] benchmark + README

**Salida:** dos bonus demostrables.

### Día 11 — Bonus 3 + 4 + 5

- [ ] 10.4 cache
- [ ] 10.3 incremental
- [ ] 10.5 API
- [ ] tests

**Salida:** cinco bonus.

### Día 12 — Defensa

- [ ] 11.1–11.6
- [ ] recode drills
- [ ] ensayo demo
- [ ] auditoría final

**Salida:** listo para evaluar.

---

## 17. Definition of Done

### 17.1 Mandatory

- [ ] `uv sync` funciona en limpio.
- [ ] `uv.lock` commiteado.
- [ ] `python -m src` con Fire y 6 comandos.
- [ ] `index` < 5 min; índice en `data/processed/`.
- [ ] Dos chunkers distintos.
- [ ] BM25 (o TF-IDF) implementado.
- [ ] Spans exactos y ≤ 2000.
- [ ] `file_path` con prefijo exacto.
- [ ] `search` y `search_dataset`.
- [ ] `answer` y `answer_dataset` con Qwen3-0.6B.
- [ ] `evaluate` local.
- [ ] Pydantic en todos los contratos.
- [ ] Outputs JSON válidos.
- [ ] docs ≥ 80 %, code ≥ 50 % recall@5.
- [ ] 200 queries < 90 s.
- [ ] CLI edge cases sin traceback.
- [ ] `make lint` y `make lint-strict`.
- [ ] README en inglés con todas las secciones.
- [ ] `.gitignore` y repo limpio.
- [ ] Docker build/run.
- [ ] Moulinette `Student data is valid: True`.

### 17.2 Bonus

- [ ] Semántico con `--semantic`.
- [ ] Hybrid con `--method hybrid`.
- [ ] Incremental con `--incremental`.
- [ ] Cache de queries persistente.
- [ ] API local con `/health`, `/search`, `/answer`.
- [ ] Cada bonus documentado y demostrable.
- [ ] Default mandatory intacto.

### 17.3 Defensa

- [ ] Demo de 8 min ensayada.
- [ ] 15 recode drills.
- [ ] Preguntas de teoría respondidas.
- [ ] `PROJECT_STATE.json` actualizado.
- [ ] README con números reales.
- [ ] Repo sin datos/modelos/outputs.

---

## 18. Dashboard de métricas

Copia esta tabla en `data/experiments.csv` o en el README:

| Fecha | Config | Chunk | k1 | b | Boost | Cap | Exp | Docs R@5 | Code R@5 | Index s | 200q s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | BM25 | 1200 | 1.5 | 0.75 | 0 | 2 | 800 | ? | ? | ? | ? |
| | | | | | | | | | | | |

Métricas a registrar siempre:

- `n_chunks`, `n_files`, `avgdl`.
- Recall@1/3/5/10 por dataset.
- Tiempo de index (walk/chunk/tokenize/build/save).
- Tiempo de 200 queries (media, p95).
- Memoria pico.
- Tamaño del índice.

---

## 19. Comandos de referencia

### 19.1 Instalación

```bash
make install          # construye la imagen y ejecuta uv sync --frozen dentro
make run ARGS="version"
# El evaluador ejecuta directamente:
# uv sync && uv run python -m src --help
```

### 19.2 Datos

```bash
make setup-data
find data/raw/vllm-0.10.1 -type f | wc -l   # 2585
ls data/datasets/AnsweredQuestions data/datasets/UnansweredQuestions
```

### 19.3 Index

```bash
time make index MAX_CHUNK_SIZE=1200
time make index MAX_CHUNK_SIZE=1200 INDEX_ARGS=--incremental
time make index MAX_CHUNK_SIZE=1200 INDEX_ARGS=--semantic
make stats
```

### 19.4 Search

```bash
make search Q="How to configure the OpenAI server?" K=5
make search Q="What is the default value of trust_remote_code?" K=10

### 19.5 Batch

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 19.6 Evaluate

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10
```

### 19.7 Moulinette

```bash
unzip -o tools/moulinette.zip -d tools/moulinette
chmod +x tools/moulinette/moulinette-ubuntu
./tools/moulinette/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

### 19.8 Answer

```bash
uv run python -m src answer "How to load a LoRA adapter?" --k 5

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 19.9 API

```bash
uv run python -m src serve --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health | jq
curl -s "http://127.0.0.1:8000/search?q=LoRA&k=3" | jq
curl -s -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"How to load a LoRA adapter?","k":3}' | jq
```

### 19.10 Lint/test

```bash
make lint
make lint-strict
make test
```

### 19.11 Docker

```bash
make docker-build
make docker-run ARGS="search \"LoRA\" --k 5"
make docker-shell
make docker-lint
```

---

## 20. Riesgos y mitigaciones

| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| Disco insuficiente | Baja | Bloqueante | Resuelto: ~110 GB libres; torch CPU; cache externo |
| Recall docs <80 | Media | Falla mandatory | Chunking por headings, path boost, hybrid, grid |
| Recall code <50 | Media | Falla mandatory | Tokenizer code-aware, AST, symbol boost |
| Spans >2000 | Media | Output inválido | Validación en Chunk + clamp + tests |
| Offsets mal | Media | Cero aciertos | Tests Unicode/CRLF; misma lectura en index/answer |
| Index >5 min | Baja | Falla perf | Semántico off; profile; no indexar binarios |
| 200q >90 s | Baja | Falla perf | Cargar índice una vez; cache; postings |
| Qwen3 lento/OOM | Media | Demo lenta | Contexto 4k, greedy, bf16, batch 1 |
| Overfitting público | Media | Baja privada | Holdout; no hardcodear; ablations |
| Fire raro con args | Baja | CLI rota | Tests subprocess; métodos simples |
| Docker no build | Media | Bonus/entrega | `--frozen` con lock; `.dockerignore`; CPU index |
| Peer pide recode | Media | Defensa | Drills §21 |

---

## 21. Recode drills y guion de defensa

### 21.1 Recode drills (cronometrar)

1. Cambiar `--max_chunk_size` default a 1000; reindexar; medir recall.
2. Añadir stopword `please`; medir.
3. Exponer `--k1` y `--b` por CLI.
4. Añadir `score: float | None` a `MinimalSource` sin romper el JSON.
5. Añadir `--extensions` al index.
6. Añadir comando `stats`.
7. Añadir endpoint `/stats`.
8. Cambiar prompt a español y verificar.
9. Añadir `--max-per-file` a search.
10. Añadir `--json` a `search`.
11. Test para archivo Python vacío.
12. Cambiar expansión de 800 a 1200; medir.
13. Cache de tokenización de queries.
14. Implementar TF-IDF y `--method tfidf`.
15. Añadir `--exclude-dir tests`.

**Criterio:** cada drill <15 min, con test y sin romper mandatory.

### 21.2 Guion de demo (8 min)

1. **(0:00–0:45)** Presentar: corpus vLLM, pipeline, objetivos.
2. **(0:45–1:30)** `uv sync` o mostrar entorno ya instalado; `python -m src --help`.
3. **(1:30–2:30)** `index` con tqdm; mostrar tiempo y stats.
4. **(2:30–3:15)** `search` de una query de docs y una de código; explicar spans.
5. **(3:15–4:00)** `search_dataset` docs; `evaluate`/moulinette; mostrar recall.
6. **(4:00–5:00)** `answer_dataset`; mostrar answer grounded y citas.
7. **(5:00–6:15)** Bonus: semantic, hybrid, incremental, cache, API (elegir 3 si hay poco tiempo).
8. **(6:15–7:15)** Arquitectura, chunking, BM25, decisiones.
9. **(7:15–8:00)** Limitaciones, mejoras, preguntas.

### 21.3 Preguntas y respuestas cortas

- **¿Qué es RAG?** Retrieval-Augmented Generation: recuperar evidencia y generar con ella.
- **¿Por qué dos chunkers?** Python y Markdown tienen estructura distinta; AST y headings.
- **¿BM25?** Ranking léxico con TF saturante, IDF y normalización por longitud.
- **¿Cómo mides?** Recall@k con IoU ≥0.05 y path exacto.
- **¿Cómo evitas alucinaciones?** Contexto obligatorio, citas, greedy, fallback.
- **¿Bonus?** Semantic, hybrid, incremental, cache, API.
- **¿Qué mejorarías?** Cross-encoder rerank, more docs, query expansion, better code tokenizer.

---

## 22. Documentación de optimizaciones e ingesta web (solo diseño)

> **Objetivo de esta sesión:** dejar analizadas y documentadas las optimizaciones
> RAG aplicables a `Qwen/Qwen3-0.6B` y el diseño de un chunker/ingestor web.
> **No se implementa código.** No se tocan `src/`, `tests/`, `pyproject.toml` ni
> `uv.lock`. Las tareas de código quedan registradas como pendientes para cuando
> el mandatory esté cerrado.

### 22.1 Análisis de optimizaciones priorizadas

- [x] **Objetivo:** priorizar palancas con impacto real sobre recall/latencia, con coste, riesgo y aplicabilidad al repo.
- **Pasos:**
  - Leer el estado real (`PROJECT_STATE.json`) y el código de retrieval/chunking.
  - Separar mejoras medidas localmente de métricas reportadas por terceros.
  - Clasificar en P0/P1/P2/P3 y definir protocolo de experimentos.
- **Aceptación:** `docs/OPTIMIZATIONS.md` existe, distingue vendor claims de benchmarks locales y no promete mejoras no medidas.
- **Test:** revisión del documento y de los enlaces; JSON de estado válido.
- **Estado:** documentado. `public_docs_recall5` y `public_code_recall5` siguen `null`; el baseline es el primer trabajo pendiente.
- **Estimación:** 2 h.

### 22.2 Diseño del chunker/ingestor web

- [x] **Objetivo:** documentar cómo ingestar URLs/páginas web y preparar su información para indexación sin romper el corpus mandatory.
- **Pasos:**
  - Definir extracción HTML con `html.parser` y proyección de texto persistida.
  - Definir chunker estructural JS/TS sobre el código crudo.
  - Definir fetcher inyectable, BFS, límites, dedupe, corpus e índice separados.
  - Reglar criterios de aceptación, riesgos y comandos propuestos.
- **Aceptación:** `docs/WEB_CHUNKING.md` existe; deja claro que **no está implementado**, que no se amplía el allowlist por defecto y que los spans son exactos contra el fichero stored.
- **Test:** revisión del documento; verificar que no aparecen módulos nuevos en `src/`.
- **Estado:** documentado. Los módulos `src/web/`, `src/chunking/html_chunker.py`, `src/chunking/javascript_chunker.py` y los comandos Fire son propuestas futuras.
- **Estimación:** 2 h.

### 22.3 Implementación futura (pendiente, no autorizada en esta sesión)

- [ ] **Objetivo:** convertir el diseño en código opcional sin alterar el pipeline mandatory.
- **Pasos:** tests con fetcher falso → extractores → chunkers → ingestor → CLI/Makefile → verificación de fingerprint.
- **Aceptación:** los ocho criterios de `docs/WEB_CHUNKING.md`, sección 8.
- **Test:** `make lint`, `make test`, `make index` antes/después con fingerprint idéntico.
- **Estimación:** 1–2 días.

### 22.4 Mejoras de retrieval pendientes derivadas del análisis

- [ ] **Objetivo:** ejecutar el protocolo de `docs/OPTIMIZATIONS.md` una vez exista `evaluate`.
- **Pasos:** baseline recall → train/holdout → pesos por campo → cap por archivo → expansión → hybrid/RRF → rerank → prompt.
- **Aceptación:** tabla de ablations en `PROJECT_STATE.json`; default sin regresiones.
- **Test:** `evaluate` + moulinette en local; `make lint` y `make test`.
- **Estimación:** 4–8 h.

---

> **Última regla:** si estás dos horas atascado en una optimización de recall, vuelve al baseline, mide con la moulinette y ataca la categoría de error más frecuente. El proyecto se gana con iteración medida, no con complejidad.
