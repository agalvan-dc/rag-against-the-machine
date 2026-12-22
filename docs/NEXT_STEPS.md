# NEXT_STEPS — Estado actual y qué hacer a continuación

> Documento vivo. La versión detallada del plan está en `PLANNING.md` (sección **1.0** para la guía de indexación sin tecnicismos). El estado máquina-legible está en `PROJECT_STATE.json`.

**Última actualización:** 2026-12-22

---

## 1. Dónde está el proyecto ahora

### Terminado y verificado

- Fase 0 completa: Docker, dependencias, layout de datos y arnés de tests.
- `Makefile` 100 % dentro de Docker: el host solo necesita `make` y `docker`.
- Imagen `rag-against-the-machine:latest` construida y funcionando (torch CPU, UID/GID del host).
- `make install`, `make lint`, `make lint-strict`, `make test`, `make setup-data`, `make clean` y `make debug` verificados.
- `make setup-data` copió **2585 archivos** del corpus (~26 MB) y los 4 JSON públicos.
- `src/models.py` con los contratos pydantic del subject.
- **Fase 1, paso 1 terminado:** `src/utils/io.py` y `src/utils/text.py` implementados (lectura UTF-8 tolerante, escritura atómica, JSON/JSONL, `line_starts`, `pos_to_char`, `clamp_span`, `sliding_windows`, `normalize_unicode`).
- **Fase 1, paso 2 terminado:** `Chunk` en `src/chunking/base.py` con validación, identificador estable, `from_span` y `search_text`.
- **Fase 1, paso 3 terminado:** `CorpusFile` y `CorpusWalker` en `src/indexing/walker.py`; recorrido determinista, allowlist de 16 extensiones, prefijo lógico intacto.
- **Fase 1, paso 4 terminado:** `PythonChunker`, `MarkdownChunker` y `TextChunker`, más `BaseChunker` y `line_windows` en `src/chunking/base.py`.
- **Fase 1, paso 5 terminado:** `Tokenizer` implementado en `src/indexing/tokenizer.py`. Los 29 tests de `tests/test_tokenizer.py` están en verde: NFKC, identificadores completos y partes, camelCase/snake_case/kebab, versiones, rutas, stopwords, Unicode, deduplicación de query, metadata de chunk y estabilidad del fingerprint de configuración.
- **Fase 1, paso 6 terminado:** `BM25Index` implementado en `src/indexing/lexical.py` y exportado desde `src.indexing`. Construye postings, `df`, longitudes, `avgdl` e IDF precalculado; puntúa con `score`; ordena con `search`; y se serializa con `to_dict`/`from_dict`. El scoring de `search` está vectorizado con NumPy. Los 61 casos de `tests/test_bm25.py` están en verde.
- **Fase 1, paso 7 terminado:** `IndexStore` implementado en `src/indexing/store.py`. Guarda `chunks.jsonl`, `bm25.json.gz` (gzip nivel 1) y `manifest.json` como una generación completa con staging, swap atómico, backup recuperable, checksums SHA-256 y fingerprint estable. Los 35 casos de `tests/test_store.py` están en verde. La persistencia se dividió en módulos pequeños (`constants.py`, `validation.py`, `hashing.py`, `artifacts.py`, `manifest.py`, `store.py`); el mayor tiene 499 líneas.
- **Los `__init__.py` de `src.utils`, `src.chunking` e `src.indexing` ya reexportan las piezas terminadas** (`Tokenizer`, `BM25Index`, chunkers, `Chunk`, `CorpusWalker`, utilidades de I/O y texto), así que el resto del proyecto puede importarlas desde el paquete.
- **Optimización de chunking terminada:** el chunker de Python adjunta comentarios de cabecera, comentarios entre definiciones, comentarios inline y cola del archivo; el de texto empaqueta párrafos completos antes de usar ventanas. Los huecos de cobertura bajaron de 1.642 a 20 archivos y el chunking del corpus completo pasó de 10,0 s a 2,4 s.
- **Vista previa del indexado terminada:** `src/indexing/inspection.py` construye chunks y BM25 en memoria y formatea spans, estadísticas y ranking de una query. El comando `inspect_chunks` de `src/cli.py` permite inspeccionarlo sin `IndexStore` ni retrieval.
- **262 tests de Fase 1, todos en verde (262 passed).** El test de recuento real del corpus ahora deriva el número esperado de archivos de la propia copia de trabajo y exige los mínimos comprometidos (2585 archivos / 2489 indexables), así que los archivos extra ignorados por `.gitignore` ya no producen un falso negativo.
- **Refactor, scoring NumPy e indexación rápida terminados:** la persistencia se repartió en seis módulos de menos de 500 líneas y `BM25Index.search` pasó de un diccionario Python actualizado por posting a un array NumPy acumulado por término. En el corpus local (2.655 archivos, 26.944 chunks, 73.756 términos) las 199 preguntas públicas de `UnansweredQuestions` bajaron de **28,4 s a 1,9 s** (14,8x), con rankings y scores idénticos. La indexación completa bajó de **96–104 s a ~15 s** fusionando chunking, tokenización y fingerprints en `prepare_corpus`, añadiendo `build_from_counts` y solapando la escritura de artefactos. La suite subió a **262 tests**.
- **Fase 1, pasos 8, 9 y 10 terminados:** `Indexer` implementado en `src/indexing/indexer.py` (`IndexResult`, `index(progress=...)`); `stats` y `show_chunk` implementados en `src/cli.py`; helpers de solo lectura `format_stored_index_summary`, `find_chunk` y `format_chunk_detail` en `src/indexing/inspection.py`; `src/config.py` expone `DEFAULT_CORPUS_DIR` y `DEFAULT_INDEX_DIR`; `src/__main__.py` convierte `OSError`/`ValueError` en una línea `error: ...` con exit code 1. **288 tests en verde**, flake8 y mypy limpios en 69 archivos.
- **Índice real generado y verificado:** `data/processed/` contiene `chunks.jsonl` (30 MB), `bm25.json.gz` (6,6 MB) y `manifest.json` (526 KB) para **2.777 archivos, 26.948 chunks, 73.754 términos y 3.764.617 tokens** en la imagen Docker canónica (Python 3.12). La ejecución completa midió **2,31 s** (con caché de disco caliente y hasta 8 workers), muy por debajo del límite de 5 minutos. En Python 3.10 el mismo corpus produce 26.944 chunks / 73.756 términos / 3.764.610 tokens porque `tokenize()` cambió entre versiones; el fingerprint no cambia. `make stats` y `make show-chunk` (por id y por path+offset, con y sin `--raw`) devuelven datos coherentes; el fingerprint es `b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9`.
- Flake8 + mypy limpios con los flags obligatorios en `src` y `tests` (69 archivos); ejecutados en esta sesión con un `.venv` temporal limpio (el host no tiene el entorno del proyecto instalado).
- Estructura completa de `src/` y `tests/`, incluidos los cinco bonus, **solo con docstrings** (sin lógica todavía).
- `README.md` en la raíz, en inglés y con las secciones del Chapter VIII (métricas pendientes).
- Documentación de trabajo en `docs/`: `AGENTS.md`, `PLANNING.md`, `PROJECT_STATE.json`, `NEXT_STEPS.md`, `THEORY.md`, `rag.md`.

### Lo que falta para cerrar la Fase 1

**Nada: la Fase 1 está cerrada de extremo a extremo.** El índice persistente se puede construir, inspeccionar y consultar por span. `make index` genera `data/processed/`; `make stats` y `make show-chunk` funcionan.

### Estado real de Fase 2 / 3 (actualizado 2026-12-22)

- **Hecho:** `Retriever` + `search`, `SearchPipeline` + `search_dataset`, `evaluate` local (IoU >= 0.05, recall@k macro por pregunta), `EvaluatePipeline`, `AnswerPipeline`, wiring CLI de `answer`/`answer_dataset`, rerank ligero + expansión de evidencia, e ingestión opcional de PDF/HTML.
- **Resultado público validado en Docker (`make search-dataset` + `make evaluate`, índice `data/processed/`, k=5):**
  - Docs (`AnsweredQuestions/dataset_docs_public.json`, 100 preguntas): **90.00% recall@5**, 10 misses, ~4.5 s.
  - Code (`AnsweredQuestions/dataset_code_public.json`, 99 preguntas): **85.86% recall@5**, 14 misses, ~4.5 s.
  - Ambos por encima del 85% y con margen holgado sobre el mínimo obligatorio (80% docs / 50% code).
- **Benchmark 200 queries:** ~4.7 s dentro del contenedor (~7,6 s incluyendo arranque de Docker), frente al límite de 90 s.
- **Validación canónica:** `make lint` (flake8 + mypy, 80 archivos) y `make test` (**375 passed**) en Docker.
- **Ingestión opcional (no altera el corpus mandatory):**
  - `make ingest-pdf INGEST_SOURCE=<pdf|dir> [INGEST_DERIVED=data/derived] [TABLE_MODE=markdown|tsv|json|skip]` → convierte PDF a `.md` derivado con `pdfplumber` (texto + tablas) y fallback `pypdf`; después se indexa con `make index CORPUS_DIR=...`.
  - `make ingest-html INGEST_SOURCE=<html|dir> [INGEST_DERIVED=data/derived]` → conserva `main`/`article`, títulos, párrafos, listas y código; descarta `nav`, `footer`, `script`, `style`, formularios y anuncios.
- **Pendiente:**
  - Validar `answer`/`answer_dataset` end-to-end con `Qwen/Qwen3-0.6B` real (`make model-warmup`).
  - Endurecer generación: presupuesto de tokens real con tokenizer, truncado seguro, fallback limpio, sin tracebacks.
  - Completar los bonuses 1–5 detrás de flags (`serve` sigue stub).

### Auditoría del mandatory, corpus y misses (2026-12-22)

- **Corpus truncado, ya reparado en disco:** `.gitignore` tenía `models/` sin anclar y ocultaba **282 ficheros** de `docs/models/`, `tests/models/` y `vllm/model_executor/models/` (más 7 ignorados por el `.gitignore` del propio upstream). El repo tenía 2585 ficheros frente a los 2874 del tag v0.10.1; eso explicaba 9 misses artificiales en docs y 23 en code (86.00% / 62.63% locales). Se restauraron los 289 ficheros en `tools/vllm-0.10.1` y `data/raw/vllm-0.10.1` y se ancló la regla a `/models/`. **Pendiente en git:** hacer `git add` de esos ficheros para que un checkout limpio conserve el corpus completo.
- **Gate de integridad:** `make index` debe dar **2777 ficheros, 26948 chunks** y fingerprint `b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9`; `make search-dataset` + `make evaluate` reproducen **90.00% docs / 85.86% code** (10 y 14 misses).
- **Por qué hay misses y por qué son "perfectas o misses":** el 100 % son de ordenación dentro del top-5 (18/24 tienen chunk válido en el pool BM25 de 100; 1 GT de code es imposible: span de 12 caracteres con IoU máximo 0.009 < 0.05). Con un único source GT por pregunta y umbral duro `IoU >= 0.05`, `recall` es binario por pregunta: o un chunk solapa el span o ninguno lo hace. Techo empírico a `k=100`: 98.00% docs / 98.99% code; 0 misses sin trampa no es alcanzable.
- **Generalización:** mejoras con señales generales y ablaciones por split (BM25F por campos, `b=0.5` → code 87.88%, híbrido léxico + `0.3·cosine` → docs 92.00% / code 86.87%), sin `max_per_file` agresivo ni reglas por `question_id`.
- **Hardening:** eliminado el comentario-instruccion de `src/__main__.py` (E265/E501) y `tests/test_retrieval_rerank.py` hace skip si falta `data/processed`. `make lint` (80 archivos) y `make test` (375/375) verdes en Docker tras la restauración.

---

## 2. Qué hacer a continuación, en orden

> **Tutorial extendido para los pasos 10 y 11:** firmas, métodos, valores de
> retorno, imports, tests y errores frecuentes en
> [`TUTORIAL_STEP8_9.md`](TUTORIAL_STEP8_9.md).

No se salta un paso hasta que su test esté en verde.

| # | Estado | Clase / pieza | Archivo | Qué hace | Test |
|---|---|---|---|---|---|
| 1 | ✅ | Utilidades de texto | `src/utils/io.py`, `src/utils/text.py` | Leer siempre igual, calcular posiciones, recortar rangos | `tests/test_offsets.py`, `tests/test_io.py` |
| 2 | ✅ | `Chunk` | `src/chunking/base.py` | Representa un trozo y valida sus límites | `tests/test_chunk.py` |
| 3 | ✅ | `CorpusWalker` | `src/indexing/walker.py` | Lista los archivos de texto en orden estable | `tests/test_walker.py` |
| 4 | ✅ | `PythonChunker` | `src/chunking/python_chunker.py` | Corta código por funciones, clases, imports y constantes | `tests/test_python_chunker.py` |
| 5 | ✅ | `MarkdownChunker` | `src/chunking/markdown_chunker.py` | Corta documentación por títulos, párrafos, listas y tablas | `tests/test_markdown_chunker.py` |
| 6 | ✅ | `TextChunker` | `src/chunking/text_chunker.py` | Corta el resto de archivos por párrafos y, si hace falta, por ventanas | `tests/test_text_chunker.py` |
| 7 | ✅ | `Tokenizer` | `src/indexing/tokenizer.py` | Convierte texto en palabras, entendiendo nombres de código, rutas y versiones | `tests/test_tokenizer.py` |
| 8 | ✅ | `BM25Index` | `src/indexing/lexical.py` | Construye el buscador y puntúa la relevancia con NumPy | `tests/test_bm25.py` |
| 9 | ✅ | `IndexStore` | `src/indexing/{store,manifest,artifacts}.py` | Guarda y carga el índice sin dejarlo a medias | `tests/test_store.py` |
| 10 | ✅ | `Indexer` | `src/indexing/indexer.py` | Orquesta `prepare_corpus`, BM25 y `IndexStore.save`; devuelve `IndexResult` | `tests/test_indexer.py` |
| 11 | ✅ | Comandos `index`, `stats`, `show_chunk` | `src/cli.py` | Construyen, resumen e inspeccionan el índice persistido | `tests/test_cli.py` |
| 12 | ✅ | Inspección y vista previa | `src/indexing/inspection.py` | Vista previa en memoria + `stats`/`show_chunk` de solo lectura | `tests/test_inspect.py` |

### Pasos 3 y 4 completados

**`src/indexing/walker.py`**

- `CorpusFile(logical_path, absolute_path, size)` es inmutable y valida que la ruta lógica sea relativa, sin `..`, y que el tamaño no sea negativo.
- `CorpusWalker(corpus_dir, extensions=..., ignored_dirs=..., logical_prefix=...)` recorre el corpus y expone `walk() -> Iterator[CorpusFile]`.
- Ordena por `as_posix()`, filtra 16 extensiones de texto y salta `.git`, `__pycache__`, `.venv`, `node_modules` y cachés.
- Conserva el prefijo `data/raw/vllm-0.10.1/`; si la carpeta no existe, no es un directorio o no hay archivos indexables, lanza un error claro.
- Corpus real verificado: **2585 archivos regulares**, **2489 indexables** (los 96 restantes son imágenes o archivos sin extensión de texto).

**`src/chunking/base.py`, `python_chunker.py`, `markdown_chunker.py`, `text_chunker.py`**

- `BaseChunker` valida `1 <= max_chunk_size <= 2000` y define el contrato `chunk(text, *, file_path) -> list[Chunk]`.
- `line_windows` parte por líneas cuando puede y por caracteres cuando no; es la base de los tres fallbacks.
- `PythonChunker` usa `ast`, incluye decoradores, agrupa nodos pequeños y divide clases/funciones enormes o archivos con `SyntaxError`. También adjunta al siguiente bloque los comentarios de cabecera, los comentarios entre definiciones, el comentario inline de la línea del nodo y la cola del archivo.
- `MarkdownChunker` detecta headings fuera de fences y front matter, construye breadcrumbs y empaqueta secciones por bloques.
- `TextChunker` devuelve un chunk si el archivo cabe; si no, empaqueta párrafos completos (runs de líneas no vacías) y solo usa ventanas de líneas con overlap 120 cuando un párrafo supera el límite. Los huecos entre párrafos no se indexan porque no contienen términos.
- Todos los chunks cumplen `0 <= first < last <= len(text)`, `text == original[first:last]` y `length <= max_chunk_size`.

### Cerrado: paso 5 — `Tokenizer`

**Archivo:** `src/indexing/tokenizer.py`.

**Estado:** implementado y verde. Normaliza NFKC, extrae versiones (`0.10.1`) e identificadores, conserva el token completo y añade sus partes (`trust_remote_code` → `trust`, `remote`, `code`), separa camelCase (`Qwen3ForCausalLM` → `qwen3`, `causal`, `lm`), filtra stopwords naturales sin tocar `not`, `no`, `only`, `all`, `any` ni nombres cortos de código, y deduplica solo en query. `tokenize_chunk` usa `chunk.search_text` para incluir ruta, símbolo y breadcrumb.

**Contrato:** `Tokenizer` expone `tokenize`, `tokenize_query`, `tokenize_chunk` y `split_identifier`; atributos `stopwords`, `use_stemming` y `min_stem_length`. El detalle está en `PLANNING.md`, sección 1.10.

**Test:** `tests/test_tokenizer.py` con 26 casos reales (`Qwen3ForCausalLM`, `FP8_MIN`, rutas, Unicode, stopwords y metadata de chunk).

### Cerrado: paso 6 — `BM25Index`

**Archivo:** `src/indexing/lexical.py`.

**Estado:** implementado y verde. Construye un índice invertido en Python puro sobre los `Chunk` ya tokenizados. Para cada término guarda la lista de `(chunk_index, tf)`; para cada chunk guarda su longitud en tokens; y globalmente guarda `n_chunks`, `avgdl`, `df` e IDF precalculado. Al buscar acumula la puntuación BM25 de los términos de la query y devuelve los `k` mejores con desempate determinista por índice ascendente.

**Contrato:** `BM25Index(k1=1.5, b=0.75)` expone `build(tokenized_docs)`, `from_chunks(chunks, tokenizer)`, `idf(term)`, `score(query_tokens, chunk_index)`, `search(query_tokens, k)`, `to_dict()`, `from_dict(payload)` y `__len__`. Los atributos públicos son `k1`, `b`, `postings`, `doc_lengths`, `df`, `idf_scores`, `n_chunks` y `avgdl`.

**Detalles que importan:**

- `df` cuenta chunks, no apariciones; `adapter` repetido dos veces en un chunk suma `df=1` para ese chunk.
- `doc_lengths` cuenta tokens con duplicados, así que la normalización por longitud es la de BM25.
- `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, precalculado en `build`.
- `score` y `search` ignoran términos repetidos en la query para no multiplicar el score.
- `k <= 0`, query vacía, índice vacío o `avgdl == 0` devuelven `[]`.
- `search` no devuelve chunks con score cero; los empates se ordenan por índice ascendente.
- `to_dict` solo usa valores serializables a JSON; `from_dict` valida el payload y recalcula `df`, `idf_scores`, `n_chunks` y `avgdl` desde postings y longitudes.

**Test:** `tests/test_bm25.py` con 61 casos: postings, `df`, longitudes, `avgdl`, IDF compartido y único, scores manuales, ranking, empates, `k=0`, término ausente, índice vacío, rebuild con invalidación de caché NumPy, determinismo, parámetros inválidos y round-trip JSON.

### Cerrado: optimización de chunking y vista previa

**Archivos:** `src/chunking/python_chunker.py`, `src/chunking/text_chunker.py`, `src/indexing/inspection.py` y `src/cli.py`.

**Qué se optimizó:**

- Python: cada nodo de primer nivel recibe el contexto no blanco que lo precede, así que los comentarios de cabecera, los comentarios entre definiciones y la cola del archivo llegan al índice. El comentario inline de la línea del nodo también se conserva. Los huecos formados solo por whitespace no generan chunks vacíos.
- Texto y configuración: se empaquetan párrafos completos, entendidos como runs de líneas no vacías, antes de recurrir a ventanas. Solo un párrafo mayor que `max_chunk_size` se parte con `line_windows` y overlap 120. Los separadores en blanco no se indexan.
- Markdown no cambió: ya cortaba por secciones y párrafos. La medición confirma que su estrategia sigue siendo la adecuada.

**Medición sobre el corpus local (2.777 archivos indexables, 26.944 chunks):**

| Métrica | Antes | Después |
|---|---:|---:|
| Tiempo de chunking | 10,0 s | 2,4 s |
| Chunks | 26.463 | 26.944 |
| Longitud media / mediana | 937,5 / 946 | 931,4 / 954 |
| p95 / máximo | 1.984 / 2.000 | 1.968 / 2.000 |
| Archivos con huecos de cobertura | 1.642 | 20 |
| Chunks que empiezan a mitad de línea | 2.923 | 2.563 |
| Chunks que terminan a mitad de línea | 246 | 60 |

Los 20 huecos restantes son BOM/whitespace inicial y un newline final, no contenido perdido. Todos los spans siguen cumpliendo `0 <= first < last <= len(text)` y `length <= max_chunk_size`.

**Vista previa:** `src/indexing/inspection.py` expone `chunker_for_path`, `collect_chunks`, `format_index_summary`, `format_chunk_report`, `format_query_report` y `build_preview_report`. Construye el índice BM25 en memoria, nunca escribe en `data/processed` y no depende de retrieval. El comando de `src/cli.py` es:

```bash
uv run python -m src inspect_chunks data/raw/vllm-0.10.1/vllm/entrypoints/llm.py \
  --limit 10 --query "openai server" --k 5
```

Dentro del flujo container-only del proyecto:

```bash
make inspect-chunks CHUNK_ARGS="--path data/raw/vllm-0.10.1/vllm/entrypoints/llm.py --limit 10 --query 'openai server' --k 5"
```

Para revisar un directorio sin recorrerlo entero:

```bash
uv run python -m src inspect_chunks data/raw/vllm-0.10.1/docs \
  --max_files 5 --max_chunk_size 1200 --limit 10
```

La salida muestra estadísticas (archivos, chunks, longitudes, idiomas, parámetros BM25 y términos más frecuentes), una tabla con `#`, caracteres, tokens, lenguaje, span, símbolo/breadcrumb, ruta y preview, y opcionalmente el ranking BM25 de la query. `limit` controla cuántos chunks se imprimen y `max_files` limita cuántos archivos de un directorio se leen.

**Tests:** 16 casos en `tests/test_inspect.py` (selección de chunker, recolección archivo/directorio, límites, spans exactos, estadísticas, tabla, ranking, queries vacías/desconocidas, path inexistente y truncado) y 2 casos de wiring en `tests/test_cli.py`.

### Cerrado: paso 7 — `IndexStore`

**Archivo:** `src/indexing/store.py`. **Tests:** `tests/test_store.py`.

**Estado:** implementado y verde. Guarda una generación completa en tres artefactos y la carga validando todo lo que puede corromperse:

| Archivo | Contenido |
|---|---|
| `chunks.jsonl` | Un chunk por línea con `file_path`, `first`, `last`, `text`, `lang`, `symbol`, `breadcrumb` y `tf`. |
| `bm25.json.gz` | Estado de `BM25Index` en JSON canónico comprimido con gzip nivel 1. |
| `manifest.json` | `format_version`, `created_at`, `fingerprint`, `n_chunks`, `n_files`, `max_chunk_size`, `chunker_version`, `k1`, `b`, configuración del tokenizer, hashes/tamaños por archivo, checksums de artefactos y estadísticas. |

**Escritura atómica por generación:** `save()` crea un directorio `.index.staging-*`, escribe `chunks.jsonl`, `bm25.json.gz` y, al final, `manifest.json`. Después intercambia el directorio completo con `os.replace` y conserva el anterior como `.index.backup-*` hasta que el swap termina. Si falla antes del swap, borra el staging; si falla durante el swap, restaura el backup. `load()` recupera un backup si el proceso murió entre los dos renombrados.

**Contrato:** `IndexStore(index_dir)` expone `save(...)`, `load()`, `has_index`, `chunks_path`, `bm25_path` y `manifest_path`. `save` recibe `chunks`, `bm25`, `files`, `max_chunk_size`, `chunker_version`, `tokenizer_config` y un `created_at` opcional para tests. `load()` devuelve `LoadedIndex(chunks, bm25, manifest)`. Las piezas auxiliares exportadas son `IndexManifest`, `ArtifactInfo`, `FileFingerprint`, `hash_file`, `fingerprint_file` y `compute_fingerprint`.

**Validaciones en carga:** JSON válido, campos obligatorios, versión soportada, `n_files == len(files)`, presencia de los dos artefactos, tamaño y SHA-256 de cada artefacto, fingerprint recalculable, gzip válido, payload BM25 válido, `len(chunks) == manifest.n_chunks`, `bm25.n_chunks == manifest.n_chunks` y `k1`/`b` iguales. Cualquier fallo lanza `ValueError` o `FileNotFoundError` con una instrucción para reconstruir el índice, nunca un traceback.

**Fingerprint:** SHA-256 sobre JSON canónico con los hashes por archivo ordenados más `format_version`, `chunker_version`, `max_chunk_size`, `k1`, `b` y la configuración del tokenizer (`TOKENIZER_VERSION`, digest de stopwords, stemming y longitud mínima). `created_at` queda fuera a propósito: el mismo corpus y la misma configuración producen el mismo fingerprint, así que sirve como clave de caché, base del incremental indexing y valor de `/health`.

**Por qué gzip JSON y no JSON plano o pickle:** medido sobre 26.944 chunks y un payload BM25 de 20,27 MB:

| Formato | Tamaño | Comprimir |
|---|---:|---:|
| JSON plano | 20,27 MB | 0,38 s |
| `bm25.json.gz` nivel 1 | 6,84 MB | 1,12 s |
| `bm25.json.gz` nivel 6 | 5,77 MB | 3,86 s |
| `bm25.json.gz` nivel 9 | 5,72 MB | 20,46 s |
| Pickle protocolo 5 | 17,19 MB | 0,32 s |

Gzip reduce el tamaño entre un 66 % y un 72 % frente a JSON plano. El nivel 6 ahorra ~1 MB frente al nivel 1 pero cuesta ~2,7 s más en cada guardado; el nivel 9 apenas mejora el tamaño y multiplica el tiempo por 18. Como el índice se escribe una vez y se lee muchas, se elige **nivel 1** para que la indexación quepa en el presupuesto de ~15 s. La escritura usa `atomic_write_bytes` y `mtime=0`, así que dos builds idénticos producen bytes idénticos.

**Tests:** 35 casos en `tests/test_store.py`: layout, round-trip de chunks/BM25/manifest, hashes y tamaños por archivo, estadísticas, determinismo, fingerprint estable y sensible a contenido/config, índice vacío, índice ausente, manifest corrupto o con campos incoherentes, versión no soportada, fingerprint distinto, `n_chunks`/`n_files` incorrectos, artefacto truncado o con checksum roto, gzip inválido, payload BM25 inválido, parámetros BM25 distintos, fallo antes del swap, fallo durante el swap con restauración del backup y recuperación de backup. Se añadieron 2 tests de `atomic_write_bytes` en `tests/test_io.py` y 3 de `Tokenizer.config()` en `tests/test_tokenizer.py`.

### Cerrado: refactor de persistencia y scoring NumPy

**Persistencia dividida por responsabilidad.** `src/indexing/store.py` tenía 1.072 líneas. Ahora la lógica vive en módulos pequeños y `store.py` conserva la API pública (`IndexStore`, `LoadedIndex`, constantes y reexports):

| Archivo | Líneas | Responsabilidad |
|---|---:|---|
| `src/indexing/constants.py` | 23 | Versiones y nombres de los tres artefactos. |
| `src/indexing/validation.py` | 93 | Validadores de campos y JSON determinista. |
| `src/indexing/hashing.py` | 32 | SHA-256 de archivos por bloques. |
| `src/indexing/artifacts.py` | 198 | Filas de `chunks.jsonl`, JSON canónico, gzip y escritura solapada de artefactos. |
| `src/indexing/manifest.py` | 499 | `FileFingerprint`, `ArtifactInfo`, `IndexManifest` y fingerprint. |
| `src/indexing/store.py` | 436 | `IndexStore`, swap atómico, carga y validación. |

Los imports existentes (`from src.indexing import IndexStore`, `from src.indexing.store import IndexManifest`) siguen funcionando; no cambió ningún formato en disco.

**BM25 vectorizado con NumPy.** `BM25Index` sigue construyendo y serializando postings en Python puro, pero `search` ya no actualiza un `dict` posting a posting:

1. por cada término de la query, convierte su posting list en dos arrays (`chunk_index`, `tf`) y los cachea;
2. acumula el score de todos los chunks en un único `np.ndarray` float64;
3. filtra los scores positivos y ordena con `np.lexsort` por score descendente e índice ascendente, manteniendo el desempate determinista.

El cálculo escalar de `score(query, chunk_index)` se conserva para depuración y tests. `build` y `from_dict` invalidan las vistas NumPy para que un rebuild no deje arrays obsoletos.

**Benchmark (corpus local completo, 2.655 archivos / 26.944 chunks / 73.756 términos, 199 preguntas públicas):**

| Implementación | 199 queries | Por query |
|---|---:|---:|
| Diccionario Python (antes) | 28,4 s | 142,7 ms |
| NumPy (ahora) | 1,9 s | 9,6 ms |

Speedup **14,8x**, con rankings y scores idénticos en las 199 queries.

**Indexación optimizada de 96–104 s a ~15 s.** El pipeline final mide, sobre el corpus local completo:

| Etapa | Antes | Ahora |
|---|---:|---:|
| Chunking + tokenización + fingerprints (`prepare_corpus`) | 90–99 s | 6,8–8,3 s |
| Construcción BM25 (`build_from_counts`) | 4,3–4,5 s | 1,85–1,90 s |
| Guardado (`chunks.jsonl` + `bm25.json.gz`) | 16,9 s | 6,2 s |
| **Total** | **96–104 s** | **~15–16 s** |

La ejecución real de cierre con el índice ya escrito en `data/processed/` midió **2,31 s** de pared en Docker (8 workers, caché de disco caliente) y produjo el fingerprint `b30d0f01…09a9`. La tabla anterior es el desglose conservador medido antes; el límite obligatorio de 5 minutos queda holgado en ambos casos.

Las claves: los workers del pool leen, cortan, tokenizan, cuentan términos y hashean cada archivo en una sola pasada; `build_from_counts` evita recontar tokens; `_bm25_payload` serializa los postings internos sin copiarlos; gzip nivel 1 y `check_circular=False`; y `chunks.jsonl` se escribe en un proceso hijo mientras el padre comprime BM25. Los tokens, spans, rankings y el formato lógico en disco son idénticos a los de la versión secuencial.

**Tests:** 61 casos en `tests/test_bm25.py`, 35 en `tests/test_store.py` y 7 nuevos en `tests/test_corpus.py`. Suite completa: **262 passed**. Flake8 y mypy limpios en 69 archivos.

### Por qué este orden

1. **Primero las posiciones.** Todo resultado es un rango de caracteres; si está mal, nada más importa.
2. **Después el contrato.** `Chunk` obliga a que todos los chunkers produzcan datos válidos.
3. **Después el recorrido.** Sin una lista estable de archivos no hay nada que cortar.
4. **Después los cortadores.** Producen los trozos; se prueban aislados.
5. **Después las palabras.** El tokenizer debe ser el mismo al indexar y al buscar.
6. **Después el buscador.** BM25 solo necesita trozos ya tokenizados.
7. **Después el guardado.** Un índice que no se puede cargar no sirve.
8. **Al final el director y la CLI.** Unen todo y permiten medir el tiempo real.

---

## 3. Cómo trabajar cada paso

1. Leer el docstring del archivo y la tarea correspondiente en `PLANNING.md`.
2. Escribir el test primero con un caso pequeño y un caso límite.
3. Implementar solo lo necesario para que el test pase.
4. Ejecutar:

   ```bash
   make test-index        # tests de la Fase 1
   make lint              # flake8 + mypy obligatorios
   ```

5. Si el test falla por posiciones, arreglarlo **en ese paso**, no en el retrieval.
6. Actualizar `docs/PROJECT_STATE.json` (`last_updated`, `status`, `next_actions`) al cerrar el paso.

---

## 4. Criterios de aceptación de la Fase 1

- [x] `make index` termina en **menos de 5 minutos** (objetivo interno: ~15 s sin embeddings). Medido: **2,31 s** en Docker.
- [x] `data/processed/` contiene `chunks.jsonl`, `bm25.json.gz` y `manifest.json`.
- [x] Todo trozo cumple `0 <= first < last <= len(text)` y `last - first <= max_chunk_size <= 2000`.
- [x] Los tres chunkers existen y el de Python y el de Markdown producen cortes distintos.
- [x] `file_path` conserva el prefijo `data/raw/vllm-0.10.1/` sin normalizar.
- [x] `make stats` muestra archivos, trozos, longitud media y parámetros de BM25.
- [x] `make show-chunk` devuelve exactamente el texto del rango guardado.
- [x] Corpus vacío, archivo inválido, `max_chunk_size` fuera de rango y directorio inexistente no producen traceback.
- [x] `make lint` y `make test-index` en verde.

---

## 5. Comandos útiles

```bash
# Construir y probar el entorno
make install
make lint
make test

# Datos e indexación
make setup-data
make index MAX_CHUNK_SIZE=1200
make stats
make show-chunk CHUNK_ARGS="--chunk_id <id>"

# Tests de la fase
make test-index
make test-bonus

# Limpieza
make clean
```

---

## 6. Después de la Fase 1

1. Retrieval single y batch con `MinimalSource`.
2. `search_dataset`, `answer_dataset`, `evaluate` y los JSON de salida.
3. Generación con Qwen3-0.6B y contexto exacto.
4. [x] Tuning de recall: 90.00% docs y 85.86% code en los datasets públicos (≥85% ambos).
5. Solo entonces, bonus 1 → 2 → 4 → 3 → 5, cada uno con flag y sin romper el modo por defecto.
