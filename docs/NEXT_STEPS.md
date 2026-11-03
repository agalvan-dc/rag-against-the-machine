# NEXT_STEPS — Estado actual y qué hacer a continuación

> Documento vivo. La versión detallada del plan está en `PLANNING.md` (sección **1.0** para la guía de indexación sin tecnicismos). El estado máquina-legible está en `PROJECT_STATE.json`.

**Última actualización:** 2026-11-02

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
- **Fase 1, paso 5: tests escritos, implementación pendiente.** `tests/test_tokenizer.py` contiene 26 tests que fijan el contrato de `Tokenizer`; la suite falla en colección hasta implementar la clase.
- **94 tests de Fase 1 en verde antes del paso 5** (`test_offsets.py`, `test_io.py`, `test_walker.py`, `test_chunk.py`, `test_python_chunker.py`, `test_markdown_chunker.py`, `test_text_chunker.py`) y 104 tests totales. `tests/test_tokenizer.py` añade 26 tests de especificación que aún no pasan.
- `make lint` limpio antes del paso 5: flake8 + mypy en 62 archivos. Ahora falla solo por el import de `Tokenizer` en los tests nuevos.
- Estructura completa de `src/` y `tests/`, incluidos los cinco bonus, **solo con docstrings** (sin lógica todavía).
- `README.md` en la raíz, en inglés y con las secciones del Chapter VIII (métricas pendientes).
- Documentación de trabajo en `docs/`: `AGENTS.md`, `PLANNING.md`, `PROJECT_STATE.json`, `NEXT_STEPS.md`, `THEORY.md`, `rag.md`.

### Lo que falta para cerrar la Fase 1

Los pasos 1, 2, 3 y 4 están cerrados. El paso 5 tiene los tests escritos pero no la implementación. La indexación todavía **no se ejecuta**: falta implementar el tokenizer, BM25, la persistencia, el orquestador y los comandos. `make index` fallará hasta implementarlos.

---

## 2. Qué hacer a continuación, en orden

No se salta un paso hasta que su test esté en verde.

| # | Estado | Clase / pieza | Archivo | Qué hace | Test |
|---|---|---|---|---|---|
| 1 | ✅ | Utilidades de texto | `src/utils/io.py`, `src/utils/text.py` | Leer siempre igual, calcular posiciones, recortar rangos | `tests/test_offsets.py`, `tests/test_io.py` |
| 2 | ✅ | `Chunk` | `src/chunking/base.py` | Representa un trozo y valida sus límites | `tests/test_chunk.py` |
| 3 | ✅ | `CorpusWalker` | `src/indexing/walker.py` | Lista los archivos de texto en orden estable | `tests/test_walker.py` |
| 4 | ✅ | `PythonChunker` | `src/chunking/python_chunker.py` | Corta código por funciones, clases, imports y constantes | `tests/test_python_chunker.py` |
| 5 | ✅ | `MarkdownChunker` | `src/chunking/markdown_chunker.py` | Corta documentación por títulos, párrafos, listas y tablas | `tests/test_markdown_chunker.py` |
| 6 | ✅ | `TextChunker` | `src/chunking/text_chunker.py` | Corta el resto de archivos por ventanas de líneas | `tests/test_text_chunker.py` |
| 7 | 🧪 | `Tokenizer` | `src/indexing/tokenizer.py` | Convierte texto en palabras, entendiendo nombres de código; tests escritos, implementación pendiente | `tests/test_tokenizer.py` |
| 8 |  | `BM25Index` | `src/indexing/lexical.py` | Construye el buscador y puntúa la relevancia | `tests/test_bm25.py` |
| 9 |  | `IndexStore` | `src/indexing/store.py` | Guarda y carga el índice sin dejarlo a medias | `tests/test_store.py` |
| 10 |  | `Indexer` | `src/indexing/indexer.py` | Orquesta todos los pasos y muestra progreso | `tests/test_indexer.py` |
| 11 |  | Comandos `index`, `stats`, `show_chunk` | `src/cli.py` | Envoltorio de terminal con Python Fire | `make index` |
| 12 |  | `ChunkInspector` | `src/indexing/inspection.py` | Inspecciona el índice sin modificarlo | `tests/test_inspect.py` |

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
- `PythonChunker` usa `ast`, incluye decoradores, agrupa nodos pequeños y divide clases/funciones enormes o archivos con `SyntaxError`.
- `MarkdownChunker` detecta headings fuera de fences y front matter, construye breadcrumbs y empaqueta secciones por bloques.
- `TextChunker` devuelve un chunk si el archivo cabe; si no, ventanas de líneas con overlap 120 y fallback por caracteres para JSON minificado.
- Todos los chunks cumplen `0 <= first < last <= len(text)`, `text == original[first:last]` y `length <= max_chunk_size`.

### Siguiente: paso 5 — `Tokenizer`

**Archivo:** `src/indexing/tokenizer.py`.

**Estado:** tests escritos (26), implementación pendiente. `tests/test_tokenizer.py` ya define el contrato y falla en colección porque `Tokenizer` aún no existe.

Debe convertir texto en tokens reutilizando la misma normalización en indexación y búsqueda: NFKC, minúsculas después de separar camelCase, identificadores completos más sus partes (`trust_remote_code` → `trust`, `remote`, `code`), rutas y símbolos. Quita stopwords naturales sin destruir sintaxis de código.

**Contrato:** `Tokenizer` expone `tokenize`, `tokenize_query`, `tokenize_chunk` y `split_identifier`; atributos `stopwords`, `use_stemming` y `min_stem_length`. El detalle está en `PLANNING.md`, sección 1.10.

**Test:** `tests/test_tokenizer.py` con 26 casos reales (`Qwen3ForCausalLM`, `FP8_MIN`, rutas, Unicode, stopwords y metadata de chunk).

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

- [ ] `make index` termina en **menos de 5 minutos** (objetivo interno: menos de 90 s sin embeddings).
- [ ] `data/processed/` contiene `chunks.jsonl`, los datos de BM25 y `manifest.json`.
- [ ] Todo trozo cumple `0 <= first < last <= len(text)` y `last - first <= max_chunk_size <= 2000`.
- [ ] Los tres chunkers existen y el de Python y el de Markdown producen cortes distintos.
- [ ] `file_path` conserva el prefijo `data/raw/vllm-0.10.1/` sin normalizar.
- [ ] `make stats` muestra archivos, trozos, longitud media y parámetros de BM25.
- [ ] `make show-chunk` devuelve exactamente el texto del rango guardado.
- [ ] Corpus vacío, archivo inválido, `max_chunk_size` fuera de rango y directorio inexistente no producen traceback.
- [ ] `make lint` y `make test-index` en verde.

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
4. Tuning de recall hasta ≥80 % docs y ≥50 % code en los datasets públicos.
5. Solo entonces, bonus 1 → 2 → 4 → 3 → 5, cada uno con flag y sin romper el modo por defecto.
