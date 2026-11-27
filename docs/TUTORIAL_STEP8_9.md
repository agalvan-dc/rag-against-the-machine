# Tutorial extendido — Paso 8 (`Indexer`) y Paso 9 (`RagCLI`)

> **Para quién es este documento.** Para quien va a cerrar la Fase 1 del
> proyecto: convertir el índice que ya saben guardar y cargar (`IndexStore`)
> en un comando real (`make index`) y en dos comandos de inspección
> (`make stats`, `make show-chunk`).
>
> **Qué no cambia.** Este tutorial no toca `docs/rag.md` ni el formato lógico
> del índice. Los tokens, los spans, el orden determinista, el fingerprint y
> los tres artefactos de `data/processed/` siguen siendo exactamente los
> mismos. Solo se añade la capa que los orquesta y los expone por CLI.

---

## 0. Mapa mental

El pipeline que ya existe se puede resumir así:

```text
CorpusWalker
    -> chunkers (Python / Markdown / Text)
    -> Chunk[]                  spans exactos y validados
    -> Tokenizer                términos de búsqueda
    -> BM25Index                postings, df, idf, avgdl
    -> IndexStore.save()        chunks.jsonl + bm25.json.gz + manifest.json
```

Lo que falta es el director de orquesta y la puerta de entrada:

```text
RagCLI.index
    -> Indexer.index
         -> prepare_corpus          (chunking + tokenización + conteos + hashes)
         -> BM25Index.build_from_counts
         -> IndexStore.save
    -> IndexResult                 (resumen para imprimir)

RagCLI.stats
    -> IndexStore.load
    -> format_stored_index_summary

RagCLI.show_chunk
    -> IndexStore.load
    -> find_chunk
    -> format_chunk_detail
```

La regla de oro: **la CLI no hace trabajo fino**. Valida lo justo, delega y
formatea. El `Indexer` tampoco hace trabajo fino: solo llama en el orden
correcto a piezas que ya están probadas.

### Estado de partida real

| Pieza | Estado |
|---|---|
| `prepare_corpus`, `PreparedCorpus` | Implementados y verificados. |
| `BM25Index.build_from_counts` | Implementado y verificado. |
| `IndexStore.save/load`, `LoadedIndex` | Implementados y verificados. |
| `src/indexing/indexer.py` | Solo docstring: falta la clase `Indexer`. |
| `src/cli.py` | Solo `version` e `inspect_chunks`. |
| `src/config.py` | Solo docstring: faltan las constantes de rutas. |
| `src/api.py`, comando `serve` | Pendientes del bonus 5. |

Por eso el orden correcto es **primero el paso 8 (`Indexer`), después el paso
9 (CLI)**. El paso 9 sin el paso 8 solo serviría para envolver una función
que no existe.

---

## 1. Contrato que no se puede romper

Antes de escribir una línea, ten claras estas invariantes. Cualquier atajo
que las rompa se notará en retrieval, en la evaluación o en el evaluador.

| Invariante | Dónde se garantiza |
|---|---|
| `0 <= first < last <= len(original)` | `Chunk.__post_init__` y `Chunk.from_span`. |
| `last - first <= max_chunk_size <= 2000` | `Chunk` y `BaseChunker`. |
| `text == original[first:last]` | Los chunkers construyen con `from_span`. |
| Orden determinista de archivos y chunks | `CorpusWalker` + `prepare_corpus`. |
| Mismo tokenizer al indexar y al buscar | `Tokenizer` compartido; su `config()` entra en el fingerprint. |
| Fingerprint estable | `compute_fingerprint` excluye `created_at`. |
| Formato en disco | `chunks.jsonl`, `bm25.json.gz`, `manifest.json`. |
| Guardado atómico | `IndexStore.save` (staging + swap + backup). |

### Qué contiene cada artefacto

| Archivo | Contenido | Quién lo escribe |
|---|---|---|
| `chunks.jsonl` | Un chunk por línea: `file_path`, `first`, `last`, `text`, `lang`, `symbol`, `breadcrumb`, `tf`. | `IndexStore.save` |
| `bm25.json.gz` | Estado interno de `BM25Index`: `k1`, `b`, `n_chunks`, `avgdl`, `doc_lengths`, `df`, `idf_scores`, `postings`. | `IndexStore.save` |
| `manifest.json` | Versión, fingerprint, configuración, hashes por archivo, checksums de artefactos y estadísticas. | `IndexStore.save` |

`manifest.json` se escribe **al final**. Es la marca de commit: si existe y
valida, la generación está completa.

---

## 2. Paso 8 — `Indexer`

**Archivo:** `src/indexing/indexer.py`.

### 2.1 Responsabilidad

El `Indexer` responde a una sola pregunta: *¿cómo se pasa de un directorio de
corpus a una generación de índice válida y cargable?*

Hace:

1. Validar la configuración barata (`max_chunk_size`, `workers`, `k1`, `b`).
2. Crear el `Tokenizer` que se usará también en retrieval.
3. Llamar a `prepare_corpus` una sola vez.
4. Construir BM25 desde los conteos ya calculados.
5. Guardar la generación con `IndexStore.save`.
6. Devolver un resumen con tiempos y metadatos.

No hace:

- recorrer archivos a mano;
- elegir chunker por extensión;
- tokenizar otra vez;
- escribir JSON o gzip;
- imprimir el resumen final (eso es de la CLI);
- decidir rutas por defecto (eso es de `config.py` y de la CLI).

### 2.2 Imports exactos

```python
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from src.chunking import MAX_CHUNK_SIZE
from src.indexing.corpus import prepare_corpus
from src.indexing.lexical import BM25Index
from src.indexing.manifest import IndexManifest
from src.indexing.store import IndexStore
from src.indexing.tokenizer import Tokenizer
```

Por qué cada uno:

| Import | Para qué |
|---|---|
| `math` | Validar que `k1` y `b` son finitos antes de leer el corpus. |
| `time` | Medir `elapsed_seconds` con `perf_counter`. |
| `dataclass` | Definir `IndexResult` inmutable. |
| `Path` | Normalizar `corpus_dir` e `index_dir`. |
| `tqdm` | Progreso por fases sin ensuciar el hot path. |
| `MAX_CHUNK_SIZE` | Validar el límite obligatorio de 2000. |
| `prepare_corpus` | Chunking + tokenización + conteos + fingerprints en una pasada. |
| `BM25Index` | Construir el buscador desde los conteos. |
| `IndexManifest` | Tipo del manifest que devuelve `save`. |
| `IndexStore` | Persistencia atómica y validada. |
| `Tokenizer` | Tokenizer por defecto y configuración para el fingerprint. |

### 2.3 `IndexResult`: qué devuelve `index()`

```python
@dataclass(frozen=True)
class IndexResult:
    """Resumen de una generación de índice recién construida.

    Attributes:
        index_dir: Directorio donde se escribió la generación.
        n_files: Número de archivos con fingerprint en el manifest.
        n_chunks: Número de chunks almacenados.
        n_terms: Tamaño del vocabulario BM25 (términos distintos).
        n_tokens: Suma de longitudes de todos los chunks, en tokens.
        elapsed_seconds: Tiempo de pared de todo el pipeline.
        manifest: Manifest completo de la generación.
    """

    index_dir: Path
    n_files: int
    n_chunks: int
    n_terms: int
    n_tokens: int
    elapsed_seconds: float
    manifest: IndexManifest

    @property
    def fingerprint(self) -> str:
        """Return the stable corpus fingerprint of this generation."""
        return self.manifest.fingerprint
```

Por qué un dataclass y no un `dict`:

- la CLI y los tests acceden a campos con tipos claros;
- mypy detecta errores antes de ejecutar;
- el manifest viaja completo, así que `stats` o `/health` pueden reutilizarlo;
- no se imprime nada dentro del `Indexer`, lo que hace los tests triviales.

Por qué `elapsed_seconds` está en el resultado y no solo en un log:

- el benchmark de la Fase 1 exige medir el pipeline;
- la CLI puede imprimir el tiempo sin volver a cronometrar;
- los tests pueden comprobar que el presupuesto se respeta sin parsear stdout.

### 2.4 Constructor

```python
class Indexer:
    """Orquesta la construcción y persistencia de una generación de índice.

    Args:
        corpus_dir: Directorio raíz del corpus.
        index_dir: Directorio destino de la generación.
        max_chunk_size: Máximo de caracteres por chunk, de 1 a 2000.
        workers: Procesos para `prepare_corpus`. ``None`` decide solo;
            ``1`` fuerza la ruta secuencial.
        tokenizer: Tokenizer a usar. Si es ``None`` se crea uno por defecto.
        k1: Parámetro de saturación de BM25. Debe ser finito y positivo.
        b: Parámetro de normalización por longitud, entre 0 y 1.

    Raises:
        ValueError: Si algún parámetro está fuera de rango.
    """

    def __init__(
        self,
        corpus_dir: str | Path,
        index_dir: str | Path,
        *,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        workers: int | None = None,
        tokenizer: Tokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}."
            )
        if workers is not None and workers < 1:
            raise ValueError("workers must be at least 1.")
        if not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be finite and greater than 0.")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be finite and between 0 and 1.")

        self.corpus_dir = Path(corpus_dir).expanduser()
        self.index_dir = Path(index_dir).expanduser()
        self.max_chunk_size = max_chunk_size
        self.workers = workers
        self.tokenizer = tokenizer if tokenizer is not None else Tokenizer()
        self.k1 = k1
        self.b = b
```

Decisiones y por qué:

- **`corpus_dir` e `index_dir` son obligatorios.** Las rutas por defecto
  (`data/raw/vllm-0.10.1`, `data/processed`) son una decisión de producto y
  viven en `src/config.py` y en la CLI. Así el `Indexer` es fácil de testear
  con `tmp_path`.
- **`max_chunk_size` se valida en el constructor.** Es barato y falla antes
  de recorrer 2.655 archivos. El mensaje incluye el rango permitido.
- **`workers` se valida aquí, pero la política automática vive en
  `prepare_corpus`.** El `Indexer` no duplica la regla de “64 archivos o más”.
- **`tokenizer` es opcional.** En producción se usa `Tokenizer()`. En tests o
  experimentos se puede pasar uno con stemming; su `config()` se guarda en el
  manifest y entra en el fingerprint.
- **`k1` y `b` se exponen.** Son parámetros de ranking que el manifest ya
  almacena. Validarlos aquí evita descubrir un `ValueError` después de la
  fase más cara.
- **No se valida que `corpus_dir` exista en el constructor.** De eso se
  encargan `prepare_corpus` y `CorpusWalker`, que producen mensajes
  accionables (`FileNotFoundError`, `NotADirectoryError`, `ValueError`).

### 2.5 `index()`: firma, retorno y flujo

```python
    def index(self, *, progress: bool = True) -> IndexResult:
        """Construye, guarda y devuelve una generación completa.

        Args:
            progress: Si es ``True``, muestra una barra de fases con tqdm.
                Los tests la desactivan para no ensuciar la salida.

        Returns:
            Un :class:`IndexResult` con conteos, tiempo, manifest y fingerprint.

        Raises:
            FileNotFoundError: Si el corpus no existe.
            NotADirectoryError: Si `corpus_dir` no es un directorio.
            ValueError: Si el corpus no tiene archivos indexables o la
                configuración es inválida.
            OSError: Si la generación no se puede escribir.
        """
        started = time.perf_counter()
        with tqdm(
            total=3,
            desc="index",
            unit="phase",
            disable=not progress,
        ) as bar:
            prepared = prepare_corpus(
                self.corpus_dir,
                self.tokenizer,
                max_chunk_size=self.max_chunk_size,
                workers=self.workers,
            )
            bar.update()

            bm25 = BM25Index(k1=self.k1, b=self.b)
            bm25.build_from_counts(prepared.term_counts)
            bar.update()

            manifest = IndexStore(self.index_dir).save(
                chunks=prepared.chunks,
                bm25=bm25,
                files=prepared.files,
                max_chunk_size=self.max_chunk_size,
                tokenizer_config=self.tokenizer.config(),
            )
            bar.update()

        return IndexResult(
            index_dir=self.index_dir,
            n_files=manifest.n_files,
            n_chunks=manifest.n_chunks,
            n_terms=len(bm25.postings),
            n_tokens=sum(bm25.doc_lengths),
            elapsed_seconds=time.perf_counter() - started,
            manifest=manifest,
        )
```

Paso a paso, con el “por qué” de cada llamada:

#### 1. `prepare_corpus`

```python
prepared = prepare_corpus(
    self.corpus_dir,
    self.tokenizer,
    max_chunk_size=self.max_chunk_size,
    workers=self.workers,
)
```

Devuelve un `PreparedCorpus` con tres cosas **alineadas por índice**:

```python
@dataclass(frozen=True)
class PreparedCorpus:
    chunks: list[Chunk]
    term_counts: list[dict[str, int]]
    files: dict[str, FileFingerprint]
```

- `chunks[i]` es el chunk `i` en orden determinista.
- `term_counts[i]` es el `Counter` de términos de `chunks[i]`.
- `files[logical_path]` es el SHA-256 y el tamaño del archivo leído.

Por qué esta función y no `collect_chunks` + tokenizar:

- `collect_chunks` solo corta; habría que tokenizar en el padre y perder la
  paralelización.
- `prepare_corpus` hace lectura, chunking, tokenización, conteo y hash en los
  workers. Es la diferencia entre ~90 s y ~7 s en el corpus completo.
- El orden se mantiene porque el pool usa `map` ordenado y los workers
  devuelven filas picklables; el padre reconstruye los `Chunk`.

#### 2. `BM25Index.build_from_counts`

```python
bm25 = BM25Index(k1=self.k1, b=self.b)
bm25.build_from_counts(prepared.term_counts)
```

Por qué no `BM25Index.from_chunks(prepared.chunks, self.tokenizer)`:

- `from_chunks` volvería a tokenizar los 26.944 chunks.
- `build_from_counts` recibe exactamente los conteos que ya calculó
  `prepare_corpus`.
- `df` se deriva del tamaño de cada posting list, así que no hay que recorrer
  los documentos otra vez.

`build_from_counts` **reemplaza** el estado del índice y es atómico: si algo
falla, el índice anterior no se modifica. No devuelve nada; se consulta
después con `bm25.n_chunks`, `bm25.avgdl`, `bm25.postings`, etc.

#### 3. `IndexStore.save`

```python
manifest = IndexStore(self.index_dir).save(
    chunks=prepared.chunks,
    bm25=bm25,
    files=prepared.files,
    max_chunk_size=self.max_chunk_size,
    tokenizer_config=self.tokenizer.config(),
)
```

Devuelve un `IndexManifest` ya validado. Por qué cada argumento:

| Argumento | Por qué |
|---|---|
| `chunks` | Son los spans exactos que se guardarán en `chunks.jsonl`. |
| `bm25` | Se serializa en `bm25.json.gz` y aporta `k1`, `b`, `n_chunks`. |
| `files` | Hashes y tamaños por archivo; base del fingerprint y del incremental. |
| `max_chunk_size` | Debe ser el mismo con el que se cortaron los chunks. |
| `tokenizer_config` | Sin esto, dos tokenizers distintos producirían el mismo fingerprint. |

`save` es atómico:

1. crea un directorio `.index.staging-*`;
2. escribe `chunks.jsonl` y `bm25.json.gz` (en paralelo si hay ≥512 chunks);
3. calcula checksums y escribe `manifest.json` al final;
4. intercambia el directorio con `os.replace`;
5. si algo falla, restaura el backup y deja la generación anterior intacta.

#### 4. `IndexResult`

```python
return IndexResult(
    index_dir=self.index_dir,
    n_files=manifest.n_files,
    n_chunks=manifest.n_chunks,
    n_terms=len(bm25.postings),
    n_tokens=sum(bm25.doc_lengths),
    elapsed_seconds=time.perf_counter() - started,
    manifest=manifest,
)
```

- `n_files` y `n_chunks` salen del manifest, no de contar a mano.
- `n_terms` es el vocabulario (términos distintos), útil para `stats`.
- `n_tokens` es la suma de longitudes; sirve para comprobar `avgdl`.
- `elapsed_seconds` se mide desde antes de `prepare_corpus` hasta después de
  `save`, así que incluye todo el pipeline.
- `manifest` permite imprimir fingerprint, `created_at` y estadísticas sin
  volver a cargar el índice.

### 2.6 Progreso y salida

El `Indexer` **no imprime el resumen final**. Solo muestra progreso si
`progress=True`. La razón es que un `print` dentro del núcleo obliga a
capturar stdout en los tests y mezcla responsabilidades.

La barra actual es por fases (3 pasos) porque `prepare_corpus` no acepta un
callback por archivo. Es una decisión consciente:

- añadir un callback al hot path complica el pool y no mejora el tiempo;
- el pipeline completo tarda ~15 s, así que una barra por fases es suficiente;
- si algún día se quiere progreso por archivo, se añade un
  `on_file: Callable[[int, int], None] | None` a `prepare_corpus` y se llama
  desde el padre al recibir cada resultado del `map` ordenado.

### 2.7 Errores y mensajes

| Situación | Excepción | Quién la lanza |
|---|---|---|
| `corpus_dir` no existe | `FileNotFoundError` | `CorpusWalker` / `prepare_corpus` |
| `corpus_dir` es un archivo | `NotADirectoryError` | `CorpusWalker` |
| Directorio sin archivos indexables | `ValueError` | `CorpusWalker` |
| `max_chunk_size` fuera de `1..2000` | `ValueError` | `Indexer.__init__` |
| `workers < 1` | `ValueError` | `Indexer.__init__` |
| `k1` o `b` inválidos | `ValueError` | `Indexer.__init__` |
| Fallo al escribir o hacer swap | `OSError` | `IndexStore.save` |

Matiz importante: un archivo vacío produce **cero chunks pero un fingerprint
válido**. Eso es un índice vacío legítimo, no un corpus inexistente. Un
directorio sin archivos indexables sí lanza `ValueError`.

No captures estas excepciones dentro del `Indexer`. La CLI y `__main__.py`
deciden cómo presentarlas. Así los tests pueden usar `pytest.raises` y el
usuario recibe un mensaje limpio en el ejecutable.

### 2.8 Tests del paso 8

**Archivo:** `tests/test_indexer.py`.

Casos mínimos:

1. **Generación cargable.** Tres archivos (`.py`, `.md`, `.txt`), indexar,
   `IndexStore.load()` y comprobar layout, conteos y spans.
2. **Determinismo.** Dos ejecuciones sobre el mismo corpus producen el mismo
   fingerprint (aunque `created_at` cambie).
3. **Paralelo vs secuencial.** `workers=1` y `workers=2` producen los mismos
   `chunk_id` y el mismo ranking.
4. **Corpus inexistente.** `FileNotFoundError`.
5. **Directorio vacío.** `ValueError` con “No indexable files”.
6. **Tamaño inválido.** `ValueError` antes de tocar el corpus.
7. **Ranking.** Una query conocida devuelve primero el chunk que contiene el
   término.

Esqueleto:

```python
from pathlib import Path

import pytest

from src.indexing.indexer import Indexer
from src.indexing.store import IndexStore
from src.indexing.tokenizer import Tokenizer


def _write_corpus(root: Path) -> None:
    (root / "a.py").write_text(
        "def alpha():\n    return 'alpha'\n",
        encoding="utf-8",
    )
    (root / "b.md").write_text(
        "# Beta\n\nbeta beta\n",
        encoding="utf-8",
    )
    (root / "c.txt").write_text(
        "gamma gamma gamma\n",
        encoding="utf-8",
    )


def test_indexer_writes_a_loadable_generation(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    index_dir = tmp_path / "index"

    result = Indexer(
        corpus,
        index_dir,
        max_chunk_size=2000,
        workers=1,
    ).index(progress=False)

    loaded = IndexStore(index_dir).load()
    assert result.n_files == 3
    assert result.n_chunks == len(loaded.chunks)
    assert loaded.manifest.n_chunks == result.n_chunks
    assert loaded.manifest.fingerprint == result.fingerprint
    assert all(chunk.length <= 2000 for chunk in loaded.chunks)
    assert all(
        chunk.first < chunk.last
        for chunk in loaded.chunks
    )


def test_indexer_is_deterministic(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    first = Indexer(corpus, tmp_path / "a", workers=1).index(progress=False)
    second = Indexer(corpus, tmp_path / "b", workers=1).index(progress=False)

    assert first.fingerprint == second.fingerprint
    assert first.n_chunks == second.n_chunks


def test_indexer_parallel_matches_sequential(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)

    sequential = Indexer(
        corpus,
        tmp_path / "seq",
        workers=1,
    ).index(progress=False)
    parallel = Indexer(
        corpus,
        tmp_path / "par",
        workers=2,
    ).index(progress=False)

    assert sequential.fingerprint == parallel.fingerprint
    assert sequential.n_chunks == parallel.n_chunks


def test_indexer_rejects_invalid_chunk_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_chunk_size"):
        Indexer(
            tmp_path / "corpus",
            tmp_path / "index",
            max_chunk_size=0,
        )


def test_indexer_rejects_an_empty_directory(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    with pytest.raises(ValueError, match="No indexable files"):
        Indexer(corpus, tmp_path / "index").index(progress=False)


def test_indexer_ranks_the_expected_chunk(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_corpus(corpus)
    index_dir = tmp_path / "index"

    Indexer(corpus, index_dir, workers=1).index(progress=False)
    loaded = IndexStore(index_dir).load()
    tokenizer = Tokenizer()
    results = loaded.bm25.search(tokenizer.tokenize_query("alpha"), 3)

    assert results
    assert "alpha" in loaded.chunks[results[0][0]].text
```

No escribas un test que dependa de `created_at` ni del orden de un `dict`:
el contrato es el fingerprint y los `chunk_id`, no el timestamp.

### 2.9 Criterio de aceptación del paso 8

- [ ] `Indexer(corpus, index_dir).index(progress=False)` crea los tres
      artefactos.
- [ ] `IndexStore(index_dir).load()` valida y devuelve los mismos chunks.
- [ ] Dos ejecuciones producen el mismo fingerprint.
- [ ] `workers=1` y `workers=2` producen los mismos `chunk_id`.
- [ ] Corpus inexistente, directorio vacío y tamaño inválido lanzan errores
      claros.
- [ ] `pytest tests/test_indexer.py` y `make lint` en verde.

---

## 3. Paso 9 — `RagCLI`

**Archivo:** `src/cli.py`.

### 3.1 Constantes de configuración

Antes de la CLI, añade las rutas por defecto a `src/config.py`. Es el sitio
previsto por el docstring del módulo y evita que la CLI tenga rutas mágicas.

```python
"""Runtime configuration and defaults for the RAG pipeline."""

from __future__ import annotations

DEFAULT_CORPUS_DIR = "data/raw/vllm-0.10.1"
"""Corpus root expected by the evaluator."""

DEFAULT_INDEX_DIR = "data/processed"
"""Directory holding the persisted index generation."""
```

No hace falta implementar todavía los objetos de configuración completos.
Estas dos constantes bastan para el paso 9 y no rompen nada.

### 3.2 Imports exactos de `src/cli.py`

```python
from __future__ import annotations

from pathlib import Path

from src.chunking import MAX_CHUNK_SIZE
from src.config import DEFAULT_CORPUS_DIR, DEFAULT_INDEX_DIR
from src.indexing.indexer import Indexer
from src.indexing.inspection import (
    build_preview_report,
    find_chunk,
    format_chunk_detail,
    format_stored_index_summary,
)
from src.indexing.store import IndexStore
```

Por qué:

| Import | Para qué |
|---|---|
| `Path` | Normalizar el `index_dir` que se imprime en `stats`. |
| `MAX_CHUNK_SIZE` | Valor por defecto de `index`. |
| `DEFAULT_CORPUS_DIR`, `DEFAULT_INDEX_DIR` | Rutas canónicas del proyecto. |
| `Indexer` | Orquestador del paso 8. |
| `IndexStore` | Cargar el índice persistido en `stats` y `show_chunk`. |
| `build_preview_report` | Mantener `inspect_chunks` como está. |
| `find_chunk`, `format_chunk_detail`, `format_stored_index_summary` | Helpers de solo lectura del paso 9.5. |

### 3.3 `RagCLI.index`

```python
    def index(
        self,
        max_chunk_size: int = MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
        workers: int | None = None,
    ) -> str:
        """Construye el índice persistido y devuelve un resumen.

        Args:
            max_chunk_size: Máximo de caracteres por chunk, de 1 a 2000.
            corpus_dir: Directorio raíz del corpus.
            index_dir: Directorio destino de la generación.
            workers: Procesos para `prepare_corpus`. ``None`` decide solo.

        Returns:
            Un resumen legible con archivos, chunks, términos, tokens,
            tiempo y fingerprint.

        Raises:
            FileNotFoundError: Si el corpus no existe.
            ValueError: Si la configuración o el corpus no son válidos.
            OSError: Si el índice no se puede escribir.
        """
        result = Indexer(
            corpus_dir,
            index_dir,
            max_chunk_size=max_chunk_size,
            workers=workers,
        ).index()

        return (
            f"Indexed {result.n_chunks} chunks from {result.n_files} files "
            f"under {result.index_dir.as_posix()} in "
            f"{result.elapsed_seconds:.2f}s\n"
            f"  terms:       {result.n_terms}\n"
            f"  tokens:      {result.n_tokens}\n"
            f"  fingerprint: {result.fingerprint}"
        )
```

Por qué así:

- **No duplica la validación.** `Indexer.__init__` ya valida
  `max_chunk_size`, `workers`, `k1` y `b`. La CLI solo transporta.
- **No imprime.** Devuelve un `str`; Python Fire lo imprime al final. Eso
  hace que el test sea una comparación de strings, no una captura de stdout.
- **El resumen incluye el fingerprint.** Es el dato que permite comprobar que
  dos builds son equivalentes y el que usará `/health` en el bonus 5.
- **`index_dir.as_posix()`** evita barras invertidas en Windows y muestra una
  ruta estable en los tests.

Uso:

```bash
uv run python -m src index
uv run python -m src index --max_chunk_size 1200
uv run python -m src index --corpus_dir data/raw/vllm-0.10.1 --workers 4
make index
make index MAX_CHUNK_SIZE=1200 INDEX_ARGS="--workers 4"
```

La salida esperada en el corpus completo es del estilo:

```text
Indexed 26948 chunks from 2777 files under data/processed in 2.31s
  terms:       73754
  tokens:      3764617
  fingerprint: b30d0f01e98ab61e9c08f41d50ee955a401b33b3f3050e00c68d31e6c30909a9
```

Los números exactos dependen del corpus, de la máquina y de la versión de
Python: `tokenize()` cambió entre 3.10 y 3.12, así que el mismo corpus produce
26.944 chunks en 3.10 y 26.948 en 3.12 (el fingerprint no cambia). La imagen
Docker usa 3.12. El contrato es que `n_chunks`, `n_files` y `fingerprint`
coincidan con el manifest.

### 3.4 `RagCLI.stats`

```python
    def stats(self, index_dir: str = DEFAULT_INDEX_DIR) -> str:
        """Carga el índice y devuelve un resumen legible de su contenido.

        Args:
            index_dir: Directorio que contiene la generación.

        Returns:
            Texto con fingerprint, configuración, archivos, chunks,
            longitudes, idiomas, parámetros BM25 y términos frecuentes.

        Raises:
            FileNotFoundError: Si no hay índice en `index_dir`.
            ValueError: Si el manifest o los artefactos no son válidos.
        """
        loaded = IndexStore(index_dir).load()
        return "\n".join([
            f"Index: {Path(index_dir).expanduser().as_posix()}",
            format_stored_index_summary(loaded),
        ])
```

Por qué carga el índice completo:

- `IndexStore.load()` valida checksums, fingerprint, `n_chunks`, `n_files` y
  parámetros BM25. Un `stats` que solo leyera el manifest podría mostrar
  números de un índice corrupto.
- `format_index_summary` necesita los chunks y el `BM25Index` para calcular
  longitudes, idiomas, `avgdl`, vocabulario y términos frecuentes.
- El coste en el corpus completo es de ~2,6 s con la caché de disco caliente
  (~20 s en frío). Es aceptable para un comando de inspección; si algún día
  molesta, se añade un `load_manifest()` ligero para los campos que ya están
  en el manifest.

Salida esperada:

```text
Index: data/processed
Manifest
  fingerprint:    ...
  created_at:     2026-11-04T...
  format_version: 1
  chunker:        v1
  max_chunk_size: 2000
  tokenizer:      version=1 stemming=False
Index statistics
  files:        2777
  chunks:       26948
  characters:   25095767
  chunk length: min=6 median=954 mean=931.3 max=2000
  languages:    markdown=1472, python=22323, text=3153
  BM25:         k1=1.50 b=0.75 n_chunks=26948 avgdl=139.70 vocabulary=73754
  top terms:    ...
```

Uso:

```bash
uv run python -m src stats
uv run python -m src stats --index_dir /tmp/otro-indice
make stats
make stats STATS_ARGS="--index_dir /tmp/otro-indice"
```

### 3.5 `RagCLI.show_chunk`

Firma propuesta:

```python
    def show_chunk(
        self,
        chunk_id: str | None = None,
        path: str | None = None,
        offset: int | None = None,
        index_dir: str = DEFAULT_INDEX_DIR,
        raw: bool = False,
    ) -> str:
        """Devuelve un chunk por identificador o por archivo y posición.

        Args:
            chunk_id: Identificador estable ``chunk-...``.
            path: Ruta lógica exacta almacenada en el índice.
            offset: Offset de carácter dentro de ``path``. Si se omite,
                se devuelve el primer chunk de ese archivo.
            index_dir: Directorio que contiene la generación.
            raw: Si es ``True``, devuelve solo ``chunk.text``.

        Returns:
            El texto exacto del chunk, con una cabecera de metadatos
            salvo que ``raw=True``.

        Raises:
            FileNotFoundError: Si no hay índice en ``index_dir``.
            ValueError: Si la combinación de argumentos no es válida, el
                chunk no existe o el offset no cae dentro de ningún chunk.
        """
        loaded = IndexStore(index_dir).load()
        chunk = find_chunk(
            loaded.chunks,
            chunk_id=chunk_id,
            path=path,
            offset=offset,
        )
        return format_chunk_detail(chunk, raw=raw)
```

Semántica de búsqueda:

| Argumentos | Resultado |
|---|---|
| `chunk_id="chunk-abc"` | El chunk con ese identificador. |
| `path="data/raw/..."` | El primer chunk de ese archivo. |
| `path="data/raw/...", offset=1234` | El chunk cuyo `[first, last)` contiene `1234`. |
| `raw=True` | Solo `chunk.text`, sin cabecera. |
| `chunk_id` + `path` | `ValueError`. |
| `chunk_id` + `offset` | `ValueError`. |
| Ningún argumento | `ValueError`. |
| `offset` sin `path` | `ValueError`. |
| `offset < 0` | `ValueError`. |

Por qué el `chunk_id` no está en `chunks.jsonl`: se deriva de
`file_path`, `first`, `last`, `lang` y `text` en `Chunk.__post_init__`. Al
cargar, se recalcula y sigue siendo estable. No hace falta almacenarlo.

Uso:

```bash
# Por identificador
uv run python -m src show_chunk --chunk_id chunk-1ff4b205d6add563

# Solo el texto exacto, ideal para diff o para pegar en otro sitio
uv run python -m src show_chunk --chunk_id chunk-1ff4b205d6add563 --raw

# Por archivo y offset
uv run python -m src show_chunk \
  --path data/raw/vllm-0.10.1/vllm/entrypoints/llm.py \
  --offset 1200

# Desde el Makefile
make show-chunk CHUNK_ARGS="--chunk_id chunk-1ff4b205d6add563"
make show-chunk CHUNK_ARGS="--path data/raw/vllm-0.10.1/... --offset 1200 --raw"
```

Salida con cabecera:

```text
chunk_id:   chunk-1ff4b205d6add563
file:       data/raw/vllm-0.10.1/vllm/entrypoints/llm.py
span:       [0, 1200) (1200 chars)
lang:       python
symbol:     LLM
breadcrumb: -
<texto exacto del chunk>
```

### 3.6 Helpers de solo lectura (adelanto del paso 10)

Para que la CLI no crezca, añade tres funciones a
`src/indexing/inspection.py`. Son el núcleo del futuro `ChunkInspector` y no
escriben nada.

Imports nuevos:

```python
from src.indexing.store import LoadedIndex
```

`inspection.py` ya importa `Sequence`, `Chunk`, `BM25Index` y `Tokenizer`, así
que no hace falta nada más. No hay ciclo: `store.py` no importa
`inspection.py`.

#### `format_stored_index_summary`

```python
def format_stored_index_summary(loaded: LoadedIndex) -> str:
    """Formatea los metadatos del manifest y el resumen ya existente.

    Args:
        loaded: Índice cargado y validado.

    Returns:
        Texto con fingerprint, configuración y estadísticas de chunks/BM25.
    """
    manifest = loaded.manifest
    tokenizer = manifest.tokenizer
    lines = [
        "Manifest",
        f"  fingerprint:    {manifest.fingerprint}",
        f"  created_at:     {manifest.created_at}",
        f"  format_version: {manifest.format_version}",
        f"  chunker:        v{manifest.chunker_version}",
        f"  max_chunk_size: {manifest.max_chunk_size}",
        (
            "  tokenizer:      "
            f"version={tokenizer.get('version')} "
            f"stemming={tokenizer.get('use_stemming')}"
        ),
        "",
        format_index_summary(
            loaded.chunks,
            loaded.bm25,
            n_files=manifest.n_files,
        ),
    ]
    return "\n".join(lines)
```

Por qué reutiliza `format_index_summary`: ya está probada y muestra archivos,
chunks, longitudes, idiomas, parámetros BM25 y top terms. No dupliques esa
lógica. El `n_files=manifest.n_files` explícito es importante: un fichero puede
tener fingerprint pero no generar ningún chunk (cuerpo vacío o sin contenido
indexable), así que contar rutas distintas de chunks daría un número menor.

#### `find_chunk`

```python
def find_chunk(
    chunks: Sequence[Chunk],
    *,
    chunk_id: str | None = None,
    path: str | None = None,
    offset: int | None = None,
) -> Chunk:
    """Busca un chunk por identificador o por archivo y offset.

    Args:
        chunks: Chunks en el orden almacenado.
        chunk_id: Identificador estable ``chunk-...``.
        path: Ruta lógica exacta.
        offset: Offset de carácter dentro de ``path``.

    Returns:
        El chunk que coincide.

    Raises:
        ValueError: Si los argumentos son ambiguos, el chunk no existe o
            el offset no cae dentro de ningún chunk del archivo.
    """
    if chunk_id is not None:
        if path is not None or offset is not None:
            raise ValueError(
                "Use either chunk_id or path/offset, not both."
            )
        for chunk in chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        raise ValueError(f"Chunk '{chunk_id}' not found in the index.")

    if path is None:
        raise ValueError("Provide chunk_id or path.")
    if offset is not None and offset < 0:
        raise ValueError("offset must be non-negative.")

    matches = [chunk for chunk in chunks if chunk.file_path == path]
    if not matches:
        raise ValueError(f"No chunks stored for path '{path}'.")
    if offset is None:
        return matches[0]

    for chunk in matches:
        if chunk.first <= offset < chunk.last:
            return chunk

    raise ValueError(
        f"Offset {offset} is not inside any chunk of '{path}' "
        f"(stored spans {matches[0].first}..{matches[-1].last})."
    )
```

Por qué `path` debe ser exacto: el índice conserva el prefijo lógico
(`data/raw/vllm-0.10.1/...`). Aceptar sufijos o rutas absolutas haría que dos
archivos con el mismo nombre fueran ambiguos. El usuario puede copiar la ruta
exacta de `stats` o de `chunks.jsonl`.

#### `format_chunk_detail`

```python
def format_chunk_detail(chunk: Chunk, *, raw: bool = False) -> str:
    """Formatea un chunk con su span y metadatos.

    Args:
        chunk: Chunk a mostrar.
        raw: Si es ``True``, devuelve solo ``chunk.text``.

    Returns:
        El texto exacto, precedido por una cabecera salvo en modo raw.
    """
    if raw:
        return chunk.text

    lines = [
        f"chunk_id:   {chunk.chunk_id}",
        f"file:       {chunk.file_path}",
        f"span:       [{chunk.first}, {chunk.last}) ({chunk.length} chars)",
        f"lang:       {chunk.lang}",
        f"symbol:     {chunk.symbol or '-'}",
        f"breadcrumb: {chunk.breadcrumb or '-'}",
        "",
    ]
    return "\n".join(lines) + chunk.text
```

Añade las tres funciones a `__all__`:

```python
__all__ = [
    "build_preview_report",
    "chunker_for_path",
    "collect_chunks",
    "find_chunk",
    "format_chunk_detail",
    "format_chunk_report",
    "format_index_summary",
    "format_query_report",
    "format_stored_index_summary",
    "preview_text",
]
```

### 3.7 Fire y errores sin traceback

`src/__main__.py` ya hace:

```python
fire.Fire(RagCLI)
```

Para que los errores esperables no impriman un traceback, envuelve la llamada:

```python
"""Module entry point: ``uv run python -m src <command>``."""

from __future__ import annotations

import fire

from src.cli import RagCLI


def main() -> None:
    """Dispatch the CLI through Python Fire."""
    try:
        fire.Fire(RagCLI)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None


if __name__ == "__main__":
    main()
```

Por qué:

- `FileNotFoundError` y `NotADirectoryError` son `OSError`; `ValueError` cubre
  validaciones y manifests corruptos.
- `SystemExit` sale con código 1 y un mensaje de una línea, sin traceback.
- Los tests siguen llamando a `RagCLI().index(...)` directamente y usan
  `pytest.raises`; el `try/except` solo afecta al ejecutable.
- No captures `BaseException`: `KeyboardInterrupt` debe seguir funcionando.

### 3.8 Mapeo con el Makefile

No hace falta cambiar el Makefile: los targets ya existen y pasan los
argumentos correctos.

| Comando | Target | Argumentos |
|---|---|---|
| `make index` | `index` | `--max_chunk_size $(MAX_CHUNK_SIZE)` + `$(INDEX_ARGS)` |
| `make stats` | `stats` | `$(STATS_ARGS)` |
| `make show-chunk` | `show-chunk` | `$(CHUNK_ARGS)` |
| `make inspect-chunks` | `inspect-chunks` | `$(CHUNK_ARGS)` (sin cambios) |

Ejemplos:

```bash
make index
make index MAX_CHUNK_SIZE=1200
make index INDEX_ARGS="--workers 4"
make stats
make stats STATS_ARGS="--index_dir /tmp/indice"
make show-chunk CHUNK_ARGS="--chunk_id chunk-1ff4b205d6add563"
make show-chunk CHUNK_ARGS="--path data/raw/vllm-0.10.1/... --offset 1200 --raw"
```

### 3.9 Tests del paso 9

**Archivo:** `tests/test_cli.py`.

Casos mínimos:

1. `index` crea el índice y el string contiene `Indexed`, archivos, chunks y
   fingerprint.
2. `stats` contiene `fingerprint`, `chunks` y `BM25`.
3. `show_chunk` por `chunk_id` devuelve el texto exacto con `raw=True`.
4. `show_chunk` por `path` + `offset` devuelve el chunk correcto.
5. `show_chunk` sin argumentos lanza `ValueError`.
6. `show_chunk` con `chunk_id` y `path` lanza `ValueError`.
7. `stats` con un índice inexistente lanza `FileNotFoundError`.
8. `index` con `max_chunk_size=0` lanza `ValueError`.

Esqueleto:

```python
from pathlib import Path

import pytest

from src.cli import RagCLI
from src.indexing.store import IndexStore


def _build_index(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.py").write_text(
        "def alpha():\n    return 1\n",
        encoding="utf-8",
    )
    (corpus / "b.md").write_text(
        "# Beta\n\nbeta beta\n",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    RagCLI().index(
        max_chunk_size=2000,
        corpus_dir=str(corpus),
        index_dir=str(index_dir),
    )
    return corpus, index_dir


def test_index_stats_and_show_chunk(tmp_path: Path) -> None:
    _, index_dir = _build_index(tmp_path)

    stats = RagCLI().stats(index_dir=str(index_dir))
    assert "fingerprint" in stats
    assert "chunks" in stats
    assert "BM25" in stats

    loaded = IndexStore(index_dir).load()
    chunk = loaded.chunks[0]
    raw = RagCLI().show_chunk(
        chunk_id=chunk.chunk_id,
        index_dir=str(index_dir),
        raw=True,
    )
    assert raw == chunk.text

    detailed = RagCLI().show_chunk(
        chunk_id=chunk.chunk_id,
        index_dir=str(index_dir),
    )
    assert chunk.chunk_id in detailed
    assert chunk.text in detailed


def test_show_chunk_by_path_and_offset(tmp_path: Path) -> None:
    _, index_dir = _build_index(tmp_path)
    loaded = IndexStore(index_dir).load()
    chunk = loaded.chunks[0]

    raw = RagCLI().show_chunk(
        path=chunk.file_path,
        offset=chunk.first,
        index_dir=str(index_dir),
        raw=True,
    )

    assert raw == chunk.text


def test_show_chunk_rejects_ambiguous_arguments(tmp_path: Path) -> None:
    _, index_dir = _build_index(tmp_path)
    loaded = IndexStore(index_dir).load()
    chunk = loaded.chunks[0]

    with pytest.raises(ValueError, match="either"):
        RagCLI().show_chunk(
            chunk_id=chunk.chunk_id,
            path=chunk.file_path,
            index_dir=str(index_dir),
        )


def test_stats_reports_a_missing_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Index not found"):
        RagCLI().stats(index_dir=str(tmp_path / "missing"))


def test_index_rejects_an_invalid_chunk_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_chunk_size"):
        RagCLI().index(
            max_chunk_size=0,
            corpus_dir=str(tmp_path / "corpus"),
            index_dir=str(tmp_path / "index"),
        )
```

### 3.10 Criterio de aceptación del paso 9

- [x] `make index` genera `data/processed/` con los tres artefactos.
- [x] `make index MAX_CHUNK_SIZE=1200` propaga el tamaño al `Indexer`.
- [x] `make stats` muestra fingerprint, archivos, chunks, `avgdl`, `k1`, `b`
      y términos frecuentes.
- [x] `make show-chunk CHUNK_ARGS="--chunk_id ... --raw"` devuelve exactamente
      el texto guardado.
- [x] `make show-chunk CHUNK_ARGS="--path ... --offset ..."` encuentra el chunk
      que contiene el offset.
- [x] Índice inexistente, chunk inexistente, offset fuera de rango y
      argumentos ambiguos no producen traceback.
- [ ] `pytest tests/test_cli.py` y `make lint` en verde.

---

## 4. Orden de implementación recomendado

No saltes pasos: cada uno deja un test en verde.

1. **`src/config.py`**: añade `DEFAULT_CORPUS_DIR` y `DEFAULT_INDEX_DIR`.
2. **`src/indexing/indexer.py`**: `IndexResult` + `Indexer`.
3. **`tests/test_indexer.py`**: corpus diminuto, determinismo, paralelo y
   errores.
4. **`src/indexing/inspection.py`**: `format_stored_index_summary`,
   `find_chunk`, `format_chunk_detail`; actualiza `__all__`.
5. **`src/cli.py`**: `index`, `stats`, `show_chunk`.
6. **`src/__main__.py`**: `try/except` limpio.
7. **`tests/test_cli.py`**: wiring y errores.
8. **Verificación real**:

   ```bash
   make test-index
   make lint
   make index
   make stats
   make show-chunk CHUNK_ARGS="--chunk_id <id> --raw"
   ```

9. **Medición**:

   ```bash
   time make index
   ```

   El presupuesto obligatorio es < 5 minutos; el objetivo interno es ~15 s.
   Anota el tiempo en `docs/PROJECT_STATE.json` y actualiza
   `docs/NEXT_STEPS.md` al cerrar la fase.

---

## 5. Errores frecuentes y cómo evitarlos

| Error | Síntoma | Solución |
|---|---|---|
| Usar `collect_chunks` y tokenizar en el padre | Indexación de ~90 s | Usa `prepare_corpus`; ya paraleliza y cuenta términos. |
| Usar `BM25Index.from_chunks` después de `prepare_corpus` | Tokenizas dos veces | Usa `build_from_counts(prepared.term_counts)`. |
| No pasar `max_chunk_size` a `save` | Fingerprint y manifest con el tamaño equivocado | Pasa siempre `self.max_chunk_size`. |
| No pasar `tokenizer_config` a `save` | Dos tokenizers distintos comparten fingerprint | Pasa `self.tokenizer.config()`. |
| Resolver `file_path` a absoluto | Se rompe el prefijo `data/raw/...` | No toques las rutas; `prepare_corpus` ya produce rutas lógicas. |
| Devolver `Chunk` desde un worker | `MappingProxyType` no es picklable | Los workers devuelven filas; el padre reconstruye `Chunk`. |
| Imprimir el resumen dentro del `Indexer` | Tests tienen que capturar stdout | Devuelve `IndexResult`; imprime la CLI. |
| Duplicar la validación en la CLI | Mensajes distintos según la entrada | Valida en `Indexer`; la CLI solo transporta. |
| Buscar `show_chunk` por sufijo de ruta | Ambigüedad entre archivos homónimos | Usa la ruta lógica exacta del índice. |
| Editar `chunks.jsonl` a mano | `load()` falla por checksum | Reconstruye con `make index`. |
| Esperar `tf` lleno en `chunks.jsonl` | `tf` aparece vacío | Los conteos viven en `PreparedCorpus.term_counts` y en BM25; `tf` es opcional. |
| Usar `stats` como comando rápido | Tarda ~20 s en el corpus completo | Es normal: `load()` valida todo. Un `load_manifest()` ligero es una optimización futura. |

---

## 6. Qué no hacer

- **No cambiar el formato en disco.** Nada de añadir campos a `chunks.jsonl`,
  `bm25.json.gz` o `manifest.json` en este paso. Si algún día hace falta,
  sube `FORMAT_VERSION` y actualiza `IndexStore`.
- **No mover lógica de chunking a la CLI.** La CLI no sabe qué es un
  `PythonChunker`.
- **No escribir en `data/processed` desde `stats` o `show_chunk`.** Son
  operaciones de solo lectura.
- **No usar `Path.resolve()` para las rutas lógicas.** El evaluador espera el
  prefijo `data/raw/vllm-0.10.1/`.
- **No romper `inspect_chunks`.** Sigue funcionando sin `IndexStore`; sus
  tests deben pasar sin cambios.
- **No tocar `docs/rag.md`.** Es la fuente autoritativa del subject.

---

## 7. Checklist final de la Fase 1

- [x] `src/indexing/indexer.py` contiene `IndexResult` e `Indexer`.
- [x] `src/config.py` contiene las dos rutas por defecto.
- [x] `src/cli.py` expone `index`, `stats` y `show_chunk`.
- [x] `src/indexing/inspection.py` expone los tres helpers de solo lectura.
- [x] `src/__main__.py` convierte errores esperables en mensajes limpios.
- [x] `make index` termina en < 5 min (medido 2,31 s en Docker).
- [x] `data/processed/` contiene `chunks.jsonl`, `bm25.json.gz` y
      `manifest.json`.
- [x] `make stats` muestra datos coherentes.
- [x] `make show-chunk` devuelve el texto exacto del span.
- [x] Todos los chunks cumplen `last - first <= 2000`.
- [x] `pytest`, `flake8` y `mypy` en verde.
- [x] `docs/PROJECT_STATE.json` y `docs/NEXT_STEPS.md` actualizados.

---

## Apéndice A — Referencia rápida de APIs

### `prepare_corpus`

```python
prepare_corpus(
    path: str | Path,
    tokenizer: Tokenizer,
    *,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    max_files: int | None = None,
    workers: int | None = None,
) -> PreparedCorpus
```

- **Devuelve:** `PreparedCorpus(chunks, term_counts, files)`.
- **Lanza:** `FileNotFoundError`, `ValueError`.
- **Paralelismo:** automático a partir de 64 archivos, máximo 8 workers;
  `workers=1` fuerza secuencial; `workers=N` usa `min(N, n_files)`.

### `BM25Index.build_from_counts`

```python
BM25Index(k1=1.5, b=0.75).build_from_counts(
    term_counts: Iterable[Mapping[str, int]],
) -> None
```

- **Devuelve:** nada; muta el índice.
- **Lanza:** `ValueError` si `k1`/`b` son inválidos al construir.
- **Por qué:** evita volver a tokenizar y derivar `df` del tamaño de los
  postings.

### `IndexStore.save`

```python
IndexStore(index_dir).save(
    *,
    chunks: Sequence[Chunk],
    bm25: BM25Index,
    files: Mapping[str, FileFingerprint],
    max_chunk_size: int = MAX_CHUNK_SIZE,
    chunker_version: int = CHUNKER_VERSION,
    tokenizer_config: Mapping[str, object] | None = None,
    created_at: str | None = None,
) -> IndexManifest
```

- **Devuelve:** el manifest escrito.
- **Lanza:** `ValueError` si los datos son incoherentes; `OSError` si no se
  puede escribir o intercambiar la generación.
- **Garantía:** si falla, la generación anterior queda intacta.

### `IndexStore.load`

```python
IndexStore(index_dir).load() -> LoadedIndex
```

- **Devuelve:** `LoadedIndex(chunks: tuple[Chunk, ...], bm25: BM25Index,
  manifest: IndexManifest)`.
- **Lanza:** `FileNotFoundError` si falta el índice o un artefacto;
  `ValueError` si el manifest, los checksums, el fingerprint, los conteos o
  los parámetros BM25 no cuadran.

### `IndexManifest`

Campos que usa la CLI:

```python
manifest.fingerprint
manifest.created_at
manifest.n_chunks
manifest.n_files
manifest.max_chunk_size
manifest.chunker_version
manifest.format_version
manifest.k1
manifest.b
manifest.tokenizer
manifest.stats
manifest.files
manifest.artifacts
```

### `Chunk`

Campos que usa `show_chunk`:

```python
chunk.chunk_id
chunk.file_path
chunk.first
chunk.last
chunk.length
chunk.text
chunk.lang
chunk.symbol
chunk.breadcrumb
```

`chunk_id` y `length` son derivados; no se guardan por separado.

### `Tokenizer.config`

```python
Tokenizer().config() -> dict[str, object]
```

Devuelve:

```python
{
    "version": 1,
    "stopwords_sha256": "...",
    "use_stemming": False,
    "min_stem_length": 6,
}
```

Este diccionario debe llegar a `IndexStore.save` para que el fingerprint
cambie si cambian las reglas de tokenización.

---

## Apéndice B — Flujo completo de una ejecución

```text
make index
  -> docker run ... python -m src index --max_chunk_size 2000
     -> fire.Fire(RagCLI)
        -> RagCLI.index(max_chunk_size=2000, ...)
           -> Indexer(corpus_dir, index_dir, ...)
              -> prepare_corpus
                 -> CorpusWalker.walk
                 -> chunker.chunk
                 -> Tokenizer.tokenize_chunk
                 -> Counter(tokens)
                 -> fingerprint_file
              -> BM25Index.build_from_counts
              -> IndexStore.save
                 -> chunks.jsonl
                 -> bm25.json.gz
                 -> manifest.json
           -> IndexResult
        -> print(resumen)
```

```text
make stats
  -> RagCLI.stats
     -> IndexStore.load
        -> valida manifest, checksums, fingerprint, conteos y BM25
     -> format_stored_index_summary
        -> format_index_summary
     -> print(resumen)
```

```text
make show-chunk CHUNK_ARGS="--chunk_id ..."
  -> RagCLI.show_chunk
     -> IndexStore.load
     -> find_chunk
     -> format_chunk_detail
     -> print(texto exacto)
```
