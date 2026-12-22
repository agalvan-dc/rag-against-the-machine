# THEORY — RAG against the machine

> Documento teórico completo para implementar el proyecto entero, mandatory + los cinco bonus.
> Léelo por secciones: no hace falta memorizarlo todo antes de empezar.
> El estado vivo del proyecto está en `PROJECT_STATE.json`; el plan de ejecución en `PLANNING.md`.

---

## Índice

0. [Cómo usar este documento](#0-cómo-usar-este-documento)
1. [Visión completa del sistema](#1-visión-completa-del-sistema)
2. [El corpus y el contrato de datos](#2-el-corpus-y-el-contrato-de-datos)
3. [Fundamentos de recuperación léxica](#3-fundamentos-de-recuperación-léxica)
4. [Tokenización para código y documentación](#4-tokenización-para-código-y-documentación)
5. [Chunking: Python, Markdown y texto](#5-chunking-python-markdown-y-texto)
6. [Índice invertido y persistencia](#6-índice-invertido-y-persistencia)
7. [BM25 y TF-IDF en detalle](#7-bm25-y-tf-idf-en-detalle)
8. [Embeddings semánticos (bonus 1)](#8-embeddings-semánticos-bonus-1)
9. [Hybrid retrieval (bonus 2)](#9-hybrid-retrieval-bonus-2)
10. [Incremental indexing (bonus 3)](#10-incremental-indexing-bonus-3)
11. [Caching (bonus 4)](#11-caching-bonus-4)
12. [Generación con Qwen3-0.6B](#12-generación-con-qwen3-06b)
13. [Local HTTP API (bonus 5)](#13-local-http-api-bonus-5)
14. [Evaluación: recall@k e IoU](#14-evaluación-recallk-e-iou)
15. [Performance, profiling y presupuestos](#15-performance-profiling-y-presupuestos)
16. [Robustez, tests y calidad](#16-robustez-tests-y-calidad)
17. [Packaging: uv, pyproject y Docker](#17-packaging-uv-pyproject-y-docker)
18. [Defensa, recode y preguntas típicas](#18-defensa-recode-y-preguntas-típicas)
19. [Glosario](#19-glosario)
20. [Referencias](#20-referencias)
21. [Optimizaciones e ingesta web (documentos derivados)](#21-optimizaciones-e-ingesta-web-documentos-derivados)

---

## 0. Cómo usar este documento

### 0.1 Orden de lectura recomendado

| Momento | Secciones |
|---|---|
| Antes de escribir código | 1, 2, 3, 4 |
| Al implementar indexación | 5, 6, 7 |
| Al implementar búsqueda | 3, 4, 7, 14 |
| Al implementar respuestas | 12 |
| Al atacar bonus | 8, 9, 10, 11, 13 |
| Antes de la defensa | 14, 15, 16, 17, 18 |
| Antes de tunear retrieval | 21 y `OPTIMIZATIONS.md` |
| Al diseñar ingesta web | 21 y `WEB_CHUNKING.md` |

### 0.2 Regla de oro

El proyecto no se aprueba por tener el código más elegante, sino por **recuperar la región correcta del archivo correcto** y por **no romperse**. La generación con un modelo de 0.6B es secundaria frente a la calidad de retrieval. Optimiza primero el índice, el chunking y el ranking; después el prompt.

### 0.3 Qué significa “teoría necesaria”

No basta con saber que BM25 existe. Necesitas poder explicar y defender:

- por qué un chunk de 800 caracteres supera a uno de 2000 en este corpus,
- por qué `file_path` se compara verbatim,
- qué es exactamente un posting list,
- cómo se calcula `recall@5`,
- por qué un `last - first > 2000` invalida todo el JSON,
- qué hace exactamente `all-MiniLM-L6-v2`,
- cómo se fusionan dos rankings de escalas distintas,
- cómo demuestras que la indexación incremental solo toca un archivo.

---

## 1. Visión completa del sistema

### 1.1 Las cuatro etapas de RAG

RAG (Retrieval-Augmented Generation) separa el conocimiento del modelo:

```text
CORPUS
  │
  ▼
[1] INDEXING ──► índice léxico (BM25) + opcional vectorial
  │
  ▼
[2] RETRIEVAL ──► top-k chunks (file_path + [first, last))
  │
  ▼
[3] AUGMENTING ──► leer spans, filtrar, empaquetar en el prompt
  │
  ▼
[4] GENERATING ──► Qwen3-0.6B ──► respuesta fundamentada
  │
  ▼
[5] EVALUATION ──► recall@k con IoU >= 0.05
```

Cada etapa alimenta a la siguiente. Un fallo en indexing no se arregla con un prompt mejor; un fallo de retrieval no se arregla pidiéndole al modelo “que no alucine”.

### 1.2 Pipeline concreto del subject

```text
data/raw/vllm-0.10.1/
  ├── docs/**.md          ──► Markdown chunker ──┐
  ├── vllm/**.py          ──► Python AST chunker ├──► tokenizer ──► BM25 index
  └── otros texto/config  ──► text chunker ──────┘         │
                                                           ▼
question ──► tokenizer ──► BM25 top-k ──► MinimalSource[] ──► leer spans
                                                           │
                                                           ▼
                                              prompt + Qwen3-0.6B ──► answer
```

### 1.3 Qué es “recuperar bien”

Para cada pregunta del ground truth hay una o más regiones correctas, identificadas por:

- `file_path` exacto,
- `first_character_index`,
- `last_character_index`.

Tu resultado cuenta como acierto si coincide en archivo y se solapa lo suficiente (IoU ≥ 0.05). No hace falta devolver exactamente el mismo span: basta con cubrir parte de la región correcta. Esto permite chunks pequeños y solapados.

### 1.4 Restricciones que condicionan toda la arquitectura

| Restricción | Consecuencia de diseño |
|---|---|
| `max_chunk_size` default 2000, nunca superar | El chunker debe validar el tamaño en caracteres, no en tokens. |
| Indexar en ≤ 5 min | Nada de embeddings por defecto; tokenización eficiente; evitar rereads. |
| 200 preguntas en ≤ 90 s | Cargar índice una vez; scoring sparse; cache de queries. |
| Recall@5 docs ≥ 80 %, code ≥ 50 % | Chunking semántico + BM25 tuning + posible hybrid. |
| `file_path` verbatim | No normalizar a absoluto; conservar `data/raw/vllm-0.10.1/...`. |
| Qwen3-0.6B obligatorio | Prompt corto, contexto seleccionado, `enable_thinking=False`. |
| CLI Fire + tqdm | Métodos Fire, barras en index/batch, errores controlados. |
| pydantic v2 | Contratos validados antes de escribir JSON. |
| uv sync | `pyproject.toml` + `uv.lock` reproducibles. |

### 1.5 Decisión central: léxico primero, semántico después

El mandatory exige TF-IDF o BM25. El corpus tiene muchísimos identificadores exactos (`FP8_MIN`, `_bmm_chunk_fwd_kernel`, `trust_remote_code`), donde BM25 es muy fuerte. Los embeddings ayudan sobre todo en preguntas conceptuales de docs que parafrasean. Por eso:

- **Default:** BM25 code-aware.
- **Bonus 1:** embeddings como índice adicional.
- **Bonus 2:** fusión de ambos rankings.
- Nunca al revés: el sistema debe pasar el mandatory sin descargar embeddings.

---

## 2. El corpus y el contrato de datos

### 2.1 Composición real del corpus

Datos medidos sobre `tools/vllm-0.10.1/`:

| Métrica | Valor |
|---|---|
| Archivos totales | 2874 |
| Tamaño | ~36 MB |
| `.py` | 1763 |
| `.md` | 178 |
| `.json` | 403 |
| `.cu` / `.cuh` | 71 / 66 |
| `.sh` | 66 |
| `.yaml` / `.yml` | 55 / 24 |
| `.txt` | 28 |
| Imágenes y binarios | varios MB; no indexar |

No hace falta indexar imágenes, binarios, `.png`, `.jpg`, `.zip`, `.pt`, `.bin`. Sí conviene indexar texto y configuración: `.py`, `.md`, `.txt`, `.rst`, `.toml`, `.yaml`, `.yml`, `.json`, `.sh`, `.cmake`, `CMakeLists.txt`, `.jinja`, `.h`, `.hpp`, `.cpp`, `.cu`, `.cuh` si el tiempo lo permite. El ground truth público usa `.md`, `.txt`, `.py` y `CMakeLists.txt`.

### 2.2 Ground truth público: qué nos dice

| Dataset | Preguntas | Sources/pregunta | Archivos únicos | Extensiones | Span mediana |
|---|---|---|---|---|---|
| Docs | 100 | 1 | 56 | `.md` 97 %, `.txt` 3 % | ~1162 chars |
| Code | 99 | 1 | 91 | `.py` 100 % | ~878 chars |

Distribución de directorios calientes:

- Docs: `docs/features` (26), `docs/getting_started` (14), `docs/serving` (12), `docs/contributing` (11), `docs/design` (10), `docs/models` (9), `docs/usage` (7).
- Code: `vllm/model_executor` (40), `vllm/distributed` (13), `vllm/v1` (11), `vllm/attention` (6), `vllm/entrypoints` (4), `vllm/compilation` (4).

Consecuencias:

1. El corpus útil para el público es una fracción del repo; no conviene indexar `tests/` masivamente si añade ruido, aunque puede contener respuestas del privado. Una estrategia razonable es indexar todo el texto, pero dar un pequeño prior a `vllm/` y `docs/` en el ranking.
2. Los spans de código pueden empezar en un `@property` o dentro de una función y terminar a mitad de bloque. El chunker no necesita reproducir exactamente el span: necesita solaparse.
3. Los spans de docs suelen empezar en un heading (`### Using API Endpoints`) o al inicio del archivo (`0`). El chunker por headings está alineado con el ground truth.
4. Un solo archivo puede responder varias preguntas (`supported_models.md` aparece 7 veces). El índice debe permitir múltiples chunks del mismo archivo sin colapsarlos.

### 2.3 Los modelos pydantic exactos

El subject fija estos contratos. Se copian literalmente y se pueden ampliar con campos extra, pero no eliminar los existentes.

```python
from typing import List
from uuid import uuid4

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int
```

Notas de implementación:

- Usa `List` de `typing` para coincidir con el subject; `list[...]` también funciona en 3.10 pero no cambies el contrato.
- `RagDataset` con unión `AnsweredQuestion | UnansweredQuestion`: pydantic intentará validar primero `AnsweredQuestion`. Un objeto sin `sources`/`answer` caerá en `UnansweredQuestion`. Es el comportamiento deseado.
- Añadir `model_config = ConfigDict(extra="allow")` solo si necesitas campos extra; por defecto pydantic ignora extras, lo cual es seguro para el grader.
- Serializa con `model_dump_json(indent=2)` o `json.dumps(model.model_dump(), ensure_ascii=False)`. Evita `default=str` innecesario.
- Valida los índices: `first >= 0`, `last > first`, `last - first <= max_chunk_size`. Un `field_validator` puede rechazar sources inválidos antes de escribir.
- No generes `question_id` nuevos para preguntas del dataset: conserva el del input. Para `search` de una query suelta sí puedes generar uno.

### 2.4 El contrato de offsets

Los índices son **posiciones de carácter sobre el texto decodificado**, no bytes, no líneas.

Semántica adoptada: intervalo **half-open** `[first, last)`, igual que el slicing de Python:

```python
span_text = text[first:last]
length = last - first
```

Verificación empírica: en los datasets públicos, `text[first:last]` produce exactamente el fragmento esperado (empieza en un heading o decorador y termina antes del siguiente). Por tanto, half-open es correcto.

Reglas:

1. `0 <= first < last <= len(text)`.
2. `last - first <= 2000` siempre, incluso si el chunker agrupa.
3. El span debe referirse al archivo original, no al texto enriquecido con breadcrumbs.
4. Si un chunk se recorta, recalcula los offsets; nunca uses el inicio del chunk padre.
5. Si lees con `errors="replace"`, el texto puede tener un carácter `�` por cada byte inválido y los offsets cambian respecto al archivo original. Lo importante es que **indexación y generación usen exactamente la misma función de lectura**.
6. `splitlines()` y `readlines()` preservan o eliminan `\n` según opciones; usa `keepends=True` al calcular posiciones por línea. Un `\r\n` cuenta como dos caracteres en Python (`\r` y `\n`), aunque el archivo tenga el par. No normalices line endings después de calcular offsets.
7. Los offsets de `ast` son otra historia: `col_offset` y `end_col_offset` son **bytes UTF-8 dentro de la línea**, no caracteres. Hay que convertirlos (ver §5.2).

Ejemplo de conversión segura:

```python
def line_starts(text: str) -> list[int]:
    starts = [0]
    for line in text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def ast_col_to_char(line: str, byte_col: int) -> int:
    """Convert an AST UTF-8 byte column into a Python character column."""
    raw = line.encode("utf-8")
    return len(raw[:byte_col].decode("utf-8", errors="replace"))
```

### 2.5 Paths

El grader compara `file_path` **verbatim**. No hay tolerancia a:

- paths absolutos (`/home/...`),
- prefijos distintos (`./data/raw/...`),
- `tools/vllm-0.10.1/...`,
- separadores Windows,
- symlinks resueltos a otra ruta.

Por eso:

- El corpus de trabajo debe vivir en `data/raw/vllm-0.10.1/`.
- El indexador recibe `--corpus_dir data/raw` y guarda el path lógico relativo al project root.
- Al emitir, no uses `os.path.abspath`, `Path.resolve()` ni `os.path.relpath` contra el cwd de forma ingenua. Calcula una vez el prefijo lógico y concatena.
- Si el corpus se pasa como absoluto, normaliza a relativo al root del proyecto solo si el resultado empieza por `data/raw/...`; en caso contrario, conserva el path tal cual fue indexado.

Implementación recomendada:

```python
def logical_path(file: Path, corpus_root: Path) -> str:
    # corpus_root = data/raw ; file = data/raw/vllm-0.10.1/docs/features/lora.md
    return file.relative_to(corpus_root.parent).as_posix()
```

Si `corpus_root = Path("data/raw")`, `corpus_root.parent = Path("data")`, y `file.relative_to("data")` devuelve `raw/vllm-0.10.1/...` (falta `data`). Mejor:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
return file.resolve().relative_to(PROJECT_ROOT).as_posix()
```

Pero `resolve()` puede cambiar symlinks. Si el corpus está symlinkeado, usa `file.absolute()` sin resolver, o guarda el path construido al recorrer. La opción más robusta: recorrer con `os.walk(data/raw)` y construir `f"data/raw/{rel}"` manualmente.

### 2.6 Salidas

```text
data/output/search_results/<Scope>/<dataset_basename>.json
data/output/search_results_and_answer/<Scope>/<dataset_basename>.json
```

Ejemplo:

```text
data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

`<Scope>` lo decide el evaluador vía `--save_directory`; no lo hardcodees. Crea el directorio con `mkdir(parents=True, exist_ok=True)` antes de escribir.

### 2.7 JSON de ejemplo

Search:

```json
{
  "search_results": [
    {
      "question_id": "q1",
      "question": "How to configure OpenAI server?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
          "first_character_index": 9867,
          "last_character_index": 10100
        }
      ]
    }
  ],
  "k": 10
}
```

Answer:

```json
{
  "search_results": [
    {
      "question_id": "q1",
      "question": "How to configure OpenAI server?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
          "first_character_index": 9867,
          "last_character_index": 10100
        }
      ],
      "answer": "To configure the OpenAI-compatible server..."
    }
  ],
  "k": 10
}
```

---

## 3. Fundamentos de recuperación léxica

### 3.1 Vocabulario mínimo

| Término | Definición |
|---|---|
| Documento / chunk | Unidad indexada. Aquí, un fragmento de archivo con offsets. |
| Colección | Conjunto de todos los chunks. `N = len(chunks)`. |
| Término | Token normalizado que se indexa. |
| `df(t)` | Número de chunks que contienen `t`. |
| `cf(t)` | Frecuencia total de `t` en la colección. |
| Posting | Par `(chunk_id, frecuencia)` para un término. |
| Posting list | Lista de postings de un término. |
| Índice invertido | Mapa `término -> posting list`. |
| `|D|` | Longitud del chunk en tokens. |
| `avgdl` | Longitud media de los chunks. |
| `k1`, `b` | Parámetros de saturación y normalización de BM25. |

### 3.2 Modelo de bolsa de palabras

Se ignora el orden de las palabras. Cada chunk se representa por las frecuencias de sus términos. Es una simplificación, pero muy eficaz para retrieval y extremadamente rápida.

Limitaciones:

- No captura frases (“load lora adapter” vs “adapter lora load”).
- No captura semántica (“server” vs “endpoint”).
- Sensible a la tokenización.
- El orden se puede recuperar parcialmente con bigramas o proximidad, a coste de índice.

Para este proyecto, el orden importa poco porque los spans y los identificadores son locales. La semántica se cubre con el bonus de embeddings.

### 3.3 TF-IDF

Idea: un término es importante si aparece mucho en un chunk (TF alto) pero poco en la colección (IDF alto).

Una formulación habitual:

```text
tf(t, d)  = 1 + log10(freq(t, d))          si freq > 0
idf(t)    = log10(N / df(t)) + 1
w(t, d)   = tf(t, d) * idf(t)
score(q,d)= Σ_{t∈q} w(t,d)
```

Normalización coseno:

```text
cos(q,d) = (q · d) / (||q|| * ||d||)
```

Si se normalizan los vectores, el producto escalar ya es coseno. Sin normalizar, los chunks largos ganan artificialmente. TF-IDF clásico funciona, pero BM25 suele ser mejor en texto corto y mediano porque satura la frecuencia y normaliza por longitud de forma más suave.

### 3.4 BM25

BM25 (Best Matching 25) es una familia de funciones de ranking probabilísticas. La variante estándar:

```text
score(D, Q) = Σ_{t ∈ Q} IDF(t) * ( f(t,D) * (k1 + 1) )
                              / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )
```

con

```text
IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )
```

- `f(t,D)`: frecuencia del término en el chunk.
- `|D|`: longitud del chunk (en tokens).
- `avgdl`: longitud media.
- `k1`: controla la saturación de la frecuencia. Valores típicos 1.2–2.0. Más alto = la frecuencia sigue sumando más allá de cierto punto.
- `b`: controla la normalización por longitud. `0` = sin normalización; `1` = normalización completa. Típico `0.75`.

Propiedades:

- Un término que aparece 10 veces no puntúa 10 veces más: la fracción satura.
- Un chunk muy largo se penaliza si `b > 0`.
- Un término presente en casi todos los chunks tiene IDF bajo.
- La fórmula de IDF con `ln(1 + ...)` es siempre positiva, evita scores negativos cuando `df > N/2`.

Elección de parámetros para este corpus:

| Parámetro | Rango a probar | Default sugerido |
|---|---|---|
| `k1` | 0.9, 1.2, 1.5, 1.8, 2.0 | 1.5 |
| `b` | 0.5, 0.65, 0.75, 0.85, 1.0 | 0.75 |
| `max_chunk_size` | 600, 800, 1000, 1200, 1500, 2000 | 1200–1500 |
| overlap | 0, 80, 120, 200 | 120 (solo fallback) |

No optimices estos valores contra un solo dataset. Divide las 100 preguntas en train/holdout (por ejemplo 70/30) y confirma que la mejora se mantiene.

### 3.5 Del texto a los términos

El scoring solo es tan bueno como la tokenización. Un tokenizador genérico que parte por espacios y signos de puntuación destruye identificadores:

```text
_bmm_chunk_fwd_kernel  ->  bmm chunk fwd kernel   (si separas por "_")
trust_remote_code      ->  trust remote code
Qwen3ForCausalLM       ->  qwen3 for causal lm   (si separas camelCase)
```

Eso es deseable **si además conservas el token original**:

```text
"_bmm_chunk_fwd_kernel", "bmm", "chunk", "fwd", "kernel"
"trust_remote_code", "trust", "remote", "code"
"Qwen3ForCausalLM", "qwen3", "for", "causal", "lm"
```

Así una pregunta que cita el identificador exacto encuentra el chunk por el token completo, y una pregunta que dice “kernel for bmm chunk forward” también lo encuentra por las partes.

### 3.6 Ranking y top-k

Para cada query:

1. Tokeniza y normaliza.
2. Para cada término, busca su posting list.
3. Acumula scores por `chunk_id` (diccionario `defaultdict(float)`).
4. Ordena o usa un heap para obtener los `k` mayores.
5. Empata de forma determinista (por score descendente, luego `file_path`, luego `first_character_index`).
6. Convierte `chunk_id -> MinimalSource`.
7. Aplica diversificación si hace falta (ver §7.6).

Complejidad:

- Indexación: `O(total_tokens)` para construir postings.
- Query: `O(Σ |posting_list(t)| + C log k)`, donde `C` es el número de chunks candidatos con al menos un término.
- Memoria: `O(unique_terms + total_postings)`.

Para 13k chunks y queries de 5–15 términos, es milisegundos en Python si evitas recorrer todos los chunks.

### 3.7 Recuperación a nivel chunk vs documento

**Chunk-level:** puntúas cada fragmento. Ventaja: precisión de span. Desventaja: un archivo puede tener muchos chunks parecidos y acaparar el top-k.

**Doc-level:** agregas scores por archivo. Ventaja: diversidad de archivos. Desventaja: pierdes la localización exacta; luego hay que elegir el chunk dentro del archivo.

Estrategia recomendada:

1. Rankea chunks.
2. Agrupa por archivo y calcula `file_score = max(chunk_score) + λ * sum(top scores del archivo)` con λ pequeño (0.05–0.15).
3. Selecciona archivos diversos.
4. Dentro de cada archivo, elige el chunk con mayor score que no se solape demasiado con otro ya elegido.

Con un solo source por pregunta, la diversificación es crítica: si los 10 resultados son 10 chunks del mismo archivo equivocado, has perdido 10 slots. Un límite de 2–3 chunks por archivo suele mejorar recall@10 sin dañar recall@5.

### 3.8 Expansión de vecinos

Si un chunk acierta el archivo y la zona, pero su span es pequeño, el IoU puede quedar por debajo de 0.05. Solución: al emitir, expandir el span con los chunks vecinos del mismo archivo, respetando 2000 caracteres.

Ejemplo:

```text
chunk ganador: [1000, 1600)  (600 chars)
GT:            [900, 1900)
si emites [960, 1660) el IoU sube; si emites [1000,1600) ya suele bastar
```

Regla práctica: el span del chunk ganador debe tener al menos 300–500 caracteres o expandirse hacia delante/atrás hasta 800–1200, sin pasar de 2000.

### 3.9 Por qué no embeddings por defecto

- El mandatory exige léxico; añadir embeddings no exime de BM25.
- Añaden descarga de modelo, RAM y tiempo de indexación.
- En código, los identificadores exactos son el 80 % de la señal; un modelo MiniLM de 384 dimensiones no mejora necesariamente `FP8_MIN`.
- El presupuesto de 5 min es más frágil con embeddings.

Úsalos como bonus y como segunda señal para docs.

---

## 4. Tokenización para código y documentación

### 4.1 Objetivo

Convertir texto en una secuencia de términos que maximice la coincidencia entre preguntas humanas y fragmentos técnicos, sin explotar el vocabulario.

### 4.2 Pipeline de normalización

```text
texto
  │
  ├─ Unicode NFKC (normaliza ligaduras, anchos, etc.)
  ├─ lower()
  ├─ separar signos de puntuación
  ├─ preservar identificadores
  ├─ dividir snake_case / camelCase / kebab-case
  ├─ eliminar stopwords (solo palabras naturales)
  ├─ stemming ligero opcional (solo alfabéticas)
  └─ tokens finales
```

Código de referencia:

```python
import re
import unicodedata

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"      # identificadores y palabras
    r"|\d+(?:\.\d+)?"               # números y versiones
    r"|[^\s\w]",                    # símbolos sueltos (opcional)
    re.UNICODE,
)

CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
WORD_RE = re.compile(r"[A-Za-z]+|\d+")


def split_identifier(token: str) -> list[str]:
    parts: list[str] = []
    for chunk in token.split("_"):
        parts.extend(CAMEL_RE.sub(" ", chunk).split())
    return [p.lower() for p in parts if p]


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    for match in TOKEN_RE.finditer(text):
        raw = match.group(0)
        if not raw.strip():
            continue
        low = raw.lower()
        out.append(low)
        parts = split_identifier(raw)
        if len(parts) > 1:
            out.extend(parts)
        # Añadir forma stemizada solo si es alfabética y larga.
        if low.isalpha() and len(low) >= 4:
            stem = light_stem(low)
            if stem != low:
                out.append(stem)
    return out
```

### 4.3 Qué conservar y qué quitar

**Conservar:**

- Nombres completos: `_bmm_chunk_fwd_kernel`, `FP8_MIN`, `Qwen3ForCausalLM`.
- Partes: `bmm`, `chunk`, `fwd`, `kernel`, `fp8`, `min`, `qwen3`, `causal`, `lm`.
- Números y versiones: `0.10.1`, `fp8`, `int4`.
- Nombres de archivo y directorios: `lora`, `openai`, `serving`, `model_executor`.
- Términos de dominio: `vllm`, `kv`, `cache`, `paged`, `attention`.

**Quitar con cuidado:**

- Stopwords naturales: `the`, `a`, `an`, `of`, `to`, `is`, `are`, `what`, `how`, `where`, `can`, `i`, `in`, `on`, `for`, `with`, `and`, `or`, `does`, `do`, `it`, `this`, `that`.
- No quitar `not`, `no`, `without`, `only`, `all`, `any`: cambian la respuesta.
- No quitar palabras cortas de código (`kv`, `lm`, `fp8`, `v1`, `io`, `os`, `id`).
- No aplicar stemming agresivo a identificadores; si se aplica, conservar también la forma original.

### 4.4 Stemming vs lemmatization

- **Stemming** (Porter, Snowball): recorta sufijos (`configuration` → `configur`). Barato, mejora docs, puede romper identificadores.
- **Lemmatization** (spaCy/NLTK WordNet): más caro, mejor lingüísticamente, innecesario aquí.
- **Recomendación:** stemming muy ligero solo para palabras alfabéticas de ≥ 6 letras, y conservar siempre la forma original como token adicional. O no usarlo en la primera versión y medir.

### 4.5 Bigramas y frases

Un bigrama `("lora", "adapter")` ayuda a distinguir “adapter for LoRA” de “LoRA adapter”. Coste: el índice crece y aparecen términos que no existen en queries cortas.

Estrategia: indexar bigramas solo para secuencias de tokens adyacentes dentro de headings, nombres de símbolos y primeras líneas de docstrings. O aplicar un bonus de proximidad en el scoring: si dos términos de la query aparecen a distancia ≤ 3 en el chunk, sumar un pequeño extra. Esto último no requiere índice adicional, solo posiciones; puedes guardar posiciones por chunk o recalcular sobre el texto del top-50.

Para el mandatory no es necesario. Es una palanca de tuning si docs se queda corto.

### 4.6 Campos y pesos (BM25F simplificado)

En vez de un único texto, indexa varios campos:

| Campo | Contenido | Peso sugerido |
|---|---|---|
| `body` | Texto del chunk | 1.0 |
| `path` | Ruta relativa tokenizada | 0.3–0.6 |
| `symbol` | Nombre de función/clase/heading | 0.8–1.2 |
| `breadcrumb` | Headings padres en Markdown | 0.5–0.8 |
| `lang` | `python`, `markdown`, etc. | 0.1 (casi irrelevante) |

Dos implementaciones:

1. **Concatenación ponderada:** añade los tokens del path/symbol repetidos `w` veces al texto indexado. Simple, pero infla `|D|` y `tf`.
2. **BM25F:** calcula `tf` ponderado por campo y una longitud normalizada por campo:

```text
tf_weighted(t,D) = Σ_f w_f * f(t, D_f)
len_weighted(D)  = Σ_f w_f * |D_f|
score = IDF(t) * tf_weighted * (k1+1) / (tf_weighted + k1*(1-b+b*len_weighted/avgdl_weighted))
```

Recomendación: empezar con concatenación ponderada, medir, y pasar a BM25F si hace falta. La concatenación es fácil de explicar y depurar.

### 4.7 Tokenizar la query

- Misma función que en indexación, sin path/symbol.
- Eliminar stopwords.
- Conservar términos únicos para el scoring (la frecuencia de query no suele ayudar; si se usa, aplicar un peso).
- Detectar identificadores: si un token contiene `_` o camelCase, añadir el token completo y sus partes.
- Si la query es vacía o solo stopwords, devolver lista vacía y resultados vacíos (no crash).

Ejemplo:

```text
Query: "What is the default value of trust_remote_code in vLLM's LLM class?"
Tokens: ["default", "value", "trust_remote_code", "trust", "remote", "code",
         "vllm", "llm", "class"]
```

### 4.8 Errores típicos de tokenización

| Error | Efecto | Solución |
|---|---|---|
| Partir por `_` y perder el identificador | No encuentras citas exactas | Añadir token completo + partes |
| `lower()` antes de separar camelCase | `Qwen3ForCausalLM` → `qwen3forcausallm` | Separar camelCase sobre el original, luego lower |
| Quitar stopwords de código | Eliminas `not`, `in`, `is` que son sintaxis | Lista de stopwords solo naturales |
| Stemming de `FP8_MIN` | `fp8_min` → `fp8_min` o basura | No stemizar tokens con `_`, dígitos o mayúsculas internas |
| Indexar el path completo como un token | No coincide con nada | Tokenizar por `/`, `_`, `-`, `.` |
| No normalizar Unicode | `ﬁ` vs `fi` | NFKC |

---

## 5. Chunking: Python, Markdown y texto

### 5.1 Restricciones y objetivos

- **Máximo duro:** 2000 caracteres por source. El default de `--max_chunk_size` es 2000.
- **Objetivo práctico:** 700–1400 caracteres para docs; para código, el tamaño natural de una función/clase, agrupando hasta ~1500.
- **Offsets exactos:** cada chunk debe poder reconstruirse con `text[first:last]`.
- **Dos estrategias distintas:** el subject lo exige. No vale un único splitter para todo.
- **Coherencia semántica:** un chunk debe contener una idea, función, sección o bloque lógico.
- **Overlap:** solo en fallback de ventana; en AST/headings puede ser 0 para no duplicar.
- **Metadata:** `chunk_id`, `file_path`, `lang`, `first`, `last`, `symbol`, `breadcrumb`, `search_text`, `tokens` (opcional).

### 5.2 Python AST chunking

#### Por qué AST

Partir código por líneas o por tamaño rompe funciones, clases y decoradores. El AST te da los límites sintácticos exactos:

- `FunctionDef`, `AsyncFunctionDef`: una función completa.
- `ClassDef`: una clase completa; si es enorme, sus métodos por separado.
- `Module`: imports, constantes y código suelto.
- `Assign`/`AnnAssign`: constantes de módulo (`FP8_MIN`).
- `If`/`Try` a nivel de módulo: bloques de configuración.

#### Algoritmo

1. Lee el archivo completo como `str`.
2. Calcula `line_starts` para mapear `(lineno, col_offset)` a índice absoluto.
3. `tree = ast.parse(text)`.
4. Recorre los nodos de primer nivel (`tree.body`).
5. Para cada nodo:
   - Calcula `start`/`end` en caracteres.
   - Incluye decoradores: `node.decorator_list[0].lineno` si existe.
   - Si el nodo mide ≤ `max_chunk_size`, guárdalo como candidato.
   - Si mide más, recorre sus hijos (`ClassDef.body`, `FunctionDef.body`) y crea subchunks; si un hijo sigue siendo enorme, divide por líneas/statements.
6. Agrupa nodos pequeños consecutivos (imports, constantes) hasta ~1200 caracteres, sin pasar de `max_chunk_size`.
7. Añade un chunk de cabecera si hay imports/docstring de módulo que no se hayan incluido.
8. Si `ast.parse` falla (archivo generado, sintaxis nueva, `.pyi` raro), usa fallback por líneas + ventana.
9. Valida todos los spans.

#### Cálculo de offsets

`ast` da `lineno` (1-based), `col_offset` (bytes UTF-8), `end_lineno`, `end_col_offset` (bytes UTF-8). Para convertir:

```python
def pos_to_char(text: str, line_starts: list[int], lineno: int,
                byte_col: int) -> int:
    # line_starts[lineno-1] es el índice del primer carácter de la línea
    line_start = line_starts[lineno - 1]
    line_end = line_starts[lineno] if lineno < len(line_starts) else len(text)
    line = text[line_start:line_end]
    char_col = ast_col_to_char(line, byte_col)
    return line_start + char_col
```

Cuidado con `end_lineno` cuando el nodo termina al final del archivo. `line_starts` debe tener una entrada extra con `len(text)`.

#### Incluir decoradores

```python
start_line = node.lineno
if getattr(node, "decorator_list", None):
    start_line = min(d.lineno for d in node.decorator_list)
```

El `end_lineno` del nodo no incluye comentarios posteriores. No pasa nada: el span no necesita incluir el comentario.

#### Agrupar sin romper

```python
def pack(nodes, max_chars):
    group = []
    for node in nodes:
        if group and (node.end - group[0].start) > max_chars:
            yield group
            group = []
        group.append(node)
    if group:
        yield group
```

Pero si un nodo individual mide más de `max_chars`, no se puede meter en un grupo: divídelo.

#### Dividir un nodo enorme

Opciones, en orden de preferencia:

1. Si es una clase: chunk por método (cada `FunctionDef` de `ClassDef.body`), más un chunk de cabecera de clase.
2. Si es una función: divide por statements de primer nivel (`node.body`) agrupados.
3. Si un statement sigue siendo enorme: ventana de líneas con overlap 0–100.
4. Si una sola línea supera 2000 (raro, minified/generated): ventana de caracteres con overlap 0.

Nunca devuelvas un chunk de más de 2000. Aunque el ground truth tenga spans mayores (hasta 1997 en docs), tú no puedes.

#### Bonus: enriquecer el texto de búsqueda sin romper offsets

```python
body = text[start:end]
search_text = f"{path_tokens} {symbol} {breadcrumb} {body}"
```

El `body` es lo que se emitirá como span. `search_text` solo se usa para tokenizar/BM25. Los offsets se refieren al `body`.

#### Fallback por líneas

Si no hay AST:

```python
def line_windows(text, max_chars=2000, overlap=120):
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # retroceder hasta un salto de línea para no cortar a mitad
            cut = text.rfind("\n", start + max_chars // 2, end)
            if cut != -1:
                end = cut + 1
        yield start, end
        if end == n:
            break
        start = max(end - overlap, start + 1)
```

Validar que `end > start`.

### 5.3 Markdown chunking

#### Estructura de Markdown

- Front matter (`--- ... ---`) al inicio.
- Headings `#`, `##`, `###`, ... con jerarquía.
- Bloques de código cercados con ``` o ~~~.
- Listas, tablas, blockquotes, HTML.
- Párrafos separados por líneas en blanco.

#### Algoritmo

1. Detecta front matter y trátalo como preámbulo.
2. Recorre línea a línea manteniendo:
   - nivel de heading actual,
   - breadcrumb (lista de headings padres),
   - si estás dentro de un fence,
   - inicio del bloque actual.
3. Cada heading de nivel ≤ 3 inicia una sección nueva. Los headings de nivel 4+ se tratan como subsecciones dentro de la sección.
4. Dentro de una sección, agrupa párrafos/listas/tablas hasta ~1200 caracteres.
5. Nunca cortes un bloque de código cercado si cabe; si no cabe, córtalo por líneas y mantén el fence.
6. El breadcrumb (`docs > features > LoRA > API`) se añade a `search_text`, no al span.
7. Si una sección entera mide ≤ 2000, puedes emitirla completa, incluyendo el heading. Es lo más alineado con el ground truth.
8. Si un párrafo individual mide > 2000, ventana por caracteres/líneas.
9. Los archivos `.md` muy cortos (< 200 chars) se emiten como un solo chunk; no los descartes.

#### Por qué headings

Los spans del ground truth empiezan a menudo exactamente en un heading (`### Using API Endpoints`). Un chunk que empieza en el heading y contiene la explicación y el ejemplo de código tiene una probabilidad alta de solaparse con el GT. Además, el breadcrumb aporta contexto a la query (“LoRA” + “serving” + “API”).

#### Fences

Un fence mal detectado puede hacer que un `#` dentro de un bloque de código se interprete como heading. Trackea:

```python
in_fence = False
fence_char = ""
if line.lstrip().startswith(("```", "~~~")):
    marker = line.lstrip()[:3]
    if not in_fence:
        in_fence = True
        fence_char = marker
    elif marker == fence_char:
        in_fence = False
```

Solo detecta headings cuando `not in_fence`.

#### Front matter

```markdown
---
title: ...
---
```

Si existe, emítelo como chunk separado o únelo al primer heading. No lo descartes: puede contener la respuesta.

### 5.4 Texto plano y configuración

Para `.txt`, `.rst`, `.yaml`, `.toml`, `.json`, `.sh`, `.cu`, `.h`, etc.:

- Si el archivo es pequeño (≤ 2000), un chunk completo.
- Si no, ventana por líneas con overlap 80–150.
- Para `.json` minificado, ventana por caracteres.
- Para `.yaml`/`.toml`, intenta cortar en líneas de clave (no a mitad de una lista).
- Para `.cu`/`.h`, si no hay parser, ventana por líneas respetando llaves si es posible.

No es necesario implementar cinco chunkers; basta con un chunker de texto genérico bien hecho. El subject exige dos estrategias distintas (Python y Markdown/texto).

### 5.5 Chunk ID estable

```python
import hashlib

def chunk_id(path: str, start: int, end: int, version: str) -> str:
    raw = f"{version}|{path}|{start}|{end}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()
```

Ventajas:

- Incremental indexing: sabes si un chunk cambió.
- Cache de queries: puedes invalidar por fingerprint.
- Deduplicación: dos chunks idénticos en el mismo path/span no se duplican.
- No uses `uuid4()` para chunks: rompe la reproducibilidad.

### 5.6 Validación del chunker

Tests obligatorios:

1. **Invariantes:** para cada chunk, `0 <= first < last <= len(text)` y `last - first <= max_chunk_size`.
2. **Reconstrucción:** `text[first:last] == chunk.text`.
3. **Cobertura:** la unión de spans cubre una fracción alta del archivo (≥ 90 %), salvo zonas descartadas conscientemente.
4. **No duplicados exactos:** mismo path + mismos offsets no se emite dos veces.
5. **Archivos vacíos:** no producen chunks, no crash.
6. **Archivos con Unicode:** offsets correctos (emoji, acentos, CJK).
7. **Archivos con CRLF:** offsets correctos.
8. **Archivo Python inválido:** fallback, no crash.
9. **Markdown con fences:** no se detectan headings dentro de código.
10. **Chunk máximo:** un archivo con una línea de 10 000 caracteres se divide.

---

## 6. Índice invertido y persistencia

### 6.1 Estructuras en memoria

```python
from dataclasses import dataclass, field

@dataclass
class Chunk:
    chunk_id: str
    file_path: str
    first: int
    last: int
    text: str
    lang: str
    symbol: str = ""
    breadcrumb: str = ""
    tf: dict[str, int] = field(default_factory=dict)
    length: int = 0
```

```python
@dataclass
class LexicalIndex:
    chunks: list[Chunk]
    postings: dict[str, list[tuple[int, int]]]  # term -> [(chunk_idx, tf)]
    df: dict[str, int]
    doc_len: list[int]
    avgdl: float
    n_chunks: int
    k1: float = 1.5
    b: float = 0.75
    fingerprint: str = ""
```

`postings` usa índices enteros de chunk, no strings, para ahorrar memoria y acelerar.

### 6.2 Construcción

```python
postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
df: dict[str, int] = defaultdict(int)
doc_len: list[int] = []

for idx, chunk in enumerate(chunks):
    tf = Counter(chunk.tokens)
    doc_len.append(len(chunk.tokens))
    for term, freq in tf.items():
        postings[term].append((idx, freq))
        df[term] += 1

avgdl = sum(doc_len) / max(len(doc_len), 1)
```

Optimización: si un término aparece en un solo chunk, puedes guardar `(idx, freq)` igualmente; no merece la pena comprimir para 13k chunks.

### 6.3 Persistencia: formato

Recomendación:

| Archivo | Formato | Contenido |
|---|---|---|
| `chunks.jsonl` | JSON Lines UTF-8 | Un chunk por línea, con metadata y `text` |
| `postings.pkl` | pickle | `dict[str, list[tuple[int,int]]]` + `doc_len` + `df` + `avgdl` |
| `manifest.json` | JSON | Versión, fingerprint, config, stats, hashes de archivos |
| `embeddings.npy` | NumPy | Matriz `(n_chunks, 384)` float32 (bonus) |
| `embeddings_ids.json` | JSON | Orden de `chunk_id` de las filas |
| `query_cache.sqlite` | SQLite | Cache de queries (bonus) |

Alternativas:

- **Todo JSON:** legible, pero lento y grande para postings.
- **SQLite:** robusto, consultas por término, pero más lento para cargar todo en memoria.
- **Pickle:** rápido y compacto; aceptable porque el índice lo genera tu propio programa. No cargues pickles de terceros.
- **Parquet/Arrow:** overkill.

Para 13k chunks, `chunks.jsonl` + `postings.pkl` carga en < 1 s y ocupa decenas de MB.

### 6.4 Escritura atómica

Nunca escribas directamente sobre el índice bueno. Si el proceso muere a mitad, dejas el proyecto inservible.

```python
import os
import tempfile
from pathlib import Path


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
```

Para varios archivos, escribe en un directorio temporal y renombra el directorio, o usa un `manifest.json` que se escribe al final como “commit”. Si el manifest no existe, el índice se considera incompleto.

### 6.5 Manifest

```json
{
  "version": 1,
  "created_at": "2026-10-26T12:00:00Z",
  "corpus_root": "data/raw",
  "max_chunk_size": 2000,
  "chunker_version": "1.0",
  "tokenizer_version": "1.0",
  "bm25": {"k1": 1.5, "b": 0.75},
  "n_files": 2874,
  "n_chunks": 13466,
  "avgdl": 123.4,
  "fingerprint": "sha256:...",
  "files": {
    "data/raw/vllm-0.10.1/docs/features/lora.md": {
      "sha256": "...",
      "size": 15148,
      "mtime_ns": 123456789,
      "chunk_ids": ["...", "..."]
    }
  }
}
```

El fingerprint debe incluir: versión del chunker, tokenizer, `max_chunk_size`, `k1`, `b`, y el hash del conjunto de archivos. Se usa para invalidar caches.

### 6.6 Carga

Al arrancar `search` o `answer`, carga:

1. `manifest.json` (si no existe, error accionable: “run index first”).
2. `chunks.jsonl`.
3. `postings.pkl`.
4. Opcionalmente `embeddings.npy`.

No releas el corpus en retrieval. No reparsees Markdown. El índice debe bastar.

### 6.7 Seguridad y corrupción

- Verifica `manifest["version"]` y `fingerprint`.
- Si `n_chunks` no coincide con las líneas de `chunks.jsonl`, aborta con mensaje claro.
- Si el pickle está corrupto, captura `pickle.UnpicklingError` y sugiere reindexar.
- No cargues un índice generado por otra versión sin avisar.
- En la API, si el índice se recarga mientras hay requests, usa un lock o un snapshot inmutable.

### 6.8 Paths en el índice

Guarda siempre el path lógico (`data/raw/vllm-0.10.1/...`). No guardes paths absolutos: rompen la portabilidad y el grader. Si el proyecto se mueve de directorio, el índice sigue siendo válido.

### 6.9 Tamaño esperado

Estimación:

- 13k chunks × ~1000 chars = 13 MB de texto.
- Tokens: ~150 tokens/chunk = ~2M tokens; postings ~2M entradas → decenas de MB en pickle.
- Embeddings: 13k × 384 × 4 bytes ≈ 20 MB.
- Todo cabe en RAM de sobra.

Si tu índice supera los 500 MB, algo va mal (probablemente estás indexando binarios o duplicando texto).

---

## 7. BM25 y TF-IDF en detalle

### 7.1 Implementación de referencia

```python
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_len: list[int] = []
        self.df: dict[str, int] = {}
        self.avgdl: float = 0.0
        self.n: int = 0

    def build(self, tokenized_docs: list[list[str]]) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: dict[str, int] = defaultdict(int)
        self.doc_len = [len(tokens) for tokens in tokenized_docs]
        for idx, tokens in enumerate(tokenized_docs):
            tf = Counter(tokens)
            for term, freq in tf.items():
                postings[term].append((idx, freq))
                df[term] += 1
        self.postings = dict(postings)
        self.df = dict(df)
        self.n = len(tokenized_docs)
        self.avgdl = sum(self.doc_len) / max(self.n, 1)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if k <= 0 or not query_tokens:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_tokens):
            idf = self.idf(term)
            if idf == 0.0:
                continue
            for idx, freq in self.postings.get(term, []):
                dl = self.doc_len[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]
```

Notas:

- `set(query_tokens)` evita multiplicar por términos repetidos. Si quieres penalizar queries con repetición, usa `Counter` y multiplica el score por `1 + log(qtf)`.
- El desempate por `idx` es determinista pero no semántico. Mejor desempatar por `(score, -file_path, first)`.
- `avgdl` nunca debe ser 0; si no hay chunks, devuelve vacío antes de dividir.
- `idf` se puede precalcular por término al construir, para no recalcular en cada query. Guarda `idf_cache`.

**Implementación del proyecto.** `BM25Index` mantiene los postings en Python puro porque deben serializarse como JSON, pero `search` vectoriza el scoring con NumPy: convierte cada posting list en dos arrays (`chunk_index`, `tf`), acumula todos los términos de la query en un `ndarray` float64 y ordena con `np.lexsort` por score descendente e índice ascendente. Las vistas NumPy se cachean por término y se invalidan al reconstruir el índice. Medido sobre 26.944 chunks y 199 preguntas: 28,4 s → 1,9 s (14,8x) sin cambiar ningún score. El camino escalar de `score(query, chunk_index)` se conserva para depuración y tests.

### 7.2 BM25F con campos

Si quieres priorizar el path o el nombre de símbolo:

```python
FIELD_WEIGHTS = {"body": 1.0, "path": 0.5, "symbol": 1.0, "breadcrumb": 0.6}

def weighted_tf(fields: dict[str, Counter[str]]) -> dict[str, float]:
    merged: dict[str, float] = defaultdict(float)
    for name, tf in fields.items():
        w = FIELD_WEIGHTS[name]
        for term, freq in tf.items():
            merged[term] += w * freq
    return merged
```

Y usa `len_weighted = Σ w_f * |D_f|`, `avgdl_weighted` calculado sobre esos largos. El resto de la fórmula es igual.

Ventaja: una coincidencia en el nombre de la función pesa más que una en un comentario. Es especialmente útil para preguntas de código que citan `get_num_new_matched_tokens`.

### 7.3 TF-IDF alternativo

Si implementas TF-IDF en vez de BM25:

```text
tf = 1 + log(freq)  si freq > 0
idf = log((1 + N) / (1 + df)) + 1
w = tf * idf
score = Σ w_q * w_d / (||w_q|| * ||w_d||)
```

La normalización por longitud es importante. En la práctica, BM25 es más robusto y es la opción recomendada. Puedes implementar ambos y elegir con `--method bm25|tfidf`; el mandatory queda cubierto y ganas capacidad de ablation.

### 7.4 Selección de candidatos y top-k

Para queries con términos muy comunes (`vllm`, `model`), las posting lists pueden ser enormes. Optimizaciones:

1. **Precalcular IDF** y ordenar términos de query por IDF descendente.
2. **Candidatos por intersección:** para queries de ≥ 3 términos, considera solo chunks que contengan al menos 2 términos. Si hay pocos, baja a 1.
3. **Umbral de score:** descarta scores < 10 % del máximo tras una primera pasada.
4. **WAND / block-max:** avanzado, no necesario para 13k chunks.
5. **Top-k con heap:** `heapq.nlargest(k, scores.items(), key=...)` es suficiente.

No recorras los 13k chunks para cada query si puedes recorrer solo las posting lists.

### 7.5 Normalización de scores

Para hybrid necesitas comparar escalas. BM25 no está acotado; cosine está en `[-1, 1]` (o `[0, 1]` con embeddings normalizados y similitud no negativa).

Opciones:

- **Min-max por query:** `s' = (s - min) / (max - min)`. Sensible a outliers.
- **Z-score por query:** `s' = (s - mean) / std`. Mejor si la distribución es aproximadamente normal.
- **Rank-based:** usar solo posiciones (RRF). La más robusta.
- **Score clipping:** `s' = s / (s + c)` para BM25, con `c` calibrado.

Recomendación: RRF para la primera versión; suma ponderada normalizada para experimentar.

### 7.6 Diversificación y selección final

Algoritmo:

```text
1. Rankea chunks por score.
2. Recorre en orden.
3. Acepta un chunk si:
   - no es duplicado exacto,
   - el archivo no ha alcanzado max_per_file (2-3),
   - no se solapa > 80 % con otro chunk ya aceptado del mismo archivo.
4. Si faltan resultados, relaja max_per_file.
5. Si siguen faltando, acepta chunks de cualquier archivo.
```

Esto evita que 10 chunks de `supported_models.md` ocupen todo el top-k cuando la pregunta es de otro tema.

### 7.7 Expansión de spans al emitir

El chunk ganador puede ser muy corto (una línea de código). Para maximizar IoU:

```text
target = min(max_chunk_size, max(chunk_len, 800))
expandir simétricamente hacia delante/atrás dentro del archivo,
respetando límites de línea y sin invadir otro chunk ya emitido.
```

Pero cuidado: expandir demasiado puede reducir la precisión y el IoU si el GT es pequeño. El IoU se calcula sobre la unión; un span de 800 que contiene un GT de 400 tiene IoU 0.5, excelente. Un span de 2000 que contiene un GT de 100 tiene IoU 0.05, justo en el límite. Por eso **no expandas a 2000 por defecto**; expande a 600–1000.

### 7.8 Tuning sistemático

Matriz de experimentos:

| Variable | Valores | Métrica |
|---|---|---|
| `max_chunk_size` | 600, 800, 1000, 1200, 1500, 2000 | recall@5 docs/code |
| `k1` | 1.0, 1.2, 1.5, 1.8 | recall@5 |
| `b` | 0.5, 0.65, 0.75, 0.85 | recall@5 |
| overlap | 0, 80, 150 | recall@5 |
| path weight | 0, 0.3, 0.5, 0.8 | recall@5 |
| symbol weight | 0, 0.5, 1.0, 1.5 | recall@5 |
| per-file cap | 1, 2, 3, ∞ | recall@10 |
| expansion | 0, 400, 800, 1200 | recall@5 |

Proceso:

1. Fija un baseline (BM25, k1=1.5, b=0.75, chunk 1200, sin path).
2. Cambia una variable a la vez.
3. Evalúa en train (70 %) y holdout (30 %).
4. Guarda resultados en `data/experiments.csv`.
5. Elige la configuración con mejor media y menor varianza, no la mejor en un solo dataset.

### 7.9 Errores que hunden el recall

| Error | Síntoma | Arreglo |
|---|---|---|
| Chunks de 2000 con mucho boilerplate | El GT se pierde entre ruido | Chunks más pequeños, headings/AST |
| Tokenizar mal identificadores | Preguntas con `FP8_MIN` fallan | Token completo + partes |
| No indexar paths | “Where can I find…” falla | Path tokens con peso |
| Top-k acaparado por un archivo | Docs diversas fallan | Cap por archivo |
| Spans de 1 línea | IoU < 0.05 | Expansión a 600–1000 |
| Duplicados exactos | Desperdician slots | Dedup por `(path, first, last)` |
| Índice de tests/CSRC ruidoso | Baja precisión | Prior `vllm/` y `docs/`, o excluir tests |
| `file_path` con prefijo distinto | Cero aciertos | Path lógico exacto |

---

## 8. Embeddings semánticos (bonus 1)

### 8.1 Idea

Un embedding es un vector denso que representa el significado de un texto. Textos con significados parecidos quedan cerca en un espacio de dimensión fija (aquí 384). Así puedes recuperar un chunk que dice “endpoint para cargar un adaptador” aunque la query diga “API to load a LoRA adapter”, sin compartir palabras exactas.

### 8.2 Modelo: `all-MiniLM-L6-v2`

| Propiedad | Valor |
|---|---|
| Tipo | Sentence-Transformers, encoder Transformer |
| Capas | 6 |
| Dimensión | 384 |
| Parámetros | ~22.7 M |
| Ventana máxima | 256 tokens |
| Tamaño | ~80–90 MB |
| Entrenamiento | pares de oraciones, contrastive learning, mean pooling |
| CPU | Muy rápido; ideal para campus sin GPU |

Es un modelo **bi-encoder**: codifica query y documento por separado. La similitud se calcula con producto escalar o coseno. No es un cross-encoder; no ve la query y el documento juntos, lo cual es más barato pero menos preciso. Para reranking fino se podría usar un cross-encoder, pero no es necesario para el bonus.

### 8.3 Matemática

Para vectores normalizados `||q|| = ||d|| = 1`:

```text
similitud(q, d) = cos(q, d) = q · d = Σ_i q_i d_i
```

Si no están normalizados:

```text
cos(q, d) = (q · d) / (||q|| ||d||)
```

`all-MiniLM-L6-v2` produce vectores que conviene normalizar con `normalize_embeddings=True`. Así el producto matricial `E @ q` da directamente los cosenos de todos los chunks.

### 8.4 Indexación

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
texts = [chunk.search_text for chunk in chunks]  # body + path + symbol + breadcrumb
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)
# embeddings.shape == (n_chunks, 384), dtype float32
```

Buenas prácticas:

- No pases el `body` solo: incluye path, símbolo y breadcrumb para dar contexto.
- Si un texto supera 256 tokens, el modelo trunca. Para chunks de 1200 caracteres (~300 tokens en inglés/código), una parte se pierde. Puedes:
  - reducir el chunk a ~800 caracteres para semántico,
  - o dividir el texto en ventanas de 256 tokens y promediar embeddings (mean pooling de ventanas),
  - o usar solo el inicio + heading, que suele contener la idea principal.
- El truncado silencioso es peligroso: mide cuántos chunks superan 256 tokens y decide.
- `batch_size` 32–128 en CPU; si hay picos de RAM, baja a 16.
- Guarda `embeddings.npy` en `float32`; `float16` ahorra 10 MB pero numpy hace la matmul en float32 igualmente y puede convertir, sin gran beneficio.

### 8.5 Búsqueda

```python
def semantic_search(query: str, k: int) -> list[tuple[int, float]]:
    q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    scores = embeddings @ q          # (n_chunks,)
    top = np.argpartition(-scores, k)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(i), float(scores[i])) for i in top]
```

- `argpartition` es O(n) y suficiente para 13k chunks.
- Para k=0, devuelve vacío sin llamar a argpartition.
- Filtra scores negativos si usas similitud coseno y quieres evitar resultados irrelevantes; pero para hybrid es mejor conservar el ranking completo.
- La matriz de 13k × 384 ocupa ~20 MB; el producto es ~5 M operaciones, milisegundos.

### 8.6 Persistencia e incrementalidad

- `embeddings.npy`: matriz alineada con el orden de `chunks.jsonl`.
- `embeddings_ids.json`: lista de `chunk_id` en el mismo orden. Si reordenas chunks, actualiza ambos.
- En incremental, re-embed solo los chunks nuevos/modificados. Si borras chunks, compacta la matriz o usa una máscara de validez.
- Si cambias el modelo o la versión de sentence-transformers, invalida todos los embeddings.
- Guarda el nombre del modelo en el manifest (`semantic.model`, `semantic.dim`, `semantic.version`).

### 8.7 Cuándo ayuda y cuándo no

**Ayuda:**

- Preguntas conceptuales de docs: “What is the purpose of…”, “How does … work?”, “Why use …?”.
- Paráfrasis sin términos exactos.
- Preguntas que mezclan varios conceptos.

**No ayuda:**

- Identificadores exactos (`FP8_MIN`, `_bmm_chunk_fwd_kernel`): el tokenizer BPE puede partir el identificador y el embedding no lo preserva.
- Números y versiones.
- Nombres de archivo.
- Código muy técnico y críptico.

Por eso el hybrid debe combinar, no sustituir.

### 8.8 Coste en el presupuesto de 5 minutos

Medición típica en CPU de 8–16 núcleos:

- Cargar el modelo: 2–10 s (desde caché).
- Codificar 13k chunks de ~250 tokens: 60–180 s, según CPU y batch.
- Guardar 20 MB: <1 s.

Cabe en 5 min, pero deja poco margen. Estrategias:

- Mantener semántico **off por defecto**.
- Si se activa, permitir `--max_chunk_size` más pequeño o `--semantic-batch`.
- Cachear embeddings por hash de chunk; si el corpus no cambia, no recalcular.
- Documentar el tiempo medido.

### 8.9 Evaluación del bonus

- Compara recall@5 lexical vs semantic vs hybrid en docs y code.
- Reporta el tiempo de indexación con y sin semántico.
- Demuestra una query donde lexical falla y semantic acierta.
- Demuestra que el mandatory sigue funcionando sin el flag.

---

## 9. Hybrid retrieval (bonus 2)

### 9.1 Problema

BM25 y embeddings producen rankings con escalas distintas. BM25 puede dar 25.3, 18.7, …; cosine puede dar 0.62, 0.58, …. No se pueden sumar directamente sin normalizar. Además, un método puede ser fuerte en una query y débil en otra.

### 9.2 Fusión por rangos: Reciprocal Rank Fusion (RRF)

```text
RRF(d) = Σ_{r ∈ rankings} 1 / (k + rank_r(d))
```

- `rank_r(d)` es la posición 1-based del documento `d` en el ranking `r`.
- `k` es una constante de suavizado, típicamente 60.
- No usa los scores, solo las posiciones: robusto a escalas y outliers.

Ejemplo:

```text
Lexical:  A(1), B(2), C(3)
Semantic: C(1), D(2), A(3)
k=60
RRF(A) = 1/61 + 1/63
RRF(B) = 1/62
RRF(C) = 1/63 + 1/61
RRF(D) = 1/62
```

Ventaja: A y C suben; B y D empatan. Es fácil de explicar y de implementar.

### 9.3 Suma ponderada normalizada

```text
score(d) = α * norm(bm25(d)) + (1 - α) * norm(cos(d))
```

con `norm` min-max o z-score **por query**. `α` entre 0.5 y 0.8 favorece léxico. Requiere calibrar y puede ser inestable si hay pocos candidatos. Úsala como alternativa/ablation, no como default.

### 9.4 Pipeline híbrido

```text
1. Tokeniza query.
2. Obtén top-N lexical (N = max(50, 5*k)).
3. Obtén top-N semantic (N = max(50, 5*k)).
4. Une candidatos por chunk_id.
5. Calcula RRF.
6. Ordena.
7. Aplica dedup, cap por archivo y expansión de spans.
8. Devuelve top-k.
```

¿Por qué `N = max(50, 5*k)`? Porque el top-10 de cada método puede ser muy solapado; necesitas candidatos profundos para que la fusión aporte. Con 200 queries y N=50, el coste sigue siendo bajo.

### 9.5 Pesos y tuning

| Config | Docs esperado | Code esperado |
|---|---|---|
| Lexical solo | Base | Base |
| Semantic solo | Bueno en conceptual, malo en identificadores | Regular |
| RRF 50/50 | +2–8 pts docs | ±2 pts code |
| RRF con lexical top-100 y semantic top-30 | + | + |
| Suma α=0.7 | Depende de calibración | Depende |

No asumas que hybrid siempre mejora. Mide. Si code baja, usa hybrid solo cuando la query se clasifique como docs, o baja el peso semántico.

### 9.6 Clasificación de query (opcional)

Heurísticas:

- **Code-like:** contiene `_`, camelCase, `()`, `::`, nombres de clase, términos como `function`, `method`, `class`, `constructor`, `returns`, `default value`, `constant`, `module`, `implementation`, `parameter`.
- **Docs-like:** `how to`, `where can I find`, `what is`, `configure`, `install`, `guide`, `tutorial`, `documentation`, `support`.

Puedes usar la clasificación para elegir `α` o para consultar índices separados (`docs` y `code`). Pero es frágil: una pregunta de docs puede citar un identificador. Úsala solo como señal suave, nunca para excluir un índice.

### 9.7 Índices separados vs unificado

**Unificado:** un solo BM25 con todos los chunks. Simple, pero docs y código compiten.

**Separado:** un índice para docs, otro para code. Consultas ambos y fusionas. Ventajas:

- Puedes tunear `k1/b` por tipo.
- Puedes dar prior a docs o code según la query.
- Evitas que un tipo ahogue al otro.

Desventajas:

- Más complejidad de persistencia.
- El path ya indica el tipo; el clasificador puede equivocarse.

Recomendación: empieza unificado con campo `lang` y un pequeño prior por path (`docs/` vs `vllm/`). Si el recall de un tipo se estanca, separa.

### 9.8 Evaluación

- Reporta recall@5 para lexical, semantic y hybrid en cada dataset.
- Reporta latencia media y p95.
- Haz un análisis de queries donde hybrid gana/pierde.
- Verifica que hybrid no rompe el mandatory cuando el modelo semántico no está disponible: si falta `embeddings.npy`, debe degradar a lexical con warning, no crash.

---

## 10. Incremental indexing (bonus 3)

### 10.1 Objetivo

Si un archivo cambia, reindexar solo ese archivo, no los 2874. El evaluador puede pedir una demostración: modificar un `.md`, ejecutar `index --incremental`, y comprobar que el tiempo es mucho menor y que el índice refleja el cambio.

### 10.2 Identidad de archivo

Dos niveles:

1. **Rápido:** `(size, mtime_ns)`. Si no cambia, probablemente no cambió.
2. **Fiable:** `sha256` del contenido. Cuesta leer el archivo, pero es la verdad.

Estrategia:

- Recorre el corpus y para cada archivo calcula `size` y `mtime_ns`.
- Compara con el manifest. Si coinciden, reutiliza chunks.
- Si no, calcula `sha256` y compara con el hash guardado.
- Si el hash cambia, reindexa.
- Si el archivo desaparece, elimina sus chunks.
- Si aparece uno nuevo, indexa.

### 10.3 Manifest incremental

```json
{
  "files": {
    "data/raw/vllm-0.10.1/docs/features/lora.md": {
      "sha256": "...",
      "size": 15148,
      "mtime_ns": 123456789,
      "chunk_ids": ["c1", "c2"]
    }
  }
}
```

Además, cada chunk debe guardar su `file_path`, `first`, `last` y `tf`. Así puedes eliminar sus postings.

### 10.4 Actualización de postings

Al añadir un chunk:

```python
for term, freq in new_chunk.tf.items():
    postings[term].append((new_idx, freq))
    df[term] += 1
doc_len[new_idx] = new_chunk.length
```

Al eliminar un chunk:

- Quita sus entradas de cada posting list. Si guardas `chunk.tf`, sabes qué términos tocar.
- Decrementa `df`.
- Marca `doc_len[idx] = 0` o compacta.
- Recalcula `avgdl`.
- Si compactas índices, reescribe todos los postings (O(N)); para 13k es rápido, pero no es “solo el archivo”. Mejor usa una máscara de chunks válidos y conserva índices estables, o reindexa en memoria y vuelve a mapear.

Alternativa sencilla y correcta:

1. Carga todos los chunks en una lista.
2. Reemplaza los chunks del archivo cambiado por los nuevos.
3. Reconstruye postings/df/doc_len desde cero (O(N) pero N=13k, ~1 s).
4. Recalcula embeddings solo de chunks nuevos/modificados.

Esto no reindexa el archivo (no lo lee, no lo chunkiza, no lo tokeniza), pero sí reconstruye estructuras derivadas. Es aceptable y fácil de explicar. Si quieres ser purista, actualiza postings incrementalmente.

### 10.5 Embeddings incrementales

- Mantén un mapping `chunk_id -> row`.
- Para chunks nuevos, codifica y añade filas.
- Para chunks borrados, marca filas inválidas o compacta.
- Si compactas, reescribe `embeddings.npy` y `embeddings_ids.json`.
- Si el modelo cambia, re-embed todo.

### 10.6 Invalidación de cache

El fingerprint del índice debe cambiar cuando cambia cualquier archivo. La cache de queries debe invalidarse por fingerprint. Si no, una query cacheada devuelve resultados obsoletos.

### 10.7 Cambios de configuración

Si cambia `max_chunk_size`, `chunker_version`, `tokenizer_version`, `k1` o `b`, el incremental no es válido: hay que reindexar todo. El manifest debe detectarlo y avisar.

### 10.8 Demostración

```bash
# 1. Índice completo
time uv run python -m src index --max_chunk_size 1200

# 2. Sin cambios: debe ser casi instantáneo
time uv run python -m src index --max_chunk_size 1200 --incremental

# 3. Modifica un archivo
echo "\nNew sentence about lora adapters." >> data/raw/vllm-0.10.1/docs/features/lora.md

# 4. Incremental: solo ese archivo
time uv run python -m src index --max_chunk_size 1200 --incremental
```

Muestra en el log: `changed=1 added=0 deleted=0 reused=2873`.

### 10.9 Tests

- Añadir archivo → aparece en el índice.
- Modificar archivo → chunks viejos desaparecen, nuevos aparecen.
- Borrar archivo → no se recupera.
- Renombrar → se trata como delete + add.
- Sin cambios → no se reescribe nada (o se reescribe rápido).
- Cambio de config → full rebuild.
- Corrupción del manifest → full rebuild seguro.

---

## 11. Caching (bonus 4)

### 11.1 Qué cachear

| Capa | Qué | Dónde | Invalidación |
|---|---|---|---|
| Modelo | Pesos Qwen3/MiniLM | `HF_HOME` | Cambio de modelo |
| Tokenizador | `AutoTokenizer` | RAM | Cambio de modelo |
| Índice | chunks + postings | RAM / mmap | Fingerprint |
| Embeddings | matriz | RAM / `.npy` | Fingerprint |
| Query | resultados top-k | SQLite/LRU | Fingerprint + TTL |
| Respuesta | answer | SQLite/LRU | Fingerprint + modelo |
| HTTP | ETag/Cache-Control | Cliente | Fingerprint |

### 11.2 Cache de queries

Clave:

```text
sha256(
  normalized_query + "|" +
  str(k) + "|" +
  method + "|" +
  str(alpha) + "|" +
  index_fingerprint + "|" +
  model_version
)
```

Guarda:

```json
{
  "key": "...",
  "query": "...",
  "k": 10,
  "method": "hybrid",
  "results": [{"file_path": "...", "first": 0, "last": 500, "score": 12.3}],
  "created_at": 1234567890
}
```

SQLite:

```sql
CREATE TABLE IF NOT EXISTS query_cache (
  key TEXT PRIMARY KEY,
  query TEXT NOT NULL,
  k INTEGER NOT NULL,
  method TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  results_json TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_fingerprint ON query_cache(fingerprint);
```

- Usa `PRAGMA journal_mode=WAL` para concurrencia.
- Limita el tamaño (por ejemplo 10 000 entradas) y purga las más antiguas.
- TTL opcional (24 h); para el proyecto, la invalidación por fingerprint es suficiente.
- No cachees errores ni resultados vacíos de una query malformada; o cachea “vacío” con TTL corto.

### 11.3 Cache en memoria

- `functools.lru_cache` para tokenización de queries repetidas (maxsize 1024).
- `functools.lru_cache` para `load_index` (pero cuidado con tests que cambian el índice).
- Un `dict` LRU para top-k de queries en la API.
- Thread safety: `lru_cache` es thread-safe para lecturas; para escrituras concurrentes usa un lock.

### 11.4 Cache de respuestas

- Solo si el modelo y el contexto son idénticos.
- La respuesta depende de los spans; si el índice cambia, invalida.
- Para `answer_dataset`, no hace falta cachear; es una pasada.
- Para la API, cachear `answer` acelera repeticiones.

### 11.5 Cache de embeddings

- Si un chunk no cambió (`chunk_id` estable), reutiliza su vector.
- Guarda `chunk_id -> row` en el manifest o en un JSON aparte.
- Si el modelo cambia, invalida todo.

### 11.6 Cache de cold start

El “cold start” incluye:

1. Cargar el índice (chunks + postings).
2. Cargar embeddings.
3. Cargar el modelo Qwen3.
4. Cargar el tokenizer.

Medidas:

- Índice: <1 s con pickle/JSONL.
- Embeddings: <1 s con `.npy`.
- Qwen3: 5–30 s en CPU; cachear en RAM si el proceso es largo (API).
- Tokenizer: <1 s.
- En CLI, cada comando es un proceso nuevo, así que el cold start se paga. Para la API, carga una vez en el lifespan.

### 11.7 Cache stampede

Si muchas requests piden la misma query y la cache está vacía, todas calculan a la vez. Solución:

- Lock por clave.
- `singleflight`: el primero calcula, los demás esperan.
- En la práctica, para una demo local no es crítico; menciónalo en la teoría.

### 11.8 Demostración

```bash
time uv run python -m src search "How to configure the OpenAI server?" --k 10
time uv run python -m src search "How to configure the OpenAI server?" --k 10
# La segunda debe ser más rápida (cache de query)
```

Para que la cache funcione entre procesos, debe ser persistente (SQLite), no solo en memoria.

### 11.9 Riesgos

- Resultados obsoletos si no invalidar por fingerprint.
- Cache envenenada si el JSON está corrupto: valida al leer.
- Crecimiento infinito: purga.
- Privacidad: las queries pueden ser sensibles; en local no importa, pero documenta la ruta.
- No cachees el índice en un formato que no puedas invalidar.

---

## 12. Generación con Qwen3-0.6B

### 12.1 Qué es un modelo decoder-only

Un Transformer decoder genera texto token a token. En cada paso:

1. Convierte el prompt en tokens.
2. Calcula atenciones y representaciones.
3. Produce una distribución sobre el vocabulario.
4. Elige un token (greedy, sampling, beam).
5. Añade el token a la secuencia y repite.

El KV cache guarda las claves/valores de los tokens anteriores para no recalcularlos. En CPU, la generación es secuencial y más lenta que en GPU.

### 12.2 Especificaciones de Qwen3-0.6B

Según la model card/config de `Qwen/Qwen3-0.6B`:

| Propiedad | Valor aproximado |
|---|---|
| Parámetros | 0.6 B |
| Capas | 28 |
| Hidden size | 1024 |
| Attention heads | 16 |
| KV heads | 8 (GQA) |
| Head dim | 128 |
| Contexto | 32 768 tokens |
| Vocabulario | ~151 936 |
| Idiomas | multilingüe |
| Modos | thinking / non-thinking |

Es un modelo pequeño: cabe en CPU, pero no esperes razonamiento profundo. Su punto fuerte es seguir instrucciones y resumir contexto. El subject lo sabe y por eso prioriza retrieval y grounding.

### 12.3 Tokenizer

- BPE por bytes; no es un tokenizer de palabras.
- Los identificadores raros se parten en subtokens.
- `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")`.
- Usa `apply_chat_template` para construir el prompt exacto.
- No cuentes caracteres para el presupuesto: cuenta tokens con el tokenizer.

### 12.4 Thinking vs non-thinking

Qwen3 soporta modo “thinking”: genera un bloque `...` antes de la respuesta. Para RAG grounded y respuestas cortas, normalmente **no** lo quieres:

- gasta tokens y tiempo,
- puede divagar,
- complica el parseo.

Desactívalo:

```python
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

Si tu versión de transformers no acepta `enable_thinking`, añade `/no_think` al system prompt o usa el template manual. Verifica el prompt generado y que no aparezca `...`.

### 12.5 Prompt de sistema recomendado

```text
You are a precise codebase assistant. Answer the user's question using ONLY
the numbered sources below. If the sources do not contain the answer, say
that the answer is not present in the provided context. Do not invent APIs,
parameters, defaults, or file paths. Cite sources as [1], [2], etc.
Keep the answer concise and technical.
```

Variantes:

- Pedir “quote the exact line” para preguntas de constantes/defaults.
- Pedir “explain in 2–4 sentences” para docs conceptuales.
- Pedir “return a JSON object with answer and citations” si quieres structured output; luego valida.

### 12.6 Formato del contexto

```text
[1] data/raw/vllm-0.10.1/docs/features/lora.md [4695:6098]
<texto del span>

[2] data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/fused_batched_moe.py [28416:28975]
<texto del span>
```

Ventajas:

- El modelo puede citar `[1]`.
- El path le ayuda a distinguir docs vs código.
- Los offsets permiten auditar la respuesta.

No incluyas el texto completo del archivo; solo los spans. Si un span es enorme, recórtalo y avisa.

### 12.7 Presupuesto de tokens

```text
max_context_tokens = 4096  (o 6144)
prompt_tokens = system + question + formato
available = max_context_tokens - prompt_tokens - max_new_tokens
```

- Qwen3 soporta 32k, pero en CPU un prompt de 32k es lentísimo. Usa 4k–6k.
- Reserva `max_new_tokens` (128–256).
- Si el contexto no cabe:
  1. Reduce el número de sources (de 10 a 5).
  2. Recorta cada source por tokens, conservando el inicio.
  3. Descarta los sources de menor score.
- No cortes a mitad de un identificador si puedes evitarlo; corta por línea o párrafo.
- Ordena los sources por relevancia; algunos modelos prestan más atención al principio y al final (“lost in the middle”).

### 12.8 Decodificación

Para respuestas grounded:

```python
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=False,          # greedy
    repetition_penalty=1.05,
    pad_token_id=tokenizer.eos_token_id,
)
```

- `do_sample=False` para reproducibilidad.
- Si usas sampling: `temperature=0.2`, `top_p=0.9`, y documenta que no es determinista.
- `repetition_penalty` suave para evitar bucles.
- `no_repeat_ngram_size` puede romper código; úsalo con cuidado.
- Corta la salida en el primer `eos` y elimina el prompt de los tokens generados.

### 12.9 Carga del modelo en CPU

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(max(1, os.cpu_count() or 1))

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    torch_dtype=torch.float32,   # CPU estable
    low_cpu_mem_usage=True,
)
model.eval()
```

- `float32` usa ~2.4 GB de RAM; `bfloat16` ~1.2 GB si la CPU lo soporta. Prueba ambos.
- `device_map="cpu"` no es necesario; el modelo va a CPU por defecto.
- `trust_remote_code=False` salvo que el modelo lo requiera (Qwen3 no).
- Usa `torch.inference_mode()`.
- No cargues el modelo para `index` ni `search`; solo para `answer`/`answer_dataset`/API.
- Si el modelo no está cacheado, la primera ejecución descarga ~1.2 GB. Documenta `HF_HOME` y `make model-warmup`.

### 12.10 Batching

Para `answer_dataset` con 100–200 preguntas:

- `batch_size=1` es lo más seguro en CPU.
- `batch_size=2–4` acelera si la RAM lo permite; usa padding y `attention_mask`.
- Los prompts tienen longitudes distintas; el padding desperdicia cómputo. Para 0.6B, no es crítico.
- Si un batch falla por OOM, cae a 1 y reintenta.
- Guarda progreso con tqdm.

### 12.11 Fallback y robustez

- Si el modelo no se puede cargar: para `answer_dataset`, genera una respuesta extractiva (“According to [1], …”) usando el primer span; no dejes el JSON incompleto. Para `answer` single, devuelve un error controlado.
- Si la generación queda vacía: reintenta con un prompt más directo o usa el fallback.
- Si la respuesta contiene `...`, elimínalo o pide non-thinking.
- Si el modelo repite el prompt, corta y fallback.
- Valida que `answer` sea `str` no vacío; si no, usa “I could not generate an answer from the provided context.”

### 12.12 Grounding y alucinación

Un 0.6B alucina. Mitigaciones:

1. **Contexto obligatorio:** “If the answer is not in the sources, say so.”
2. **Citas:** pide `[n]` y verifica que `n` exista.
3. **Preguntas específicas:** no pidas “habla de vLLM”; pide la respuesta concreta.
4. **Greedy:** menos creatividad.
5. **Few-shot:** un ejemplo de respuesta grounded y otro de rechazo.
6. **Post-check:** si la respuesta menciona un identificador que no aparece en el contexto, marca riesgo.
7. **Respuesta extractiva:** para preguntas de constantes/defaults, extrae la línea exacta y cita.

No puedes garantir el 100 %, pero el subject valora “coherente y mayormente grounded”.

### 12.13 Evaluación de respuestas

La moulinette no evalúa respuestas (aún). Para tu propia iteración:

- **Grounding:** ¿cada frase está respaldada por un source citado?
- **Relevancia:** ¿responde la pregunta?
- **Corrección:** ¿coincide con el `answer` del dataset?
- **Concisión:** ¿evita relleno?
- **Citas:** ¿los `[n]` existen?

Haz una tabla manual con 20 preguntas y una rúbrica 0–2 por criterio. No sobreoptimices el prompt a 100 ejemplos.

### 12.14 Errores típicos

| Error | Efecto | Solución |
|---|---|---|
| Activar thinking | Respuestas largas y lentas | `enable_thinking=False` |
| Meter 10 sources de 2000 chars | Prompt gigante, CPU lenta | 5 sources, 4k tokens |
| No citar | Difícil verificar grounding | Formato `[n]` |
| Temperatura alta | Alucinación | Greedy |
| Truncar por caracteres | Rompe tokens/identificadores | Truncar por tokens |
| Cargar el modelo en `search` | Búsqueda lentísima | Carga perezosa |
| No liberar memoria | OOM en batch | `del outputs`, `gc.collect()` |

---

## 13. Local HTTP API (bonus 5)

### 13.1 Objetivo

Exponer búsqueda y respuesta por HTTP local para que otro proceso (curl, web, script) use el sistema sin CLI. Debe cargar el índice una vez y reutilizarlo.

### 13.2 Stack

- **FastAPI:** framework ASGI, validación pydantic, OpenAPI automático.
- **Uvicorn:** servidor ASGI.
- **Pydantic:** request/response models.
- **TestClient** de FastAPI/Starlette para tests sin levantar red.

### 13.3 Endpoints mínimos

| Método | Ruta | Función |
|---|---|---|
| GET | `/health` | Estado, nº chunks, fingerprint |
| GET | `/search?q=...&k=10&method=lexical` | Búsqueda simple |
| POST | `/search` | Búsqueda con body JSON |
| POST | `/answer` | Respuesta con body JSON |
| GET | `/stats` | Estadísticas del índice |
| POST | `/reload` | Recargar índice (opcional) |

Ejemplo de request:

```json
{
  "question": "How to configure the OpenAI server?",
  "k": 5,
  "method": "hybrid"
}
```

Respuesta:

```json
{
  "question": "How to configure the OpenAI server?",
  "retrieved_sources": [
    {
      "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
      "first_character_index": 9867,
      "last_character_index": 10100
    }
  ],
  "answer": "..."
}
```

### 13.4 Lifespan

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = load_store(settings)
    yield
    app.state.store = None

app = FastAPI(lifespan=lifespan)
```

- Carga el índice y el modelo (si `/answer` está habilitado) al arrancar.
- Si el índice no existe, arranca en modo degradado y `/health` devuelve `503` o `status: "no_index"`.
- Para recargar, usa un lock y reemplaza el snapshot de forma atómica.

### 13.5 Concurrencia

- El scoring BM25 es CPU-bound; FastAPI ejecuta endpoints `def` en un threadpool, lo cual está bien.
- Si usas `async def`, llama a `await asyncio.to_thread(...)` para no bloquear el event loop.
- El modelo generativo no es thread-safe para generar en paralelo en CPU; usa un `asyncio.Lock` o un `threading.Lock`.
- La cache SQLite debe abrir conexiones por request o usar un lock.

### 13.6 Validación y errores

- `k` entre 0 y 100; si `k=0`, devuelve lista vacía (no 422).
- `q` vacía → lista vacía, no 500.
- Índice ausente → 503 con mensaje claro.
- JSON malformado → 422 automático de FastAPI.
- Timeout de generación → 504 o respuesta de fallback.
- No expongas tracebacks al cliente; loguea y devuelve un mensaje.

### 13.7 Arranque

```bash
uv run python -m src serve --host 127.0.0.1 --port 8000
```

o

```bash
uv run uvicorn src.api:app --host 127.0.0.1 --port 8000
```

En Docker, `make serve` es el camino canónico. `compose.yaml` es una capa
opcional para la demo: añade healthcheck sobre `/health`, `restart`,
límites de CPU/RAM y un servicio `indexer` one-shot. Se arranca con
`make compose-up` y se valida con `make compose-config`.

Para la demo:

```bash
curl -s http://127.0.0.1:8000/health | jq
curl -s "http://127.0.0.1:8000/search?q=LoRA%20adapter&k=3" | jq
curl -s -X POST http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"How to load a LoRA adapter?","k":3}' | jq
```

### 13.8 Tests

- `TestClient(app)` con un índice de fixture pequeño.
- `/health` responde 200.
- `/search` con query vacía responde 200 y lista vacía.
- `/search` con `k=0` responde 200 y lista vacía.
- `/answer` con índice vacío responde 200/503 controlado.
- `/search` con método inválido responde 422.
- El índice se carga una sola vez (comprueba con un contador).

### 13.9 Seguridad

- Bind a `127.0.0.1`, no a `0.0.0.0`, salvo que se pida explícitamente. `make serve` publica en `BIND=127.0.0.1` por defecto y Compose publica en `127.0.0.1:${PORT:-8000}`.
- En Compose, el índice se monta read-only y el contenedor de la API no monta el repositorio completo; para desarrollo se usa `make serve` o un override con bind mount.
- No expongas el socket de Docker a contenedores de la aplicación; si algún día se añade un proxy para escalar, que sea el único servicio con acceso al puerto público.
- No hay autenticación; es una API local de demo. Documenta que no debe exponerse a Internet.
- Limita el tamaño del body (por ejemplo 64 KB) y `k`.
- No permitas rutas arbitrarias en el body; el servidor solo lee el corpus indexado.

---

## 14. Evaluación: recall@k e IoU

### 14.1 Definición de recall@k

Para una pregunta `q` con un conjunto de sources relevantes `R_q`:

```text
recall@k(q) = |{r ∈ R_q : r fue recuperado en el top-k}| / |R_q|
```

Y para el dataset:

```text
Recall@k = (1/|Q|) * Σ_q recall@k(q)
```

Es una media macro: cada pregunta pesa igual, independientemente de cuántos sources tenga.

### 14.2 Cuándo se considera recuperado un source

Dos condiciones:

1. Mismo `file_path` exacto.
2. IoU entre el span recuperado y el span ground truth ≥ 0.05.

```text
intersección = max(0, min(last_r, last_g) - max(first_r, first_g))
unión        = max(last_r, last_g) - min(first_r, first_g)
IoU          = intersección / unión
```

Si `unión <= 0`, IoU = 0. Si hay varios retrieved sources, basta con que uno cumpla.

### 14.3 Matching con múltiples sources

Para cada GT source:

- Busca en los retrieved sources del mismo `file_path`.
- Si alguno tiene IoU ≥ 0.05, cuenta como encontrado.
- No consumas el retrieved source: un mismo resultado puede cubrir varios GT sources si se solapan (raro, pero posible).
- `recall@k(q) = encontrados / len(R_q)`.

Si `R_q` está vacío, define recall como 0 o ignora la pregunta; documenta la decisión. El dataset público siempre tiene ≥ 1.

### 14.4 Implementación

```python
def iou(a: MinimalSource, b: MinimalSource) -> float:
    if a.file_path != b.file_path:
        return 0.0
    inter = max(0, min(a.last_character_index, b.last_character_index)
                   - max(a.first_character_index, b.first_character_index))
    union = max(a.last_character_index, b.last_character_index) \
            - min(a.first_character_index, b.first_character_index)
    return inter / union if union > 0 else 0.0


def recall_at_k(
    retrieved: list[MinimalSource],
    ground_truth: list[MinimalSource],
    k: int,
    threshold: float = 0.05,
) -> float:
    if not ground_truth:
        return 0.0
    top = retrieved[:k]
    found = 0
    for gt in ground_truth:
        if any(iou(r, gt) >= threshold for r in top):
            found += 1
    return found / len(ground_truth)
```

### 14.5 Recall@1, 3, 5, 10

Calcula todos para diagnóstico:

- **Recall@1:** precisión del primer resultado; muy sensible al ranking.
- **Recall@3:** útil para contextos cortos.
- **Recall@5:** umbral oficial.
- **Recall@10:** techo; si no sube de 5 a 10, el problema es de ranking o de índice.

Tabla ejemplo:

```text
Questions evaluated: 100
Recall@1: 0.62
Recall@3: 0.77
Recall@5: 0.88   <- docs threshold 80%
Recall@10: 0.89
```

### 14.6 Validación del output

Antes de evaluar, valida:

- El JSON parsea.
- `search_results` es lista.
- Cada `retrieved_sources` tiene como máximo `k` elementos.
- Cada source mide ≤ `max_context_length` (2000).
- `file_path` es string no vacío.
- `first >= 0`, `last > first`.
- `question_id` y `question` coinciden con el dataset (el evaluador puede comprobar).
- No hay duplicados exactos.

Un solo source inválido puede invalidar todo el output. Valida antes de guardar y en `evaluate`.

### 14.7 La moulinette

- Binarios en `tools/moulinette.zip` (`moulinette-ubuntu`, `moulinette-fedora`).
- Comando:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

- No la importes ni la llames desde `src/`. Es solo para test local.
- Sus thresholds: docs 80 %, code 50 % (según `ev.md`).
- Puede calcular recall distinto en empates o multi-source; tu `evaluate` es una aproximación para iterar.

### 14.8 Metodología de experimentos

1. Baseline reproducible: `index --max_chunk_size 1200`, BM25 k1=1.5 b=0.75, top-10.
2. Ejecuta `search_dataset` sobre docs y code.
3. Evalúa con tu comando y con la moulinette.
4. Registra: configuración, recall@1/3/5/10, tiempo de index, tiempo de búsqueda.
5. Cambia una variable.
6. Repite.
7. Guarda en `data/experiments.csv`.

No tomes decisiones con una sola query. Usa los 199 casos.

### 14.9 Análisis de errores

Clasifica los fallos:

- **Archivo correcto, span no solapado:** chunking/expansión.
- **Archivo incorrecto, término correcto:** ranking/tokenización.
- **Archivo incorrecto, término ausente:** vocabulario/embeddings.
- **Ningún resultado:** índice no cubre el archivo.
- **Resultado correcto fuera del top-k:** ranking.

Para cada categoría, prueba una hipótesis:

- Si el archivo correcto está en el top-50 pero no en el top-10, mejora el ranking (path/symbol boost, hybrid).
- Si el archivo correcto no está en el top-100, el índice no lo contiene bien (chunking, extensión).
- Si el span es el archivo correcto pero no solapa, expande o cambia el chunker.

### 14.10 Sobre el overfitting

Los datasets públicos son una muestra. El privado probablemente usa otros archivos y preguntas. No hardcodees:

- paths de los 56/91 archivos,
- mappings question_id → source,
- respuestas,
- thresholds por pregunta.

Sí puedes tunear hiperparámetros globales. Valida con un holdout de las preguntas públicas y con ablations.

### 14.11 Evaluación de respuestas

No hay métrica automática en la moulinette. Rúbrica sugerida:

| Criterio | 0 | 1 | 2 |
|---|---|---|---|
| Relevancia | No responde | Parcial | Responde |
| Grounding | Inventa | Mezcla | Todo del contexto |
| Citas | Ninguna | Algunas | Correctas |
| Concisión | Relleno | Aceptable | Directa |

Evalúa 20–30 respuestas manualmente. No uses el `answer` del dataset como única verdad: puede haber varias respuestas válidas.

---

## 15. Performance, profiling y presupuestos

### 15.1 Presupuestos

| Operación | Límite | Objetivo interno |
|---|---|---|
| Index completo | 300 s | ~15 s sin embeddings |
| Index con embeddings | 300 s | < 240 s |
| 200 queries | 90 s | < 10 s |
| Query individual | — | < 100 ms warm |
| Carga de índice | — | < 2 s |
| Carga de modelo | — | < 30 s |
| Respuesta individual | — | < 30 s (CPU) |

### 15.2 Dónde se va el tiempo

Indexación medida en el corpus local (2.655 archivos indexables, 26.944 chunks, 73.756 términos, 6 núcleos):

| Fase | Antes | Ahora |
|---|---:|---:|
| Leer, cortar, tokenizar, contar tf y hashear (`prepare_corpus`) | 90–99 s | 6,8–8,3 s |
| Construir postings BM25 (`build_from_counts`) | 4,3–4,5 s | 1,85–1,90 s |
| Guardar `chunks.jsonl` + `bm25.json.gz` | 16,9 s | 6,2 s |
| **Total** | **96–104 s** | **~15–16 s** |

La ejecución real de cierre sobre `data/raw/vllm-0.10.1` escribió 26.948 chunks de 2.777 archivos (73.754 términos, 3.764.617 tokens) en **2,31 s** con caché de disco caliente, hasta 8 workers y la imagen Docker canónica (Python 3.12). En Python 3.10 el mismo corpus produce 26.944 chunks / 73.756 términos / 3.764.610 tokens por cambios en `tokenize()`, con el mismo fingerprint. La tabla conserva el desglose medido antes, más representativo de una máquina fría.

La lectura, el parseo y la tokenización se reparten entre procesos; cada worker devuelve chunks, conteos y fingerprint del archivo, así que el padre no vuelve a leer el corpus. El guardado solapa la escritura de chunks con la compresión de BM25 en un proceso hijo.

Con embeddings activos se añaden 60–180 s y el presupuesto sube a ~240 s; por eso el bonus es opt-in.

Búsqueda:

1. Cargar índice: ~1 s (una vez).
2. Tokenizar query: <1 ms.
3. Scoring: 1–20 ms.
4. Fusión/diversificación: <5 ms.
5. Leer spans (solo answer): ~1 ms por archivo.

### 15.3 Profiling

```bash
uv run python -m cProfile -o profile.out -m src index --max_chunk_size 1200
uv run python -c "import pstats; pstats.Stats('profile.out').sort_stats('cumtime').print_stats(30)"
```

- `py-spy` para procesos en marcha.
- `time.perf_counter()` alrededor de cada fase, con logs.
- `tracemalloc` para memoria.
- Mide en la misma máquina del campus, no en tu laptop.

### 15.4 Optimizaciones de indexación

Aplicadas y medidas en este proyecto:

- **Una sola pasada por archivo.** `prepare_corpus` lee, corta, tokeniza, cuenta tf y hashea en el mismo worker. Evita recorrer o leer el corpus dos veces.
- **Paralelismo determinista.** `ProcessPoolExecutor` con `fork`, `pool.map` ordenado y un máximo de 8 workers; se activa solo a partir de 64 archivos y `workers=1` fuerza la ruta secuencial. Los resultados conservan el orden del walker.
- **Conteos reutilizados.** `BM25Index.build_from_counts` recibe los `Counter` de los workers y deriva `df` del tamaño de cada posting list, sin recorrer los tokens otra vez.
- **Tokenizador con fast paths.** Rutas ASCII, escaneo de líneas a nivel C, caché por token y salto de la división de identificadores cuando no hay frontera camelCase.
- **Chunking barato.** `line_starts` con `re.finditer` y `pos_to_char` con fast path ASCII.
- **Serialización sin copias.** `_bm25_payload` codifica los postings internos directamente (los tuples se serializan como arrays), `check_circular=False` y gzip nivel 1.
- **Escritura solapada.** `chunks.jsonl` se escribe en un proceso hijo mientras el padre comprime `bm25.json.gz`, a partir de 512 chunks.
- **No indexes imágenes/binarios.** El walker filtra por extensión y directorios ignorados.
- **Embeddings opt-in.** Se calculan por lotes y con `torch.set_num_threads`; nunca en la ruta por defecto.
- Mide siempre con `time.perf_counter()` alrededor de cada fase: el IPC y la compresión cambian mucho entre máquinas.

### 15.5 Optimizaciones de retrieval

- Carga el índice una vez por proceso.
- Precalcula IDF.
- Itera solo posting lists de términos de query.
- Usa `heapq.nlargest` en vez de ordenar todos los candidatos.
- Limita candidatos con intersección.
- Cachea queries repetidas.
- Evita `deepcopy` de chunks; usa índices.
- Para la API, mantén el índice en memoria.

### 15.6 Memoria

- Chunks + postings: ~100–300 MB en Python.
- Embeddings: ~20 MB.
- Qwen3 fp32: ~2.5 GB; bf16: ~1.3 GB.
- Margen recomendado: 8 GB RAM.
- Si hay OOM, reduce batch, usa bf16, o descarga el modelo tras answer_dataset.

### 15.7 Docker

- La primera build descarga torch CPU (~200 MB) + dependencias.
- La imagen final puede rondar 1.5–2.5 GB.
- Monta HF cache para no re-descargar el modelo en cada `docker run`.
- Usa `.dockerignore` para no copiar `data/`, `.venv`, `tools/vllm-0.10.1`.
- `--no-install-project` en la capa de dependencias acelera rebuilds.
- En CPU, no añadas CUDA.

### 15.8 Medición reproducible

Script `bench.py` (no necesariamente entregable):

```python
import time
from src.indexing.store import load_store
from src.retrieval.retriever import Retriever

t0 = time.perf_counter()
store = load_store("data/processed")
t1 = time.perf_counter()
retriever = Retriever(store)
queries = [...]  # 200
t2 = time.perf_counter()
for q in queries:
    retriever.search(q, k=10)
t3 = time.perf_counter()
print(f"load={t1-t0:.2f}s search200={t3-t2:.2f}s")
```

Guarda los números en `PROJECT_STATE.json`.

---

## 16. Robustez, tests y calidad

### 16.1 Lista de edge cases obligatoria

El subject dice explícitamente que el CLI se prueba con casos degenerados. Debe manejarlos sin traceback:

- Query vacía (`""`).
- Query solo espacios.
- Query sin sentido (`"asdfghjkl"`).
- `k=0`.
- `k` negativo.
- `k` enorme (10 000).
- Dataset inexistente.
- Dataset malformado (JSON inválido, campos faltantes).
- Índice inexistente.
- Índice corrupto.
- Corpus vacío.
- Archivo del corpus borrado después de indexar.
- `--save_directory` inexistente.
- `--save_directory` sin permisos.
- Source con `first == last`.
- Source con `last > len(text)`.
- Source > 2000.
- Pregunta con Unicode/emoji.
- Pregunta con comillas y saltos de línea.
- `question_id` duplicado.
- Dataset con `AnsweredQuestion` en vez de `UnansweredQuestion`.
- Modelo no descargado / sin red.
- Respuesta vacía del modelo.
- API con JSON malformado.
- API con `k` inválido.
- Timeout de generación.

### 16.2 Manejo de errores

```python
class RagError(Exception):
    """Base error with a user-facing message."""


def main() -> None:
    try:
        fire.Fire(RagCLI)
    except RagError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130)
```

- No captures `Exception` y lo silencies: loguea.
- Para errores esperados (archivo no encontrado, índice ausente), mensaje accionable y exit code 1.
- Para errores inesperados, muestra un mensaje corto y, si `--debug`, el traceback.
- Fire imprime el valor de retorno; si devuelves un dict, lo formatea. Para `search`, imprime líneas legibles.

### 16.3 Tipos y mypy

- Anota todos los parámetros y retornos.
- Usa `from __future__ import annotations` para simplificar.
- `list[str]`, `dict[str, int]`, `Path`, `Sequence`.
- Evita `Any`; si lo usas, justifica con `# type: ignore[...]` mínimo.
- `mypy --strict` es opcional, pero `lint-strict` debe pasar si lo incluyes.
- Pydantic v2 tiene plugin de mypy; actívalo.
- `types-*` para librerías sin stubs; `ignore_missing_imports` está permitido por el subject.

### 16.4 flake8

- Máximo 88 o 100 caracteres; sé consistente.
- Sin imports sin usar, sin variables muertas.
- Sin `# noqa` masivos.
- Docstrings en módulos, clases y funciones públicas.
- Nombres claros, sin abreviaturas crípticas.

### 16.5 Docstrings PEP 257

```python
def search(self, query: str, k: int = 10) -> list[MinimalSource]:
    """Return the top-k sources for a query.

    Args:
        query: Natural-language or code query.
        k: Maximum number of sources to return.

    Returns:
        Ranked sources, each with a file path and a character span.

    Raises:
        RagError: If the index is missing or corrupt.
    """
```

### 16.6 Tests

Pirámide:

- **Unitarios:** tokenizer, chunkers, BM25, IoU, pydantic models, path logic.
- **Integración:** indexar un corpus pequeño de fixtures, buscar, generar JSON, evaluar.
- **End-to-end:** CLI con `subprocess` sobre fixtures.
- **API:** `TestClient`.
- **Propiedades:** invariantes de spans con `hypothesis` (opcional).

Fixtures:

```text
tests/fixtures/corpus/
  docs/feature.md
  vllm/module.py
  broken.py
  unicode.md
tests/fixtures/datasets/
  unanswered.json
  answered.json
```

No uses el corpus real en unitarios: son 36 MB y lentos. Usa 5–10 archivos representativos.

### 16.7 Golden files

Para evitar regresiones en chunking:

- Genera chunks de un fixture.
- Guarda un JSON con `(path, first, last, text_hash)`.
- Compara en el test.
- Si cambias el chunker, actualiza el golden conscientemente.

### 16.8 Tests de rendimiento

- Indexar fixtures < 1 s.
- 100 queries < 1 s.
- No los ejecutes en cada `pytest` si son lentos; márcalos con `@pytest.mark.slow`.

### 16.9 Logging

- `logging` a stderr, nivel INFO por defecto.
- `--verbose` para DEBUG.
- No uses `print` para logs; reserva stdout para resultados/Fire.
- Loguea fases: `Indexing 2874 files`, `Tokenizing 13466 chunks`, `Saved index`.
- En batch, tqdm a stderr.

### 16.10 Context managers

- `with open(...) as f:` siempre.
- SQLite: `with sqlite3.connect(...) as conn:` (ojo: no cierra la conexión, solo transacción; usa `contextlib.closing` si hace falta).
- `torch.inference_mode()` para generación.
- `tempfile.TemporaryDirectory()` para escrituras atómicas.

### 16.11 Determinismo

- Ordena archivos por path.
- Ordena términos en queries para el scoring (el resultado no depende del orden, pero la reproducibilidad de logs sí).
- Desempata por path/first.
- No uses `set` para emitir resultados sin ordenar.
- Fija `PYTHONHASHSEED` si comparas outputs exactos.

---

## 17. Packaging: uv, pyproject y Docker

### 17.1 uv

- `uv sync` crea `.venv` e instala dependencias del `pyproject.toml` y `uv.lock`.
- `uv run python -m src ...` ejecuta dentro del entorno.
- `uv lock` regenera el lock; hazlo tras cambiar dependencias.
- `uv sync --frozen` falla si el lock no coincide; úsalo en Docker/CI.
- `uv sync --all-groups` instala dev (pytest, flake8, mypy).
- `UV_PROJECT_ENVIRONMENT` permite usar un venv fuera del proyecto (Docker: `/opt/venv`).

### 17.2 pyproject

Campos clave:

```toml
[project]
name = "rag-against-the-machine"
requires-python = ">=3.10"
dependencies = ["fire", "pydantic>=2", "numpy", "tqdm", ...]

[dependency-groups]
dev = ["pytest", "flake8", "mypy", ...]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cpu" }
```

- `explicit = true` evita que uv use ese índice para todo.
- `torch` CPU evita descargar CUDA.
- No pongas `llm-sdk` si no existe el workspace.
- `sentence-transformers` arrastra `torch`, `transformers`, `scikit-learn`, `scipy`; no las dupliques sin necesidad.
- `fastapi` + `uvicorn[standard]` para el bonus 5.
- `python-multipart` solo si subes archivos; no es necesario, pero es inocuo.

### 17.3 Docker

Multi-stage:

```dockerfile
FROM ghcr.io/astral-sh/uv:0.12.21 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --all-groups --no-install-project
COPY . /app
```

Buenas prácticas:

- `.dockerignore` con `data/`, `.venv/`, `__pycache__/`, `.mypy_cache/`, `tools/vllm-0.10.1/`, `*.zip`.
- Usuario no-root (`appuser`), pero permite `--user $(id -u):$(id -g)` en runtime.
- Caches en volúmenes (`/cache/huggingface`, `/cache/uv`), no en la imagen.
- `libgomp1` para torch.
- `curl` para healthcheck/debug.
- No copies el corpus dentro de la imagen; móntalo.
- No descargues el modelo en build; hazlo en runtime con cache.

### 17.4 Makefile

Debe tener, como mínimo:

- `install`: `uv sync --all-groups`.
- `run`: `uv run python -m src $(ARGS)`.
- `debug`: `uv run python -m pdb -m src $(ARGS)`.
- `clean`: borra `__pycache__`, `.pyc`, `.mypy_cache`, `.pytest_cache`.
- `lint`: `flake8` + `mypy` con los flags exactos.
- `lint-strict`: `flake8` + `mypy --strict`.

Añadidos útiles:

- `setup-data`, `index`, `search`, `search-dataset`, `answer-dataset`, `evaluate`, `test`, `serve`.
- `docker-build`, `docker-run`, `docker-shell`, `docker-lint`.

No pongas `clean` destructivo por defecto (borrar el modelo o el índice sin avisar). Usa `fclean` para eso.

### 17.5 Reproducibilidad

- Commitea `uv.lock`, no `.venv`.
- Fija versiones mínimas, no exactas, salvo que un bug lo exija.
- Documenta la versión de Python y el hardware usado para medir.
- No commitees `data/`, `data/output/`, `*.npy`, `*.pkl`, modelos.
- `.gitignore` con `.venv/`, `__pycache__/`, `.mypy_cache/`, `.pytest_cache/`, `data/processed/`, `data/output/`, `*.pyc`, `.DS_Store`.

---

## 18. Defensa, recode y preguntas típicas

### 18.1 Demo de 5–8 minutos

1. `make install` o `uv sync` (mostrar que funciona en limpio).
2. `make index` (mostrar tqdm y tiempo < 5 min).
3. `make search Q="..." K=5` (mostrar paths y spans).
4. `make search-dataset` sobre docs y code.
5. `make evaluate` / moulinette (mostrar recall).
6. `make answer-dataset` (mostrar answer grounded).
7. Bonus: `index --semantic`, `search --method hybrid`, `index --incremental`, cache, `curl` a la API.
8. Enseñar `README.md` y `PROJECT_STATE.json`.

### 18.2 Recode drills

Practica modificaciones de 5–15 minutos:

1. Cambiar el default de `--max_chunk_size` a 1000 y explicar el efecto.
2. Añadir una stopword nueva y medir.
3. Cambiar `k1`/`b` por CLI.
4. Añadir un campo `score` a `MinimalSource` sin romper el contrato (pydantic extra).
5. Añadir un filtro `--extensions .md,.py` al indexador.
6. Añadir un comando `stats` que muestre nº chunks y avgdl.
7. Añadir un endpoint `/sources` a la API.
8. Cambiar el prompt para responder en español.
9. Añadir un `--top-files 3` a la diversificación.
10. Hacer que `search` acepte `--json` y devuelva JSON en stdout.
11. Añadir un test para un archivo Python vacío.
12. Cambiar la expansión de spans de 800 a 1200 y medir.
13. Añadir cache de tokenización de queries.
14. Implementar TF-IDF además de BM25 y conmutar por flag.
15. Añadir un `--exclude-dir tests` al indexador.

### 18.3 Preguntas típicas

**¿Por qué BM25 y no solo embeddings?**
Porque el corpus tiene identificadores exactos y el mandatory exige léxico; BM25 es rápido, interpretable y fuerte en coincidencia exacta. Los embeddings son un complemento.

**¿Por qué chunks de 1200 y no de 2000?**
Los spans GT tienen mediana ~1100; chunks más pequeños reducen ruido y el IoU 0.05 permite solapamiento parcial. 2000 es el máximo legal, no el objetivo.

**¿Cómo calculas los offsets de Python?**
AST da línea y columna en bytes UTF-8; convierto byte column a char column con `line.encode()[:col].decode()` y sumo el inicio de línea.

**¿Qué pasa si un archivo no parsea?**
Fallback a ventana de líneas, con validación de tamaño y offsets. No se pierde el archivo.

**¿Cómo evitas que un archivo acapare el top-k?**
Cap por archivo (2–3), dedup por solapamiento y agregación por archivo.

**¿Cómo mides recall@k?**
Mismo path y IoU ≥ 0.05; media macro por pregunta; reporto 1/3/5/10.

**¿Cómo funciona el incremental?**
Manifest con sha256/size/mtime; solo se re-chunkizan archivos cambiados; se actualizan postings/df/embeddings; cache se invalida por fingerprint.

**¿Qué cacheas?**
Índice en RAM, modelo/tokenizer, embeddings, queries en SQLite con fingerprint, respuestas en API.

**¿Cómo garantizas que no superas 2000 chars?**
Validación en `Chunk.__post_init__`, clamp al emitir, test de propiedad y validación antes de serializar.

**¿Qué haces si el modelo no está disponible?**
`answer_dataset` usa fallback extractivo y sigue; `answer` devuelve error controlado. El retrieval nunca depende del modelo.

**¿Por qué Fire?**
Es un requisito. Mapea métodos de una clase a subcomandos y genera ayuda automática.

**¿Cómo manejas k=0?**
Devuelvo listas vacías y `k: 0`; no llamo a `argpartition` ni a `nlargest` con k inválido.

**¿Cómo evitas tracebacks?**
Validación temprana, excepciones propias, `try/except` en bordes, mensajes a stderr y exit codes.

### 18.4 Trampas del evaluador

- Ejecuta `uv sync` desde la raíz: el `pyproject.toml` debe ser válido y el lock coherente.
- Puede usar un corpus/dataset distinto: no hardcodees.
- Puede modificar un archivo y pedir incremental.
- Puede pedir `k=0`, query vacía o dataset inválido.
- Puede mirar que no importes la moulinette.
- Puede pedir una demo de un bonus.
- Puede pedir un cambio de comportamiento en vivo (recode).
- Puede revisar que el README esté en inglés y tenga la primera línea exacta.

---

## 19. Glosario

| Término | Significado |
|---|---|
| **AST** | Abstract Syntax Tree; árbol sintáctico de Python. |
| **BM25** | Best Matching 25; función de ranking léxico. |
| **Chunk** | Fragmento indexado de un archivo, con offsets. |
| **Cold start** | Primer arranque sin caches. |
| **Corpus** | Conjunto de archivos indexados. |
| **df** | Document frequency; nº de chunks que contienen un término. |
| **Embedding** | Vector denso que representa significado. |
| **Fingerprint** | Hash que identifica una versión del índice. |
| **Ground truth** | Sources correctas de una pregunta. |
| **Hybrid** | Fusión de retrieval léxico y semántico. |
| **IDF** | Inverse Document Frequency. |
| **Inverted index** | Mapa término → posting list. |
| **IoU** | Intersection over Union; solapamiento de spans. |
| **KV cache** | Cache de claves/valores en generación. |
| **LLM** | Large Language Model. |
| **Overlap** | Solapamiento entre chunks consecutivos. |
| **Posting** | Par (chunk, frecuencia) de un término. |
| **RAG** | Retrieval-Augmented Generation. |
| **Recall@k** | Fracción de sources correctas recuperadas en top-k. |
| **RRF** | Reciprocal Rank Fusion. |
| **Span** | Rango de caracteres `[first, last)`. |
| **TF** | Term frequency. |
| **Token** | Unidad del tokenizer del modelo o del índice. |
| **Top-k** | Los k mejores resultados. |

---

## 20. Referencias

### Retrieval

- Manning, Raghavan, Schütze. *Introduction to Information Retrieval*. Cambridge University Press, 2008. Capítulos 1, 2, 6, 8, 11.
- Robertson & Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 2009.
- Trotman, Puurula, Burgess. *Improvements to BM25 and Language Models Examined*. ADCS 2014.
- Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR 2009.
- Python `ast` docs: https://docs.python.org/3/library/ast.html
- Python `re` docs: https://docs.python.org/3/library/re.html

### Embeddings

- Reimers & Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
- `sentence-transformers` docs: https://www.sbert.net/
- Model card `sentence-transformers/all-MiniLM-L6-v2`: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Johnson, Douze, Jégou. *Billion-scale similarity search with GPUs* (FAISS). 2017.

### LLM

- Qwen Team. *Qwen3 Technical Report*. 2025. https://huggingface.co/Qwen/Qwen3-0.6B
- Hugging Face Transformers docs: https://huggingface.co/docs/transformers/
- Vaswani et al. *Attention Is All You Need*. NeurIPS 2017.
- Holtzman et al. *The Curious Case of Neural Text Degeneration*. ICLR 2020.

### Ingeniería

- FastAPI docs: https://fastapi.tiangolo.com/
- Uvicorn docs: https://www.uvicorn.org/
- uv docs: https://docs.astral.sh/uv/
- Pydantic v2 docs: https://docs.pydantic.dev/
- Python Fire docs: https://github.com/google/python-fire
- tqdm docs: https://tqdm.github.io/
- Docker docs: https://docs.docker.com/
- PEP 257: https://peps.python.org/pep-0257/
- flake8: https://flake8.pycqa.org/
- mypy: https://mypy.readthedocs.io/

### Evaluación

- `rag.md` (subject), `tools/ev.md` (moulinette).
- Dataset público en `tools/datasets_public/`.
- Métricas de recuperación: https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)

---

## 21. Optimizaciones e ingesta web (documentos derivados)

Este documento cubre la teoría base del mandatory y los bonus. El análisis
aplicado y el diseño web viven en dos ficheros hermanos, para no mezclar
decisiones ya validadas con propuestas aún no medidas:

- [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) prioriza las mejoras de retrieval y de
  generación para `Qwen/Qwen3-0.6B`: baseline y holdout, pesos por campo, cap por
  archivo, expansión controlada, hybrid con RRF, reranking, contextual retrieval
  sin LLM, late chunking, query rewriting condicionado, caché y prompt corto.
  Las cifras externas se tratan como hipótesis, no como resultados locales.
- [`WEB_CHUNKING.md`](WEB_CHUNKING.md) describe —**solo en papel**— cómo ingestar
  URLs con `html.parser`/`urllib`, persistir una proyección de texto para HTML,
  chunker JS/TS sobre código crudo y mantener un corpus/índice web separado.
  El índice mandatory, su fingerprint y el allowlist por defecto no se tocan.

Regla derivada: la teoría de las secciones 3–7 manda sobre el default; las palancas
de `OPTIMIZATIONS.md` entran solo con medición local, y el diseño de
`WEB_CHUNKING.md` no existe en código hasta que se planifique e implemente como
capa opcional.

### Referencias añadidas

- Anthropic, *Contextual Retrieval*: https://www.anthropic.com/research/contextual-retrieval
- Jina AI, *Late Chunking*: https://jina.ai/news/late-chunking-in-long-context-embedding-models/ — arXiv https://arxiv.org/abs/2409.04701
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion*: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
- Deb et al., *RRF reconsidered*: https://doi.org/10.1145/3596512
- Practical Logix, *Enterprise RAG Architecture Playbook* (2026): https://www.practicallogix.com/the-enterprise-rag-architecture-playbook-patterns-for-production/
- NKK Innovations, *Production RAG Guide*: https://nkkinnovations.com/ai-forge/spotlight/production-rag-guide

---

> **Recordatorio final:** el mandatory se valida con retrieval, no con prosa. Mide, itera y documenta. Los bonus son la guinda, no la base.

