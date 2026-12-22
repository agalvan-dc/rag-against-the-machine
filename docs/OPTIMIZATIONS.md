# OPTIMIZATIONS — Optimizaciones RAG priorizadas

> Documento de análisis. **Estado: documentado, no implementado.** Este cambio no toca
> `src/`, `tests/`, `pyproject.toml` ni `uv.lock`. Ninguna palanca de aquí se activa por
> defecto sin una medición local previa.
>
> Las cifras citadas de terceros son resultados **reportados por sus autores**, no
> benchmarks replicados en este repositorio. La métrica que manda aquí es
> `recall@k` con `IoU >= 0.05` sobre el ground truth del subject.

---

## 1. Punto de partida real

Estado verificado en `PROJECT_STATE.json` y en el código al escribir este documento:

| Hecho | Valor / consecuencia |
|---|---|
| Fase 1 (indexing) | Cerrada. Índice real en `data/processed/`: 26.948 chunks de 2.777 archivos, fingerprint `b30d0f01…09a9`. |
| Tiempo de indexación | 2,31 s con caché caliente en Docker; desglose frío ~15–16 s. Límite: 300 s. |
| BM25 | Propio, con postings Python y scoring vectorizado con NumPy: 1,9 s / 199 preguntas (9,6 ms/query). |
| Retrieval | `Retriever.search` y `SearchPipeline.search_dataset` terminados: carga perezosa, pool de `k * 10`, dedup por `(path, first, last)` y guardas de span. |
| Aún no aplicado | Diversificación por archivo, expansión de vecinos, reranking, hybrid activo y boosts calibrados. `max_per_file` existe solo como parámetro reservado. |
| Generación / evaluación | Stubs; `answer`, `answer_dataset` y `evaluate` siguen pendientes. |
| Recall público | `null` en `PROJECT_STATE.json`: todavía no hay baseline oficial de recall@5. |
| Suite | 321 tests, flake8 + mypy limpios en 71 archivos (verificación previa). |

Conclusión: **el cuello no es la velocidad**, es la calidad del ranking y la falta de
baseline. Optimizar el prompt de un modelo de 0,6 B antes de medir retrieval sería
perder el tiempo: el modelo solo puede responder con lo que le pasamos.

---

## 2. Cómo se priorizó

Cada palanca se puntúa con cuatro criterios:

1. **Impacto esperado** sobre `recall@5` docs/code o sobre el presupuesto de 200 queries.
2. **Coste** de implementación y de cómputo en CPU.
3. **Riesgo** de degradar el mandatory o el modo por defecto.
4. **Reversibilidad**: si se puede meter detrás de un flag y medir con ablation.

Regla: primero lo que es barato, medible y no cambia el formato del índice. Lo que
requiere nuevos modelos o dependencias va después y siempre opt-in.

---

## 3. Tabla de optimizaciones

### P0 — Hacer antes de tocar el ranking

| # | Palanca | Impacto esperado | Coste | Riesgo | Aplicación concreta aquí |
|---|---|---|---|---|---|
| 1 | **Baseline y train/holdout** | Máximo: sin esto no se sabe si una mejora es real. | Bajo | Ninguno | Ejecutar `search_dataset` sobre docs y code, `evaluate`/moulinette en local, partir 70/30 y registrar recall@1/3/5/10 en `PROJECT_STATE.json`. `public_docs_recall5` y `public_code_recall5` están a `null`. |
| 2 | **Pesos por campo (path / symbol / breadcrumb)** | Alto en code y en preguntas “¿dónde está…?”. | Bajo-medio | Medio si se sobre-pesa el path | `Chunk.search_text` **ya** concatena cuerpo + `file_path` + `symbol` + `breadcrumb`, pero sin pesos. Probar BM25F o concatenación ponderada; empezar con `body=1.0`, `path=0.3–0.6`, `symbol=0.8–1.2`, `breadcrumb=0.5–0.8`. Medir ablations. |
| 3 | **Diversificación y cap por archivo** | Alto: evita que 5 chunks del mismo archivo ocupen el top-k. | Bajo | Bajo si hay fallback | `Retriever` ya pide `k*10` candidatos; aplicar `max_per_file=2–3`, dedup por solapamiento >80 % y relajar el cap si faltan resultados. El subject tiene 1 source/pregunta en público, así que desperdiciar slots es caro. |
| 4 | **Expansión controlada de spans** | Medio-alto en IoU cuando el chunk acierta zona pero es corto. | Bajo-medio | Medio: expandir demasiado baja la precisión | Expandir el chunk ganador hasta 600–1000 caracteres, nunca 2000 por defecto. Un span de 800 que contiene un GT de 400 da IoU 0,5; uno de 2000 con GT de 100 queda en 0,05, justo en el umbral. |

### P1 — Ganancias grandes una vez exista baseline

| # | Palanca | Impacto esperado | Coste | Riesgo | Aplicación concreta aquí |
|---|---|---|---|---|---|
| 5 | **Hybrid BM25 + dense con RRF** | Medio-alto en docs parafraseadas; bajo en identificadores exactos. | Medio (bonus 1 ya previsto) | Medio si se activa por defecto | Recuperar ~100–150 candidatos por señal, fusionar por rango con `k=60` (decisión D008 ya aceptada) y pasar solo los mejores 5–10 al generador. No mezclar escalas BM25/cosine directamente. |
| 6 | **Reranking ligero** | Alto en precisión del top-k si el pool contiene al archivo correcto. | Medio-alto en CPU | Medio: latencia y dependencia | Solo después del hybrid. Un cross-encoder pequeño o un reranker por features (coincidencia de símbolo, path, proximidad de términos) reordena el top-20–50. Qwen3-0.6B debe ver pocos chunks, no 150. |
| 7 | **Contextual retrieval sin LLM** | Medio: mismo principio que Anthropic, sin coste de modelo. | Bajo-medio | Bajo | El repo ya tiene heading breadcrumb, `symbol` y `file_path`. Úsalos como prefijo *indexado* del chunk (no como span) para contextual BM25 y, si se activa embeddings, para contextual embeddings. El paper de Anthropic usa contextos generados por LLM; aquí es una aproximación barata, no el mismo experimento. |

### P2 — Solo si el error analysis lo justifica

| # | Palanca | Impacto esperado | Coste | Riesgo | Aplicación concreta aquí |
|---|---|---|---|---|---|
| 8 | **Late chunking** | Medio en búsqueda densa; nulo en BM25 puro. | Alto | Medio | Jina reporta ~3,6 % de mejora relativa en nDCG medio sobre BeIR embebiendo el documento completo antes de hacer pooling por chunk. Requiere modelo de embeddings con contexto largo; tiene sentido para bonus 1/2, no para el índice mandatory. |
| 9 | **Query rewriting / HyDE condicionado** | Variable; ayuda en preguntas conceptuales, puede dañar preguntas con identificadores exactos. | Alto (inferencia extra) | Alto | Usar solo como rama para docs, con clasificador o regla explícita, y comparar contra baseline. Con Qwen3-0.6B, generar una query hipotética suele costar más que la propia respuesta y puede inventar símbolos. |
| 10 | **Caché de queries e índice** | Latencia, no recall. | Bajo | Bajo | Bonus 4: caché LRU + SQLite por fingerprint. Útil para repetir queries y para el benchmark de 200 preguntas; no sustituye mejorar el ranking. |

### P3 — Generación con un modelo pequeño

| # | Palanca | Impacto esperado | Coste | Riesgo | Aplicación concreta aquí |
|---|---|---|---|---|---|
| 11 | **Prompt y presupuesto ajustados a 0.6B** | Alto en groundedness; no cambia recall. | Bajo | Bajo | `enable_thinking=False`, sources numeradas con `path [first:last]`, 5–10 chunks como mucho, `max_new_tokens` corto, greedy, sin frases tipo “según los fragmentos proporcionados…” innecesarias. Si el modelo falla, fallback extractivo. El contexto se mide en tokens del tokenizer de Qwen3 (~151k vocabulario), no en caracteres. |
| 12 | **Incremental indexing** | Operativo, no calidad. | Medio | Bajo | Bonus 3: usar los hashes por archivo del manifest para reindexar solo lo cambiado. Ayuda en recode/defensa, no en recall@5. |

---

## 4. Qué no hacer

- **No activar embeddings ni reranking por defecto.** El mandatory debe seguir
  funcionando con BM25 puro, sin descargas extra y dentro de 5 min.
- **No prometer los porcentajes de terceros como métricas propias.** Son
  referencias de diseño; hasta que no corramos `evaluate` local, el único baseline
  válido es el que quede en `PROJECT_STATE.json`.
- **No cambiar el prefijo lógico `data/raw/vllm-0.10.1/`.** Ningún boost ni
  normalización puede tocar `file_path`.
- **No emitir sources >2000 caracteres.** Un solo source inválido invalida todo el
  JSON de salida.
- **No mezclar el corpus web opcional con este índice.** Ver
  [`WEB_CHUNKING.md`](WEB_CHUNKING.md): el índice mandatory y su fingerprint deben
  quedarse intactos.
- **No añadir dependencias “por si acaso”.** `pyproject.toml` y `uv.lock` siguen
  siendo la fuente de verdad para `uv sync` / `uv run python -m src`.

---

## 5. Protocolo de experimentos

| Paso | Acción | Salida |
|---|---|---|
| 1 | Congelar configuración actual y ejecutar docs + code completos. | Baseline recall@1/3/5/10 y tiempos p50/p95. |
| 2 | Partir ground truth en train 70 % / holdout 30 %; fijar semilla. | Dos subsets, sin tocar el código de `src/`. |
| 3 | Cambiar **una** variable de la tabla anterior. | Una config por experimento. |
| 4 | Ejecutar `search_dataset` una vez por dataset y `evaluate`/moulinette en local. | CSV con recall y latencia. |
| 5 | Repetir en holdout. | Descartar mejoras que solo viven en train. |
| 6 | Si hay mejora neta y el default sigue verde, actualizar `PROJECT_STATE.json` y congelar. | Configurable por flag; default documentado. |

Matriz inicial recomendada, una variable a la vez:

| Variable | Valores |
|---|---|
| `max_chunk_size` | 600, 800, 1000, 1200, 1500, 2000 |
| `k1` / `b` | 1.2 / 0.65, 1.5 / 0.75, 1.8 / 0.85 |
| `path_weight` | 0, 0.3, 0.5, 0.8 |
| `symbol_weight` | 0, 0.5, 1.0, 1.5 |
| `max_per_file` | 1, 2, 3, ∞ |
| `expansion_target` | 0, 400, 800, 1200 caracteres |
| `candidate_pool` | 50, 100, 150 |
| `rerank_top_n` | 20, 50 |

---

## 6. Relación con los módulos del repo

| Módulo | Palancas que lo tocarían (cuando se implementen) |
|---|---|
| `src/indexing/tokenizer.py` | Pesos por campo, bigramas en headings/símbolos, stemming light. |
| `src/chunking/*` | Tamaño de chunk, breadcrumb/symbol como metadatos indexables, late chunking solo para embeddings. |
| `src/indexing/lexical.py` | BM25F, IDF por campo, calibración de `k1`/`b`. No cambiar el formato JSON sin migración. |
| `src/retrieval/retriever.py` | Pool, cap por archivo, dedup por solapamiento, expansión, reranking. |
| `src/retrieval/hybrid.py` | RRF `k=60` entre léxico y semántico (bonus 2). |
| `src/retrieval/router.py` | Clasificación suave docs/code para activar rewrites o pesos distintos. |
| `src/retrieval/cache.py` | Caché por fingerprint y por query (bonus 4). |
| `src/pipeline.py` | Un único `Retriever` por batch; medir una sola carga de índice. |
| `src/generation/{context,prompt,llm}.py` | Presupuesto de tokens, contexto numerado, `enable_thinking=False`, fallback extractivo. |
| `src/evaluation.py` | Recall@k local e IoU para cerrar el loop de experimentos. |

---

## 7. Fuentes

- Anthropic, *Contextual Retrieval*: https://www.anthropic.com/research/contextual-retrieval — reporta reducciones de fallos de retrieval del 49 % con retrieval contextual y del 67 % con reranking. Usa contextos generados por LLM; aquí solo tomamos la idea de indexar contexto ya disponible (heading, path, símbolo). No es una replicación.
- Jina AI, *Late Chunking*: https://jina.ai/news/late-chunking-in-long-context-embedding-models/ y arXiv https://arxiv.org/abs/2409.04701 — reporta ~3,6 % de mejora relativa en nDCG medio en BeIR. Aplica a embeddings de documento completo, no a BM25.
- Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion* (SIGIR 2009): https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf — base de RRF con `k=60`. Estudios posteriores matizan la sensibilidad de parámetros; por eso debe medirse con ablation.
- Deb et al., *RRF reconsidered*: https://doi.org/10.1145/3596512 — señala que una combinación convexa calibrada puede superar RRF; útil como experimento, no como default.
- Practical Logix, *Enterprise RAG Architecture Playbook* (2026): https://www.practicallogix.com/the-enterprise-rag-architecture-playbook-patterns-for-production/ — describe el patrón production habitual: hybrid BM25+dense más reranker, con recuperación amplia y contexto estrecho.
- NKK Innovations, *Production RAG Guide*: https://nkkinnovations.com/ai-forge/spotlight/production-rag-guide — coincide en hybrid + reranking y advierte contra query rewriting/HyDE no evaluados.
- Documentación base ya citada en [`THEORY.md`](THEORY.md): BM25, tokenización code-aware, chunking, evaluación IoU y Qwen3-0.6B.

---

> Resumen para la defensa: **medir primero, diversificar y ponderar campos después,
> hybrid/rerank solo con baseline, y prompt al final.** El modelo de 0,6 B no arregla
> un retrieval malo; un retrieval bueno hace que el modelo pequeño parezca mejor.
