# WEB_CHUNKING — Diseño del chunker/ingestor web

> **Estado: solo documentado. No implementado.** Este documento describe un diseño
> futuro para ingestar URLs/páginas web y preparar su información para indexación.
> No se han añadido módulos, comandos, tests ni dependencias. `pyproject.toml` y
> `uv.lock` siguen intactos y el evaluador debe poder ejecutar
> `uv sync` / `uv run python -m src` sin cambios.

---

## 1. Objetivo y límites

Queremos poder decir: “dame esta URL (o un pequeño conjunto de URLs), extrae lo
relevante y déjalo listo para buscar”. El diseño debe cumplir tres reglas duras:

1. **El índice mandatory no se toca.** `data/raw/vllm-0.10.1/` →
   `data/processed/` y su fingerprint `b30d0f01…09a9` quedan intactos.
2. **Los spans siguen siendo exactos.** Todo `first`/`last` debe reconstruir
   exactamente el texto del fichero almacenado, con `last - first <= 2000`.
3. **Cero dependencias nuevas.** Solo `stdlib`: `html.parser`, `urllib.request`,
   `urllib.parse`, `urllib.robotparser` (opcional), `json`, `re`, `hashlib`,
   `pathlib`, `dataclasses`.

Lo anterior implica una decisión importante: **no ampliar el allowlist por defecto
de `CorpusWalker` con `.html`/`.js`**. Eso cambiaría el corpus mandatory, sus
fingerprints y sus recuentos. La ingesta web vivirá en un corpus separado y con
un índice separado.

---

## 2. Arquitectura propuesta

```text
URL(s)
  │
  ▼
src/web/fetch.py        HttpFetcher (urllib, timeout, max_bytes, http/https only)
  │ FetchResult(url, final_url, text, content_type)
  ▼
src/web/extract.py      HtmlExtractor (html.parser + json.loads)
  │ WebDocument(url, title, text, metadata, links, source_type)
  ▼
data/raw/web/<slug>-<hash>.txt      texto proyectado y legible
data/raw/web/<slug>-<hash>.js       código JS/TS tal cual se descargó
  │
  ├─ HtmlChunker  ──► chunks del .txt proyectado
  └─ JavaScriptChunker ──► chunks del .js/.ts original
  │
  ▼
data/processed_web/     chunks.jsonl + bm25.json.gz + manifest.json
```

`data/processed_web/` es un índice **opcional**. Para buscar en él se pasaría
`--index_dir data/processed_web` a un comando de búsqueda; nunca se mezclará con
los datasets del subject, porque sus `file_path` no empiezan por
`data/raw/vllm-0.10.1/`.

### Módulos futuros

| Módulo | Responsabilidad |
|---|---|
| `src/web/fetch.py` | Contrato `UrlFetcher` y `HttpFetcher` con `urllib`. Inyectable en tests para no usar red. |
| `src/web/extract.py` | `WebDocument`, `HtmlExtractor` y helpers de limpieza. Convierte HTML en texto proyectado con metadatos. |
| `src/chunking/html_chunker.py` | Chunking del **texto proyectado guardado**, no del HTML crudo. |
| `src/chunking/javascript_chunker.py` | Chunking estructural de `.js/.mjs/.jsx/.ts/.tsx` sobre el código crudo guardado. |
| `src/web/ingest.py` | `WebIngestor`: BFS, límites, dedupe, escritura atómica y resumen. |
| `src/cli.py` | Comandos Fire propuestos: `ingest_web`, `web_stats`, `web_search`. |
| `Makefile` | Targets opcionales propuestos: `ingest-web`, `web-index`, `web-search`. |

---

## 3. Por qué guardamos una proyección de texto para HTML

Un navegador convierte el DOM en texto visible; un `HTMLParser` también, pero al
hacerlo colapsa espacios, decodifica entidades (`&amp;` → `&`), inserts saltos de
bloque y descarta scripts. Esa cadena resultante **no es un substring del HTML
crudo**. Si emitimos spans sobre el HTML original, `text[first:last]` no devolvería
el texto limpio y el contrato de `Chunk` se rompería.

La solución es persistir primero la proyección limpia y chunker esa proyección:

```text
HTML descargado ──extrae──► data/raw/web/docs-config.txt ──chunker──► Chunk
```

Así el span apunta a un fichero real y legible. La URL original se conserva como
metadato dentro del propio fichero, así que un resultado sigue siendo trazable.

### Formato de texto proyectado (propuesto)

```text
URL: https://example.com/docs/config
Title: Configuration reference
Description: How to configure the serving stack.
Canonical URL: https://example.com/docs/config
Heading: Serving > Configuration
Breadcrumb: Docs > Serving > Configuration
JSON-LD name: Configuration reference
Link: API reference -> https://example.com/docs/api

Configuration reference
========================

The server reads ...
```

Todo lo anterior está dentro del fichero guardado. Los spans de metadata y de
cuerpo pueden ser exactos; `search_text` puede añadir etiquetas (`Heading:`,
`Link:`) solo para scoring, igual que ya hace `Chunk.search_text` con
`file_path`/`symbol`/`breadcrumb` en el corpus mandatory.

---

## 4. `HtmlExtractor` (diseño)

Basado en `html.parser.HTMLParser`, sin librerías de terceros.

### Qué extrae

- `title` de `<title>`.
- `meta description`, `og:description`, `keywords`, `og:title`, `og:site_name`.
- `<link rel="canonical" href="...">`, resuelto con `urljoin(base_url, href)`.
- Headings `<h1>`–`<h6>` y su ruta jerárquica (`breadcrumb`).
- Elementos con `class`/`id` que contengan `breadcrumb` —también dentro de
  `<nav>`—, porque suelen tener el camino de navegación.
- `JSON-LD` de `<script type="application/ld+json">`: `@type`, `name`,
  `headline`, `description`, `url`, `datePublished`, `dateModified`, `author.name`,
  `publisher.name` y nombres de `breadcrumb`.
- Texto visible de párrafos, listas, tablas, `<code>` y `<pre>`.
- Anchors `<a href>` y assets `<script src>` / `<link href>` para descubrir
  enlaces del mismo sitio; texto del anchor + URL resuelta.

### Qué descarta

- Contenido ejecutable: `<script>` salvo `application/ld+json`, `<style>`,
  `<noscript>`, `<template>`, `<iframe>`, `<svg>`, `<form>`, `<button>`,
  `<select>`, `<option>`.
- Chrome de navegación: `<nav>`, `<footer>`, `<aside>`.
- Bloques con `class`/`id`/`role` que indiquen `cookie`, `consent`, `gdpr`,
  `banner`, `popup`, `modal`, `toast`, `advert`, `navigation` o `dialog`.

El parser debe manejar entidades y `getpos()` para no perder `&`, acentos ni saltos
de línea. Todo el texto se normaliza a una proyección estable (espacios colapsados,
saltos de bloque) antes de escribirse; esa proyección es la fuente de verdad.

### Límite conocido

Las SPA que renderizan el contenido con JavaScript no se indexarán bien: el
`HTMLParser` ve el HTML inicial, no el DOM final. No se ejecutará JS por seguridad.
Si más adelante se necesita, habría que añadir un renderer explícito detrás de un
flag, con su propio coste y riesgo; no entra en este diseño.

---

## 5. `HtmlChunker` (diseño)

Entrada: el contenido de `data/raw/web/<slug>-<hash>.txt`, no HTML crudo.

- Archivos `<= max_chunk_size` → un chunk.
- Archivos grandes → empaquetar bloques por líneas no vacías, priorizando las
  líneas `Heading:` / `Breadcrumb:` y los párrafos completos.
- Un bloque gigante → `line_windows` con overlap ~120, ya existente en
  `src/chunking/base.py`.
- `lang="html"` (o `"web"`), `breadcrumb` con la ruta de headings y `symbol=None`.
- `Chunk.text` siempre es `stored_text[first:last]`.
- Nunca devolver un chunk de más de 2000 caracteres.

La lógica puede reutilizar el patrón de `TextChunker._pack_paragraphs`: la
proyección ya tiene párrafos separados por líneas en blanco, así que no hace falta
un segundo parser.

---

## 6. `JavaScriptChunker` (diseño)

Entrada: código JS/TS tal cual se guardó. Aquí sí podemos emitir spans sobre el
archivo original porque no hay transformación de texto.

Estrategia estructural ligera, sin parser de JavaScript:

| Unidad | Señal |
|---|---|
| Import / export | `import`, `export { ... }`, `export default`, `export const`. |
| Función | `function nombre(`, `async function nombre(`, `const nombre = (...) =>`. |
| Clase | `class Nombre`, methods dentro del bloque. |
| Constante / configuración | `const NAME =`, `export const NAME =`. |
| Bloque / fallback | líneas sin señal clara, agrupadas hasta ~1200 caracteres. |

Algoritmo previsto:

1. Calcular `line_starts(text)` con `src/utils/text.py`.
2. Recorrer líneas y marcar inicios de unidad con regex conservadores.
3. Agrupar unidades pequeñas contiguas hasta ~1200 caracteres, sin pasar de 2000.
4. Si una unidad supera el límite, dividir por líneas con `line_windows` y overlap.
5. Para código minificado (una sola línea gigante), usar ventana de caracteres.
6. Rellenar `symbol` con el nombre de función/clase/export cuando sea fiable.
7. Validar todos los spans con `Chunk.from_span`.

No se intenta un AST completo de JS/TS: añadiría dependencias y complejidad sin
evidencia de que mejore este corpus.

---

## 7. `WebIngestor` (diseño)

- **Entrada:** lista de URLs semilla; opciones `max_depth` (default 1–2),
  `max_pages` (default 50), `same_site=True`, `max_bytes` (default 2 MiB),
  `timeout`, `delay`, `fetcher` inyectable.
- **Fetch:** `urllib.request` con `User-Agent` identificable, solo esquemas
  `http`/`https`, redirecciones restringidas a esos esquemas, decodificación con
  el charset de la respuesta o `utf-8` con `errors="replace"`.
- **Robots:** `urllib.robotparser` opcional; si se activa, respetar `Disallow`.
- **Descubrimiento:** BFS sobre los links extraídos, filtrando por dominio salvo
  `include_external=True`; dedupe por URL normalizada y por hash de contenido.
- **Clasificación:** por `Content-Type` y extensión: `text/html` → extracción;
  `application/javascript`, `text/javascript`, `.js/.mjs/.jsx/.ts/.tsx` → código;
  resto se omite con aviso.
- **Nombres:** `slug` de la URL + prefijo del SHA-256 de la URL, para evitar
  colisiones y no depender del título remoto.
- **Escritura:** atómica, igual que `src/utils/io.py`; el manifest web se escribe
  al final como commit marker.
- **Errores:** una URL que falla no aborta el batch; se acumula en `failures` y se
  muestra el resumen. Nunca traceback desde la CLI.
- **Índice:** `data/processed_web/` con el mismo `Indexer` pero apuntando a
  `data/raw/web/`. El manifest web tiene fingerprint propio; no se toca el manifest
  mandatory.

### CLI propuesta (no existente)

```bash
uv run python -m src ingest_web --urls https://example.com/docs \
  --max_depth 1 --max_pages 20

uv run python -m src web_stats
uv run python -m src web_search "how to configure X" --k 5 \
  --index_dir data/processed_web
```

Los ejemplos son **diseño**, no comandos ejecutables todavía.

---

## 8. Criterios de aceptación para una futura implementación

No se darán por terminados hasta que todo esto sea cierto:

1. Tests con `fetcher` falso y fixtures HTML/JS locales; **sin red real**.
2. HTML: se conservan título, headings, breadcrumb, descripción, JSON-LD y texto
   visible; se descartan scripts ejecutables, estilos, nav/footer/aside y banners
   de cookies.
3. JS/TS: se detectan imports/exports, funciones, clases y constantes; el
   minificado cae a ventanas sin perder contenido.
4. Para cada chunk: `0 <= first < last <= len(stored_text)` y
   `last - first <= 2000`; `Chunk.text == stored_text[first:last]`.
5. Unicode y CRLF reconstruidos exactamente; archivos vacíos y oversize sin crash.
6. Antes y después de la ingesta, `make index` sobre `data/raw/vllm-0.10.1/`
   produce el mismo fingerprint y los mismos recuentos; `data/processed/` no se
   modifica.
7. Salida de búsqueda web usa `data/raw/web/...` y nunca se envía a los datasets
   del subject.
8. `pyproject.toml` y `uv.lock` sin cambios; `make lint` y `make test` en verde.

---

## 9. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Páginas dinámicas sin contenido en el HTML inicial | Documentar el límite; no ejecutar JS; opción futura explícita con renderer. |
| Banners, menús y boilerplate dominan el índice | Lista de etiquetas y patrones de `class`/`id`/`role` descartados. |
| Redirección a `file://` u otro esquema | Validar esquema antes y después de seguir redirecciones; `HTTPRedirectHandler` propio. |
| Descargas enormes o lentas | `max_bytes`, `timeout`, `delay`, `max_pages`, `max_depth`. |
| Charset equivocado | Usar el charset declarado y `errors="replace"`; guardar siempre UTF-8. |
| Colisiones de nombres de fichero | `slug + hash corto de la URL`, con escritura atómica. |
| Contenido duplicado entre URLs | Dedupe por hash de contenido y por URL normalizada. |
| Contaminación del índice mandatory | Corpus, índice y comandos separados; no tocar el allowlist por defecto. |
| Aspectos legales / ToS | Respetar `robots.txt` cuando esté activado, identificar el `User-Agent`, no eludir límites. |

---

## 10. Secuencia de trabajo futura

- [ ] Añadir las tareas concretas a `docs/PLANNING.md` antes de tocar código.
- [ ] Tests unitarios de `HtmlExtractor` y `JavaScriptChunker` con fixtures.
- [ ] Implementar `fetch.py` con `UrlFetcher` inyectable y sin red en tests.
- [ ] Implementar `ingest.py` con BFS, límites, dedupe y escritura atómica.
- [ ] Cablear chunkers e índice `data/processed_web/` sin tocar el default.
- [ ] Añadir comandos Fire y targets Makefile opcionales.
- [ ] Verificar fingerprint mandatory idéntico, lint y suite completa.
- [ ] Actualizar `PROJECT_STATE.json`, `NEXT_STEPS.md`, `THEORY.md` y `README.md`.

---

> Recordatorio: esto es una **capa opcional de ingesta**, no una extensión del
> corpus del subject. Si algún día se decide meter páginas web en el índice
> mandatory, habría que recalcular fingerprints, rehacer el baseline de recall y
> volver a validar todos los thresholds desde cero.
