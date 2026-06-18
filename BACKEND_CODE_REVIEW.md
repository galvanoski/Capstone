# Backend Code Review

Code review of `backend/` — `backend/api/routes.py`, `backend/graph/`, `backend/middleware/`, `backend/memory/`, `backend/rag/`, `backend/db/`, `backend/tracking/`.

---

## Critical (must fix)

### 1. API key vacío = falla silenciosa

`os.getenv("OPENROUTER_API_KEY", "")` crea un cliente LLM con key vacía en todos los módulos. Si la variable de entorno no está definida, el cliente se instancia silenciosamente y falla con un 401 críptico en runtime.

**Fix:** Validar en startup que `OPENROUTER_API_KEY` esté definido y no sea vacío.

```python
# En main.py o al inicio de routes.py
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY is required but not set")
```

**Archivos afectados:**
- `api/routes.py:80`
- `graph/nodes/copywriter.py:307`
- `graph/nodes/image_generator.py:157`
- `middleware/geekcat.py:230`
- `rag/pipeline.py:26`

---

### 2. SQLite `check_same_thread=False` en conexión global

`sqlite3.connect(..., check_same_thread=False)` crea una conexión global accedida desde sync y async code. El lock `_thread_db_lock` solo protege a nivel Python, no los writes concurrentes de SQLite. Riesgo de corrupción de datos bajo carga.

**Fix:** Usar WAL mode + connection pooling, o migrar a `aiosqlite`.

**Archivo:** `api/routes.py:97`

---

### 3. Thread cache sin límite — riesgo de OOM

`_threads: dict[str, dict] = {}` crece indefinidamente sin política de evicción. Cada thread cargado desde la DB o creado se queda en memoria para siempre. Bajo carga de producción, esto causa OOM.

**Fix:** Implementar LRU cache con `maxsize` o TTL, o usar un WeakValueDictionary.

**Archivo:** `api/routes.py:62`

---

### 4. SSRF vía `_fetch_url_text`

El contenido del usuario se escanea en busca de URLs que se obtienen en el servidor sin allowlist. Un atacante puede crear URLs apuntando a servicios internos (`169.254.169.254` para metadata de AWS, `localhost` para servicios internos).

**Fix:** Implementar allowlist de dominios, bloquear rangos de IP privada, y validar que las URLs apunten a dominios públicos.

**Archivo:** `api/routes.py:434-450`

```python
import ipaddress, urllib.parse

def _is_safe_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    try:
        ip = ipaddress.ip_address(parsed.hostname)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        pass
    ALLOWED_DOMAINS = {"example.com", "trendingtopics.com"}
    return parsed.hostname in ALLOWED_DOMAINS
```

---

### 5. Sin autenticación — user_id impersonable

`user_id` llega del request sin validar ni autenticar. Cualquier caller puede impersonar a cualquier usuario enviando un `user_id` diferente.

**Fix:** Implementar autenticación (session cookie, JWT, o API key) y derivar `user_id` del token, nunca del request body.

**Archivos:** `api/routes.py:2595`, `api/schemas.py:9`

---

### 6. Upload sin límite de tamaño

`await file.read()` lee el archivo completo a memoria sin check de tamaño. Un upload de varios GB causa OOM.

**Fix:** Agregar validación de tamaño antes del read.

```python
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
if file.size and file.size > MAX_UPLOAD_SIZE:
    raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_SIZE // (1024*1024)} MB)")
```

**Archivo:** `api/routes.py:2811`

---

### 7. `research_node` retorna datos hardcodeados

El nodo de research retorna strings fijos sobre "AI agents adoption, Rust ecosystem..." que se inyectan en cada prompt como si fueran trends reales. El comentario dice "could call an external trends API" pero el stub se trata como datos reales.

**Fix:** O eliminar los datos hardcodeados (retornar string vacío), o realmente integrar con una API de trends.

**Archivo:** `graph/nodes/research.py:75-79`

---

## Medium (should fix)

### 8. Global mutable state — singletons implícitos

`_graph`, `_middleware`, `_memory` son singletons seteados vía `init_routes()`. Crean acoplamiento implícito y hacen imposible testear con múltiples configuraciones. `deps.py` existe pero no se usa para graph/middleware.

**Archivo:** `api/routes.py:57-59`

---

### 9. `routes.py` es un god file de 3397 líneas

Contiene CRUD de threads, 6+ SSE streams, validación de relevancia, parsing HTML, extracción de URLs, merge de mensajes, formateo de SEO, y más. Debería dividirse en módulos dedicados.

**Archivo:** `api/routes.py`

**Propuesta de división:**
```
api/routes.py              → solo inicialización y health check
api/threads.py             → CRUD de threads + thread state
api/sse_chat.py            → _sse_send_message
api/sse_generate.py        → _sse_generate_image, _sse_generate_mockup, _sse_generate_image_prompt
api/sse_content.py         → _sse_generate_seo, _sse_generate_social_post, _sse_research_trends
api/upload.py              → upload_thread_image
api/memory_routes.py       → endpoints de memoria
api/utils.py               → _html_to_text, _md_headings_to_html, _extract_urls_from_text, etc.
```

---

### 10. LLM client duplicado en todos los módulos

Cada módulo crea su propio `ChatOpenAI(model=..., base_url=..., api_key=...)` con parámetros idénticos. Duplicación copy-paste que debería centralizarse en un factory.

**Archivos:** `copywriter.py:303`, `seo.py:79`, `image_prompt.py:32`, `image_generator.py:219`, `geekcat.py:227`

**Fix:**
```python
# api/llm_factory.py
from langchain_openai import ChatOpenAI
import os

def get_llm(model: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or os.getenv("LLM_MODEL", "openai/gpt-5-mini"),
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
```

---

### 11. Acceso a atributo privado `usage_tracker._calls`

`usage_tracker._calls` se accede desde fuera de `UsageTracker` en 4 lugares. Rompe encapsulamiento.

**Fix:** Exponer un método `has_entries()` o `is_active()` en `UsageTracker`.

**Archivos:** `api/routes.py:575, 607, 3258, 3285`

---

### 12. Race condition en `_thread_cache_update`

`_thread_cache_update` llama a `_load_thread_record()` (I/O de SQLite) dentro del lock `_threads_lock`. Si la operación de DB es lenta, otros threads quedan bloqueados esperando el lock.

**Fix:** Mover la llamada a DB fuera del lock, o usar un lock más granular.

**Archivo:** `api/routes.py:186-198`

---

### 13. `IMAGE_PROMPT_SYSTEM_PROMPT` duplicado

El mismo string está definido en `image_prompt.py:12-22` y `routes.py:929-939`. Cambios en uno no se propagan al otro.

**Fix:** Mover a un archivo `prompts.py` compartido y referenciar desde ambos.

**Archivos:** `graph/nodes/image_prompt.py:12`, `api/routes.py:929`

---

### 14. `_is_geekcat_related` siempre retorna `True`

Texto <5 chars retorna `True`. El fallback final también retorna `True`. El filtro de relevancia está efectivamente deshabilitado para cualquier mensaje que no contenga un keyword de off-topic explícito.

**Archivo:** `api/routes.py:1646-1680`

---

### 15. FTS table reconstruida en cada nueva conexión

`_get_thread_db_conn()` borra todos los rows FTS y re-inserta cada vez que se crea una nueva conexión. O(n) en cada cold start.

**Archivo:** `api/routes.py:126-134`

---

### 16. Token counting es un heuristic inexacto

`len(content) // 4 + 10` varía significativamente con texto en alemán (tokens reales ~2x más largos que el promedio de 4 chars/token). Esto puede causar over-compaction o under-compaction.

**Archivo:** `memory/compaction.py:161-166`

---

### 17. `_save_thread_record` sin error handling

Si el write de SQLite falla (disco lleno, corrupción), el cache en memoria y la DB se desincronizan silenciosamente. El caller nunca se entera del fallo.

**Archivo:** `api/routes.py:201-239`

---

### 18. Mock object frágil para `after_model`

`type("Response", (), {"content": raw_result})()` se usa para simular un response object. Si `after_model` accede a cualquier otro atributo, lanza `AttributeError`.

**Archivos:** `api/routes.py:1100, 2028, 2197`

---

### 19. `rerank_documents` tiene complejidad O(n²)

`documents.index(doc)` se llama dentro de un loop sobre `documents`, resultando en O(n²) para documentos grandes.

**Archivo:** `rag/pipeline.py:121-123`

---

### 20. `async_sessionmaker` creado en cada llamada

`get_session` crea un nuevo `async_sessionmaker` cada vez que se invoca. Esto anula el connection pooling. Debería crearse una vez y reusarse.

**Archivo:** `db/models.py:84-88`

---

### 21. `datetime.utcnow()` deprecated

`datetime.datetime.utcnow()` está deprecated desde Python 3.12 y retorna un datetime naive. Usar `datetime.datetime.now(datetime.timezone.utc)`.

**Archivo:** `db/models.py:20, 35, 36, 48, 61`

---

### 22. `approve_copy` y `reject_copy` son casi idénticos

Solo difieren en el rating (`"up"` vs `"down"`) y el label de feedback. Deberían consolidarse en una función parametrizada.

**Archivos:** `api/routes.py:2954-3020`, `api/routes.py:3023-3087`

---

## Low (nice to have)

### 23. Sin docstrings en funciones SSE públicas

`_sse_send_message`, `_sse_generate_image`, `_sse_generate_image_prompt`, `_sse_generate_seo`, `_sse_generate_social_post`, `_sse_research_trends` son funciones de 100+ líneas sin documentación.

---

### 24. Magic numbers dispersos

| Valor | Lugar | Debería ser |
|---|---|---|
| `chunk_size=32` | `routes.py:361` | `SEARCH_CHUNK_SIZE` |
| `text[:5000]` | `routes.py:448` | `MAX_FETCH_CHARS` |
| `content[:500]` | `routes.py:694` | `MAX_CONTENT_PREVIEW` |
| `max_messages=6` | `copywriter.py:63` | `MAX_COPYWRITER_MESSAGES` |
| `conversation[-15:]` | `compaction.py:114` | `COMPACT_WINDOW` |
| `messages[-20:]` | `geekcat.py:182` | `MIDDLEWARE_WINDOW` |

---

### 25. Duplicación de lógica FTS

`_to_fts_query` en `routes.py:155` y `SQLiteFTS5.search` en `sqlite_fts5.py:92` tienen lógica idéntica de sanitización de FTS. Debería extraerse a una función compartida.

---

### 26. Código muerto

| Código | Archivo:Linea | Razón |
|---|---|---|
| `_set_thread_db_path()` | `routes.py:83-89` | Definido pero nunca llamado |
| `import threading` | `routes.py:9` | Solo usado para locks, innecesario con async |

---

### 27. `embed_query` llama a `embed_documents`

`ChromaEmbeddingFunction.embed_query` delega en `self._wrapped.embed_documents(input)` en vez de `self._wrapped.embed_query(input)`. Puede producir embeddings diferentes según el modelo.

**Archivo:** `rag/embeddings.py:33-34`

---

### 28. `_current_node` con valores inconsistentes

Se setea en múltiples valores sin enum ni validación: `"copywriter"`, `"image_prompt_generator"`, `""`. No hay un source of truth.

**Archivos:** `api/routes.py:401, 516`, `middleware/geekcat.py:59, 110`

---

### 29. `_parse_json` traga excepciones silenciosamente

Si el regex matchea pero `json.loads` falla, retorna `None` sin logging. Las fallas de JSON parse se degradan silenciosamente a sin resultados.

**Archivo:** `rag/pipeline.py:31-40`

---

### 30. Import local de `_describe_image` dentro de función

`_describe_image` se importa dentro de `_format_latest_image_context` en runtime. Patrón inusual que dificulta testing y lectura.

**Archivo:** `api/routes.py:717`

---

## Resumen

| Severidad | Cantidad |
|---|---|
| **Critical** | 7 |
| **Medium** | 15 |
| **Low** | 8 |
| **Total** | **30** |

Los issues más urgentes son **#1** (key vacía), **#4** (SSRF), **#5** (sin auth), y **#6** (upload sin límite). Son vulnerabilidades reales de seguridad que deberían resolverse antes de cualquier deployment público.
