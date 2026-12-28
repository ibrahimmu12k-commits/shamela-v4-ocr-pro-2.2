# -*- coding: utf-8 -*-
"""Non-Destructive Search Memory Guard & Adaptive Chunked Generator for Shamela v4.

Protects Shamela's native Apache Lucene / AlKhalil search engine (`engine.Query.execute`)
from `java.lang.OutOfMemoryError` during wide morphological/affix-expanded searches
without altering `library.zip`, OCR engines, or any database schema/index.

CRITICAL DESIGN FACT (verified live against Shamela v4 / Lucene 10.6.1):
  `engine.Query.execute(self)` is a Python **GENERATOR** (`yield`).
  Errors such as `java.lang.OutOfMemoryError` are raised during iteration (`next(gen)`),
  NOT when `orig_execute(self)` is first called.
  Therefore `safe_execute_query` MUST be a generator wrapper that drives `next(gen)`
  inside `try/except`, catching OOM mid-stream, reclaiming Python/JVM memory, halving
  chunk size adaptively, and streaming deduplicated results live to the UI.
"""
from __future__ import print_function

import gc
import inspect
import sys
import threading
import traceback

# Calibrated for real installed Shamela libraries (e.g. 100-500+ books on disk)
DEFAULT_CHUNK_THRESHOLD = 60
DEFAULT_CHUNK_SIZE = 45
MIN_CHUNK_SIZE = 5
_GC_EVERY_CHUNKS = 2

_GUARD_LOCK = threading.RLock()
_THREAD_STATE = threading.local()
_installed = False
_heap_guard_installed = False
_orig_query_execute = None
_orig_heap_cap = None
_last_recovery_meta = None


def get_last_recovery_meta():
    """Return metadata dict for the most recent chunked/recovered search, or None."""
    return dict(_last_recovery_meta) if isinstance(_last_recovery_meta, dict) else None


def clear_last_recovery_meta():
    global _last_recovery_meta
    _last_recovery_meta = None


def is_memory_error(error, query=None, engine_mod=None):
    """Return True if `error` represents a Python or JVM memory exhaustion error."""
    if error is None:
        return False
    if isinstance(error, MemoryError):
        return True

    err_cls = type(error)
    cls_name = "{}.{}".format(getattr(err_cls, "__module__", ""), getattr(err_cls, "__name__", ""))
    if "OutOfMemoryError" in cls_name or "OutOfMemoryError" in str(error):
        return True

    if engine_mod is None:
        engine_mod = sys.modules.get("engine")
    if engine_mod is not None and hasattr(engine_mod, "searchFailureDetails"):
        try:
            details = engine_mod.searchFailureDetails(query, error)
            if isinstance(details, dict) and details.get("kind") == "memory":
                return True
        except Exception:
            pass

    return False


def reclaim_memory(clear_caches=True):
    """Safely reclaim Python & JVM memory without touching any database or index files."""
    if clear_caches:
        for mod_name, attr_name in (
            ("pagetextcache", "page_text_cache"),
            ("cache", "BookCache"),
            ("cache", "AuthorCache"),
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None:
                obj = getattr(mod, attr_name, None)
                if obj is not None and hasattr(obj, "clear"):
                    try:
                        obj.clear()
                    except Exception:
                        pass

    try:
        gc.collect()
    except Exception:
        pass

    if not clear_caches:
        return  # Do not force a JVM-wide collection every two ordinary chunks.
    jpype_mod = sys.modules.get("jpype")
    if jpype_mod is not None:
        try:
            if hasattr(jpype_mod, "isJVMStarted") and jpype_mod.isJVMStarted():
                java_lang = jpype_mod.JClass("java.lang.System")
                java_lang.gc()
        except Exception:
            pass


def _get_query_type_pages(engine_mod):
    if engine_mod is None:
        return None
    qtype = getattr(engine_mod, "QueryType", None)
    if qtype is None:
        return None
    return getattr(qtype, "PAGES", None)


def _extract_scope_books(query):
    """Safely obtain the list of book IDs in the query's effective scope."""
    scope_list = getattr(query, "scope_list", None)
    if not scope_list and hasattr(query, "buildScope"):
        try:
            query.buildScope()
        except Exception:
            return None
        scope_list = getattr(query, "scope_list", None)

    if isinstance(scope_list, (list, tuple)) and len(scope_list) > 0:
        return list(scope_list)
    return None


def _is_heavy_broad_query(query, engine_mod, chunk_threshold=DEFAULT_CHUNK_THRESHOLD):
    """Return True when a query is broad and expansion-heavy enough to risk JVM OOM."""
    pages_type = _get_query_type_pages(engine_mod)
    q_type = getattr(query, "type", None)
    if pages_type is not None and q_type is not None and q_type != pages_type:
        return False

    # Never alter ranked/BM25 or MLT similarity queries (global corpus ranking semantics)
    if getattr(query, "mlt_search", False):
        return False
    is_ranked_fn = getattr(query, "isRankedSearch", None)
    if callable(is_ranked_fn):
        try:
            if is_ranked_fn():
                return False
        except Exception:
            pass

    scope_size = int(getattr(query, "scope_size", 0) or 0)
    if scope_size <= 0:
        scope_list = getattr(query, "scope_list", None)
        if isinstance(scope_list, (list, tuple)) and len(scope_list) > 0:
            scope_size = len(scope_list)
        elif getattr(query, "scope_json", None) or hasattr(query, "buildScope"):
            # Resolve scope_size lazily if buildScope hasn't run yet!
            books = _extract_scope_books(query)
            scope_size = len(books) if books else 0

    if scope_size < int(chunk_threshold):
        return False

    stemmed = bool(getattr(query, "stemmed", False))
    affixes_enabled = not bool(getattr(query, "no_affixes", True))
    total_search = bool(getattr(query, "total_search", False))
    return stemmed or affixes_enabled or total_search


def _snapshot_query_state(query):
    return {
        "scope_list": list(query.scope_list) if isinstance(getattr(query, "scope_list", None), (list, tuple)) else getattr(query, "scope_list", None),
        "scope_json": getattr(query, "scope_json", None),
        "scope_size": getattr(query, "scope_size", 0),
        "_allowed_keys": getattr(query, "_allowed_keys", None),
        "_allowed_books": set(query._allowed_books) if isinstance(getattr(query, "_allowed_books", None), (set, list, tuple)) else getattr(query, "_allowed_books", None),
        "no_affixes": getattr(query, "no_affixes", True),
        "results": getattr(query, "results", None),
        "_adjusted": getattr(query, "_adjusted", False),
        "_query": getattr(query, "_query", None),
        "_final_query": getattr(query, "_final_query", None),
        "_snippet_query": getattr(query, "_snippet_query", None),
    }


def _restore_query_state(query, snap, keep_results=False):
    for key, val in snap.items():
        if keep_results and key == "results":
            continue
        if hasattr(query, key):
            try:
                setattr(query, key, val)
            except Exception:
                pass


def _reset_query_compiled_cache(query):
    """Reset transient compiled query fields so a retry/chunk compiles cleanly."""
    for attr, val in (
        ("_adjusted", False),
        ("_query", None),
        ("_final_query", None),
        ("_snippet_query", None),
    ):
        if hasattr(query, attr):
            try:
                setattr(query, attr, val)
            except Exception:
                pass


def _apply_chunk_scope(query, chunk_books):
    query.scope_list = list(chunk_books)
    query.scope_json = None
    query.scope_size = len(chunk_books)
    if hasattr(query, "_allowed_books"):
        query._allowed_books = set(chunk_books)
    if hasattr(query, "_allowed_keys"):
        query._allowed_keys = None


def _item_key(item):
    if isinstance(item, list):
        item = tuple(item)
    try:
        hash(item)
        return item
    except TypeError:
        return None


def _iter_chunk_results(query, orig_execute):
    """Invoke `orig_execute(query)` and return a list of yielded items (handles generator OR list)."""
    raw = orig_execute(query)
    if inspect.isgenerator(raw):
        items = []
        while True:
            try:
                item = next(raw)
                items.append(item)
            except StopIteration:
                break
        return items
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    try:
        return list(raw)
    except TypeError:
        return [raw]


def _execute_chunked_generator(
    query,
    orig_execute,
    books,
    engine_mod=None,
    chunk_size=DEFAULT_CHUNK_SIZE,
    min_chunk_size=MIN_CHUNK_SIZE,
    allow_affix_fallback=True,
    reason="proactive_chunking",
    seen_yielded=None,
):
    """Generator executing `orig_execute(query)` over `books` in bounded chunks with OOM recovery."""
    global _last_recovery_meta
    snap = _snapshot_query_state(query)
    total_books = len(books)
    if total_books == 0:
        for item in _iter_chunk_results(query, orig_execute):
            yield item
        return

    cur_chunk_size = max(1, min(int(chunk_size), total_books))
    min_sz = max(1, int(min_chunk_size))
    accumulated_results = []
    if seen_yielded is None:
        seen_yielded = set()
    oom_retries = 0
    affix_fallback_used = False
    chunks_completed = 0
    idx = 0

    try:
        while idx < total_books:
            end = min(total_books, idx + cur_chunk_size)
            chunk = books[idx:end]
            _reset_query_compiled_cache(query)
            _apply_chunk_scope(query, chunk)
            query.results = []

            if hasattr(query, "reportProgress"):
                try:
                    query.reportProgress(idx, total_books, chunk[0])
                except Exception:
                    pass

            try:
                chunk_items = _iter_chunk_results(query, orig_execute)
                # Stream newly discovered items live (deduplicated)
                for item in chunk_items:
                    k = _item_key(item)
                    if k is None:
                        yield item
                    elif k not in seen_yielded:
                        seen_yielded.add(k)
                        yield item

                # Track query.results if engine populated it
                q_res = getattr(query, "results", None)
                if isinstance(q_res, list) and q_res:
                    accumulated_results.extend(q_res)
                elif chunk_items:
                    accumulated_results.extend(chunk_items)

                del chunk_items, q_res
                idx = end
                chunks_completed += 1
                if chunks_completed % _GC_EVERY_CHUNKS == 0:
                    reclaim_memory(clear_caches=False)
            except Exception as err:
                if not is_memory_error(err, query=query, engine_mod=engine_mod):
                    raise

                oom_retries += 1
                reclaim_memory(clear_caches=True)

                if len(chunk) > min_sz:
                    cur_chunk_size = max(min_sz, len(chunk) // 2)
                    continue

                if allow_affix_fallback and not bool(getattr(query, "no_affixes", True)):
                    query.no_affixes = True
                    affix_fallback_used = True
                    continue

                raise

        if hasattr(query, "reportProgress"):
            try:
                query.reportProgress(total_books, total_books, books[-1])
            except Exception:
                pass

        query.results = accumulated_results
        _last_recovery_meta = {
            "reason": reason,
            "total_books": total_books,
            "chunks_completed": chunks_completed,
            "final_chunk_size": cur_chunk_size,
            "oom_retries": oom_retries,
            "affix_fallback_used": affix_fallback_used,
            "result_count": len(accumulated_results),
        }
    finally:
        _restore_query_state(query, snap, keep_results=True)


def safe_execute_query_gen(
    query,
    orig_execute,
    engine_mod=None,
    chunk_threshold=DEFAULT_CHUNK_THRESHOLD,
    chunk_size=DEFAULT_CHUNK_SIZE,
    min_chunk_size=MIN_CHUNK_SIZE,
):
    """Generator wrapper around `engine.Query.execute(self)`.

    Yields results directly just like Shamela's native `Query.execute()`, while catching
    `java.lang.OutOfMemoryError` / `MemoryError` **inside** the iteration loop.
    """
    if getattr(_THREAD_STATE, "in_guard", False):
        raw = orig_execute(query)
        if inspect.isgenerator(raw):
            for item in raw:
                yield item
        elif isinstance(raw, list):
            for item in raw:
                yield item
        return

    _THREAD_STATE.in_guard = True
    try:
        # 1. Proactive chunking for wide morphological/affix-expanded PAGES searches
        if _is_heavy_broad_query(query, engine_mod, chunk_threshold=chunk_threshold):
            books = _extract_scope_books(query)
            if books and len(books) >= int(chunk_threshold):
                for item in _execute_chunked_generator(
                    query,
                    orig_execute,
                    books,
                    engine_mod=engine_mod,
                    chunk_size=chunk_size,
                    min_chunk_size=min_chunk_size,
                    reason="proactive_chunking",
                ):
                    yield item
                return

        # 2. Fast path: stream directly from native generator, catching OOM mid-stream!
        yielded_keys = set()
        raw = None
        try:
            raw = orig_execute(query)
            if inspect.isgenerator(raw):
                while True:
                    try:
                        item = next(raw)
                    except StopIteration:
                        break
                    k = _item_key(item)
                    if k is not None:
                        yielded_keys.add(k)
                    yield item
            elif isinstance(raw, list):
                for item in raw:
                    k = _item_key(item)
                    if k is not None:
                        yielded_keys.add(k)
                    yield item
            return
        except Exception as err:
            if not is_memory_error(err, query=query, engine_mod=engine_mod):
                raise

            # 3. Reactive OOM recovery mid-stream: reclaim memory and retry in smaller chunks
            reclaim_memory(clear_caches=True)
            books = _extract_scope_books(query)
            if books and len(books) > 1:
                adaptive_size = max(int(min_chunk_size), min(int(chunk_size), max(1, len(books) // 2)))
                for item in _execute_chunked_generator(
                    query,
                    orig_execute,
                    books,
                    engine_mod=engine_mod,
                    chunk_size=adaptive_size,
                    min_chunk_size=min_chunk_size,
                    reason="oom_recovery",
                    seen_yielded=yielded_keys,
                ):
                    yield item
                return
            raise
    finally:
        _THREAD_STATE.in_guard = False


def compute_safe_heap_cap_gb(physical_bytes, default_cap_gb=4):
    """Compute a balanced JVM heap cap in GB that leaves ample RAM for Windows OS."""
    if not physical_bytes or physical_bytes <= 0:
        return int(default_cap_gb)
    total_gb = float(physical_bytes) / float(1024 ** 3)
    if total_gb <= 6.0:
        return 2
    if total_gb <= 10.0:
        return 3
    if total_gb <= 18.0:
        return 4
    if total_gb <= 34.0:
        return 6
    return 8


def install_jvm_heap_guard(jvmcache_mod=None):
    """Optionally tune `jvmcache._heap_cap()` to prevent OS thrashing on low/mid RAM."""
    global _heap_guard_installed, _orig_heap_cap
    with _GUARD_LOCK:
        if _heap_guard_installed:
            return True
        if jvmcache_mod is None:
            try:
                import jvmcache as jvmcache_mod
            except Exception:
                return False
        orig_fn = getattr(jvmcache_mod, "_heap_cap", None)
        phys_fn = getattr(jvmcache_mod, "_physical_memory", None)
        if not callable(orig_fn) or not callable(phys_fn):
            return False

        _orig_heap_cap = orig_fn

        def guarded_heap_cap():
            try:
                phys = phys_fn()
                cap_gb = compute_safe_heap_cap_gb(phys)
                return "-Xmx{}g".format(cap_gb)
            except Exception:
                return orig_fn()

        jvmcache_mod._heap_cap = guarded_heap_cap
        _heap_guard_installed = True
        return True


def install_search_guard(
    engine_mod=None,
    chunk_threshold=DEFAULT_CHUNK_THRESHOLD,
    chunk_size=DEFAULT_CHUNK_SIZE,
    min_chunk_size=MIN_CHUNK_SIZE,
    enable_heap_guard=True,
):
    """Idempotently install the non-destructive search memory guard onto `engine.Query`."""
    global _installed, _orig_query_execute
    with _GUARD_LOCK:
        if _installed:
            return True
        try:
            if engine_mod is None:
                import engine as engine_mod

            query_cls = getattr(engine_mod, "Query", None)
            if query_cls is None or not hasattr(query_cls, "execute"):
                return False

            if getattr(query_cls, "_shamela_search_guard_patched", False):
                _installed = True
                return True

            orig_execute = query_cls.execute
            _orig_query_execute = orig_execute

            def guarded_execute(self, *args, **kwargs):
                def _call_orig(q):
                    return orig_execute(q, *args, **kwargs)

                return safe_execute_query_gen(
                    self,
                    _call_orig,
                    engine_mod=engine_mod,
                    chunk_threshold=chunk_threshold,
                    chunk_size=chunk_size,
                    min_chunk_size=min_chunk_size,
                )

            query_cls.execute = guarded_execute
            query_cls._shamela_search_guard_patched = True

            if enable_heap_guard:
                install_jvm_heap_guard()

            _installed = True
            return True
        except Exception:
            traceback.print_exc()
            return False


def uninstall_search_guard(engine_mod=None):
    """Restore original `engine.Query.execute` cleanly (used by tests/diagnostics)."""
    global _installed, _orig_query_execute
    with _GUARD_LOCK:
        if not _installed:
            return
        if engine_mod is None:
            engine_mod = sys.modules.get("engine")
        if engine_mod is not None and _orig_query_execute is not None:
            query_cls = getattr(engine_mod, "Query", None)
            if query_cls is not None:
                query_cls.execute = _orig_query_execute
                if hasattr(query_cls, "_shamela_search_guard_patched"):
                    delattr(query_cls, "_shamela_search_guard_patched")
        _installed = False
        _orig_query_execute = None
