"""Structured JSON logging with request-ID propagation, daily log rotation,
and LangSmith trace-ID correlation.

Usage in main.py:
    from backend.logging_setup import setup_logging, get_request_id
    setup_logging()
"""

import json
import logging
import logging.handlers
import os
import socket
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# ── Request context (propagated across async boundaries via contextvars) ──

_request_id: ContextVar[str] = ContextVar("request_id", default="")
_langsmith_run_id: ContextVar[str] = ContextVar("langsmith_run_id", default="")
_client_ip: ContextVar[str] = ContextVar("client_ip", default="")


def get_request_id() -> str:
    return _request_id.get()


def set_request_id(value: str) -> None:
    _request_id.set(value)


def get_langsmith_run_id() -> str:
    return _langsmith_run_id.get()


def set_langsmith_run_id(value: str) -> None:
    _langsmith_run_id.set(value)


def get_client_ip() -> str:
    return _client_ip.get()


def set_client_ip(value: str) -> None:
    _client_ip.set(value)


# ── Logging Filter: inject context into every log record ──


class RequestContextFilter(logging.Filter):
    """Adds request_id, langsmith_run_id, client_ip, and hostname to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get() or ""
        record.langsmith_run_id = _langsmith_run_id.get() or ""
        record.client_ip = _client_ip.get() or ""
        record.hostname = getattr(record, "hostname", socket.gethostname())
        return True


# ── JSON Formatter ──

_RESERVED_ATTRS = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename",
    "funcName", "levelname", "levelno", "lineno", "module", "msecs",
    "message", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "thread", "threadName",
    "request_id", "langsmith_run_id", "client_ip", "hostname",
}


class JSONFormatter(logging.Formatter):
    """Outputs structured JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "request_id": getattr(record, "request_id", ""),
            "langsmith_run_id": getattr(record, "langsmith_run_id", ""),
            "client_ip": getattr(record, "client_ip", ""),
            "hostname": getattr(record, "hostname", socket.gethostname()),
            "message": record.getMessage(),
        }

        if record.exc_info and record.exc_info[0]:
            data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
            }

        # Include any extra attributes set on the record
        for key, value in record.__dict__.items():
            if key not in _RESERVED_ATTRS and not key.startswith("_"):
                try:
                    json.dumps({key: value})
                    data[key] = value
                except (TypeError, ValueError):
                    data[key] = str(value)

        return json.dumps(data, default=str, ensure_ascii=False)


# ── Log directory ──

_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


def _ensure_log_dir() -> Path:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    return _LOG_DIR


# ── Public setup ──


def setup_logging(
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
    json_console: bool = False,
    max_bytes: int = 50 * 1024 * 1024,
    backup_count: int = 30,
) -> None:
    """Configure the root logger with structured JSON output.

    Args:
        log_dir: Directory for log files (default: <project_root>/logs/).
        level: Logging level (default: INFO).
        json_console: Also output JSON to stderr (default: False means text to stderr).
        max_bytes: Max size per log file before rotation (default: 50 MB).
        backup_count: Number of rotated logs to keep (default: 30).
    """
    log_dir_path = Path(log_dir) if log_dir else _ensure_log_dir()
    log_dir_path.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()

    # Prevent adding duplicate handlers on reload
    if any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
        return

    # Add context filter to each handler (must be on handlers, not root logger,
    # because child loggers like "geekcat.*" don't invoke root logger's filters).
    context_filter = RequestContextFilter()

    # Daily-rotating file handler (JSON)
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = log_dir_path / f"geekcat-{today}.log"
    file_handler = logging.handlers.RotatingFileHandler(
        str(log_file),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(JSONFormatter())
    file_handler.addFilter(context_filter)
    root.addHandler(file_handler)

    # Separate error file (JSON, ERROR+ only)
    error_log_file = log_dir_path / f"geekcat-error-{today}.log"
    error_handler = logging.handlers.RotatingFileHandler(
        str(error_log_file),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(JSONFormatter())
    error_handler.addFilter(context_filter)
    root.addHandler(error_handler)

    # Console handler (text for readability, or JSON if requested)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    if json_console:
        console_handler.setFormatter(JSONFormatter())
    else:
        console_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s  [req=%(request_id)s]",
            )
        )
    console_handler.addFilter(context_filter)
    root.addHandler(console_handler)

    root.setLevel(level)

    logging.getLogger("geekcat").info(
        "Logging initialised — file=%s level=%s",
        log_file,
        logging.getLevelName(level),
    )


# ── FastAPI middleware for request-ID propagation ──


class RequestIDMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware that:
    - Assigns a unique request_id to every request
    - Logs incoming request and outgoing response
    - Strips request_id from the response header
    """

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        request_id = str(uuid.uuid4())
        request_id_token = _request_id.set(request_id)

        client_ip = request.client.host if request.client else ""
        ip_token = _client_ip.set(client_ip)

        logger = logging.getLogger("geekcat.api")
        logger.info(
            "→ %s %s",
            request.method,
            request.url.path,
            extra={"http_method": request.method, "path": request.url.path, "query": str(request.url.query)},
        )

        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("✗ %s %s failed: %s", request.method, request.url.path, exc)
            raise
        finally:
            _request_id.reset(request_id_token)
            _client_ip.reset(ip_token)

        response.headers["X-Request-ID"] = request_id
        logger.info(
            "← %s %s — %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={"http_method": request.method, "path": request.url.path, "status_code": response.status_code},
        )

        return response


# ── LangChain callback handler: captures LangSmith run ID ──


class LangSmithTraceCaptureHandler(BaseCallbackHandler):
    """Captures the LangSmith run ID from the root chain/LLM call.

    Attach this as a callbacks handler to your graph or LLM invocation to
    correlate local logs with LangSmith traces.

    Usage:
        handler = LangSmithTraceCaptureHandler()
        await graph.ainvoke(inputs, {"callbacks": [handler]})
        trace_id = handler.run_id  # or use get_langsmith_run_id()
    """

    raise_error: bool = False

    def __init__(self) -> None:
        super().__init__()
        self._captured: str = ""

    @property
    def run_id(self) -> str:
        return self._captured

    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs: Any) -> None:
        if not self._captured:
            run_id = kwargs.get("run_id")
            if run_id:
                self._captured = str(run_id)
                set_langsmith_run_id(self._captured)

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs: Any) -> None:
        if not self._captured:
            run_id = kwargs.get("run_id")
            if run_id:
                self._captured = str(run_id)
                set_langsmith_run_id(self._captured)
