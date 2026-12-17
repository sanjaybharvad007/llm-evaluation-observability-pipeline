"""Logging and tracing setup.

* **Logs**: structlog to stderr (JSON when `EVALS_LOG_JSON=1`).
* **Traces**: an OpenTelemetry span per model call, with GenAI attributes.
  Exported over OTLP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set; a no-op otherwise.

Durable metrics (latency, tokens, cost per call) are rows in PostgreSQL, written
by `recorder.DbRecorder`, because eval results have to be queryable long after
the process that produced them has exited.
"""

from __future__ import annotations

import logging
import os
import sys

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

tracer = trace.get_tracer("llm_evals")
log = structlog.get_logger("llm_evals")

_configured = False


class _Stderr:
    """Writes to whatever `sys.stderr` is *now*, so a replaced or captured stream is never held stale."""

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()


def configure_logging(*, json_logs: bool = False) -> None:
    renderer = (
        structlog.processors.JSONRenderer() if json_logs else structlog.dev.ConsoleRenderer(colors=False)
    )
    level = logging.getLevelName(os.environ.get("EVALS_LOG_LEVEL", "WARNING").upper())
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(file=_Stderr()),  # type: ignore[arg-type]  # stdout belongs to reports
        wrapper_class=structlog.make_filtering_bound_logger(
            level if isinstance(level, int) else logging.WARNING
        ),
        cache_logger_on_first_use=False,
    )


configure_logging()  # sane default even when no entry point called setup_telemetry()


def setup_telemetry(
    *, log_json: bool = False, otel_console: bool = False, service: str = "llm-evals"
) -> None:
    """Idempotent process-wide setup. Safe to call from every entry point."""
    global _configured
    if _configured:
        return
    _configured = True
    configure_logging(json_logs=log_json)

    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not (endpoint or otel_console):
        return  # tracing stays a no-op
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        except ImportError:
            log.warning("otlp_exporter_missing", hint="pip install 'llm-evals[otlp]'")
    if otel_console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    trace.set_tracer_provider(provider)
