"""Privacy-bounded, optional HTTP request and background job telemetry for the Python service."""

import asyncio
import logging
import os
import random
import threading
import time

from aiohttp import web
from opentelemetry import context, trace
from opentelemetry.logs import SeverityNumber
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import (
    Decision,
    ParentBased,
    Sampler,
    SamplingResult,
    TraceIdRatioBased,
)
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
    Compression,
    OTLPSpanExporter,
)
from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

from ramjet.telemetry_transport import PrivateOTLPConfig, PrivateOTLPSession

_SCOPE = "ramjet.telemetry"
_SAMPLE_RATE = 0.05
_METHODS = frozenset(
    ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "CONNECT", "TRACE")
)
_DURATION = "http.server.request.duration"
_JOB_DURATION = "ramjet.background.job.duration"
_JOB_ATTRS = {"job.name", "job.outcome"}
_JOB_OUTCOMES = frozenset(("success", "failure", "cancelled"))
_ATTRS = {
    "http.request.method",
    "http.route",
    "http.response.status_code",
    "error.type",
}
_PROPAGATOR = TraceContextTextMapPropagator()
_LOG = logging.getLogger(_SCOPE)
_NOOP_METER = NoOpMeterProvider()


class IndependentRemoteSampler(Sampler):
    """Remote callers choose trace IDs and flags, not our local sampling decision."""

    def should_sample(
        self,
        parent_context,
        trace_id,
        name,
        kind=None,
        attributes=None,
        links=None,
        trace_state=None,
    ):
        decision = (
            Decision.RECORD_AND_SAMPLE
            if random.random() < _SAMPLE_RATE
            else Decision.DROP
        )
        return SamplingResult(decision, attributes)

    def get_description(self):
        return "IndependentRemoteSampler(0.05)"


def _exporter(exporter_cls, config, path, **options):
    session = PrivateOTLPSession(config, path)
    return exporter_cls(
        endpoint=session.endpoint,
        headers={"Authorization": "Bearer " + config.token},
        certificate_file=config.ca_file if not config.private_http else None,
        timeout=5,
        compression=Compression.NoCompression,
        session=session,
        meter_provider=_NOOP_METER,
        max_request_size=1024 * 1024,
        **options,
    )


class OperationalEventBudget:
    """Bound even sampled or failing requests to a small number of log events."""

    def __init__(self, maximum=60):
        self.maximum = maximum
        self.window = -1
        self.used = 0
        self.lock = threading.Lock()

    def admit(self):
        window = int(time.monotonic() // 60)
        with self.lock:
            if window != self.window:
                self.window = window
                self.used = 0
            if self.used >= self.maximum:
                return False
            self.used += 1
            return True


class RequestTelemetry:
    """Own private providers and use only bounded operational metadata."""

    def __init__(self, tracer_provider, meter_provider, logger_provider):
        self.traces = tracer_provider
        self.metrics = meter_provider
        self.logs = logger_provider
        self.tracer = tracer_provider.get_tracer(_SCOPE)
        self.duration = meter_provider.get_meter(_SCOPE).create_histogram(
            _DURATION, unit="s"
        )
        self.job_duration = meter_provider.get_meter(_SCOPE).create_histogram(
            _JOB_DURATION, unit="s"
        )
        self.logger = logger_provider.get_logger(_SCOPE)
        self.event_budget = OperationalEventBudget()
        self._record_failure_logged = False
        self._close_lock = threading.Lock()
        self._close_result = None

    @web.middleware
    async def middleware(self, request, handler):
        method = request.method if request.method in _METHODS else "_OTHER"
        resource = getattr(request.match_info.route, "resource", None)
        route = getattr(resource, "canonical", None)
        if (
            not isinstance(route, str)
            or not route.startswith("/")
            or len(route) > 256
            or any(ord(c) < 32 or ord(c) == 127 for c in route)
        ):
            route = None
        # The existing container health probe already monitors this fixed endpoint.
        # Do not turn regular liveness checks into application telemetry traffic.
        if route == "/health" and method in ("GET", "HEAD"):
            return await handler(request)
        attributes = {"http.request.method": method}
        if route:
            attributes["http.route"] = route
        parent = context.get_current()
        parents = request.headers.getall("traceparent", [])
        if len(parents) == 1:
            parent = _PROPAGATOR.extract({"traceparent": parents[0]}, context=parent)
        status = None
        cancelled = False
        start = time.monotonic()
        name = method + (" " + route if route else " unmatched")
        with self.tracer.start_as_current_span(
            name,
            context=parent,
            kind=trace.SpanKind.SERVER,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                response = await handler(request)
                status = response.status
                return response
            except web.HTTPException as exc:
                status = exc.status
                raise
            except asyncio.CancelledError:
                cancelled = True
                raise
            except Exception:
                status = 500
                raise
            finally:
                elapsed = max(0.0, time.monotonic() - start)
                if cancelled:
                    attributes["error.type"] = "cancelled"
                elif isinstance(status, int) and 100 <= status <= 599:
                    attributes["http.response.status_code"] = status
                failure = status is not None and status >= 500
                try:
                    span.set_attributes(attributes)
                    if failure:
                        span.set_status(trace.Status(trace.StatusCode.ERROR))
                    self.duration.record(elapsed, attributes)
                    if (
                        failure or span.get_span_context().trace_flags.sampled
                    ) and self.event_budget.admit():
                        self.logger.emit(
                            timestamp=time.time_ns(),
                            context=context.get_current(),
                            severity_number=(
                                SeverityNumber.ERROR if failure else SeverityNumber.INFO
                            ),
                            body="http.request.completed",
                            event_name="http.request.completed",
                            attributes={**attributes, "http.request.duration": elapsed},
                        )
                except Exception:
                    # Instrumentation must not replace an application response or exception.
                    if not self._record_failure_logged:
                        self._record_failure_logged = True
                        _LOG.warning("application telemetry record failed")

    def start_upload_job(self):
        """Capture only trace context and timing at submission, never job arguments."""
        parent = trace.set_span_in_context(trace.get_current_span(), context.Context())
        started = time.monotonic()
        started_ns = time.time_ns()
        lock = threading.Lock()
        completed = False

        def finish(outcome):
            nonlocal completed
            with lock:
                if completed or outcome not in _JOB_OUTCOMES:
                    return
                completed = True
            attrs = {"job.name": "gptchat.upload", "job.outcome": outcome}
            elapsed = max(0.0, time.monotonic() - started)
            try:
                self.job_duration.record(elapsed, attrs)
                with self.tracer.start_as_current_span(
                    "gptchat.upload",
                    context=parent,
                    kind=trace.SpanKind.INTERNAL,
                    attributes=attrs,
                    start_time=started_ns,
                    record_exception=False,
                    set_status_on_exception=False,
                ) as span:
                    failed = outcome == "failure"
                    if failed:
                        span.set_status(trace.Status(trace.StatusCode.ERROR))
                    if (
                        failed or span.get_span_context().trace_flags.sampled
                    ) and self.event_budget.admit():
                        self.logger.emit(
                            timestamp=time.time_ns(),
                            context=context.get_current(),
                            severity_number=(
                                SeverityNumber.ERROR if failed else SeverityNumber.INFO
                            ),
                            body="background.job.completed",
                            event_name="background.job.completed",
                            attributes={**attrs, "job.duration": elapsed},
                        )
            except Exception:
                if not self._record_failure_logged:
                    self._record_failure_logged = True
                    _LOG.warning("application telemetry record failed")

        return finish

    def close(self, timeout=8.0):
        """Drain the independent providers concurrently within the existing exit boundary."""
        with self._close_lock:
            if self._close_result is None:
                self._close_result = _bounded_shutdown(
                    (
                        self.traces.shutdown,
                        lambda: self.metrics.shutdown(timeout_millis=5000),
                        lambda: self.logs.shutdown(timeout_millis=5000),
                    ),
                    timeout,
                )
            return self._close_result


TELEMETRY_KEY = web.AppKey("ramjet.telemetry", RequestTelemetry)


def begin_upload_completion(request):
    """Optional per-app callback; telemetry cannot interfere with upload admission."""
    try:
        app = getattr(request, "app", None)
        runtime = app.get(TELEMETRY_KEY) if app is not None else None
        return runtime.start_upload_job() if runtime is not None else None
    except Exception:
        _LOG.warning("application telemetry job setup failed")
        return None


def _bounded_shutdown(callbacks, timeout=8.0):
    failed = threading.Event()

    def close_provider(fn):
        try:
            fn()
        except Exception:
            failed.set()

    threads = [
        threading.Thread(target=close_provider, args=(fn,), daemon=True)
        for fn in callbacks
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0, deadline - time.monotonic()))
    return not failed.is_set() and not any(thread.is_alive() for thread in threads)


def configure_telemetry(values=None):
    """Initialize opt-in telemetry without replacing global providers or logging handlers."""
    config = PrivateOTLPConfig.from_environment(
        os.environ if values is None else values
    )
    if config is None:
        return None
    resource = Resource(
        {
            "service.name": "ramjet",
            "service.namespace": "laisky",
            "host.name": config.host,
            "deployment.environment.name": config.environment,
        }
    )
    remote = IndependentRemoteSampler()
    cleanup = []
    try:
        tracer_provider = TracerProvider(
            resource=resource,
            shutdown_on_exit=False,
            sampler=ParentBased(
                TraceIdRatioBased(_SAMPLE_RATE),
                remote_parent_sampled=remote,
                remote_parent_not_sampled=remote,
            ),
            span_limits=SpanLimits(
                max_span_attributes=8,
                max_events=0,
                max_links=0,
                max_span_attribute_length=256,
            ),
            meter_provider=_NOOP_METER,
        )
        cleanup.append(tracer_provider.shutdown)
        tracer_provider.add_span_processor(
            BatchSpanProcessor(
                _exporter(OTLPSpanExporter, config, "/v1/traces"),
                max_queue_size=512,
                max_export_batch_size=128,
                schedule_delay_millis=1000,
                export_timeout_millis=5000,
                meter_provider=_NOOP_METER,
            )
        )
        metric_reader = PeriodicExportingMetricReader(
            _exporter(
                OTLPMetricExporter,
                config,
                "/v1/metrics",
                preferred_temporality={Histogram: AggregationTemporality.CUMULATIVE},
            ),
            export_interval_millis=15000,
            export_timeout_millis=5000,
        )
        view = View(
            instrument_name=_DURATION,
            attribute_keys=_ATTRS,
            aggregation_cardinality_limit=512,
            aggregation=ExplicitBucketHistogramAggregation(
                boundaries=[
                    0.005,
                    0.01,
                    0.025,
                    0.05,
                    0.1,
                    0.25,
                    0.5,
                    1,
                    2.5,
                    5,
                    10,
                    30,
                    60,
                ]
            ),
        )
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[metric_reader],
            views=[
                view,
                View(
                    instrument_name=_JOB_DURATION,
                    attribute_keys=_JOB_ATTRS,
                    aggregation_cardinality_limit=16,
                    aggregation=ExplicitBucketHistogramAggregation(
                        boundaries=[
                            0.1,
                            0.25,
                            0.5,
                            1,
                            2.5,
                            5,
                            10,
                            30,
                            60,
                            120,
                            300,
                            900,
                        ]
                    ),
                ),
            ],
            shutdown_on_exit=False,
        )
        cleanup.append(lambda: meter_provider.shutdown(timeout_millis=5000))
        logger_provider = LoggerProvider(
            resource=resource, shutdown_on_exit=False, meter_provider=_NOOP_METER
        )
        cleanup.append(lambda: logger_provider.shutdown(timeout_millis=5000))
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(
                _exporter(OTLPLogExporter, config, "/v1/logs"),
                max_queue_size=512,
                max_export_batch_size=128,
                schedule_delay_millis=1000,
                export_timeout_millis=5000,
                meter_provider=_NOOP_METER,
            )
        )
        return RequestTelemetry(tracer_provider, meter_provider, logger_provider)
    except Exception:
        _bounded_shutdown(cleanup)
        raise ValueError("cannot initialize application telemetry") from None
