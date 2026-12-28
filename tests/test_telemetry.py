"""Synthetic OTLP request behavior; never read deployment settings or real credentials."""

import asyncio
import datetime
import importlib.util
import ipaddress
import pathlib
import ssl
import tempfile
import os
import socket
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
import requests

from ramjet.telemetry import (
    OperationalEventBudget,
    RequestTelemetry,
    _bounded_shutdown,
    configure_telemetry,
)
from ramjet.telemetry_transport import (
    PrivateOTLPConfig,
    PrivateOTLPSession,
    private_ipv4,
)

VALUES = {
    "APP_TELEMETRY_OTLP_ENABLED": "true",
    "APP_LOG_OTLP_ENDPOINT": "http://observability-edge:4319",
    "APP_LOG_OTLP_ALLOW_PRIVATE_HTTP": "true",
    "APP_LOG_OTLP_TOKEN": "synthetic-only-telemetry-token",
    "APP_LOG_OTLP_HOST": "test-home",
    "APP_LOG_OTLP_ENV": "test",
}
TRACE = "00-11111111111111111111111111111111-2222222222222222-01"


class ConfigAndTransportTests(unittest.TestCase):
    def test_disabled_does_not_access_secret_or_endpoint(self):
        class Disabled(dict):
            def get(self, key, default=None):
                if key != "APP_TELEMETRY_OTLP_ENABLED":
                    raise AssertionError(
                        "disabled telemetry must not inspect configuration"
                    )
                return "false"

        self.assertIsNone(configure_telemetry(Disabled()))
        self.assertIsNone(configure_telemetry({}))

    def test_reject_invalid_explicit_configuration(self):
        for change in [
            {"APP_TELEMETRY_OTLP_ENABLED": "yes"},
            {"APP_LOG_OTLP_ENDPOINT": "http://not-the-alias:4319"},
            {"APP_LOG_OTLP_ENDPOINT": "http://observability-edge:4319?private=x"},
            {"APP_LOG_OTLP_ENDPOINT": "http://observability-edge:4319/other"},
            {"APP_LOG_OTLP_ENDPOINT": "http://user:secret@observability-edge:4319"},
            {"APP_LOG_OTLP_ALLOW_PRIVATE_HTTP": "false"},
            {"APP_LOG_OTLP_TOKEN": "short"},
            {"APP_LOG_OTLP_TOKEN_FILE": "/not-read/synthetic-token-file"},
            {"APP_LOG_OTLP_HOST": "arbitrary request value"},
        ]:
            with self.subTest(keys=list(change)):
                with self.assertRaises(ValueError):
                    PrivateOTLPConfig.from_environment({**VALUES, **change})
        self.assertNotIn(
            VALUES["APP_LOG_OTLP_TOKEN"],
            repr(PrivateOTLPConfig.from_environment(VALUES)),
        )

    def test_token_file_is_bounded_and_exclusive(self):
        with tempfile.TemporaryDirectory() as folder:
            token = pathlib.Path(folder) / "token"
            token.write_bytes(b"synthetic-only-telemetry-token\n")
            values = {
                **VALUES,
                "APP_LOG_OTLP_TOKEN": "",
                "APP_LOG_OTLP_TOKEN_FILE": str(token),
            }
            config = PrivateOTLPConfig.from_environment(values)
            self.assertEqual(config.token, VALUES["APP_LOG_OTLP_TOKEN"])
            token.write_bytes(b"x" * 4097)
            with self.assertRaisesRegex(ValueError, "invalid OTLP token file"):
                PrivateOTLPConfig.from_environment(values)

    def test_private_dns_guard(self):
        def answers(*values):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (value, 4319))
                for value in values
            ]

        for addresses in (
            (),
            ("8.8.8.8",),
            ("127.0.0.1",),
            ("100.64.0.1",),
            ("169.254.1.2",),
            ("192.0.0.1",),
            ("172.19.0.10", "8.8.8.8"),
            ("172.19.0.10", "172.19.0.11"),
        ):
            with (
                self.subTest(addresses=addresses),
                patch("socket.getaddrinfo", return_value=answers(*addresses)),
            ):
                with self.assertRaises(requests.RequestException):
                    private_ipv4()
        with patch(
            "socket.getaddrinfo", return_value=answers("172.19.0.10", "172.19.0.10")
        ):
            self.assertEqual(private_ipv4(), "172.19.0.10")

    def test_wrong_destination_never_reaches_adapter(self):
        config = PrivateOTLPConfig.from_environment(VALUES)
        with PrivateOTLPSession(config, "/v1/traces") as session:
            request = requests.Request(
                "POST", "http://forbidden.invalid/v1/traces", data=b"synthetic"
            ).prepare()
            with patch.object(requests.adapters.HTTPAdapter, "send") as adapter:
                with self.assertRaises(requests.RequestException):
                    session.send(request)
                adapter.assert_not_called()

    def test_event_budget_and_bounded_shutdown(self):
        budget = OperationalEventBudget(maximum=2)
        with patch("ramjet.telemetry.time.monotonic", return_value=10):
            self.assertTrue(budget.admit())
            self.assertTrue(budget.admit())
            self.assertFalse(budget.admit())
        with patch("ramjet.telemetry.time.monotonic", return_value=70):
            self.assertTrue(budget.admit())
        release = threading.Event()
        try:
            self.assertFalse(_bounded_shutdown([release.wait], timeout=0.01))
        finally:
            release.set()


class ApplicationEntrypointTests(unittest.TestCase):
    def test_main_default_and_opt_in_shutdown(self):
        @web.middleware
        async def test_middleware(request, handler):
            return await handler(request)

        for enabled, server_failure in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, server_failure=server_failure):
                events = []

                def close():
                    events.append("close")
                    return True

                runtime = (
                    types.SimpleNamespace(middleware=test_middleware, close=close)
                    if enabled
                    else None
                )
                logger = Mock()
                modules = {
                    "aiohttp_jinja2": types.SimpleNamespace(),
                    "jinja2": types.SimpleNamespace(),
                    "kipp": types.ModuleType("kipp"),
                    "kipp.options": types.SimpleNamespace(
                        opt=types.SimpleNamespace(debug=False, HOST="127.0.0.1", PORT=0)
                    ),
                    "kipp.utils": types.SimpleNamespace(EmailSender=Mock()),
                    "ramjet.settings": types.SimpleNamespace(),
                    "ramjet.app": types.SimpleNamespace(
                        setup_web_handlers=lambda app: None
                    ),
                    "ramjet.utils": types.SimpleNamespace(logger=logger),
                    "ramjet.engines": types.SimpleNamespace(
                        thread_executor=types.SimpleNamespace(submit=lambda fn: None),
                        ioloop=types.SimpleNamespace(),
                    ),
                    "ramjet.tasks": types.SimpleNamespace(setup_tasks=lambda app: None),
                }
                path = (
                    pathlib.Path(__file__).resolve().parents[1] / "ramjet/__main__.py"
                )
                spec = importlib.util.spec_from_file_location(
                    "telemetry_main_fixture", path
                )
                module = importlib.util.module_from_spec(spec)

                def run_app(app, **kwargs):
                    events.append("run")
                    self.assertEqual(
                        list(app.middlewares), [test_middleware] if enabled else []
                    )
                    self.assertTrue(
                        any(
                            resource.canonical == "/health"
                            for resource in app.router.resources()
                        )
                    )
                    if server_failure:
                        raise RuntimeError("synthetic startup failure")

                def exit_process(code):
                    events.append("exit")
                    self.assertEqual(code, 0)  # Preserve the existing exit contract.
                    raise SystemExit(code)

                with patch.dict(sys.modules, modules):
                    spec.loader.exec_module(module)
                    with (
                        patch.object(module, "setup_args"),
                        patch.object(module, "setup_options"),
                        patch.object(module, "setup_template"),
                        patch(
                            "ramjet.telemetry.configure_telemetry", return_value=runtime
                        ),
                        patch.object(module.web, "run_app", side_effect=run_app),
                        patch.object(module.os, "_exit", side_effect=exit_process),
                    ):
                        with self.assertRaises(SystemExit):
                            module.main()
                self.assertEqual(
                    events, ["run", "close", "exit"] if enabled else ["run", "exit"]
                )


class NativeTelemetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_three_signal_payload_and_privacy(self):
        received = []

        async def collect(request):
            body = await request.read()
            received.append((request.path, dict(request.headers), body))
            return web.Response(body=b"", content_type="application/x-protobuf")

        collector_app = web.Application()
        collector_app.router.add_post("/v1/{signal}", collect)
        collector = TestServer(collector_app)
        await collector.start_server()
        self.addAsyncCleanup(collector.close)

        actual_send = requests.adapters.HTTPAdapter.send

        def map_test_socket(adapter, request, **kwargs):
            # Only replace the already-validated private literal's test socket.
            # The SDK, request body, real HTTP client and receiving server are real.
            self.assertTrue(request.url.startswith("http://172.19.0.10:4319/v1/"))
            self.assertEqual(request.headers["Host"], "observability-edge:4319")
            self.assertEqual(
                request.headers["Authorization"],
                "Bearer " + VALUES["APP_LOG_OTLP_TOKEN"],
            )
            self.assertNotIn("X-Synthetic-Ambient", request.headers)
            self.assertEqual(kwargs.get("proxies"), {})
            copy = request.copy()
            copy.url = str(collector.make_url("/v1/" + request.url.rsplit("/", 1)[1]))
            return actual_send(adapter, copy, **kwargs)

        with (
            patch(
                "ramjet.telemetry_transport.private_ipv4", return_value="172.19.0.10"
            ),
            patch.object(requests.adapters.HTTPAdapter, "send", map_test_socket),
            patch("ramjet.telemetry.random.random", return_value=0),
            patch.dict(
                os.environ,
                {
                    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://forbidden.invalid/v1/traces",
                    "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "X-Synthetic-Ambient=synthetic-private-env",
                    "OTEL_EXPORTER_OTLP_LOGS_HEADERS": "X-Synthetic-Ambient=synthetic-private-env",
                    "OTEL_EXPORTER_OTLP_METRICS_HEADERS": "X-Synthetic-Ambient=synthetic-private-env",
                    "OTEL_RESOURCE_ATTRIBUTES": "service.name=synthetic-private-resource",
                    "OTEL_SERVICE_NAME": "synthetic-private-resource",
                    "OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE": "DELTA",
                },
            ),
        ):
            runtime = configure_telemetry(VALUES)
            self.assertIsNotNone(runtime)
            app = web.Application(middlewares=[runtime.middleware])
            completions = []

            async def item(request):
                await request.read()
                completions.extend(runtime.start_upload_job() for _ in range(3))
                return web.Response(text="synthetic-private-response")

            async def failure(request):
                raise web.HTTPBadGateway(text="synthetic-private-exception")

            app.router.add_post("/items/{item_id}", item)
            app.router.add_get("/failure", failure)
            app.router.add_get("/health", item)
            client = TestClient(TestServer(app))
            await client.start_server()
            try:
                headers = {
                    "traceparent": TRACE,
                    "tracestate": "vendor=synthetic-private-tracestate",
                    "baggage": "p=synthetic-private-baggage",
                    "Authorization": "Bearer synthetic-private-user",
                }
                response = await client.post(
                    "/items/synthetic-private-id?x=synthetic-private-query",
                    data="synthetic-private-body",
                    headers=headers,
                )
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.text(), "synthetic-private-response")
                # Complete on a worker thread after the initiating HTTP response;
                # repeat one completion to prove exactly-once outcome recording.
                for complete, outcome in zip(
                    completions, ("success", "failure", "cancelled")
                ):
                    await asyncio.to_thread(complete, outcome)
                await asyncio.to_thread(completions[0], "success")
                response = await client.get("/failure", headers=headers)
                self.assertEqual(response.status, 502)
                await response.read()
                response = await client.get("/health")
                self.assertEqual(response.status, 200)
                await response.read()
            finally:
                await client.close()
                self.assertTrue(await asyncio.to_thread(runtime.close))

        by_path = {}
        for path, headers, payload in received:
            by_path.setdefault(path, []).append(payload)
            self.assertNotIn("X-Synthetic-Ambient", headers)
            self.assertNotIn(b"synthetic-private", payload)
            self.assertNotIn(VALUES["APP_LOG_OTLP_TOKEN"].encode(), payload)
        self.assertEqual(set(by_path), {"/v1/traces", "/v1/logs", "/v1/metrics"})
        expected_resource = {
            "service.name": "ramjet",
            "service.namespace": "laisky",
            "host.name": "test-home",
            "deployment.environment.name": "test",
        }
        for path, message, field in (
            ("/v1/traces", ExportTraceServiceRequest, "resource_spans"),
            ("/v1/logs", ExportLogsServiceRequest, "resource_logs"),
            ("/v1/metrics", ExportMetricsServiceRequest, "resource_metrics"),
        ):
            for payload in by_path[path]:
                for entry in getattr(message.FromString(payload), field):
                    self.assertEqual(
                        {
                            attribute.key: attribute.value.string_value
                            for attribute in entry.resource.attributes
                        },
                        expected_resource,
                    )
        spans = [
            span
            for payload in by_path["/v1/traces"]
            for rs in ExportTraceServiceRequest.FromString(payload).resource_spans
            for scope in rs.scope_spans
            for span in scope.spans
        ]
        self.assertEqual(
            {span.name for span in spans},
            {"POST /items/{item_id}", "GET /failure", "gptchat.upload"},
        )
        request_span = next(
            span for span in spans if span.name == "POST /items/{item_id}"
        )
        jobs = [span for span in spans if span.name == "gptchat.upload"]
        self.assertEqual(len(jobs), 3)
        self.assertEqual(
            {
                next(
                    a.value.string_value
                    for a in span.attributes
                    if a.key == "job.outcome"
                )
                for span in jobs
            },
            {"success", "failure", "cancelled"},
        )
        for span in spans:
            self.assertEqual(span.trace_id.hex(), "11111111111111111111111111111111")
            if span in jobs:
                self.assertEqual(span.parent_span_id, request_span.span_id)
                self.assertEqual(
                    {a.key for a in span.attributes}, {"job.name", "job.outcome"}
                )
                outcome = next(
                    a.value.string_value
                    for a in span.attributes
                    if a.key == "job.outcome"
                )
                self.assertEqual(span.status.code, 2 if outcome == "failure" else 0)
            else:
                self.assertEqual(span.parent_span_id.hex(), "2222222222222222")
            self.assertEqual(span.trace_state, "")
            self.assertEqual(len(span.events), 0)
        records = [
            record
            for payload in by_path["/v1/logs"]
            for rs in ExportLogsServiceRequest.FromString(payload).resource_logs
            for scope in rs.scope_logs
            for record in scope.log_records
        ]
        self.assertEqual(len(records), 5)
        self.assertEqual(
            {(r.trace_id, r.span_id) for r in records},
            {(s.trace_id, s.span_id) for s in spans},
        )
        self.assertEqual(
            sum(r.body.string_value == "http.request.completed" for r in records), 2
        )
        self.assertEqual(
            sum(r.body.string_value == "background.job.completed" for r in records), 3
        )
        metrics = [
            metric
            for payload in by_path["/v1/metrics"]
            for rs in ExportMetricsServiceRequest.FromString(payload).resource_metrics
            for scope in rs.scope_metrics
            for metric in scope.metrics
        ]
        job_duration = [
            metric
            for metric in metrics
            if metric.name == "ramjet.background.job.duration"
        ]
        self.assertTrue(job_duration)
        points = job_duration[-1].histogram.data_points
        self.assertEqual(sum(point.count for point in points), 3)
        self.assertEqual(
            {
                next(
                    a.value.string_value
                    for a in point.attributes
                    if a.key == "job.outcome"
                )
                for point in points
            },
            {"success", "failure", "cancelled"},
        )
        self.assertTrue(
            all(
                {a.key for a in point.attributes} == {"job.name", "job.outcome"}
                for point in points
            )
        )
        duration = [
            metric
            for metric in metrics
            if metric.name == "http.server.request.duration"
        ]
        self.assertTrue(duration)
        self.assertEqual(duration[-1].histogram.aggregation_temporality, 2)
        self.assertEqual(
            sum(point.count for point in duration[-1].histogram.data_points), 2
        )
        for point in duration[-1].histogram.data_points:
            self.assertTrue(
                all(
                    a.key
                    in {
                        "http.request.method",
                        "http.route",
                        "http.response.status_code",
                        "error.type",
                    }
                    for a in point.attributes
                )
            )

    async def test_tls_ca_and_redirect_refusal(self):
        # Real HTTPS with a disposable locally generated certificate. No system
        # trust or ambient proxy/certificate configuration is needed.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        directory = pathlib.Path(folder.name)
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name(
            [x509.NameAttribute(NameOID.COMMON_NAME, "synthetic-local-collector")]
        )
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(
                x509.BasicConstraints(ca=True, path_length=None), critical=True
            )
            .add_extension(
                x509.SubjectAlternativeName(
                    [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
                ),
                critical=False,
            )
            .sign(key, hashes.SHA256())
        )
        ca = directory / "ca.pem"
        private_key = directory / "key.pem"
        ca.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        private_key.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(str(ca), str(private_key))
        redirects = []

        async def target(request):
            redirects.append("unexpected")
            return web.Response()

        target_app = web.Application()
        target_app.router.add_route("*", "/target", target)
        target_server = TestServer(target_app)
        await target_server.start_server()
        self.addAsyncCleanup(target_server.close)
        accepted = []

        async def redirect(request):
            accepted.append((request.headers["Authorization"], await request.read()))
            return web.Response(
                status=307,
                headers={"Location": str(target_server.make_url("/target"))},
                text="synthetic-private-collector-error",
            )

        app = web.Application()
        app.router.add_post("/v1/traces", redirect)
        collector = TestServer(app, scheme="https", host="127.0.0.1")
        await collector.start_server(ssl=tls)
        self.addAsyncCleanup(collector.close)
        values = {
            **VALUES,
            "APP_LOG_OTLP_ENDPOINT": str(collector.make_url("/v1/logs")),
            "APP_LOG_OTLP_CA_FILE": str(ca),
            "APP_LOG_OTLP_ALLOW_PRIVATE_HTTP": "false",
        }
        config = PrivateOTLPConfig.from_environment(values)
        with (
            PrivateOTLPSession(config, "/v1/traces") as session,
            patch.dict(
                os.environ,
                {
                    "HTTPS_PROXY": "http://127.0.0.1:1",
                    "REQUESTS_CA_BUNDLE": "/not-read/synthetic-ca",
                },
            ),
        ):
            response = await asyncio.to_thread(
                session.post, session.endpoint, data=b"synthetic-payload"
            )
        self.assertEqual(response.status_code, 307)
        self.assertNotIn("synthetic-private", response.text)
        self.assertEqual(
            accepted, [("Bearer " + VALUES["APP_LOG_OTLP_TOKEN"], b"synthetic-payload")]
        )
        self.assertEqual(redirects, [])

    async def test_duplicate_parent_unmatched_and_cancellation(self):
        exporter = InMemorySpanExporter()
        traces = TracerProvider(shutdown_on_exit=False)
        traces.add_span_processor(SimpleSpanProcessor(exporter))
        runtime = RequestTelemetry(
            traces,
            MeterProvider(shutdown_on_exit=False),
            LoggerProvider(shutdown_on_exit=False),
        )
        app = web.Application(middlewares=[runtime.middleware])
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get(
                "/synthetic-private-unmatched?x=synthetic-private-query",
                headers=[
                    ("traceparent", TRACE),
                    (
                        "traceparent",
                        "00-33333333333333333333333333333333-4444444444444444-01",
                    ),
                ],
            )
            self.assertEqual(response.status, 404)
            await response.read()

            async def cancelled(request):
                raise asyncio.CancelledError()

            with self.assertRaises(asyncio.CancelledError):
                await runtime.middleware(
                    make_mocked_request("GET", "/synthetic-private-cancel"), cancelled
                )

            async def success(request):
                return web.Response(status=204)

            with (
                patch.object(
                    runtime.duration,
                    "record",
                    side_effect=RuntimeError("synthetic-private-failure"),
                ),
                self.assertLogs("ramjet.telemetry", level="WARNING") as captured,
            ):
                response = await runtime.middleware(
                    make_mocked_request("GET", "/synthetic-private-ok"), success
                )
                self.assertEqual(response.status, 204)
                self.assertNotIn("synthetic-private", "\n".join(captured.output))
            spans = exporter.get_finished_spans()
            self.assertEqual(len(spans), 3)
            self.assertEqual(spans[0].name, "GET unmatched")
            self.assertIsNone(spans[0].parent)
            self.assertNotIn("http.route", spans[0].attributes)
            self.assertEqual(spans[0].attributes["http.response.status_code"], 404)
            self.assertEqual(spans[1].attributes["error.type"], "cancelled")
            self.assertEqual(spans[1].status.status_code, StatusCode.UNSET)
            self.assertNotIn("http.response.status_code", spans[1].attributes)
            self.assertTrue(all("synthetic-private" not in span.name for span in spans))
        finally:
            await client.close()
            runtime.close()


if __name__ == "__main__":
    unittest.main()
