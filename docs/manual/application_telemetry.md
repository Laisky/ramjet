# Private Python Ramjet request telemetry

Ramjet optionally emits a bounded set of standard OpenTelemetry request spans,
request-duration metrics and operational log events. Existing console logging,
alert policy, task behavior and liveness checks remain unchanged. Do not ship
the unrestricted console stream: it can include application-selected request
content, identifiers or file information. This integration deliberately does
not attach an exporter to the application's general-purpose logger.

## Deployment configuration

All signals are disabled unless explicitly enabled. Values and credential
references belong in the deployment's existing secret configuration, not
literal credentials in Git.

| Environment variable | Meaning |
| --- | --- |
| APP_TELEMETRY_OTLP_ENABLED | Exactly true enables all three safe request signals; default false |
| APP_LOG_OTLP_ENDPOINT | Shared HTTPS base URL (optional /v1/logs) or an exact private same-host alias http://observability-edge:4319 or http://observability-ramjet:4320 |
| APP_LOG_OTLP_ALLOW_PRIVATE_HTTP | Explicit true permits only the isolated private alias; default false |
| APP_LOG_OTLP_TOKEN_FILE | Read-only file containing an existing bearer value, bounded to 4096 bytes |
| APP_LOG_OTLP_TOKEN | Alternative to the token file, never both |
| APP_LOG_OTLP_CA_FILE | Bounded PEM CA file required for HTTPS; not used by the approved private HTTP path |
| APP_LOG_OTLP_HOST | Fixed host identity, e.g. home |
| APP_LOG_OTLP_ENV | Fixed environment identity, e.g. production |

The Home-specific alias is accepted only with the existing explicit telemetry and private HTTP opt-ins. The private HTTP transport requires exactly one unique RFC1918 IPv4 result
for the same-host collector alias and sends to that validated literal without
a second DNS lookup. Use only an isolated Docker network with the existing
authenticated gateway; do not publish a new unauthenticated host port or
weaken the existing ingress guard. HTTPS explicitly verifies the configured
CA and the destination hostname. Each signal gets its own session with no
redirects, proxies, environment CA overrides or ambient client credentials.
Only fixed protocol headers and the configured bearer leave the process.
Serialized requests are limited to 1 MiB, and the SDK uses uncompressed OTLP
protobuf with a five-second export deadline. No global OTel provider is changed.

All signals use service.name=ramjet, service.namespace=laisky, host.name and
deployment.environment.name from the operator. Standard exporter and resource
environment overrides cannot change those values or the wire destination.
No separate exporter credentials or additional destinations are introduced.

## Request signals and privacy

Only registered aiohttp route templates, standard HTTP methods (or _OTHER),
bounded status codes, and duration in seconds are collected. An unmatched route
uses the fixed span name suffix unmatched and omits http.route. Client
cancellation is distinguished from server failure and does not invent a 500
response. The fixed GET/HEAD /health liveness probe is not instrumented.

A single valid W3C traceparent can connect an upstream trace; duplicate values
are ignored. The integration never imports baggage or tracestate; it never
records raw URLs, path parameters, query strings, request/response bodies,
headers, user identifiers, file names or exception text. Local root spans
sample at 5%; incoming remote IDs and flags receive independent 5% admission
instead of letting a caller choose sampling. Partial traces across independently
sampled services are expected until all producers are qualified.

The http.server.request.duration cumulative histogram (seconds) observes all
non-liveness requests with a finite route/method/status attribute schema,
explicit buckets and a 512-series SDK limit. The operational log uses the fixed
http.request.completed event and current native trace/span correlation, only
for a sampled request or server failure, with a maximum of 60 admitted events
per process-minute. Metrics export every 15 seconds. Trace and log processors
have distinct bounded queues (512 records/spans, batches of 128, one-second
partial flush). Overflow can drop telemetry; it never blocks ordinary
requests on network I/O. A telemetry record failure does not replace an
application response or exception. SDK internal diagnostics and collector
partial-success semantics are not universal delivery or privacy guarantees.

Process shutdown asks the three private providers to drain concurrently and
waits at most eight seconds before the existing process-exit boundary. This
does not change the application's legacy exit status or job scheduling.
No independent trace/log drop alerting, durable storage acknowledgement,
background job instrumentation, arbitrary third-party client instrumentation
or raw application log forwarding is claimed.

## Acceptance

The synthetic fixture uses real HTTP handlers, actual OTLP SDK protobuf
exports, guarded private DNS/literal connection mapping, and a disposable
TLS certificate and redirect target. No live environment values are required.

```sh
python -m unittest tests.test_telemetry -v
```

Run with the repository's locked dependencies (Python 3.10 and 3.12). The
full offline suite also includes these tests. Source qualification does not
replace production rollout acceptance. Before enabling, verify the exact
gateway network and credential scope and independently observe actual
service-labelled logs, metrics and correlated traces, unchanged ordinary
application behavior and healthy existing liveness checks.
