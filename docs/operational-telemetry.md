# Optional bounded operational telemetry

Request instrumentation is opt-in through `APP_TELEMETRY_OTLP_ENABLED`; the
existing private authenticated OTLP transport and resource identity are
shared by request and job telemetry. Ordinary logging is unchanged.

GPTChat upload HTTP success means the job was admitted, not that processing
has completed. For each successfully submitted background upload, the
completion callback measures submission-to-terminal duration (including queue
time). `ramjet.background.job.duration` records exactly one point with fixed
`job.name=gptchat.upload` and `job.outcome=success|failure|cancelled`. Rejected
or failed submissions are not completed jobs. The sampled `gptchat.upload`
span correlates to the initiating request when available; the bounded
`background.job.completed` event reports the same outcome. Failure status is
set only for a failed worker, not cancellation. No uploaded content, file
name, user identifier, raw exception or credentials are collected.

Telemetry runs after the existing worker descriptor and admission permits
are released. Disabled telemetry and telemetry setup/export failures cannot
change request responses or worker lifecycle. Metrics/spans/events are
best-effort in the existing bounded SDK queues; an abrupt process exit or
termination before completion does not imply a recorded outcome.
