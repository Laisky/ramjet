"""Exact optional Home receiver alias, preserving existing transport guards."""

import socket
import unittest
from unittest.mock import patch

import requests

from ramjet.telemetry_transport import (
    PrivateOTLPConfig,
    PrivateOTLPSession,
    private_ipv4,
)


def config(alias, **overrides):
    return PrivateOTLPConfig.from_environment(
        {
            "APP_TELEMETRY_OTLP_ENABLED": "true",
            "APP_LOG_OTLP_ENDPOINT": "http://" + alias,
            "APP_LOG_OTLP_ALLOW_PRIVATE_HTTP": "true",
            "APP_LOG_OTLP_TOKEN": "synthetic-dedicated-token",
            "APP_LOG_OTLP_HOST": "home",
            "APP_LOG_OTLP_ENV": "test",
            **overrides,
        }
    )


class HomeTelemetryTransportTests(unittest.TestCase):
    def test_exact_aliases_only(self):
        for alias in ("observability-edge:4319", "observability-ramjet:4320"):
            with self.subTest(alias=alias):
                self.assertTrue(config(alias).private_http)
                with self.assertRaises(ValueError):
                    config(alias, APP_LOG_OTLP_ALLOW_PRIVATE_HTTP="false")
        for alias in (
            "observability-edge:4320",
            "observability-ramjet:4319",
            "gateway:4320",
            "observability-ramjet.example:4320",
        ):
            with self.subTest(alias=alias), self.assertRaises(ValueError):
                config(alias)
        with patch.object(socket, "getaddrinfo", side_effect=AssertionError):
            with self.assertRaises(requests.RequestException):
                private_ipv4("gateway:4320")

    def test_three_signal_exact_dial_and_privacy(self):
        for alias in ("observability-edge:4319", "observability-ramjet:4320"):
            host, port = alias.split(":")
            ips = [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.22.0.4", int(port)))
            ]
            for path in ("/v1/logs", "/v1/metrics", "/v1/traces"):
                with self.subTest(alias=alias, path=path):
                    cfg = config(alias)
                    response = requests.Response()
                    response.status_code = 200
                    response._content = b""
                    with PrivateOTLPSession(cfg, path) as session:
                        request = requests.Request(
                            "POST",
                            cfg.origin + path,
                            data=b"synthetic",
                            headers={
                                "Authorization": "incorrect",
                                "Cookie": "private-canary",
                                "X-User": "private-canary",
                            },
                        ).prepare()
                        response.request = request
                        with (
                            patch.object(
                                socket, "getaddrinfo", return_value=ips
                            ) as dns,
                            patch.object(
                                requests.adapters.HTTPAdapter,
                                "send",
                                return_value=response,
                            ) as send,
                        ):
                            self.assertEqual(session.send(request).status_code, 200)
                            dns.assert_called_once_with(
                                host, int(port), socket.AF_UNSPEC, socket.SOCK_STREAM
                            )
                            actual = send.call_args.args[0]
                            self.assertEqual(
                                actual.url, "http://172.22.0.4:" + port + path
                            )
                            self.assertEqual(actual.headers["Host"], alias)
                            self.assertEqual(
                                actual.headers["Authorization"],
                                "Bearer synthetic-dedicated-token",
                            )
                            self.assertNotIn("private-canary", str(actual.headers))
                            self.assertEqual(send.call_args.kwargs["proxies"], {})
                            self.assertIsNone(send.call_args.kwargs["cert"])

    def test_home_private_dns_rejects_mixed_or_unapproved_answers(self):
        for values in (
            (),
            ("127.0.0.1",),
            ("100.64.0.1",),
            ("172.22.0.4", "8.8.8.8"),
            ("172.22.0.4", "172.22.0.5"),
        ):
            answers = [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (v, 4320)) for v in values
            ]
            with (
                self.subTest(values=values),
                patch.object(socket, "getaddrinfo", return_value=answers),
            ):
                with self.assertRaises(requests.RequestException):
                    private_ipv4("observability-ramjet:4320")
