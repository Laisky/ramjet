"""Explicit, authenticated OTLP transport shared by the optional Python signals."""

from dataclasses import dataclass, field
import ipaddress
import os
import re
import socket
import ssl
import stat
from urllib.parse import urlsplit

import requests

_PRIVATE_ALIAS = "observability-edge:4319"
_PRIVATE_ALIASES = frozenset((_PRIVATE_ALIAS, "observability-ramjet:4320"))
_PRIVATE_NETWORKS = tuple(
    ipaddress.IPv4Network(value)
    for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_SIGNAL_PATHS = frozenset(("/v1/logs", "/v1/traces", "/v1/metrics"))
_LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_TIMEOUT = 5.0


def _bounded_token(path):
    try:
        with open(path, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
                raise ValueError("invalid token file")
            value = stream.read(4097)
            if len(value) > 4096:
                raise ValueError("invalid token file")
        return value.decode("ascii").strip()
    except (OSError, UnicodeError, ValueError):
        raise ValueError("invalid OTLP token file") from None


@dataclass(frozen=True)
class PrivateOTLPConfig:
    origin: str
    token: str = field(repr=False)
    ca_file: str = field(repr=False)
    host: str
    environment: str
    private_http: bool

    @classmethod
    def from_environment(cls, values):
        """Return None when disabled, without inspecting endpoints or credentials."""
        enabled = values.get("APP_TELEMETRY_OTLP_ENABLED", "")
        if enabled in ("", "false"):
            return None
        if enabled != "true":
            raise ValueError("invalid application telemetry opt-in")
        raw = values.get("APP_LOG_OTLP_ENDPOINT", "")
        try:
            if raw != raw.strip() or any(ord(c) < 33 or ord(c) == 127 for c in raw):
                raise ValueError("invalid endpoint")
            url = urlsplit(raw)
            if not url.hostname or url.username is not None or url.password is not None:
                raise ValueError("invalid endpoint")
            if url.query or url.fragment or "?" in raw or "#" in raw:
                raise ValueError("invalid endpoint")
            if url.path not in ("", "/", "/v1/logs"):
                raise ValueError("invalid endpoint")
            _ = url.port
        except ValueError:
            raise ValueError("invalid application OTLP endpoint") from None
        allow = values.get("APP_LOG_OTLP_ALLOW_PRIVATE_HTTP", "")
        if allow not in ("", "false", "true"):
            raise ValueError("invalid private OTLP HTTP opt-in")
        private = (
            url.scheme == "http" and url.netloc in _PRIVATE_ALIASES and allow == "true"
        )
        if url.scheme != "https" and not private:
            raise ValueError("application OTLP requires HTTPS or exact private alias")
        inline, filename = values.get("APP_LOG_OTLP_TOKEN", ""), values.get(
            "APP_LOG_OTLP_TOKEN_FILE", ""
        )
        if bool(inline) == bool(filename):
            raise ValueError("configure exactly one application OTLP token source")
        token = inline if inline else _bounded_token(filename)
        if not 16 <= len(token) <= 4096 or any(not 33 <= ord(c) <= 126 for c in token):
            raise ValueError("invalid application OTLP token")
        host, environment = values.get("APP_LOG_OTLP_HOST", ""), values.get(
            "APP_LOG_OTLP_ENV", ""
        )
        if not _LABEL.fullmatch(host) or not _LABEL.fullmatch(environment):
            raise ValueError("invalid application OTLP resource identity")
        ca_file = values.get("APP_LOG_OTLP_CA_FILE", "")
        if not private:
            try:
                if (
                    not ca_file
                    or not stat.S_ISREG(os.stat(ca_file).st_mode)
                    or os.stat(ca_file).st_size > 1 << 20
                ):
                    raise ValueError("invalid CA file")
                ssl.create_default_context(cafile=ca_file)
            except (OSError, ValueError, ssl.SSLError):
                raise ValueError("invalid application OTLP CA file") from None
        return cls(
            f"{url.scheme}://{url.netloc}", token, ca_file, host, environment, private
        )


def private_ipv4(alias=_PRIVATE_ALIAS):
    """Validate a single RFC1918 answer and pass its literal directly to HTTP."""
    try:
        if alias not in _PRIVATE_ALIASES:
            raise ValueError("unexpected private alias")
        host, port = alias.rsplit(":", 1)
        infos = socket.getaddrinfo(
            host, int(port), socket.AF_UNSPEC, socket.SOCK_STREAM
        )
        addresses = {ipaddress.ip_address(info[4][0]) for info in infos}
        if len(addresses) != 1:
            raise ValueError("unexpected address count")
        address = addresses.pop()
        if not isinstance(address, ipaddress.IPv4Address) or not any(
            address in network for network in _PRIVATE_NETWORKS
        ):
            raise ValueError("unexpected address")
        return str(address)
    except (OSError, ValueError):
        raise requests.RequestException("invalid private OTLP DNS answer") from None


class PrivateOTLPSession(requests.Session):
    """An SDK session for exactly one authenticated signal, without redirects or proxy."""

    def __init__(self, config, path):
        super().__init__()
        if path not in _SIGNAL_PATHS:
            raise ValueError("invalid OTLP signal")
        self.config = config
        self.endpoint = config.origin + path
        self.path = path
        self.trust_env = False

    def send(self, request, **kwargs):
        if request.method != "POST" or request.url != self.endpoint:
            raise requests.RequestException("application OTLP destination rejected")
        # The SDK is explicitly configured for uncompressed protobuf. Rebuild the
        # actual wire headers so arbitrary ambient SDK headers cannot escape.
        if not isinstance(request.body, bytes) or len(request.body) > 1024 * 1024:
            raise requests.RequestException("application OTLP body rejected")
        request.headers = requests.structures.CaseInsensitiveDict(
            {
                "Content-Type": "application/x-protobuf",
                "Content-Length": str(len(request.body)),
                "User-Agent": "ramjet-otlp",
                "Accept-Encoding": "identity",
                "Authorization": "Bearer " + self.config.token,
            }
        )
        if self.config.private_http:
            alias = urlsplit(self.config.origin).netloc
            address = private_ipv4(alias)
            port = alias.rsplit(":", 1)[1]
            request.url = f"http://{address}:{port}{self.path}"
            request.headers["Host"] = alias
        kwargs["allow_redirects"] = False
        kwargs["proxies"] = {}
        kwargs["cert"] = None
        kwargs["verify"] = self.config.ca_file if not self.config.private_http else True
        timeout = kwargs.get("timeout")
        kwargs["timeout"] = (
            min(_TIMEOUT, timeout)
            if isinstance(timeout, (int, float)) and timeout > 0
            else _TIMEOUT
        )
        response = super().send(request, **kwargs)
        if not 200 <= response.status_code < 300:
            # The collector may supply arbitrary text in an error response.
            response._content = b"application OTLP collector rejected the request"
            response._content_consumed = True
        return response
