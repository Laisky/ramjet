"""Explicit task-scoped Mongo configuration; no default/localhost fallback."""

from urllib.parse import quote, quote_plus


def validate_connection(host, port, user, password, database=None):
    """Validate explicit connection fields without reflecting credentials."""
    if isinstance(port, str) and port.isdecimal():
        port = int(port)
    if (
        not isinstance(host, str)
        or not host.strip()
        or host.strip() != host
        or any(char in host for char in "/@?#,")
        or type(port) is not int
        or not 1 <= port <= 65535
        or not isinstance(user, str)
        or not user
        or not isinstance(password, str)
        or not password
        or (database is not None and (not isinstance(database, str) or not database))
    ):
        raise ValueError("Mongo configuration required for selected task")
    return host, port, user, password, database


def require_mongo_config(source, *, admin=False):
    """Read only the selected client's required fields; missing group is inert."""
    prefix = "MONGO_ADMIN_" if admin else "MONGO_"
    return validate_connection(
        getattr(source, "MONGO_HOST", None),
        getattr(source, "MONGO_PORT", None),
        getattr(source, prefix + "USER", None),
        getattr(source, prefix + "PASSWD", None),
        None if admin else (getattr(source, "MONGO_DB", "") or ""),
    )


def mongo_uri(source, *, admin=False):
    """Preserve legacy database/auth-source URI semantics with escaped fields."""
    host, port, user, password, database = require_mongo_config(source, admin=admin)
    # Host is a discrete field, not an injected URI.
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    path = "" if database is None else "/" + quote(database, safe="")
    return f"mongodb://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}{path}"


def create_mongo_client(source, *, admin=False):
    """Construct only from explicit task settings; never log credential URI."""
    uri = mongo_uri(source, admin=admin)
    import pymongo

    try:
        return pymongo.MongoClient(uri)
    except (pymongo.errors.ConfigurationError, ValueError):
        raise ValueError("Invalid Mongo connection configuration") from None
