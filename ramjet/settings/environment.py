"""Load the production settings contract from a JSON environment snapshot."""

import json
from collections import namedtuple
from dataclasses import field, make_dataclass
from types import ModuleType

# The private module's existing public settings contract. Keep all historic
# task settings available even if Home currently starts only gptchat.
_STRING_FIELDS = (
    "HOST REDIS_HOST S3_SERVER S3_MINIO_ADDR S3_REGION S3_BUCKET S3_KEY S3_SECRET "
    "AZURE_SPEECH_REGION AZURE_SPEECH_KEY OPENAI_API OPENAI_TOKEN OPENAI_INDEX_DIR "
    "OPENAI_EMBEDDING_REF_URL_PREFIX OPENAI_AZURE_VERSION OPENAI_S3_CHUNK_CACHE_BUCKET "
    "OPENAI_S3_EMBEDDINGS_PREFIX OPENAI_S3_CHUNK_CACHE_PREFIX OPENAI_S3_CHUNK_CACHE_IMAGES "
    "TWITTER_CALLBACK_URL TWITTER_BEARER_TOKEN TWITTER_CONSUMER_KEY TWITTER_CONSUMER_SECRET "
    "TWITTER_ACCESS_TOKEN TWITTER_ACCESS_TOKEN_SECRET TWITTER_IMAGE_DIR TWITTER_CLIENT_ID "
    "TWITTER_CLIENT_SECRET SECRET_KEY AWS_ACCESS_KEY AWS_SECRET_KEY TENCENT_CLOUD_SECRET_ID "
    "TENCENT_CLOUD_SECRET_KEY TENCENT_CLOUD_UID TENCENT_CLOUD_REGION TENCENT_CLOUD_SIGNATURE "
    "TENCENT_CLOUD_WATERMARK_BUCKET_URL"
).split()
_INT_FIELDS = (
    "PORT REDIS_PORT REDIS_DB N_THREAD_WORKER N_PROCESS_WORKER "
    "OPENAI_EMBEDDING_FILE_SIZE_LIMIT"
).split()
_REQUIRED = {
    **dict.fromkeys(_STRING_FIELDS, str),
    **dict.fromkeys(_INT_FIELDS, int),
    "AKORD_APIKEYs": list,
    "OPENAI_EMBEDDING_QA": dict,
    "OPENAI_AZURE_DEPLOYMENTS": dict,
    "USER_PERMISSION_DEFAULTS": dict,
}
# Mongo credentials are a complete optional task-specific group. The active
# Home GPTChat task does not connect to Mongo; keep the historic attributes
# available with inert defaults when the entire group is intentionally absent.
_MONGO_FIELDS = {
    **dict.fromkeys(
        "MONGO_HOST MONGO_DB MONGO_USER MONGO_PASSWD MONGO_ADMIN_USER MONGO_ADMIN_PASSWD".split(),
        str,
    ),
    "MONGO_PORT": int,
}
_OPTIONAL = {
    **_MONGO_FIELDS,
    **dict.fromkeys(
        "MAIL_HOST MAIL_USERNAME MAIL_PASSWD MAIL_FROM_ADDR MAIL_TO_ADDRS "
        "OPERATOR_API_TOKEN SESSION_SECRET_KEY URL_PREFIX LOG_NAME LOG_DIR LOG_PATH "
        "PID_FILE_PATH".split(),
        str,
    ),
    "MAIL_PORT": int,
    "INSTALL_TASKS": list,
}
_SCHEMA = {**_REQUIRED, **_OPTIONAL}
_MODULE = "ramjet.settings.prd"
_PREFIX = "RAMJET_VALUE_"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _parse_json(raw, name):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object)
    except (TypeError, ValueError):
        # Parser diagnostics may include private input. Report the field only.
        raise ValueError(f"Invalid JSON in {name}") from None


def _typed_values(environ):
    values = _parse_json(
        environ.get("RAMJET_SETTINGS_JSON", "{}"), "RAMJET_SETTINGS_JSON"
    )
    if type(values) is not dict or not values.keys() <= _SCHEMA.keys():
        raise ValueError("RAMJET_SETTINGS_JSON contains invalid setting keys")
    aliases = {_PREFIX + key.upper(): key for key in _SCHEMA}
    for env_key in environ:
        if env_key.startswith(_PREFIX):
            if env_key not in aliases:
                raise ValueError("Unknown RAMJET_VALUE_ setting")
            key = aliases[env_key]
            raw = environ[env_key]
            values[key] = raw if _SCHEMA[key] is str else _parse_json(raw, env_key)
    mongo_fields = _MONGO_FIELDS.keys() & values.keys()
    if mongo_fields and mongo_fields != _MONGO_FIELDS.keys():
        missing_mongo = _MONGO_FIELDS.keys() - mongo_fields
        raise ValueError(
            f"Incomplete Ramjet Mongo settings: {', '.join(sorted(missing_mongo))}"
        )
    if not mongo_fields:
        values.update({key: kind() for key, kind in _MONGO_FIELDS.items()})
    missing = _REQUIRED.keys() - values.keys()
    if missing:
        raise ValueError(f"Missing Ramjet settings: {', '.join(sorted(missing))}")
    for key, value in values.items():
        if type(value) is not _SCHEMA[key]:
            raise ValueError(f"Invalid type for Ramjet setting {key}")
    if not values["SECRET_KEY"]:
        raise ValueError("Ramjet SECRET_KEY must not be empty")
    if any(type(key) is not str for key in values["AKORD_APIKEYs"]):
        raise ValueError("AKORD_APIKEYs must contain strings")
    return values


def load_environment(environ):
    """Return a private-module-compatible snapshot without reading a file."""
    values = _typed_values(environ)
    defaults = values.pop("USER_PERMISSION_DEFAULTS")
    default_types = {
        "n_concurrent": int,
        "is_paid": bool,
        "chat_model": str,
        "api_base": str,
    }
    if defaults.keys() != default_types.keys() or any(
        type(defaults[key]) is not kind for key, kind in default_types.items()
    ):
        raise ValueError("Invalid USER_PERMISSION_DEFAULTS")

    deployment = namedtuple(
        "OPENAI_AZURE_DEPLOYMENT", ["deployment_id", "model_id"], module=_MODULE
    )
    deployments = values["OPENAI_AZURE_DEPLOYMENTS"]
    if any(
        type(value) is not list
        or len(value) != 2
        or any(type(item) is not str for item in value)
        for value in deployments.values()
    ):
        raise ValueError("Invalid OPENAI_AZURE_DEPLOYMENTS")
    values["OPENAI_AZURE_DEPLOYMENTS"] = {
        key: deployment(*value) for key, value in deployments.items()
    }
    values["OPENAI_AZURE_DEPLOYMENT"] = deployment
    # Preserve the original class's import path, constructor order, field
    # types and defaults, including code that imports settings.prd directly.
    values["UserPermission"] = make_dataclass(
        "UserPermission",
        [("uid", str), ("apikey", str)]
        + [
            (key, kind, field(default=defaults[key]))
            for key, kind in default_types.items()
        ],
        namespace={"__module__": _MODULE},
    )
    values["UserPermission"].__module__ = _MODULE
    module = ModuleType(_MODULE)
    module.__dict__.update(values)
    return module
