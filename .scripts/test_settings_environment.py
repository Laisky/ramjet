"""Behavioral acceptance of explicit environment configuration and legacy files."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

# Synthetic complete private settings, never production credentials.
STRING_FIELDS = (
    "HOST REDIS_HOST S3_SERVER S3_MINIO_ADDR S3_REGION S3_BUCKET S3_KEY S3_SECRET "
    "AZURE_SPEECH_REGION AZURE_SPEECH_KEY OPENAI_API OPENAI_TOKEN OPENAI_INDEX_DIR "
    "OPENAI_EMBEDDING_REF_URL_PREFIX OPENAI_AZURE_VERSION OPENAI_S3_CHUNK_CACHE_BUCKET "
    "OPENAI_S3_EMBEDDINGS_PREFIX OPENAI_S3_CHUNK_CACHE_PREFIX OPENAI_S3_CHUNK_CACHE_IMAGES "
    "TWITTER_CALLBACK_URL TWITTER_BEARER_TOKEN TWITTER_CONSUMER_KEY TWITTER_CONSUMER_SECRET "
    "TWITTER_ACCESS_TOKEN TWITTER_ACCESS_TOKEN_SECRET TWITTER_IMAGE_DIR TWITTER_CLIENT_ID "
    "TWITTER_CLIENT_SECRET MONGO_HOST MONGO_DB MONGO_USER MONGO_PASSWD MONGO_ADMIN_USER "
    "MONGO_ADMIN_PASSWD SECRET_KEY AWS_ACCESS_KEY AWS_SECRET_KEY TENCENT_CLOUD_SECRET_ID "
    "TENCENT_CLOUD_SECRET_KEY TENCENT_CLOUD_UID TENCENT_CLOUD_REGION TENCENT_CLOUD_SIGNATURE "
    "TENCENT_CLOUD_WATERMARK_BUCKET_URL"
).split()
INT_FIELDS = (
    "PORT REDIS_PORT REDIS_DB N_THREAD_WORKER N_PROCESS_WORKER "
    "OPENAI_EMBEDDING_FILE_SIZE_LIMIT MONGO_PORT"
).split()
FIXTURE = {
    **{key: "fixture-" + key for key in STRING_FIELDS},
    **{key: 3 for key in INT_FIELDS},
    "AKORD_APIKEYs": ["synthetic-one", "synthetic-two"],
    "OPENAI_EMBEDDING_QA": {},
    "OPENAI_AZURE_DEPLOYMENTS": {"chat": ["deployment", "model"]},
    "USER_PERMISSION_DEFAULTS": {
        "n_concurrent": 3,
        "is_paid": False,
        "chat_model": "fixture-model",
        "api_base": "https://example.invalid",
    },
}


class SettingsEnvironmentTests(unittest.TestCase):
    """Run clean subprocesses so legacy imports never mask env failures."""

    def run_settings(self, script, values=None, *, legacy=None, extra=None):
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("RAMJET_")
        }
        if values is not None:
            env.update(
                RAMJET_CONFIG_MODE="env",
                RAMJET_SETTINGS_JSON=json.dumps(values),
            )
        if extra:
            env.update(extra)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            package = Path(work) / "ramjet"
            package.mkdir()
            (package / "__init__.py").touch()
            shutil.copytree(root / "ramjet/settings", package / "settings")
            if legacy is not None:
                (package / "settings/prd.py").write_text(legacy, encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-c", script],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_explicit_environment_without_private_module(self):
        result = self.run_settings(
            """
import dataclasses, importlib, json, os, pickle
from ramjet import settings
from ramjet.settings import prd
assert importlib.import_module("ramjet.settings.prd") is prd
expected = json.loads(os.environ["RAMJET_SETTINGS_JSON"])
for key, value in expected.items():
    if key in ("OPENAI_AZURE_DEPLOYMENTS", "USER_PERMISSION_DEFAULTS"):
        continue
    if key == "S3_SECRET":
        value = os.environ["RAMJET_VALUE_S3_SECRET"]
    assert getattr(prd, key) == value, key
    assert getattr(settings, key) == value, key
assert prd.OPENAI_AZURE_DEPLOYMENTS["chat"].deployment_id == "deployment"
assert prd.OPENAI_AZURE_DEPLOYMENTS["chat"].model_id == "model"
p = prd.UserPermission("uid", "key")
assert dataclasses.asdict(p) == {"uid":"uid", "apikey":"key", **expected["USER_PERMISSION_DEFAULTS"]}
assert pickle.loads(pickle.dumps(p)) == p
assert settings.OPERATOR_API_TOKEN == ""
""",
            FIXTURE,
            extra={"RAMJET_VALUE_S3_SECRET": ' synthetic "$value"\\n尾 '},
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_environment_without_unused_mongo_credentials(self):
        values = {
            key: value for key, value in FIXTURE.items() if not key.startswith("MONGO_")
        }
        result = self.run_settings(
            """
from ramjet import settings
from ramjet.settings import prd
assert settings.SECRET_KEY == "fixture-SECRET_KEY"
assert prd.MONGO_HOST == prd.MONGO_USER == prd.MONGO_PASSWD == ""
assert prd.MONGO_ADMIN_USER == prd.MONGO_ADMIN_PASSWD == ""
assert prd.MONGO_DB == "" and prd.MONGO_PORT == 0
""",
            values,
            legacy='MONGO_HOST = "legacy-must-not-load"\n',
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_incomplete_mongo_group_fails_without_echoing_values(self):
        values = {**FIXTURE, "MONGO_PASSWD": "synthetic-sensitive-marker"}
        del values["MONGO_ADMIN_USER"]
        result = self.run_settings("from ramjet import settings", values)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "Incomplete Ramjet Mongo settings: MONGO_ADMIN_USER", result.stderr
        )
        self.assertNotIn("synthetic-sensitive-marker", result.stdout + result.stderr)

    def test_mongo_group_can_be_supplied_entirely_via_fields(self):
        values = {
            key: value for key, value in FIXTURE.items() if not key.startswith("MONGO_")
        }
        extra = {
            "RAMJET_VALUE_"
            + key: value if isinstance(value, str) else json.dumps(value)
            for key, value in FIXTURE.items()
            if key.startswith("MONGO_")
        }
        result = self.run_settings(
            """
from ramjet.settings import prd
assert prd.MONGO_HOST == "fixture-MONGO_HOST"
assert prd.MONGO_PORT == 3
assert prd.MONGO_ADMIN_PASSWD == "fixture-MONGO_ADMIN_PASSWD"
""",
            values,
            extra=extra,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mongo_uri_only_uses_explicit_fields_and_masks_errors(self):
        result = self.run_settings(
            """
from types import SimpleNamespace
from urllib.parse import urlsplit, unquote_plus
from ramjet.settings.mongo import mongo_uri
source = SimpleNamespace(MONGO_HOST="::1", MONGO_PORT=27017, MONGO_DB="twitter",
 MONGO_USER="synthetic:@user", MONGO_PASSWD="synthetic:/?#%+ pass",
 MONGO_ADMIN_USER="admin", MONGO_ADMIN_PASSWD="synthetic-admin")
ordinary = urlsplit(mongo_uri(source))
assert ordinary.hostname == "::1" and ordinary.port == 27017 and ordinary.path == "/twitter"
assert unquote_plus(ordinary.username) == source.MONGO_USER
assert unquote_plus(ordinary.password) == source.MONGO_PASSWD
admin = urlsplit(mongo_uri(source, admin=True))
assert admin.path == "" and admin.username == "admin"
for key, value in [("MONGO_PORT", 0), ("MONGO_HOST", ""), ("MONGO_PASSWD", ""), ("MONGO_DB", None)]:
 old = getattr(source,key)
 setattr(source,key,value)
 try:
    mongo_uri(source)
 except ValueError as exc:
    assert str(exc) == "Mongo configuration required for selected task"
 else:
    raise AssertionError("invalid Mongo config was accepted")
 setattr(source,key,old)
""",
            FIXTURE,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_file_mode_retains_legacy_import_and_precedence(self):
        result = self.run_settings(
            """
from ramjet import settings
from ramjet.settings import prd
assert settings.PORT == prd.PORT == 9911
assert settings.SECRET_KEY == "legacy-fixture"
""",
            legacy='PORT = 9911\nSECRET_KEY = "legacy-fixture"\n',
            extra={"RAMJET_VALUE_PORT": "1234"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_or_invalid_environment_does_not_fall_back_to_private_file(self):
        for malformed in (
            {k: v for k, v in FIXTURE.items() if k != "SECRET_KEY"},
            {**FIXTURE, "PORT": True},
            {**FIXTURE, "AKORD_APIKEYs": "not-a-list"},
        ):
            with self.subTest(keys=sorted(malformed)):
                result = self.run_settings(
                    "from ramjet import settings",
                    malformed,
                    legacy='SECRET_KEY = "legacy-must-not-load"\n',
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("legacy-must-not-load", result.stderr)
                self.assertNotIn("fixture-SECRET_KEY", result.stderr)

    def test_invalid_json_does_not_echo_secret(self):
        result = self.run_settings(
            "from ramjet import settings",
            FIXTURE,
            extra={"RAMJET_SETTINGS_JSON": '{"SECRET_KEY": "SYNTHETIC_INVALID_SECRET'},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("SYNTHETIC_INVALID_SECRET", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
