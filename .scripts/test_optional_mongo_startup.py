"""Actual Ramjet CLI startup with synthetic environment and no outbound networking."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

from test_settings_environment import FIXTURE

ROOT = Path(__file__).resolve().parents[1]
GUARD = """
import os, socket
from pathlib import Path
import pymongo

def prohibit(*args, **kwargs):
    Path(os.environ["RAMJET_TEST_MONGO_ATTEMPT"]).write_text("unexpected outbound/client attempt")
    raise AssertionError("test prohibits outbound connections and Mongo clients")

original_resolve = socket.getaddrinfo
def resolve(host, *args, **kwargs):
    if host not in (None, "127.0.0.1", "::1", "localhost"):
        return prohibit()
    return original_resolve(host, *args, **kwargs)

socket.socket.connect = prohibit
socket.socket.connect_ex = prohibit
socket.getaddrinfo = resolve
pymongo.MongoClient = prohibit
Path(os.environ["RAMJET_TEST_GUARD_READY"]).write_text("guard ready")
"""


def available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ActualMongoOptionalStartup(unittest.TestCase):
    """Start the real CLI, prove actual GPTChat route and missing Mongo task refusal."""

    def check_startup(self, *, mongo, tasks):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "sitecustomize.py").write_text(GUARD)
            marker = path / "unexpected"
            port = available_port()
            settings = dict(FIXTURE)
            if not mongo:
                settings = {
                    k: v for k, v in settings.items() if not k.startswith("MONGO_")
                }
            settings.update(
                HOST="127.0.0.1",
                PORT=port,
                REDIS_HOST="127.0.0.1",
                REDIS_PORT=9,
                S3_MINIO_ADDR="127.0.0.1:9",
                OPENAI_API="http://127.0.0.1:9",
                OPENAI_INDEX_DIR=work,
                OPENAI_EMBEDDING_QA={},
                N_THREAD_WORKER=3,
                N_PROCESS_WORKER=1,
                SECRET_KEY="synthetic-not-production-cookie-secret-" * 2,
                LOG_NAME="ramjet-synthetic-startup",
                LOG_DIR=work,
                LOG_PATH=str(path / "log"),
                PID_FILE_PATH=str(path / "pid"),
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("RAMJET_", "OP_", "VPS_OP_", "PYTHONPATH"))
            }
            env.update(
                RAMJET_CONFIG_MODE="env",
                RAMJET_SETTINGS_JSON=json.dumps(settings),
                RAMJET_TEST_MONGO_ATTEMPT=str(marker),
                RAMJET_TEST_GUARD_READY=str(path / "ready"),
                PYTHONPATH=f"{work}{os.pathsep}{ROOT}",
                PYTHONNOUSERSITE="1",
                PYTHONDONTWRITEBYTECODE="1",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            log = path / "stdout"
            with log.open("w+") as output:
                process = subprocess.Popen(
                    [sys.executable, "-m", "ramjet", "-t", tasks, "--debug"],
                    cwd=ROOT,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
                try:
                    until = time.monotonic() + 45
                    health = None
                    while time.monotonic() < until and process.poll() is None:
                        try:
                            with opener.open(
                                f"http://127.0.0.1:{port}/health", timeout=0.5
                            ) as response:
                                health = response.read()
                            break
                        except (OSError, urllib.error.URLError):
                            time.sleep(0.2)
                    self.assertEqual(health, b"hello, world", log.read_text())
                    try:
                        with opener.open(
                            f"http://127.0.0.1:{port}/gptchat/", timeout=2
                        ) as response:
                            self.assertEqual(response.status, 200)
                            self.assertEqual(response.read(), b"welcome to gptchat")
                    except urllib.error.HTTPError as exc:
                        self.fail(f"GPTChat route failed {exc.code}: {log.read_text()}")
                    if "twitter" in tasks:
                        with self.assertRaises(urllib.error.HTTPError) as error:
                            opener.open(
                                f"http://127.0.0.1:{port}/twitter/login/", timeout=2
                            )
                        self.assertEqual(error.exception.code, 404)
                        self.assertIn("Mongo configuration required", log.read_text())
                    self.assertFalse(
                        marker.exists(), "unexpected outbound or Mongo client attempt"
                    )
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)

    def test_gptchat_without_mongo(self):
        self.check_startup(mongo=False, tasks="gptchat")

    def test_gptchat_with_legacy_mongo_group(self):
        self.check_startup(mongo=True, tasks="gptchat")

    def test_missing_mongo_task_does_not_bind_or_connect(self):
        self.check_startup(mongo=False, tasks="gptchat,twitter,telegram")

    def test_direct_dormant_clients_refuse_missing_settings_before_network(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "sitecustomize.py").write_text(GUARD)
            marker = path / "unexpected"
            values = {k: v for k, v in FIXTURE.items() if not k.startswith("MONGO_")}
            values.update(
                N_THREAD_WORKER=3, N_PROCESS_WORKER=1, S3_MINIO_ADDR="127.0.0.1:9"
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("RAMJET_", "OP_", "VPS_OP_", "PYTHONPATH"))
            }
            env.update(
                RAMJET_CONFIG_MODE="env",
                RAMJET_SETTINGS_JSON=json.dumps(values),
                RAMJET_TEST_MONGO_ATTEMPT=str(marker),
                RAMJET_TEST_GUARD_READY=str(path / "ready"),
                PYTHONPATH=f"{work}{os.pathsep}{ROOT}",
                PYTHONNOUSERSITE="1",
            )
            script = """
import asyncio, contextlib, os, sys, traceback, types
try:
    from ramjet.utils import get_db
    from ramjet.tasks.telegram.db import get_db as notes_db
    for call in (get_db, notes_db):
        try:
            call()
        except ValueError as exc:
            assert str(exc) == "Mongo configuration required for selected task"
        else:
            raise AssertionError("missing Mongo config accepted")
    # Twitter display historically constructs a Mongo client at module
    # import. Missing settings must refuse before that construction.
    try:
        import ramjet.tasks.twitter
    except ValueError as exc:
        assert str(exc) == "Mongo configuration required for selected task"
    else:
        raise AssertionError("missing Twitter Mongo config accepted")
    # Dormant Movoto model depends on two optional packages absent in active
    # runtime. Stub imports only; exercise actual pre-client guard.
    aio = types.ModuleType("asyncio_extras")
    aio.async_contextmanager = contextlib.asynccontextmanager
    sys.modules.setdefault("asyncio_extras", aio)
    sys.modules.setdefault("aiomysql", types.ModuleType("aiomysql"))
    from ramjet.models import MovotoMongoModel
    from kipp.options import opt
    opt.set_option("MONGODB", {"HOST":"","PORT":0,"USER":"","PASSWORD":"","NAME":""})
    try:
        asyncio.run(MovotoMongoModel.make_connection())
    except ValueError as exc:
        assert str(exc) == "Mongo configuration required for legacy model"
    else:
        raise AssertionError("missing legacy config accepted")
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
os._exit(0)
"""
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((path / "ready").exists(), "network guard did not load")
            self.assertFalse(
                marker.exists(), "unexpected outbound or Mongo client attempt"
            )

    def test_complete_config_constructs_only_explicit_clients(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "sitecustomize.py").write_text(GUARD)
            marker = path / "unexpected"
            values = dict(
                FIXTURE,
                MONGO_HOST="127.0.0.1",
                MONGO_PORT=27017,
                MONGO_DB="twitter",
                MONGO_USER="synthetic:user",
                MONGO_PASSWD="synthetic:/?#%+ pass",
                MONGO_ADMIN_USER="synthetic-admin",
                MONGO_ADMIN_PASSWD="synthetic-admin-pass",
                N_THREAD_WORKER=3,
                N_PROCESS_WORKER=1,
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("RAMJET_", "OP_", "VPS_OP_", "PYTHONPATH"))
            }
            env.update(
                RAMJET_CONFIG_MODE="env",
                RAMJET_SETTINGS_JSON=json.dumps(values),
                RAMJET_TEST_MONGO_ATTEMPT=str(marker),
                RAMJET_TEST_GUARD_READY=str(path / "ready"),
                PYTHONPATH=f"{work}{os.pathsep}{ROOT}",
                PYTHONNOUSERSITE="1",
            )
            script = """
import os, sys, traceback
import pymongo
from pymongo.uri_parser import parse_uri
calls=[]
class FakeClient:
    def __init__(self, uri):
        calls.append(parse_uri(uri))
    def __getitem__(self, database):
        return database
try:
    from ramjet.utils import get_db, get_conn
    from ramjet.tasks.telegram.db import get_db as notes_db
    pymongo.MongoClient=FakeClient
    assert get_conn is get_db
    assert isinstance(get_db(),FakeClient)
    assert notes_db()=="telegram"
    ordinary,admin=calls
    assert ordinary["nodelist"] == [("127.0.0.1",27017)]
    assert ordinary["database"]=="twitter"
    assert ordinary["username"]=="synthetic:user"
    assert ordinary["password"]=="synthetic:/?#%+ pass"
    assert admin["database"] is None and admin["username"]=="synthetic-admin"
    def invalid(*args,**kwargs):
        raise pymongo.errors.ConfigurationError("synthetic-sensitive-marker")
    pymongo.MongoClient=invalid
    try:
        get_db()
    except ValueError as exc:
        assert str(exc)=="Invalid Mongo connection configuration"
        assert "synthetic-sensitive-marker" not in str(exc)
    else:
        raise AssertionError("driver config failure not reported")
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
os._exit(0)
"""
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((path / "ready").exists(), "network guard did not load")
            self.assertFalse(
                marker.exists(), "unexpected outbound or Mongo client attempt"
            )


if __name__ == "__main__":
    unittest.main()
