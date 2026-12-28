"""Native Compose behavior contract for the exact Home deployment workflow."""

import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
SCRIPT = SOURCE["jobs"]["deploy"]["steps"][0]["with"]["script"]
PYTHON = SCRIPT.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
OLD = "ppcelery/ramjet@sha256:" + "a" * 64
NEW = "ppcelery/ramjet:1234567@sha256:" + "b" * 64
OLD_ID = "sha256:" + "c" * 64
NEW_ID = "sha256:" + "d" * 64
SETTINGS = {"synthetic": "dollar$literal"}
REAL_RUN = subprocess.run


class ScopedDeployTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.previous_cwd)
        self.addCleanup(self.directory.cleanup)
        (self.root / "compose").mkdir()
        (self.root / "configs/home/ramjet-python").mkdir(parents=True)
        (self.root / "configs/home/ramjet-python/runtime.env").write_text(
            "RAMJET_SETTINGS_JSON=${VPS_RESOLVED_RAMJET_PYTHON_SETTINGS_JSON}\n"
            "RAMJET_VALUE_SECRET_KEY=${SYNTHETIC_OVERRIDE}\n"
        )
        self.model = {
            "services": {
                "ramjet": {
                    "image": "ppcelery/ramjet:latest",
                    "restart": "always",
                    "ports": ["127.0.0.1:22280:37851"],
                    "logging": {"driver": "json-file", "options": {"max-size": "30m"}},
                    "volumes": ["/tmp/synthetic-index:/var/lib/openai/index"],
                    "env_file": ["./configs/home/ramjet-python/runtime.env"],
                    "command": "python -m ramjet -t gptchat --debug",
                },
                "unrelated": {
                    "image": "busybox",
                    "env_file": ["./unrelated-never-read.env"],
                },
            }
        }
        self.save_model()
        self.image = OLD_ID
        self.calls = []
        self.baseline = {
            "Name": "/vps-ramjet-1",
            "Id": "old",
            "Image": OLD_ID,
            "State": {"Running": True, "StartedAt": "old"},
            "RestartCount": 0,
            "Config": {
                "Cmd": ["python", "-m", "ramjet"],
                "Labels": {
                    "com.docker.compose.project": "vps",
                    "com.docker.compose.service": "ramjet",
                },
                "Env": [
                    "RAMJET_SETTINGS_JSON=" + json.dumps(SETTINGS),
                    "RAMJET_VALUE_SECRET_KEY=synthetic$$literal",
                ],
            },
            "NetworkSettings": {"Networks": {"vps_default": {}}},
            "HostConfig": {
                "PortBindings": {"37851/tcp": [{"HostPort": "22280"}]},
                "RestartPolicy": {"Name": "always"},
                "LogConfig": {"Type": "json-file"},
            },
            "Mounts": [
                {
                    "Source": "/tmp/synthetic-index",
                    "Destination": "/var/lib/openai/index",
                    "RW": True,
                }
            ],
        }
        self.sibling = {
            "Name": "/vps-unrelated-1",
            "Id": "sibling",
            "Image": "unrelated",
            "State": {"StartedAt": "unchanged"},
            "RestartCount": 0,
        }
        self.fail_new_health = False
        self.expected_model = None

    def save_model(self):
        (self.root / "compose/home.yml").write_text(yaml.safe_dump(self.model))

    def result(self, args, value=None, code=0):
        return subprocess.CompletedProcess(
            args, code, json.dumps(value).encode() if value is not None else b"", b""
        )

    def docker(self, args, **kwargs):
        self.assertEqual(args[0], "docker")
        if args[1] == "inspect":
            current = copy.deepcopy(self.baseline)
            current["Image"] = self.image
            current["Id"] = "new" if self.image == NEW_ID else "old"
            return self.result(
                args, [current, self.sibling] if len(args) > 3 else [current]
            )
        if args[1:3] == ("ps", "-aq"):
            return subprocess.CompletedProcess(args, 0, b"target sibling", b"")
        if args[1:3] == ("image", "inspect"):
            identifier = NEW_ID if args[3] == NEW else OLD_ID
            return self.result(args, [{"Id": identifier, "RepoDigests": [OLD]}])
        if args[1] == "exec":
            return self.result(
                args, code=int(self.fail_new_health and self.image == NEW_ID)
            )
        self.assertEqual(args[1], "compose")
        template = Path(args[args.index("-f") + 1])
        self.assertEqual(template.stat().st_mode & 0o777, 0o600)
        doc = yaml.safe_load(template.read_text())
        self.assertEqual(set(doc["services"]), {"ramjet"})
        ref = doc["services"]["ramjet"]["image"]
        action = args[args.index("-f") + 2]
        self.calls.append((action, ref))
        if action == "config":
            real = REAL_RUN(args, **kwargs)
            self.assertEqual(real.returncode, 0, "native target Compose must resolve")
            model = json.loads(real.stdout)["services"]["ramjet"]
            if self.expected_model is not None:
                self.assertEqual(
                    {**model, "image": "ppcelery/ramjet:latest"}, self.expected_model
                )
            return real
        self.assertEqual(args[-1], "ramjet")
        if action == "up":
            self.assertIn("--no-deps", args)
            self.assertIn("--pull", args)
            self.assertIn("never", args)
            self.image = NEW_ID if ref == NEW else OLD_ID
        return self.result(args)

    def execute(self):
        with patch.dict(
            os.environ,
            {
                "VPS_RESOLVED_RAMJET_PYTHON_SETTINGS_JSON": json.dumps(SETTINGS),
                "SYNTHETIC_OVERRIDE": "synthetic$$literal",
            },
        ):
            # Old full-stack parsing demonstrably touches a missing unrelated env file.
            full = [
                "docker",
                "compose",
                "-p",
                "vps",
                "--project-directory",
                str(self.root),
                "-f",
                "compose/home.yml",
                "config",
                "--format",
                "json",
            ]
            self.assertNotEqual(REAL_RUN(full, capture_output=True).returncode, 0)
            (self.root / "unrelated-never-read.env").write_text("SYNTHETIC=fixture\n")
            try:
                good = REAL_RUN(full, capture_output=True, check=True)
                self.expected_model = json.loads(good.stdout)["services"]["ramjet"]
            finally:
                (self.root / "unrelated-never-read.env").unlink()
            with (
                patch.object(subprocess, "run", side_effect=self.docker),
                patch("sys.argv", ["-", NEW]),
                patch("time.sleep"),
            ):
                exec(compile(PYTHON, "workflow deploy", "exec"), {})

    def test_only_target_model_resolves_and_immutable_image_is_accepted(self):
        self.execute()
        self.assertEqual(self.calls, [("config", NEW), ("pull", NEW), ("up", NEW)])
        self.assertEqual(self.image, NEW_ID)

    def test_health_failure_restores_exact_old_image(self):
        self.fail_new_health = True
        with self.assertRaises(SystemExit):
            self.execute()
        self.assertEqual(self.calls[-2:], [("config", OLD), ("up", OLD)])
        self.assertEqual(self.image, OLD_ID)

    def test_workflow_resolves_only_target_manifest(self):
        self.assertIn("--env-file=configs/home/ramjet-python/credentials.env", SCRIPT)
        self.assertEqual(SCRIPT.count("--env-file="), 1)
        self.assertNotIn("vps-compose home", SCRIPT)

    def test_new_dependency_fails_before_mutation(self):
        self.model["services"]["ramjet"]["depends_on"] = ["unrelated"]
        self.save_model()
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.calls, [])

    def test_override_drift_fails_before_mutation(self):
        self.baseline["Config"]["Env"][1] = "RAMJET_VALUE_SECRET_KEY=changed"
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.calls, [("config", NEW)])

    def test_live_settings_drift_fails_before_mutation(self):
        self.baseline["Config"]["Env"] = ["RAMJET_SETTINGS_JSON={}"]
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
