"""Behavioral checks for the real Ramjet logging entry point, without application credentials."""

import importlib.util
import io
import logging
import pathlib
import sys
import types
import unittest
from unittest.mock import patch


class Capture(logging.Handler):
    """Retain actual logging records after all earlier configured handlers."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


class LoggingRelayTests(unittest.TestCase):
    def setUp(self):
        self.name = f"ramjet.relay-test.{self._testMethodName}"
        self.log = logging.Logger(self.name)
        self.output = io.StringIO()
        console = logging.StreamHandler(self.output)
        console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        self.log.addHandler(console)
        self.submissions = []
        self.factory_calls = []

        def setup_logger(name):
            self.factory_calls.append(name)
            return self.log

        def submit(fn):
            self.submissions.append(fn)

        # Replace only the application module boundaries. The target implementation
        # is loaded from its actual source and uses real Python logging and queues.
        modules = {
            "kipp": types.ModuleType("kipp"),
            "kipp.options": types.SimpleNamespace(opt=types.SimpleNamespace()),
            "kipp.utils": types.SimpleNamespace(setup_logger=setup_logger),
            "ramjet": types.ModuleType("ramjet"),
            "ramjet.engines": types.SimpleNamespace(
                thread_executor=types.SimpleNamespace(submit=submit)
            ),
            "ramjet.settings": types.SimpleNamespace(LOG_NAME=self.name),
        }
        path = pathlib.Path(__file__).resolve().parents[1] / "ramjet/utils/log.py"
        spec = importlib.util.spec_from_file_location("relay_target", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        self.module = module
        self.capture = Capture()
        self.log.addHandler(self.capture)

    def tearDown(self):
        for handler in self.log.handlers[:]:
            # Legacy baseline can create a multiprocessing.Queue; clean only
            # that isolated fixture even when its assertions fail.
            queue = getattr(handler, "queue", None)
            if queue is not None:
                queue.cancel_join_thread()
                queue.close()
            handler.close()
            self.log.removeHandler(handler)

    def test_public_logging_entry_does_not_start_a_discarding_relay(self):
        self.assertIs(self.module.logger, self.log)
        self.assertEqual(self.factory_calls, [self.name])
        self.assertEqual(self.log.level, logging.INFO)
        self.log.info("synthetic operational event")
        self.log.debug("must stay filtered")
        self.assertIn("INFO synthetic operational event", self.output.getvalue())
        self.assertNotIn("must stay filtered", self.output.getvalue())
        self.assertEqual(len(self.capture.records), 1)
        self.assertEqual(self.submissions, [])
        self.assertEqual(len(self.log.handlers), 2)

    def test_exception_record_is_not_mutated_before_other_handlers(self):
        try:
            raise ValueError("synthetic exception")
        except ValueError:
            self.log.exception("operation failed")
        self.assertIn("ValueError: synthetic exception", self.output.getvalue())
        self.assertEqual(len(self.capture.records), 1)
        record = self.capture.records[0]
        self.assertIsNotNone(record.exc_info)
        self.assertIs(record.exc_info[0], ValueError)


if __name__ == "__main__":
    unittest.main()
