"""Configure Ramjet's process-local application logger."""

import logging

from kipp.utils import setup_logger

from ramjet.settings import LOG_NAME


def setup_log():
    """Return the existing console logger without a second discarding relay."""
    configured_logger = setup_logger(LOG_NAME)
    configured_logger.setLevel(logging.INFO)
    return configured_logger


logger = setup_log()
