"""
File: src/logger.py
Purpose: Centralized logging to stdout and logs/ats_pipeline.log.
"""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE_PATH = LOG_DIR / "ats_pipeline.log"


def get_logger(module_name: str) -> logging.Logger:
    """Creates and returns a configured Logger instance."""
    logger = logging.getLogger(module_name)

    if not logger.handlers:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        logger.setLevel(logging.INFO)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        logger.propagate = False

    return logger
