"""Workarounds for third-party import side effects."""

import importlib
import sys


def import_st_ito_utils():
    """Import ``st_ito.utils`` safely.

    ``st_ito.utils`` imports ``laion_clap``, which parses ``sys.argv`` with its
    own argparse parser at import time and exits on unknown flags. Hide our
    CLI arguments while importing.
    """
    saved = sys.argv
    sys.argv = saved[:1]
    try:
        return importlib.import_module("st_ito.utils")
    finally:
        sys.argv = saved
