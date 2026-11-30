"""Selection and transport of the neural payload verification policy."""

from __future__ import annotations

import os
from argparse import ArgumentParser
from collections.abc import Iterator
from contextlib import contextmanager

VERIFY_HASHES_ENV = "GFB_VERIFY_HASHES"


def verify_hashes_enabled() -> bool:
    return os.environ.get(VERIFY_HASHES_ENV) == "1"


def hash_verification_environment() -> dict[str, str]:
    return {VERIFY_HASHES_ENV: "1" if verify_hashes_enabled() else "0"}


def hash_verification_record() -> dict[str, str]:
    return {"pt_hash_verification": "enabled" if verify_hashes_enabled() else "omitted"}


def add_verify_hashes(parser: ArgumentParser) -> None:
    parser.add_argument("--verify-hashes", action="store_true",
                        help="Verify neural PT payload SHA-256 before use")


@contextmanager
def hash_verification(enabled: bool) -> Iterator[None]:
    previous = os.environ.get(VERIFY_HASHES_ENV)
    os.environ[VERIFY_HASHES_ENV] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(VERIFY_HASHES_ENV, None)
        else:
            os.environ[VERIFY_HASHES_ENV] = previous
