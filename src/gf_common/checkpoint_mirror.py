"""Invocation-local tmpfs custody for a legacy learner's live weights."""
from __future__ import annotations

import json
import mmap
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from gf_common.domain import ContractError, Json, canonical, closed, integer

_ENV = 'GFB_CHECKPOINT_MIRROR'
_KEYS = {'directory', 'run', 'identity', 'limit'}
_RECEIPT_BYTES = 16 * 1024
_ACTIVE: ContextVar[CheckpointMirror | None] = ContextVar('checkpoint_mirror', default=None)


def _pages(size: int) -> int:
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def file_identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _receipt(path: Path, *, include_mirror: bool) -> Json:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, 'rb') as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= _RECEIPT_BYTES:
                raise ContractError('invalid live checkpoint mirror receipt size or type')
            raw = source.read(before.st_size + 1)
            if (len(raw) != before.st_size or file_identity(os.fstat(source.fileno())) != file_identity(before)
                    or file_identity(path.lstat()) != file_identity(before)):
                raise ContractError('live checkpoint mirror receipt changed during acquisition')
        keys = {'run', 'generation', 'descriptor', 'durable'} | ({'mirror'} if include_mirror else set())
        value = closed(json.loads(raw), keys)
        if (canonical(value) + '\n').encode() != raw:
            raise ContractError('live checkpoint mirror receipt must be canonical')
        return value
    except FileNotFoundError as exc:
        raise ContractError('live committed weights are missing from the invocation checkpoint mirror') from exc
    except json.JSONDecodeError as exc:
        raise ContractError('invalid live checkpoint mirror receipt') from exc


@dataclass(frozen=True)
class MirrorLocation:
    path: Path
    identity: tuple[int, ...]


class CheckpointMirror:
    def __init__(self, directory: Path, run: Path, identity: tuple[int, ...], limit: int) -> None:
        self.directory, self.run, self.identity, self.limit = directory, run, identity, limit
        self.quarantine = self._closed = False
        self._require()

    def _require(self) -> None:
        info = self.directory.lstat()
        if (self._closed or not self.directory.is_absolute() or not self.run.is_absolute() or not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid() or info.st_mode & 0o077
                or (info.st_dev, info.st_ino) != self.identity):
            raise ContractError('live checkpoint mirror differs from the invocation owner')

    def generation(self, directory: Path) -> Path | None:
        if directory.parent != self.run / 'artifacts':
            return None
        if len(directory.name) != 6 or not directory.name.isascii() or not directory.name.isdecimal():
            raise ContractError('live weight checkpoint requires the exact generation directory')
        self._require()
        return self.directory / directory.name

    def reference(self, directory: Path, descriptor: Json) -> MirrorLocation | None:
        destination = self.generation(directory)
        if destination is None:
            return None
        receipt = self._check_receipt(directory, destination / 'receipt.json', descriptor, include_mirror=True)
        identity = receipt['mirror']
        if type(identity) is not list or len(identity) != 5:
            raise ContractError('invalid live checkpoint mirror file identity')
        return MirrorLocation(destination, tuple(integer(item) for item in identity))

    def _check_receipt(self, directory: Path, path: Path, descriptor: Json, *, include_mirror: bool) -> Json:
        receipt = _receipt(path, include_mirror=include_mirror)
        durable = receipt['durable']
        if (receipt['run'] != str(self.run) or receipt['generation'] != directory.name
                or canonical(receipt['descriptor']) != canonical(descriptor)
                or type(durable) is not list or len(durable) != 5
                or tuple(durable) != file_identity((directory / descriptor['file']).lstat())):
            raise ContractError('live checkpoint mirror differs from the completed generation')
        return receipt

    def record_resume(self, directory: Path, descriptor: Json, identity: tuple[int, ...]) -> None:
        destination = self.generation(directory)
        if destination is not None:
            # Only the weights have a RAM copy. The small resume receipt binds
            # the completed writer's exact durable inode to the same generation.
            if not (destination / 'receipt.json').is_file():
                raise ContractError('resume receipt requires a completed live weight mirror')
            value = {'run': str(self.run), 'generation': directory.name, 'descriptor': descriptor, 'durable': identity}
            pending = destination / 'pending-resume.json'
            with pending.open('x') as output:
                output.write(canonical(value) + '\n')
            pending.rename(destination / 'resume-receipt.json')

    def require_saved_resume(self, directory: Path, descriptor: Json) -> None:
        destination = self.generation(directory)
        if destination is None:
            raise ContractError('resume checkpoint escaped the invocation mirror')
        self._check_receipt(directory, destination / 'resume-receipt.json', descriptor, include_mirror=False)

    @contextmanager
    def stage(self, directory: Path, *, staging_bytes: int) -> Iterator[_MirrorStage | None]:
        destination = self.generation(directory)
        if destination is None:
            yield None
            return
        occupied = sum(_pages(file.stat().st_size) for file in self.directory.glob('*/*') if file.is_file())
        remaining = self.limit - occupied - staging_bytes - 2 * mmap.PAGESIZE
        if remaining <= 0:
            raise ContractError('live checkpoint mirror and CPU staging exceed memory allowance')
        destination.mkdir(mode=0o700)
        pending = destination / 'pending.pt'
        try:
            with pending.open('xb') as stream:
                yield _MirrorStage(self, directory, destination, stream, remaining)
        except BaseException:
            # No receipt or valid generation survives interrupted mirror publication.
            shutil.rmtree(destination)
            raise

    def retain(self, generations: set[int]) -> None:
        self._require()
        live = {f'{number:06}' for number in generations}
        for path in self.directory.iterdir():
            if path.name not in live:
                shutil.rmtree(path)

    def close(self) -> None:
        if not self._closed and not self.quarantine:
            self._require()
            shutil.rmtree(self.directory)
            self._closed = True

    def environment(self) -> dict[str, str]:
        self._require()
        return {_ENV: canonical({'directory': str(self.directory), 'run': str(self.run),
            'identity': self.identity, 'limit': self.limit})}


class _MirrorStage:
    def __init__(self, owner: CheckpointMirror, directory: Path, destination: Path,
                 stream: BinaryIO, remaining: int) -> None:
        self.owner, self.directory, self.destination = owner, directory, destination
        self.stream, self.remaining, self.bytes = stream, remaining, 0

    def write(self, chunk: bytes) -> None:
        prospective = self.bytes + len(chunk)
        if _pages(prospective) > self.remaining:
            raise ContractError('live checkpoint mirror exceeds its memory allowance')
        if self.stream.write(chunk) != len(chunk):
            raise OSError('incomplete live checkpoint mirror write')
        self.bytes = prospective

    def publish(self, descriptor: Json, durable: tuple[int, ...]) -> None:
        if self.bytes != descriptor['size'] or durable[2] != descriptor['size']:
            raise ContractError('live checkpoint mirror differs from durable writer size')
        self.owner._require()
        self.stream.flush()
        target = self.destination / descriptor['file']
        (self.destination / 'pending.pt').rename(target)
        identity = file_identity(os.fstat(self.stream.fileno()))
        if file_identity(target.lstat()) != identity:
            raise ContractError('published live checkpoint mirror differs from its writer inode')
        receipt = {'run': str(self.owner.run), 'generation': self.directory.name,
            'descriptor': descriptor, 'durable': durable, 'mirror': identity}
        with (self.destination / 'pending.json').open('x') as output:
            output.write(canonical(receipt) + '\n')
        (self.destination / 'pending.json').rename(self.destination / 'receipt.json')


def active_checkpoint_mirror() -> CheckpointMirror | None:
    return _ACTIVE.get()


def checkpoint_mirror_environment() -> dict[str, str]:
    owner = _ACTIVE.get()
    return {} if owner is None else owner.environment()


def install_child_checkpoint_mirror(environment: Mapping[str, str] = os.environ) -> None:
    """Consume the explicit grant in a sanitized learner or participant launch."""
    encoded = environment.get(_ENV)
    if encoded is None:
        return
    value = closed(json.loads(encoded), _KEYS)
    if type(value['identity']) is not list or len(value['identity']) != 2:
        raise ContractError('invalid live checkpoint mirror directory identity')
    identity = tuple(integer(item) for item in value['identity'])
    _ACTIVE.set(CheckpointMirror(Path(value['directory']), Path(value['run']), identity, integer(value['limit'], 1)))


@contextmanager
def own_checkpoint_mirror(run: Path, *, limit: int) -> Iterator[CheckpointMirror]:
    # The project already requires Linux for owned neural workers. /dev/shm is
    # the host's tmpfs and keeps the mirror outside the persistent run inventory.
    directory = Path(tempfile.mkdtemp(prefix='gfb-ppo-', dir='/dev/shm'))
    info = directory.lstat()
    owner = CheckpointMirror(directory, run, (info.st_dev, info.st_ino), limit)
    token = _ACTIVE.set(owner)
    try:
        yield owner
    finally:
        _ACTIVE.reset(token)
        owner.close()
