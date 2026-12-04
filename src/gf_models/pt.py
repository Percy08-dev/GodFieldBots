"""Neural payload persistence. Importing the control reader does not import Torch."""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import stat
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import IO, Any, BinaryIO, cast

from gf_common.artifact_hash_policy import verify_hashes_enabled
from gf_common.checkpoint_mirror import active_checkpoint_mirror, file_identity
from gf_common.domain import ContractError, Json, integer
from gf_models.arrays import MAX_ARRAY_BYTES, sha256
from gf_models.sharded_arrays import MAX_MANIFEST_BYTES, _hash, _key

FORMAT = 'torch-weights-only-v1'
MAX_PT_BYTES = 12 * 1024**3
_PREFIXES = {'weights', 'resume', 'rollout'}
_DTYPES = {'float32', 'int64', 'uint8'}
_ZSTD_ROLLOUT = 'rollout.pt.zst'
_ZSTD_WINDOW_LOG = 21
_ZSTD_CHUNK = 128 * 1024  # One zstd block.
# Level-3 stream workspace plus chunk buffers. The decoder also holds one window.
ROLLOUT_ZSTD_ENCODE_BYTES = 4 * 1024**2 + 4 * _ZSTD_CHUNK
_ZSTD_DECODE_BYTES = (1 << _ZSTD_WINDOW_LOG) + 6 * _ZSTD_CHUNK


def _name(prefix: str) -> str:
    if prefix not in _PREFIXES:
        raise ContractError('unsupported neural PT payload kind')
    return f'{prefix}.pt'


def pt_descriptor(metadata: Any, prefix: str, *, max_bytes: int = MAX_PT_BYTES) -> Json:
    if not isinstance(metadata, dict) or metadata.get('format') != FORMAT:
        raise ContractError('unsupported neural persistence; use the original run revision for NPZ artifacts')
    name = _name(prefix)
    fields = {'format', 'file', 'size', 'tensor_bytes', 'sha256'}
    compressed = prefix == 'rollout' and metadata.get('file') == _ZSTD_ROLLOUT
    if compressed:
        fields.add('archive_bytes')
        name = _ZSTD_ROLLOUT
    if set(metadata) != fields or metadata['file'] != name:
        raise ContractError('unexpected neural PT descriptor fields or filename')
    decoded = integer(metadata['tensor_bytes'], 0, max_bytes)
    if compressed:
        integer(metadata['size'], 1, 2**63 - 1)
    integer(pt_archive_bytes(metadata), decoded + 1, decoded + MAX_MANIFEST_BYTES)
    _hash(metadata['sha256'])
    return metadata


def pt_archive_bytes(info: Json) -> int:
    return cast(int, info.get('archive_bytes', info['size']))


def pt_decode_bytes(info: Json) -> int:
    archive = pt_archive_bytes(info)
    tensors = cast(int, info['tensor_bytes'])
    torch_bytes = tensors + 8 * (archive - tensors)
    if info['file'] == _ZSTD_ROLLOUT:
        # Retain the RAM file during Torch acquisition. Decoder buffers are
        # released before Torch constructs its archive inventory and tensors.
        return archive + max(_ZSTD_DECODE_BYTES, torch_bytes)
    return torch_bytes


def payload_files(metadata: Any, prefix: str) -> Json:
    info = pt_descriptor(metadata, prefix)
    return {info['file']: info['sha256']}


def _check_size(info: os.stat_result, metadata: Json) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_size != metadata['size']:
        raise ContractError('neural PT file type or size mismatch')


def inspect_pt(directory: Path, prefix: str, metadata: Any, *, max_bytes: int = MAX_PT_BYTES) -> Json:
    info = pt_descriptor(metadata, prefix, max_bytes=max_bytes)
    if directory.is_symlink():
        raise ContractError('neural PT directory is a symlink')
    try:
        _check_size((directory / info['file']).lstat(), info)
    except FileNotFoundError as exc:
        raise ContractError('missing neural PT payload') from exc
    return info


def _collect_storages(value: Any, storages: dict[int, Any], torch: Any) -> None:
    if isinstance(value, torch.Tensor):
        if value.device.type != 'cpu' or value.layout != torch.strided:
            raise ContractError('neural PT requires dense CPU tensors')
        storage = value.untyped_storage()
        storages[storage._cdata] = storage
    elif isinstance(value, dict):
        for item in value.values():
            _collect_storages(item, storages, torch)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_storages(item, storages, torch)
    elif value is not None and type(value) not in (bool, int, float, str):
        raise ContractError('neural PT requires tensors and primitive containers')


def tensor_storages(payload: Any) -> tuple[Any, ...]:
    import torch

    storages: dict[int, Any] = {}
    _collect_storages(payload, storages, torch)
    return tuple(storages.values())


def tensor_storage_bytes(payload: Any) -> int:
    return sum(storage.nbytes() for storage in tensor_storages(payload))


class _HashingOutput:
    """The pinned Torch ZIP writer writes sequentially to a file-like object."""

    def __init__(self, target: IO[bytes], mirror: Any) -> None:
        self.target, self.mirror = target, mirror
        self.hash = hashlib.sha256()

    def write(self, data: bytes) -> int:
        written = self.target.write(data)
        if written != len(data):
            raise OSError('incomplete neural PT write')
        if self.mirror is not None:
            self.mirror.write(data)
        self.hash.update(data)
        return written

    def flush(self) -> None:
        self.target.flush()


class _ZstdOutput:
    def __init__(self, target: _HashingOutput) -> None:
        from compression import zstd

        self.target = target
        self.archive_bytes = 0
        self.compressor = zstd.ZstdCompressor(options={
            zstd.CompressionParameter.compression_level: 3,
            zstd.CompressionParameter.window_log: _ZSTD_WINDOW_LOG})

    def write(self, data: bytes) -> int:
        view = memoryview(data)
        for start in range(0, len(view), _ZSTD_CHUNK):
            encoded = self.compressor.compress(view[start:start + _ZSTD_CHUNK])
            if encoded:
                self.target.write(encoded)
        self.archive_bytes += len(view)
        return len(view)

    def flush(self) -> None:
        self.target.flush()

    def finish(self) -> None:
        self.target.write(self.compressor.flush())


def save_pt(directory: Path, prefix: str, payload: Any, *,
            identities: dict[str, tuple[int, ...]] | None = None,
            compress: bool = False) -> Json:
    import torch

    name = _name(prefix)
    if compress:
        if prefix != 'rollout':
            raise ContractError('zstd persistence is supported only for neural PT rollouts')
        name = _ZSTD_ROLLOUT
    tensor_bytes = tensor_storage_bytes(payload)
    path = directory / name
    owner = active_checkpoint_mirror() if prefix in {'weights', 'resume'} else None
    stage = owner.stage(directory, staging_bytes=tensor_bytes) if owner is not None and prefix == 'weights' else nullcontext()
    with stage as mirror:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f'.{name}-', delete=False) as temporary:
            staged = Path(temporary.name)
            try:
                stream = _HashingOutput(temporary.file, mirror)
                archive: Json = {}
                if compress:
                    encoder = _ZstdOutput(stream)
                    torch.save(payload, cast('IO[bytes]', encoder))
                    encoder.finish()
                    archive['archive_bytes'] = encoder.archive_bytes
                    del encoder
                else:
                    torch.save(payload, cast('IO[bytes]', stream))
                stream.flush()
                info = pt_descriptor({'format': FORMAT, 'file': name, 'size': temporary.tell(),
                    'tensor_bytes': tensor_bytes, 'sha256': stream.hash.hexdigest(), **archive}, prefix)
                os.fsync(temporary.fileno())
                os.link(staged, path)
                staged.unlink()
            finally:
                staged.unlink(missing_ok=True)
            saved = file_identity(os.fstat(temporary.fileno()))
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            if file_identity(path.lstat()) != saved or saved[2] != info['size']:
                raise ContractError('published neural PT differs from the actual writer inode')
        if mirror is not None:
            mirror.publish(info, saved)
        if owner is not None and prefix == 'resume':
            owner.record_resume(directory, info, saved)
        if identities is not None:
            identities[name] = saved
        return info


@contextmanager
def open_pt(path: Path, metadata: Json) -> Iterator[tuple[BinaryIO, os.stat_result]]:
    if path.parent.is_symlink():
        raise ContractError('neural PT directory is a symlink')
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, 'rb') as source:
            before = os.fstat(source.fileno())
            _check_size(before, metadata)
            yield source, before
            identity = file_identity(before)
            if file_identity(os.fstat(source.fileno())) != identity or file_identity(path.lstat()) != identity:
                raise ContractError('neural PT file changed during acquisition')
    except FileNotFoundError as exc:
        raise ContractError('missing neural PT payload') from exc


def read_pt_stream(source: BinaryIO, metadata: Json, *, _check: Callable[[], None] | None = None) -> Any:
    if metadata['file'] != _ZSTD_ROLLOUT:
        return _read_pt_archive(source, metadata)

    from compression import zstd

    remaining = pt_archive_bytes(metadata)
    fd = os.memfd_create('gf-neural-pt-rollout', os.MFD_CLOEXEC)
    with os.fdopen(fd, 'w+b') as archive:
        with zstd.ZstdFile(source, 'rb', options={
                zstd.DecompressionParameter.window_log_max: _ZSTD_WINDOW_LOG}) as decoded:
            while remaining:
                if _check is not None:
                    _check()
                chunk = decoded.read(min(remaining, _ZSTD_CHUNK))
                if not chunk:
                    break
                archive.write(chunk)
                remaining -= len(chunk)
            if remaining or decoded.read(1):
                raise ContractError('expanded neural PT archive size mismatch')
        del chunk
        archive.seek(0)
        if _check is not None:
            _check()
        return _read_pt_archive(archive, metadata)


def _read_pt_archive(source: BinaryIO, metadata: Json) -> Any:
    import torch

    try:
        # Bound expanded records before Torch opens the weights-only pickle.
        # This is admission for our producer format, not a pickle memory quota.
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            names = {entry.filename for entry in entries}
            if len(names) != len(entries) or any(entry.compress_type != zipfile.ZIP_STORED for entry in entries):
                raise ContractError('invalid neural PT ZIP inventory')
            storage_bytes = sum(entry.file_size for entry in entries if '/data/' in entry.filename)
            if storage_bytes != metadata['tensor_bytes'] or sum(entry.file_size for entry in entries) > pt_archive_bytes(metadata):
                raise ContractError('neural PT ZIP storage size mismatch')
        source.seek(0)
        payload = torch.load(source, weights_only=True, map_location='cpu')
        if tensor_storage_bytes(payload) != metadata['tensor_bytes']:
            raise ContractError('neural PT tensor storage size mismatch')
        return payload
    except (OSError, RuntimeError, pickle.UnpicklingError, ValueError, EOFError, RecursionError, zipfile.BadZipFile) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError('invalid neural PT payload') from exc


def read_pt(directory: Path, prefix: str, metadata: Any, *, verify_hashes: bool | None = None,
            max_bytes: int = MAX_PT_BYTES, deadline: float = math.inf,
            _check: Callable[[], None] | None = None,
            _expected_identity: tuple[int, ...] | None = None) -> Any:
    def check() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError('neural PT acquisition deadline')
        if _check is not None:
            _check()

    info = pt_descriptor(metadata, prefix, max_bytes=max_bytes)
    check()
    path = directory / info['file']
    with open_pt(path, info) as (source, before):
        if _expected_identity is not None and file_identity(before) != _expected_identity:
            raise ContractError('neural PT differs from the retained source inode')
        verify = verify_hashes_enabled() if verify_hashes is None else verify_hashes
        if verify and sha256(path, deadline, _source=source, _check=_check) != info['sha256']:
            raise ContractError('neural PT hash mismatch')
        payload = read_pt_stream(source, info, _check=check)
    check()
    return payload


def read_weights_pt(directory: Path, metadata: Any, *, max_bytes: int = MAX_PT_BYTES,
                    deadline: float = math.inf) -> Any:
    owner = active_checkpoint_mirror()
    if owner is not None:
        descriptor = pt_descriptor(metadata, 'weights', max_bytes=max_bytes)
        mirror = owner.reference(directory, descriptor)
        if mirror is not None:
            return read_pt(mirror.path, 'weights', descriptor,
                max_bytes=max_bytes, deadline=deadline, _expected_identity=mirror.identity)
    return read_pt(directory, 'weights', metadata, max_bytes=max_bytes, deadline=deadline)


def require_live_checkpoint(directory: Path, acknowledgement: Json) -> None:
    owner = active_checkpoint_mirror()
    if owner is None:
        return
    from gf_models.sharded_arrays import read_json
    artifact = acknowledgement.get('artifact', {})
    inference = read_json(directory / 'inference.json', expected_digest=artifact.get('inference_digest'))
    resume = read_json(directory / 'resume.json', expected_digest=artifact.get('resume_digest'))
    weights = pt_descriptor(inference.get('weights'), 'weights')
    state = pt_descriptor(resume.get('state'), 'resume')
    expected = acknowledgement.get('weights', artifact.get('files', {}).get('weights.pt'))
    if (expected != weights['sha256'] or artifact and artifact['files'].get('resume.pt') != state['sha256']):
        raise ContractError('live checkpoint payload descriptors differ from numerical save acknowledgement')
    reference = owner.reference(directory, weights)
    if reference is None or file_identity((reference.path / weights['file']).lstat()) != reference.identity:
        raise ContractError('live weight mirror differs from original saved inode')
    owner.require_saved_resume(directory, state)


def prepare_live_weights(directory: Path, metadata: Any, *, allow_cold_import: bool,
                         deadline: float) -> None:
    owner = active_checkpoint_mirror()
    if owner is None:
        return
    destination = owner.generation(directory)
    if destination is None:
        raise ContractError('live weight receipt escaped the invocation run')
    descriptor = pt_descriptor(metadata, 'weights')
    if destination.exists() or not allow_cold_import:
        owner.reference(directory, descriptor)
        return
    path = directory / descriptor['file']
    hasher = hashlib.sha256() if verify_hashes_enabled() else None
    with owner.stage(directory, staging_bytes=1024**2) as stage:
        assert stage is not None
        with open_pt(path, descriptor) as (source, original):
            while chunk := source.read(1024**2):
                if time.monotonic() >= deadline:
                    raise TimeoutError('live checkpoint mirror cold import deadline')
                stage.write(chunk)
                if hasher is not None:
                    hasher.update(chunk)
            if hasher is not None and hasher.hexdigest() != descriptor['sha256']:
                raise ContractError('cold live checkpoint mirror checksum mismatch')
        stage.publish(descriptor, file_identity(original))


def cpu_tensor(value: Any) -> Any:
    """Copy live model state once; a CUDA-to-CPU transfer already owns its copy."""
    return value.detach().to(device='cpu', copy=value.device.type == 'cpu')


def rollout_pack_bytes(layout: Iterable[tuple[str, int, int]]) -> int:
    # The group slabs add one full tensor copy. Each row adds one referenced
    # name, an integer offset, a shape tuple/list slot, a planning tuple and
    # pickle memo/encoded shape entries. Names already belong to the input.
    return sum(size + 256 + 24 * ndim + len(name.encode()) for name, size, ndim in layout) + 65536


def pack_rollout(arrays: dict[str, Any]) -> list[tuple[Any, list[str], list[int], list[tuple[int, ...]]]]:
    """Each group has one tensor and parallel name/start/shape tables."""
    import numpy as np
    import torch

    groups: dict[tuple[str, int], list[tuple[str, Any]]] = {}
    for name, array in arrays.items():
        _key(name)
        dtype = str(array.dtype)
        if dtype not in _DTYPES or array.ndim > 8 or array.nbytes > MAX_ARRAY_BYTES:
            raise ContractError('unsupported PPO array type or shape')
        groups.setdefault((dtype, array.ndim), []).append((name, array))
    output = []
    for (dtype, _), members in groups.items():
        values = np.empty(sum(array.size for _, array in members), dtype=dtype)
        names, starts, shapes = [], [], []
        offset = 0
        for name, array in members:
            names.append(name)
            starts.append(offset)
            shapes.append(tuple(array.shape))
            np.copyto(values[offset:offset + array.size].reshape(array.shape), array)
            offset += array.size
        output.append((torch.from_numpy(values), names, starts, shapes))
    return output


def unpack_rollout(payload: Any, *, readonly: bool = True) -> dict[str, Any]:
    import numpy as np
    import torch

    if type(payload) is not list or not payload:
        raise ContractError('invalid grouped PPO payload')
    output: dict[str, Any] = {}
    groups = set()
    for group in payload:
        if type(group) is not tuple or len(group) != 4:
            raise ContractError('invalid grouped PPO record')
        slab, names, starts, shapes = group
        if (type(slab) is not torch.Tensor or slab.device.type != 'cpu' or slab.ndim != 1
                or not slab.is_contiguous() or slab.requires_grad
                or not all(type(row) is list for row in (names, starts, shapes))
                or not names or not len(names) == len(starts) == len(shapes)):
            raise ContractError('invalid grouped PPO tensor or tables')
        if type(shapes[0]) is not tuple:
            raise ContractError('invalid grouped PPO dimensions')
        values = slab.numpy()
        if readonly:
            values.flags.writeable = False
        ndim = len(shapes[0])
        key = str(values.dtype), ndim
        if key[0] not in _DTYPES or ndim > 8 or key in groups:
            raise ContractError('invalid or duplicate grouped PPO dtype/dimensions')
        groups.add(key)
        if key[0] == 'float32':
            for start in range(0, values.size, 1024**2):
                if not np.isfinite(values[start:start + 1024**2]).all():
                    raise ContractError('nonfinite grouped PPO tensor')
        offset = 0
        for name, start, shape in zip(names, starts, shapes, strict=True):
            _key(name)
            if (name in output or type(start) is not int or start != offset or type(shape) is not tuple
                    or len(shape) != ndim or any(type(axis) is not int or not 0 <= axis <= MAX_ARRAY_BYTES for axis in shape)):
                raise ContractError('invalid grouped PPO array span')
            length = math.prod(shape)
            if length > values.size - offset or length * values.itemsize > MAX_ARRAY_BYTES:
                raise ContractError('grouped PPO array span exceeds storage')
            output[name] = values[offset:offset + length].reshape(shape)
            offset += length
        if offset != values.size:
            raise ContractError('unclaimed grouped PPO storage elements')
    return output
