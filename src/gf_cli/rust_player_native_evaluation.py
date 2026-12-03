"""Own one admitted Native HPO evaluation child and its closed launch protocol."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from typing import Any, BinaryIO

from gf_common.domain import ContractError, Json, canonical, closed, digest, integer
from gf_common.hpo_checkpoint_evaluation import NATIVE_BATCHED_EVALUATION
from gf_common.hpo_progress import ProgressCallback, observe

_MAX_REQUEST = 16 * 1024**2
_MAX_REPLY_LINE = 65536


def native_evaluation_identity(*, require_saved_audit: bool = False) -> Json:
    """Preflight the actual compatible extension without constructing a GPU service."""
    from gf_training.native_backend import binary_identity, load_native, require_native_eval8_audit

    native = load_native()
    if not callable(getattr(native.PlayerRuntime, "_start_evaluation_pairs", None)):
        raise ContractError("installed Native wheel lacks the evaluation pair scheduler")
    if require_saved_audit:
        require_native_eval8_audit(native)
    return binary_identity(native)


def native_evaluation_admission(config: Any, pair_count: int) -> Json:
    """The charge bounds the single child for its lifetime, including one CUDA context."""
    from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
    from gf_models.rust_player_device import CudaCheckpointProfile, admit_native_evaluation_cuda

    spec = config.hpo_spec
    width = min(config.run.concurrency, pair_count)
    if width > config.server.shared_max_active_games:
        raise ContractError("native evaluation width exceeds Shared TestServer capacity")
    return admit_native_evaluation_cuda(CudaCheckpointProfile(
        config.model.architecture(layout=layout), config.model.inference, layout=layout),
        game_concurrency=width, max_batch_size=spec["runtime"]["max_batch_size"],
        global_bytes=spec["operating"]["managed_cuda_bytes"])


class NativeEvaluationProcess:
    """Keep the real Popen token live unless subordinate cleanup is positively confirmed."""

    def __init__(self, job: Any, *, publication_deadline: float, retirement_deadline: float) -> None:
        self.job = job
        self.publication_deadline = publication_deadline
        self.retirement_deadline = retirement_deadline
        self.process: subprocess.Popen[bytes] | None = None
        self._creation_boundary = threading.Event()
        self._creation_observer_failure: BaseException | None = None
        self._lease: Any = None
        self._retired = False

    def _start(self, *, request: BinaryIO, output: BinaryIO, fds: tuple[int, ...],
               cuda_bytes: int) -> subprocess.Popen[bytes]:
        from gf_simulator_client.performance_diagnostics import external_environment

        self._lease = self.job.ledger.reserve_worker(cuda_bytes)
        self._lease._cleanup_owner = self
        boundary = self._creation_boundary
        try:
            self._lease._creation_started(self, boundary)
        except BaseException as error:
            self._creation_observer_failure = error
            raise
        initial = None
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-m", "gf_cli.rust_player_eval_child"],
                stdin=request, stdout=output, pass_fds=fds,
                env=external_environment(os.environ), start_new_session=True,
            )
        except BaseException as error:
            initial = error
            raise
        finally:
            try:
                self._lease._creation_finished(self, boundary, self.process, initial)
            except BaseException as error:
                self._creation_observer_failure = error
                raise
            finally:
                boundary.set()
            if self.process is None and isinstance(initial, Exception):
                self._lease.cancel_before_spawn()
                self._retired = True
        self._lease.spawned(self.process)
        return self.process

    def require_retired(self) -> None:
        if self._lease is not None and not self._retired:
            raise ContractError("native evaluation child or subordinate resource retirement is unconfirmed")

    def _read(self, output: BinaryIO, offset: int, *, progress: ProgressCallback | None,
              request_sha256: str, expected_games: int, archived: int) -> tuple[int, int, Json | None]:
        raw = os.pread(output.fileno(), _MAX_REPLY_LINE + 1, offset)
        boundary = raw.rfind(b"\n")
        if boundary < 0:
            if len(raw) > _MAX_REPLY_LINE:
                raise ContractError("native evaluation child reply exceeds protocol bound")
            return offset, archived, None
        result = None
        for line in raw[:boundary].splitlines():
            if result is not None:
                raise ContractError("native evaluation child replied after closing its protocol")
            value = json.loads(line)
            if type(value) is not dict or canonical(value).encode() != line:
                raise ContractError("native evaluation child requires canonical reply")
            if value.get("kind") == "progress":
                event = closed(value, {"kind", "archived_games"})
                count = integer(event["archived_games"], archived, expected_games)
                if count % 2:
                    raise ContractError("native evaluation reported an incomplete archived pair")
                archived = count
                observe(progress, {"transient_games": count})
            else:
                result = closed(value, {"kind", "request_sha256", "pid", "cleanup_confirmed",
                                        "manifest_sha256", "descriptor_sha256", "error"})
                if (self.process is None or result["kind"] != "rust-player-evaluation-child-v1"
                        or result["request_sha256"] != request_sha256 or result["pid"] != self.process.pid
                        or result["cleanup_confirmed"] is not True):
                    raise ContractError("native evaluation child cleanup proof does not match its launch")
        return offset + boundary + 1, archived, result

    async def collect(self, projected: Any, plan: Any, data: Any, *, native_identity: Json,
                      progress: ProgressCallback | None = None) -> Json:
        from gf_cli.card_instance import _require_rust_evaluation_storage
        from gf_common.rust_player import (
            LINUX_F_ADD_SEALS,
            LINUX_REQUIRED_LAUNCH_SEALS,
            hex_identity,
        )

        plan.require(projected, gpu_job=self.job)
        _require_rust_evaluation_storage(projected, plan, self.job, data.provider, data)
        neural = data.finalize(deadline=min(plan.execution_deadline, plan.work_deadline))
        data.require()
        assert data.originals is not None
        originals = data.originals.native_descriptors()
        lock_file = self.job._lock.file
        assert lock_file is not None
        lock_fd = lock_file.fileno()
        payload = {"schema_version": 1, "runtime": NATIVE_BATCHED_EVALUATION, "config": projected.effective,
                   "config_sha256": projected.sha256, "inputs": list(projected.inputs), "output": str(plan.output),
                   "linkage": plan.linkage, "bindings": {name: asdict(binding)
                       for name, binding in plan.bindings.items()}, "neural_inputs": neural, "originals": originals,
                   "gpu_lock_fd": lock_fd, "gpu_admission_sha256": digest(self.job._admission),
                   "evaluation_native_identity": native_identity,
                   "execution_deadline": plan.execution_deadline, "publication_deadline": plan.work_deadline,
                   "cleanup_deadline": plan.wall_deadline}
        request_bytes = canonical(payload).encode()
        if len(request_bytes) > _MAX_REQUEST:
            raise ContractError("native evaluation configuration exceeds child protocol limit")
        request_sha = digest(payload)
        admission = native_evaluation_admission(projected.config, len(plan.groups))
        request_fd = os.memfd_create("gf-native-evaluation-request", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        with os.fdopen(request_fd, "w+b") as request, tempfile.TemporaryFile() as output:
            request.write(request_bytes)
            request.flush()
            fcntl.fcntl(request.fileno(), LINUX_F_ADD_SEALS, LINUX_REQUIRED_LAUNCH_SEALS)
            request.seek(0)
            child = self._start(request=request, output=output, fds=(lock_fd, *(row["fd"] for row in originals.values())),
                                cuda_bytes=admission["peak_cuda_bytes"])
            offset = archived = 0
            result = None
            expected_games = 2 * len(plan.groups)
            try:
                while child.poll() is None:
                    if time.monotonic() >= self.publication_deadline:
                        raise TimeoutError("native evaluation child did not retire before its deadline")
                    if result is None:
                        offset, archived, result = self._read(output, offset, progress=progress,
                            request_sha256=request_sha, expected_games=expected_games, archived=archived)
                    await asyncio.sleep(0.1)
            except BaseException as original:
                try:
                    if child.poll() is None:
                        child.send_signal(signal.SIGTERM)
                        await asyncio.to_thread(child.wait, max(0.0, self.retirement_deadline - time.monotonic()))
                    if result is None:
                        offset, archived, result = self._read(output, offset, progress=None,
                            request_sha256=request_sha, expected_games=expected_games, archived=archived)
                    if result is not None and offset == os.fstat(output.fileno()).st_size:
                        self._lease.reaped(child)
                        self._retired = True
                except BaseException as error:  # noqa: BLE001 -- keep the initiating failure.
                    original.add_note("native evaluation child cleanup: " + str(error))
                raise
            if result is None:
                offset, archived, result = self._read(output, offset, progress=progress,
                    request_sha256=request_sha, expected_games=expected_games, archived=archived)
            if result is None or offset != os.fstat(output.fileno()).st_size:
                raise ContractError("native evaluation child exit lacks its exact final settlement reply")
            self._lease.reaped(child)
            self._retired = True
            if child.returncode != 0 or result["error"] is not None:
                raise ContractError(f'native evaluation child failed: {result["error"]}')
            for key in ("manifest_sha256", "descriptor_sha256"):
                hex_identity(result[key])
            if archived != expected_games:
                raise ContractError("native evaluation child did not archive the complete panel")
            return result
