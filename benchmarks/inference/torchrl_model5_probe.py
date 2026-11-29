"""Disposable probes of the pinned official TorchRL inference API."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import monotonic, monotonic_ns, perf_counter, thread_time_ns
from unittest.mock import patch

import numpy as np
import tensordict
import torch
import torchrl
from tensordict import NonTensorData, TensorDict, lazy_stack
from torchrl.modules.inference_server import (
    InferenceServer,
    InferenceServerConfig,
    InferenceTransport,
    ProcessInferenceServer,
    ProcessSlotTransport,
    SharedMemoryTransport,
    ThreadingTransport,
)

REPLAY_ROOT = Path("/mnt/gf_data/model5-native-replay-20261129")


class EnvelopeService:
    """Only the evaluate call crosses the in-process TorchRL interface."""

    def __init__(self, service):
        self.service = service
        self.server = InferenceServer(
            model=self.score,
            transport=ThreadingTransport(),
            server_config=InferenceServerConfig(
                max_batch_size=1, min_batch_size=1, timeout=0.001, collect_stats=True
            ),
            policy_version_key=None,
        )
        self.client = self.server.client()
        self.hop_seconds = 0.0
        self.evaluation_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.service, name)

    def score(self, packets):
        started = perf_counter()
        result = self.service.evaluate_sequence(packets[0]["packet"])
        self.evaluation_seconds += perf_counter() - started
        return TensorDict({"packet": NonTensorData(result)}, batch_size=[]).unsqueeze(0)

    def evaluate_sequence(self, batch):
        started = perf_counter()
        packet = TensorDict({"packet": NonTensorData(batch)}, batch_size=[])
        result = self.client.submit(packet).result(timeout=15)["packet"]
        self.hop_seconds += perf_counter() - started
        return result

    def reset_metrics(self):
        self.server.stats(reset=True)
        self.hop_seconds = 0.0
        self.evaluation_seconds = 0.0


def check_capture(capture, joined):
    expected_files = {
        "native_tape_sha256": capture / "native-requests.jsonl",
        "python_operands_sha256": capture / "live-trace" / "fixed-inputs.bin",
        "python_schedule_sha256": capture / "live-trace" / "fixed-schedule.json",
    }
    actual = {}
    for key, path in expected_files.items():
        with path.open("rb") as stream:
            actual[key] = file_digest(stream, "sha256").hexdigest()
        if key in joined:
            assert actual[key] == joined[key], path
        else:
            assert key == "python_schedule_sha256", path
    return actual


def environment(device):
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torchrl": torchrl.__version__,
        "tensordict": tensordict.__version__,
        "torch_cuda": torch.version.cuda,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
    }


def load_replay(capture, replay_root):
    sys.path.insert(0, str(replay_root))
    import bench_replay as replay

    native = capture / "native-requests.jsonl"
    summary = replay.read(capture / "summary.json")
    joined = replay.read(capture / "source-join.json")
    tape_hashes = check_capture(capture, joined)
    requests = summary["decisions"]
    games = summary["games"]
    checkpoint = next(record for record in replay.each(native) if record.get("kind") == "batch")[
        "rows"
    ][0]["identity"]["checkpoint"]
    replay.require_resolved_namespace()
    _, learner, service, geometry, header = replay.make_service(capture, summary, checkpoint)
    geometry["scheduled_sequence_seats"] = joined.get("scheduled_sequence_seats", 2 * games)
    batches, expected = replay.source_batches(native, requests, verify=True)
    mapping, tape = replay.a_schedule(capture, batches)
    expected_groups = len(replay.exact_geometry(capture / "live-trace" / "fixed-schedule.json"))
    return (
        replay,
        service,
        learner,
        geometry,
        header,
        mapping,
        tape,
        expected,
        expected_groups,
        tape_hashes,
        requests,
        games,
        checkpoint,
        len(batches),
    )


def run_envelope(capture, replay_root, repeats):
    (
        replay,
        service,
        learner,
        geometry,
        header,
        mapping,
        tape,
        expected,
        expected_groups,
        tape_hashes,
        requests,
        games,
        checkpoint,
        native_batches,
    ) = load_replay(capture, replay_root)
    envelope = EnvelopeService(service)

    def replay_once(mode, schedule, verify=False):
        target = service if mode == "direct" else envelope
        timing_before = target.timings.copy()
        if mode == "envelope":
            envelope.reset_metrics()
        result = replay.run_a(
            torch, target, geometry, schedule, expected, checkpoint, games, verify=verify
        )
        result["mode"] = mode
        result["decisions_per_second"] = result["requests"] / result["seconds"]
        result["host_stages_seconds"] = {
            stage: seconds - timing_before[stage] for stage, seconds in target.timings.items()
        }
        if mode == "envelope":
            result["torchrl"] = envelope.server.stats()
            result["envelope_seconds"] = envelope.hop_seconds
            result["model_callback_seconds"] = envelope.evaluation_seconds
            result["envelope_non_callback_seconds"] = (
                envelope.hop_seconds - envelope.evaluation_seconds
            )
        return result

    rows = {"direct": [], "envelope": []}
    proof = {}
    with envelope.server, ThreadPoolExecutor(max_workers=1) as direct_worker:
        worker = envelope.server._worker

        def run(mode, schedule, verify=False):
            if mode == "direct":
                return direct_worker.submit(replay_once, mode, schedule, verify).result()
            return replay_once(mode, schedule, verify)

        for mode in rows:
            run(mode, tape[:20])
            proof[mode] = run(mode, tape, verify=True)
            assert proof[mode]["inference"]["batched_groups"] == expected_groups
            assert proof[mode]["parity"]["checked"] == requests

        for index in range(repeats):
            order = ("direct", "envelope") if index % 2 == 0 else ("envelope", "direct")
            for mode in order:
                result = run(mode, tape)
                assert result["inference"]["batched_groups"] == expected_groups
                assert result["requests"] == requests
                rows[mode].append(result)

    assert worker is not None and not worker.is_alive()
    del tape
    mapping.close()
    del learner
    replay.require_resolved_namespace()
    return {
        "scope": "preformed-batch envelope component, no Native ingress or live actors",
        "environment": environment("cuda:0"),
        "capture": str(capture),
        "tape_hashes": tape_hashes,
        "checkpoint": checkpoint,
        "weights_sha256": header["sha256"],
        "requests": requests,
        "expected_groups": expected_groups,
        "native_batches": native_batches,
        "proof": proof,
        "samples": rows,
        "median_decisions_per_second": {
            mode: median(test["decisions_per_second"] for test in samples)
            for mode, samples in rows.items()
        },
        "median_envelope_non_callback_seconds": median(
            test["envelope_non_callback_seconds"] for test in rows["envelope"]
        ),
    }


def dynamic_once(replay, service, geometry, checkpoint, games, schedule, expected=None):
    # Traverse only the original per-game ordered decision sequence. Recording
    # inter-game order is intentionally replaced by saturated scheduling.
    queues = {}
    for _, batch in schedule:
        for key, payload, seed, recorded_before in batch:
            queues.setdefault(key[:3], deque()).append((key, payload, seed, recorded_before))
    request_count = sum(len(rows) for rows in queues.values())
    outstanding_rows = {game: len(rows) for game, rows in queues.items()}
    rng = {}
    batch_id = 0

    def score(packets):
        nonlocal batch_id
        items = [item["packet"] for item in packets.unbind(0)]
        rows = []
        before = []
        for key, payload, seed in items:
            current = rng.get(key[:5])
            before.append(current)
            rows.append(dict(payload, rng_state=current, sampling_seed=seed))
        answers, staged = service.evaluate_sequence(
            {"runtime": service.runtime, "batch_id": batch_id, "rows": rows}
        )
        batch_id += 1
        # All rows on the sealed tape were accepted. This settles replay
        # sequence state before the official future allows a later request.
        service.accept_sequence(staged, [True] * len(rows))
        replies = []
        for (key, _, _), current, answer in zip(items, before, answers, strict=True):
            assert replay.identity(json.loads(answer["identity"])) == key
            rng[key[:5]] = answer["next_state"]
            game = key[:3]
            outstanding_rows[game] -= 1
            if outstanding_rows[game] == 0:
                service.retire_sequence_game(game)
            replies.append(
                TensorDict({"reply": NonTensorData((key, current, answer))}, batch_size=[])
            )
        return lazy_stack(replies, dim=0)

    config = InferenceServerConfig(
        max_batch_size=32, min_batch_size=32, timeout=0.001, collect_stats=True
    )
    server = InferenceServer(
        model=score,
        transport=ThreadingTransport(),
        server_config=config,
        collate_fn=lazy_stack,
        policy_version_key=None,
    )
    client = server.client()
    replay.setup_sequence(service, geometry, checkpoint, games)
    timing_before = service.timings.copy()
    max_log = max_value = 0.0
    processed = 0
    inflight = {}

    def submit(game):
        key, payload, seed, recorded_before = queues[game].popleft()
        request = TensorDict({"packet": NonTensorData((key, payload, seed))}, batch_size=[])
        inflight[client.submit(request)] = (key, recorded_before)

    with server:
        worker = server._worker
        started = perf_counter()
        for game in queues:
            submit(game)
        while inflight:
            done, _ = wait(inflight, timeout=15, return_when=FIRST_COMPLETED)
            assert done, "TorchRL dynamic replay timed out"
            for future in done:
                key, recorded_before = inflight.pop(future)
                actual_key, before, answer = future.result()["reply"]
                assert actual_key == key
                if expected is not None:
                    oracle = expected[key]
                    assert before == (
                        bytes(recorded_before) if recorded_before is not None else None
                    )
                    assert answer["sample"] == oracle["sample"]
                    assert answer["next_state"] == bytes(oracle["next_state"])
                    logs = np.asarray(oracle["logs"], dtype=np.float32)
                    np.testing.assert_allclose(answer["logs"], logs, atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(
                        answer["value"], oracle["value"], atol=1e-5, rtol=1e-5
                    )
                    max_log = max(max_log, float(np.max(np.abs(answer["logs"] - logs))))
                    max_value = max(max_value, abs(answer["value"] - oracle["value"]))
                if queues[key[:3]]:
                    submit(key[:3])
                processed += 1
        seconds = perf_counter() - started
        stats = server.stats()
    assert worker is not None and not worker.is_alive()
    inference = service.end_collection_metrics()
    assert processed == request_count == inference["useful_rows"] == stats["requests"]
    assert not any(outstanding_rows.values()) and not service._sequence.seats
    service.end_collection()
    return {
        "requests": processed,
        "seconds": seconds,
        "decisions_per_second": processed / seconds,
        "torchrl": stats,
        "inference": inference,
        "host_stages_seconds": {
            stage: seconds - timing_before[stage] for stage, seconds in service.timings.items()
        },
        "parity": {
            "checked": processed,
            "max_logprob_abs": max_log,
            "max_value_abs": max_value,
            "rng_and_action_exact": True,
        }
        if expected is not None
        else None,
    }


def run_dynamic(capture, replay_root, repeats):
    (
        replay,
        service,
        learner,
        geometry,
        header,
        mapping,
        tape,
        expected,
        expected_groups,
        tape_hashes,
        requests,
        games,
        checkpoint,
        native_batches,
    ) = load_replay(capture, replay_root)
    run = partial(dynamic_once, replay, service, geometry, checkpoint, games)
    run(tape[:20])
    proof = run(tape, expected)
    assert proof["parity"]["checked"] == requests
    samples = [run(tape) for _ in range(repeats)]
    del tape
    mapping.close()
    del learner
    replay.require_resolved_namespace()
    return {
        "scope": "per-row saturated TorchRL component, ordering within each game, no Rust ingress or live actors",
        "environment": environment("cuda:0"),
        "capture": str(capture),
        "tape_hashes": tape_hashes,
        "checkpoint": checkpoint,
        "weights_sha256": header["sha256"],
        "requests": requests,
        "recorded_groups": expected_groups,
        "recorded_native_batches": native_batches,
        "proof": proof,
        "samples": samples,
        "median_decisions_per_second": median(test["decisions_per_second"] for test in samples),
    }


class NativeReplayTransport(InferenceTransport):
    """Let official TorchRL consume the sole existing Rust replay queue."""

    def __init__(self, runtime, stop):
        self.runtime = runtime
        self.service = runtime.service
        self.dispatcher = runtime.dispatcher
        self.trace = runtime._live_trace
        self.stop = stop
        self.staged = None
        self.routes = []

    def submit(self, _):
        raise RuntimeError("Native actors submit through their own dispatcher")

    def _failed(self, error):
        self.stop.set()
        with self.runtime._settled:
            if self.runtime._service_error is not None:
                return
            self.runtime._service_error = f"{type(error).__name__}: {error}"
        self.service.calls["failures"] += 1
        self.runtime._native.cancel_inference("TorchRL replay transport failed")

    def _finish_routes(self):
        with self.runtime._settled:
            for route in self.routes:
                self.runtime._active_routes[route] -= 1
                if not self.runtime._active_routes[route]:
                    del self.runtime._active_routes[route]
            self.routes = []
            self.runtime._settled.notify_all()

    def wait_for_work(self, timeout):
        deadline = monotonic() + timeout
        try:
            while not self.stop.is_set() and self.staged is None:
                traced = self.trace is not None and self.trace.active
                wait_start = monotonic_ns() if traced else 0
                at = perf_counter()
                try:
                    self.service.calls["next_batch"] += 1
                    batch = self.dispatcher.next_work(deadline)
                except TimeoutError:
                    return
                except RuntimeError as error:
                    if (
                        self.runtime._closing.is_set()
                        and str(error) == "native preparation ownership is closed"
                    ):
                        self.stop.set()
                        return
                    raise
                finally:
                    self.service.timings["native_wait"] += perf_counter() - at
                if "retirement" in batch:
                    ticket, route = batch["retirement"]
                    if traced:
                        started, cpu = monotonic_ns(), thread_time_ns()
                        self.trace.record(
                            "service_wait_retire", wait_start, end=started, game=route[2]
                        )
                    self.service.retire_sequence_game(route)
                    self.dispatcher.ack_retirement(ticket)
                    if traced:
                        self.trace.record(
                            "service_retire",
                            started,
                            cpu_ns=thread_time_ns() - cpu,
                            game=route[2],
                            ticket=ticket,
                        )
                        self.trace.retire()
                    continue

                if traced:
                    self.trace.record(
                        "service_next_work",
                        wait_start,
                        batch_id=batch["batch_id"],
                        rows=len(batch["rows"]),
                    )
                routes = []
                for row in batch["rows"]:
                    identity = json.loads(row["identity"])
                    routes.append((identity["run"], identity["trial"], identity["game"]))
                with self.runtime._settled:
                    for route in routes:
                        active = self.runtime._active_routes
                        active[route] = active.get(route, 0) + 1
                    self.routes = routes
                self.staged = (batch, traced)
        except BaseException as error:
            self._failed(error)
            self._finish_routes()
            raise

    def drain(self, max_items):
        if self.staged is None or max_items < 1:
            return [], []
        callback, self.staged = self.staged, None
        batch, _ = callback
        try:
            return [TensorDict({"packet": NonTensorData(batch)}, batch_size=[])], [callback]
        except BaseException as error:
            self._failed(error)
            self._finish_routes()
            raise

    def score(self, packets):
        result = self.service.evaluate_sequence(packets[0]["packet"])
        return TensorDict({"packet": NonTensorData(result)}, batch_size=[]).unsqueeze(0)

    def resolve(self, callback, result):
        batch, traced = callback
        answers, pending = result["packet"]
        at = perf_counter()
        try:
            if traced:
                started, cpu = monotonic_ns(), thread_time_ns()
            self.service.calls["submit_results"] += 1
            accepted = self.dispatcher.submit_rows(batch["batch_id"], answers)
            delivered = sum(accepted)
            if traced:
                self.trace.record(
                    "service_submit",
                    started,
                    cpu_ns=thread_time_ns() - cpu,
                    batch_id=batch["batch_id"],
                    accepted=delivered,
                    rows=len(answers),
                )
                started, cpu = monotonic_ns(), thread_time_ns()
            self.service.accept_sequence(pending, accepted)
            if traced:
                self.trace.record(
                    "service_accept",
                    started,
                    cpu_ns=thread_time_ns() - cpu,
                    batch_id=batch["batch_id"],
                )
                self.trace.settle_inputs(batch["rows"], accepted)
            self.service.calls["accepted"] += delivered
            self.service.calls["expired"] += len(answers) - delivered
        except BaseException as error:
            self._failed(error)
            raise
        finally:
            self.service.timings["native_submit"] += perf_counter() - at
            self._finish_routes()

    def resolve_exception(self, _callback, error):
        try:
            self._failed(error)
        finally:
            self._finish_routes()


def run_native_bridge(capture, replay_root, output, native_mode, verify, profile):
    sys.path.insert(0, str(replay_root))
    import bench_replay as replay

    def serve(runtime):
        stop = threading.Event()
        transport = NativeReplayTransport(runtime, stop)
        try:
            server = InferenceServer(
                model=transport.score,
                transport=transport,
                shutdown_event=stop,
                server_config=InferenceServerConfig(
                    max_batch_size=1, min_batch_size=1, timeout=0.05, collect_stats=verify
                ),
                policy_version_key=None,
            )
            with server:
                original_worker = server._worker
                original_worker.join()
                if not stop.is_set():
                    raise RuntimeError("TorchRL worker exited before Native closed the queue")
            metadata = {
                "scope": "Native replay, exact original FIFO and Native result acceptance",
                "environment": environment("cuda:0"),
                "native_mode": native_mode,
                "configuration": {"max_batch": 1, "min_batch": 1, "poll_timeout_seconds": 0.05},
                "statistics_enabled": verify,
                "profile_enabled": profile,
                "server_stats": server.stats() if verify else None,
                "original_worker_joined": not original_worker.is_alive(),
            }
            with (output / "torchrl-bridge.json").open("x") as stream:
                json.dump(metadata, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except BaseException as error:  # noqa: BLE001 - report every worker exit to Native.
            transport._failed(error)
        finally:
            if transport.trace is not None:
                try:
                    transport.trace.finish()
                except BaseException as error:  # noqa: BLE001 - report failed trace settlement.
                    transport._failed(error)

    argv = [str(replay_root / "bench_replay.py"), str(capture), str(output), native_mode]
    if verify:
        argv += ["--verify", "--trace", "--record-output"]
    if profile:
        argv += ["--profile"]
    # Borrow the isolated replay harness and replace just its Python service
    # entry point. This process never invokes a live simulation or source writer.
    with patch.object(replay.RustPlayerRuntime, "_serve", serve), patch.object(sys, "argv", argv):
        replay.main()
    if verify:
        import verify_native

        verify_native.main(capture, output, native_mode)


class FixedSpecPolicy(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.register_buffer("offset", torch.tensor(7.0, device=device))

    def forward(self, batch):
        values = batch["values"]
        assert values.device == self.offset.device
        logits = values + self.offset
        return TensorDict(
            {"logits": logits, "total": logits.sum(dim=-1)}, batch_size=batch.batch_size
        )


def fixed_slot_smoke(kind, device, waves):
    transport_class = {
        "shared_memory": SharedMemoryTransport,
        "process_slot": ProcessSlotTransport,
    }[kind]
    num_clients, width = 8, 64
    request_spec = TensorDict({"values": torch.zeros(width)}, batch_size=[])
    response_spec = TensorDict(
        {"logits": torch.zeros(width), "total": torch.zeros(())}, batch_size=[]
    )
    transport = transport_class(request_spec, response_spec, num_slots=num_clients)
    server = InferenceServer(
        policy_factory=partial(FixedSpecPolicy, device),
        transport=transport,
        service_backend="process",
        policy_device=device,
        output_device="cpu",
        max_batch_size=num_clients,
        min_batch_size=num_clients,
        timeout=0.25,
        collect_stats=True,
        policy_version_key=None,
        service_backend_options={"startup_timeout": 35.0},
    )
    assert isinstance(server, ProcessInferenceServer)
    clients = server.clients(num_clients)

    def wave(base):
        requests = tuple(
            TensorDict({"values": torch.full((width,), float(base + slot))}, batch_size=[])
            for slot in range(num_clients)
        )
        futures = [
            client.submit(payload) for client, payload in zip(clients, requests, strict=True)
        ]
        results = [future.result(timeout=5) for future in futures]
        for payload, reply in zip(requests, results, strict=True):
            expected = payload["values"] + 7
            assert torch.equal(reply["logits"], expected)
            assert torch.equal(reply["total"], expected.sum())

    started = perf_counter()
    with server:
        startup = perf_counter() - started
        for warmup in range(3):
            wave(warmup * num_clients)
        server.stats(reset=True)
        started = perf_counter()
        for index in range(waves):
            wave(index * num_clients + 100)
        duration = perf_counter() - started
        stats = server.stats()
        health = server.health()
        child = server._process
    assert child is not None and not child.is_alive() and child.exitcode == 0
    assert not server.is_alive
    assert stats["requests"] == waves * num_clients
    return {
        "scope": "synthetic fixed-shape device and IPC component, not Model5 throughput",
        "transport": kind,
        "environment": environment(device),
        "clients": num_clients,
        "width": width,
        "waves": waves,
        "startup_seconds": startup,
        "client_wall_seconds": duration,
        "requests_per_second": waves * num_clients / duration,
        "input_tensor_bytes_per_request": width * 4,
        "output_tensor_bytes_per_request": (width + 1) * 4,
        "stats": stats,
        "health": health,
        "child_exitcode": child.exitcode,
    }


def ragged_smoke():
    def score(batch):
        items = [
            TensorDict({"logits": item["candidates"] * 2}, batch_size=[])
            for item in batch.unbind(0)
        ]
        return lazy_stack(items, dim=0)

    server = InferenceServer(
        model=score,
        transport=ThreadingTransport(),
        collate_fn=lazy_stack,
        max_batch_size=2,
        min_batch_size=2,
        timeout=0.1,
        collect_stats=True,
        policy_version_key=None,
    )
    inputs = [torch.arange(size) for size in (7, 513)]
    with server:
        client = server.client()
        futures = [client.submit(TensorDict({"candidates": x}, batch_size=[])) for x in inputs]
        for future, values in zip(futures, inputs, strict=True):
            assert torch.equal(future.result(timeout=2)["logits"], values * 2)
        stats = server.stats()
    assert stats["requests"] == 2 and stats["batches"] == 1
    return {"scope": "synthetic ragged input/output CPU smoke", "lengths": [7, 513], "stats": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("envelope", "dynamic", "native_bridge", "shared_memory", "process_slot", "ragged"),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-root", type=Path, default=REPLAY_ROOT)
    parser.add_argument(
        "--capture", type=Path, help="Sealed replay directory. Defaults to the 512-game capture."
    )
    parser.add_argument("--native-mode", default="fixed", choices=("fixed", "saturated"))
    native_evidence = parser.add_mutually_exclusive_group()
    native_evidence.add_argument("--native-verify", action="store_true")
    native_evidence.add_argument("--native-profile", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--waves", type=int, default=96)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    args = parser.parse_args()
    if args.repeats < 1 or args.waves < 1:
        parser.error("repeats and waves must be positive")
    capture = args.capture or args.replay_root / "live-eager-capture-512-1"
    if args.mode == "envelope":
        result = run_envelope(capture, args.replay_root, args.repeats)
    elif args.mode == "dynamic":
        result = run_dynamic(capture, args.replay_root, args.repeats)
    elif args.mode == "native_bridge":
        run_native_bridge(
            capture,
            args.replay_root,
            args.output,
            args.native_mode,
            args.native_verify,
            args.native_profile,
        )
        return
    elif args.mode == "ragged":
        result = ragged_smoke()
    else:
        result = fixed_slot_smoke(args.mode, args.device, args.waves)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("proof", "samples")}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
