"""Owned native serving views and immutable MLP inference, without a broker.

The host configures Torch/device visibility before concurrency. Learner network
initialization, update, restore and RNG/snapshot capture use serialized_torch().
Only native participant custody commits sampling state; this module keeps none.
"""

from __future__ import annotations

import json
import time
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from gf_common.domain import ContractError, digest
from gf_common.rust_player import (
    BATCHED_TORCH_INFERENCE,
    BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
    BATCHED_TORCH_SEQUENCE_INFERENCE,
    RUST_BATCHED_TORCH_GRAPH_RECIPE,
)
from gf_models._rust_player_prefetch import (
    CudaInputLookahead,
    SequencePlans,
    StagedInputs,
    prefetched_bank_sizes,
    two_bank_bytes,
)
from gf_models.rust_player_batch import BatchEstimate, BatchGeometry, BatchInputs, BatchShape
from gf_models.rust_player_sequence import (
    GameKey,
    PendingStep,
    SequenceState,
    cache_bytes,
    grouped_step,
    pending_step_bytes,
    temporal_scratch,
)
from gf_models.structured_config import (
    MAX_TENSOR_BYTES,
    temporal_window_size,
    uses_padded_event_lengths,
    uses_parallel_window,
)
from gf_models.torch_runtime import serialized_torch

if TYPE_CHECKING:
    from gf_models._rust_player_graph import CollectionCudaGraph

_CUDA_BATCH_TEMPORARY_TENSOR_BYTES = 128 * 1024**2


@cache
def sampling_runtime_identity() -> str:
    import torch

    from gf_models.torch_runtime import runtime_metadata

    metadata = runtime_metadata()
    if torch.__version__ != metadata["torch"]:
        raise ContractError("Torch module/distribution sampling runtime mismatch")
    return digest(
        {"format": "cpu-torch-generator-v1", "runtime": metadata, "module_cuda": torch.version.cuda}
    )


@contextmanager
def _preserve_global_rng() -> Iterator[None]:
    import torch

    # fork_rng always saves CPU. Only enumerate CUDA after its real host init;
    # an ordinary CPU registry never initializes unrelated CUDA devices.
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices, device_type="cuda"):
        yield


def tensor_views(arrays: dict[str, np.ndarray], *, device: str) -> dict[str, Any]:
    """CPU aliases retain NumPy capsule owners; initial H2D is synchronous."""
    import torch

    return {
        name: torch.from_numpy(array).to(device, non_blocking=False)
        for name, array in arrays.items()
    }


def _participant_sampling_generator(*, state: bytes | None, seed: int, runtime: str) -> Any:
    import torch

    if runtime != sampling_runtime_identity():
        raise ContractError("native participant Torch sampling runtime mismatch")
    generator = torch.Generator(device="cpu")
    if state is None:
        generator.manual_seed(seed)
    else:
        # Torch owns state validation. Copy untrusted immutable bytes to a writable
        # own buffer; never alter the global generator on an invalid restore.
        try:
            generator.set_state(torch.from_numpy(np.frombuffer(state, dtype=np.uint8).copy()))
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ContractError("invalid native participant Torch state") from exc
    return generator


def provisional_sample(
    probabilities: Any, *, state: bytes | None, seed: int, runtime: str
) -> tuple[int, bytes]:
    import torch

    generator = _participant_sampling_generator(state=state, seed=seed, runtime=runtime)
    values = probabilities.detach().to("cpu", dtype=torch.float32, non_blocking=False).reshape(-1)
    if (
        not bool(torch.isfinite(values).all())
        or bool((values < 0).any())
        or not bool(values.sum() > 0)
    ):
        raise ContractError("invalid own sampling probabilities")
    sample = int(torch.multinomial(values, 1, generator=generator).item())
    return sample, generator.get_state().numpy().tobytes()


def _sample_prepared_cpu(
    probabilities: Any, *, state: bytes | None, seed: int, runtime: str
) -> tuple[int, bytes]:
    """Sample one FP32 row from the grouped path's completed CPU transfer."""
    import torch

    generator = _participant_sampling_generator(state=state, seed=seed, runtime=runtime)
    # Torch validates finite, nonnegative weights with a nonzero sum.
    try:
        selected = torch.multinomial(probabilities, 1, generator=generator)
    except RuntimeError as exc:
        raise ContractError("invalid own sampling probabilities") from exc
    return int(selected.item()), generator.get_state().numpy().tobytes()


def _score_eager_group(network: Any, inputs: dict[str, Any],
                       steps: list[PendingStep] | None) -> tuple[Any, Any, Any]:
    from gf_models.rust_player_batch import score_batch_heads, score_numeric_batch

    if steps is None:
        return score_numeric_batch(network, inputs)
    parallel = uses_parallel_window(network.config)
    if parallel and len(steps) != len(inputs["last_event"]):
        # Ordinary Eager serving has no consumer for dummy rows.
        inputs = {name: value[:len(steps)] for name, value in inputs.items()}
    encoded, cards = network._encode_frame_operands(None, inputs.__getitem__,
        fixed_event_indices=inputs["last_event"])
    actor = network._prepare_batched_actor(inputs, cards, project_single_chunk=True) if parallel else None
    return score_batch_heads(network, inputs, grouped_step(network, encoded, steps), cards,
                             actor_operands=actor)


class RustPlayerInference:
    """One immutable shared_registry instance and explicit checkpoint references.

    Actor admissions live in the native dispatcher; frozen-policy holders call
    retain/release. Eviction checks both custody domains under the shared lock.
    No participant cache, async bridge, or second batch formation lives here.
    """

    reuse_slots = False
    compact_w8_eager_banks = False
    _compact_eager_active = False

    def __init__(
        self,
        *,
        device: str,
        cache_entries: int,
        cache_weight_bytes: int,
        visibility: str | None = None,
        device_account: Any = None,
        inference_recipe: str | None = None,
    ) -> None:
        from gf_models.shared_registry import make_registry

        if device_account is not None and device_account.serving_device != device:
            raise ContractError('actual inference/account serving role differs')
        if inference_recipe not in (None, BATCHED_TORCH_INFERENCE, RUST_BATCHED_TORCH_GRAPH_RECIPE,
                                     BATCHED_TORCH_SEQUENCE_INFERENCE, BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE):
            raise ContractError("unknown Rust player inference recipe")
        if inference_recipe is not None and device != 'cpu' and device_account is None:
            raise ContractError("batched CUDA inference needs the actual device account")
        self.device, self.device_account = device, device_account
        self.inference_recipe = inference_recipe
        self._sequence = SequenceState() if self.sequence_enabled else None
        self._sequence_inference_mode = False
        self._gpu_prefetch_route = False
        self._gpu_input_lookahead: CudaInputLookahead | None = None
        self.gpu_reply_overlap_enabled = False
        self._collection: dict[str, tuple[BatchGeometry, dict[BatchShape, BatchEstimate | None]]] = {}
        self._sequence_groups: dict[str, tuple[BatchGeometry, dict[BatchShape, tuple[BatchEstimate, int]]]] = {}
        self._collection_graph: CollectionCudaGraph | None = None
        self._vacant: dict[str, Any] = {}
        # Graphs follow the physical module whose parameter addresses they captured.
        self._slot_graphs: dict[Any, tuple[CollectionCudaGraph, int]] = {}
        self._slot_captures = self._slot_rebindings = 0
        self._batch_counts: dict[int, int] | None = None
        self._physical_bank_width_counts: dict[int, int] | None = None
        self._compact_eager_layouts: dict[tuple[int, int, int, int], BatchInputs] = {}
        self._checkpoint_scoring: dict[str, Any] = {}
        self._scalar_rows = 0
        self._graph_replays = 0
        self._measurement_batch_width: int | None = None
        self._previous_cuda_peaks = (0, 0)
        with serialized_torch():
            hold = device_account.begin_backend(owner=self) if device_account is not None and device != 'cpu' else None
            try:
                with _preserve_global_rng():
                    self.registry = make_registry(device=device, cache_entries=cache_entries,
                        cache_weight_bytes=cache_weight_bytes, visibility=visibility,
                        native_sequence=self.sequence_enabled)
                if hold is not None:
                    hold.complete()
            except BaseException as error:
                if hold is not None:
                    hold.fail(error)
                raise
        self.performance_callback: Any = None
        self.runtime = sampling_runtime_identity()
        self.references: dict[str, int] = {}
        self.timings = {
            name: 0.0
            for name in (
                "native_wait",
                "cpu_share",
                "h2d",
                "forward",
                "sampling",
                "return",
                "native_submit",
                "assembly",
            )
        }
        self.calls = {"next_batch": 0, "submit_results": 0, "failures": 0, "rows": 0,
            "accepted": 0, "expired": 0}

    def publish(self, network: Any, checkpoint: str) -> None:
        from gf_models.shared_registry import publication

        with serialized_torch():
            self._publish_payload(network.config, network.binding, publication(network, checkpoint), checkpoint)

    def publish_banks(self, model: Any, binding: Any, banks: Any, checkpoint: str) -> None:
        from gf_models.shared_registry import bank_publication

        with serialized_torch():
            self._publish_payload(model, binding, bank_publication(model, binding, banks, checkpoint), checkpoint)

    def reattach_parked_checkpoint(self, checkpoint: str) -> bool:
        """Republish the same previously committed and unmodified physical weights."""
        with serialized_torch():
            if not self.reuse_slots or checkpoint not in self._vacant:
                return False
            account = self.device_account if self.device != "cpu" else None
            if account is not None:
                account._idle()
                if checkpoint not in account.vacant_slots:
                    raise ContractError("parked checkpoint has no retained device storage")
            self.registry.networks[checkpoint] = self._vacant[checkpoint]
            if account is not None:
                account.vacant_slots.remove(checkpoint)
            del self._vacant[checkpoint]
            self.references[checkpoint] = 0
            self.registry.publications += 1
            return True

    def _publish_payload(self, model: Any, binding: Any, payload: Any, checkpoint: str) -> None:
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.rust_player_device import CudaCheckpointProfile

        with serialized_torch():
            account = self.device_account if self.device != 'cpu' else None
            profile = (account.cached_profile(checkpoint) or CudaCheckpointProfile(model, binding, layout=layout)
                if account is not None else None)
            previous = (checkpoint if checkpoint in self._vacant else next(iter(self._vacant), None)) if self.reuse_slots else None
            network = self._vacant.get(previous) if previous is not None else None
            hold = account.begin_construction(checkpoint, profile, owner=self,
                **({"reuse": previous} if previous is not None else {})) if account is not None else None
            was_present = checkpoint in self.registry.networks
            try:
                with _preserve_global_rng():
                    self.registry.load_policy_weights(payload, **({"reuse": network} if network is not None else {}))
                if self.device != 'cpu':
                    import torch
                    torch.cuda.synchronize(self.device)
                if account is not None:
                    if previous is not None:
                        account.finish_rebind(previous, checkpoint, hold)
                    else:
                        account.refresh_cache(checkpoint, profile, self.registry.networks[checkpoint])
                if previous is not None:
                    del self._vacant[previous]
                    self._slot_rebindings += 1
                    if network in self._slot_graphs:
                        self._slot_graphs[network][0].checkpoint = checkpoint
                if hold is not None:
                    hold.complete()
                self.references[checkpoint] = 0
            except BaseException as error:
                if previous is not None and account is None:
                    # A partially copied CPU slot also has no usable version.
                    self._vacant.pop(previous, None)
                if hold is not None:
                    self._failed_publication = checkpoint, was_present, previous
                    hold.fail(error, references=payload)
                raise

    def retire_device_failure(self, *, dispatcher: Any = None) -> None:
        """Only after the original producer stopped; actual GPU fence precedes credit."""
        self._retire_stopped_service(dispatcher, joined_sequence=False)

    def _retire_stopped_service(self, dispatcher: Any, *, joined_sequence: bool) -> None:
        from tensordict import NonTensorData, TensorDict

        with serialized_torch():
            account = getattr(self, 'device_account', None)
            hold = account._active if account is not None else None
            retire_collection = (self.collection_graph_active or joined_sequence
                                 or getattr(self, "_gpu_input_lookahead", None) is not None)
            if retire_collection and (dispatcher is None or dispatcher.checkpoint_references()
                    or not joined_sequence and any(self.references.values())):
                raise ContractError('actual collection graph consumers must retire before device cleanup')
            if account is None or hold is None or hold.owner is not self:
                if retire_collection:
                    if hold is not None:
                        raise ContractError('another actual operation still holds the device')
                    self._retire_collection()
                return
            if hold.state != 'FAILED_HELD':
                raise ContractError('inference device operation has not stopped')
            if self.device != 'cpu':
                import torch
                torch.cuda.synchronize(self.device)
            def release_failed_storage() -> None:
                provisional = getattr(self, '_failed_publication', None)
                if provisional is not None:
                    checkpoint, was_present, previous = provisional
                    if not was_present and checkpoint in self.registry.networks:
                        if self.references.get(checkpoint, 0) or (dispatcher is not None
                                and dispatcher.checkpoint_references().get(checkpoint, 0)):
                            raise ContractError('failed provisional network still has actual consumers')
                        self._free_slot_graph(self.registry.networks[checkpoint])
                        self.registry.load_policy_weights(TensorDict({'publication': NonTensorData(
                            {'command': 'EVICT', 'checkpoint': checkpoint})}, batch_size=[]))
                    if not was_present:
                        account.discard_failed_cache(checkpoint)
                    if previous is not None and previous in self._vacant:
                        self._free_slot_graph(self._vacant[previous])
                        account.discard_failed_cache(previous)
                        del self._vacant[previous]
                if retire_collection:
                    self._release_collection_storage()

            hold.retire_failed(gpu_settled=True, finalize=release_failed_storage)
            self._failed_publication = None

    def retain(self, checkpoint: str) -> None:
        with serialized_torch():
            if checkpoint not in self.references:
                raise ContractError("unpublished native checkpoint reference")
            self.references[checkpoint] += 1

    def release(self, checkpoint: str) -> None:
        with serialized_torch():
            if self.references.get(checkpoint, 0) <= 0:
                raise ContractError("unbalanced native checkpoint release")
            self.references[checkpoint] -= 1

    def evict(self, checkpoint: str, *, dispatcher: Any, keep_slot: bool = False) -> None:
        from tensordict import NonTensorData, TensorDict

        with serialized_torch():
            if self.references.get(checkpoint, 0) or dispatcher.checkpoint_references().get(
                checkpoint, 0
            ):
                raise ContractError("native checkpoint still referenced")
            if self.collection_graph_active:
                raise ContractError("collection CUDA Graph must retire before checkpoint eviction")
            if keep_slot and not self.reuse_slots:
                raise ContractError("fixed-slot retention requires an enabled serving registry")
            account = self.device_account if self.device != 'cpu' else None
            if account is not None:
                if account._poisoned:
                    if keep_slot or account._active is not None:
                        raise ContractError("failed operation must settle before terminal slot retirement")
                else:
                    account._idle()
                import torch
                torch.cuda.synchronize(self.device)
            network = self.registry.networks[checkpoint]
            if not keep_slot:
                self._free_slot_graph(network)
            self.registry.load_policy_weights(
                TensorDict(
                    {"publication": NonTensorData({"command": "EVICT", "checkpoint": checkpoint})},
                    batch_size=[],
                )
            )
            if keep_slot:
                self._vacant[checkpoint] = network
                if account is not None:
                    account.vacant_slots.add(checkpoint)
            else:
                del network
                if account is not None:
                    if account._poisoned:
                        account.discard_failed_cache(checkpoint)
                    else:
                        account.evict_cache(checkpoint, gpu_settled=True)
            del self.references[checkpoint]

    def _free_slot_graph(self, network: Any) -> None:
        if self.reuse_slots and network in self._slot_graphs:
            import torch

            graph, amount = self._slot_graphs[network]
            graph.retire(torch)
            self.device_account.slot_graph_bytes -= amount
            del self._slot_graphs[network]

    def release_vacant_slots(self) -> None:
        """Release settled spare storage at run end or before capacity admission."""
        with serialized_torch():
            for checkpoint in tuple(self._vacant):
                self._free_slot_graph(self._vacant[checkpoint])
                if self.device_account is not None and self.device != "cpu":
                    if self.device_account._poisoned:
                        if self.device_account._active is not None:
                            raise ContractError("failed device operation must retire before vacant slots")
                        self.device_account.discard_failed_cache(checkpoint)
                    else:
                        self.device_account.evict_cache(checkpoint, gpu_settled=True)
                del self._vacant[checkpoint]

    def cache_state(self) -> dict[str, Any]:
        with serialized_torch():
            return {
                "references": dict(self.references),
                "entries": len(self.registry.networks),
                "weight_bytes": sum(
                    p.numel() * p.element_size()
                    for net in self.registry.networks.values()
                    for p in net.parameters()
                ),
            }

    @property
    def collection_graph_active(self) -> bool:
        return getattr(self, "_collection_graph", None) is not None

    def enable_gpu_prefetch(self) -> None:
        """Only the original Native lookahead owner enables the transfer route."""
        self._gpu_prefetch_route = True

    def _use_gpu_prefetch(self) -> bool:
        return getattr(self, "_gpu_prefetch_route", False)

    def bind_collection(self, checkpoints: tuple[str, ...], *, game_concurrency: int,
                        max_batch_size: int, learner_checkpoint: str | None = None,
                        scheduled_sequence_seats: int | None = None) -> None:
        """Freeze every scheduled checkpoint's shape decisions before actor admission."""
        from gf_models.rust_player_batch import estimate_batch

        if self.sequence_enabled:
            if scheduled_sequence_seats is None or scheduled_sequence_seats < 0:
                raise ContractError("sequence collection needs its public scheduled seat count")
            with serialized_torch():
                self._bind_sequence_collection(checkpoints, game_concurrency=game_concurrency,
                    max_batch_size=max_batch_size, scheduled_sequence_seats=scheduled_sequence_seats)
            return
        if self.inference_recipe is None or self.device == "cpu":
            return
        with serialized_torch():
            graph_recipe = self.inference_recipe == RUST_BATCHED_TORCH_GRAPH_RECIPE
            if graph_recipe and getattr(self, "_collection_graph", None) is not None:
                raise ContractError("previous collection CUDA Graph remains live")
            account = self.device_account
            available = account.serving_tensor_allowance()
            if self.reuse_slots and self._vacant:
                from gf_models.rust_player_device import sequence_scalar_geometry

                minimum = max(sequence_scalar_geometry(account.cached_profile(checkpoint))[0]
                              for checkpoint in checkpoints)
                if minimum > available:
                    self.release_vacant_slots()
                    available = account.serving_tensor_allowance()
            plans = {}
            for checkpoint in checkpoints:
                profile = account.cached_profile(checkpoint)
                if profile is None:
                    raise ContractError("unpublished native collection checkpoint")
                model, binding = profile.model, profile.binding
                logical = min(model.resources.max_owned_bytes, binding.managed_budget_bytes)
                allowance = min(available, logical - profile.fixed_bytes - profile.network_bytes)
                tensor_limit = model.resources.max_tensor_bytes
                # Only CUDA batch temporaries receive the wider default cap.
                if tensor_limit == MAX_TENSOR_BYTES:
                    tensor_limit = _CUDA_BATCH_TEMPORARY_TENSOR_BYTES
                geometry = BatchGeometry(min(game_concurrency, max_batch_size),
                    binding.max_candidates, model.event.max_interval,
                    candidate_floor=64 if graph_recipe else 1, event_floor=16 if graph_recipe else 1)
                shapes = {}
                for shape in geometry.shapes():
                    estimate = estimate_batch(model, binding, layout=profile.layout, shape=shape,
                                              row_profile=profile.row)
                    shapes[shape] = (estimate if estimate.peak_bytes <= allowance and
                                     estimate.largest_tensor_bytes <= tensor_limit else None)
                plans[checkpoint] = geometry, shapes
            self._collection = plans
            if graph_recipe and self.reuse_slots:
                for checkpoint, (_, shapes) in plans.items():
                    network = self.registry.networks[checkpoint]
                    if network in self._slot_graphs:
                        from gf_models._rust_player_graph import COLLECTION_GRAPH_SHAPE

                        graph, _ = self._slot_graphs[network]
                        if shapes.get(COLLECTION_GRAPH_SHAPE) is not None:
                            shapes[COLLECTION_GRAPH_SHAPE] = graph.estimate
                    else:
                        self._prepare_collection_graph(checkpoint, account.serving_tensor_allowance())
            elif graph_recipe and learner_checkpoint is not None and learner_checkpoint in plans:
                self._prepare_collection_graph(learner_checkpoint, available)

    def _bind_sequence_collection(self, checkpoints: tuple[str, ...], *, game_concurrency: int,
                                  max_batch_size: int, scheduled_sequence_seats: int) -> None:
        from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT as layout
        from gf_models.rust_player_batch import estimate_batch
        from gf_models.rust_player_device import CudaCheckpointProfile, sequence_scalar_geometry

        with serialized_torch():
            assert self._sequence is not None
            if self._sequence.seats or self._sequence_groups:
                raise ContractError("previous sequence collection remains live")
            account = self.device_account if self.device != "cpu" else None
            profiles = {}
            for checkpoint in checkpoints:
                if account is None:
                    network = self.registry.networks[checkpoint]
                    profile = CudaCheckpointProfile(network.config, network.binding, layout=layout)
                else:
                    profile = account.cached_profile(checkpoint)
                    if profile is None:
                        raise ContractError("unpublished native collection checkpoint")
                profiles[checkpoint] = profile
            rows = min(game_concurrency, max_batch_size)
            seats = min(2 * game_concurrency, scheduled_sequence_seats)
            retained = seats * max((cache_bytes(p.model) for p in profiles.values()), default=0)
            pending_seats = min(rows, seats)
            per_pending = max((pending_step_bytes(p.model) for p in profiles.values()), default=0)
            pending = pending_seats * per_pending
            available = (account.serving_tensor_allowance() - retained - pending
                         if account is not None else 2**63 - 1)
            if account is not None and self.reuse_slots and self._vacant:
                minimum = max(sequence_scalar_geometry(profile)[0] for profile in profiles.values())
                if minimum > available:
                    self.release_vacant_slots()
                    available = account.serving_tensor_allowance() - retained - pending
            if available < 0:
                raise ContractError("CUDA collection sequence cache exceeds allowance")
            finite_recipe = self.inference_recipe == BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE
            w8 = (self.device == "cuda:0" and finite_recipe and bool(profiles)
                  and all(temporal_window_size(profile.model) == 8 for profile in profiles.values()))
            lookahead = w8 and game_concurrency > max_batch_size and self._use_gpu_prefetch()
            spare_bytes = available
            plans: SequencePlans = {}
            for checkpoint, profile in profiles.items():
                model, binding = profile.model, profile.binding
                logical = min(model.resources.max_owned_bytes, binding.managed_budget_bytes)
                allowance = min(available, logical - profile.fixed_bytes - profile.network_bytes - cache_bytes(model))
                tensor_limit = model.resources.max_tensor_bytes
                baseline_peak, largest_scalar, limit_position = sequence_scalar_geometry(profile)
                if baseline_peak > allowance or largest_scalar > tensor_limit:
                    raise ContractError("sequence collection cannot admit its configured scalar serving envelope")

                # The Model5 profiles use the public minimums from the
                # collection Graph recipe. Each row derives its own key.
                # The empty-event bucket still has an exact width of zero.
                geometry = BatchGeometry(rows, binding.max_candidates, model.event.max_interval,
                    candidate_floor=64 if finite_recipe else 1, event_floor=16 if finite_recipe else 1)
                shapes = {}
                group_tensor_limit = (_CUDA_BATCH_TEMPORARY_TENSOR_BYTES
                    if tensor_limit == MAX_TENSOR_BYTES else tensor_limit)
                # Width one uses scalar serving with the same sealed recipe.
                for shape in geometry.shapes() if rows > 1 else ():
                    estimate = estimate_batch(model, binding, layout=layout, shape=shape, row_profile=profile.row)
                    if estimate.largest_tensor_bytes > group_tensor_limit or estimate.peak_bytes > allowance:
                        continue

                    def required(position: int, *, model: Any = model, estimate: BatchEstimate = estimate,
                                 group_tensor_limit: int = group_tensor_limit) -> float:
                        scratch, largest = temporal_scratch(model, rows=rows, position=position, grouped=True)
                        if largest > group_tensor_limit:
                            return float("inf")
                        return estimate.peak_bytes + scratch

                    allowed = bisect_right(range(limit_position + 1), allowance, key=required) - 1
                    if allowed >= 0:
                        shapes[shape] = estimate, allowed
                        if lookahead:
                            baseline_peak = max(baseline_peak, int(required(allowed)))
                if lookahead:
                    spare_bytes = min(spare_bytes, allowance - baseline_peak)
                plans[checkpoint] = geometry, shapes
            bank_sizes = prefetched_bank_sizes(plans, spare_bytes) if lookahead else None
            transfer_bytes = two_bank_bytes(bank_sizes) if bank_sizes is not None else 0
            # A deferred batch and its disjoint successor can retain projected
            # history at the same time, but they share the one scoring envelope.
            extra_pending = max(0, min(2 * rows, game_concurrency, seats) - pending_seats) * per_pending
            overlap = bank_sizes is not None and transfer_bytes + extra_pending <= spare_bytes
            if account is not None:
                account.reserve_sequence_collection(cache_bytes=retained,
                    pending_bytes=pending + (extra_pending if overlap else 0), transfer_bytes=transfer_bytes)
            self._sequence_groups = plans
            self._sequence_inference_mode = w8
            self._compact_eager_active = self.compact_w8_eager_banks and w8 and rows == 32
            if bank_sizes is not None:
                import torch

                assert account is not None
                transfer = CudaInputLookahead(bank_sizes, device=self.device)
                self._gpu_input_lookahead = transfer
                hold = account.begin_batch(0, owner=self)
                hold.references = transfer
                try:
                    transfer.allocate(torch)
                    hold.references = None
                    hold.complete()
                    self.gpu_reply_overlap_enabled = overlap
                except BaseException as error:
                    hold.fail(error, references=transfer)
                    raise

    def stage_gpu_prefetch(self, batch: dict[str, Any]) -> None:
        """The original exporter prepares only the first group's immutable native inputs."""
        lookahead = self._gpu_input_lookahead
        if lookahead is None:
            return
        rows = batch.get("rows")
        if not rows:
            return
        first_group = None
        first_estimate = None
        first_rows = []
        for row in rows:
            checkpoint = json.loads(row["identity"])["checkpoint"]
            plan = self._sequence_groups.get(checkpoint)
            if plan is None:
                return
            geometry, shapes = plan
            if len(rows) != geometry.rows:
                return
            shape = geometry.shape(row["candidate_count"], row["event_length"])
            admission = shapes.get(shape)
            if admission is None:
                # Every scalar row runs before the grouped forwards.
                return
            group = checkpoint, shape
            if first_group is None:
                first_group, first_estimate = group, admission[0]
                if not lookahead.compatible(first_estimate.inputs):
                    return
            if group == first_group:
                first_rows.append(row)
        assert first_group is not None and first_estimate is not None
        import torch

        batch["_staged_inputs"] = lookahead.stage(torch, first_group, first_estimate, first_rows)

    def _prepare_collection_graph(self, checkpoint: str, available: int) -> None:
        import torch

        from gf_models._rust_player_graph import (
            COLLECTION_GRAPH_SHAPE,
            CollectionCudaGraph,
            expected_collection_pool,
        )

        plans = self._collection
        estimate = plans[checkpoint][1].get(COLLECTION_GRAPH_SHAPE)
        if estimate is None:
            return
        account = self.device_account
        profile = account.cached_profile(checkpoint)
        expected_pool = expected_collection_pool(profile, torch=torch, device=self.device)
        if expected_pool is None:
            return
        model_limit = (min(profile.model.resources.max_owned_bytes, profile.binding.managed_budget_bytes)
                       - profile.fixed_bytes - profile.network_bytes)
        graph = CollectionCudaGraph(checkpoint, estimate, self.device)
        host_peak = checkpoint_peak = graph.replay_peak_bytes
        for candidate, (_, shapes) in plans.items():
            candidate_profile = account.cached_profile(candidate)
            for shape, eager in shapes.items():
                if eager is None:
                    # Native row peaks grow with the real C/E lengths within
                    # each bucket. Only unadmitted batch buckets can use rows.
                    schema = BatchInputs.compile(BatchShape(1, shape.candidates, shape.events),
                        positions=candidate_profile.model.max_positions, layout=candidate_profile.layout)
                    # The native row omits the batched candidate mask and last-event index.
                    leaf_bytes = sum(schema.bank_bytes) - shape.candidates - 8
                    peak = candidate_profile.row.estimate(interval_events=shape.events,
                        candidates=shape.candidates, input_leaf_bytes=leaf_bytes).peak_bytes
                elif candidate != checkpoint or shape != COLLECTION_GRAPH_SHAPE:
                    peak = eager.peak_bytes
                else:
                    continue
                host_peak = max(host_peak, peak)
                if candidate == checkpoint:
                    checkpoint_peak = max(checkpoint_peak, peak)

        ceiling = min(available - host_peak, model_limit - checkpoint_peak)
        expected = estimate.input_bytes + expected_pool
        if expected > ceiling:
            return
        preflight = max(estimate.peak_bytes, expected + graph.replay_peak_bytes)
        network = self.registry.networks[checkpoint]
        hold = account.begin_batch(preflight, owner=self)
        self._collection_graph = graph
        hold.references = graph
        try:
            measured = graph.capture(torch, network)
            if measured <= ceiling and self.reuse_slots:
                self._slot_graphs[network] = graph, measured
                self._slot_captures += 1
                account.slot_graph_bytes += measured
                self._collection_graph = None
            elif measured <= ceiling:
                account.retain_collection_graph(hold, measured)
            else:
                self._drop_collection_graph(graph, torch)
            hold.references = None
            hold.complete()
        except BaseException as error:
            hold.fail(error, references=graph)
            raise

    def _drop_collection_graph(self, graph: CollectionCudaGraph, torch: Any) -> None:
        graph.retire(torch)
        self.device_account.clear_collection_graph()
        self._collection_graph = None

    def end_collection(self) -> None:
        with serialized_torch():
            if self.sequence_enabled:
                assert self._sequence is not None
                if self._sequence.seats:
                    raise ContractError("actual sequence consumers must retire before collection end")
            if self.collection_graph_active and any(self.references.values()):
                raise ContractError("actual collection graph consumers must retire before device cleanup")
            self._retire_collection()

    def settle_joined_sequence_service(self, *, dispatcher: Any) -> None:
        """Called only after original native actors and service thread joined."""
        self._retire_stopped_service(dispatcher, joined_sequence=True)

    def _retire_collection(self) -> None:
        graph = self._collection_graph
        hold = None
        if self.device != "cpu":
            account = self.device_account
            if graph is not None:
                if account._active is not None:
                    raise ContractError("actual collection graph consumers must retire before device cleanup")
                if not account._poisoned:
                    hold = account.begin_graph_retirement(owner=self)
                    hold.references = graph
        try:
            if self.device != "cpu":
                import torch

                torch.cuda.synchronize(self.device)
            self._release_collection_storage()
            if hold is not None:
                hold.references = None
                hold.complete()
        except BaseException as error:
            if hold is not None:
                hold.fail(error, references=graph)
            raise

    def _release_collection_storage(self) -> None:
        # A fence and any stopped-operation alias cleanup precede this call.
        # Refund both owners only after the original Graph pool has retired.
        graph = self._collection_graph
        if graph is not None:
            import torch

            graph.retire(torch)
        if self._sequence is not None:
            self._sequence.seats.clear()
            self._sequence_groups.clear()
            self._gpu_input_lookahead = None
            self.gpu_reply_overlap_enabled = False
            if self.device != "cpu":
                self.device_account.clear_sequence_collection()
        if graph is not None:
            self.device_account.clear_collection_graph()
            self._collection_graph = None
        self._collection.clear()
        if self._compact_eager_active:
            self._compact_eager_layouts.clear()
            self._compact_eager_active = False
        self._sequence_inference_mode = False

    def begin_collection_metrics(self) -> None:
        with serialized_torch():
            if self.device != "cpu":
                import torch

                self._previous_cuda_peaks = self.process_cuda_peaks()
                torch.cuda.reset_peak_memory_stats(self.device)
            collection = self._sequence_groups if self.sequence_enabled else self._collection
            first = next(iter(collection.values()), None)
            self._measurement_batch_width = first[0].rows if first is not None else None
            self._scalar_rows = 0
            self._graph_replays = 0
            self._batch_counts = {}
            self._physical_bank_width_counts = {} if self._compact_eager_active else None
            self._checkpoint_scoring = {}

    def end_collection_metrics(self) -> dict[str, Any] | None:
        with serialized_torch():
            counts, self._batch_counts = self._batch_counts, None
            if counts is None:
                return None
            groups = sum(counts.values())
            useful = sum(size * count for size, count in counts.items())
            width = self._measurement_batch_width
            physical, self._physical_bank_width_counts = self._physical_bank_width_counts, None
            bank_rows = ((width or 0) * groups if physical is None
                         else sum(size * count for size, count in physical.items()))
            allocated = reserved = None
            if self.device != "cpu":
                import torch

                allocated = torch.cuda.max_memory_allocated(self.device)
                reserved = torch.cuda.max_memory_reserved(self.device)
            recipe = self.inference_recipe if width is not None else "scalar-torch-v1"
            totals: dict[str, Any] = {"recipe": recipe,
                    "batch_width": width, "batched_groups": groups, "useful_rows": useful,
                    "dummy_rows": bank_rows - useful, "scalar_rows": self._scalar_rows,
                    "useful_size_counts": {str(size): count for size, count in counts.items()},
                    "cuda_peak_allocated_bytes": allocated, "cuda_peak_reserved_bytes": reserved}
            if recipe in (RUST_BATCHED_TORCH_GRAPH_RECIPE, BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE):
                totals["graph_replays"] = self._graph_replays
            if self._checkpoint_scoring:
                totals["checkpoints"] = self._checkpoint_scoring
            if physical is not None:
                totals["physical_banks"] = {"strategy": "compact",
                    "width_counts": {str(size): count for size, count in physical.items()}}
            return totals

    def _record_checkpoint_scoring(self, checkpoint: str, shape: str, rows: int,
                                   started: float, *, graph: bool = False, staged: bool = False) -> None:
        version = self._checkpoint_scoring.setdefault(checkpoint, {"shapes": {}})
        group = version["shapes"].setdefault(shape,
            {"groups": 0, "rows": 0, "graph_replays": 0, "seconds": 0., "useful_size_counts": {}})
        key = str(rows)
        group["groups"] += 1
        group["rows"] += rows
        group["graph_replays"] += graph
        elapsed = time.perf_counter() - started
        group["seconds"] += elapsed
        group["useful_size_counts"][key] = group["useful_size_counts"].get(key, 0) + 1
        if self._physical_bank_width_counts is not None and shape != "scalar":
            staging = group.setdefault("staging", {"useful_size_counts": {}, "seconds": 0.})
            if staged:
                counts = staging["useful_size_counts"]
                counts[key] = counts.get(key, 0) + 1
                staging["seconds"] += elapsed

    def process_cuda_peaks(self) -> tuple[int, int]:
        """Preserve the cumulative series across opt-in collection peak resets."""
        import torch

        with serialized_torch():
            allocated, reserved = self._previous_cuda_peaks
            return (max(allocated, torch.cuda.max_memory_allocated(self.device)),
                    max(reserved, torch.cuda.max_memory_reserved(self.device)))

    def evaluate(self, batch: dict[str, Any]) -> list[dict[str, Any]]:
        """Provisional results only. Caller must pass them to native acceptance."""
        import torch

        if batch["runtime"] != self.runtime:
            raise ContractError("native inference batch runtime mismatch")
        with serialized_torch(), torch.no_grad():
            groups: dict[tuple[str, BatchShape], list[tuple[int, dict[str, Any]]]] = {}
            answers = []
            collection = getattr(self, "_collection", {})
            for index, row in enumerate(batch["rows"]):
                self.timings["assembly"] += row["assembly_seconds"]
                checkpoint = json.loads(row["identity"])["checkpoint"]
                if checkpoint not in self.registry.networks:
                    raise ContractError("unpublished native checkpoint")
                if not collection:
                    answers.append(self._evaluate_row(row, checkpoint))
                    continue
                geometry, _ = collection[checkpoint]
                operands = row["inputs"]
                shape = geometry.shape(len(operands["kinds"]), len(operands["interval_numerics"]))
                groups.setdefault((checkpoint, shape), []).append((index, row))
                answers.append({})
            for (checkpoint, shape), indexed in groups.items():
                _, shapes = collection[checkpoint]
                estimate = shapes[shape]
                if estimate is None:
                    for index, row in indexed:
                        answers[index] = self._evaluate_row(row, checkpoint)
                else:
                    scored = self._evaluate_group([row for _, row in indexed], checkpoint, estimate)
                    for (index, _), answer in zip(indexed, scored, strict=True):
                        answers[index] = answer
            return answers

    @property
    def sequence_enabled(self) -> bool:
        return getattr(self, "inference_recipe", None) in (
            BATCHED_TORCH_SEQUENCE_INFERENCE, BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE,
        )

    def evaluate_sequence(self, batch: dict[str, Any]) -> tuple[list[dict[str, Any]], list[PendingStep | None]]:
        import torch

        if self._sequence is None or batch["runtime"] != self.runtime:
            raise ContractError("native sequence mode or batch runtime mismatch")
        with serialized_torch(), (
            torch.inference_mode() if self._sequence_inference_mode else torch.no_grad()
        ):
            answers: list[dict[str, Any]] = []
            steps: list[PendingStep | None] = []
            groups: dict[tuple[str, BatchShape, int], list[int]] = {}
            rows = batch["rows"]
            staged: StagedInputs | None = batch.get("_staged_inputs")
            for i, row in enumerate(rows):
                self.timings["assembly"] += row["assembly_seconds"]
                identity = json.loads(row["identity"])
                checkpoint = identity["checkpoint"]
                if checkpoint not in self.registry.networks:
                    raise ContractError("unpublished native checkpoint")
                network = self.registry.networks[checkpoint]
                kind = network.config.model_id
                if kind == "mlp" and temporal_window_size(network.config) is None:
                    step = None
                else:
                    step = self._sequence.stage(row, identity, network)
                steps.append(step)
                position = step.state.position if kind == "transformer" and step is not None else 0
                if checkpoint in self._sequence_groups:
                    geometry, shapes = self._sequence_groups[checkpoint]
                    shape = geometry.shape(row["candidate_count"], row["event_length"])
                    admission = shapes.get(shape)
                    if admission is not None and position <= admission[1]:
                        groups.setdefault((checkpoint, shape, position), []).append(i)
                        answers.append({})
                        continue
                if staged is not None:
                    raise ContractError("prepared Native inputs cannot precede scalar scoring")
                answers.append(self._evaluate_row(row, checkpoint, step))
            for (checkpoint, shape, position), indices in groups.items():
                estimate = self._sequence_groups[checkpoint][1][shape][0]
                temporal, _ = temporal_scratch(self.registry.networks[checkpoint].config,
                    rows=shape.rows, position=position, grouped=True)
                group_steps = [step for i in indices if (step := steps[i]) is not None]
                scoring_rows = [rows[i] for i in indices]
                if staged is None:
                    scored = self._evaluate_group(scoring_rows, checkpoint, estimate,
                        steps=group_steps or None, temporal_bytes=temporal, shape=shape)
                else:
                    if staged.group != (checkpoint, shape) or staged.estimate is not estimate:
                        raise ContractError("prepared Native inputs differ from the first scoring group")
                    scored = self._evaluate_group(scoring_rows, checkpoint, estimate,
                        steps=group_steps or None, temporal_bytes=temporal, staged=staged)
                    staged = None
                for i, answer in zip(indices, scored, strict=True):
                    answers[i] = answer
            return answers, steps

    def accept_sequence(self, pending: list[PendingStep | None], accepted: list[bool]) -> None:
        assert self._sequence is not None
        self._sequence.accept(pending, accepted)

    def retire_sequence_game(self, key: GameKey) -> None:
        assert self._sequence is not None
        with serialized_torch():
            # Finite-window pending vectors are produced before the blocking
            # row/group return. Acceptance only moves references between owners.
            if self.device != "cpu" and self.inference_recipe != BATCHED_TORCH_PARALLEL_WINDOW_INFERENCE:
                import torch
                torch.cuda.synchronize(self.device)
            self._sequence.retire_game(key)

    def _evaluate_row(self, row: dict[str, Any], checkpoint: str,
                      step: PendingStep | None = None) -> dict[str, Any]:
        import torch

        from gf_models.shared_numeric import (
            encode_numeric_frame,
            score_numeric_heads,
            score_numeric_row,
        )

        measured = time.perf_counter() if getattr(self, "_batch_counts", None) is not None else None
        network = self.registry.networks[checkpoint]

        def score() -> tuple[Any, Any]:
            if step is None:
                return score_numeric_row(network, inputs)
            encoded, cards = encode_numeric_frame(network, inputs)
            return score_numeric_heads(network, inputs, step.scalar(network, encoded), cards)

        account = getattr(self, 'device_account', None) if self.device != 'cpu' else None
        hold = (account.begin_row(checkpoint,
            interval_events=row['inputs']['interval_numerics'].shape[0],
            candidates=row['inputs']['kinds'].shape[0],
            input_leaf_bytes=sum(value.nbytes for value in row['inputs'].values()), owner=self,
            temporal_scratch=0 if step is None else temporal_scratch(network.config,
                rows=1, position=step.state.position, grouped=False)[0])
            if account is not None else None)
        inputs: dict[str, Any] = {}
        if hold is not None:
            hold.references = inputs  # Retain BEFORE a partial H2D can fail.
        try:
            at = time.perf_counter()
            try:
                cpu = tensor_views(row["inputs"], device="cpu")
            finally:
                self.timings["cpu_share"] += time.perf_counter() - at
            at = time.perf_counter()
            try:
                for name, cpu_value in cpu.items():
                    inputs[name] = cpu_value.to(self.device, non_blocking=False)
            finally:
                self.timings["h2d"] += time.perf_counter() - at
            at = time.perf_counter()
            try:
                if self.performance_callback is None:
                    logs, value = score()
                else:
                    with torch.profiler.record_function("gf-native-row-forward"):
                        logs, value = score()
                if self.device != "cpu":
                    torch.cuda.synchronize(self.device)
            finally:
                self.timings["forward"] += time.perf_counter() - at
            if self.performance_callback is not None:
                self.performance_callback.after_forward(scored_rows=1, boundary="native-post-row-forward")
            at = time.perf_counter()
            try:
                sample, next_state = provisional_sample(
                    logs.exp(),
                    state=row["rng_state"],
                    seed=row["sampling_seed"],
                    runtime=self.runtime,
                )
            finally:
                self.timings["sampling"] += time.perf_counter() - at
            at = time.perf_counter()
            try:
                logs = logs.detach().to("cpu", non_blocking=False)
                value = value.detach().to("cpu", non_blocking=False)
                answer = {
                    "identity": row["identity"],
                    "logs": logs.reshape(-1).numpy(),
                    "value": float(value.item()),
                    "sample": sample,
                    "next_state": next_state,
                    "runtime": self.runtime,
                }
                self.calls["rows"] += 1
                if measured is not None:
                    self._scalar_rows += 1
                    self._record_checkpoint_scoring(checkpoint, "scalar", 1, measured)
            finally:
                self.timings["return"] += time.perf_counter() - at
            # Forward synchronization and blocking CPU result transfers
            # have completed. Last GPU input references retire INSIDE
            # this same Torch lock, before another row/update can start.
            inputs.clear()
            if hold is not None:
                hold.references = None
                hold.complete()
        except BaseException as error:
            if hold is not None:
                hold.fail(error, references=inputs)
            raise
        return answer

    def _compact_eager_layout(self, shape: BatchShape, rows: int, positions: int,
                              original: BatchInputs) -> BatchInputs:
        width = max(2, 1 << (rows - 1).bit_length())
        if width >= shape.rows:
            return original
        key = positions, width, shape.candidates, shape.events
        layout = self._compact_eager_layouts.get(key)
        if layout is None:
            from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT

            layout = BatchInputs.compile(BatchShape(width, shape.candidates, shape.events), positions=positions,
                layout=CORRECTED_CARD_INSTANCE_LAYOUT)
            self._compact_eager_layouts[key] = layout
        return layout

    def _evaluate_group(self, rows: list[dict[str, Any]], checkpoint: str,
                        estimate: BatchEstimate, *, steps: list[PendingStep] | None = None,
                        temporal_bytes: int = 0, staged: StagedInputs | None = None,
                        shape: BatchShape | None = None) -> list[dict[str, Any]]:
        import torch

        from gf_models.rust_player_batch import pack_native_rows

        measured = time.perf_counter() if self._batch_counts is not None else None
        network = self.registry.networks[checkpoint]
        resident = self._slot_graphs.get(network) if self.reuse_slots else None
        graph = resident[0] if resident is not None else self._collection_graph
        if graph is not None and (graph.checkpoint != checkpoint or graph.estimate is not estimate):
            graph = None

        packed = None
        input_layout = staged.estimate.inputs if staged is not None else estimate.inputs
        if staged is None:
            at = time.perf_counter()
            if self._compact_eager_active and graph is None and shape is not None:
                input_layout = self._compact_eager_layout(shape, len(rows), network.config.max_positions,
                    input_layout)
            packed = pack_native_rows(rows, input_layout, pooling=uses_padded_event_lengths(network.config))
            self.timings["cpu_share"] += time.perf_counter() - at
        account = self.device_account if self.device != "cpu" else None
        hold = (account.begin_batch(estimate.peak_bytes + temporal_bytes if graph is None
                                    else graph.replay_peak_bytes, owner=self,
                                    resident_input_bytes=estimate.input_bytes if staged is not None else 0)
                if account is not None else None)
        roots: dict[np.dtype[Any], Any] = {}
        inputs_owner = staged if staged is not None else roots if graph is None else graph
        if hold is not None:
            hold.references = inputs_owner
        try:
            at = time.perf_counter()
            try:
                if staged is not None:
                    inputs = staged.wait_inputs(torch, device=self.device)
                elif graph is None:
                    assert packed is not None
                    inputs = packed.transfer(device=self.device, roots=roots)
                else:
                    assert packed is not None
                    graph.transfer(torch, packed)
            finally:
                self.timings["h2d"] += time.perf_counter() - at
            at = time.perf_counter()
            try:
                if graph is not None:
                    logs, probabilities, values = graph.replay()
                elif self.performance_callback is None:
                    logs, probabilities, values = _score_eager_group(network, inputs, steps)
                else:
                    with torch.profiler.record_function("gf-native-batch-forward"):
                        logs, probabilities, values = _score_eager_group(network, inputs, steps)
                # One blocking D2H also fences this serialized forward.
                size = logs.shape[1]
                combined = torch.cat((logs, probabilities, values[:, None]), dim=1)
                output = combined.to("cpu", non_blocking=False)
                del logs, probabilities, values, combined
                if graph is None:
                    del inputs
            finally:
                self.timings["forward"] += time.perf_counter() - at
            if self.performance_callback is not None:
                self.performance_callback.after_forward(scored_rows=len(rows), boundary="native-post-row-forward")
            roots.clear()
            if hold is not None:
                hold.references = None
                hold.complete()
        except BaseException as error:
            if hold is not None:
                hold.fail(error, references=inputs_owner)
            raise

        answers = []
        returned = output.numpy()
        for index, row in enumerate(rows):
            n = len(row["inputs"]["kinds"])
            logs_cpu, value = returned[index, :n], float(returned[index, -1])
            if not np.isfinite(logs_cpu).all() or not np.isfinite(value):
                raise ContractError("nonfinite native actor or critic output")
            at = time.perf_counter()
            try:
                sample, next_state = _sample_prepared_cpu(
                    output[index, size:size + n],
                    state=row["rng_state"],
                    seed=row["sampling_seed"],
                    runtime=self.runtime,
                )
            finally:
                self.timings["sampling"] += time.perf_counter() - at
            at = time.perf_counter()
            answers.append({"identity": row["identity"], "logs": logs_cpu,
                            "value": value, "sample": sample, "next_state": next_state,
                            "runtime": self.runtime})
            self.timings["return"] += time.perf_counter() - at
        self.calls["rows"] += len(rows)
        if self._batch_counts is not None:
            self._batch_counts[len(rows)] = self._batch_counts.get(len(rows), 0) + 1
            if graph is not None:
                self._graph_replays += 1
            assert measured is not None
            shapes = {field.name: field.shape for field in input_layout.fields
                      if field.name in ("kinds", "interval_numerics")}
            width, candidates = shapes["kinds"]
            events = shapes["interval_numerics"][1]
            if (physical := self._physical_bank_width_counts) is not None:
                physical[width] = physical.get(width, 0) + 1
            self._record_checkpoint_scoring(checkpoint, f"{width}x{candidates}x{events}", len(rows), measured,
                                            graph=graph is not None, staged=staged is not None)
        return answers

    def serve_next(self, dispatcher: Any, *, deadline: float) -> int:
        """Consume the sole Rust formation window, score, then atomically submit."""
        try:
            at = time.perf_counter()
            try:
                self.calls["next_batch"] += 1
                batch = dispatcher.next_batch(deadline)
            finally:
                self.timings["native_wait"] += time.perf_counter() - at
            answers = self.evaluate(batch)
            at = time.perf_counter()
            try:
                self.calls["submit_results"] += 1
                return int(dispatcher.submit_results(batch["batch_id"], answers))
            finally:
                self.timings["native_submit"] += time.perf_counter() - at
        except BaseException:
            self.calls["failures"] += 1
            dispatcher.cancel("native inference service failed")
            raise
