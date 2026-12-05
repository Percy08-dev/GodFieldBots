"""Detached PPO update statistics over logical minibatches and selected endpoints."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from gf_common.domain import Json

# Bound the working bank independently of the epoch count and minibatch size.
_BLOCK_ROWS = 8192
_MAX_PERCENTILE_ROWS = 262144
_LOSS_NAMES = ('policy_loss', 'value_mse', 'entropy', 'approx_kl', 'total_loss', 'clip_fraction')


def _std(total: float, squares: float, count: int) -> float:
    return math.sqrt(max(0., squares / count - (total / count)**2))


def _percentiles(values: Any, quantiles: tuple[int, ...]) -> list[float]:
    return np.percentile(values, quantiles).tolist()


class LearningDiagnostics:
    """Reduce detached row operands in bounded blocks without a minibatch fence."""

    def __init__(self, learner: Any, rollout: Any, *, scalar: bool = False) -> None:
        torch = self.torch = learner.torch
        device = self.device = learner.binding.device
        self.tensor_device = 'cpu' if scalar else device
        self.total = len(rollout)
        self.epochs = learner.training.epochs
        self.limit = learner.training.max_grad_norm
        self.value_coefficient = learner.training.value_coefficient
        self.batch = min(self.total, learner.training.minibatch_size)
        self.batch_steps = math.ceil(self.total / self.batch)
        self.block_steps = min(self.batch_steps, max(1, _BLOCK_ROWS // self.batch))
        self.rows = torch.empty((min(_BLOCK_ROWS, self.total, self.block_steps * self.batch), 6),
            device=self.tensor_device)
        self.norms = torch.empty(self.block_steps, device=self.tensor_device)
        self.partial_rows = 0
        self.partial_pair = (torch.zeros(2, dtype=torch.float64, device=self.tensor_device)
                             if self.batch > _BLOCK_ROWS else None)
        self.counts = np.empty(len(self.rows), dtype=np.int32)
        self.roles = getattr(rollout, '_diagnostic_opponents', ())
        self.role_names = tuple(dict.fromkeys(self.roles))
        self.role_rows = np.empty(len(self.rows), dtype=np.int64) if self.roles else None
        self.role_codes = {name: index for index, name in enumerate(self.role_names)}
        self.role_totals = (torch.zeros((len(self.role_names), 8), dtype=torch.float64, device=self.tensor_device)
                            if self.roles else None)
        self.locations = rollout.locations
        self.source = getattr(rollout, '_diagnostic_source_metrics', {})
        self.buffers: list[Any] = []
        self.blocks: list[tuple[int, int, int, int]] = []
        self.epoch_clocks: list[tuple[Any, Any]] = []
        self.batch_stride = max(1, math.ceil(self.batch_steps * self.epochs / _MAX_PERCENTILE_ROWS))
        self.entropy_stride = max(1, math.ceil(self.total * self.epochs / _MAX_PERCENTILE_ROWS))
        self.position = self.steps = self.done_rows = self.done_steps = 0
        self.epoch_started: Any = None
        self.final: Any = None
        self.final_clock: tuple[Any, Any] | None = None
        self.valid_counts = np.empty(self.total, dtype=np.int32)

    def _clock(self) -> Any:
        if self.device == 'cpu':
            return time.perf_counter()
        with self.torch.cuda.device(self.device):
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
        return event

    def start_epoch(self) -> None:
        self.epoch_started = self._clock()

    def measure_final(self, measure: Any, *args: Any, **kwargs: Any) -> None:
        start = self._clock()
        self.final = measure(*args, **kwargs)
        self.final_clock = (start, self._clock())

    def observe(self, indices: tuple[int, ...], measured: Any, valid_counts: tuple[int, ...]) -> None:
        if type(measured) is dict:
            # Scalar PPO already reads these six numbers on the CPU.
            measured = self.torch.tensor([[measured[name] for name in _LOSS_NAMES]])
        while len(indices) > (room := len(self.rows) - self.position):
            if room:
                self._write_rows(indices[:room], measured[:room], valid_counts[:room])
            self._reduce()
            indices, measured, valid_counts = indices[room:], measured[room:], valid_counts[room:]
        self._write_rows(indices, measured, valid_counts)

    def _write_rows(self, indices: tuple[int, ...], measured: Any, valid_counts: tuple[int, ...]) -> None:
        end = self.position + len(indices)
        self.rows[self.position:end].copy_(measured)
        self.counts[self.position:end] = valid_counts
        if self.done_rows < self.total:
            for index, count in zip(indices, valid_counts, strict=True):
                self.valid_counts[index] = count
        if self.role_rows is not None:
            self.role_rows[self.position:end] = [
                self.role_codes[self.roles[self.locations[index][0]]] for index in indices]
        self.position = end

    def step(self, norm: Any) -> None:
        if isinstance(norm, float):
            self.norms[self.steps] = norm
        else:
            self.norms[self.steps].copy_(norm.detach())
        self.steps += 1

    def finish_batch(self, *, end_epoch: bool) -> None:
        if end_epoch:
            self.epoch_clocks.append((self.epoch_started, self._clock()))
        if end_epoch or self.steps == self.block_steps:
            self._reduce()

    def _reduce(self) -> None:
        torch = self.torch
        rows = self.rows[:self.position].to(torch.float64)
        norms = self.norms[:self.steps]
        # Both packers make the candidate mask true on exactly the token-table
        # prefix and false on padding. The counts come from that prefix length.
        counts = torch.from_numpy(self.counts[:self.position].astype(np.float64)).to(
            self.tensor_device, non_blocking=True)
        eligible = counts > 1
        entropy = rows[:, 2]
        normalized = torch.where(eligible, entropy / counts.clamp_min(2).log(), 0.)
        pair = torch.stack((rows[:, 3], rows[:, 5]), dim=1)
        batches, step_totals = self._minibatch_statistics(pair, norms)
        totals = torch.cat((
            rows.sum(0),
            torch.stack((entropy.square().sum(), normalized.sum(), normalized.square().sum(), eligible.sum())),
            step_totals,
        ))
        if self.role_totals is not None:
            assert self.role_rows is not None
            codes = torch.from_numpy(self.role_rows[:self.position].copy()).to(self.tensor_device, non_blocking=True)
            values = torch.stack((rows[:, 1], entropy, normalized, eligible,
                rows[:, 3], rows[:, 5], torch.ones_like(entropy), counts), dim=1)
            self.role_totals.index_add_(0, codes, values)
        batch_offset = -self.done_steps % self.batch_stride
        entropy_offset = -self.done_rows % self.entropy_stride
        per_batch = batches[batch_offset::self.batch_stride]
        per_norm = norms[batch_offset::self.batch_stride]
        normalized_samples = torch.where(eligible, normalized, torch.nan)[entropy_offset::self.entropy_stride]
        packed = torch.cat((totals, per_batch.flatten(), per_norm, normalized_samples))
        self.blocks.append((self.steps, self.position, len(per_batch), len(normalized_samples)))
        self.buffers.append(packed)
        self.done_steps += self.steps
        self.done_rows += self.position
        self.position = self.steps = 0

    def _minibatch_statistics(self, pair: Any, norms: Any) -> tuple[Any, Any]:
        torch = self.torch
        if not self.steps:
            # A wide logical minibatch may span several diagnostic blocks.
            # Carry endpoint-weighted KL/clip sums until its optimizer step.
            self.partial_rows += self.position
            assert self.partial_pair is not None
            self.partial_pair.add_(pair.sum(0))
            empty_stats = pair.new_zeros(12)
            empty_stats[2] = torch.inf
            empty_stats[3] = -torch.inf
            empty_stats[10:] = -torch.inf
            return pair[:0], empty_stats
        if self.partial_rows:
            assert self.partial_pair is not None
            batches = (self.partial_pair + pair.sum(0, keepdim=True)) / (self.partial_rows + self.position)
            self.partial_pair.zero_()
            self.partial_rows = 0
        else:
            block_end = (self.steps - 1) * self.batch
            full = pair[:block_end].reshape(self.steps - 1, self.batch, 2).mean(1)
            batches = torch.cat((full, pair[block_end:].mean(0, keepdim=True)))
        clip_scale = (self.limit / (norms + 1e-6)).clamp(max=1.)
        norms64 = norms.to(torch.float64)
        totals = torch.cat((torch.stack((norms64.sum(), norms64.square().sum(), norms.min(), norms.max(),
            (clip_scale < 1).sum(), clip_scale.sum(dtype=torch.float64))),
            batches.sum(0), batches.square().sum(0), batches.max(0).values))
        return batches, totals

    def _seconds(self, clocks: tuple[Any, Any]) -> float:
        start, end = clocks
        return end - start if self.device == 'cpu' else start.elapsed_time(end) / 1000.

    def payload(self) -> Json:
        parts_to_transfer = list(self.buffers)
        if self.role_totals is not None:
            parts_to_transfer.append(self.role_totals.flatten())
        if self.final is not None:
            parts_to_transfer.append((self.final / self.total).to(self.tensor_device))
        row = self.torch.cat(parts_to_transfer).cpu().numpy()
        summary_width = 22
        per_epoch: list[Json] = []
        summaries, batch_samples, norm_samples, entropy_samples = [], [], [], []
        begin = epoch_rows = epoch_steps = 0
        epoch_parts = []
        for steps, rows, batch_sample_count, entropy_sample_count in self.blocks:
            summary = row[begin:begin + summary_width]
            summaries.append(summary)
            epoch_parts.append(summary)
            begin += summary_width
            batch_samples.append(row[begin:begin + 2 * batch_sample_count].reshape(-1, 2))
            begin += 2 * batch_sample_count
            norm_samples.append(row[begin:begin + batch_sample_count])
            begin += batch_sample_count
            entropy_samples.append(row[begin:begin + entropy_sample_count])
            begin += entropy_sample_count
            epoch_steps += steps
            epoch_rows += rows
            if epoch_rows == self.total:
                per_epoch.append(self._epoch(np.stack(epoch_parts), epoch_steps, len(per_epoch)))
                epoch_rows = epoch_steps = 0
                epoch_parts.clear()
        parts = np.stack(summaries)
        total = parts.sum(0)
        normalized_count = int(total[9])
        update: Json = dict(self.source.get('update', {}))
        update.update({
            'gradient/grad_norm_std': _std(total[10], total[11], self.done_steps),
            'gradient/grad_norm_min': float(parts[:, 12].min()),
            'gradient/gradient_clipping_count': int(total[14]),
            'gradient/gradient_clipping_rate': float(total[14] / self.done_steps),
            'gradient/gradient_clipping_scale_mean': float(total[15] / self.done_steps),
            'gradient/max_grad_norm': self.limit,
            'entropy/entropy_std': _std(total[2], total[6], self.done_rows),
            'entropy/valid_action_count_mean': float(self.valid_counts.mean()),
            'entropy/valid_action_count_max': int(self.valid_counts.max()),
            'entropy/single_action_count': int(np.count_nonzero(self.valid_counts == 1)),
            'progress/optimizer_step_delta': self.done_steps,
            'progress/effective_epochs': len(per_epoch),
            'progress/processed_samples': self.done_rows,
            'progress/minibatch_size_actual_mean': self.total / self.batch_steps,
            'progress/minibatch_size_actual_min': self.total - (self.batch_steps - 1) * self.batch,
            'progress/minibatch_size_actual_max': self.batch,
        })
        update['gradient/grad_norm_p50'], update['gradient/grad_norm_p95'] = _percentiles(
            np.concatenate(norm_samples), (50, 95))
        if self.batch_stride > 1:
            update['gradient/percentile_stride'] = self.batch_stride
            update['policy/minibatch_percentile_stride'] = self.batch_stride
        action_p50, action_p95 = _percentiles(self.valid_counts, (50, 95))
        update.update({'entropy/valid_action_count_p50': action_p50, 'entropy/valid_action_count_p95': action_p95})
        sampled_batches = np.concatenate(batch_samples)
        for index, name in enumerate(('approx_kl', 'clip_fraction')):
            update[f'policy/{name}_std'] = _std(total[16 + index], total[18 + index], self.done_steps)
            update[f'policy/{name}_p95'], = _percentiles(sampled_batches[:, index], (95,))
            update[f'policy/{name}_max'] = float(parts[:, 20 + index].max())
        if normalized_count:
            update['entropy/normalized_entropy_mean'] = float(total[7] / normalized_count)
            update['entropy/normalized_entropy_std'] = _std(total[7], total[8], normalized_count)
            if self.entropy_stride > 1:
                update['entropy/normalized_entropy_percentile_stride'] = self.entropy_stride
            sampled_entropy = np.concatenate(entropy_samples)
            sampled_entropy = sampled_entropy[np.isfinite(sampled_entropy)]
            if len(sampled_entropy):
                update['entropy/normalized_entropy_p50'], update['entropy/normalized_entropy_p95'] = (
                    _percentiles(sampled_entropy, (50, 95)))
        if self.final_clock is not None:
            update['timing/final_policy_seconds'] = self._seconds(self.final_clock)
        if self.final is not None:
            kl, clip = row[-2:].tolist()
            if math.isfinite(kl):
                update.update({'policy/final_approx_kl': kl, 'policy/final_clip_fraction': clip})
        if self.device != 'cpu':
            update['resources/peak_gpu_memory_allocated'] = self.torch.cuda.max_memory_allocated(self.device)
            update['resources/peak_gpu_memory_reserved'] = self.torch.cuda.max_memory_reserved(self.device)
        opponents = {role: dict(values) for role, values in self.source.get('opponents', {}).items()}
        for index, name in enumerate(self.role_names):
            offset = begin + 8 * index
            mse, entropy, normalized, eligible, kl, clip, count, actions = row[offset:offset + 8]
            if count:
                target = opponents.setdefault(name, {})
                target.update(value_mse=float(mse / count), entropy=float(entropy / count),
                    approx_kl=float(kl / count), clip_fraction=float(clip / count),
                    valid_action_count_mean=float(actions / count))
                if eligible:
                    target['normalized_entropy'] = float(normalized / eligible)
        return {'schema_version': 1, 'update': update, 'epochs': per_epoch, 'opponents': opponents}

    def _epoch(self, parts: Any, steps: int, index: int) -> Json:
        total = parts.sum(0)
        result: Json = dict(zip(_LOSS_NAMES, (total[:6] / self.total).tolist(), strict=True))
        result['value_loss'] = self.value_coefficient * result['value_mse']
        result.update({
            'grad_norm_mean': float(total[10] / steps),
            'grad_norm_max': float(parts[:, 13].max()),
            'gradient_clipping_rate': float(total[14] / steps),
            'optimizer_steps': steps,
            'processed_samples': self.total,
            'epoch_seconds': self._seconds(self.epoch_clocks[index]),
        })
        if total[9]:
            result['normalized_entropy'] = float(total[7] / total[9])
        return result
