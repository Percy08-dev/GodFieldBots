"""Exercise the three Model5 card runners, including bank offsets and CUDA streams.

Run with the disposable pinned runtime:
  python -I qualify_cards.py --out RESULT.json [--bench-reps 3]
Trusted real-tape qualification is separate through run_card_replay.py with the
intermediate check enabled. This script allocates synthetic CUDA batch banks.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from card_impl import MEMBERSHIP_COLUMN, independent_reference, make_lookup, make_runner

from gf_common.structured_layout import CORRECTED_CARD_INSTANCE_LAYOUT
from gf_models.rust_player_batch import BatchInputs, BatchShape

NAMES = ("card_categories", "card_numerics", "card_present", "card_mask", "card_order")
BATCHES = (1, 3, 7, 17, 32)
PATTERNS = ("none", "mixed", "all")


def host_bank(batch, pattern, *, seed):
    generator = torch.Generator().manual_seed(seed)
    shape = BatchShape(32, 64, 16)
    plan = BatchInputs.compile(shape, positions=18, layout=CORRECTED_CARD_INSTANCE_LAYOUT)
    prefix = 3 + batch % 7
    roots = {
        dtype: torch.zeros(
            size + prefix, dtype=torch.from_numpy(np.empty(0, dtype=dtype)).dtype, pin_memory=True
        )
        for dtype, size in plan.sizes.items()
    }
    views = plan.views({dtype: tensor[prefix:] for dtype, tensor in roots.items()})
    categories, numerics, present, mask, order = (views[name][:batch] for name in NAMES)
    categories.random_(-512, 512, generator=generator)
    categories[..., MEMBERSHIP_COLUMN].random_(0, 5, generator=generator)
    categories[0, 0, :MEMBERSHIP_COLUMN] = torch.tensor(
        [-512, -511, -257, -256, -2, -1, 0, 1, 255, 511]
    )
    numerics.normal_(0, 8, generator=generator)
    present.normal_(generator=generator)
    order.normal_(generator=generator)
    if pattern == "all":
        mask.fill_(True)
    elif pattern == "mixed":
        mask.copy_(torch.rand(mask.shape, generator=generator) > 0.55)
        mask[:, 0] = True
        mask[:, 1] = False
    elif pattern != "none":
        raise ValueError(f"unknown mask pattern {pattern}")
    numbers = torch.tensor(
        [
            -torch.finfo(torch.float32).max,
            -10.5,
            -1e-4,
            -1e-20,
            -0.0,
            0.0,
            1e-20,
            1e-4,
            10.5,
            torch.finfo(torch.float32).max,
        ]
    )
    numerics[0, 0, : len(numbers)] = numbers
    order[0, : len(numbers)] = numbers
    numerics.masked_fill_(~mask[..., None], float("nan"))
    present.masked_fill_(~mask[..., None], float("inf"))
    order.masked_fill_(~mask, float("-inf"))
    return plan, roots, prefix


def to_cuda(plan, roots, offset, batch, *, copy_stream, score_stream, staged):
    if staged:
        with torch.cuda.stream(copy_stream):
            gpu = {dtype: bank.to("cuda:0", non_blocking=True) for dtype, bank in roots.items()}
            available = torch.cuda.Event()
            available.record()
        score_stream.wait_event(available)
    else:
        with torch.cuda.stream(score_stream):
            gpu = {dtype: bank.to("cuda:0") for dtype, bank in roots.items()}
    views = plan.views({dtype: tensor[offset:] for dtype, tensor in gpu.items()})
    return tuple(views[name][:batch] for name in NAMES)


def verify_outputs(args, result, reference):
    categories, _, _, mask, _ = args
    b = categories.shape[0]
    cards, metadata = result
    want_cards, want_meta = reference
    assert cards.dtype == metadata.dtype == torch.float32
    assert cards.shape == (b, 18, 151) and metadata.shape == (b, 18, 7)
    assert cards.is_contiguous() and metadata.is_contiguous()
    torch.testing.assert_close(cards, want_cards, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(metadata, want_meta, rtol=1e-6, atol=1e-6)
    assert torch.equal(cards[..., 26:], want_cards[..., 26:])
    assert torch.equal(metadata[..., :6], want_meta[..., :6])
    assert not cards[~mask].count_nonzero().item()
    assert not metadata[~mask].count_nonzero().item()
    # Absolute tolerances do not distinguish a small negative from +0.
    # Check the sign of every nonzero reference, including tiny inputs.
    for actual, desired in (
        (cards[..., :26], want_cards[..., :26]),
        (metadata[..., -1], want_meta[..., -1]),
    ):
        live = desired != 0
        assert torch.equal(torch.signbit(actual[live]), torch.signbit(desired[live]))
    return (
        (cards[..., :26] - want_cards[..., :26]).abs().max().item(),
        (metadata[..., -1] - want_meta[..., -1]).abs().max().item(),
    )


def timings(runner, fixtures, stream, reps, sweeps):
    runs = []
    with torch.cuda.stream(stream):
        for _ in range(reps):
            begin, done = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            at, cpu = perf_counter_ns(), thread_time_ns()
            for _ in range(sweeps):
                for args in fixtures:
                    result = runner(*args)
                    del result
            host, host_cpu = perf_counter_ns() - at, thread_time_ns() - cpu
            done.record()
            done.synchronize()
            runs.append(
                {
                    "gpu_interval_ms": begin.elapsed_time(done),
                    "host_submit_ms": host / 1e6,
                    "host_thread_cpu_ms": host_cpu / 1e6,
                    "calls": len(fixtures) * sweeps,
                }
            )
    return {"runs": runs, "median": {k: median(r[k] for r in runs) for k in runs[0]}}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bits = make_lookup("cuda:0")
    runners = {mode: make_runner(mode, bits=bits, checked=True) for mode in args.modes}
    default = torch.cuda.default_stream()
    copy = torch.cuda.Stream()
    scorer = torch.cuda.Stream()
    scorer.wait_stream(default)
    records = []
    warm_fixtures = []
    for idx, (batch, pattern) in enumerate(
        (batch, pattern) for batch in BATCHES for pattern in PATTERNS
    ):
        plan, roots, prefix = host_bank(batch, pattern, seed=867 + idx)
        for staged, score in ((False, default), (True, scorer)):
            operands = to_cuda(
                plan, roots, prefix, batch, copy_stream=copy, score_stream=score, staged=staged
            )
            assert all(
                value.storage_offset() >= prefix and value.is_contiguous() for value in operands
            )
            with torch.cuda.stream(score):
                reference = independent_reference(*operands)
                maxima = {}
                for mode, runner in runners.items():
                    evaluated = runner(*operands)
                    maxima[mode] = verify_outputs(operands, evaluated, reference)
                    del evaluated
            records.append(
                {
                    "batch": batch,
                    "mask": pattern,
                    "independent_copy_stream": staged,
                    "score_stream": score.cuda_stream,
                    "offsets": [value.storage_offset() for value in operands],
                    "numeric_order_max_abs": maxima,
                }
            )
            if not staged and pattern == "mixed" and args.bench_reps:
                warm_fixtures.append(operands)
    bench = {}
    if args.bench_reps:
        for mode in args.modes:
            backend = make_runner(mode, bits=bits, checked=False)
            with torch.cuda.stream(default):
                for operands in warm_fixtures:
                    result = backend(*operands)
                    del result
            default.synchronize()
            bench[mode] = timings(backend, warm_fixtures, default, args.bench_reps, args.sweeps)
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": importlib.metadata.version("triton"),
        "device": torch.cuda.get_device_name(0),
        "gpu_capability": torch.cuda.get_device_capability(0),
        "card_impl_sha256": sha256(
            Path(__file__).with_name("card_impl.py").read_bytes()
        ).hexdigest(),
        "qualification_cases": records,
        "bench_same_populated_fixtures": bench,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("eager", "compile", "triton"),
        default=("eager", "compile", "triton"),
    )
    parser.add_argument("--bench-reps", type=int, default=0)
    parser.add_argument("--sweeps", type=int, default=20)
    args = parser.parse_args()
    if args.bench_reps < 0 or args.sweeps < 1 or args.out.exists():
        parser.error("bench-reps must be nonnegative, sweeps positive, and output new")
    data = run(args)
    with args.out.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
