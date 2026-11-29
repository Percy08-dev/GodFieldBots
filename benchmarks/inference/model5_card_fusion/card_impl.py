"""Disposable implementations of the Model5 W8 card-feature tensor branch.

Each runner takes (categories, numerics, present, mask, order) and returns
(FP32 cards [B,18,151], FP32 metadata [B,18,7]) on the current device stream.
Native serving supplies nonnegative int64 category IDs in the 512-row lookup
table, with membership IDs in [0, 4]. Synthetic qualification also exercises
valid negative lookup indices in [-512, -1] in the other category columns to
check PyTorch's wraparound indexing. True masks denote populated slots.
"""

from __future__ import annotations

import torch

POSITIONS = 18
NUMERICS = 26
CATEGORIES = 11
BITS = 9
MEMBERSHIP_COLUMN = 10
MEMBERSHIP_WIDTH = 5
CARD_WIDTH = 2 * NUMERICS + CATEGORIES * BITS
META_WIDTH = MEMBERSHIP_WIDTH + 2


def make_lookup(device):
    indices = torch.arange(1 << BITS, device=device)[:, None]
    shifts = torch.arange(BITS, device=device)
    return ((indices >> shifts) & 1).float()


def validate(categories, numerics, present, mask, order, *, require_cuda=True):
    if numerics.ndim != 3 or not 1 <= numerics.shape[0] <= 32:
        raise ValueError("card fusion requires B in [1,32]")
    b = numerics.shape[0]
    device = numerics.device
    if require_cuda and device.type != "cuda":
        raise ValueError("card fusion requires one CUDA device")
    for actual, dtype, shape in (
        (categories, torch.int64, (b, POSITIONS, CATEGORIES)),
        (numerics, torch.float32, (b, POSITIONS, NUMERICS)),
        (present, torch.float32, (b, POSITIONS, NUMERICS)),
        (mask, torch.bool, (b, POSITIONS)),
        (order, torch.float32, (b, POSITIONS)),
    ):
        if (
            actual.device != device
            or actual.dtype != dtype
            or actual.shape != shape
            or not actual.is_contiguous()
        ):
            raise ValueError("card fusion requires original contiguous final-dtype card bank views")


def lookup_eager(bits):
    """Use the exact original gather, concatenate, scatter and mask operations."""

    def features(categories, numerics, present, mask, order):
        excluded = ~mask[..., None]
        cards = torch.cat(
            (numerics.asinh(), present, bits[categories].flatten(-2)), dim=-1
        ).masked_fill_(excluded, 0)
        index = categories[..., MEMBERSHIP_COLUMN]
        membership = index.new_zeros((*index.shape, MEMBERSHIP_WIDTH), dtype=torch.float32)
        membership.scatter_(-1, index.unsqueeze(-1), 1.0)
        metadata = torch.cat(
            (membership, mask[..., None].to(torch.float32), order.asinh()[..., None]), dim=-1
        ).masked_fill_(excluded, 0)
        return cards, metadata

    return features


def independent_reference(categories, numerics, present, mask, order):
    """Calculate the feature contract independently with signed shifts and comparisons."""
    shifts = torch.arange(BITS, device=categories.device, dtype=torch.int64)
    category_bits = ((categories[..., None] >> shifts) & 1).to(torch.float32).flatten(-2)
    member_ids = torch.arange(MEMBERSHIP_WIDTH, device=categories.device, dtype=torch.int64)
    membership = (categories[..., MEMBERSHIP_COLUMN, None] == member_ids).to(torch.float32)
    cards = torch.cat((numerics.asinh(), present, category_bits), -1)
    metadata = torch.cat(
        (membership, mask[..., None].to(torch.float32), order.asinh()[..., None]), -1
    )
    return cards.masked_fill(~mask[..., None], 0), metadata.masked_fill(~mask[..., None], 0)


def _make_triton():
    # Delay importing the optional compiler in eager/compile-only runs.
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(
        do_not_specialize=["slot_count"],
        do_not_specialize_on_alignment=[
            "CATEGORIES_PTR",
            "NUMERICS_PTR",
            "PRESENT_PTR",
            "MASK_PTR",
            "ORDER_PTR",
            "CARDS_PTR",
            "META_PTR",
        ],
    )
    def kernel(
        CATEGORIES_PTR,
        NUMERICS_PTR,
        PRESENT_PTR,
        MASK_PTR,
        ORDER_PTR,
        CARDS_PTR,
        META_PTR,
        slot_count,
        BLOCK_SLOTS: tl.constexpr,
    ):
        slot = tl.program_id(0) * BLOCK_SLOTS + tl.arange(0, BLOCK_SLOTS)
        in_range = slot < slot_count
        valid = tl.load(MASK_PTR + slot, in_range, other=False)
        row = slot[:, None]

        field = tl.arange(0, 32)[None, :]
        numeric_mask = valid[:, None] & (field < 26)
        output_numeric_mask = in_range[:, None] & (field < 26)
        x = tl.load(NUMERICS_PTR + row * 26 + field, numeric_mask, other=0.0)
        p = tl.load(PRESENT_PTR + row * 26 + field, numeric_mask, other=0.0)
        tl.store(CARDS_PTR + row * 151 + field, libdevice.asinh(x), output_numeric_mask)
        tl.store(CARDS_PTR + row * 151 + 26 + field, p, output_numeric_mask)

        bit_field = tl.arange(0, 128)[None, :]
        category_slot = bit_field // 9
        bit_index = bit_field % 9
        source = tl.load(
            CATEGORIES_PTR + row * 11 + category_slot, valid[:, None] & (bit_field < 99), other=0
        ).to(tl.int32)
        bit = ((source >> bit_index) & 1).to(tl.float32)
        tl.store(CARDS_PTR + row * 151 + 52 + bit_field, bit, in_range[:, None] & (bit_field < 99))

        member = tl.load(CATEGORIES_PTR + slot * 11 + 10, valid, other=0)
        member_col = tl.arange(0, 8)[None, :]
        membership = ((member[:, None] == member_col) & valid[:, None]).to(tl.float32)
        tl.store(META_PTR + row * 7 + member_col, membership, in_range[:, None] & (member_col < 5))
        tl.store(META_PTR + slot * 7 + 5, valid.to(tl.float32), in_range)
        order = tl.load(ORDER_PTR + slot, valid, other=0.0)
        tl.store(META_PTR + slot * 7 + 6, libdevice.asinh(order), in_range)

    def features(categories, numerics, present, mask, order):
        batch = categories.shape[0]
        cards = torch.empty(
            (batch, POSITIONS, CARD_WIDTH), device=numerics.device, dtype=torch.float32
        )
        metadata = torch.empty(
            (batch, POSITIONS, META_WIDTH), device=numerics.device, dtype=torch.float32
        )
        slots = batch * POSITIONS
        kernel[(triton.cdiv(slots, 4),)](
            categories,
            numerics,
            present,
            mask,
            order,
            cards,
            metadata,
            slots,
            4,
            num_warps=4,
            enable_fp_fusion=False,
            enable_reflect_ftz=False,
        )
        return cards, metadata

    features.kernel = kernel
    return features


def make_runner(mode, *, bits=None, checked=False):
    """Construct a runner. Each invocation allocates its feature outputs."""
    if mode in ("eager", "compile"):
        if bits is None or bits.shape != (1 << BITS, BITS) or bits.dtype != torch.float32:
            raise ValueError("eager and compile require the original [512,9] FP32 bit lookup")
        runner = lookup_eager(bits)
        if mode == "compile":
            runner = torch.compile(
                runner,
                fullgraph=True,
                dynamic=True,
                options={
                    "triton.cudagraphs": False,
                    "max_autotune": False,
                    "max_autotune_gemm": False,
                    "max_autotune_pointwise": False,
                    "use_fast_math": False,
                },
            )
    elif mode == "triton":
        runner = _make_triton()
    else:
        raise ValueError(f"unknown card feature variant {mode!r}")

    if not checked:
        return runner

    def checked_runner(categories, numerics, present, mask, order):
        validate(categories, numerics, present, mask, order)
        if bits is not None and bits.device != numerics.device:
            raise ValueError("card feature lookup differs from input device")
        return runner(categories, numerics, present, mask, order)

    return checked_runner
