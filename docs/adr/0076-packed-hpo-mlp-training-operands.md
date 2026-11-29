# 0076 Packed HPO MLP training operands and candidate activations

Status: Accepted. The scope is the admitted, non-streamed native CUDA HPO
MLP training group.

## Context

The 256-game HPO6 benchmark spends most of the update in launches, frame
encoding and Autograd. Two bounded CPU/CUDA traces show about 9–12% GPU
activity within their measured windows and about 46,000–48,000 GPU kernels
per 36 groups. The host trace includes 1,236 integer one-hot operations
and 78 calls to the candidate scorer during backward. The profiling
overhead affects the measured GPU activity fractions.

Width 16 and the existing candidate padding rule produced 927 groups across
164 logical minibatches. Width 32 produced 786 groups and shortened the update,
but changed losses and gradients within the first logical minibatch before
Adam, as well as the saved weights and moments after the update.

## Decision

On the admitted native HPO CUDA MLP path, construct the existing fixed-width
categorical operands directly in FP32. The packed Rust operands carry the
validated vocabulary IDs and PAD index zero. The scatter writes only into
newly allocated FP32 tensors. Other input routes use the existing encoding.

Retain the ordinary Autograd activations of the existing candidate scorer
when the padded group fits one configured candidate chunk. The grouped
estimate already covers the scorer's features, projection, gathers and each
actor layer. The input owner retains the window through its backward.
Groups with multiple candidate chunks use the checkpointed scorer.

This qualifies the checkpointing rule of [ADR0046](0046-standard-bounded-ppo-updates.md)
for the single packed HPO MLP chunk. The original device and tensor limits,
logical minibatches, optimizer and Source owners continue to govern the
update. The benchmark records width 32 as a numerical variant.

## Verification

See [the verification record](../verification/ppo-update-adoption.md) for
normal-path timings, allocator peaks, exact gradient and saved-state checks,
and the architecture and correctness reviews.
