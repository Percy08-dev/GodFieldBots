# 0077 Expand packed HPO categories together and graph the fixed frame prefix

Status: Accepted for the measured native CUDA HPO MLP profile.

## Context

The input-optimized MLP workload has 927 physical groups in its first
update. Although the complete frame and candidate data have 925 exact
geometries, the state, card and hand-attention prefix has 433 calls at width
16. The event lengths and candidate widths remain dynamic. The two
diagnostic CUDA windows show that the device spends most of the observed
elapsed time between short GPU activities. The CPU trace attributes a
meaningful share of launches to that fixed prefix and its backward.

The 2,621 selected frames are unique within each epoch on this workload.
The same immutable input fields recur across four epochs. Keeping all
expanded one-hot features would retain about 94 MiB for frames alone.
Keeping encoded frame outputs would cross learner parameter updates.

## Decision

For native CUDA packed HPO MLPs, build the categorical families as one FP32
scatter each. The existing vocabulary widths define disjoint offsets in the
final concatenated feature layout. The learner owns the small immutable
offset tensors inside the original update, and the group owns the new
FP32 roots through backward as before.

On the measured RTX 5070 Ti, pinned Torch/CUDA, native allocator and
matching model and input layout, capture one width-16 fixed frame prefix
with `make_graphed_callables`. Its state encoder, card embeddings and
hand attention use the learner's original parameters. The original event
packing, GRU, frame projection, heads and loss run at their existing
boundaries. The same per-group backward, clipping and Adam schedule apply.
Copy a newly installed first leaf gradient out of its static slot before
another replay.

Before capture and before subsequent group packing, apply the existing
admission to the original group plus the measured 24 MiB private pool and
its exact fixed input and output-gradient storage. If a later group needs
that space, retire the graph once before its original eager packing.
The group planner keeps the same membership, order, size and capacity rules.

The original update-end fence precedes successful graph retirement. Failed
updates retain the graph and any earlier cleanup owner through the existing
device failure custody. That owner fences and releases stopped aliases and
any first leaf grad still borrowing a graph slot before retiring the pool.
The scope of each graph is one update. The capture takes about 0.03 seconds;
retirement frees the pool before export and the next collection.

## Verification

See [the verification record](../verification/ppo-update-adoption.md) for the
fixed-input matrix, CUDA launches, cold and consecutive timings, numerical
receipts and independent reviews.
