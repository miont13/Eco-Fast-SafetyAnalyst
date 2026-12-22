"""Exports that ai2-olmo-core expects from torch.distributed.tensor, which is empty in PyTorch 2.4.0."""
from torch.distributed._tensor import (
    DTensor,
    Placement,
    Replicate,
    Shard,
    distribute_module,
    distribute_tensor,
)
