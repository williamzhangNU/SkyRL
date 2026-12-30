"""Detect rank permutations in small NCCL collectives before training."""

ALL_GATHER_TOTAL_BYTES = (16 * 1024, 256 * 1024, 1024 * 1024)
REDUCE_SCATTER_TOTAL_BYTES = (4 * 1024, 64 * 1024, 1024 * 1024)


def verify_collective_rank_order(group=None) -> None:
    try:
        import torch
        import torch.distributed as dist
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return
        raise

    if not dist.is_initialized() or (world_size := dist.get_world_size(group)) <= 1:
        return
    rank = dist.get_rank(group)
    backend = dist.get_backend(group)
    use_cuda = "nccl" in str(backend).lower()
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            f"NCCL backend {backend!r} configured without an available CUDA device."
        )
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if use_cuda
        else torch.device("cpu")
    )
    gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    scatter = getattr(dist, "reduce_scatter_single", dist.reduce_scatter_tensor)
    offsets = (
        torch.arange(1, world_size + 1, dtype=torch.int32, device=device)[:, None]
        * 1024
    )
    failure = None

    # Finish the same sequence on every rank even when only one rank sees corruption.
    for op, sizes in (
        ("all_gather", ALL_GATHER_TOTAL_BYTES),
        ("reduce_scatter", REDUCE_SCATTER_TOTAL_BYTES),
    ):
        for total_bytes in sizes:
            n = max(1, total_bytes // (4 * world_size))
            idx = torch.arange(n, dtype=torch.int32, device=device) % 97
            local = (rank + 1) * 1024 + idx
            chunks = offsets + idx
            if op == "all_gather":
                recv = torch.empty_like(chunks)
                gather(recv.flatten(), local, group=group)
                expected = chunks
            else:
                recv = torch.empty_like(local)
                scatter(recv, chunks.flatten(), op=dist.ReduceOp.SUM, group=group)
                expected = world_size * local
            if not torch.equal(recv, expected) and failure is None:
                bad_elems = (recv != expected).sum().item()
                failure = f"{op} total_bytes={total_bytes} bad_elems={bad_elems}"

    flag = torch.tensor([int(failure is not None)], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
    if flag.item() > 0:
        raise RuntimeError(
            f"NCCL collective corruption on rank={rank} world_size={world_size}, "
            f"{failure or 'mismatch on another rank'}. Check physical GPU rank order."
        )
