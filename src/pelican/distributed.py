"""Synchronize replicated model parameters and average gradients."""

import torch
import torch.distributed as dist


@torch.no_grad()
def broadcast_replicated_state(model):
    """Rank-dependent data seeds must not produce different initial replicas."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    for tensor in list(model.parameters()) + list(model.buffers()):
        if getattr(tensor, "device_mesh", None) is None and tensor.numel():
            if tensor.device.type == "cpu" and dist.get_backend() == "nccl":
                # Some frozen modules keep nonpersistent CPU buffers.
                transfer = tensor.to(torch.device("cuda", torch.cuda.current_device()))
                dist.broadcast(transfer, src=0)
                tensor.copy_(transfer.cpu())
            else:
                dist.broadcast(tensor, src=0)


@torch.no_grad()
def sync_replicated_gradients(trainables):
    """Average across all ranks, including zero contribution from unused heads.

    A rank can have unused parameters. Skipping its
    collective locally would deadlock or pair different parameter reductions.
    Preserve None only when every rank leaves the parameter unused (no decay).
    FSDP owns DTensor reductions and is intentionally excluded here.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    parameters = [p for p in trainables if getattr(p, "device_mesh", None) is None]
    if not parameters:
        return
    present = torch.tensor(
        [p.grad is not None for p in parameters],
        device=parameters[0].device,
        dtype=torch.int32,
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    for parameter, used in zip(parameters, present.tolist()):
        if not used:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.div_(dist.get_world_size())
