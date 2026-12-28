"""FP32 AdamW with whole-parameter ZeRO-1 ownership and BF16 compute copies.

Each owner updates its FP32 masters and broadcasts the compute weights.
Resume requires the same rank count and parameter ordering.
"""

import copy
import hashlib
import json
import time

import torch
import torch.distributed as dist

FORMAT = "pelican-fp32-master-adam-zero1-v1"


def assign_owners(sizes, world_size):
    if world_size < 1 or any(n < 1 for n in sizes):
        raise ValueError("Invalid optimizer partition")
    loads, owners = [0] * world_size, [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        owner = min(range(world_size), key=lambda r: (loads[r], r))
        owners[i] = owner
        loads[owner] += sizes[i]
    return owners, loads


class MasterAdamW(torch.optim.Optimizer):
    def __init__(self, parameters, *, lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, names=None):
        parameters = list(parameters)
        if not parameters or any(hasattr(p, "device_mesh") for p in parameters):
            raise ValueError("Only nonempty replicated parameters are supported")
        if len({p.device for p in parameters}) != 1:
            raise ValueError("One device per optimizer is required")
        if any(p.dtype not in (torch.bfloat16, torch.float32) for p in parameters):
            raise ValueError("Expected BF16 or FP32 compute parameters")
        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world = dist.get_world_size() if self.distributed else 1
        self.parameters = parameters
        self.names = list(names) if names is not None else [str(i) for i in range(len(parameters))]
        if len(self.names) != len(parameters) or len(set(self.names)) != len(self.names):
            raise ValueError("Unique parameter names required")
        self.owners, self.loads = assign_owners([p.numel() for p in parameters], self.world)
        self.owned_indices = [i for i, owner in enumerate(self.owners) if owner == self.rank]
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            maximize=False,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=parameters[0].is_cuda,
        )
        super().__init__(parameters, defaults)
        self.masters = [
            torch.nn.Parameter(parameters[i].detach().float().clone()) for i in self.owned_indices
        ]
        self.inner = torch.optim.AdamW(self.masters, **defaults) if self.masters else None
        signature = [(n, list(p.shape), str(p.dtype)) for n, p in zip(self.names, parameters)]
        self.signature = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.last_timing = {}

    def _refresh_state(self):
        for i, master in zip(self.owned_indices, self.masters):
            state = self.inner.state.get(master)
            if state:
                self.state[self.parameters[i]] = {**state, "fp32_master": master.detach()}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Closures are not supported")
        start = time.perf_counter()
        if self.inner is not None:
            self.inner.param_groups[0].update(
                {k: v for k, v in self.param_groups[0].items() if k != "params"}
            )
            for i, master in zip(self.owned_indices, self.masters):
                grad = self.parameters[i].grad
                if grad is not None and grad.is_sparse:
                    raise ValueError("Sparse gradients are not supported")
                master.grad = None if grad is None else grad.detach().float()
            self.inner.step()
            for i, master in zip(self.owned_indices, self.masters):
                if master.grad is not None:
                    self.parameters[i].copy_(master)
            self.inner.zero_grad(set_to_none=True)
            self._refresh_state()
        updated = time.perf_counter()
        if self.distributed:
            # Bounded in-flight collectives; every rank uses identical ordering.
            pending = []
            for p, owner in zip(self.parameters, self.owners):
                pending.append(dist.broadcast(p, src=owner, async_op=True))
                if len(pending) == 16:
                    for work in pending:
                        work.wait()
                    pending.clear()
            for work in pending:
                work.wait()
        self.last_timing = dict(
            adam_enqueue_ms=1000 * (updated - start),
            broadcast_enqueue_wait_ms=1000 * (time.perf_counter() - updated),
        )

    def state_dict(self):
        self._refresh_state()
        state = super().state_dict()
        state["master_precision"] = dict(format=FORMAT, parameter_signature=self.signature)
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if len(groups) != 1 or len(groups[0]["params"]) != len(self.parameters):
            raise ValueError("Optimizer parameter order/group count changed")
        for key in ("betas", "eps", "weight_decay", "amsgrad", "maximize"):
            if groups[0].get(key, False) != self.param_groups[0].get(key, False):
                raise ValueError("Adam hyperparameter changed: " + key)
        marker = state_dict.get("master_precision")
        if marker is not None and marker != dict(format=FORMAT, parameter_signature=self.signature):
            raise ValueError("Master checkpoint format or parameter identity changed")
        ids = groups[0]["params"]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate checkpoint parameter IDs")
        states = {int(k): v for k, v in state_dict["state"].items()}
        required = {ids[i] for i in self.owned_indices}
        if not required <= set(states) <= set(ids):
            raise ValueError("Checkpoint must contain every locally owned Adam state")
        for i, key in enumerate(ids):
            if key not in states:
                continue
            old = states[key]
            if ("fp32_master" in old) != (marker is not None):
                raise ValueError("Missing/unmarked FP32 master; refusing lossy recovery")
            for field in ("exp_avg", "exp_avg_sq") + (("fp32_master",) if marker else ()):
                if old[field].shape != self.parameters[i].shape:
                    raise ValueError("Checkpoint state shape changed: " + field)
                if marker and old[field].dtype != torch.float32:
                    raise ValueError("Master checkpoint state must be FP32")
            step = float(old["step"].item())
            if not step.is_integer() or step < 0:
                raise ValueError("Invalid Adam counter")
        self.param_groups[0].update({k: copy.deepcopy(v) for k, v in groups[0].items() if k != "params"})
        self.param_groups[0].update(
            fused=self.parameters[0].is_cuda, foreach=False, capturable=False, differentiable=False
        )
        if self.inner is not None:
            self.inner.state.clear()
            for i, master in zip(self.owned_indices, self.masters):
                old = states[ids[i]]
                if marker:
                    master.copy_(old["fp32_master"])
                    if not torch.equal(master.to(self.parameters[i].dtype), self.parameters[i]):
                        raise ValueError("Model compute copy differs from saved FP32 master")
                else:
                    master.copy_(self.parameters[i])
                step_device = master.device if master.is_cuda else torch.device("cpu")
                self.inner.state[master] = dict(
                    step=old["step"].detach().to(device=step_device, dtype=torch.float32).clone(),
                    exp_avg=old["exp_avg"]
                    .detach()
                    .to(device=master.device, dtype=torch.float32)
                    .clone(),
                    exp_avg_sq=old["exp_avg_sq"]
                    .detach()
                    .to(device=master.device, dtype=torch.float32)
                    .clone(),
                )
        self.state.clear()
        self._refresh_state()

    def expected_state_parameters(self):
        return {self.parameters[i] for i in self.owned_indices}

    def audit(self):
        self._refresh_state()
        states = list(self.state.values())
        for s in states:
            for key in ("fp32_master", "exp_avg", "exp_avg_sq"):
                if s[key].dtype != torch.float32 or not torch.isfinite(s[key]).all():
                    raise ValueError("Invalid FP32 optimizer state: " + key)
        steps = [int(s["step"].item()) for s in states]
        return dict(
            format=FORMAT,
            rank=self.rank,
            world_size=self.world,
            total_parameter_tensors=len(self.parameters),
            owned_parameter_tensors=len(self.masters),
            owned_elements=self.loads[self.rank],
            partition_elements=self.loads,
            min_adam_step=min(steps) if steps else None,
            max_adam_step=max(steps) if steps else None,
            master_and_moment_bytes=12 * self.loads[self.rank],
            parameter_signature=self.signature,
        )
