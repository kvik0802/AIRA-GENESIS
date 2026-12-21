"""DDP helpers: environment-driven setup for torchrun, wrap/teardown."""
from __future__ import annotations

import os

import torch
import torch.distributed as dist


def ddp_environment() -> dict:
    return {
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "rank": int(os.environ.get("RANK", 0)),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
    }


def is_distributed() -> bool:
    return ddp_environment()["world_size"] > 1


def is_main_process() -> bool:
    return ddp_environment()["rank"] == 0


def setup_distributed(backend: str = "nccl") -> dict:
    env = ddp_environment()
    if env["world_size"] > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=env["rank"], world_size=env["world_size"])
        torch.cuda.set_device(env["local_rank"])
    return env


def wrap_model(model):
    if not is_distributed():
        return model
    env = ddp_environment()
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[env["local_rank"]])


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
