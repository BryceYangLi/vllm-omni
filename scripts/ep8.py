import os
import torch, torch_npu
import torch.distributed as dist
from vllm_omni.diffusion.models.magi2.layers.npu.mh_moe import Magi2MultiHeadMoE
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group("hccl")
torch.manual_seed(11122 + rank)
sizes = [15127] * 2 + [15126] * 6
assert sum(sizes) == 121010
with torch.inference_mode():
    layer = Magi2MultiHeadMoE(
        Magi2MultiHeadMoEConfig(3072, 12, 256, 6, 1280, torch.bfloat16),
        ep_group=Magi2ParallelGroup(dist.group.WORLD, 8, rank),
    ).to("npu")
    for p in (layer.gate, layer.W_gate, layer.W_up, layer.W_down):
        p.normal_(0, 0.03)
    x = torch.randn(sizes[rank], 3072, device="npu", dtype=torch.bfloat16)
    os.environ["MAGI2_FUSED_SWIGLU7"] = "0"
    y = layer(x, sizes)
    os.environ["MAGI2_FUSED_SWIGLU7"] = "1"
    layer.prepare_bf16_weights()
    z = layer(x, sizes)
    assert y.shape == z.shape == x.shape
    rel = ((z.float() - y.float()).norm() / y.float().norm()).item()
    print(
        f"EP8 rank={rank} real={layer.has_real_moe_heads} tokens={len(x)} relative_L2={rel}",
        flush=True,
    )
    assert 0 <= rel < 0.02
    dist.barrier()
dist.destroy_process_group()
