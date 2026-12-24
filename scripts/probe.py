from __future__ import annotations



import torch  # noqa: E402
import torch_npu  # noqa: E402,F401

from vllm_omni.diffusion.models.magi2.layers.npu.mh_moe import (  # noqa: E402
    npu_mh_moe_forward,
)

DEV = "npu:0"
SEQ, HEADS, HEAD_DIM = 121010, 2, 256
NUM_EXPERTS, TOP_K, D_EXPERT = 256, 6, 1280

g = torch.Generator(device="cpu").manual_seed(5)
x = (
    torch.randn(SEQ, HEADS, HEAD_DIM, generator=g, dtype=torch.float32)
    .to(DEV)
    .bfloat16()
    .contiguous()
)
logits = torch.randn(HEADS, SEQ, NUM_EXPERTS, generator=g, dtype=torch.float32)
probs, idx = torch.topk(torch.softmax(logits, dim=-1), TOP_K, dim=-1)
probs = probs.to(DEV).bfloat16().contiguous()
idx = idx.to(DEV).to(torch.int32).contiguous()
w_gate = (
    torch.randn(
        HEADS * NUM_EXPERTS, HEAD_DIM, D_EXPERT, generator=g, dtype=torch.float32
    )
    .to(DEV)
    .bfloat16()
    .contiguous()
)
w_up = (
    torch.randn(
        HEADS * NUM_EXPERTS, HEAD_DIM, D_EXPERT, generator=g, dtype=torch.float32
    )
    .to(DEV)
    .bfloat16()
    .contiguous()
)
w_down = (
    torch.randn(
        HEADS * NUM_EXPERTS, D_EXPERT, HEAD_DIM, generator=g, dtype=torch.float32
    )
    .to(DEV)
    .bfloat16()
    .contiguous()
)

import json
import inspect

print(inspect.getfile(npu_mh_moe_forward), torch.__version__, torch_npu.__version__)
print(SEQ, HEADS, HEAD_DIM, NUM_EXPERTS, TOP_K, D_EXPERT)
with torch.inference_mode():
    for chunk in [0, 16384]:
        torch.npu.synchronize()
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        kw = {"token_chunk": 0} if not chunk else {}
        out = npu_mh_moe_forward(x, probs, idx, NUM_EXPERTS, w_gate, w_up, w_down, **kw)
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        print(json.dumps(dict(chunk=chunk, peak_bytes=peak, peak_GiB=peak / 2**30)))
        cpu = out.cpu()
        del out
        if chunk == 0:
            ref = cpu
        else:
            print("equal", torch.equal(ref, cpu))
            assert torch.equal(ref, cpu)
