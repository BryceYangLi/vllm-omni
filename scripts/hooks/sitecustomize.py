"""Make `mindiesd` invisible to this interpreter when MAGI2_BLOCK_MINDIESD=1.

Why: importing mindiesd dlopens ops/vendors/aie_ascendc/.../libcust_opapi.so, which exports a
symbol with the same name as CANN's built-in aclnnFusedInferAttentionScoreV4 and routes it to
EagleFusedInferAttentionScore -- an operator with ascend950 kernels only. On 910B3 that makes
torch_npu.npu_fused_infer_attention_score_v2 fail with Execution_Error(EZ1009), which is why
the A5 gate sends MAGI-2 attention to the slow pure-PyTorch fallback instead.

Every mindiesd import in vllm-omni is inside a function and guarded by find_spec("mindiesd"),
and rope / norm / adalayernorm all have native fallbacks already in the tree, so making the
package unfindable should take those fallbacks and leave CANN's fused operator unshadowed.

Two mechanisms, because the callers use two different styles:
  * find_spec("mindiesd") must return None, so guarded call sites pick their native path
    quietly (raising there would skip the fallback);
  * a direct `import mindiesd` must raise ModuleNotFoundError, which the try/except ImportError
    fallbacks in norm.py / adalayernorm.py already handle.

sitecustomize is imported by `site` at interpreter start, before vllm_omni, so patching
importlib.util.find_spec here reaches modules that later do `from importlib.util import
find_spec`. Spawned workers inherit PYTHONPATH and run this too.

Switch off by unsetting MAGI2_BLOCK_MINDIESD; nothing is modified on disk.
"""

import os

if os.environ.get("MAGI2_BLOCK_MINDIESD") == "1":
    import importlib.util
    import sys

    _BLOCKED = "mindiesd"

    def _is_blocked(name: str) -> bool:
        return name == _BLOCKED or name.startswith(_BLOCKED + ".")

    _real_find_spec = importlib.util.find_spec

    def find_spec(name, package=None):
        if _is_blocked(name):
            return None
        return _real_find_spec(name, package)

    importlib.util.find_spec = find_spec

    class _BlockMindieSD:
        """Meta-path finder that refuses the package outright."""

        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if _is_blocked(fullname):
                raise ModuleNotFoundError(
                    f"{fullname} is blocked by MAGI2_BLOCK_MINDIESD=1 "
                    "(it shadows CANN's fused attention operator on 910B3)",
                    name=fullname,
                )
            return None

    sys.meta_path.insert(0, _BlockMindieSD())
    sys.stderr.write("[magi2] mindiesd blocked (MAGI2_BLOCK_MINDIESD=1)\n")
# Full request capture, including the pipeline phases outside the sampler.
if (os.environ.get("MAGI2_FULL_TIMELINE") or os.environ.get("MAGI2_PREDECODE_CACHE_LOG")
        or os.environ.get("MAGI2_ATTN_BENCH") == "sol"):
    import magi2_full_trace
