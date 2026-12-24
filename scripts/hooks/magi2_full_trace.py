"""Record complete 100-step MAGI-2 requests and bounded-overhead device timelines."""
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path


def install_predecode_cache_probe(pipeline, output):
    import torch

    original = pipeline._decode_video

    def snapshot(device):
        free, total = torch.npu.mem_get_info(device)
        return dict(driver_free_bytes=free, total_bytes=total,
                    allocated_bytes=torch.npu.memory_allocated(device),
                    reserved_bytes=torch.npu.memory_reserved(device))

    @functools.wraps(original)
    def decode(self, *args, **kwargs):
        if self._is_output_rank:
            device = torch.npu.current_device()
            torch.npu.synchronize(device)
            before = snapshot(device)
            start = time.monotonic_ns()
            torch.npu.empty_cache()
            torch.npu.synchronize(device)
            elapsed_ns = time.monotonic_ns() - start
            after = snapshot(device)
            row = dict(device=device, pid=os.getpid(), before=before, after=after,
                       driver_gain_bytes=after["driver_free_bytes"] - before["driver_free_bytes"],
                       elapsed_ns=elapsed_ns, timestamp_ns=time.time_ns())
            with output.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        return original(self, *args, **kwargs)

    pipeline._decode_video = decode


def apply(module):
    if os.environ.get("MAGI2_ATTN_BENCH") == "sol":
        from magi2_audio_query import install_layout
        install_layout()
    if cache_log := os.environ.get("MAGI2_PREDECODE_CACHE_LOG"):
        install_predecode_cache_probe(module.Magi2Pipeline, Path(cache_log))
    if not os.environ.get("MAGI2_FULL_TIMELINE"):
        return
    import torch
    from torch_npu import profiler as tp

    output = Path(os.environ["MAGI2_FULL_TIMELINE"])
    active = False
    stages, boundaries = [], []
    anchor = None
    step_profiler = None
    capture_second_step = os.environ.get("MAGI2_PROFILE_SECOND_STEP") == "1"

    def sync():
        torch.npu.synchronize()

    def event():
        e = torch.npu.Event(enable_timing=True)
        e.record()
        return e

    def stage(owner, method, label):
        original = getattr(owner, method)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            nonlocal anchor
            if not active:
                return original(*args, **kwargs)
            sync()
            begin = time.time_ns()
            if method == "sample":
                anchor = event()
                sync()
                anchor_ns = time.time_ns()
            result = original(*args, **kwargs)
            sync()
            end = time.time_ns()
            stages.append(dict(name=label, start_ns=begin, end_ns=end))
            if method == "sample":
                for index, pair in enumerate(boundaries, 1):
                    left, right = pair
                    stages.append(dict(name=f"step {index:03}", step=index,
                                       start_ns=anchor_ns+round(anchor.elapsed_time(left)*1e6),
                                       end_ns=anchor_ns+round(anchor.elapsed_time(right)*1e6)))
            return result
        setattr(owner, method, measured)

    sampler = module.Magi2PreviewSampler
    prepare, update = sampler.prepare_model_input, sampler.step

    @functools.wraps(prepare)
    def begin_step(*args, **kwargs):
        nonlocal step_profiler
        if active:
            boundaries.append([event()])
            if capture_second_step and len(boundaries) == 1 and torch.npu.current_device() == 0:
                step_profiler = tp.profile(
                    activities=[tp.ProfilerActivity.CPU, tp.ProfilerActivity.NPU],
                    schedule=tp.schedule(wait=0, warmup=1, active=1, repeat=1),
                    on_trace_ready=tp.tensorboard_trace_handler(str(output/"step-native"), analyse_flag=False),
                    experimental_config=tp._ExperimentalConfig(profiler_level=tp.ProfilerLevel.Level1,
                        aic_metrics=tp.AiCMetrics.ArithmeticUtilization, data_simplification=False),
                )
                step_profiler.start()
        return prepare(*args, **kwargs)

    @functools.wraps(update)
    def end_step(*args, **kwargs):
        nonlocal step_profiler
        result = update(*args, **kwargs)
        if active:
            boundaries[-1].append(event())
            if step_profiler is not None:
                sync()
                step_profiler.step()
                if len(boundaries) == 2:
                    step_profiler.stop()
                    step_profiler = None
            if len(boundaries) % 10 == 0 and torch.npu.current_device() == 0:
                print(f"[full-trace] submitted step {len(boundaries)}", flush=True)
        return result

    sampler.prepare_model_input = begin_step
    sampler.step = end_step
    stage(sampler, "sample", "Denoising loop")
    pipeline = module.Magi2Pipeline
    for method, label in (("_encode_reference_image", "Encode reference image"), ("_encode_prompts", "Encode prompts"),
                          ("_pool_figure_token", "Pool figure token"), ("_decode_video", "Decode video latents"),
                          ("_decode_audio", "Decode audio latents")):
        stage(pipeline, method, label)
    original_forward = pipeline.forward

    @functools.wraps(original_forward)
    def request(self, req):
        nonlocal active, step_profiler
        if req.sampling_params.num_inference_steps != 100:
            return original_forward(self, req)
        rank = torch.npu.current_device()
        stages.clear()
        boundaries.clear()
        prof = None
        if rank == 0 and os.environ.get("MAGI2_FULL_DEVICE_TRACE", "1") == "1":
            prof = tp.profile(activities=[tp.ProfilerActivity.NPU], record_shapes=False, profile_memory=True,
                              on_trace_ready=tp.tensorboard_trace_handler(str(output/"native"), analyse_flag=False),
                              experimental_config=tp._ExperimentalConfig(profiler_level=tp.ProfilerLevel.Level1,
                                                                          aic_metrics=tp.AiCMetrics.ArithmeticUtilization,
                                                                          data_simplification=False))
            prof.start()
        sync()
        measure_peak = os.environ.get("MAGI2_FULL_MEMORY_PEAKS") == "1"
        if measure_peak:
            torch.npu.reset_peak_memory_stats(rank)
        active = True
        start = time.time_ns()
        try:
            observer = nullcontext()
            if rank == 0 and os.environ.get("MAGI2_MOE_ALLOCATION_AUDIT") == "1":
                from magi2_moe_memory import observe
                observer = observe(self, output)
            elif rank == 0 and os.environ.get("MAGI2_DENOISE_ALLOC_HISTORY") == "1":
                from magi2_denoise_memory import observe_steps
                observer = observe_steps(self, output)
            with observer:
                result = original_forward(self, req)
            sync()
            stages.append(dict(name="Model pipeline", start_ns=start, end_ns=time.time_ns()))
            assert len(boundaries) == 100 and all(len(pair) == 2 for pair in boundaries)
            final = output/f"rank{rank}.json"
            temporary = final.with_suffix(".tmp")
            temporary.write_text(json.dumps(stages))
            temporary.replace(final)
            return result
        finally:
            active = False
            if step_profiler is not None:
                step_profiler.stop()
                step_profiler = None
            if measure_peak:
                # Allocator metadata is available without synchronizing a failing worker.
                try:
                    peak = dict(rank=rank, completed=sys.exc_info()[0] is None,
                                allocated_bytes=torch.npu.max_memory_allocated(rank),
                                reserved_bytes=torch.npu.max_memory_reserved(rank))
                    (output/f"memory-rank{rank}.json").write_text(json.dumps(peak) + "\n")
                except Exception as error:
                    print(f"[full-trace] rank {rank} memory stats unavailable: {error}", flush=True)
            if prof is not None:
                prof.stop()
    pipeline.forward = request


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm_omni.diffusion.models.magi2.pipeline_magi2":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        original = spec.loader.exec_module

        def load(module):
            original(module)
            apply(module)
        spec.loader.exec_module = load
        return spec


sys.meta_path.insert(0, Finder())
