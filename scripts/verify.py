"""Recompute measurements using Python 3, NumPy, FFmpeg and ffprobe."""

import hashlib
import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

root = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1]
)


def probe(path):
    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=codec_type,codec_name,start_time,duration,width,height,avg_frame_rate,sample_rate,channels,nb_frames:frame=media_type,best_effort_timestamp_time,nb_samples",
            "-of",
            "json",
            str(path),
        ]
    )
    obj = json.loads(info)
    streams = {s["codec_type"]: s for s in obj["streams"]}
    times = {}
    for kind in ("video", "audio"):
        frames = [f for f in obj["frames"] if f["media_type"] == kind]
        pts = np.array([float(f["best_effort_timestamp_time"]) for f in frames])
        s = streams[kind]
        if kind == "video":
            assert (s["width"], s["height"], len(frames)) == (896, 512, 125)
            fps = float(Fraction(s["avg_frame_rate"]))
            assert fps == 12.5
            spans = np.full(len(pts), 1 / fps)
        else:
            spans = np.array([int(f["nb_samples"]) for f in frames]) / int(
                s["sample_rate"]
            )
        assert (np.diff(pts) > 0).all()
        gap = float(np.abs(np.diff(pts) - spans[:-1]).max())
        times[kind] = dict(
            start_s=float(pts[0]),
            decoded_end_s=float(pts[-1] + spans[-1]),
            max_gap_or_overlap_ms=gap * 1000,
            decoded_frames=len(pts),
        )
    start = times["audio"]["start_s"] - times["video"]["start_s"]
    end = times["audio"]["decoded_end_s"] - times["video"]["decoded_end_s"]
    times.update(
        audio_minus_video_start_ms=1000 * start, audio_minus_video_end_ms=1000 * end
    )
    return streams, times


def read_arm(name):
    path = root / name
    mp4 = path / "output.mp4"
    streams, alignment = probe(mp4)
    client = (path / "http.txt").read_text()
    assert "HTTP=200" in client
    assert mp4.stat().st_size == int(re.search(r"SIZE_DOWNLOAD=(\d+)", client)[1])
    digest = hashlib.sha256(mp4.read_bytes()).hexdigest()
    assert digest == (path / "output.sha256").read_text().split()[0]
    peak = []
    for rank in range(8):
        spans = json.loads((path / f"rank{rank}.json").read_text())
        assert [s["step"] for s in spans if "step" in s] == list(range(1, 101))
        if rank == 0:
            (denoise,) = [s for s in spans if s["name"] == "Denoising loop"]
        row = json.loads((path / f"memory-rank{rank}.json").read_text())
        assert row["completed"] and row["rank"] == rank
        peak.append(row["allocated_bytes"])
    return dict(
        http_s=float(re.search(r"TIME_TOTAL=([.\d]+)", client)[1]),
        denoise_rank0_s=(denoise["end_ns"] - denoise["start_ns"]) / 1e9,
        max_allocated_GiB=max(peak) / 2**30,
        sha256=digest,
        streams=streams,
        alignment=alignment,
    )


def pcm(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-c:a",
            "pcm_f32le",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


off, on = [read_arm(a) for a in ("off", "on")]
assert off["streams"] == on["streams"]
a, b = [root / arm / "output.mp4" for arm in ("off", "on")]
graph = "[0:v]split=2[a][b];[1:v]split=2[c][d];[a][c]psnr[p];[b][d]ssim[s]"
stats = subprocess.run(
    [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-xerror",
        "-i",
        str(a),
        "-i",
        str(b),
        "-filter_complex",
        graph,
        "-map",
        "[p]",
        "-map",
        "[s]",
        "-f",
        "null",
        "-",
    ],
    check=True,
    capture_output=True,
    text=True,
).stderr
x, y = pcm(a), pcm(b)
assert x.shape == y.shape and x.size > 0
err = y - x
snr = 10 * math.log10(np.dot(x, x) / np.dot(err, err)) if np.any(err) else "infinite"
print(
    json.dumps(
        dict(
            off=off,
            on=on,
            http_speedup=off["http_s"] / on["http_s"],
            denoise_speedup=off["denoise_rank0_s"] / on["denoise_rank0_s"],
            psnr_db=float(re.search(r"PSNR .*?average:([\w.]+)", stats)[1]),
            ssim=float(re.search(r"SSIM .*?All:([\d.]+)", stats)[1]),
            pcm_snr_db=snr,
            pcm_values=x.size,
        ),
        indent=2,
        allow_nan=False,
    )
)
