"""Checked, staged FFmpeg video export for the batch and realtime CLIs."""
import json
import os
from pathlib import Path
import subprocess

from musetalk.utils.frame_clock import frame_rate


def run_media(argv):
    return subprocess.run([os.fspath(a) if isinstance(a, os.PathLike) else str(a) for a in argv],
                          check=True, capture_output=True, text=True)


def probe_frame_rate(source):
    result = run_media(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=avg_frame_rate", "-of", "json", source])
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream: {source}")
    return frame_rate(streams[0].get("avg_frame_rate"))


def extract_frames(source, directory, *, fps=None):
    pattern = Path(directory) / "%08d.png"
    rate = ["-vf", f"fps={fps}"] if fps is not None else []
    run_media(["ffmpeg", "-nostdin", "-v", "error", "-i", source, *rate,
               "-start_number", "0", pattern])


def export_frames(directory, expected, audio, fps, destination, work_dir):
    directory, destination, work_dir = map(Path, (directory, destination, work_dir))
    if type(expected) is not int or expected < 1:
        raise ValueError("at least one output frame is required")
    actual = {p.name for p in directory.glob("*.png")}
    if actual != {f"{i:08d}.png" for i in range(expected)}:
        raise ValueError("output frame sequence is incomplete or contains extra frames")
    video = work_dir / "frames.mp4"
    staging = work_dir / "muxed.mp4"
    run_media(["ffmpeg", "-nostdin", "-y", "-v", "error", "-framerate", fps,
               "-start_number", "0", "-i", directory / "%08d.png",
               "-c:v", "libx264", "-vf", "format=yuv420p", "-crf", "18", video])
    run_media(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", video, "-i", audio,
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", staging])
    probe = run_media(["ffprobe", "-v", "error", "-count_frames",
                       "-show_entries", "stream=codec_type,nb_read_frames", "-of", "json", staging])
    rows = json.loads(probe.stdout)["streams"]
    videos = [s for s in rows if s.get("codec_type") == "video"]
    if len(videos) != 1 or str(videos[0].get("nb_read_frames")) != str(expected) or not any(
            s.get("codec_type") == "audio" for s in rows):
        raise ValueError("muxed file failed video-frame-count or audio-stream verification")
    os.replace(staging, destination)
