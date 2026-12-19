"""MP4 files from generated frames, with or without a soundtrack.

Three encoders, tried in order: an `ffmpeg` executable on PATH, the one the `imageio-ffmpeg`
package carries, and PyAV. The first that is present does the work; when none is, the error names
what to install. Frames go to ffmpeg as raw RGB over a pipe, never as image files.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

AUDIO_BITRATE = "192k"
VIDEO_CRF = 18  # visually lossless for H.264; generated clips are short


def find_ffmpeg() -> str | None:
    """An ffmpeg executable: the one on PATH, else the one `imageio-ffmpeg` carries."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def _has_pyav() -> bool:
    try:
        import av  # noqa: F401
    except Exception:
        return False
    return True


def available_encoder() -> str | None:
    """Which encoder `encode_mp4` would use: `ffmpeg`, `pyav` or None."""
    if find_ffmpeg():
        return "ffmpeg"
    return "pyav" if _has_pyav() else None


def encode_mp4(
    frames: Sequence[Any],
    fps: float,
    *,
    audio: Any = None,
    sample_rate: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Encode RGB frames (PIL images of one size) as H.264 MP4 bytes, with `audio` as AAC when given.

    `audio` is a float array of shape `(channels, samples)` in [-1, 1]. Returns the bytes and what
    was done: the encoder, the codecs, and whether the soundtrack is in the file.
    """
    if not frames:
        raise ValueError("Cannot encode a video with no frames.")
    width, height = frames[0].size
    if width % 2 or height % 2:
        raise ValueError(f"H.264 needs even frame sides, got {width}x{height}.")
    if audio is not None and not sample_rate:
        raise ValueError("A soundtrack needs its sample rate.")
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        return _encode_with_ffmpeg(ffmpeg, frames, fps, audio, sample_rate)
    if _has_pyav():
        return _encode_with_pyav(frames, fps, audio, sample_rate)
    raise ValueError(
        "Writing an MP4 needs ffmpeg: install it and put it on PATH, or `pip install imageio-ffmpeg` "
        "(which carries one), or `pip install av`."
    )


def _pcm16(audio: Any) -> bytes:
    import numpy as np

    samples = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (samples.T * 32767.0).round().astype("<i2").tobytes()  # interleaved


def _encode_with_ffmpeg(
    ffmpeg: str, frames: Sequence[Any], fps: float, audio: Any, sample_rate: int | None
) -> tuple[bytes, dict[str, Any]]:
    width, height = frames[0].size
    with tempfile.TemporaryDirectory(prefix="abstractvision-video-") as folder:
        root = Path(folder)
        out_path = root / "output.mp4"
        inputs = [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
        ]
        channels = 0
        if audio is not None:
            channels = int(audio.shape[0])
            with wave.open(str(root / "audio.wav"), "wb") as handle:
                handle.setnchannels(channels)
                handle.setsampwidth(2)
                handle.setframerate(int(sample_rate or 0))
                handle.writeframes(_pcm16(audio))
            inputs += ["-i", str(root / "audio.wav")]
        last_error = ""
        for codec, quality in (
            ("libx264", ["-crf", str(VIDEO_CRF), "-preset", "medium"]),
            ("mpeg4", ["-q:v", "3"]),
        ):
            command = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                *inputs,
                "-c:v",
                codec,
                *quality,
                "-pix_fmt",
                "yuv420p",
            ]
            if audio is not None:
                command += ["-c:a", "aac", "-b:a", AUDIO_BITRATE]
            command += ["-movflags", "+faststart", str(out_path)]
            # ffmpeg's messages go to a file: a pipe nobody reads while the frames are written
            # could fill up and stop it.
            with open(root / "ffmpeg.log", "wb") as messages:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=messages)
                try:
                    for frame in frames:
                        process.stdin.write(frame.convert("RGB").tobytes())  # type: ignore[union-attr]
                except (BrokenPipeError, OSError):
                    pass  # ffmpeg stopped early; its message is read below
                finally:
                    try:
                        process.stdin.close()  # type: ignore[union-attr]
                    except OSError:
                        pass
                code = process.wait()
            stderr = (root / "ffmpeg.log").read_text(encoding="utf-8", errors="replace")
            if code == 0 and out_path.is_file():
                return out_path.read_bytes(), {
                    "encoder": "ffmpeg",
                    "video_codec": "h264" if codec == "libx264" else codec,
                    "audio_muxed": audio is not None,
                    "audio_codec": "aac" if audio is not None else None,
                    "audio_channels": channels or None,
                    "audio_sample_rate": int(sample_rate) if audio is not None else None,
                }
            last_error = stderr.strip()
        raise ValueError(
            "ffmpeg could not encode the generated frames into MP4. "
            + (last_error or "It reported nothing.")
        )


def _encode_with_pyav(
    frames: Sequence[Any], fps: float, audio: Any, sample_rate: int | None
) -> tuple[bytes, dict[str, Any]]:
    import io
    from fractions import Fraction

    import av
    import numpy as np

    width, height = frames[0].size
    buffer = io.BytesIO()
    container = av.open(buffer, mode="w", format="mp4")
    video = container.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
    video.width, video.height, video.pix_fmt = width, height, "yuv420p"
    video.options = {"crf": str(VIDEO_CRF)}
    sound = None
    if audio is not None:
        sound = container.add_stream("aac", rate=int(sample_rate or 0))
        sound.bit_rate = 192_000
        sound.layout = "stereo" if int(audio.shape[0]) == 2 else "mono"
    for frame in frames:
        picture = av.VideoFrame.from_ndarray(np.asarray(frame.convert("RGB")), format="rgb24")
        for packet in video.encode(picture):
            container.mux(packet)
    for packet in video.encode():
        container.mux(packet)
    if sound is not None:
        samples = np.ascontiguousarray(np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0))
        track = av.AudioFrame.from_ndarray(samples, format="fltp", layout=sound.layout.name)
        track.sample_rate = int(sample_rate or 0)
        resampler = av.AudioResampler(format=sound.format, layout=sound.layout, rate=sound.rate)
        for piece in resampler.resample(track):
            for packet in sound.encode(piece):
                container.mux(packet)
        for packet in sound.encode():
            container.mux(packet)
    container.close()
    return buffer.getvalue(), {
        "encoder": "pyav",
        "video_codec": "h264",
        "audio_muxed": audio is not None,
        "audio_codec": "aac" if audio is not None else None,
        "audio_channels": int(audio.shape[0]) if audio is not None else None,
        "audio_sample_rate": int(sample_rate) if audio is not None else None,
    }


def probe_mp4(data: bytes) -> dict[str, Any]:
    """What an MP4 holds, read back with PyAV when it is installed (for checks and tests)."""
    import io

    import av

    with av.open(io.BytesIO(data)) as container:
        video = container.streams.video[0]
        info: dict[str, Any] = {
            "width": video.width,
            "height": video.height,
            "frames": sum(1 for _ in container.decode(video=0)),
            "fps": float(video.average_rate) if video.average_rate else None,
            "video_codec": video.codec_context.name,
            "audio_streams": len(container.streams.audio),
        }
        if container.streams.audio:
            sound = container.streams.audio[0]
            info.update(
                audio_codec=sound.codec_context.name,
                audio_sample_rate=sound.rate,
                audio_channels=sound.channels,
            )
    return info
