#!/usr/bin/env python3
"""Fetch the files open-piano needs at runtime and drop them in the project root:

  * model.onnx              - Spotify Basic Pitch polyphonic transcription model
  * onnxruntime.dll         - ONNX Runtime shared library (Windows x64)
  * libonnxruntime.dylib    - ONNX Runtime shared library (macOS arm64)
  * libonnxruntime.so       - ONNX Runtime shared library (Linux x64)

Only the runtime file matching the OS you're building on is fetched — the
model always is. Both are downloaded straight from their authoritative release
sources, so there is no pip install, no build step, and no dependency on a
particular Python version. Run this once:

    python download_model.py

Requires Python 3.8+ and internet access. Safe to re-run (it overwrites). No venv necessary.
"""

import io
import pathlib
import platform
import sys
import tarfile
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent

# Basic Pitch polyphonic transcription model, straight from Spotify's repo.
MODEL_URL = (
    "https://github.com/spotify/basic-pitch/raw/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)

# Pin ONNX Runtime to the version the `ort` crate's `api-24` feature targets so
# the loaded runtime and the Rust bindings agree on the C API version.
ORT_VERSION = "1.24.2"


def download(url: str) -> bytes:
    print(f"  GET {url}")
    with urllib.request.urlopen(url) as resp:  # noqa: S310 (trusted, hard-coded URLs)
        return resp.read()


def write_file(data: bytes, dest: pathlib.Path, what: str) -> None:
    dest.write_bytes(data)
    size = dest.stat().st_size / (1024 * 1024)
    print(f"  wrote {what}: {dest}  ({size:.1f} MiB)")


def fetch_runtime_windows() -> None:
    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/"
        f"v{ORT_VERSION}/onnxruntime-win-x64-{ORT_VERSION}.zip"
    )
    zip_bytes = download(url)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if n.endswith("/lib/onnxruntime.dll")]
        if not names:
            sys.exit("ERROR: onnxruntime.dll not found inside the release zip.")
        write_file(zf.read(names[0]), ROOT / "onnxruntime.dll", "ONNX Runtime DLL")


def fetch_runtime_macos() -> None:
    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/"
        f"v{ORT_VERSION}/onnxruntime-osx-arm64-{ORT_VERSION}.tgz"
    )
    tar_bytes = download(url)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        # The archive ships the real .dylib plus version-suffixed symlinks to
        # it (e.g. libonnxruntime.dylib -> libonnxruntime.1.24.2.dylib) — grab
        # the real file, not a symlink member (which extractfile() can't read).
        names = [
            n
            for n in tf.getnames()
            if n.endswith("/lib/libonnxruntime.dylib") or f"/lib/libonnxruntime.{ORT_VERSION}.dylib" in n
        ]
        real = next((n for n in names if tf.getmember(n).isfile()), None)
        if real is None:
            sys.exit("ERROR: libonnxruntime.dylib not found inside the release archive.")
        data = tf.extractfile(real).read()
        write_file(data, ROOT / "libonnxruntime.dylib", "ONNX Runtime dylib")


def fetch_runtime_linux() -> None:
    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/"
        f"v{ORT_VERSION}/onnxruntime-linux-x64-{ORT_VERSION}.tgz"
    )
    tar_bytes = download(url)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        # Same story as macOS: the archive ships the real, version-suffixed
        # .so plus unversioned symlinks pointing at it. Grab the real file.
        names = [
            n
            for n in tf.getnames()
            if f"/lib/libonnxruntime.so.{ORT_VERSION}" in n or n.endswith(f"/lib/libonnxruntime.{ORT_VERSION}.so")
        ]
        real = next((n for n in names if tf.getmember(n).isfile()), None)
        if real is None:
            sys.exit("ERROR: libonnxruntime.so not found inside the release archive.")
        data = tf.extractfile(real).read()
        write_file(data, ROOT / "libonnxruntime.so", "ONNX Runtime shared object")


def main() -> None:
    print("[1/2] Downloading model.onnx...")
    model_bytes = download(MODEL_URL)
    write_file(model_bytes, ROOT / "model.onnx", "Basic Pitch ONNX model")

    system = platform.system()
    print(f"[2/2] Downloading ONNX Runtime v{ORT_VERSION} for {system}...")
    if system == "Windows":
        fetch_runtime_windows()
    elif system == "Darwin":
        fetch_runtime_macos()
    elif system == "Linux":
        fetch_runtime_linux()
    else:
        sys.exit(f"ERROR: unsupported platform.system() == {system!r}")

    print("\nDone. `cargo run` should now find the files it needs in the project root.")


if __name__ == "__main__":
    main()
