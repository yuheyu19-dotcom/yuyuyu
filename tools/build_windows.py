"""Build and smoke-test a clean Windows x64 portable archive outside user data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import __version__  # noqa: E402

NAME = "LocalMeetingMinutes"
RUNTIME_DISTRIBUTIONS = (
    "anyio certifi cffi h11 httpcore httpx idna imageio-ffmpeg lxml numpy PyAudioWPatch "
    "pycparser PySide6 PySide6_Addons PySide6_Essentials python-docx scipy sherpa-onnx "
    "sherpa-onnx-core shiboken6 soundfile typing_extensions"
).split()


def notices(bundle):
    legal = bundle / "licenses"
    legal.mkdir()
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        shutil.copyfile(python_license, legal / "Python.txt")
    inventory = ["Python " + platform.python_version()]
    for name in RUNTIME_DISTRIBUTIONS:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        inventory.append(f"{name} {dist.version}")
        for index, item in enumerate(dist.files or []):
            if not item.name.lower().startswith(("license", "copying", "notice", "copyright")):
                continue
            source = Path(dist.locate_file(item))
            if source.is_file() and source.suffix.lower() in ("", ".txt", ".md", ".rst"):
                shutil.copyfile(source, legal / f"{name}-{index}-{source.name}")
    (legal / "components.txt").write_text("\n".join(inventory), encoding="utf-8")
    shutil.copyfile(ROOT / "LICENSE", bundle / "LICENSE.txt")
    shutil.copyfile(ROOT / "docs" / "便携版说明.txt", bundle / "使用说明.txt")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--test-audio", nargs=2, metavar=("MODELS", "MEDIA"), type=Path)
    options = args.parse_args()
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise SystemExit("请用 64 位 Windows x64 Python 构建。")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / f"{NAME}-{__version__}-Windows-x64.zip"
    if target.exists():
        raise SystemExit(f"已存在 {target.name}，请先将旧包另存。")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="staging-", dir=dist) as temp:
        flags = [
            "--onedir",
            "--windowed",
            "--noupx",
            "--log-level",
            "WARN",
            "--distpath",
            temp,
            "--workpath",
            str(build),
            "--specpath",
            str(build),
            "--name",
            NAME,
            "--icon",
            str(ROOT / "assets" / "app_icon.ico"),
            "--hidden-import",
            "_portaudiowpatch",
        ]
        for package in ("sherpa_onnx", "imageio_ffmpeg", "docx"):
            flags.extend(["--collect-all", package])
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", *flags, str(ROOT / "run.py")], cwd=ROOT, check=True
        )
        bundle = Path(temp) / NAME
        exe = bundle / (NAME + ".exe")
        command = [str(exe), "--self-test"]
        if options.test_audio:
            command.extend(["--test-audio", *(str(p.resolve()) for p in options.test_audio)])
        subprocess.run(command, cwd=temp, check=True, timeout=140, creationflags=subprocess.CREATE_NO_WINDOW)
        notices(bundle)
        print("Portable smoke test passed.", flush=True)
        archive = Path(temp) / target.name
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(bundle.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(bundle)
                    if rel.parts[0] in ("data", "models", "config.json") or f.name in {
                        "meeting.json",
                        "minutes.md",
                        "transcript.txt",
                        "voiceprints.json",
                        "glossary.json",
                    }:
                        raise RuntimeError("Unexpected local file in bundle: " + rel.name)
                    z.write(f, NAME + "/" + rel.as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise RuntimeError("ZIP validation failed")
        archive.rename(target)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    target.with_suffix(".zip.sha256").write_text(f"{digest.hexdigest()}  {target.name}\n", encoding="ascii")
    print(target.name, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    main()
