"""Shared subprocess, KTX2, glTF and math utilities for avatar_rig_kit."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

FOUNDRY_ROOT = Path(__file__).resolve().parents[3]
PACK_CLI = FOUNDRY_ROOT / "packages" / "gltf-asset-pack" / "src" / "cli.ts"
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")

STUDY_CLIPS: tuple[str, ...] = (
    "idle",
    "talk",
    "talk_ask",
    "explain",
    "listen_think",
    "nod",
    "shake_no",
    "think",
    "shrug",
    "surprised",
    "wave",
)

_FORBIDDEN_HDR_MARKERS = ("uastc_hdr", "uastc-hdr", "hdr_4x4", "astc_hdr")

# Decode the exact Meshopt bufferViews as the runtime without welding vertices,
# reordering triangles, or expanding sparse morph targets.
_MESHOPT_DECODE_JS = """
import { MeshoptDecoder as decoder } from "meshoptimizer";
import { readFileSync } from "node:fs";
await decoder.ready;
const file = readFileSync(0);
const n = file.readUInt32LE(12);
const glb = JSON.parse(file.toString("utf8", 20, 20 + n));
const bin = file.subarray(28 + n);
for (const view of glb.bufferViews) {
    const e = view.extensions?.EXT_meshopt_compression;
    if (!e) continue;
    const src = bin.subarray(e.byteOffset, e.byteOffset + e.byteLength);
    const dst = Buffer.alloc(view.byteLength);
    decoder.decodeGltfBuffer(dst, e.count, e.byteStride, src, e.mode, e.filter);
    process.stdout.write(dst);
}
"""


def require(condition: object, message: str) -> None:
    """Raise ValueError(message) when condition is falsy."""
    if not condition:
        raise ValueError(message)


def write_json(path: str | Path, data: object, *, sort_keys: bool = False) -> None:
    """Write strict JSON with a trailing newline."""
    Path(path).write_text(
        json.dumps(data, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def unit(vectors) -> np.ndarray:
    """Normalize vectors along the last axis with a 1e-12 zero-length floor."""
    arr = np.asarray(vectors)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)


def smooth(edge0, edge1, x):
    """Hermite smoothstep with broadcastable, optionally inverted edge fields."""
    # Subtract in floating point even for unsigned texture samples.
    if np.isscalar(edge0) and np.isscalar(edge1):
        edge0 = float(edge0)
        span = float(edge1) - edge0
        require(span != 0, "smooth edges must be distinct")
        if np.isscalar(x):
            t = max(0.0, min(1.0, (float(x) - edge0) / span))
            return t * t * (3.0 - 2.0 * t)
    else:
        edge0 = np.asarray(edge0, dtype=np.float64)
        span = np.asarray(edge1) - edge0
        require(np.all(span != 0), "smooth edges must be distinct")
    t = np.clip((np.asarray(x) - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


smoothstep = smooth


def _resolve_executable(
    executable: str | Path | None,
    *,
    env_var: str,
    command: str,
    fallback: Path | None,
    label: str,
) -> Path:
    candidates: list[str | Path] = []
    if executable is not None:
        candidates.append(executable)
    else:
        if env_path := os.environ.get(env_var):
            candidates.append(env_path)
        if which_path := shutil.which(command):
            candidates.append(which_path)
        if fallback is not None:
            candidates.append(fallback)
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return path
        if not path.is_absolute() and (found := shutil.which(str(candidate))):
            return Path(found)
    tried = ", ".join(str(c) for c in candidates) or f"${env_var}, PATH"
    raise FileNotFoundError(f"{label} executable not found (checked: {tried})")


def _proc_detail(proc: subprocess.CompletedProcess[str]) -> str:
    detail = "\n".join(part.strip() for part in (proc.stderr, proc.stdout) if part and part.strip())
    return f":\n{detail}" if detail else ""


def find_blender(executable: str | Path | None = None) -> Path:
    """Locate local Blender 5.3.1 via argument, $BLENDER, PATH, or macOS app bundle."""
    return _resolve_executable(
        executable,
        env_var="BLENDER",
        command="blender",
        fallback=DEFAULT_BLENDER,
        label="Blender 5.3.1",
    )


def run_blender_script(
    script: str | Path,
    args: Sequence[str | Path] = (),
    *,
    blender: str | Path | None = None,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    threads: int | None = None,
    offline: bool = False,
    capture_output: bool = False,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Python script in headless Blender (--background --factory-startup)."""
    exe = find_blender(blender)
    cmd = [str(exe), "--background"]
    if threads is not None:
        require(
            isinstance(threads, int) and not isinstance(threads, bool) and threads >= 1,
            "threads must be a positive integer",
        )
        cmd.extend(["--threads", str(threads)])
    cmd.extend(["--factory-startup", "--disable-autoexec"])
    if offline:
        cmd.append("--offline-mode")
    cmd.extend(["--python-exit-code", "1", "--python", str(Path(script).resolve())])
    if args:
        cmd.extend(["--", *(str(item) for item in args)])
    proc = subprocess.run(
        cmd,
        cwd=FOUNDRY_ROOT if cwd is None else Path(cwd),
        env=dict(env) if env is not None else None,
        capture_output=capture_output,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender script {Path(script).name} failed (exit {proc.returncode}){_proc_detail(proc)}"
        )
    return proc


def find_toktx(executable: str | Path | None = None) -> Path:
    """Locate local KTX-Software toktx via argument, $TOKTX, or PATH."""
    return _resolve_executable(executable, env_var="TOKTX", command="toktx", fallback=None, label="toktx")


def run_toktx(
    output: str | Path,
    inputs: str | Path | Sequence[str | Path],
    *,
    codec: str = "uastc",
    oetf: str = "linear",
    primaries: str | None = "bt709",
    genmipmap: bool = True,
    mipmap: bool = False,
    uastc_quality: int = 2,
    zcmp: int | None = 18,
    qlevel: int | None = None,
    clevel: int | None = None,
    threads: int = 1,
    extra_args: Sequence[str] = (),
    executable: str | Path | None = None,
    cwd: str | Path | None = None,
    capture_output: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Encode PNG inputs to KTX2 with ETC1S or LDR UASTC, hard-rejecting UASTC_HDR."""
    codec_norm = str(codec).strip().lower()
    require("hdr" not in codec_norm, "UASTC_HDR is forbidden; use LDR 'etc1s' or 'uastc'")
    require(codec_norm in ("etc1s", "uastc"), f"Unsupported KTX2 codec {codec!r}; expected 'etc1s' or 'uastc'")
    extra = [str(arg) for arg in extra_args]
    require(
        not any(marker in arg.lower() for arg in extra for marker in _FORBIDDEN_HDR_MARKERS),
        "UASTC_HDR is forbidden; use LDR 'etc1s' or 'uastc'",
    )
    oetf_norm = str(oetf).strip().lower()
    require(oetf_norm in ("linear", "srgb"), f"Unsupported OETF {oetf!r}; expected 'linear' or 'srgb'")
    require(not (genmipmap and mipmap), "genmipmap and mipmap are mutually exclusive")
    require(
        isinstance(threads, int) and not isinstance(threads, bool) and threads >= 1,
        "threads must be a positive integer",
    )
    sources = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    require(bool(sources), "run_toktx requires at least one input image")

    cmd = [str(find_toktx(executable)), "--t2", "--encode", codec_norm]
    if codec_norm == "uastc":
        cmd.extend(["--uastc_quality", str(uastc_quality)])
        if zcmp is not None:
            cmd.extend(["--zcmp", str(zcmp)])
    else:
        for flag, value in (("--qlevel", qlevel), ("--clevel", clevel)):
            if value is not None:
                cmd.extend([flag, str(value)])
    if genmipmap or mipmap:
        cmd.append("--genmipmap" if genmipmap else "--mipmap")
    cmd.extend(["--assign_oetf", oetf_norm])
    if primaries is not None:
        cmd.extend(["--assign_primaries", str(primaries)])
    cmd.extend(["--threads", str(threads), *extra, str(output), *(str(src) for src in sources)])
    proc = subprocess.run(
        cmd,
        cwd=None if cwd is None else Path(cwd),
        env={k: v for k, v in os.environ.items() if k != "TOKTX_OPTIONS"},
        capture_output=capture_output,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"toktx failed for {Path(output).name} (exit {proc.returncode}){_proc_detail(proc)}")
    return proc


def ktx_validate(
    source: bytes | str | Path,
    *,
    gltf_basisu: bool = True,
    warnings_as_errors: bool = True,
    cwd: str | Path | None = None,
) -> None:
    """Validate a KTX2 file or byte payload via local ktx validate."""
    cmd = ["ktx", "validate"]
    if gltf_basisu:
        cmd.append("--gltf-basisu")
    if warnings_as_errors:
        cmd.append("--warnings-as-errors")
    if isinstance(source, (bytes, bytearray, memoryview)):
        cmd.append("--stdin")
        proc = subprocess.run(
            cmd,
            input=bytes(source),
            cwd=None if cwd is None else Path(cwd),
            capture_output=True,
            check=False,
        )
        label = "stdin"
    else:
        cmd.append(str(source))
        proc = subprocess.run(
            cmd,
            cwd=None if cwd is None else Path(cwd),
            capture_output=True,
            check=False,
        )
        label = Path(source).name
    if proc.returncode != 0:
        detail = (proc.stdout + proc.stderr).decode(errors="replace").strip()
        raise RuntimeError(f"ktx validate failed for {label} (exit {proc.returncode}): {detail}")


def ktx_extract_rgba8(payload: bytes) -> bytes:
    """Transcode embedded KTX2 bytes to an RGBA8 PNG buffer via local ktx."""
    return subprocess.check_output(["ktx", "extract", "--transcode", "rgba8", "-", "-"], input=payload)


def ktx_extract_rgba8_file(
    source: str | Path,
    dest: str | Path,
    *,
    level: int | None = None,
    cwd: str | Path | None = None,
) -> None:
    """Transcode a KTX2 file to an RGBA8 PNG file via local ktx."""
    cmd = ["ktx", "extract", "--transcode", "rgba8"]
    if level is not None:
        cmd.extend(["--level", str(level)])
    cmd.extend([str(source), str(dest)])
    proc = subprocess.run(
        cmd,
        cwd=None if cwd is None else Path(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ktx extract failed for {Path(source).name} (exit {proc.returncode}){_proc_detail(proc)}"
        )


def ktx_extract_raw_level(source: str | Path, level: int, *, cwd: str | Path | None = None) -> bytes:
    """Transcode one mip level of a KTX2 file to raw RGBA8 bytes via local ktx."""
    return subprocess.check_output(
        ["ktx", "extract", "--transcode", "rgba8", "--raw", "--level", str(level), str(source), "-"],
        cwd=None if cwd is None else Path(cwd),
    )


def image_bytes(doc, index: int) -> bytes:
    """Extract raw embedded image bytes for one glTF image index."""
    view = doc.views[doc.data["images"][index]["bufferView"]]
    start = view.get("byteOffset", 0)
    return bytes(doc.binary[start : start + view["byteLength"]])


def run_gltf_asset_pack(
    *options: str | Path | float,
    tmpdir: str | Path | None = None,
    cwd: str | Path | None = None,
    cli: str | Path | None = None,
    node: str | Path = "node",
    json_output: bool = True,
) -> dict | str:
    """Invoke the workspace @foundry-3d/gltf-asset-pack Node CLI."""
    cli_path = Path(cli) if cli is not None else PACK_CLI
    if not cli_path.is_file():
        raise FileNotFoundError(f"@foundry-3d/gltf-asset-pack CLI not found at {cli_path}")
    cmd = [str(node), str(cli_path), *(str(opt) for opt in options)]
    if json_output and "--json" not in cmd:
        cmd.append("--json")
    env = dict(os.environ)
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    proc = subprocess.run(
        cmd,
        cwd=FOUNDRY_ROOT if cwd is None else Path(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if proc.returncode != 0:
        raise ValueError((proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip())
    return json.loads(proc.stdout) if json_output else proc.stdout


def read_glb(path: str | Path):
    """Read a GLB into a Document, decoding EXT_meshopt_compression views via Node."""
    from avatar_rig_kit._gltf import Document, _chunks

    raw = Path(path).read_bytes()
    chunks = dict(_chunks(raw))
    doc = Document(json.loads(chunks[b"JSON"]), chunks[b"BIN\0"])
    compressed = [v for v in doc.views if "EXT_meshopt_compression" in v.get("extensions", {})]
    if compressed:
        decoded = subprocess.check_output(
            ["node", "--input-type=module", "-e", _MESHOPT_DECODE_JS],
            input=raw,
            cwd=FOUNDRY_ROOT,
        )
        start = len(doc.binary)
        doc.binary.extend(decoded)
        for view in compressed:
            view.update(buffer=0, byteOffset=start)
            start += view["byteLength"]
        require(start == len(doc.binary), f"Truncated decoded GLB {path}")
    return doc


def read_primitive(doc, name: str):
    """Read one single-primitive mesh's attributes, triangle indices, and morph targets."""
    mesh = next(m for m in doc.data["meshes"] if m["name"] == name)
    (pr,) = mesh["primitives"]
    attrs = {k: doc.array(v) for k, v in pr["attributes"].items()}
    targets = {
        k: doc.array(t["POSITION"])
        for k, t in zip(mesh.get("extras", {}).get("targetNames", ()), pr.get("targets", ()), strict=True)
    }
    return attrs, doc.array(pr["indices"]).reshape(-1, 3), targets


__all__ = [
    "DEFAULT_BLENDER",
    "FOUNDRY_ROOT",
    "PACK_CLI",
    "STUDY_CLIPS",
    "find_blender",
    "find_toktx",
    "image_bytes",
    "ktx_extract_raw_level",
    "ktx_extract_rgba8",
    "ktx_extract_rgba8_file",
    "ktx_validate",
    "read_glb",
    "read_primitive",
    "require",
    "run_blender_script",
    "run_gltf_asset_pack",
    "run_toktx",
    "smooth",
    "smoothstep",
    "unit",
    "write_json",
]
