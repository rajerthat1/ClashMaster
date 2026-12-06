"""Local APK/resource preparation. Never launches a game or downloads game content."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile

PACKAGE = Path(__file__).resolve().parent


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def supported_engine():
    release = json.loads((PACKAGE / "supported_engine.json").read_text(encoding="utf-8"))
    target = os.environ.get("CR_TARGET_BUILD") or release["apk_version"]
    if target == release["apk_version"]:
        return release
    if target != "16.635.1":
        raise ValueError(f"Unsupported deployment target: {target}")
    build = json.loads((PACKAGE.parent / "docs/native" / target / "build.json").read_text(encoding="utf-8"))
    profile = json.loads((PACKAGE / "versions" / f"native-{target}.json").read_text(encoding="utf-8"))
    if any(build[key] != profile[key] for key in ("package", "abi", "libg_sha256", "libg_build_id")):
        raise ValueError("Target build and native runtime profile disagree")
    return {
        **release,
        "package": build["package"],
        "abi": build["abi"],
        "apk_version": target,
        "apk_version_code": build["apk_version_code"],
        "apk_sha256": build["apk_sha256"],
        "libg_sha256": build["libg_sha256"],
        "resource_directory": build["apk"].removesuffix(".apk"),
        "runtime_content_version": profile["content_version"],
        "runtime_fingerprint_sha256": profile["content_fingerprint_sha256"],
        "runtime_assets_sha256": profile["content_assets_sha256"],
        "runtime_manifest_sha1": profile["content_manifest_sha1"],
    }


def apk_matches_libg(apk, libg_sha256):
    """Return whether the APK carries the exact engine payload hash."""
    try:
        with zipfile.ZipFile(apk) as archive:
            payload = archive.read("lib/arm64-v8a/libg.so")
    except (OSError, KeyError, zipfile.BadZipFile):
        return False
    return hashlib.sha256(payload).hexdigest() == libg_sha256


def apk_matches_release(apk, libg_sha256=None):
    """Accept the pinned download or any re-signed/watermarked copy of the same engine.

    Null's rewrites a custom APK Signing Block entry on every download, so no two official
    downloads share a whole-file hash.  The probe, hooks, and attestation depend on the
    ``libg.so`` payload, which is byte-identical across those copies.  A file that matches
    neither the pinned whole-file hash nor the pinned engine payload is rejected.

    ``libg_sha256`` overrides the supported-engine pin for a target build that is not yet
    promoted to ``supported_engine.json`` (for example the 16.635.1 port).
    """
    release = supported_engine()
    expected_libg = libg_sha256 or release["libg_sha256"]
    try:
        if libg_sha256 is None and sha256(apk) == release["apk_sha256"]:
            return True
    except OSError:
        return False
    return apk_matches_libg(apk, expected_libg)


def relative_file(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid resource path: {name}")
    return path


def validate_update(update: Path):
    release = supported_engine()
    if sha256(update / "fingerprint.json") != release["runtime_fingerprint_sha256"]:
        raise ValueError("Runtime update fingerprint differs from supported_engine.json")
    manifest = json.loads((PACKAGE / "data/competitive/manifest.json").read_text(encoding="utf-8"))
    # Check all required update facts before producing a build tree.
    for name, expected in manifest["source_files"].items():
        if name.startswith("runtime-update/") and sha256(update / name.removeprefix("runtime-update/")) != expected:
            raise ValueError(f"Runtime source hash mismatch: {name}")
    return manifest


def prepare(input_apk: Path, update: Path | None, workspace: Path):
    release = supported_engine()
    if not apk_matches_release(input_apk):
        raise ValueError("Input APK does not carry the supported engine; supply the unmodified supported APK")
    if update is None:
        raise ValueError("Local resource compilation requires --runtime-update.")
    manifest = validate_update(update)
    workspace.mkdir(parents=True, exist_ok=True)
    base = workspace / release["resource_directory"]
    with zipfile.ZipFile(input_apk) as apk:
        for item in apk.infolist():
            if item.is_dir() or not (item.filename.startswith("assets/") or item.filename == "lib/arm64-v8a/libg.so"):
                continue
            destination = base / relative_file(item.filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with apk.open(item) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    shutil.copytree(update, workspace / "runtime-update")
    for name, expected in manifest["source_files"].items():
        if sha256(workspace / name) != expected:
            raise ValueError(f"Prepared resource hash mismatch: {name}")
    print(f"Verified APK and all {len(manifest['source_files'])} pinned resource files", flush=True)


def patch(source: Path, *, probe_only: bool = False):
    game = source / "smali/com/supercell/clashroyale/GameApp.smali"
    text = game.read_text(encoding="utf-8")
    if '"crprobe"' in text:
        raise ValueError("Decoded APK is already patched; use a pristine decode of the supported input APK")
    anchor = ".method public final a()Z\n    .locals 3\n"
    if text.count(anchor) != 1:
        raise ValueError("Unsupported GameApp.a() layout")
    bootstrap = '\n    const-string v0, "crprobe"\n    invoke-static {v0}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n'
    if not probe_only:
        # Return false from the online-loader gate so Titan initializes libg and its renderer directly.
        bootstrap += "    const/4 v0, 0x0\n    return v0\n"
    game.write_text(text.replace(anchor, anchor + bootstrap), encoding="utf-8")
    titan = source / "smali/com/supercell/titan/GameApp.smali"
    text = titan.read_text(encoding="utf-8")
    pattern = r'(    const-string v3, "g"\s+(?:\.line \d+\s+)*invoke-static \{v3\}, Ljava/lang/System;->loadLibrary\(Ljava/lang/String;\)V)'
    text, count = re.subn(
        pattern,
        lambda m: '    const-string v3, "scid_sdk"\n'
        "    invoke-static {v3}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n\n"
        + m[0]
        + '\n\n    const-string v3, "crprobe"\n    invoke-static {v3}, Ljava/lang/System;->loadLibrary(Ljava/lang/String;)V\n    invoke-static {}, Lcom/supercell/titan/GameApp;->nativeBootstrapProbe()V',
        text,
    )
    if count != 1 or text.count("# direct methods") != 1:
        raise ValueError("Unsupported Titan native-library bootstrap layout")
    text = text.replace(
        "# direct methods", "# direct methods\n.method private static native nativeBootstrapProbe()V\n.end method\n"
    )
    titan.write_text(text, encoding="utf-8")


def verify(apk: Path, probe: Path, libg_sha256=None):
    release = supported_engine()
    expected_libg = libg_sha256 or release["libg_sha256"]
    with zipfile.ZipFile(apk) as archive:
        for name, expected in (
            ("lib/arm64-v8a/libg.so", expected_libg),
            ("lib/arm64-v8a/libcrprobe.so", sha256(probe)),
        ):
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Output APK payload mismatch: {name}")
        if any(name.startswith("assets/firstlight/") for name in archive.namelist()):
            raise ValueError("Offline APK must reuse device resources, not bundle an update")
    report = {
        "schema": "firstlight-offline-build.v1",
        "apk_sha256": sha256(apk),
        "probe_sha256": sha256(probe),
        "libg_sha256": expected_libg,
        "resources": "existing-device-update",
    }
    if expected_libg == release.get("libg_sha256"):
        report["supported_engine"] = release
    apk.with_suffix(".build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified output payload and wrote build receipt", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check-input")
    p.add_argument("--input-apk", type=Path, required=True)
    p.add_argument("--libg-sha256", default="")
    p = sub.add_parser("prepare")
    p.add_argument("--input-apk", type=Path, required=True)
    p.add_argument("--runtime-update", type=Path)
    p.add_argument("--workspace", type=Path, required=True)
    p = sub.add_parser("patch")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument(
        "--probe-only",
        action="store_true",
        help="load the probe but keep the original online-loader gate (live client)",
    )
    p = sub.add_parser("verify")
    p.add_argument("--apk", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--libg-sha256", default="")
    args = parser.parse_args()
    if args.command == "check-input":
        expected_libg = args.libg_sha256 or None
        if not apk_matches_release(args.input_apk, expected_libg):
            raise ValueError("Input APK does not carry the supported engine; supply the unmodified supported APK")
        print("Verified original APK", flush=True)
    elif args.command == "prepare":
        prepare(args.input_apk, args.runtime_update, args.workspace)
    elif args.command == "patch":
        patch(args.source, probe_only=args.probe_only)
    else:
        verify(args.apk, args.probe, args.libg_sha256 or None)


if __name__ == "__main__":
    main()
