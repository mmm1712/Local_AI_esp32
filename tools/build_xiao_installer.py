"""Assemble a versioned, self-contained browser installer from a real XIAO build."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import struct
import tempfile
from zipfile import ZipFile

from package_xiao import check_partitions

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "xiao_ai/demo_assets/pocketgpt-xiao-flash-psram.zip"
REFERENCE = ROOT / "xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json"
TOKENIZER = "microsd/pocketgpt_xiao_told191130_v1/"
CARD_FILES = [TOKENIZER + f"tokenizer_{part}.bin" for part in ("normalizer", "encoder", "decoder")]
CARD_FILES.append("microsd/PocketGPT-q3-e368e961.bin")
FLASHER_SHA = "d6a4b0b7c9b747a7370cfa976164a962f56332d5faa7c3b45cdb95a2a8b1d456"


def check_image(data, limit):
    if (len(data) < 24 or len(data) > limit or len(data) % 4 or data[0] != 0xe9
            or struct.unpack_from("<H", data, 12)[0] != 9):
        raise ValueError("Expected an ESP32-S3 image that fits its flash region")


def copy_firmware_notices(site, distribution_materials=None):
    notices = site / "firmware-notices"
    notices.mkdir()
    display = ROOT / "xiao_ai/keyboard_interfaces"
    files = {
        "project-license.txt": ROOT / "LICENSE",
        "display-upstream.txt": display / "DISPLAY_UPSTREAM_NOTICES.txt",
        "display-notices.txt": display / "THIRD_PARTY_NOTICES.txt",
        "display-license.txt": display / "xiao_network/src/display/license.txt",
        "font-license.txt": display / "xiao_network/src/display/Fonts/GFXFF/license.txt",
    }
    for name, source in files.items():
        shutil.copyfile(source, notices / name)

    release = notices / "release"
    if distribution_materials is None:
        release.mkdir()
        (release / "README.md").write_text("Local preview. Firmware redistribution materials have not been supplied.\n")
        return
    index = distribution_materials / "README.md"
    if distribution_materials.is_symlink() or any(p.is_symlink() for p in distribution_materials.rglob("*")):
        raise ValueError("Firmware distribution materials must contain regular files, not links to other paths")
    if not index.is_file() or not index.read_text().strip():
        raise ValueError("Supply the reviewed firmware dependency inventory and source/relinking materials "
                         f"in {distribution_materials} with a README.md index before publishing")
    shutil.copytree(distribution_materials, release)


def build(build_dir, npm_modules, output, revision, distribution_materials=None):
    revision = revision.strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError("Use the full Git commit ID for this firmware build")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        site = Path(tmp) / "site"
        shutil.copytree(ROOT / "installer", site)
        copy_firmware_notices(site, distribution_materials)
        assets = site / "assets"
        assets.mkdir()
        shutil.copyfile(ROOT / "docs/images/xiao-touchscreen-img-3508.jpg", site / "xiao.jpg")
        vendor = site / "vendor"
        vendor.mkdir()
        library = (npm_modules / "esptool-js/bundle.js").read_bytes()
        if hashlib.sha256(library).hexdigest() != FLASHER_SHA:
            raise ValueError("Expected the published esptool-js 0.7.1 browser bundle")
        (vendor / "esptool.mjs").write_bytes(library)
        for name in ("esptool-js", "pako", "atob-lite"):
            licenses = [p for p in (npm_modules / name).glob("*") if p.name.lower().startswith("license")]
            if not licenses:
                raise ValueError(f"Missing third-party license for {name}")
            for path in licenses:
                shutil.copyfile(path, vendor / f"{name}-{path.name}")

        def asset(name, data):
            (assets / name).write_bytes(data)
            return {"path": "assets/" + name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

        flash = []
        card = []
        with ZipFile(PACKAGE) as package:
            hashes = json.loads(REFERENCE.read_text())["files_sha256"]

            def checked(name):
                data = package.read(name)
                if hashlib.sha256(data).hexdigest() != hashes[name]:
                    raise ValueError(f"Unexpected model package member {name}")
                return data

            for name, address, limit in (("bootloader.bin", 0, 0x8000), ("partitions.bin", 0x8000, 0x1000),
                                         ("firmware.bin", 0x10000, 0xa0000), ("model.bin", 0xb0000, 0x740000)):
                data = checked("flash/model.bin") if name == "model.bin" else (build_dir / name).read_bytes()
                if not 0 < len(data) <= limit or len(data) % 4:
                    raise ValueError(f"Unexpected size for {name}")
                if name == "partitions.bin":
                    check_partitions(data)
                elif name == "model.bin":
                    if len(data) != limit:
                        raise ValueError("Incomplete flash model")
                else:
                    check_image(data, limit)
                    if name == "firmware.bin" and (revision + "\0").encode() not in data:
                        raise ValueError("Application build and release revision differ")
                flash.append({**asset(name, data), "address": address,
                              "md5": hashlib.md5(data, usedforsecurity=False).hexdigest()})
            for index, name in enumerate(CARD_FILES):
                card.append({**asset(Path(name).name, checked(name)), "index": index,
                             "destination": name.removeprefix("microsd/")})
            for name in ("ATTRIBUTION.md", "MODEL_LICENSE"):
                (site / name).write_bytes(package.read(name))
        manifest = {"schema": 1, "revision": revision, "board": "xiao-flash-psram", "flash": flash, "card": card}
        (site / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
        site.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("build-dir", "npm-modules", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--distribution-materials", type=Path, help="Reviewed notice and source bundle for publication")
    args = parser.parse_args()
    build(args.build_dir, args.npm_modules, args.output, args.revision, args.distribution_materials)
