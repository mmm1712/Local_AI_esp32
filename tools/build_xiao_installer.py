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


def build(build_dir, npm_modules, output, revision):
    revision = revision.strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError("Use the full Git commit ID for this firmware build")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        site = Path(tmp) / "site"
        shutil.copytree(ROOT / "installer", site)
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
    args = parser.parse_args()
    build(args.build_dir, args.npm_modules, args.output, args.revision)
