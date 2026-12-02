import hashlib
import json
import struct
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_xiao_installer as pack


class InstallerPackageTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.revision = "a" * 40
        self.images = self.work / "images"
        self.modules = self.work / "modules"
        self.site = self.work / "site"
        self.images.mkdir()
        for name in ("esptool-js", "pako", "atob-lite"):
            package = self.modules / name
            package.mkdir(parents=True)
            (package / "LICENSE").write_text("Local unit test fixture")
        (self.modules / "esptool-js/bundle.js").write_bytes(b"fixture")
        # Header fixtures are for the packager only and never leave this temporary directory.
        image = bytearray(128)
        image[:2] = bytes([0xe9, 1])
        struct.pack_into("<H", image, 12, 9)
        (self.images / "bootloader.bin").write_bytes(image)
        image[32:73] = self.revision.encode() + b"\0"
        (self.images / "firmware.bin").write_bytes(image)
        partitions = b"".join(struct.pack("<HBBII16sI", 0x50aa, kind, sub, offset, size, name, 0)
                              for kind, sub, offset, size, name in (
            (1, 2, 0x9000, 0x5000, b"nvs"), (0, 0, 0x10000, 0xa0000, b"app0"),
            (1, 0x40, 0xb0000, 0x740000, b"model"), (1, 3, 0x7f0000, 0x10000, b"coredump")))
        (self.images / "partitions.bin").write_bytes(partitions)

    def build(self):
        with patch.object(pack, "FLASHER_SHA", hashlib.sha256(b"fixture").hexdigest()):
            pack.build(self.images, self.modules, self.site, self.revision)

    def test_published_model_and_tokenizer_files_match_release_and_manifest(self):
        self.build()
        manifest = json.loads((self.site / "release.json").read_text())
        self.assertEqual(manifest["revision"], self.revision)
        self.assertEqual([x["address"] for x in manifest["flash"]], [0, 0x8000, 0x10000, 0xb0000])
        self.assertEqual([x["index"] for x in manifest["card"]], list(range(4)))
        for entry in manifest["flash"] + manifest["card"]:
            data = (self.site / entry["path"]).read_bytes()
            self.assertEqual(entry["bytes"], len(data))
            self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        for name in ("xiao.jpg", "vendor/esptool.mjs", "ATTRIBUTION.md", "MODEL_LICENSE"):
            self.assertTrue((self.site / name).is_file())
        self.assertIn("Local preview", (self.site / "firmware-notices/release/README.md").read_text())
        with self.assertRaises(FileExistsError):
            self.build()

    def test_distribution_requires_an_index_and_includes_reviewed_materials(self):
        notices = self.work / "reviewed"
        notices.mkdir()
        site = self.work / "notice-test"
        for content in (None, "  "):
            site.mkdir()
            if content is not None:
                (notices / "README.md").write_text(content)
            with self.assertRaisesRegex(ValueError, "dependency inventory"):
                pack.copy_firmware_notices(site, notices)
            shutil.rmtree(site)
        site.mkdir()
        (notices / "README.md").write_text("Reviewed dependency inventory for the release")
        (notices / "source.txt").write_text("Source locations for the release")
        pack.copy_firmware_notices(site, notices)
        self.assertEqual((site / "firmware-notices/release/source.txt").read_bytes(),
                         (notices / "source.txt").read_bytes())
        self.assertEqual((site / "firmware-notices/project-license.txt").read_bytes(),
                         (ROOT / "LICENSE").read_bytes())

    def test_distribution_rejects_a_link_outside_the_reviewed_folder(self):
        notices = self.work / "reviewed"
        notices.mkdir()
        (notices / "README.md").write_text("Reviewed dependency inventory for the release")
        (notices / "linked-file").symlink_to(self.images / "firmware.bin")
        with self.assertRaisesRegex(ValueError, "links"):
            pack.build(self.images, self.modules, self.site, self.revision, notices)
        self.assertFalse(self.site.exists())

    def test_mismatched_or_oversize_app_leaves_no_output(self):
        (self.images / "firmware.bin").write_bytes((self.images / "bootloader.bin").read_bytes())
        with self.assertRaisesRegex(ValueError, "revision differ"):
            self.build()
        self.assertFalse(self.site.exists())
        with self.assertRaises(ValueError):
            pack.check_image(bytes(0xa0001), 0xa0000)

    def test_wrong_partition_table_is_rejected_before_output(self):
        (self.images / "partitions.bin").write_bytes(bytes(256))
        with self.assertRaisesRegex(ValueError, "partition"):
            self.build()
        self.assertFalse(self.site.exists())


if __name__ == "__main__":
    unittest.main()
