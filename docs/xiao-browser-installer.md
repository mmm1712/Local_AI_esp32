# Install PocketGPT from a browser

The installer supports the XIAO ESP32-S3 with 8 MB flash, 8 MB PSRAM, the Seeed Round Display and a FAT32 microSD card. Connect a USB data cable, close serial monitors, and open the installer in a desktop browser with Web Serial. The [manual installation guide](xiao-touchscreen-demo.md) also explains how to build the firmware yourself.

1. Insert the card, confirm the hardware and choose **Install PocketGPT**. The installer checks the release files and the chip, writes the bootloader, partition table, application and flash model, then verifies each region and resets the board.
2. Keep USB connected while the board writes the three tokenizer files and model payload to the card. Existing matching files are reused. If USB reconnects on a new port, choose **Finish card setup** on the same release. If the verified firmware has not started, press the XIAO’s **RESET** button first. If the installer reports an existing mismatched file, move that file off the card before retrying.
3. Wait for the reply to `hello`. You can then power the board from USB power and chat on the round display.
4. **Run recorded prompts** repeats the three reference questions in forward and reverse order. **Save test report** saves replies, device-reported timings and build IDs locally. The [filmed reference](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json) used USB keypad coordinates. Aggregate tokens per second excludes prompt processing and special tokens.

## Verify a change

The **Build XIAO browser installer** workflow runs on relevant pull requests, relevant branch pushes in forks with Actions enabled, and manual runs. It compiles the firmware and tests the packaged site in Chromium with simulated USB. Its downloadable `pocketgpt-installer-manifest` lists the build revision, file sizes and checksums. Firmware binaries stay on the runner during these checks.

For a local preview, use the build and package commands from the [workflow](../.github/workflows/xiao-installer.yml), then serve the output directory with `uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory PATH_TO_SITE`. Open `http://localhost:8000`.

## Publish a release

Before distributing compiled firmware, complete the project's [linked-dependency review](THIRD_PARTY.md). On the revision to be tagged, put the reviewed materials in `release/xiao-firmware-distribution/`. Use `README.md` to identify the versions, notices, and any corresponding source or relinking materials for that build. Files in that folder are public when the site is published. The packager includes them alongside the project and display notices, the model attribution, and the browser flasher licenses.

A maintainer can enable GitHub Actions as the Pages source and tag the reviewed revision with an `installer-*` tag. A release tag requires the distribution folder and its nonempty index. The workflow deploys Pages after the build and browser tests pass.

Before sharing the first release with users, ask a board owner to test a fresh card, interrupt a transfer, retry **Finish card setup**, and save the six-run report with their board revision and browser.
