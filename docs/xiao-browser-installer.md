# Install PocketGPT from a browser

The browser installer supports the XIAO ESP32-S3 with 8 MB flash, 8 MB PSRAM, the Seeed Round Display and a FAT32 microSD card. Connect a USB data cable, close serial monitors, and open a release of the installer in a desktop browser with Web Serial. Until the first release is published, the workflow artifact below provides a local preview. The existing [manual installation guide](xiao-touchscreen-demo.md) supports building the firmware yourself.

1. Insert the card. Confirm the hardware and choose **Install PocketGPT**. This replaces the bootloader, partition table, application and flash model. A download and hardware check precedes writing. Each region is read back for verification.
2. Keep USB connected while the board writes the three tokenizer files and model payload to the card. Existing matching files are reused. If USB reconnects as a new port or a transfer is interrupted, choose **Finish card setup** on the same release. If the installer reports an existing mismatched file, move that named file off the card before retrying. The installer never formats the card.
3. Wait for the actual reply to `hello`. You can disconnect the computer, power the board from USB power and chat on the round display.
4. **Run recorded prompts** repeats the three reference questions in forward and reverse order. **Save test report** saves replies, device-reported timings and build IDs locally. The prompts travel over USB and use the firmware's normal inference and display path. The [filmed reference](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json) entered prompts with USB keypad coordinates. Aggregate tokens per second excludes prompt processing and special tokens.

## Build and publish

The **Build XIAO browser installer** workflow compiles the public firmware and creates the `pocketgpt-installer` artifact on a relevant pull request or manual run. Download and extract that artifact into a new folder. Serve it on localhost with `uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory PATH_TO_EXTRACTED_SITE` and open `http://localhost:8000`. The page loads the matching firmware and assets from that same origin.

A maintainer can enable GitHub Actions as the repository's Pages source and push an `installer-*` tag on the tested revision to publish it. The workflow's deployment result contains the public URL. The firmware embeds the source commit. The packager verifies that commit, ESP32-S3 image headers, partition limits, model hashes and the pinned browser flasher before emitting the site. Pull requests produce preview artifacts only.

Before publishing the first release, test a fresh board and card, unplug USB during a card transfer, choose **Finish card setup**, and save the six-run report. Compare the recorded text and timings with the reference for the same model. Report the board revision and browser alongside the results.
