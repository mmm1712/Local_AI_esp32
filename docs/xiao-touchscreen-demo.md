# PocketGPT for XIAO — Version 2

- [Run the touchscreen demo](#run-the-touchscreen-demo)
- [Follow the touchscreen model’s training and checkpoints](xiao-training-history.md)
- [See the eight-architecture results](#see-the-eight-architecture-results)

## Run the touchscreen demo

Use a **Seeed XIAO ESP32-S3 with 8 MB flash and 8 MB PSRAM**, a **Seeed Round Display**, a FAT32 microSD card and a USB data cable. [Display assembly](https://wiki.seeedstudio.com/get_start_round_display/)

This guide shows how to build the round touchscreen firmware using the same PocketGPT model files as the video. [Firmware source](../xiao_ai/keyboard_interfaces/xiao_flash_psram/)

1. **Set up the tools.** Open Terminal in the repository folder that contains `xiao_ai/`. These steps were tested on an Apple Silicon Mac. Run these commands, complete the GCC 16 setup in the same terminal, and return here. [GCC 16 setup](TOOLCHAIN.md)

   ```sh
   export POCKETGPT_REPO="$PWD"
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install platformio==6.1.19 esptool==4.11.0
   ```

2. **Prepare the card.** Extract and check the included [model ZIP](../xiao_ai/demo_assets/pocketgpt-xiao-flash-psram.zip?raw=true).

   ```sh
   unzip xiao_ai/demo_assets/pocketgpt-xiao-flash-psram.zip -d xiao-demo-assets
   (cd xiao-demo-assets && shasum -a 256 -c SHA256SUMS.txt)
   ```

   Copy the contents of `xiao-demo-assets/microsd/` to the card root. It should contain `PocketGPT-q3-e368e961.bin` and the folder with three tokenizer files. Keep that folder’s name as it appears in the ZIP. Keep `xiao-demo-assets/flash/model.bin` on your computer.

3. **Build and flash.** Run `python -m serial.tools.list_ports` before and after connecting the XIAO. Use the port that appears for the board. In your terminal, enter `export POCKETGPT_PORT='YOUR_PORT'` with that full path in place of `YOUR_PORT`. Close any serial monitor. Flashing replaces the firmware and model on the board.

   ```sh
   BUILD=xiao_ai/keyboard_interfaces/xiao_flash_psram/.pio/build/xiao_flash_psram
   if [ -c "${POCKETGPT_PORT:-}" ]; then
     pio run -d xiao_ai/keyboard_interfaces/xiao_flash_psram -e xiao_flash_psram &&
     python -m esptool --chip esp32s3 --port "$POCKETGPT_PORT" --baud 460800 write_flash \
       0x0 "$BUILD/bootloader.bin" \
       0x8000 "$BUILD/partitions.bin" \
       0x10000 "$BUILD/firmware.bin" \
       0xB0000 xiao-demo-assets/flash/model.bin
   else
     printf '%s\n' 'Set POCKETGPT_PORT to the connected XIAO USB port.' >&2
   fi
   ```

4. **Try a reply.** Insert the card, reset the board, type `hello` and tap **GO**. The filmed build replied `Hi.`. If the screen asks you to copy the model, put `PocketGPT-q3-e368e961.bin` at the root of the microSD card and reset. To check model startup over USB, run `python -m serial.tools.miniterm "$POCKETGPT_PORT" 115200` and reset. It should report `state=ready ready=1`.

   To test a reply over USB, close the serial monitor and run this from the repository root in the environment from step 1.

   ```sh
   python tools/serial_test.py --board xiao --port "$POCKETGPT_PORT"
   ```

   The test waits for the model, sends `hello`, and prints the reply. It exits with an error if the board times out or returns no text. Each run saves the serial transcript and a pass/fail JSON result under `serial-results/xiao-*`.

On the same XIAO, generation went from **1.31 s to 0.89 s per token**, a **32% reduction**. The faster build reached **1.12 tokens/s** with screen updates. [Measured runs](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

For the larger ESP32-S3 DevKit, use its own firmware and model package. [DevKit setup](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/ASSETS.md#devkit)

## See the eight-architecture results

I trained eight architectures on the same data for 10 million tokens each. Transformer GQA led the overall comparison with 9 points across 11 criteria. I trained the touchscreen model in a separate run. [See the architecture scores](../training/results/eight-architecture-comparison.csv) · [How I trained the touchscreen model](xiao-training-history.md)
