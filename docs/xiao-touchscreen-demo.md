# PocketGPT on the XIAO Round Touchscreen

- [Run the touchscreen demo](#run-the-touchscreen-demo)
- [See the eight-architecture results](#see-the-eight-architecture-results)

## Run the touchscreen demo

Use a **Seeed XIAO ESP32-S3 with 8 MB flash and 8 MB PSRAM**, a **Seeed Round Display**, a FAT32 microSD card and a USB data cable. [Display assembly](https://wiki.seeedstudio.com/get_start_round_display/)

The demo uses `TOLD_191130`. The microSD supplies the tokenizer and loads part of the model into PSRAM at startup. Replies run from flash and PSRAM. The filmed application was locked to one board. The source here builds a version for compatible boards using the same model files. [Firmware source](../xiao_ai/keyboard_interfaces/xiao_flash_psram/) · [Filmed build and measurements](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

1. **Set up the tools.** Open a terminal in the downloaded folder, or at the root of the `xiao-touchscreen-demo` checkout. Run these commands, then complete the GCC setup and return here. [GCC 16 setup](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/TOOLCHAIN.md#apple-silicon-macos)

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

   Copy the contents of `xiao-demo-assets/microsd/` to the card root. It should contain `PocketGPT-q3-e368e961.bin` and the `pocketgpt_xiao_told191130_v1/` folder with three tokenizer files. Keep `xiao-demo-assets/flash/model.bin` on your computer.

3. **Build and flash.** Connect the board and run `python -m serial.tools.list_ports`. Set `POCKETGPT_PORT` to your board’s USB port, such as `/dev/cu.usbmodem1101` or `/dev/ttyACM0`. Close any serial monitor. Flashing replaces the firmware and model on the board.

   ```sh
   export POCKETGPT_PORT=/dev/cu.usbmodem1101
   BUILD=xiao_ai/keyboard_interfaces/xiao_flash_psram/.pio/build/xiao_flash_psram
   pio run -d xiao_ai/keyboard_interfaces/xiao_flash_psram -e xiao_flash_psram &&
   python -m esptool --chip esp32s3 --port "$POCKETGPT_PORT" --baud 460800 write_flash \
     0x0 "$BUILD/bootloader.bin" \
     0x8000 "$BUILD/partitions.bin" \
     0x10000 "$BUILD/firmware.bin" \
     0xB0000 xiao-demo-assets/flash/model.bin
   ```

4. **Try a reply.** Insert the card, reset the board, type `hello` and tap **GO**. The filmed build replied `Hi.`. To check startup over USB, run `python -m serial.tools.miniterm "$POCKETGPT_PORT" 115200` and reset. A successful boot reports `state=ready ready=1`.

On the filmed XIAO, time per generated text token fell from **1.31 s to 0.89 s**, or about **32%**. The new build reached **1.12 tokens/s** with display updates. The two builds used the same checkpoint with different weight formats. Each ran the same three prompts twice. Timing starts after the prompt is processed. [Measured runs](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

## See the eight-architecture results

The comparison trained eight separate models to **10 million training targets each**, with 9 million from general text and 1 million from dialogue. The score awards a point for a top-three finish on each test, including ties at the cutoff. **Transformer GQA** led with **9 points** across 11 criteria. These were separate experiments from the touchscreen deployment. [All eight models and their scores](../training/results/eight-architecture-comparison.csv)
