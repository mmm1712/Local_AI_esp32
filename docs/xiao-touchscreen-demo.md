# PocketGPT for XIAO — Version 2

- [Run the touchscreen demo](#run-the-touchscreen-demo)
- [See the eight-architecture results](#see-the-eight-architecture-results)

## Run the touchscreen demo

Use a **Seeed XIAO ESP32-S3 with 8 MB flash and 8 MB PSRAM**, a **Seeed Round Display**, a FAT32 microSD card and a USB data cable. [Display assembly](https://wiki.seeedstudio.com/get_start_round_display/)

The demo uses `TOLD_191130`, a fine-tuned checkpoint of my 30M-parameter TIED30M model. At startup, the board reads the tokenizer from microSD and copies part of the model into PSRAM. It generates replies from flash and PSRAM. The filmed firmware was locked to one board. The source here builds for compatible boards using the same model files. [Firmware source](../xiao_ai/keyboard_interfaces/xiao_flash_psram/) · [Filmed build and measurements](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

1. **Set up the tools.** Open a terminal in the downloaded folder or at the root of the checkout. The build steps were checked on a Mac with Apple Silicon. Run these commands, complete the GCC 16 setup in the same terminal, and return here. [GCC 16 setup](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/TOOLCHAIN.md)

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

On the filmed XIAO, time per generated text token fell from **1.31 s to 0.89 s**, or about **32%**. The new build reached **1.12 tokens/s** with display updates. The two builds used the same checkpoint with different weight formats. Each ran the same three prompts twice. Timing starts after the prompt is processed. [Measured runs](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

For the larger ESP32-S3 DevKit, use its own firmware and model package. [DevKit setup](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/ASSETS.md#devkit)

## See the eight-architecture results

I trained eight separate models to **10 million training targets each**, with 9 million from general text and 1 million from dialogue. A training target is a token the model learns to predict. All eight used the same data, starting with a 128-step pilot, and the same SentencePiece BPE tokenizer. Its vocabulary has **6,144 entries**, including markers for who spoke and where a reply ended. [Tokenizer settings and training code](https://github.com/mmm1712/Local_AI_esp32/blob/main/training/pocketlm/tokenizer/train_tokenizer_candidates.py)

The general text came from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Dialogue came mostly from [SODA](https://huggingface.co/datasets/allenai/soda), with smaller amounts from [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk).

The video’s 11 scoring criteria span the pilot tests, the language results at 10 million targets, and separate training speed and efficiency tests. The speed column measures training throughput on a Mac with roughly 46M-parameter configurations. Lower loss and lower rank sums are better. Each top-three finish earned a point, including ties at the cutoff. **Transformer GQA** led with **9 points**. [All eight models and their scores](../training/results/eight-architecture-comparison.csv)

The touchscreen model came from a separate TIED30M training run. Its base model trained on about **300 million tokens** before later fine-tuning. The published script covers that base run. The eight-architecture runner depends on local experiment archives and is unavailable in this download. [Base training script](https://github.com/mmm1712/Local_AI_esp32/blob/main/training/pocketlm/training/train_friend_base_30m_v2_300m_v1.py) · [Base configuration](https://github.com/mmm1712/Local_AI_esp32/blob/main/training/base_v2_config.json)
