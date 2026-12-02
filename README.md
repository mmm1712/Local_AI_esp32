# PocketGPT for XIAO — Version 2

I trained a 30.46-million-parameter Transformer and ran it offline on a Seeed XIAO ESP32-S3 with a round touchscreen. This is the project from my video about comparing eight architectures, training PocketGPT, and speeding up replies on the board.

- [Run the round touchscreen demo](docs/xiao-touchscreen-demo.md#run-the-touchscreen-demo)
- [Follow the training and fine-tuning](docs/xiao-training-history.md)
- [See the eight-architecture results](training/results/eight-architecture-comparison.csv)

<img src="docs/images/xiao-touchscreen-img-3508.jpg" alt="PocketGPT answering “How are you?” on the round XIAO display" width="640">

<p><strong>Watch the full video</strong></p>

<a href="https://youtu.be/mdeLR81hHNI">
  <img src="https://i.ytimg.com/vi/mdeLR81hHNI/maxresdefault.jpg"
       alt="Watch How to Train Your Own AI Model for ESP32 on YouTube"
       width="480">
</a>

## Run it on the round touchscreen

Use a Seeed XIAO ESP32-S3 with 8 MB of flash and 8 MB of PSRAM, a Seeed Round Display, and a FAT32 microSD card. The guide shows how to prepare the card, flash the firmware, and check that the model is ready. In my filmed test, typing `hello` produced `Hi.`.

[Browser installer](docs/xiao-browser-installer.md) · [Manual installation](docs/xiao-touchscreen-demo.md) · [XIAO model ZIP](xiao_ai/demo_assets/pocketgpt-xiao-flash-psram.zip?raw=true) · [Firmware source](xiao_ai/keyboard_interfaces/xiao_flash_psram/)

## What made the XIAO faster

At startup the board reads the tokenizer and loads part of the weights from microSD into PSRAM. The rest of the weights are in flash. The board generates the reply from those two places and shows it as it goes.

| On the same round XIAO | Time per generated token |
| --- | ---: |
| Earlier build | 1.31 s |
| Flash and PSRAM build | 0.89 s |

That's **32% less time per token**, or **1.12 tokens per second** in the new build. I used the same three prompts twice on each build. Timing starts after the prompt is processed and includes screen updates in the new build. [Recorded tests](xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)

## How I trained the model

PocketGPT's base run processed about **300 million training tokens**. The training guide explains each fine-tuning step. Four checkpoints are available in the prepared Version 2 release assets for computer inference, from the base model to the full-precision weights exported for XIAO. The video’s 10M example comes from a later replay of the original training recipe.

I separately compared eight architectures. Transformer GQA led the overall score, which combines the pilot tests, the 10M round, and training efficiency checks. The touchscreen weights came from their own training run.

[Training history](docs/xiao-training-history.md) · [Checkpoint files and hashes](training/xiao-checkpoints.json) · [Architecture scorecard](training/results/eight-architecture-comparison.csv)

[License](LICENSE)
