# Training PocketGPT for XIAO

I trained a 30.46-million-parameter Transformer from scratch and ran it offline on a Seeed XIAO ESP32-S3 with a round touchscreen.

## Pretraining

I trained the model to predict the next token using general text and dialogue. I used a 6,144-token SentencePiece vocabulary and marked who was speaking and where each reply ended.

I raised the learning rate over the first 1,000 updates, then gradually lowered it. I used AdamW with weight decay on the weight matrices and capped the combined gradient norm at 1. [Training script](../training/pocketlm/training/train_friend_base_30m_v2_300m_v1.py) · [Training settings](../training/base_v2_config.json) · [Data sources](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/DATA_PROVENANCE.md)

| Training tokens | Loss on held-out dialogue |
| ---: | ---: |
| 50M | 2.548 |
| 100M | 2.293 |
| 200M | 2.092 |
| 300M | 1.999 |

These results come from the original run. Lower loss means the model predicted dialogue it hadn’t seen during training more accurately. For the 10M example in the video, I ran the same training recipe again to show an earlier stage.

## Fine-tuning

After 300M tokens, I trained the model on examples of good replies, showed it examples of replies to avoid, and corrected mistakes I saw during testing. I also practiced the chat format used on the device.

For the final XIAO model, I added short conversations and trained it to favor the correct next token over alternatives it generated.

## Running it on XIAO

I compressed the final model to fit on the board. At startup, the XIAO reads the tokenizer from microSD and loads part of the model into PSRAM. It generates replies offline using flash and PSRAM. [Run the touchscreen demo](xiao-touchscreen-demo.md#run-the-touchscreen-demo)

I also ran a separate experiment comparing eight architectures. [See the results](../training/results/eight-architecture-comparison.csv)
