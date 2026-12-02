# Training the PocketGPT model for XIAO

The round touchscreen runs a compact copy of the final PocketGPT Transformer on this page. It has **30,460,864 parameters**. The milestones below count **training tokens**. The [eight-architecture comparison](../training/results/eight-architecture-comparison.csv) used separate training runs.

## Pretraining

Training started from random weights. The model learned to predict the next token on general text and dialogue, using a 6,144-entry SentencePiece BPE tokenizer. Dialogue markers identify the speaker and the end of the reply. I used AdamW, warmed up the learning rate over 1,000 updates, lowered it with a cosine schedule, applied weight decay to matrices and capped the combined gradient norm at 1. These settings were used together. [Base training script](https://github.com/mmm1712/Local_AI_esp32/blob/main/training/pocketlm/training/train_friend_base_30m_v2_300m_v1.py) · [Base settings](https://github.com/mmm1712/Local_AI_esp32/blob/main/training/base_v2_config.json) · [Data sources](https://github.com/mmm1712/Local_AI_esp32/blob/main/docs/DATA_PROVENANCE.md)

| Training milestone | Updates | Exact tokens | Held-out dialogue loss | Weights |
| --- | ---: | ---: | ---: | --- |
| Initialization | 0 | 0 | 8.813 | Original file unavailable |
| 50M | 9,766 | 50,001,920 | 2.548 | Original file unavailable |
| 100M | 19,532 | 100,003,840 | 2.293 | Original file unavailable |
| 200M | 39,063 | 200,002,560 | 2.092 | Original file unavailable |
| 300M | 58,594 | 300,001,280 | 1.999 | `pocketgpt-300m-base.pt` |

Lower loss means the model predicted the held-out text better. The video’s 10M example came from a later replay of the original recipe. It used 10,004,480 training tokens. The rows above come from the original run, and their file hashes are in the [checkpoint manifest](../training/xiao-checkpoints.json).

## Fine-tuning

Each row continues from the previous one. Most stages trained on correct replies and the end-of-reply marker. The model still reads the prompt, while the loss scores its predictions for the reply.

| Stage | Updates | What changed | Weights |
| --- | ---: | --- | --- |
| Reply training | 25 | Practiced short correct replies. Balanced the loss across categories such as greetings, questions and emotional reactions. | Original file unavailable |
| Continue reply training | 75 | Kept the same examples and started a fresh AdamW optimizer. | Original file unavailable |
| Rank good and bad replies | 25 | Added a penalty when a wrong reply scored too close to the correct reply. The ranking margin was 0.25 and its loss weight was 0.35. | Original file unavailable |
| Correct known errors | 200 | Expanded the practice set to 1,173 examples covering observed mistakes. Kept category-balanced loss on correct replies. | Original file unavailable |
| Practice native chat format | 600 | Drew equally from eight categories and used the average loss over reply tokens. Practiced the same user, assistant and reply-end markers used at inference. | Original file unavailable |
| Targeted practice | 50 | Repeated examples about the model’s identity and a few arithmetic cases. Mixed in older examples to check retention and used one shared input/output embedding matrix for this branch. | `pocketgpt-tied30m-final.pt` |
| Chat warm-up | 24 | Added short conversations and replayed earlier examples. An extra loss encouraged the model to keep its earlier predictions on the replay examples. | `pocketgpt-chat-warmup.pt` |
| Token preferences | 72 | Kept reply training and replay. At new reply positions, compared the correct token with an alternative sampled from the model and used the warm-up checkpoint as a fixed reference. | `pocketgpt-xiao-full-precision.pt` |

On one 120-prompt panel, the base model passed 19 prompts and the model after targeted practice passed 27. On a separate 56-prompt panel, the final XIAO checkpoint passed 14, compared with 19 for the targeted-practice checkpoint. Those are whole-checkpoint comparisons. The archived runs do not isolate the effect of every technique.

## Use the checkpoints

The checkpoint assets contain four full-precision weight files and `tokenizer.model`. They hold the original FP32 tensors in a weights-only format for inference. Use `SHA256SUMS.txt` to verify the downloads. The [checkpoint manifest](../training/xiao-checkpoints.json) lists file sizes and both the original and exported hashes.

To try a checkpoint on your computer, download or clone the source repository, then run this from `Local_AI_esp32/training`. Replace the quoted path with the full path to your checkpoint and place `tokenizer.model` beside it. [Training source](https://github.com/mmm1712/Local_AI_esp32/tree/main/training)

```sh
python -m pip install torch sentencepiece
python - "/path/to/pocketgpt-xiao-full-precision.pt" <<'PY'
import sys
from pathlib import Path

import sentencepiece as spm
import torch
from pocketlm.training.pocketlm_30m import create_model_30m

checkpoint = Path(sys.argv[1])
tokenizer = spm.SentencePieceProcessor(model_file=str(checkpoint.with_name("tokenizer.model")))
model = create_model_30m().eval()
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
prompt = [4, *tokenizer.encode("hello", out_type=int), 5]
reply = []
with torch.inference_mode():
    for _ in range(24):
        logits, _ = model(torch.tensor([prompt + reply]))
        token = int(logits[0, -1].argmax())
        if token < 10:
            break
        reply.append(token)
print(tokenizer.decode(reply))
PY
```

For the board, use the smaller Flash and PSRAM files exported from the final checkpoint. The training files above are for computer inference. [Install the touchscreen build](xiao-touchscreen-demo.md#run-the-touchscreen-demo) · [Recorded XIAO runs](../xiao_ai/recorded_results/flash-psram-touchscreen/benchmark.json)
