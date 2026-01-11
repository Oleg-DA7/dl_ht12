# main.py
# Minimal EN->FR Europarl fine-tuning (fast) + train loss plot + cross-attention visualization
# No BLEU, no multiprocessing (Windows-safe).
#
# Requirements:
#   pip install -U torch transformers datasets accelerate sentencepiece matplotlib
#
# Notes:
# - Uses a small subset for speed.
# - Disables evaluation and saving during training for speed.
# - Plots TRAIN loss from Trainer logs.
# - Visualizes averaged cross-attention (layers+heads) for a few sentences.

import random
from itertools import islice

import numpy as np
import matplotlib.pyplot as plt
import torch

from datasets import load_dataset, Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# -------------------------
# Config (fast defaults)
# -------------------------
SEED = 42

SRC_LANG = "en"
TRG_LANG = "fr"
EUROPARL_CONFIG = f"{SRC_LANG}-{TRG_LANG}"

MODEL_CKPT = "Helsinki-NLP/opus-mt-en-fr"

N_TRAIN = 5000
N_VALID = 2000            # not used (we skip validation for speed)

MAX_SRC_LEN = 64
MAX_TRG_LEN = 64

TRAIN_EPOCHS = 1
TRAIN_BS = 32          # reduce to 16 if OOM on GPU

ATTN_EXAMPLES = [
    "This is my first attempt at building a machine translation module.",
    "It uses recurrent neural networks (RNNs) and seq2seq.",
    "All input data is trimmed to a minimum for speed, and the hyperparameters are also tuned.",
]


def take_n(streaming_ds, n: int):
    return list(islice(streaming_ds, n))


def preprocess_factory(tokenizer):
    """
    Batch preprocess for datasets.map; handles new/old tokenizer APIs.
    """
    def preprocess(batch):
        src_texts = [x[SRC_LANG] for x in batch["translation"]]
        trg_texts = [x[TRG_LANG] for x in batch["translation"]]

        try:
            model_inputs = tokenizer(
                src_texts,
                max_length=MAX_SRC_LEN,
                truncation=True,
            )
            labels = tokenizer(
                text_target=trg_texts,
                max_length=MAX_TRG_LEN,
                truncation=True,
            )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs
        except TypeError:
            model_inputs = tokenizer(
                src_texts,
                max_length=MAX_SRC_LEN,
                truncation=True,
            )
            with tokenizer.as_target_tokenizer():
                labels = tokenizer(
                    trg_texts,
                    max_length=MAX_TRG_LEN,
                    truncation=True,
                )
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

    return preprocess


def build_training_args():
    """
    Transformers API compatibility:
    - eval_strategy vs evaluation_strategy
    """
    import inspect
    arg_names = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)

    common: dict[str, str | int | float | bool] = dict(
        output_dir="./marian_europarl_en_fr_min",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=10,
        num_train_epochs=TRAIN_EPOCHS,
        learning_rate=0.0001,
        per_device_train_batch_size=TRAIN_BS,
        fp16=torch.cuda.is_available(),
        seed=SEED,
        report_to="none",
        predict_with_generate=False,  # IMPORTANT for speed (no generation during training)
    )

    # Disable evaluation during training for speed
    if "eval_strategy" in arg_names:
        common["eval_strategy"] = "no"
    elif "evaluation_strategy" in arg_names:
        common["evaluation_strategy"] = "no"

    return Seq2SeqTrainingArguments(**common)  # type: ignore


def make_trainer(model, train_tok, data_collator):
    args = build_training_args()
    return Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        data_collator=data_collator,
    )


def plot_train_loss(trainer):
    log_history = trainer.state.log_history
    steps, losses = [], []
    for row in log_history:
        steps.append(row["step"])
        losses.append(row["loss"])

    plt.figure()
    plt.plot(steps, losses, label="train loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("Train loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def translate(model, tokenizer, text: str, device, max_new_tokens=64):
    inputs = tokenizer([text], return_tensors="pt", truncation=True, max_length=MAX_SRC_LEN).to(device)
    gen = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tokenizer.decode(gen[0], skip_special_tokens=True)


@torch.no_grad()
def get_cross_attention_matrix(model, tokenizer, src_text: str, device, max_new_tokens=64):
    """
    Returns:
      src_tokens: list[str]
      trg_tokens: list[str] (decoder output tokens)
      attn: np.array [tgt_len-1, src_len] averaged over layers & heads
    """
    model.eval()
    model.config.output_attentions = True

    enc = tokenizer([src_text], return_tensors="pt", truncation=True, max_length=MAX_SRC_LEN).to(device)
    gen_ids = model.generate(**enc, max_new_tokens=max_new_tokens)

    # Shift decoder inputs for better alignment:
    dec_inp = gen_ids[:, :-1]
    dec_out = gen_ids[:, 1:]

    out = model(
        input_ids=enc["input_ids"],
        attention_mask=enc.get("attention_mask", None),
        decoder_input_ids=dec_inp,
        return_dict=True,
    )

    # cross_attentions: tuple(layers) each [batch, heads, tgt_len-1, src_len]
    cross = torch.stack(list(out.cross_attentions), dim=0)   # [layers, batch, heads, tgt, src]
    attn = cross.mean(dim=0).mean(dim=1)[0].detach().cpu().numpy()  # [tgt_len-1, src_len]

    src_tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].detach().cpu().tolist())
    trg_tokens = tokenizer.convert_ids_to_tokens(dec_out[0].detach().cpu().tolist())

    return src_tokens, trg_tokens, attn


def plot_attention(src_tokens, trg_tokens, attn, title="Cross-attention"):
    plt.figure(figsize=(10, 6))
    plt.imshow(attn, aspect="auto")
    plt.title(title)
    plt.xlabel("Source tokens")
    plt.ylabel("Target tokens")

    plt.xticks(range(len(src_tokens)), src_tokens, rotation=45, ha="right", fontsize=8)
    plt.yticks(range(len(trg_tokens)), trg_tokens, fontsize=8)

    plt.colorbar()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE:", device)

    # 1) Load Europarl (streaming) and take subset
    print("Loading Europarl (streaming)...")
    ds_stream = load_dataset(
        "Helsinki-NLP/europarl",
        EUROPARL_CONFIG,
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    samples = take_n(ds_stream, N_TRAIN + N_VALID)
    ds = Dataset.from_list(samples).shuffle(seed=SEED)

    train_ds = ds.select(range(0, N_TRAIN))
    print("Train size:", len(train_ds))
    ex0 = train_ds[0]["translation"]
    print("Example:", ex0[SRC_LANG][:120], "->", ex0[TRG_LANG][:120])

    # 2) Load tokenizer/model (requires sentencepiece)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CKPT)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CKPT, attn_implementation="eager").to(device)

    # 3) Tokenize train set
    preprocess = preprocess_factory(tokenizer)
    train_tok = train_ds.map(
        preprocess,
        batched=True,
        batch_size=1000,
        remove_columns=train_ds.column_names,
    )

    # 4) Train (fast)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    trainer = make_trainer(model, train_tok, data_collator)
    trainer.train()

    # 5) Plot train loss
    plot_train_loss(trainer)

    # 6) Translate + attention for a few examples
    for s in ATTN_EXAMPLES:
        print("\nSRC:", s)
        print("TRG:", translate(model, tokenizer, s, device))

        src_toks, trg_toks, attn = get_cross_attention_matrix(model, tokenizer, s, device)
        plot_attention(src_toks, trg_toks, attn, title=f"Cross-attention: {s}")


if __name__ == "__main__":
    main()
