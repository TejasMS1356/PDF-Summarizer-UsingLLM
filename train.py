"""
train.py — Fine-tune T5-small on CNN/DailyMail summarization dataset
Run this ONCE to train and save your model.
Usage: python train.py
"""

import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from datasets import load_dataset
from torch.utils.data import Dataset

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_NAME   = "t5-small"    # lightweight, ~240MB
OUTPUT_DIR   = "./model"     # where fine-tuned model is saved
MAX_INPUT    = 512           # token limit for input article
MAX_TARGET   = 128           # token limit for summary
TRAIN_SUBSET = 300      # number of training examples
VAL_SUBSET   = 500
EPOCHS       = 1
BATCH_SIZE   = 4
LR           = 3e-4
# ────────────────────────────────────────────────────────────────────────────


class SummarizationDataset(Dataset):
    def __init__(self, data, tokenizer, max_input=MAX_INPUT, max_target=MAX_TARGET):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input = max_input
        self.max_target = max_target

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_text  = "summarize: " + item["article"]
        target_text = item["highlights"]

        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_input,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        labels = self.tokenizer(
            target_text,
            max_length=self.max_target,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        label_ids = labels["input_ids"].squeeze()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids":      model_inputs["input_ids"].squeeze(),
            "attention_mask": model_inputs["attention_mask"].squeeze(),
            "labels":         label_ids,
        }


def main():
    print("=" * 60)
    print("  PDF Summarizer — T5 Fine-Tuning")
    print("=" * 60)

    # ── Skip if already trained ──────────────────────────────────────────────
    model_marker = os.path.join(OUTPUT_DIR, "config.json")
    if os.path.exists(model_marker):
        print(f"\n✅ Fine-tuned model already exists at '{OUTPUT_DIR}/'")
        print("   Skipping training. Delete the './model' folder to retrain.")
        print("\n   Run: python app.py  to start the web app.")
        return

    # ── 1. Load tokenizer & base model ──────────────────────────────────────
    print(f"\n[1/4] Loading base model: {MODEL_NAME} ...")
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model     = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    print(f"      Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── 2. Load dataset ──────────────────────────────────────────────────────
    print(f"\n[2/4] Loading CNN/DailyMail dataset (train={TRAIN_SUBSET}, val={VAL_SUBSET}) ...")
    raw = load_dataset("cnn_dailymail", "3.0.0")
    train_data = raw["train"].select(range(TRAIN_SUBSET))
    val_data   = raw["validation"].select(range(VAL_SUBSET))

    train_dataset = SummarizationDataset(train_data, tokenizer)
    val_dataset   = SummarizationDataset(val_data,   tokenizer)
    print(f"      Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # ── 3. Training arguments ────────────────────────────────────────────────
    print(f"\n[3/4] Setting up training ...")
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        warmup_steps=200,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,
        eval_strategy="epoch",        # ← fixed (was evaluation_strategy)
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=0,     # ← set to 0 for Windows compatibility
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # ── 4. Train ─────────────────────────────────────────────────────────────
    print(f"\n[4/4] Training started — ~20-60 min on CPU, ~5 min on GPU")
    print("      Watch loss drop in the logs below:\n")
    trainer.train()

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✅ Model saved to: {OUTPUT_DIR}/")
    print("   Now run: python app.py")


if __name__ == "__main__":
    main()