import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
MODEL_REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
BATCH_SIZE = 32
MAX_LENGTH = 512


def load_encoder(device):
    from transformers import AutoModel, AutoTokenizer, BertConfig

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=True
    )
    config = BertConfig.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    config.attention_probs_dropout_prob = 0.1
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        config=config,
        trust_remote_code=True,
        add_pooling_layer=False,
    ).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def extract_embeddings(sequences, model, tokenizer, device, desc):
    sequences = list(sequences)
    batches = []
    for start in tqdm(range(0, len(sequences), BATCH_SIZE), desc=desc):
        inputs = tokenizer(
            sequences[start:start + BATCH_SIZE],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)
        token_embeddings = model(**inputs)[0]
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        batches.append(pooled.cpu().numpy())
    return np.concatenate(batches, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Generate VisMoE DNABERT-2 input features.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    tokenizer, model = load_encoder(args.device)
    for species in ("mouse", "human"):
        frame = pd.read_excel(args.data_dir / f"{species}.xlsx", usecols=["tx_sequence"])
        features = extract_embeddings(
            frame["tx_sequence"].astype(str), model, tokenizer, args.device, species
        )
        path = args.data_dir / f"{species}_dnabert2_feats.npy"
        np.save(path, features)
        print(f"Saved {path}, shape={features.shape}")


if __name__ == "__main__":
    main()
