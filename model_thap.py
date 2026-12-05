import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data_feature import MODEL_REVISION, extract_embeddings, load_encoder
from data_thap import te_to_log10
from train import (
    BASE_PATH,
    CHECKPOINT_NAME,
    DEFAULT_DEVICE,
    AttnFusionMoE,
    CodonTokenizer,
    HybridDataset,
    evaluate_loader,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained VisMoE checkpoint on ER stress zero-shot.")
    parser.add_argument("--data-dir", type=Path, default=BASE_PATH)
    parser.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT_NAME))
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("dnabert2_revision") != MODEL_REVISION or "label_stats" not in checkpoint:
        parser.error("Use a checkpoint from the updated train.py with training label statistics and matching DNABERT-2 features.")
    config = checkpoint["config"]
    tokenizer = CodonTokenizer()

    column_map = {
        "mRNA": "tx_sequence",
        "5_UTR_length": "utr5_size",
        "CDS_length": "cds_size",
        "3_UTR_length": "utr3_size",
        "TE_mean_THAP": "mean_te",
    }
    frame = pd.read_csv(args.data_dir / "final_dataset_for_dl.csv", usecols=list(column_map))
    frame = frame.rename(columns=column_map)
    frame["mean_te"] = te_to_log10(frame["mean_te"], "raw")

    encoder_tokenizer, encoder = load_encoder(args.device)
    features = extract_embeddings(
        frame["tx_sequence"].astype(str), encoder, encoder_tokenizer, args.device, "ER stress"
    )
    del encoder
    dataset = HybridDataset(frame, features, tokenizer, checkpoint["label_stats"]["human"], "ER stress")
    loader = DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=False, num_workers=config["num_workers"]
    )

    model = AttnFusionMoE(
        tokenizer.vocab_size, config["bert_dim"], config["bio_dim"], config["d_model"],
        config["n_experts"], config["top_k"], config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device).requires_grad_(False)
    evaluate_loader(model, loader, args.device, desc="ER Stress Zero-Shot")


if __name__ == "__main__":
    main()
