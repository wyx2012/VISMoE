import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
import copy
import os
import itertools
import math
import logging
from tqdm import tqdm
import random

from data_feature import MODEL_REVISION, extract_embeddings, load_encoder
from data_thap import TE_SCALES, te_to_log10

BASE_PATH = Path(__file__).resolve().parent
CHECKPOINT_NAME = "vismoe_independent_test.pth"
DEFAULT_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

LEN_U5 = 200    
LEN_CDS = 2200   
LEN_U3 = 2200    

CONFIG = {
    'seed': 4066,         
    'batch_size': 64,     
    'num_workers': 4,
    'accum_steps': 2,
    'bert_dim': 768,      
    'bio_dim': 67,        
    
    'd_model': 768,       
    'n_experts': 16,       
    
    'top_k': 2,           
    'k_visiting': 5,      
    
    'dropout': 0.3,       
    'aux_loss_weight': 0.05, 
    'rank_loss_weight': 0.2, 
    
    'initial_lr': 1e-4,   
    'weight_decay': 1e-3, 
    'max_epochs': 10,
    'calibration_epochs': 5,
}

logger = logging.getLogger(__name__)

def seed_everything(seed=4066):
    random.seed(seed) 
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    logger.info(f"Global Seed set to {seed}")

def log_section(title):
    logger.info(f"\n{'='*10}\n{title}\n{'='*10}")

class CodonTokenizer:
    def __init__(self):
        bases = ['A', 'C', 'G', 'T']
        codons = [''.join(p) for p in itertools.product(bases, repeat=3)]
        self.mapper = {codon: i+1 for i, codon in enumerate(codons)}
        self.vocab_size = len(self.mapper) + 1
        self.u5_max = LEN_U5
        self.cds_max = LEN_CDS
        self.u3_max = LEN_U3

    def _tokenize(self, seq, max_len):
        seq = str(seq).upper().replace('N', 'A')
        tokens = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3: tokens.append(self.mapper.get(codon, 1))
        real_len = len(tokens)
        if real_len > max_len: tokens = tokens[:max_len]
        else: tokens = tokens + [0] * (max_len - real_len)
        return tokens

    def process(self, full_seq, u5_len, cds_len, u3_len):
        full_seq = str(full_seq).upper().replace('N', 'A')
        u5_len, cds_len, u3_len = int(u5_len), int(cds_len), int(u3_len)
        return (torch.tensor(self._tokenize(full_seq[:u5_len], self.u5_max), dtype=torch.long),
                torch.tensor(self._tokenize(full_seq[u5_len : u5_len + cds_len], self.cds_max), dtype=torch.long),
                torch.tensor(self._tokenize(full_seq[u5_len + cds_len :], self.u3_max), dtype=torch.long))

class HybridDataset(Dataset):
    def __init__(self, frame, bert_feats, tokenizer, label_stats, name):
        self.df = frame
        self.bert_feats = bert_feats
        self.tokenizer = tokenizer
        expected_shape = (len(frame), CONFIG["bert_dim"])
        if bert_feats.shape != expected_shape or not np.isfinite(bert_feats).all():
            raise ValueError(f"{name} requires finite DNABERT-2 features with shape {expected_shape}.")
        self.mean, self.std = label_stats
        self.norm_labels = (frame["mean_te"].to_numpy(dtype=float) - self.mean) / self.std

        logger.info("[%s] Loaded %d samples.", name, len(frame))

        bases = ['A', 'C', 'G', 'T']
        codons = [''.join(p) for p in itertools.product(bases, repeat=3)]
        self.codon_map = {codon: i for i, codon in enumerate(codons)}
        self.token_data = [] 
        self.bio_feats = []
        
        for idx, row in tqdm(self.df.iterrows(), total=len(self.df), desc=f"Processing {name}"):
            seq = str(row['tx_sequence']).upper().replace('N', 'A')
            u5, cds, u3 = int(row['utr5_size']), int(row['cds_size']), int(row['utr3_size'])
            self.token_data.append(self.tokenizer.process(seq, u5, cds, u3))
            
            s_cds = seq[u5 : u5 + cds]
            cds_tokens = []
            if len(s_cds) >= 3:
                for i in range(0, len(s_cds), 3):
                    codon = s_cds[i:i+3]
                    idx_c = self.codon_map.get(codon, 64)
                    if idx_c < 64: cds_tokens.append(idx_c)
            
            if len(cds_tokens) > 0:
                t = torch.tensor(cds_tokens, dtype=torch.long)
                freq = torch.bincount(t, minlength=65).float() / len(cds_tokens)
                freq = torch.log(freq + 1e-6)
            else: freq = torch.zeros(65)
            
            gc = (s_cds.count('G') + s_cds.count('C')) / (len(s_cds) + 1e-6)
            slen = math.log(len(s_cds) + 1e-6)
            self.bio_feats.append(torch.cat([freq, torch.tensor([gc, slen])], dim=0))
            
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        return (*self.token_data[idx], 
                torch.tensor(self.bert_feats[idx], dtype=torch.float32),
                self.bio_feats[idx],
                torch.tensor(self.norm_labels[idx], dtype=torch.float32))

class SequenceEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2), nn.BatchNorm1d(d_model), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(d_model, d_model, 3, padding=1), nn.BatchNorm1d(d_model), nn.ReLU(),
            nn.MaxPool1d(2) 
        )
    def forward(self, x):
        x = self.emb(x); x = self.dropout(x); x = x.permute(0, 2, 1)
        x = self.conv(x); x = x.permute(0, 2, 1)
        return x

class GLUExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.w_gate = nn.Linear(input_dim, hidden_dim)
        self.w_val = nn.Linear(input_dim, hidden_dim)
        self.w_out = nn.Linear(hidden_dim, input_dim)
        self.act = nn.SiLU() 
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = self.act(self.w_gate(x))
        val = self.w_val(x)
        out = self.w_out(gate * val) 
        return self.dropout(out)

class TopKRouter(nn.Module):
    def __init__(self, input_dim, n_experts, top_k):
        super().__init__()
        self.gate = nn.Linear(input_dim, n_experts)
        self.top_k = top_k
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        logits = self.gate(x)
        weights = self.softmax(logits) 
        top_k_vals, top_k_indices = torch.topk(weights, self.top_k, dim=-1)
        top_k_vals = top_k_vals / (top_k_vals.sum(dim=-1, keepdim=True) + 1e-9)
        return top_k_vals, top_k_indices, weights

class AffineHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.shift = nn.Parameter(torch.zeros(1))
    def forward(self, x): return x * self.scale + self.shift

class AttnFusionMoE(nn.Module):
    def __init__(self, vocab_size, bert_dim, bio_dim, d_model, n_experts, top_k, dropout):
        super().__init__()
        self.enc_u5 = SequenceEncoder(vocab_size, d_model, dropout)
        self.enc_cds = SequenceEncoder(vocab_size, d_model, dropout)
        self.enc_u3 = SequenceEncoder(vocab_size, d_model, dropout)
        self.global_proj = nn.Sequential(nn.Linear(bert_dim + bio_dim, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.router = TopKRouter(d_model, n_experts, top_k)
        
        self.experts = nn.ModuleList([GLUExpert(d_model, d_model * 2, dropout) for _ in range(n_experts)])
        
        self.regressor = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model // 2, 1))
        self.output_adapter = AffineHead()

    def forward(self, u5, cds, u3, bert_x, bio_x):
        s_u5 = self.enc_u5(u5); s_cds = self.enc_cds(cds); s_u3 = self.enc_u3(u3)
        local_seq = torch.cat([s_u5, s_cds, s_u3], dim=1)
        global_vec = torch.cat([bert_x, bio_x], dim=1)
        global_vec = self.global_proj(global_vec).unsqueeze(1) 
        attn_out, _ = self.cross_attn(query=global_vec, key=local_seq, value=local_seq)
        x = self.norm(global_vec + attn_out).squeeze(1)
        
        weights, indices, gate_weights = self.router(x)
        
        batch_size, top_k = indices.size()
        final_output = torch.zeros_like(x)
        flat_indices = indices.view(-1)
        flat_weights = weights.view(-1)
        batch_indices = torch.arange(batch_size, device=x.device).repeat_interleave(top_k)
        
        for e_id, expert in enumerate(self.experts):
            mask = (flat_indices == e_id)
            if mask.any():
                input_indices = batch_indices[mask]
                expert_out = expert(x[input_indices])
                final_output.index_add_(0, input_indices, expert_out * flat_weights[mask].unsqueeze(1))
        
        return self.output_adapter(self.regressor(final_output).squeeze(-1)), gate_weights, indices

class RankLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, y_pred, y_true):
        y_pred = y_pred.view(-1, 1); y_true = y_true.view(-1, 1)
        pred_diff = y_pred - y_pred.t()
        true_diff = y_true - y_true.t()
        mask = (torch.abs(true_diff) > 1e-4).float()
        target_sign = torch.sign(true_diff)
        loss = torch.relu(-target_sign * pred_diff) * mask
        return loss.sum() / (mask.sum() + 1e-9)

def compute_aux_loss(gate_weights, n_experts):
    density = gate_weights.mean(dim=0)
    importance = gate_weights.mean(dim=0)
    loss = torch.sum(density * importance) * n_experts
    return loss

def calculate_metrics(y_true_norm, y_pred_norm, mean, std):
    y_true_norm = np.array(y_true_norm)
    y_pred_norm = np.array(y_pred_norm)
    y_true = y_true_norm * std + mean
    y_pred = y_pred_norm * std + mean
    if len(y_true) < 2: return 0.0, 0.0, 0.0, 0.0
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    pcc, _ = pearsonr(y_true, y_pred)
    scc, _ = spearmanr(y_true, y_pred)
    return r2, pcc, scc, mse

def train_one_epoch(model, loader, optimizer, criterion, device, accum_steps, epoch_idx, desc, scheduler=None, rank_loss_fn=None):
    model.train()
    optimizer.zero_grad()
    total_loss = 0
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"{desc} Ep {epoch_idx}", leave=False)
    for i, (u5, cds, u3, bert_x, bio_x, targets) in pbar:
        u5, cds, u3 = u5.to(device), cds.to(device), u3.to(device)
        bert_x, bio_x, targets = bert_x.to(device), bio_x.to(device), targets.to(device)
        
        outputs, gate_weights, _ = model(u5, cds, u3, bert_x, bio_x)
        task_loss = criterion(outputs, targets)
        aux_loss = compute_aux_loss(gate_weights, CONFIG['n_experts'])
        
        rank_val = 0.0
        if rank_loss_fn is not None and "P3" in desc:
            rank_val = rank_loss_fn(outputs, targets)
            loss = task_loss + CONFIG['aux_loss_weight'] * aux_loss + CONFIG['rank_loss_weight'] * rank_val
        else:
            loss = task_loss + CONFIG['aux_loss_weight'] * aux_loss
            
        window_start = i - i % accum_steps
        window_steps = min(accum_steps, len(loader) - window_start)
        (loss / window_steps).backward()
        if (i + 1) % accum_steps == 0 or i + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item()
        
        log_str = f"Loss:{loss.item():.3f}"
        if rank_loss_fn is not None and "P3" in desc: log_str += f" | Rank:{rank_val.item():.3f}"
        pbar.set_postfix_str(log_str)
    
    if scheduler is not None: scheduler.step()
    return total_loss / len(loader)

def select_visiting_experts(model, loader, device, k_visit):
    logger.info("\n[Strategy] Selecting Visiting Experts...")
    model.eval()
    expert_counts = torch.zeros(CONFIG['n_experts']).to(device)
    with torch.inference_mode():
        for u5, cds, u3, bert_x, bio_x, _ in tqdm(loader, desc="Collecting Expert Usage"):
            u5, cds, u3 = u5.to(device), cds.to(device), u3.to(device)
            bert_x, bio_x = bert_x.to(device), bio_x.to(device)
            
            s_u5 = model.enc_u5(u5); s_cds = model.enc_cds(cds); s_u3 = model.enc_u3(u3)
            local_seq = torch.cat([s_u5, s_cds, s_u3], dim=1)
            global_vec = torch.cat([bert_x, bio_x], dim=1)
            global_vec = model.global_proj(global_vec).unsqueeze(1)
            attn_out, _ = model.cross_attn(query=global_vec, key=local_seq, value=local_seq)
            x = model.norm(global_vec + attn_out).squeeze(1)
            
            _, indices, _ = model.router(x)
            expert_counts += torch.bincount(indices.view(-1), minlength=CONFIG['n_experts'])
            
    selected = np.argsort(expert_counts.cpu().numpy())[::-1][:k_visit].tolist()
    logger.info(f"Selected Experts for Human: {selected}")
    return selected

@torch.inference_mode()
def evaluate_loader(model, loader, device, desc="Dataset"):
    model.eval()
    all_preds_norm, all_labels_norm = [], []
    dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    mean, std = dataset.mean, dataset.std
    
    for u5, cds, u3, bert_x, bio_x, targets in loader:
        outputs, _, _ = model(
            u5.to(device), cds.to(device), u3.to(device), bert_x.to(device), bio_x.to(device)
        )
        all_preds_norm.extend(outputs.cpu().numpy())
        all_labels_norm.extend(targets.numpy())
            
    r2, pcc, scc, mse = calculate_metrics(all_labels_norm, all_preds_norm, mean, std)
    logger.info(f"[{desc}] R2:{r2:.4f} | PCC:{pcc:.4f} | SCC:{scc:.4f} | MSE (log10 TE):{mse:.4f}")
    return r2, pcc, scc, mse


def split_indices(symbols, seed):
    groups, _ = pd.factorize(symbols)
    train_groups, holdout_groups = train_test_split(np.unique(groups), test_size=0.2, random_state=seed)
    val_groups, test_groups = train_test_split(holdout_groups, test_size=0.5, random_state=seed)
    return {
        name: np.flatnonzero(np.isin(groups, members))
        for name, members in (("train", train_groups), ("val", val_groups), ("test", test_groups))
    }


def build_loaders(frame, features, tokenizer, name):
    indices = split_indices(frame["SYMBOL"], CONFIG["seed"])
    train_labels = frame["mean_te"].to_numpy()[indices["train"]]
    stats = (float(train_labels.mean()), float(train_labels.std()) + 1e-6)
    dataset = HybridDataset(frame, features, tokenizer, stats, name)
    loaders = {
        split: DataLoader(
            Subset(dataset, rows), batch_size=CONFIG["batch_size"],
            shuffle=split == "train", num_workers=CONFIG["num_workers"],
        )
        for split, rows in indices.items()
    }
    counts = {split: len(rows) for split, rows in indices.items()}
    logger.info("%s 8:1:1 split by gene: %s", name, counts)
    return loaders, stats, {split: rows.tolist() for split, rows in indices.items()}

def main():
    parser = argparse.ArgumentParser(description="Train VisMoE and evaluate independent Human and Mouse test sets.")
    parser.add_argument("--data-dir", type=Path, default=BASE_PATH)
    parser.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT_NAME))
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument(
        "--input-te-scale", choices=TE_SCALES, default="log10",
        help="Scale of mean_te in the input workbooks. The paper describes preprocessed log10 TE.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    log_section("INITIALIZATION")
    seed_everything(CONFIG['seed'])
    tokenizer = CodonTokenizer()
    device = args.device

    encoder_tokenizer, encoder = load_encoder(device)
    loaders, label_stats, splits = {}, {}, {}
    for species in ("mouse", "human"):
        frame = pd.read_excel(args.data_dir / f"{species}.xlsx")
        frame["mean_te"] = te_to_log10(frame["mean_te"], args.input_te_scale)
        features = extract_embeddings(
            frame["tx_sequence"].astype(str), encoder, encoder_tokenizer, device, species
        )
        loaders[species], label_stats[species], splits[species] = build_loaders(
            frame, features, tokenizer, species
        )
    del encoder
    mouse, human = loaders["mouse"], loaders["human"]

    model = AttnFusionMoE(
        tokenizer.vocab_size, CONFIG['bert_dim'], CONFIG['bio_dim'], CONFIG['d_model'],
        CONFIG['n_experts'], CONFIG['top_k'], CONFIG['dropout'],
    ).to(device)
    
    criterion_stable = nn.SmoothL1Loss(beta=1.0)
    
    log_section("PHASE 1: MOUSE PRE-TRAINING")
    head_params = list(map(id, model.output_adapter.parameters()))
    base_params = filter(lambda p: id(p) not in head_params, model.parameters())
    optimizer = optim.AdamW([{'params': base_params}, {'params': model.output_adapter.parameters(), 'weight_decay': 0.0}], 
                            lr=CONFIG['initial_lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['max_epochs'], eta_min=1e-6)
    
    best_r2 = -float('inf'); best_state = None
    for epoch in range(CONFIG['max_epochs']):
        train_one_epoch(model, mouse["train"], optimizer, criterion_stable, device, CONFIG['accum_steps'], epoch+1, desc="P1 Mouse", scheduler=scheduler)
        r2, *_ = evaluate_loader(model, mouse["val"], device, desc=f"Mouse Val P1 Epoch {epoch+1}")
        if r2 > best_r2: best_r2 = r2; best_state = copy.deepcopy(model.state_dict())
    
    logger.info(f"-> Phase 1 Best R2: {best_r2:.4f}")
    model.load_state_dict(best_state)
    
    log_section("PHASE 2: VISITING EXPERTS")
    v_ids = select_visiting_experts(model, human["train"], device, CONFIG['k_visiting'])
    
    for name, param in model.named_parameters(): param.requires_grad = False
    trainable_modules = [model.cross_attn, model.norm, model.global_proj, model.output_adapter, model.regressor]
    for module in trainable_modules:
        for param in module.parameters(): param.requires_grad = True
    for idx in v_ids:
        for param in model.experts[idx].parameters(): param.requires_grad = True
        
    ft_optim = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)
    ft_scheduler = optim.lr_scheduler.CosineAnnealingLR(ft_optim, T_max=CONFIG['max_epochs'], eta_min=1e-6)
    
    best_v_r2 = -float('inf'); best_v_state = copy.deepcopy(model.state_dict())
    for ep in range(CONFIG['max_epochs']):
        train_one_epoch(model, human["train"], ft_optim, criterion_stable, device, 1, ep+1, desc="P2 Visit", scheduler=ft_scheduler)
        r2, *_ = evaluate_loader(model, human["val"], device, desc=f"Human Val P2 Epoch {ep+1}")
        if r2 > best_v_r2: best_v_r2 = r2; best_v_state = copy.deepcopy(model.state_dict())
            
    logger.info(f"-> Phase 2 Best R2: {best_v_r2:.4f}")
    
    log_section("PHASE 3: RANK-AWARE CALIBRATION")
    model.load_state_dict(best_v_state)
    rank_loss = RankLoss()
    criterion_p3 = nn.MSELoss()
    
    for param in model.parameters(): param.requires_grad = True
    model.enc_u5.requires_grad_(False); model.enc_cds.requires_grad_(False); model.enc_u3.requires_grad_(False)
    
    p3_optim = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5, weight_decay=1e-4)
    calibration_epochs = CONFIG["calibration_epochs"]
    p3_scheduler = optim.lr_scheduler.CosineAnnealingLR(p3_optim, T_max=calibration_epochs, eta_min=1e-7)

    best_final_r2 = -float("inf")
    best_final_state = None
    for ep in range(calibration_epochs):
        train_one_epoch(model, human["train"], p3_optim, criterion_p3, device, 1, ep+1, desc="P3 Rank", scheduler=p3_scheduler, rank_loss_fn=rank_loss)
        r2, *_ = evaluate_loader(model, human["val"], device, desc=f"Human Val P3 Epoch {ep+1}")
        if r2 > best_final_r2:
            best_final_r2 = r2
            best_final_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_final_state)
    logger.info("Best Phase 3 Human validation R2: %.4f", best_final_r2)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": CONFIG,
        "visiting_ids": v_ids,
        "validation_r2": float(best_final_r2),
        "tokenizer_vocab": tokenizer.vocab_size,
        "label_stats": label_stats,
        "input_te_scale": args.input_te_scale,
        "split_indices": splits,
        "dnabert2_revision": MODEL_REVISION,
    }
    torch.save(checkpoint, args.checkpoint)
    logger.info("Saved validation-selected checkpoint to %s", args.checkpoint.resolve())

    log_section("INDEPENDENT TEST EVALUATION")
    model.requires_grad_(False)
    evaluate_loader(model, human["test"], device, desc="Human Test")
    evaluate_loader(model, mouse["test"], device, desc="Mouse Test")

if __name__ == "__main__":
    main()
