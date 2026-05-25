import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from transformers import AutoTokenizer, AutoModel
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


# CONFIG

@dataclass
class SmartChunkerConfig:
    # Encoder
    encoder_name: str   = "intfloat/multilingual-e5-small"
    hidden_size:  int   = 384
    max_seq_len:  int   = 192
    max_sents:    int   = 20
    dropout:      float = 0.2

    # Cross-Sentence Attention
    n_layers: int = 2
    n_heads:  int = 4

    # Faz 1
    phase1_head_lr:    float = 1e-4
    phase1_max_epochs: int   = 5
    phase1_patience:   int   = 3

    # Faz 2
    phase2_encoder_lr: float = 5e-6
    phase2_head_lr:    float = 2e-5
    phase2_max_epochs: int   = 15
    phase2_patience:   int   = 4

    # Ortak
    weight_decay: float = 0.01
    phase1_batch_size: int = 1024
    phase2_batch_size: int = 96
    grad_clip:    float = 1.0
    accum_steps:  int   = 1

    # ReduceLROnPlateau
    lr_factor:   float = 0.5
    lr_patience: int   = 2
    lr_min:      float = 1e-7

    # Focal loss
    focal_gamma:      float = 2.0
    pos_weight:       float = 9.0
    pos_weight_max:   float = 7.0

    phase1_threshold: float = 0.50
    phase2_threshold: float = 0.55

    # Inference
    max_chunk_sents: int   = 15
    threshold:       float = 0.55

    checkpoint_dir: str = "checkpoints/"


def load_stats(stats_path: str, config: "SmartChunkerConfig") -> "SmartChunkerConfig":
    try:
        with open(stats_path) as f:
            stats = json.load(f)
        ratio = stats["train"]["boundary_ratio"]

        # pos_weight
        raw_pw = (1.0 - ratio) / ratio
        config.pos_weight      = round(min(raw_pw, config.pos_weight_max), 2)
        config.max_chunk_sents = int((1.0 / ratio) * 1.5)

        print(f"[Config] boundary_ratio={ratio:.2%} → "
              f"raw_pos_weight={raw_pw:.1f} → "
              f"capped_pos_weight={config.pos_weight} | "
              f"max_chunk_sents={config.max_chunk_sents}")
    except Exception as e:
        print(f"[Config] stats.json okunamadı ({e}), varsayılanlar kullanılıyor.")
    return config


#  FOCAL LOSS

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: float = 6.0):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
        mask:    torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=torch.tensor(self.pos_weight, device=logits.device),
            reduction="none",
        )
        probs   = torch.sigmoid(logits)
        p_t     = targets * probs + (1 - targets) * (1 - probs)
        focal_w = (1.0 - p_t) ** self.gamma
        return (focal_w * bce * mask).sum() / mask.sum().clamp(min=1)


#  CROSS-SENTENCE ATTENTION

class SentenceTransformerLayer(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1   = nn.LayerNorm(d_model)
        self.norm2   = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x:                    torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, key_padding_mask=src_key_padding_mask)
        x = self.dropout(x) + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout(x) + residual
        return x


class CrossSentenceAttention(nn.Module):

    def __init__(self, config: SmartChunkerConfig):
        super().__init__()
        self.pos_embedding = nn.Embedding(config.max_sents, config.hidden_size)
        self.layers = nn.ModuleList([
            SentenceTransformerLayer(config.hidden_size, config.n_heads, config.dropout)
            for _ in range(config.n_layers)
        ])

    def forward(
        self,
        x:           torch.Tensor,
        n_sentences: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        pos = torch.arange(N, device=x.device).unsqueeze(0).expand(B, -1)
        x   = x + self.pos_embedding(pos)

        mask = None
        if n_sentences is not None:
            mask = torch.zeros(B, N, dtype=torch.bool, device=x.device)
            for i, n in enumerate(n_sentences):
                if n < N:
                    mask[i, n:] = True

        for layer in self.layers:
            x = layer(x, mask)
        return x


#  ANA MODEL

class SmartChunker(nn.Module):

    def __init__(self, config: SmartChunkerConfig):
        super().__init__()
        self.config = config

        self.encoder         = AutoModel.from_pretrained(config.encoder_name)
        self.layer_norm      = nn.LayerNorm(config.hidden_size)
        self.encoder_dropout = nn.Dropout(config.dropout)
        self.context_encoder = CrossSentenceAttention(config)

        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, 1),
        )

        self.loss_fn = FocalLoss(
            gamma=config.focal_gamma,
            pos_weight=config.pos_weight,
        )
 
    def freeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("[Model] Encoder donduruldu.")

    def unfreeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = True
        print("[Model] Encoder çözüldü.")

    def mean_pool(self, token_emb: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        mask   = attn_mask.unsqueeze(-1).float()
        summed = (token_emb * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def encode_sentences(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, L = input_ids.shape
        out    = self.encoder(
            input_ids=input_ids.view(B * N, L),
            attention_mask=attention_mask.view(B * N, L),
        )
        pooled = self.mean_pool(out.last_hidden_state, attention_mask.view(B * N, L))
        pooled = self.encoder_dropout(self.layer_norm(pooled))
        return pooled.view(B, N, -1)

    @staticmethod
    def add_prefix(sentences: List[str], prefix: str = "passage: ") -> List[str]:
        return [prefix + s for s in sentences]

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        labels:         Optional[torch.Tensor] = None,
        n_sentences:    Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        sentence_vecs = self.encode_sentences(input_ids, attention_mask)
        context_vecs  = self.context_encoder(sentence_vecs, n_sentences)

        left   = context_vecs[:, :-1, :]
        right  = context_vecs[:, 1:,  :]
        pairs  = torch.cat([left, right], dim=-1)
        logits = self.classifier(pairs).squeeze(-1)
        probs  = torch.sigmoid(logits)

        output: Dict[str, torch.Tensor] = {"logits": logits, "probs": probs}

        if labels is not None:
            B, n_pairs = logits.shape
            if n_sentences is not None:
                pair_mask = torch.zeros(B, n_pairs, device=logits.device)
                for i, n in enumerate(n_sentences):
                    valid = min(int(n) - 1, n_pairs)
                    if valid > 0:
                        pair_mask[i, :valid] = 1.0
            else:
                pair_mask = torch.ones(B, n_pairs, device=logits.device)

            output["loss"] = self.loss_fn(logits, labels.float(), pair_mask)

        return output

    # Inference 

    @torch.no_grad()
    def predict(
        self,
        sentences:       List[str],
        tokenizer,
        threshold:       Optional[float] = None,
        max_chunk_sents: Optional[int]   = None,
    ) -> Tuple[List[int], List[float]]:
        self.eval()
        threshold       = threshold       or self.config.threshold
        max_chunk_sents = max_chunk_sents or self.config.max_chunk_sents

        if len(sentences) <= self.config.max_sents:
            return self._predict_window(sentences, tokenizer, threshold, max_chunk_sents)
        return self._predict_long(sentences, tokenizer, threshold, max_chunk_sents)

    def _tokenize(self, sentences: List[str], tokenizer) -> Tuple[torch.Tensor, torch.Tensor]:
        sentences = self.add_prefix(sentences)
        enc = tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=self.config.max_seq_len,
            return_tensors="pt",
        )
        device = next(self.parameters()).device
        return (enc["input_ids"].unsqueeze(0).to(device),
                enc["attention_mask"].unsqueeze(0).to(device))

    def _predict_window(self, sentences, tokenizer, threshold, max_chunk_sents):
        ids, mask = self._tokenize(sentences, tokenizer)
        probs     = self.forward(ids, mask)["probs"].squeeze(0).cpu().tolist()
        return self._apply_threshold(probs, threshold, max_chunk_sents, len(sentences))

    def _predict_long(self, sentences, tokenizer, threshold, max_chunk_sents):
        win        = self.config.max_sents
        stride     = win // 2
        n          = len(sentences)
        acc_probs  = [0.0] * (n - 1)
        acc_counts = [0]   * (n - 1)

        for start in range(0, n, stride):
            end   = min(start + win, n)
            sents = sentences[start:end]
            if len(sents) < 2:
                break
            ids, mask    = self._tokenize(sents, tokenizer)
            window_probs = self.forward(ids, mask)["probs"].squeeze(0).cpu().tolist()
            for local_i, p in enumerate(window_probs):
                g = start + local_i
                if g < len(acc_probs):
                    acc_probs[g]  += p
                    acc_counts[g] += 1

        final_probs = [
            acc_probs[i] / acc_counts[i] if acc_counts[i] > 0 else 0.0
            for i in range(len(acc_probs))
        ]
        return self._apply_threshold(final_probs, threshold, max_chunk_sents, n)

    @staticmethod
    def _apply_threshold(probs, threshold, max_chunk_sents, n_sentences):
        raw   = [i for i, p in enumerate(probs) if p >= threshold]
        final = []
        prev  = -1
        for idx in raw:
            if idx - prev > max_chunk_sents:
                final.append((prev + idx) // 2)
            final.append(idx)
            prev = idx
        last = final[-1] if final else -1
        if (n_sentences - 1) - last > max_chunk_sents:
            final.append((last + n_sentences - 1) // 2)
        return final, probs


#  DATASET

class ChunkingDataset(Dataset):

    def __init__(self, jsonl_path: str, tokenizer, config: SmartChunkerConfig):
        self.tokenizer = tokenizer
        self.config    = config
        self.samples: List[Dict] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample      = self.samples[idx]
        sentences   = sample["sentences"][:self.config.max_sents]
        pair_labels = sample["pair_labels"][:self.config.max_sents - 1]
        n           = len(sentences)
        n_pairs     = n - 1
        pad_sents   = self.config.max_sents - n
        pad_pairs   = (self.config.max_sents - 1) - n_pairs

        prefixed = SmartChunker.add_prefix(sentences)
        enc = self.tokenizer(
            prefixed,
            padding="max_length",
            truncation=True,
            max_length=self.config.max_seq_len,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        if pad_sents > 0:
            z = torch.zeros(pad_sents, self.config.max_seq_len, dtype=torch.long)
            input_ids      = torch.cat([input_ids,      z], dim=0)
            attention_mask = torch.cat([attention_mask, z], dim=0)

        labels = torch.tensor(
            pair_labels + [0] * pad_pairs,
            dtype=torch.float,
        )

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
            "n_sentences":    n,
        }


#  TRAINER

class Trainer:

    def __init__(
        self,
        model:          SmartChunker,
        config:         SmartChunkerConfig,
        train_loader:   DataLoader,
        val_loader:     DataLoader,
        device:         str,
        freeze_encoder: bool = False,
        phase:          int  = 1,
    ):
        self.model        = model.to(device)
        self.config       = config
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device       = device
        self.phase        = phase
        self.best_val_f1  = 0.0
        self.patience_ctr = 0

        self.use_amp = (device == "cuda")
        self.scaler  = GradScaler(enabled=self.use_amp)

        if freeze_encoder:
            model.freeze_encoder()

        if freeze_encoder:
            trainable = [p for p in model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(
                trainable,
                lr=config.phase1_head_lr,
                weight_decay=config.weight_decay,
            )
        else:
            encoder_params = list(model.encoder.parameters())
            head_params    = (
                list(model.context_encoder.parameters()) +
                list(model.classifier.parameters())      +
                list(model.layer_norm.parameters())
            )
            self.optimizer = torch.optim.AdamW([
                {"params": encoder_params, "lr": config.phase2_encoder_lr},
                {"params": head_params,    "lr": config.phase2_head_lr},
            ], weight_decay=config.weight_decay)

        self.max_epochs = config.phase1_max_epochs if phase == 1 else config.phase2_max_epochs
        self.patience   = config.phase1_patience   if phase == 1 else config.phase2_patience

        # Evaluation threshold
        self.eval_threshold = (
            config.phase1_threshold if phase == 1 else config.phase2_threshold
        )

        # ReduceLROnPlateau
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=config.lr_factor,
            patience=config.lr_patience,
            min_lr=config.lr_min,
        )

        os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Metrikler

    @staticmethod
    def _metrics(probs: List[float], labels: List[int], threshold: float) -> Dict:
        preds     = [1 if p >= threshold else 0 for p in probs]
        tp        = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
        fp        = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
        fn        = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        return {"precision": precision, "recall": recall, "f1": f1}

    @staticmethod
    def _find_best_threshold(probs: List[float], labels: List[int]) -> float:
        best_f1, best_t = 0.0, 0.5
        for t_int in range(10, 91, 5):
            t  = t_int / 100.0
            f1 = Trainer._metrics(probs, labels, t)["f1"]
            if f1 > best_f1:
                best_f1, best_t = f1, t
        return best_t

    # Evaluate

    @torch.no_grad()
    def evaluate(self, find_threshold: bool = False) -> Dict:

        self.model.eval()
        total_loss  = 0.0
        all_probs:  List[float] = []
        all_labels: List[int]   = []

        for batch in self.val_loader:
            ids     = batch["input_ids"].to(self.device)
            mask    = batch["attention_mask"].to(self.device)
            labels  = batch["labels"].to(self.device)
            n_sents = batch["n_sentences"]

            with autocast(self.device, enabled=self.use_amp):
                out = self.model(ids, mask, labels, n_sents)

            total_loss += out["loss"].item()

            for i, n in enumerate(n_sents):
                n_valid = int(n) - 1
                all_probs.extend(out["probs"][i, :n_valid].cpu().tolist())
                all_labels.extend(labels[i, :n_valid].long().cpu().tolist())

        if find_threshold:
            best_t = self._find_best_threshold(all_probs, all_labels)
            self.model.config.threshold = best_t
        else:
            best_t = self.eval_threshold

        metrics             = self._metrics(all_probs, all_labels, best_t)
        metrics["loss"]     = total_loss / len(self.val_loader)
        metrics["threshold"] = best_t
        return metrics

    # Eğitim

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            ids     = batch["input_ids"].to(self.device)
            mask    = batch["attention_mask"].to(self.device)
            labels  = batch["labels"].to(self.device)
            n_sents = batch["n_sentences"]

            with autocast(self.device, enabled=self.use_amp):
                loss = self.model(ids, mask, labels, n_sents)["loss"]
                loss = loss / self.config.accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.config.accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.config.accum_steps

        return total_loss / len(self.train_loader)

    # Ana döngü

    def train(self, initial_best_f1: float = 0.0) -> float:
        phase_name        = f"Faz {self.phase}"
        self.best_val_f1  = initial_best_f1
        self.patience_ctr = 0

        print(f"\n{'═'*60}")
        print(f"  {phase_name} başlıyor | Device: {self.device} | AMP: {self.use_amp}")
        print(f"  Train: {len(self.train_loader.dataset)} | "
              f"Val: {len(self.val_loader.dataset)}")
        print(f"{'═'*60}\n")

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_epoch()
            val        = self.evaluate(find_threshold=False)

            self.scheduler.step(val["f1"])
            current_lr = self.optimizer.param_groups[-1]["lr"]

            print(
                f"[{phase_name}] Epoch {epoch:02d}/{self.max_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val['loss']:.4f} | "
                f"F1: {val['f1']:.4f} | "
                f"P: {val['precision']:.4f} | "
                f"R: {val['recall']:.4f} | "
                f"LR: {current_lr:.2e}"
            )

            if val["f1"] > self.best_val_f1:
                self.best_val_f1  = val["f1"]
                self.patience_ctr = 0
                torch.save({
                    "epoch":            epoch,
                    "phase":            self.phase,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state":  self.optimizer.state_dict(),
                    "metrics":          val,
                    "config":           self.config,
                }, os.path.join(self.config.checkpoint_dir, "best_model.pt"))
                print(f"Kaydedildi (F1: {val['f1']:.4f})")
            else:
                self.patience_ctr += 1
                print(f"Patience: {self.patience_ctr}/{self.patience}")
                if self.patience_ctr >= self.patience:
                    print(f"\n  Early stopping — {epoch}. epoch'ta duruldu.")
                    break

        print(f"\n  [{phase_name}] Final threshold aranıyor...")
        final = self.evaluate(find_threshold=True)
        print(f"  [{phase_name}] Threshold: {final['threshold']:.2f} | "
              f"F1: {final['f1']:.4f} | "
              f"P: {final['precision']:.4f} | "
              f"R: {final['recall']:.4f}")

        print(f"\n  {phase_name} tamamlandı. En iyi Val F1: {self.best_val_f1:.4f}")
        return self.best_val_f1


# EĞİTİM

def run_two_phase_training(
    config:       SmartChunkerConfig,
    train_loader_p1: DataLoader,
    train_loader_p2: DataLoader,
    val_loader:   DataLoader,
    device:       str,
):

    # FAZ 1
    print("\n[Faz 1] Model sıfırdan başlatılıyor (encoder KAPALI)...")
    model   = SmartChunker(config).to(device)
    trainer = Trainer(
        model, config, train_loader_p1, val_loader, device,
        freeze_encoder=True,
        phase=1,
    )
    phase1_best_f1 = trainer.train()

    # FAZ 2
    print("\n[Faz 2] Faz 1 checkpoint'i yükleniyor (encoder AÇILIYOR)...")
    ckpt = torch.load(
        os.path.join(config.checkpoint_dir, "best_model.pt"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.unfreeze_encoder()

    trainer2 = Trainer(
        model, config, train_loader_p2, val_loader, device,
        freeze_encoder=False,
        phase=2,
    )
    phase2_best_f1 = trainer2.train(initial_best_f1=0.0)

    print(f"\n{'═'*60}")
    print(f"  Eğitim tamamlandı.")
    print(f"  Faz 1 en iyi F1 : {phase1_best_f1:.4f}")
    print(f"  Faz 2 en iyi F1 : {phase2_best_f1:.4f}")
    print(f"  Final checkpoint: {config.checkpoint_dir}best_model.pt")
    print(f"{'═'*60}")


#  MAIN

if __name__ == "__main__":
    config = SmartChunkerConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = load_stats("data/stats.json", config)

    tokenizer = AutoTokenizer.from_pretrained(config.encoder_name)

    train_ds = ChunkingDataset("data/train.jsonl", tokenizer, config)
    val_ds   = ChunkingDataset("data/val.jsonl",   tokenizer, config)

    train_loader_p1 = DataLoader(
    train_ds, batch_size=config.phase1_batch_size,
    shuffle=True, num_workers=4, pin_memory=True,
    )
    train_loader_p2 = DataLoader(
    train_ds, batch_size=config.phase2_batch_size,
    shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.phase2_batch_size,
        shuffle=False, num_workers=4, pin_memory=True,
    )

    run_two_phase_training(config, train_loader_p1, train_loader_p2, val_loader, device)
