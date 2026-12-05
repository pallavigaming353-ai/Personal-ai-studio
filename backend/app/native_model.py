"""ASTRA Native: a small decoder-only transformer trained from local text.

This is an experimental from-scratch model architecture, not a pretrained
assistant. It is intentionally byte-tokenized and CPU-compatible. Quality is
limited until the user supplies a legally usable, high-quality training corpus.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # optional dependency
    torch = None
    nn = None


PAD_ID, BOS_ID, EOS_ID = 256, 257, 258
VOCAB_SIZE = 259


class NativeModelUnavailable(RuntimeError):
    pass


class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        values = list(text.encode("utf-8"))
        return ([BOS_ID] + values + [EOS_ID]) if add_special_tokens else values

    def decode(self, tokens: list[int]) -> str:
        raw = bytes(token for token in tokens if 0 <= token <= 255)
        return raw.decode("utf-8", errors="replace")


if torch is not None:
    class ASTRAConfig:
        def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 256,
                     n_heads: int = 4, n_layers: int = 4, max_seq_len: int = 512,
                     dropout: float = 0.1):
            if vocab_size < 259:
                raise ValueError("vocab_size must include all byte and special tokens")
            if d_model < 32 or d_model % n_heads:
                raise ValueError("d_model must be >= 32 and divisible by n_heads")
            if n_heads < 1 or n_layers < 1 or max_seq_len < 32:
                raise ValueError("n_heads, n_layers and max_seq_len must be positive (context >= 32)")
            if not 0 <= dropout < 1:
                raise ValueError("dropout must be in [0, 1)")
            self.vocab_size, self.d_model = vocab_size, d_model
            self.n_heads, self.n_layers = n_heads, n_layers
            self.max_seq_len, self.dropout = max_seq_len, dropout

        def to_dict(self) -> dict[str, Any]:
            return dict(vocab_size=self.vocab_size, d_model=self.d_model,
                        n_heads=self.n_heads, n_layers=self.n_layers,
                        max_seq_len=self.max_seq_len, dropout=self.dropout)


    class ASTRAForCausalLM(nn.Module):
        def __init__(self, config: ASTRAConfig):
            super().__init__()
            self.config = config
            self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model, nhead=config.n_heads,
                dim_feedforward=config.d_model * 4, dropout=config.dropout,
                batch_first=True, norm_first=True, activation="gelu",
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=config.n_layers)
            self.final_norm = nn.LayerNorm(config.d_model)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            self.lm_head.weight = self.token_embedding.weight

        def forward(self, input_ids, labels=None):
            _, length = input_ids.shape
            if length > self.config.max_seq_len:
                raise ValueError("Input exceeds configured context length")
            positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
            hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
            causal_mask = torch.triu(
                torch.ones(length, length, device=input_ids.device, dtype=torch.bool),
                diagonal=1,
            )
            hidden = self.blocks(hidden, mask=causal_mask)
            logits = self.lm_head(self.final_norm(hidden))
            loss = None
            if labels is not None:
                loss = nn.functional.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=PAD_ID,
                )
            return {"logits": logits, "loss": loss}

        @torch.inference_mode()
        def generate(self, input_ids, max_new_tokens: int = 128,
                     temperature: float = 0.8, top_k: int = 40,
                     top_p: float = 0.92, repetition_penalty: float = 1.08):
            if max_new_tokens < 1:
                raise ValueError("max_new_tokens must be positive")
            if temperature < 0 or top_k < 0 or not 0 < top_p <= 1:
                raise ValueError("Invalid sampling parameters")
            if repetition_penalty < 1:
                raise ValueError("repetition_penalty must be >= 1")
            self.eval()
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.config.max_seq_len:]
                logits = self(context)["logits"][:, -1, :]
                # Never sample structural tokens as user-facing text.
                logits[:, PAD_ID] = float("-inf")
                logits[:, BOS_ID] = float("-inf")
                if repetition_penalty > 1:
                    for token_id in torch.unique(input_ids):
                        token = int(token_id.item())
                        if token < self.config.vocab_size and token not in (PAD_ID, BOS_ID, EOS_ID):
                            value = logits[:, token]
                            logits[:, token] = torch.where(value > 0, value / repetition_penalty,
                                                           value * repetition_penalty)
                if temperature == 0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / max(temperature, 1e-5)
                    if top_k > 0:
                        cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                        logits = logits.masked_fill(logits < cutoff, float("-inf"))
                    if top_p < 1:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                        remove = cumulative - torch.softmax(sorted_logits, dim=-1) >= top_p
                        sorted_logits[remove] = float("-inf")
                        filtered = torch.full_like(logits, float("-inf"))
                        logits = filtered.scatter(1, sorted_indices, sorted_logits)
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                input_ids = torch.cat((input_ids, next_token), dim=1)
                if torch.all(next_token == EOS_ID):
                    break
            return input_ids
else:
    ASTRAConfig = None
    ASTRAForCausalLM = None


def load_native_model(model_dir: str | Path, device: str = "cpu"):
    if torch is None:
        raise NativeModelUnavailable(
            "ASTRA Native requires the optional PyTorch dependency. Install the local-model extra."
        )
    directory = Path(model_dir)
    config_path, weights_path = directory / "config.json", directory / "model.pt"
    if not config_path.is_file() or not weights_path.is_file():
        raise NativeModelUnavailable(
            "ASTRA Native has no trained checkpoint yet. Train it with the local corpus first."
        )
    config = ASTRAConfig(**json.loads(config_path.read_text(encoding="utf-8")))
    model = ASTRAForCausalLM(config)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def generate_local(prompt: str, model_dir: str | Path, max_new_tokens: int = 256) -> str:
    model = load_native_model(model_dir)
    tokenizer = ByteTokenizer()
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    if input_ids.shape[1] > model.config.max_seq_len:
        input_ids = input_ids[:, -model.config.max_seq_len:]
    output = model.generate(input_ids, max_new_tokens=max_new_tokens)
    generated = output[0, input_ids.shape[1]:].tolist()
    return tokenizer.decode(generated).strip()
