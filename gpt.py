import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.utils.data import Dataset, DataLoader

SEP = "\n<|endoftext|>\n"

class TokenizadorUFCG:
    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")

    def encode(self, texto, allowed_special=None):
        return self.tok.encode(texto).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def ler_documentos(caminho):
    with open(caminho, "r", encoding="utf-8") as file:
        return [doc for doc in file.read().split(SEP) if doc.strip()]


def tokenizar_documentos(docs, tokenizer):
    token_ids = []
    for i in range(0, len(docs), 1000):
        for encoding in tokenizer.tok.encode_batch(docs[i:i + 1000]):
            token_ids.extend(encoding.ids + [tokenizer.eot_id])
    return np.array(token_ids, dtype=np.uint16)


class GPTDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # recebe os ids já tokenizados; cada janela é uma fatia do mesmo tensor
        token_ids = torch.from_numpy(token_ids.astype(np.int64))

        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(token_ids[i:i + max_length])
            self.target_ids.append(token_ids[i + 1: i + max_length + 1])

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(token_ids, batch_size, max_length, stride,
                         shuffle=True, drop_last=True, num_workers=2, seed=123):
    dataset = GPTDatasetV1(token_ids, max_length, stride)

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), generator=generator
    )


def precompute_rope_params(head_dim, theta_base=10_000, context_length=4096):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2)[: (head_dim // 2)].float() / head_dim))

    positions = torch.arange(context_length)

    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)

    angles = torch.cat([angles, angles], dim=1)


    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def compute_rope(x, cos, sin):

    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"


    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]


    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)

    # Apply the rotary transformation
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    return x_rotated.to(dtype=x.dtype)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads, qkv_bias=False, flash_attn=True, rope=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.flash_attn = flash_attn
        self.rope = rope

        if rope:
            cos, sin = precompute_rope_params(head_dim=self.head_dim)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)


        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        if self.rope:
            keys = compute_rope(keys, self.cos, self.sin)
            queries = compute_rope(queries, self.cos, self.sin)

        if self.flash_attn:
            use_dropout = self.dropout.p if self.training else 0.0
            context_vec = nn.functional.scaled_dot_product_attention(
                queries, keys, values, dropout_p=use_dropout, is_causal=True)
        else:
            attn_scores = queries @ keys.transpose(2, 3)
            mask = torch.triu(torch.ones(num_tokens, num_tokens, device=x.device, dtype=torch.bool), diagonal=1)
            attn_scores.masked_fill_(mask, -torch.inf)
            attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
            attn_weights = self.dropout(attn_weights)
            context_vec = attn_weights @ values

        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], cfg["hidden_dim"]),
            nn.GELU(approximate="tanh"),
            nn.Linear(cfg["hidden_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class MoEFeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg["num_experts"]
        self.num_experts_per_tok = cfg["num_experts_per_tok"]

        # Noisy top-k gating (Shazeer et al., 2017): as duas matrizes do roteador começam zeradas
        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False)
        self.noise = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.noise.weight)
        self.experts = nn.ModuleList([FeedForward(cfg) for _ in range(cfg["num_experts"])])
        self.register_buffer("expert_counts", torch.zeros(cfg["num_experts"]), persistent=False)

    @torch.compiler.disable
    def forward(self, x):
        batch, seq_len, emb_dim = x.shape
        scores = self.gate(x)  # (b, seq_len, num_experts)
        noisy_scores = scores
        if self.training:  # ruído gaussiano só no treino, com escala aprendida por token e especialista
            noisy_scores = scores + torch.randn_like(scores) * nn.functional.softplus(self.noise(x))
        topk_scores, topk_indices = torch.topk(noisy_scores, self.num_experts_per_tok, dim=-1)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        x_flat = x.reshape(batch * seq_len, emb_dim)
        out_flat = torch.zeros_like(x_flat)
        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        for expert_id, expert in enumerate(self.experts):
            token_idx, slot = torch.where(topk_indices_flat == expert_id)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(x_flat[token_idx]) * topk_probs_flat[token_idx, slot].unsqueeze(-1)
            out_flat.index_add_(0, token_idx, expert_out.to(out_flat.dtype))

        probs = torch.softmax(scores.float(), dim=-1).reshape(-1, self.num_experts)
        counts = torch.bincount(topk_indices_flat.flatten(), minlength=self.num_experts).float()
        self.aux_loss = self.num_experts * torch.sum(counts / counts.sum() * probs.mean(dim=0))

        if self.training:
            self.expert_counts += counts
        self.topk_indices = topk_indices_flat

        return out_flat.reshape(batch, seq_len, emb_dim)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
            flash_attn=cfg["flash_attn"],
            rope=cfg["rope"])
        self.ff = MoEFeedForward(cfg) if cfg["num_experts"] > 0 else FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):

        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut


        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.rope = cfg["rope"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        if not self.rope:
            self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        x = self.tok_emb(in_idx)
        if not self.rope:
            x = x + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

    def moe_layers(self):
        return [block.ff for block in self.trf_blocks if isinstance(block.ff, MoEFeedForward)]

    def moe_aux_loss(self):
        losses = [layer.aux_loss for layer in self.moe_layers()]
        if not losses:
            return torch.zeros((), device=self.tok_emb.weight.device)
        return torch.stack(losses).mean()


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    active = total
    for layer in model.moe_layers():
        expert = sum(p.numel() for p in layer.experts[0].parameters())
        active -= (layer.num_experts - layer.num_experts_per_tok) * expert
    return total, active
