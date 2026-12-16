"""
時間方向は RetNet、チャネル方向は iTransformer で処理し、
空間ブロックの出力からチャネル重要度を計算して時間側にフィードバックする。
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

#iTransformer
class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        #c_in は系列長 L（チャネル数ではない）
        self.proj = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        x = x.permute(0, 2, 1)  #(B, N, L)
        x = self.proj(x)
        return self.dropout(x)


class FullAttention(nn.Module):
    def __init__(self, mask_flag: bool = False, factor: int = 5,
                 attention_dropout: float = 0.1, output_attention: bool = False):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        d_k = queries.size(-1)
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / (d_k ** 0.5)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(attn, values), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        self.n_heads = n_heads
        self.d_keys = d_keys or (d_model // n_heads)
        self.d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)
        self.value_projection = nn.Linear(d_model, d_model, bias=False)
        self.out_projection = nn.Linear(d_model, d_model, bias=False)

    def forward(self, queries, keys=None, values=None, attn_mask=None):
        if keys is None:
            keys = queries
        if values is None:
            values = queries

        B, L, _ = queries.size()
        q = self.query_projection(queries).view(B, L, self.n_heads, self.d_keys).transpose(1, 2)
        k = self.key_projection(keys).view(B, L, self.n_heads, self.d_keys).transpose(1, 2)
        v = self.value_projection(values).view(B, L, self.n_heads, self.d_values).transpose(1, 2)

        out, attn_weights = self.inner_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_projection(out), attn_weights


class EncoderLayer(nn.Module):
    def __init__(self, attention_layer, d_model, d_ff, dropout=0.1, activation='gelu'):
        super().__init__()
        self.attention = attention_layer
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == 'gelu' else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        normalized_x = self.norm1(x)
        y, attn_weights = self.attention(
            queries=normalized_x, keys=normalized_x, values=normalized_x, attn_mask=attn_mask
        )
        x = x + self.dropout(y)
        y = self.ffn(self.norm2(x))
        return x + self.dropout(y), attn_weights


class Encoder(nn.Module):
    def __init__(self, layers: List[nn.Module], norm_layer: Optional[nn.Module] = None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attn_outputs = None
        for layer in self.layers:
            x, attn_outputs = layer(x, attn_mask=attn_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x, attn_outputs


#RetNet
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x


def _validate_bidirectional(d_model: int, heads: int, d_ff: Optional[int] = None, ctx: str = "") -> None:
    #前後方向に半分ずつ割り当てるため偶数制約が必要
    if heads < 2 or heads % 2 != 0:
        raise ValueError(f"{ctx} requires retnet_heads to be even and >=2 (got {heads}).")
    if d_model % 2 != 0:
        raise ValueError(f"{ctx} requires d_model to be even for splitting (got {d_model}).")
    if d_ff is not None and d_ff % 2 != 0:
        raise ValueError(f"{ctx} uses d_ff split; provide even d_ff (got {d_ff}).")


class MultiScaleRetention(nn.Module):
    """
    multi-scale retention。mode='parallel'|'recurrent'|'chunk' を切り替え可能
    （学習は parallel、長系列推論は recurrent/chunk を想定）。
    window_size を指定すると因果スライディング窓でメモリを抑える。
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            #RoPE の回転ペア (2i, 2i+1) を作るため偶数が必要
            raise ValueError(f"head_dim must be even for RoPE (got {self.head_dim}). "
                              f"Adjust embed_dim={embed_dim} or num_heads={num_heads}.")
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        #ヘッドごとに固定した減衰率（RetNet論文のスケジュールに準拠）
        self.register_buffer('gamma', 1 - 2 ** (-5 - torch.arange(num_heads, dtype=torch.float)))
        self.group_norm = nn.GroupNorm(num_groups=num_heads, num_channels=embed_dim, eps=1e-6)
        self.gate_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        B, L, D = x.size()
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        pos = torch.arange(L, device=x.device).float()
        angle = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, device=x.device) / self.head_dim))
        sin = torch.sin(pos[:, None] * angle[None, :])[None, None, :, :]
        cos = torch.cos(pos[:, None] * angle[None, :])[None, None, :, :]

        def apply_rope(t: Tensor) -> Tensor:
            t1 = t[..., ::2]
            t2 = t[..., 1::2]
            out = torch.zeros_like(t)
            out[..., ::2] = t1 * cos - t2 * sin
            out[..., 1::2] = t2 * cos + t1 * sin
            return out

        qr = apply_rope(q)
        kr = apply_rope(k)

        if mode == 'recurrent':
            out = self._forward_recurrent(qr, kr, v, B, L)
        elif mode == 'chunk' and L > self.chunk_size:
            out = self._forward_chunk(qr, kr, v, B, L)
        elif self.window_size is None or self.window_size >= L:
            idx = torch.arange(L, device=x.device)
            n_idx, m_idx = idx[None, :], idx[:, None]
            decay_mask = (n_idx >= m_idx).float()
            diff = (n_idx - m_idx).clamp(min=0).unsqueeze(0).unsqueeze(0)
            gamma = self.gamma.view(1, self.num_heads, 1, 1)
            decay = torch.pow(gamma, diff) * decay_mask
            scores = torch.matmul(qr, kr.transpose(-1, -2)) * decay / (self.head_dim ** 0.5)
            attn = self.dropout(F.softmax(scores, dim=-1))
            out = torch.matmul(attn, v)
        else:
            win = self.window_size
            out_chunks = []
            gamma = self.gamma.view(1, self.num_heads, 1, 1)
            for start in range(0, L, win):
                end = min(L, start + win)
                q_chunk = qr[:, :, start:end, :]
                key_start = max(0, end - win)
                k_slice = kr[:, :, key_start:end, :]
                v_slice = v[:, :, key_start:end, :]
                pos_q = torch.arange(start, end, device=x.device)
                pos_k = torch.arange(key_start, end, device=x.device)
                diff = (pos_q[:, None] - pos_k[None, :]).clamp(min=0)
                decay = torch.pow(gamma, diff.unsqueeze(0))
                causal_mask = (pos_q[:, None] >= pos_k[None, :]).float()
                decay = decay * causal_mask.unsqueeze(0).unsqueeze(0)
                scores = torch.matmul(q_chunk, k_slice.transpose(-1, -2)) * decay / (self.head_dim ** 0.5)
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
                attn = self.dropout(F.softmax(scores, dim=-1))
                out_chunks.append(torch.matmul(attn, v_slice))
            out = torch.cat(out_chunks, dim=2)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.group_norm(out.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(self.gate_proj(x))
        return self.out_proj(out * gate)

    def _forward_recurrent(self, qr: Tensor, kr: Tensor, v: Tensor, B: int, L: int) -> Tensor:
        gamma = self.gamma.view(1, self.num_heads, 1, 1)
        outputs = []
        state = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim, device=qr.device, dtype=qr.dtype)
        for t in range(L):
            state = gamma * state + torch.einsum('bhd,bhe->bhde', kr[:, :, t], v[:, :, t])
            outputs.append(torch.einsum('bhd,bhde->bhe', qr[:, :, t], state))
        out = torch.stack(outputs, dim=2)
        return out / (self.head_dim ** 0.5)

    def _forward_chunk(self, qr: Tensor, kr: Tensor, v: Tensor, B: int, L: int) -> Tensor:
        C = self.chunk_size
        gamma = self.gamma.view(1, self.num_heads, 1, 1)
        outputs = []
        state = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim, device=qr.device, dtype=qr.dtype)

        for chunk_start in range(0, L, C):
            chunk_end = min(chunk_start + C, L)
            chunk_len = chunk_end - chunk_start
            q_chunk = qr[:, :, chunk_start:chunk_end, :]
            k_chunk = kr[:, :, chunk_start:chunk_end, :]
            v_chunk = v[:, :, chunk_start:chunk_end, :]

            indices = torch.arange(chunk_len, device=qr.device)
            causal_diff = indices[:, None] - indices[None, :]
            causal_mask = (causal_diff >= 0).float()
            decay_intra = torch.pow(gamma, causal_diff.clamp(min=0).unsqueeze(0).unsqueeze(0)) * causal_mask.unsqueeze(0).unsqueeze(0)

            scores_intra = torch.matmul(q_chunk, k_chunk.transpose(-1, -2)) * decay_intra / (self.head_dim ** 0.5)
            scores_intra = scores_intra.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
            attn_intra = self.dropout(F.softmax(scores_intra, dim=-1))
            out_intra = torch.matmul(attn_intra, v_chunk)

            if chunk_start > 0:
                #前チャンクの状態からの寄与を減衰込みで加算
                out_cross = torch.zeros_like(q_chunk)
                for t in range(chunk_len):
                    decay_steps = chunk_len - t
                    decay_factor = torch.pow(gamma.squeeze(), torch.tensor(decay_steps, device=gamma.device))
                    out_cross[:, :, t, :] = torch.einsum(
                        'bhd,bhde->bhe', q_chunk[:, :, t, :], state
                    ) * decay_factor.view(1, self.num_heads, 1)
                out_chunk = out_intra + out_cross
            else:
                out_chunk = out_intra

            outputs.append(out_chunk)
            for t in range(chunk_len):
                state = gamma * state + torch.einsum('bhd,bhe->bhde', k_chunk[:, :, t], v_chunk[:, :, t])

        return torch.cat(outputs, dim=2)


class BidirectionalMultiScaleRetention(nn.Module):
    """前向き・後向き retention を並列計算しゲートで統合する。"""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        _validate_bidirectional(embed_dim, num_heads, ctx="BidirectionalMultiScaleRetention")

        self.embed_dim = embed_dim
        self.forward_dim = embed_dim // 2
        self.backward_dim = embed_dim // 2

        self.forward_retention = MultiScaleRetention(
            self.forward_dim, num_heads // 2, dropout, window_size=window_size, chunk_size=chunk_size
        )
        self.backward_retention = MultiScaleRetention(
            self.backward_dim, num_heads // 2, dropout, window_size=window_size, chunk_size=chunk_size
        )

        self.forward_proj = nn.Linear(embed_dim, self.forward_dim, bias=False)
        self.backward_proj = nn.Linear(embed_dim, self.backward_dim, bias=False)
        self.combine_proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Sigmoid())
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        forward_input = self.forward_proj(x)
        backward_input = self.backward_proj(x)

        forward_out = self.forward_retention(forward_input, mode=mode)

        backward_out = self.backward_retention(torch.flip(backward_input, dims=[1]), mode=mode)
        backward_out = torch.flip(backward_out, dims=[1])

        combined = torch.cat([forward_out, backward_out], dim=-1)
        gate_weights = self.gate(combined)
        output = gate_weights * combined + (1 - gate_weights) * x
        output = self.dropout(self.norm(output))
        return self.combine_proj(output)


class BidirectionalRetentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.retention = BidirectionalMultiScaleRetention(
            d_model, num_heads, dropout, window_size=window_size, chunk_size=chunk_size
        )
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        residual = x
        x = self.retention(self.norm(x), mode=mode)
        return residual + self.dropout(x)


class RetentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.retention = MultiScaleRetention(
            d_model, num_heads, dropout, window_size=window_size, chunk_size=chunk_size
        )
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        residual = x
        x = self.retention(self.norm(x), mode=mode)
        return residual + self.dropout(x)


class TimeRetNet(nn.Module):
    def __init__(self, d_model: int, heads: int, layers: int, d_ff: int, drop_prob: float,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.d_model = d_model
        self.layers_count = layers
        self.post_drop = nn.Dropout(drop_prob)

        self.layers = nn.ModuleList([
            RetentionLayer(d_model, heads, drop_prob, window_size=window_size, chunk_size=chunk_size)
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(drop_prob), nn.Linear(d_ff, d_model)
            ) for _ in range(layers)
        ])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(layers)])

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        for ret, ffn, norm in zip(self.layers, self.ffns, self.norms):
            x = ret(x, mode=mode)
            x = x + ffn(norm(x))
        return self.post_drop(x)


class BidirectionalTimeRetNet(nn.Module):
    def __init__(self, d_model: int, heads: int, layers: int, d_ff: int, drop_prob: float,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        _validate_bidirectional(d_model, heads, d_ff, ctx="BidirectionalTimeRetNet")
        self.d_model = d_model
        self.layers_count = layers
        self.post_drop = nn.Dropout(drop_prob)

        self.layers = nn.ModuleList([
            BidirectionalRetentionLayer(d_model, heads, drop_prob, window_size=window_size, chunk_size=chunk_size)
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(drop_prob), nn.Linear(d_ff, d_model)
            ) for _ in range(layers)
        ])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(layers)])

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        for ret, ffn, norm in zip(self.layers, self.ffns, self.norms):
            x = ret(x, mode=mode)
            x = x + ffn(norm(x))
        return self.post_drop(x)


#=============================================================================
#Model
#=============================================================================

class FeedbackGate(nn.Module):
    """iTransformer 側のチャネル重要度を温度付きシグモイドで安定化して返す。

    ゼロ初期化により学習初期はほぼ恒等写像として振る舞う。
    """

    def __init__(self, channels: int, tau: float = 1.0, p_drop: float = 0.2):
        super().__init__()
        self.register_buffer("tau", torch.tensor(float(tau)))
        self.drop = nn.Dropout(p_drop)
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @torch.no_grad()
    def set_tau(self, tau: float):
        self.tau.fill_(float(tau))

    def forward(self, ch_scores: torch.Tensor) -> torch.Tensor:
        if ch_scores.dim() == 3:
            ch_scores = ch_scores.mean(dim=1)
        s = self.proj(ch_scores)
        gate = torch.sigmoid(s / (self.tau + 1e-6))
        return self.drop(gate)


class ChannelDropout(nn.Module):
    """チャネル単位でまとめてドロップする（ノイズチャネル耐性狙い）。"""

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if x.dim() == 4:  #(B, 1, C, T)
            B, _, C, T = x.shape
            mask = (torch.rand(B, C, 1, device=x.device) > self.p).float().unsqueeze(1)
            return x * mask
        elif x.dim() == 3:  #(B, C, T)
            B, C, T = x.shape
            mask = (torch.rand(B, C, 1, device=x.device) > self.p).float()
            return x * mask
        return x


class ResidualPatchEmbedding(nn.Module):
    """時間方向の畳み込み + プーリングで系列を短くし、残差ブロックで精緻化する。

    出力は (B, L, C)（L: パッチ数、C: n_filters_time）。
    """

    def __init__(self,
                 n_chans: int,
                 n_filters_time: int = 40,
                 filter_time_length: int = 25,
                 pool_time_length: int = 75,
                 pool_time_stride: int = 15,
                 n_residual_blocks: int = 2,
                 drop_prob: float = 0.2,
                 bn_momentum: float = 0.1,
                 bn_eps: float = 1e-4) -> None:
        super().__init__()
        self.initial_embedding = nn.Sequential(
            nn.Conv2d(1, n_filters_time, (n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(n_filters_time, momentum=bn_momentum, eps=bn_eps),
            nn.GELU(),
            nn.AvgPool2d((1, pool_time_length), stride=(1, pool_time_stride)),
            nn.Dropout(drop_prob),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(n_filters_time, n_filters_time, (1, filter_time_length),
                          padding=(0, filter_time_length // 2)),
                nn.BatchNorm2d(n_filters_time, momentum=bn_momentum, eps=bn_eps),
                nn.GELU(),
                nn.Conv2d(n_filters_time, n_filters_time, (1, filter_time_length),
                          padding=(0, filter_time_length // 2)),
                nn.BatchNorm2d(n_filters_time, momentum=bn_momentum, eps=bn_eps),
            )
            for _ in range(n_residual_blocks)
        ])
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        out = self.initial_embedding(x)  #(B, F, 1, T')
        for block in self.blocks:
            out = F.gelu(block(out) + out)
        out = self.drop(out)
        B, C_feat, _, T_prime = out.shape
        return out.squeeze(2).permute(0, 2, 1)  #(B, T', C_feat)


class RANetBlock(nn.Module):
    """時間 RetNet と空間 iTransformer を1回ずつ通し、フィードバックで繋ぐブロック。"""

    def __init__(self, seq_len: int, n_feature_channels: int, d_model: int,
                 retnet_heads: int = 8,
                 itransformer_heads: int = 8,
                 n_retnet_layers: int = 1,
                 n_itransformer_layers: int = 2,
                 d_ff: Optional[int] = None,
                 drop_prob: float = 0.2,
                 gate_tau: float = 1.5,
                 gate_drop: float = 0.2,
                 detach_gate: bool = False,
                 retention_window: Optional[int] = None,
                 activation: str = 'gelu',
                 use_bidirectional: bool = True,
                 chunk_size: int = 16,
                 feedback_alpha: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.use_bidirectional = use_bidirectional
        self.n_feature_channels = n_feature_channels

        if d_ff is None:
            d_ff = 4 * d_model

        if use_bidirectional:
            self.time_net = BidirectionalTimeRetNet(
                d_model, retnet_heads, n_retnet_layers, d_ff, drop_prob,
                window_size=retention_window, chunk_size=chunk_size
            )
        else:
            self.time_net = TimeRetNet(
                d_model, retnet_heads, n_retnet_layers, d_ff, drop_prob,
                window_size=retention_window, chunk_size=chunk_size
            )

        self.pre_space_proj = nn.Linear(d_model, n_feature_channels, bias=False)
        self.embedding = DataEmbedding_inverted(seq_len, d_model, dropout=drop_prob)

        itr_layers = [
            EncoderLayer(
                AttentionLayer(
                    FullAttention(False, factor=5, attention_dropout=drop_prob * 0.25, output_attention=False),
                    d_model, itransformer_heads
                ),
                d_model, d_ff, dropout=drop_prob * 0.5, activation=activation
            )
            for _ in range(n_itransformer_layers)
        ]
        self.encoder = Encoder(itr_layers, norm_layer=nn.LayerNorm(d_model))

        self.fb_score = nn.Linear(d_model, 1)
        self.post_space_proj = nn.Linear(n_feature_channels, d_model, bias=False)
        self.dropout = nn.Dropout(drop_prob)

        self.feedback_gate = FeedbackGate(n_feature_channels, tau=gate_tau, p_drop=gate_drop)
        self.detach_gate = detach_gate
        self.feedback_alpha = feedback_alpha

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        x = self.time_net(x, mode=mode)  #(B, L, D)

        channels = self.pre_space_proj(x)          #(B, L, N)
        space_in = self.embedding(channels, None)  #(B, N, D)
        space_out, _ = self.encoder(space_in, attn_mask=None)

        score = torch.tanh(self.fb_score(space_out)).squeeze(-1)  #(B, N)
        weights = torch.softmax(score, dim=-1)
        gate = self.feedback_gate(score)
        if self.detach_gate:
            #gate 経路を勾配から切り離し、時間側の学習を安定させたい場合に使う
            gate = gate.detach()
        weights = weights * gate * self.feedback_alpha

        channels = channels * weights.unsqueeze(1)
        back = self.post_space_proj(channels)
        return x + self.dropout(back)


class EEG_RANet(nn.Module):
    """EEG分類向け EEG-RANet。外部ライブラリ非依存。"""

    def __init__(self, n_outputs: int, n_chans: int, n_times: int,
                 n_filters_time: int = 40,
                 filter_time_length: int = 25,
                 pool_time_length: int = 75,
                 pool_time_stride: int = 15,
                 n_residual_blocks: int = 2,
                 d_model: Optional[int] = None,
                 retnet_heads: int = 4,
                 itransformer_heads: int = 8,
                 n_blocks: int = 2,
                 n_retnet_layers: int = 1,
                 n_itransformer_layers: int = 2,
                 d_ff: Optional[int] = None,
                 drop_prob: float = 0.5,
                 activation: str = 'gelu',
                 feedback_alpha: float = 1.0,
                 add_log_softmax: bool = False,
                 chan_drop_p: float = 0.10,
                 pooling: str = "mean",
                 use_bidirectional: bool = True,
                 retention_window: Optional[int] = None,
                 chunk_size: int = 16):
        super().__init__()
        if d_model is None:
            d_model = n_filters_time
        if d_ff is None:
            d_ff = 4 * d_model
        self.n_outputs = n_outputs
        self.use_bidirectional = use_bidirectional

        self.chan_drop = ChannelDropout(p=chan_drop_p)

        self.patch_embedding = ResidualPatchEmbedding(
            n_chans=n_chans,
            n_filters_time=n_filters_time,
            filter_time_length=filter_time_length,
            pool_time_length=pool_time_length,
            pool_time_stride=pool_time_stride,
            n_residual_blocks=n_residual_blocks,
            drop_prob=drop_prob,
        )

        #プーリング後の系列長は解析的に求めにくいので実際に流して確認する
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, n_times)
            seq_out = self.patch_embedding(dummy)
            _, self.seq_len, _ = seq_out.shape

        self.input_projection = nn.Linear(n_filters_time, d_model) if n_filters_time != d_model else None

        self.blocks = nn.ModuleList([
            RANetBlock(seq_len=self.seq_len,
                       n_feature_channels=n_filters_time,
                       d_model=d_model,
                       retnet_heads=retnet_heads,
                       itransformer_heads=itransformer_heads,
                       n_retnet_layers=n_retnet_layers,
                       n_itransformer_layers=n_itransformer_layers,
                       d_ff=d_ff,
                       drop_prob=drop_prob,
                       activation=activation,
                       feedback_alpha=feedback_alpha,
                       use_bidirectional=use_bidirectional,
                       retention_window=retention_window,
                       chunk_size=chunk_size)
            for _ in range(n_blocks)
        ])

        self.dropout = nn.Dropout(drop_prob)
        self.pooling = pooling  #"mean" 推奨、"attn" はオプション
        self.head_norm = nn.LayerNorm(d_model)
        hidden = max(128, d_model // 2)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(drop_prob * 0.5),
            nn.Linear(hidden, n_outputs),
        )

        if self.pooling == "attn":
            self.attn_pool_query = nn.Parameter(torch.randn(1, 1, d_model))
            self.attn_pool = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=max(1, retnet_heads // 2), batch_first=True
            )

        self.add_log_softmax = add_log_softmax

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        """
        x: (B, C, T)
        mode: 'parallel'（学習）/ 'recurrent'（逐次推論）/ 'chunk'（長系列）
        """
        x = x.unsqueeze(1)  #(B, 1, C, T)
        x = self.chan_drop(x)
        x = self.patch_embedding(x)

        if self.input_projection is not None:
            x = self.input_projection(x)

        for block in self.blocks:
            x = block(x, mode=mode)

        if self.pooling == "mean":
            x = x.mean(dim=1)
        elif self.pooling == "attn":
            q = self.attn_pool_query.expand(x.size(0), -1, -1)
            x, _ = self.attn_pool(q, x, x)
            x = x.squeeze(1)
        else:
            x = x.mean(dim=1)

        out = self.classifier(self.head_norm(x))
        if self.add_log_softmax:
            out = F.log_softmax(out, dim=-1)
        return out
