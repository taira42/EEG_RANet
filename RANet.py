"""
EEG-RANet: EEG分類のための Retentive Attention Network

本モジュールは、時間方向の保持機構（RetNet）と空間方向の注意機構
（iTransformer）を交互に適用するハイブリッドモデルを実装します。
各チャネル内の長距離な時間依存を RetNet で捉えつつ、チャネル間相互作用を
マルチヘッド注意で学習します。さらに、空間ブロックの出力から得た
チャネル重要度を時間ブロックへ戻すフィードバック経路を持ちます。

モデルの1サイクルは概ね以下の流れです。

1. 時間方向の畳み込みパッチ埋め込み
    長い時系列を短いパッチ系列へ変換し、局所特徴を抽出します。
    出力形状は (B, L, C) です（L: パッチ数、C: フィルタ数）。

2. 時間ブロック（RetNet）
    系列長 L 方向に multi-scale retention を適用し、異なる減衰率を持つ
    ヘッドで時間依存関係を学習します。

3. 空間ブロック（iTransformer）
    C 個のチャネルをトークンとみなし、自己注意でチャネル間相関を学習します。
    DataEmbedding_inverted により、系列次元をチャネルトークンへ写像します。

4. チャネルゲーティング（フィードバック）
    空間ブロックの出力からチャネル重要度を算出し、中間特徴に再重み付けを
    施して時間経路へ戻します。

この (2)〜(4) を複数回繰り返し、時間表現と空間表現を段階的に改善します。
最後に分類ヘッドでクラスごとのロジットを出力します。

注記: 実運用では、ヘッド数・埋め込み次元・ブロック数・ドロップアウト率などを
対象データセットに合わせて調整してください。
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# =============================================================================
# iTransformer Components (Internal Implementation)
# =============================================================================

class DataEmbedding_inverted(nn.Module):
    """iTransformer 用の埋め込み層（チャネル次元をトークン側に反転）。"""
    
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        # c_in はチャネル数ではなく系列長 L を指定する
        self.proj = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        # x: (B, L, N) -> (B, N, L) に並べ替え、最後の次元を d_model へ射影
        x = x.permute(0, 2, 1)  # (B, N, L)
        x = self.proj(x)        # (B, N, d_model)
        return self.dropout(x)


class FullAttention(nn.Module):
    """任意マスクに対応した通常のスケールドドット積注意。"""
    
    def __init__(self, mask_flag: bool = False, factor: int = 5,
                 attention_dropout: float = 0.1, output_attention: bool = False):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        # スケールドドット積注意
        d_k = queries.size(-1)
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / (d_k ** 0.5)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, values), None


class AttentionLayer(nn.Module):
    """マルチヘッド注意レイヤーのラッパー。"""
    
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
        # Self-Attention: keys/values 未指定時は queries を流用
        if keys is None:
            keys = queries
        if values is None:
            values = queries
            
        B, L, _ = queries.size()
        
        # マルチヘッド射影
        q = self.query_projection(queries).view(B, L, self.n_heads, self.d_keys).transpose(1, 2)
        k = self.key_projection(keys).view(B, L, self.n_heads, self.d_keys).transpose(1, 2)
        v = self.value_projection(values).view(B, L, self.n_heads, self.d_values).transpose(1, 2)
        
        # 注意計算
        out, attn_weights = self.inner_attention(q, k, v, attn_mask=attn_mask)
        
        # 結合して出力射影
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_projection(out), attn_weights


class EncoderLayer(nn.Module):
    """自己注意 + FFN からなる Transformer Encoder 層。"""
    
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
        # Pre-Norm 構成の自己注意
        normalized_x = self.norm1(x)
        y, attn_weights = self.attention(
            queries=normalized_x,
            keys=normalized_x,
            values=normalized_x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(y)
        y = self.ffn(self.norm2(x))
        return x + self.dropout(y), attn_weights


class Encoder(nn.Module):
    """EncoderLayer のスタック。"""
    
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


# =============================================================================
# RetNet Components (Internal Implementation)
# =============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square 正規化。"""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        
    def forward(self, x: Tensor) -> Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x


def _validate_bidirectional(d_model: int, heads: int, d_ff: Optional[int] = None, ctx: str = "") -> None:
    """双方向分割時の次元不整合を防ぐための検証。"""
    if heads < 2 or heads % 2 != 0:
        raise ValueError(f"{ctx} requires retnet_heads to be even and >=2 (got {heads}).")
    if d_model % 2 != 0:
        raise ValueError(f"{ctx} requires d_model to be even for splitting (got {d_model}).")
    if d_ff is not None and d_ff % 2 != 0:
        raise ValueError(f"{ctx} uses d_ff split; provide even d_ff (got {d_ff}).")


class MultiScaleRetention(nn.Module):
    """
    RetNet の保持機構を近似する multi-scale retention 層。

    計算モード:
    - parallel（既定）: O(L²) / 学習向け
    - recurrent: O(L) / 推論向け
    - chunk: O(L × chunk_size) / 長系列向け

    `window_size` を指定すると因果スライディング窓でメモリ使用量を抑制します。
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        # RoPE の回転計算のため head_dim は偶数が必要
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE (got {self.head_dim}). "
                           f"Adjust embed_dim={embed_dim} or num_heads={num_heads}.")
        self.window_size = window_size
        self.chunk_size = chunk_size
        # linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        # multi-scale retention の減衰係数（ヘッドごと固定）
        self.register_buffer('gamma', 1 - 2 ** (-5 - torch.arange(num_heads, dtype=torch.float)))
        # ヘッド単位での GroupNorm
        self.group_norm = nn.GroupNorm(num_groups=num_heads, num_channels=embed_dim, eps=1e-6)
        # ゲーティング射影
        self.gate_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        """x: (B, L, D), mode: `parallel` / `recurrent` / `chunk`"""
        # x: (B, L, D)
        B, L, D = x.size()
        # マルチヘッドへ射影
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L, Dh)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        # Rotary Position Encoding (RoPE)
        pos = torch.arange(L, device=x.device).float()
        angle = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, device=x.device) / self.head_dim))
        sin = torch.sin(pos[:, None] * angle[None, :])  # (L, Dh//2)
        cos = torch.cos(pos[:, None] * angle[None, :])
        sin = sin[None, None, :, :]
        cos = cos[None, None, :, :]

        def apply_rope(t: Tensor) -> Tensor:
            t1 = t[..., ::2]
            t2 = t[..., 1::2]
            out = torch.zeros_like(t)
            out[..., ::2] = t1 * cos - t2 * sin
            out[..., 1::2] = t2 * cos + t1 * sin
            return out

        qr = apply_rope(q)
        kr = apply_rope(k)

        # 計算モード分岐
        if mode == 'recurrent':
            # O(L) の逐次計算（推論向け）
            out = self._forward_recurrent(qr, kr, v, B, L)
        elif mode == 'chunk' and L > self.chunk_size:
            # O(L × chunk_size) のチャンク並列計算
            out = self._forward_chunk(qr, kr, v, B, L)
        elif self.window_size is None or self.window_size >= L:
            idx = torch.arange(L, device=x.device)
            n_idx = idx[None, :]  # (1, L)
            m_idx = idx[:, None]  # (L, 1)
            decay_mask = (n_idx >= m_idx).float()  # (L, L)
            diff = (n_idx - m_idx).clamp(min=0).unsqueeze(0).unsqueeze(0)  # (1,1,L,L)
            gamma = self.gamma.view(1, self.num_heads, 1, 1)
            decay = torch.pow(gamma, diff) * decay_mask  # (1,H,L,L)
            scores = torch.matmul(qr, kr.transpose(-1, -2))  # (B,H,L,L)
            scores = scores * decay
            scores = scores / (self.head_dim ** 0.5)
            attn = F.softmax(scores, dim=-1)
            attn = self.dropout(attn)
            out = torch.matmul(attn, v)  # (B,H,L,Dh)
        else:
            # 因果スライディング窓: 各クエリは直近 `window_size` 個のキーへ注意
            win = self.window_size
            out_chunks = []
            gamma = self.gamma.view(1, self.num_heads, 1, 1)
            for start in range(0, L, win):
                end = min(L, start + win)
                q_chunk = qr[:, :, start:end, :]  # (B,H,l,Dh)
                key_start = max(0, end - win)
                k_slice = kr[:, :, key_start:end, :]  # (B,H,ws,Dh)
                v_slice = v[:, :, key_start:end, :]  # (B,H,ws,Dh)
                pos_q = torch.arange(start, end, device=x.device)
                pos_k = torch.arange(key_start, end, device=x.device)
                diff = (pos_q[:, None] - pos_k[None, :]).clamp(min=0)  # (l, ws)
                decay = torch.pow(gamma, diff.unsqueeze(0))  # (1,H,l,ws)
                causal_mask = (pos_q[:, None] >= pos_k[None, :]).float()
                decay = decay * causal_mask.unsqueeze(0).unsqueeze(0)
                scores = torch.matmul(q_chunk, k_slice.transpose(-1, -2))
                scores = scores * decay
                scores = scores / (self.head_dim ** 0.5)
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
                attn = F.softmax(scores, dim=-1)
                attn = self.dropout(attn)
                out_chunk = torch.matmul(attn, v_slice)  # (B,H,l,Dh)
                out_chunks.append(out_chunk)
            out = torch.cat(out_chunks, dim=2)  # (B,H,L,Dh)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.group_norm(out.transpose(1, 2)).transpose(1, 2)
        gate = torch.sigmoid(self.gate_proj(x))  # (B,L,D)
        out = self.out_proj(out * gate)
        return out

    def _forward_recurrent(self, qr: Tensor, kr: Tensor, v: Tensor, B: int, L: int) -> Tensor:
        """O(L) の逐次 forward。長系列推論向け。"""
        # qr, kr, v: (B, H, L, Dh)
        gamma = self.gamma.view(1, self.num_heads, 1, 1)  # (1, H, 1, 1)
        
        outputs = []
        # 状態行列初期化: (B, H, Dh, Dh)
        state = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim,
                          device=qr.device, dtype=qr.dtype)
        
        for t in range(L):
            # 直前状態を減衰し、現在時刻の key-value 外積を加算
            state = gamma * state + torch.einsum('bhd,bhe->bhde', kr[:, :, t], v[:, :, t])
            # 現時刻の出力
            out_t = torch.einsum('bhd,bhde->bhe', qr[:, :, t], state)
            outputs.append(out_t)
        
        # 出力を時系列方向に結合: (B, H, L, Dh)
        out = torch.stack(outputs, dim=2)
        out = out / (self.head_dim ** 0.5)
        return out

    def _forward_chunk(self, qr: Tensor, kr: Tensor, v: Tensor, B: int, L: int) -> Tensor:
        """O(L × chunk_size) のチャンク並列 forward。"""
        # qr, kr, v: (B, H, L, Dh)
        C = self.chunk_size
        gamma = self.gamma.view(1, self.num_heads, 1, 1)  # (1, H, 1, 1)
        
        outputs = []
        # チャンク間の再帰状態
        state = torch.zeros(B, self.num_heads, self.head_dim, self.head_dim,
                          device=qr.device, dtype=qr.dtype)
        
        for chunk_start in range(0, L, C):
            chunk_end = min(chunk_start + C, L)
            chunk_len = chunk_end - chunk_start
            
            # チャンク切り出し
            q_chunk = qr[:, :, chunk_start:chunk_end, :]  # (B, H, C, Dh)
            k_chunk = kr[:, :, chunk_start:chunk_end, :]  # (B, H, C, Dh)
            v_chunk = v[:, :, chunk_start:chunk_end, :]   # (B, H, C, Dh)
            
            # チャンク内の並列注意（O(C²)）
            indices = torch.arange(chunk_len, device=qr.device)
            causal_diff = indices[:, None] - indices[None, :]  # (C, C)
            causal_mask = (causal_diff >= 0).float()
            decay_intra = torch.pow(gamma, causal_diff.clamp(min=0).unsqueeze(0).unsqueeze(0))  # (1, H, C, C)
            decay_intra = decay_intra * causal_mask.unsqueeze(0).unsqueeze(0)
            
            scores_intra = torch.matmul(q_chunk, k_chunk.transpose(-1, -2))  # (B, H, C, C)
            scores_intra = scores_intra * decay_intra / (self.head_dim ** 0.5)
            scores_intra = scores_intra.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0) == 0, float('-inf'))
            attn_intra = F.softmax(scores_intra, dim=-1)
            attn_intra = self.dropout(attn_intra)
            out_intra = torch.matmul(attn_intra, v_chunk)  # (B, H, C, Dh)
            
            # 前チャンクまでの状態からの寄与
            if chunk_start > 0:
                # 前状態を用いた寄与計算
                out_cross = torch.zeros_like(q_chunk)
                for t in range(chunk_len):
                    # チャンク内各位置への過去状態寄与
                    decay_steps = chunk_len - t
                    decay_factor = torch.pow(gamma.squeeze(), torch.tensor(decay_steps, device=gamma.device))
                    out_cross[:, :, t, :] = torch.einsum('bhd,bhde->bhe', 
                                                         q_chunk[:, :, t, :], 
                                                         state) * decay_factor.view(1, self.num_heads, 1)
                out_chunk = out_intra + out_cross
            else:
                out_chunk = out_intra
            
            outputs.append(out_chunk)
            
            # 次チャンクに向けて状態更新
            for t in range(chunk_len):
                state = gamma * state + torch.einsum('bhd,bhe->bhde', 
                                                     k_chunk[:, :, t], v_chunk[:, :, t])
        
        # 全チャンク結合
        out = torch.cat(outputs, dim=2)  # (B, H, L, Dh)
        return out


class BidirectionalMultiScaleRetention(nn.Module):
    """
    Bidirectional multi‑scale retention layer.
    
    EEG向けの双方向 retention。
    前向き・後向きを並列計算し、結果を統合します。
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        _validate_bidirectional(embed_dim, num_heads, ctx="BidirectionalMultiScaleRetention")
        
        self.embed_dim = embed_dim
        self.forward_dim = embed_dim // 2
        self.backward_dim = embed_dim // 2
        
        # 前向きと後向きのRetentionを分けて実装
        self.forward_retention = MultiScaleRetention(
            self.forward_dim, num_heads // 2, dropout, window_size=window_size, chunk_size=chunk_size
        )
        self.backward_retention = MultiScaleRetention(
            self.backward_dim, num_heads // 2, dropout, window_size=window_size, chunk_size=chunk_size
        )
        
        # 入力分割用射影
        self.forward_proj = nn.Linear(embed_dim, self.forward_dim, bias=False)
        self.backward_proj = nn.Linear(embed_dim, self.backward_dim, bias=False)
        
        # 結合と統合
        self.combine_proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        # x: (B, L, D)
        
        # 入力を前向きと後向き用に分割
        forward_input = self.forward_proj(x)  # (B, L, D/2)
        backward_input = self.backward_proj(x)  # (B, L, D/2)
        
        # 前向き処理
        forward_out = self.forward_retention(forward_input, mode=mode)  # (B, L, D/2)
        
        # 後向き処理（系列を反転）
        backward_input_flipped = torch.flip(backward_input, dims=[1])
        backward_out = self.backward_retention(backward_input_flipped, mode=mode)
        backward_out = torch.flip(backward_out, dims=[1])  # 結果を再び反転
        
        # 結合
        combined = torch.cat([forward_out, backward_out], dim=-1)  # (B, L, D)
        
        # ゲート機構による統合
        gate_weights = self.gate(combined)
        output = gate_weights * combined + (1 - gate_weights) * x
        
        # 正規化とドロップアウト
        output = self.norm(output)
        output = self.dropout(output)
        
        return self.combine_proj(output)


class BidirectionalRetentionLayer(nn.Module):
    """双方向 RetentionLayer のラッパー。"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.retention = BidirectionalMultiScaleRetention(d_model, num_heads, dropout, 
                                                          window_size=window_size, chunk_size=chunk_size)
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        residual = x
        x = self.retention(self.norm(x), mode=mode)
        return residual + self.dropout(x)


class RetentionLayer(nn.Module):
    """単方向 RetentionLayer のラッパー。"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.retention = MultiScaleRetention(d_model, num_heads, dropout, 
                                            window_size=window_size, chunk_size=chunk_size)
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        residual = x
        x = self.retention(self.norm(x), mode=mode)
        return residual + self.dropout(x)


class TimeRetNet(nn.Module):
    """
    単方向 TimeRetNet。
    内部に MultiScaleRetention を使用します。
    """
    
    def __init__(self, d_model: int, heads: int, layers: int, d_ff: int, drop_prob: float,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.d_model = d_model
        self.layers_count = layers
        self.post_drop = nn.Dropout(drop_prob)
        
        self.layers = nn.ModuleList([
            RetentionLayer(d_model, heads, drop_prob, 
                         window_size=window_size, chunk_size=chunk_size) 
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(drop_prob),
                nn.Linear(d_ff, d_model),
            ) for _ in range(layers)
        ])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(layers)])

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        # x: (B, L, D)
        for ret, ffn, norm in zip(self.layers, self.ffns, self.norms):
            x = ret(x, mode=mode)
            x = x + ffn(norm(x))
        return self.post_drop(x)


class BidirectionalTimeRetNet(nn.Module):
    """
    双方向 TimeRetNet。
    内部に BidirectionalMultiScaleRetention を使用します。
    """
    
    def __init__(self, d_model: int, heads: int, layers: int, d_ff: int, drop_prob: float,
                 window_size: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        _validate_bidirectional(d_model, heads, d_ff, ctx="BidirectionalTimeRetNet")
        self.d_model = d_model
        self.layers_count = layers
        self.post_drop = nn.Dropout(drop_prob)
        
        self.layers = nn.ModuleList([
            BidirectionalRetentionLayer(d_model, heads, drop_prob, 
                                      window_size=window_size, chunk_size=chunk_size) 
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(drop_prob),
                nn.Linear(d_ff, d_model),
            ) for _ in range(layers)
        ])
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(layers)])

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        # x: (B, L, D)
        for ret, ffn, norm in zip(self.layers, self.ffns, self.norms):
            x = ret(x, mode=mode)
            x = x + ffn(norm(x))
        return self.post_drop(x)


# =============================================================================
# Model Components
# =============================================================================

class FeedbackGate(nn.Module):
    """温度付きシグモイドでチャネル再重み付けを行うフィードバックゲート。

    iTransformer 出力から得たチャネル重要度を、温度パラメータ `tau` と
    dropout で安定化して RetNet 側へ戻します。

    入力: `ch_scores` (B, C) または (B, L, C)
    出力: `(0, 1)` 範囲のゲート (B, C)
    """
    def __init__(self, channels: int, tau: float = 1.0, p_drop: float = 0.2):
        super().__init__()
        self.register_buffer("tau", torch.tensor(float(tau)))
        self.drop = nn.Dropout(p_drop)
        # 過学習抑制のためゼロ初期化（初期は恒等写像に近い挙動）
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    @torch.no_grad()
    def set_tau(self, tau: float):
        self.tau.fill_(float(tau))

    def forward(self, ch_scores: torch.Tensor) -> torch.Tensor:
        if ch_scores.dim() == 3:         # (B, L, C) → (B, C)
            ch_scores = ch_scores.mean(dim=1)
        s = self.proj(ch_scores)         # (B, C)
        gate = torch.sigmoid(s / (self.tau + 1e-6))
        gate = self.drop(gate)
        return gate


class ChannelDropout(nn.Module):
    """学習時にチャネル単位でランダムにドロップする層。

    入力 `(B, 1, C, T)` または `(B, C, T)` のチャネル全体を確率 `p` で
    0 化します。ノイズチャネルへの頑健性向上を狙います。
    """

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = float(p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if x.dim() == 4:  # (B, 1, C, T)
            B, _, C, T = x.shape
            mask = (torch.rand(B, C, 1, device=x.device) > self.p).float()
            mask = mask.unsqueeze(1)  # (B, 1, C, 1)
            return x * mask
        elif x.dim() == 3:  # (B, C, T)
            B, C, T = x.shape
            mask = (torch.rand(B, C, 1, device=x.device) > self.p).float()
            return x * mask
        return x


class ResidualPatchEmbedding(nn.Module):
    """
    EEG信号向けの残差付きパッチ埋め込み。

    時間方向の畳み込みとプーリングで長い時系列をパッチ系列へ変換し、
    残差ブロックで時間特徴を精緻化します。出力は `(B, L, C)`
    （L: パッチ数、C: フィルタ数 `n_filters_time`）。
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
        # 初段の畳み込み + プーリング（EEGConformer の PatchEmbedding に近い構成）
        self.initial_embedding = nn.Sequential(
            nn.Conv2d(1, n_filters_time, (n_chans, 1), stride=(1, 1)),
            nn.BatchNorm2d(n_filters_time, momentum=bn_momentum, eps=bn_eps),
            nn.GELU(),
            nn.AvgPool2d((1, pool_time_length), stride=(1, pool_time_stride)),
            nn.Dropout(drop_prob),
        )
        # 時間特徴を強化する残差ブロック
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
        # x: (B, 1, C, T)
        out = self.initial_embedding(x)  # (B, F, 1, T')
        for block in self.blocks:
            residual = out
            y = block(out)
            # 残差接続
            out = F.gelu(y + residual)
        out = self.drop(out)
        # (B, L, C_feat) へ整形（L: 時間パッチ長、C_feat: フィルタ数）
        B, C_feat, _, T_prime = out.shape
        out = out.squeeze(2).permute(0, 2, 1)  # (B, T', C_feat)
        return out


class RANetBlock(nn.Module):
    """時間 RetNet と空間 iTransformer を組み合わせた RANet ブロック。

    主な引数:
    - `seq_len`: 時間パッチ系列長
    - `n_feature_channels`: パッチ埋め込み後の特徴チャネル数
    - `d_model`: RetNet 側の埋め込み次元
    - `retnet_heads` / `itransformer_heads`: 各注意ヘッド数
    - `n_retnet_layers` / `n_itransformer_layers`: 層数
    - `d_ff`: FFN 中間次元（既定は `4 * d_model`）
    - `gate_tau` / `gate_drop`: フィードバックゲートの温度・dropout
    - `feedback_alpha`: フィードバック重みスケール
    - `retention_window`: retention のスライディング窓サイズ
    - `use_bidirectional`: 双方向 RetNet を使うか
    """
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

        # 双方向 RetNet または単方向 RetNet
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

        # 時間表現→空間表現の変換 (d_model -> feature channels)
        self.pre_space_proj = nn.Linear(d_model, n_feature_channels, bias=False)
        # DataEmbedding_inverted は (B, L, N) -> (B, N, d_model)
        # （N は特徴チャネル数）
        self.embedding = DataEmbedding_inverted(seq_len, d_model, dropout=drop_prob)

        # iTransformer（空間）: 特徴チャネルをトークンとして扱う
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

        # フィードバック機構
        self.fb_score = nn.Linear(d_model, 1)
        self.post_space_proj = nn.Linear(n_feature_channels, d_model, bias=False)
        self.dropout = nn.Dropout(drop_prob)

        self.feedback_gate = FeedbackGate(n_feature_channels, tau=gate_tau, p_drop=gate_drop)
        self.detach_gate = detach_gate
        self.feedback_alpha = feedback_alpha

    def forward(self, x: Tensor, mode: str = 'parallel') -> Tensor:
        # x: (B, L, d_model)
        
        # 1) 時間ブロック（双方向または単方向RetNet）
        x = self.time_net(x, mode=mode)  # (B,L,D)

        # 2) チャネルトークン化
        channels = self.pre_space_proj(x)                # (B,L,N)
        space_in = self.embedding(channels, None)        # (B,N,D)

        # 3) iTransformer（空間相関）
        space_out, _ = self.encoder(space_in, attn_mask=None)  # (B,N,D)

        # 4) フィードバックゲート: iTransformer 出力からチャネル重要度を計算
        score = torch.tanh(self.fb_score(space_out)).squeeze(-1)   # (B,N)
        weights = torch.softmax(score, dim=-1)                     # (B,N)
        gate = self.feedback_gate(score)                           # (B,N)
        if self.detach_gate:
            gate = gate.detach()
        weights = weights * gate                                   # 温度付きゲートで安定化
        # 任意スケール
        weights = weights * self.feedback_alpha

        # 5) チャンネル重み付け
        channels = channels * weights.unsqueeze(1)        # (B,L,N)
        
        # 6) 空間→時間へ戻す
        back = self.post_space_proj(channels)             # (B,L,D)

        # 7) 残差接続
        x = x + self.dropout(back)
        
        return x


class EEG_RANet(nn.Module):
    """EEG分類向け EEG-RANet（自己完結版）。

    外部ライブラリ実装に依存せず、必要構成要素を内部に含みます。
    """
    
    def __init__(self, n_outputs: int, n_chans: int, n_times: int,
                 n_filters_time: int = 40,
                 filter_time_length: int = 25,
                 pool_time_length: int = 75,
                 pool_time_stride: int = 15,
                 n_residual_blocks: int = 2,
                 d_model: Optional[int] = None,
                 retnet_heads: int = 8,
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

        # チャネルドロップアウト
        self.chan_drop = ChannelDropout(p=chan_drop_p)
        
        # パッチ埋め込み
        self.patch_embedding = ResidualPatchEmbedding(
            n_chans=n_chans,
            n_filters_time=n_filters_time,
            filter_time_length=filter_time_length,
            pool_time_length=pool_time_length,
            pool_time_stride=pool_time_stride,
            n_residual_blocks=n_residual_blocks,
            drop_prob=drop_prob,
        )
        
        # シーケンス長を動的に決定
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, n_times)
            seq_out = self.patch_embedding(dummy)
            _, self.seq_len, _ = seq_out.shape
            
        # 入力射影
        self.input_projection = nn.Linear(n_filters_time, d_model) if n_filters_time != d_model else None
        
        # RANetブロック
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
        
        # 分類ヘッド
        self.dropout = nn.Dropout(drop_prob)
        
        # プーリング＋軽量ヘッド（L方向を平均化 → 2層MLP）
        self.pooling = pooling  # "mean" を推奨; "attn" を追加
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
        Args:
            x: Input tensor (B, C, T)
            mode: Computation mode for RetNet layers
                  - 'parallel': O(L²) for training (default)
                  - 'recurrent': O(L) for inference
                  - 'chunk': O(L×chunk_size) for long sequences
        """
        # x: (B, C, T)
        x = x.unsqueeze(1)  # (B,1,C,T)
        x = self.chan_drop(x)
        x = self.patch_embedding(x)  # (B,L,C)
        
        if self.input_projection is not None:
            x = self.input_projection(x)  # (B,L,d_model)
        
        # RANetブロックの適用（modeを伝播）
        for block in self.blocks:
            x = block(x, mode=mode)
        
        # 分類: L（パッチ長）方向を集約して MLP へ
        if self.pooling == "mean":
            x = x.mean(dim=1)       # (B, d_model)
        elif self.pooling == "attn":
            # 単一クエリでL方向をアテンションプール
            q = self.attn_pool_query.expand(x.size(0), -1, -1)  # (B,1,D)
            x, _ = self.attn_pool(q, x, x)  # (B,1,D)
            x = x.squeeze(1)
        else:
            x = x.mean(dim=1)
        out = self.classifier(self.head_norm(x))
        
        if self.add_log_softmax:
            out = F.log_softmax(out, dim=-1)
        return out
