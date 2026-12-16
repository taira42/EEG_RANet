# EEG_RANet
Inner Speech分類のための深層学習モデル提案

## 依存関係
- Python 3.9 以上（推奨）
- PyTorch

インストール例:

```bash
pip install torch
```

> 補足: このリポジトリには、論文（IEEE ICCCAS 2026）で提案したモデルの定義（RANet.py）のみを収録しています。データの前処理・学習・評価のコードは含みません。

## 使い方

```python
import torch
from RANet import EEG_RANet

model = EEG_RANet(
    n_outputs=4,
    n_chans=64,
    n_times=640,
    n_filters_time=40,
    d_model=40,
)

x = torch.randn(8, 64, 640)  # (B, C, T)
logits = model(x)            # (B, n_outputs)
print(logits.shape)
```

## ライセンス

- 本リポジトリは `MIT License` を採用しています。
- 詳細はリポジトリ直下の `LICENSE` ファイルを参照してください。
- 参照・同梱している外部実装やデータセットは、それぞれのライセンス/利用規約に従ってください。
