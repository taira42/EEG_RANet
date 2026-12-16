# EEG_RANet

Inner Speech分類のための深層学習モデル提案

## 概要

EEG_RANetは、脳波（EEG）信号から内言語（Inner Speech）を分類するための深層学習モデルです。Regional Attention Network（RANet）アーキテクチャを採用し、脳領域ごとの重要度を学習しながら高精度な分類を実現します。

## 特徴

- **Regional Attention Mechanism**: 脳の異なる領域の重要度を自動的に学習
- **Temporal-Spatial Feature Extraction**: 時間的・空間的特徴を効果的に抽出
- **Data Augmentation**: EEG信号に特化したデータ拡張手法
- **Flexible Configuration**: YAMLベースの柔軟な設定管理

## アーキテクチャ

RANetモデルは以下のコンポーネントで構成されています：

1. **Temporal Convolutional Blocks**: EEG信号の時間的パターンを抽出
2. **Spatial Convolutional Blocks**: チャンネル間の空間的関係を学習
3. **Regional Attention Module**: 脳領域の重要度を動的に計算
4. **Classification Head**: 最終的な分類を実行

## インストール

```bash
# リポジトリのクローン
git clone https://github.com/taira42/EEG_RANet.git
cd EEG_RANet

# 依存パッケージのインストール
pip install -r requirements.txt
```

## 使用方法

### 1. データ準備

```bash
# 合成データの生成（テスト用）
python prepare_data.py --output data/train_data.npz --synthetic --num_samples 1000

# 実際のEEGデータの場合は、prepare_data.pyを修正してデータローダーを実装してください
```

### 2. モデルの訓練

```bash
python train.py --config configs/config.yaml --data data/train_data.npz
```

### 3. モデルの評価

```bash
python evaluate.py --config configs/config.yaml \
                   --checkpoint checkpoints/best_model.pth \
                   --data data/test_data.npz \
                   --output_dir results
```

## 設定

`configs/config.yaml`で以下のパラメータを設定できます：

- **モデルパラメータ**: クラス数、チャンネル数、領域数など
- **訓練パラメータ**: バッチサイズ、学習率、エポック数など
- **データパラメータ**: サンプリングレート、フィルタ設定など
- **データ拡張**: ノイズ追加、スケーリング、時間シフトなど

## プロジェクト構造

```
EEG_RANet/
├── models/
│   ├── __init__.py
│   └── ranet.py           # RANetモデルの実装
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py   # 前処理ユーティリティ
│   └── dataset.py         # データセットクラス
├── configs/
│   └── config.yaml        # 設定ファイル
├── train.py               # 訓練スクリプト
├── evaluate.py            # 評価スクリプト
├── prepare_data.py        # データ準備スクリプト
├── requirements.txt       # 依存パッケージ
└── README.md             # このファイル
```

## モデルの詳細

### Regional Attention Mechanism

RANetの核となる機能は、脳の異なる領域に対する注意重みを学習することです。これにより、タスクに関連する脳領域を自動的に特定し、分類精度を向上させます。

### 前処理パイプライン

1. **バンドパスフィルタ**: 0.5-50 Hzの周波数成分を抽出
2. **正規化**: z-score正規化またはmin-max正規化
3. **セグメンテーション**: 重複ありのウィンドウ分割

## 要件

- Python 3.8以上
- PyTorch 2.0以上
- NumPy 1.24以上
- SciPy 1.10以上
- その他の依存パッケージはrequirements.txtを参照

## 引用

このコードを使用する場合は、以下の形式で引用してください：

```
@software{eeg_ranet,
  title={EEG_RANet: Regional Attention Network for Inner Speech Classification},
  author={Taira},
  year={2026},
  url={https://github.com/taira42/EEG_RANet}
}
```

## ライセンス

MIT License

## 貢献

Issue報告やPull Requestを歓迎します。

## 連絡先

問題や質問がある場合は、GitHubのIssueでお知らせください。
