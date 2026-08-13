# MiniMax H3 Studio

このリポジトリは、[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) をローカルで動かすための実行環境と、画像・動画生成用の Web UI です。

MiniMax H3 はテキスト / 画像 / 参照メディアから **映像とステレオ音声を同時に生成する** 33B の Omni Transformer です。公式の推奨推論経路（Hugging Face `diffusers` の `ModularPipeline`）を組み込んでいます。

## このマシンでの動作

| 項目 | 内容 |
| --- | --- |
| H3 本体 | GPU と大きなホスト RAM が必要（公式: 量子化時でも GPU 12GB+ とホスト RAM 約 75GB。BF16 は多枚 GPU） |
| GPU なし / RAM 16GB の場合 | **CPU スタジオエンジン**（SD-Turbo）で同じ Web UI から画像と短い動画を生成 |
| GPU 導入後 | 同じ UI が自動的に MiniMax H3-Base（768p、ネイティブ音声）へ切り替わる |

H3 の完全な 2K ワークフロー（H3-Context-IR と H3-Regenerate-2K）は MiniMax 側のホスト API モジュールであり、オープンウェイトには含まれていません。ローカルで動くのは **H3-Base（768p）** です。

## 起動

```bash
bash scripts/install.sh
bash scripts/download_models.sh cpu-studio   # CPU 用画像モデル
bash scripts/start.sh
```

ブラウザで [http://127.0.0.1:7860](http://127.0.0.1:7860) を開きます。

## 24GB GPU / 64GB RAM での本体ロード

公式のコンシューマ GPU レシピ（INT8 量子化 + Transformer の CPU オフロード、キャンバス 960×544）です。

```bash
export MINIMAX_TARGET_VRAM_GB=24
export MINIMAX_TARGET_RAM_GB=64
source .venv/bin/activate
python scripts/load_h3.py
```

または Web UI の「MiniMax H3 本体をロード」ボタン。FL2VA（テキスト/画像→動画）の重みは約 134GB です。


## Web UI のモード

- テキスト → 動画（t2va）
- テキスト → 画像（H3 では先頭フレーム、CPU では SD-Turbo）
- 画像 → 動画（first-frame / fl2va）
- 始終フレーム → 動画
- 参照生成（ref2va。H3 利用時は画像・動画・音声参照）

## 検証

```bash
source .venv/bin/activate
pytest -q
python scripts/verify_generation.py
```

## ライセンス

MiniMax H3 の重みは [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3) に従います。
