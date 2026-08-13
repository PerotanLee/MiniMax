# MiniMax H3 Studio

手元の GPU マシンで [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) を動かすためのローカル実行環境と、画像・動画生成 Web UI です。

## ローカル実行（24GB GPU / 64GB RAM）

この Cloud Agent セッションは Cursor のクラウド VM 上にあり、手元 PC へは移せません。**GPU がある自分の PC で**次を実行します。

### Linux / WSL

```bash
git clone https://github.com/PerotanLee/MiniMax.git
cd MiniMax
git checkout cursor/minimax-h3-local-studio-82aa   # またはマージ後の main
bash scripts/run_local.sh
```

ブラウザで http://127.0.0.1:7860 が開きます。初回は FL2VA 重み（約 134GB）のダウンロードと INT8 ロードが入ります。空きディスクは 200GB 以上を推奨します。

### Windows

PowerShell（NVIDIA ドライバと Python 3.12+ が必要）:

```powershell
git clone https://github.com/PerotanLee/MiniMax.git
cd MiniMax
git checkout cursor/minimax-h3-local-studio-82aa
powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1
```

WSL2 がある場合は Linux 手順の方が安定します。

### このマシンが GPU 機かどうか確認する

```bash
source .venv/bin/activate
python -m app.hardware
```

`cuda_available: true` と `vram_gb` が約 24 なら、H3 本体ロードの対象です。

## Cursor エージェントも手元で動かしたい場合

ツール実行をクラウド VM ではなく自分の PC で行うには、GPU マシンで worker を起動します。

```bash
curl https://cursor.com/install -fsS | bash   # 未導入なら
agent login
cd /path/to/MiniMax
agent worker start --name "gpu-pc"
```

起動したまま [cursor.com/agents](https://cursor.com/agents) を開き、環境ドロップダウンでそのマシンを選びます。詳細は [My Machines](https://cursor.com/docs/cloud-agent/self-hosted-guides/my-machines.md) です。

## 中身

- 公式 `diffusers` の MiniMax H3（t2va / fl2va）。24GB クラスは INT8 + CPU オフロード、キャンバス 960×544
- GPU が無いときは CPU スタジオ（SD-Turbo）にフォールバック
- H3 の 2K 用モジュール（Context-IR / Regenerate-2K）はオープンウェイトに含まれません

## Web UI

- テキスト → 動画 / 画像
- 画像 → 動画、始終フレーム
- 「MiniMax H3 本体をロード」ボタン

## 検証

```bash
source .venv/bin/activate
pytest -q
python scripts/verify_generation.py
```

## ライセンス

MiniMax H3 の重みは [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3) に従います。
