<div align="center">

<img src="static/icons/icon-192.png" width="76" height="76" alt="OwnLens アイコン" />

# OwnLens

**自分の PC に入っている写真や動画の「あのシーン」を、記憶のままの言葉で探せるローカル専用ライブラリ。クラウドへの送信は一切ありません。**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Tests](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml/badge.svg)](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml)
![デスクトップ＆ブラウザ対応](https://img.shields.io/badge/runs%20on-Desktop%20%26%20Browser-0078d6.svg)
![簡単導入](https://img.shields.io/badge/setup-zero%20config-3776ab.svg)
![100% ローカル · ゼロクラウド](https://img.shields.io/badge/privacy-100%25%20local%20%C2%B7%20zero%20cloud-2ea44f.svg)

<h3>
  <a href="https://github.com/fine-drizzle/ownlens/releases">⬇ リリースをダウンロード（.exe ／ ポータブル .zip）</a> · <a href="#クイックスタート">macOS / Linux で動かす</a>
</h3>

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · **日本語**

</div>

<br />

[![OwnLens 18 秒紹介アニメーション](docs/media/ownlens-preview.gif)](docs/media/ownlens.mp4)

<sub>クリックで 1080p MP4 フル版を表示 · 18 秒サイレント紹介</sub>

---

## なぜ OwnLens を作ったのか

写真やスクリーンショット、動画が増えてくると、ファイル名は `IMG_4821.jpg` や `VID_20240812.mp4` だらけになります。クラウドアプリにはプライベートなファイルを預けたくないし、普通のビューアではファイル名や日付でしか探せません。

OwnLens はすべてを自分の PC の中だけでオフライン実行します。フォルダを選ぶだけですぐに使え、元ファイルを勝手に書き換えたりアップロードしたりしません。

| 大事なポイント | OwnLens | クラウド写真アプリ | 一般的なローカルビューア |
|---|---|---|---|
| **完全に自分のドライブ内** | ✅ オフライン・ゼロクラウド | ❌ 外部送信あり | ✅ ローカル |
| **情景を言葉で検索** | ✅ 日・中・英に対応 | ✅ クラウド処理 | ❌ ファイル名・日付のみ |
| **動画モーメントの保存＆検索** | ✅ 該当秒数へ直行・名前や画像で検索 | ⚠️ 大まかな一致 | ❌ |
| **好きな秒数で止めて即類似検索** | ✅ どの瞬間でもすぐ検索 | ❌ | ❌ |
| **ポーズ・服装・背景の合成検索** | ✅ 最大5枚の参考画像を組み合わせ | ❌ | ❌ |
| **複合フィルター＋露出フィルター** | ✅ 安全モード・露出・人物・日付・タグ | ❌ | ❌ 基本項目のみ |
| **スマートアルバム＆おすすめ提案** | ✅ ルール自動収集＆未追加候補の提案 | ⚠️ 自動アルバムのみ | ❌ 手動 |
| **教えるだけで育つカスタムタグ** | ✅ 数枚の例から全庫を自動分類 | ❌ | ❌ 手作業 |

---

## できること

### 1. 言葉で探す、瞬間を保存する、大量のモーメントから探す

事前にファイル名を変えたりタグを付けたりしなくても、日本語・英語・中国語で見たまま入力して検索できます。オプションの画像内テキスト検索をオンにすれば、スクショや資料に書かれた文字も見つかります。

動画はファイル名ではなく**該当する秒数へ直接ジャンプ**。気に入った場面は「モーメント」やループ再生できるクリップとして保存しておき、次回ワンクリックでそこから再開できます。何百・何千件貯まっても、**名前**でも**画面の内容**でもすぐに探し出せます。

![動画を一時停止してモーメント保存＆類似メディアを即検索するイメージ](docs/media/ui-moments-instant-search.webp)

[詳細ガイド：動画・モーメント・即時検索 →](docs/VIDEO-AND-MOMENTS.md)

---

### 2. 動画のどこで止めても即類似検索。ポーズ・服装・背景の合成も

動画を**好きな秒数**で一時停止して、すぐに似た写真やシーンを探せます。手元の画像を検索バーへドラッグするだけで、ライブラリへ追加せずに以図検索することもできます。

「なんとなく似ている」だけでなく、**ポーズ**・**服装**・**背景（人物を除外）**・**人物**を個別に指定でき、最大5枚まで組み合わせ可能。「写真 A のポーズ＋写真 B の背景＋写真 C の服装」のように探したり、同じポーズで背景だけ変えたりできます。

![複数画像の条件ミックス検索：ポーズ・背景シーン・服装を組み合わせて交差検索](docs/media/ui-similarity-compose.webp)

[詳細ガイド：類似検索・ポーズ・服装・合成検索 →](docs/SIMILARITY-AND-COMPOSITION.md)

---

### 3. 複合フィルター、オプションの露出検索、自動学習タグ

**人物**、**写っている人数**（`1` / `2` / `3+`）、**日付**、**フォルダ**、**アルバム**、**メディア種別**（モーメントのみを含む）を1つのパネルで自由に組み合わせ、プリセットとして保存できます。

オプションの**露出フィルター**をオンにすれば、周囲に人がいるときにワンクリックで「安全のみ」に切り替えたり、「露出なし／露出あり／全裸」で直接絞り込めます。カスタムタグは「はい／いいえ」を数枚教えるだけで、残りを自動で整理します。

![統合フィルターパネル：人物アイコン、人数指定、学習する階層タグ、セーフ表示、スマートアルバム](docs/media/ui-powerful-filters.webp)

[詳細ガイド：検索・フィルター・露出フィルター →](docs/SEARCH-AND-FILTERS.md)

---

### 4. スマートアルバムと、手動アルバムへの自動おすすめ提案

フィルター条件を**スマートアルバム**として保存すると、新しく追加した一致ファイルが自動で収録されます。普通の手動アルバムでも、一定件数たまると**まだ入っていない似た写真や動画を自動で提案**。ワンクリックで追加・合わない・スキップを選べ、使うほど提案が賢くなります。

![スマートアルバムの自動収集と手動アルバムへのおすすめ追加イメージ](docs/media/ui-smart-albums-suggest.webp)

[詳細ガイド：スマートアルバム・おすすめ・カスタムタグ →](docs/ALBUMS-AND-TAGS.md)

---

### 5. 元ファイルに触れず安心。自宅 Wi-Fi でスマホ閲覧も

元ファイルは一切変更しません。重複確認、30日間復元できるゴミ箱、タスクトレイ格納、自動ロック＆即ロックショートカットを備えています。同じ Wi-Fi のスマホで QR コードを読むだけで快適に閲覧でき、日本語・English・繁體中文・简体中文に対応しています。

[詳細ガイド：プライバシー・詳細設定 →](docs/PRIVACY-AND-SETUP.md)

---

## ドキュメント

ショートカットや詳細な使い方は **[ドキュメント一覧](docs/README.md)**（English／[繁體中文](docs/zh-TW/README.md)）へどうぞ：

| ガイド | 内容 |
| --- | --- |
| [動画・モーメント・即時検索](docs/VIDEO-AND-MOMENTS.md) | 保存、ループクリップ、大量モーメント検索、任意秒数類似検索、ショートカット |
| [類似検索・ポーズ・服装・合成検索](docs/SIMILARITY-AND-COMPOSITION.md) | 画像検索、ポーズ／服装／背景／人物、5スロット合成、ビジュアルマップ |
| [検索・フィルター・露出フィルター](docs/SEARCH-AND-FILTERS.md) | 自然言語・画像内文字、人物と人数、日付スクラバー、露出・安全モード |
| [スマートアルバム・おすすめ・カスタムタグ](docs/ALBUMS-AND-TAGS.md) | 自動収集ルール、おすすめ追加提案、自動学習タグ、重複とゴミ箱 |
| [プライバシー・詳細設定](docs/PRIVACY-AND-SETUP.md) | オフライン保護、即ロック、スマホ Wi-Fi 接続、バックアップ |
| [Troubleshooting](docs/TROUBLESHOOTING.md) · [Architecture](docs/ARCHITECTURE.md) · [Model Licenses](docs/MODEL-LICENSES.md) | 診断、オフライン導入、設計概要、モデルライセンス |

---

## クイックスタート

実行環境とサムネイル用に約 3〜5 GB の空き容量が必要です。NVIDIA GPU があれば自動で高速化されますが、**CPU のみのノート PC でもそのまま動作します。**

### 方法 A：配布版（Windows・簡単導入）
1. [Releases](https://github.com/fine-drizzle/ownlens/releases) から **`OwnLens-Setup-<version>.exe`**（またはポータブル版 **`OwnLens-Portable-<version>.zip`**）をダウンロードします。
2. インストール（または展開）して **OwnLens** を開きます。
3. パスワード、使いたい機能、メディアフォルダを選ぶだけで準備完了です。

### 方法 B：ソースコードから実行（macOS / Linux / Python 3.12 環境）
```bash
git clone https://github.com/fine-drizzle/ownlens.git
cd ownlens
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8010
```
ブラウザで `http://127.0.0.1:8010` を開きます。*（動画再生・フレーム抽出のため `ffmpeg` の導入をおすすめします。macOS／Linux 向けワンクリック版はロードマップに含まれています。）*

<details>
<summary>初回ダウンロード、SmartScreen 表示、スマホ接続、アップデートとバックアップ</summary>

- **初回起動：** 配布版は初回のみ独立した実行環境（約 3〜5 GB）を自動取得します。2回目以降は数秒で起動します。
- **SmartScreen 表示：** 商用コード署名未取得のため初回に警告が出る場合があります（「詳細情報 › 実行」）。各リリースに `.sha256` ファイルを添付しています。
- **ポート競合：** `8010` が使用中の場合は自動で別ポートを選びます。
- **オフライン環境：** オプション機能は有効化したときだけ取得します。ミラー切り替えやオフラインパック作成は [Troubleshooting](docs/TROUBLESHOOTING.md#model-downloads) を参照してください。
- **自宅 Wi-Fi でスマホ閲覧：** **設定 › 一般 › スマホ・ローカルネットワーク接続** をオン（再起動不要）にし、QR コード（`http://ownlens.local:8010`）を読み取ります。ファイアウォールは**プライベートネットワークのみ**許可してください。
- **更新・バックアップ：** 終了して新しい版へ上書きすれば OK。データはすべて `data/` にまとまっており、コピーするだけでバックアップや移行ができます。アンインストール時も `data/` と `logs/` は保持されます。

</details>

---

## プライバシーと安全な利用

- **ゼロクラウド・テレメトリなし：** デフォルトは `127.0.0.1` のみ。自動更新確認や統計送信は行いません。
- **常時有効な未成年保護ガード：** 適法かつ同意のもとで成人が所有する個人コレクションのみを対象とし、インデックス時に自動で検査・除外します。
- **センシティブな機能は初期オフ：** 顔クラスタリングと露出フィルターは設定で有効化するまでダウンロードされません。
- **Issue 報告のお願い：** 個人写真や露骨な画像は添付せず、**設定 › 詳細設定 › システム診断** のテキスト報告をご利用ください。

---

## 今後のロードマップ

- [ ] **macOS（Apple Silicon）および Linux** ワンクリック起動・配布パッケージ
- [ ] **Winget / Scoop** 対応
- [ ] **Windows コードサイニング署名**
- [ ] **オプション Docker イメージ**（NAS・自宅サーバー向け）

ご要望は [Issues](https://github.com/fine-drizzle/ownlens/issues) までお気軽にどうぞ。

---

## 技術仕様とモデルライセンス

このリポジトリには**モデルの重みファイル自体は含まれていません**。各モデルは機能を有効化した際にオンデマンドで取得され、利用にあたっては各モデルの元ライセンスが適用されます。取得元 URL と SHA-256 ハッシュの一覧は [`docs/MODEL-LICENSES.md`](docs/MODEL-LICENSES.md) に記載しています。

| 使用モデル | 役割 | ライセンス | 初期状態 |
|---|---|---|---|
| SigLIP2 / OpenCLIP / DINOv2 | 多言語セマンティック検索・視覚類似検索 | Apache-2.0 / MIT | オン |
| RTMPose + YOLOX (MMPose) | 姿勢推定・ポーズ類似軸 | Apache-2.0（YOLOX 検出器は非商用 Human-Art で学習） | オン |
| SigLIP2 年齢分類器、YuNet | 常時有効な未成年保護ガード | Apache-2.0 / MIT | 常時オン |
| SAM 2.1 | 人物シルエット切り出し・人物を除いた背景比較 | Apache-2.0 | オフ |
| PP-OCRv6 | 画像内テキスト認識（日・中・英） | Apache-2.0 | オフ |
| InsightFace `buffalo_l` | 顔クラスタリング・人物絞り込み | **非商用研究目的のみ** | オフ |
| NudeNet 640m | オプションのセーフ表示／露出フィルター | **AGPL-3.0** | オフ |

<details>
<summary>アーキテクチャ概要と起動用環境変数（クリックして展開）</summary>

- **バックエンド：** FastAPI（`app/`）、SQLite、NumPy `float32` ベクトル検索、scikit-learn ロジスティック回帰分類器、永続バックグラウンドジョブキュー。
- **フロントエンド：** 素の React + [htm](https://github.com/developit/htm)（ビルド工程なし、`static/vendor/` に依存ファイルとフォントを同梱）。
- **推論ランタイム：** PyTorch および ONNX Runtime（CPU / CUDA 自動切り替え、外部 ONNX ファイルは SHA-256 検証付き）。

詳しくは [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、[`docs/POSE-SIMILARITY.md`](docs/POSE-SIMILARITY.md)、[`docs/I18N.md`](docs/I18N.md)、[ドキュメント一覧](docs/README.md) を参照してください。

| 環境変数 | 初期値 | 内容 |
|---|---|---|
| `LIS_DATA_DIR` | `./data` | DB・サムネイル・取得済みモデルの保存先 |
| `LIS_CLIP_MODEL` | `ViT-B-16-SigLIP2` | 初期セマンティック検索モデルの構成 |
| `LIS_CLIP_PRETRAINED` | `webli` | 初期セマンティック検索の重みタグ |
| `LIS_VISUAL_MODEL` | `dinov2-base` | 初期の視覚類似モデル |

</details>

---

## コントリビュート・ライセンス

- **診断と解決：** **設定 › 詳細設定 › システム診断** または [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
- **コントリビュート：** [CONTRIBUTING.md](CONTRIBUTING.md) と[行動規範](CODE_OF_CONDUCT.md)
- **セキュリティ報告：** [SECURITY.md](SECURITY.md)
- **ライセンス：** Apache-2.0（[`LICENSE`](LICENSE) および [`NOTICE`](NOTICE)）
