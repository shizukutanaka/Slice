# Slice

## English

Slice is a human-understanding engine. It reads a person image or
illustration as a stick figure, estimates the full body from a statistical
anatomy model, and stores the result as reusable 2D/3D knowledge.

All projects at a glance: [Project Portal](https://muse.ai/s/project-portal-bf6avrxu7xyfxl/6PgvpkK4Nn1DPotxc3edgYXaYZgDC5_LeWpXkf1wsrg)

It is not an AI that "looks at images" — it is an AI that understands the
human body. The image can be discarded; **only the Knowledge JSON remains.**

> Results are *inferences* from an anatomical model, not identifications of
> the subject. Every joint is separated into `observed` and `predicted`,
> each with a confidence score from 0 to 1.

### Install

No dependencies. Slice runs on the Python 3.11+ standard library only.

From a GitHub Release (no clone needed) — download the wheel from the
[Releases page](https://github.com/shizukutanaka/Slice/releases) and install
the file:

```bash
pip install slice-0.1.0-py3-none-any.whl
# or directly:
pip install https://github.com/shizukutanaka/Slice/releases/download/v0.1.0/slice-0.1.0-py3-none-any.whl
```

Note: the name `slice` on PyPI belongs to a different project, so this
software is distributed as a wheel attached to GitHub Releases, not via PyPI.

Or from source:

```bash
git clone https://github.com/shizukutanaka/Slice.git
cd Slice
pip install .
```

JPEG / WebP input requires Pillow; PNG / BMP work with the standard
library alone.

### Basic usage

```bash
# Analyze an image and print Knowledge JSON
python3 -m slice analyze person.png -o knowledge.json
# (after `pip install .`, the `slice` command does the same:)
slice analyze person.png -o knowledge.json

# Also draw a skeleton overlay (blue = observed / orange = predicted)
python3 -m slice analyze person.png --overlay overlay.png

# Choose a body model (adult / child / deformed)
python3 -m slice analyze person.png --model deformed

# Try to separate touching silhouettes; output a Knowledge JSON array
python3 -m slice analyze group.png --split-touching

# Link one silhouette across frames in the order given
python3 -m slice track frame001.png frame002.png frame003.png

# Local web viewer (drag & drop to analyze)
python3 -m slice serve --port 8000
# -> http://127.0.0.1:8000

# Predictive volume-preserving neural surrogate soft-body deformation (glTF/GLB morph target)
python3 -m slice mesh person.png --softbody --format glb -o body.glb
python3 -m slice softbody person.png -o softbody.json
python3 -m slice scene3d group.png --softbody --format glb -o scene.glb
python3 -m slice vrm person.png --softbody -o avatar.vrm
# A calibrated constitutive model can replace the bundled prior end to end:
# --neural-model calibrated.json (mesh/anim3d/scene3d/vrm/unity/softbody)
# Train calibrated.json from validated JSON samples:
python3 -m slice softbody-train samples.json -o calibrated.json
# The local viewer can train samples.json, upload calibrated.json, save the model,
# and use it for soft-body previews/downloads.
# Animated soft-body GLBs compress long morph-target sequences by default;
# use --softbody-basis 0 for exact one-target-per-frame output.
```

Pipeline: Import → Pose (silhouette estimation) → Skeleton →
Prediction (missing joints completed from symmetry and priors) →
Ratio / pose classification → Knowledge (`slice.knowledge/v1.1` JSON) → Export.

The Knowledge JSON format is a fixed spec — fields, compatibility
promise and validation rules: `docs/KNOWLEDGE_JSON.md`.
Check any document with `python3 -m slice validate <file.json>`.

In the web viewer, observed bones and joints use solid lines and filled
markers; estimated ones use dashed lines and hollow markers. A bone is
observed only when both endpoints are observed.

`slice track` expects same-size frames from a fixed camera and emits JSON
with one assignment per input (including empty frames) and a summary.
`--max-jump-torso` controls how far an anchor can move between assignments,
in torso lengths (default: 0.8). Track IDs are based on spatial continuity,
not identity verification; the command cannot distinguish simultaneous people.
Use `--match-proportions` to also reject links when shared observed bone
ratios differ beyond the `slice reid` default threshold (0.08 mean absolute
difference). With no shared observed ratios, the tracker uses distance
alone. Accepted links report `proportion_check` (ratio count and
difference, or `null` for the difference when nothing was compared).
Changes in viewpoint can change these ratios even for the same person.

---

人物画像・イラストを棒人間として捉え、統計的人体モデルに基づき全身を推定し、
2D/3Dの**知識**として保存する人体理解エンジン。

「画像を見るAI」ではなく「人体を理解するAI」。
画像は捨ててよい。**Knowledge JSON だけが残る。**

> [!IMPORTANT]
> 推定結果は解剖学モデルに基づく**推論**であり、被写体の断定ではない。
> 全関節は `observed`（観測）と `predicted`（推定）に分離され、
> 0〜1 の信頼度を持つ。UI・データ構造の両方でこの区別を保持する。

## セットアップ

依存なし。Python 3.11+ の標準ライブラリのみで動く。

GitHub Release から入手する場合（clone 不要）:
[Releases ページ](https://github.com/shizukutanaka/Slice/releases)から
wheel をダウンロードしてインストールする。

```bash
pip install slice-0.1.0-py3-none-any.whl
# または直接:
pip install https://github.com/shizukutanaka/Slice/releases/download/v0.1.0/slice-0.1.0-py3-none-any.whl
```

※ PyPI の `slice` は別プロジェクトの名前のため、本ソフトは PyPI ではなく
GitHub Release の wheel で配布している。

ソースから使う場合:

```bash
git clone https://github.com/shizukutanaka/Slice.git
cd Slice
python3 -m slice analyze <image.png>
```

JPEG / WebP は `Pillow` がある場合のみ対応（PNG / BMP は標準でOK）。

## 使い方

### CLI

```bash
# 解析して Knowledge JSON を出力
python3 -m slice analyze person.png -o knowledge.json

# 骨格オーバーレイPNGも描く（青=observed / 橙=predicted）
python3 -m slice analyze person.png --overlay overlay.png

# ファイルストアに保存
python3 -m slice analyze person.png --store knowledge/

# 人体モデル指定（adult / child / deformed）
python3 -m slice analyze person.png --model deformed

# 接触したシルエットの分離を試み、Knowledge JSON の配列を出力
python3 -m slice analyze group.png --split-touching
```

`--multi` は独立した前景成分を解析する。接触した成分も分けてみるには
`--split-touching`（Python API: `pipeline.analyze_multi(..., split_touching=True)`）
を使う。分割はヒューリスティックで、分離できない場合もある。
分割された領域は `people.state: "estimated"` で区別できる。

#### 解析結果を確認する

```bash
python3 -m slice analyze person.png -o knowledge.json --overlay overlay.png
python3 -m slice validate knowledge.json
```

1. `overlay.png` で骨格と画像の位置関係を確認する。
2. `knowledge.json` の `coverage` とトップレベルの `warnings` を確認する。
   個々の関節は `skeleton.joints` の `state`（観測か推定か）と
   `basis`（配置の根拠）を確認する。
3. 骨格が出なければ `analysis.detection_failure.reason` を参照する。
   例えば `no_foreground` は前景を抽出できなかったという意味で、
   人物がいないとは断定できない。画像端で切れている可能性は
   `analysis.framefit.possibly_truncated` が示す。

`validate` は文書形式の検査であり、関節位置の正しさは検査しない。
`analysis.audit.verdict` が `clean` でも、画像と骨格の照合は必要。
各フィールドの意味は [Knowledge JSON 仕様](docs/KNOWLEDGE_JSON.md) を参照。

複数の画像をまとめて保存するには、入力画像のあるディレクトリを指定する。

```bash
python3 -m slice batch images/ --store knowledge/
python3 -m slice list --store knowledge/
```

サブディレクトリも対象にするには `batch` に `--recursive` を付ける。
保存件数は解析結果の文書数であり、人物の検出成功数ではない。

### REST + ビューア

```bash
python3 -m slice serve --port 8000
# → http://127.0.0.1:8000 にドラッグ&ドロップで解析
```

| メソッド | パス | 説明 |
|---|---|---|
| GET | `/` | 2Dスケルトン＋3D SMPL-24 メッシュビューア（ドラッグ回転・GLB/glTF/OBJ 出力） |
| POST | `/analyze?model=&save=1` | 画像bytes → Knowledge JSON |
| POST | `/depth?model=&robust=1` | 画像bytes → 単眼3D深度 JSON（`state: predicted`） |
| POST | `/smpl?model=&robust=1` | 画像bytes → SMPL-24 θ/β フィット JSON（`state: predicted`） |
| POST | `/mesh?format=gltf\|glb\|obj\|json` | 画像bytes → 3D スキニングメッシュ（GLB/glTF/OBJ/ビューア用JSON） |
| POST | `/anim3d?format=glb\|gltf\|bvh\|json` | 複数フレームJSON → 3D アニメーション（GLB/glTF/3D BVH/ビューア用JSON） |
| POST | `/softbody` | 画像bytes → 体積保存つき神経サロゲート軟体物理シミュレーションJSON（`state: predicted`、外部モデルはURL-encoded `neural_model`） |
| POST | `/softbody-train` | 校正samples JSON → 検証指標付き trained neural constitutive model JSON（`base_model` で継続学習可） |
| POST | `/unity` | 画像bytes または 複数フレームJSON → Unity Humanoid パッケージ（`.zip`） |
| POST | `/scene3d?format=glb\|gltf\|obj\|json` | 画像bytes → 複数人 3D シーン統合出力（GLB/glTF/OBJ/ビューア用JSON） |
| GET | `/knowledge` | 保存済み一覧 |
| GET | `/knowledge/<id>` | 個別取得 |
| GET | `/overlay/<id>.png` | 骨格オーバーレイPNG |
| GET | `/health` | 生存確認 |
| GET | `/usage` | APIキーの当月利用量（キー認証時） |
| POST | `/audit` | 画像bytes → 品質監査JSON |

### 利用について

Slice は無料で提供しています。API の従量課金プランはありません。

なお、API キー認証（`--keys`）を使う場合、キー設定ファイルは機密情報として
アクセス制限し、Git へコミットしないでください。

## パイプライン

```
Import → Pose(シルエット推定) → Skeleton
       → Prediction(対称+プライアで欠損補完)
       → Ratio(頭身/肩幅/脚長/重心/対称性)
       → Pose Classification(立つ/座る/歩く/走る/寝る/しゃがむ)
       → Knowledge(slice.knowledge/v1.1 JSON) → Export
```

## モジュール

目的別に主要なモジュールを掲載する。すべてのファイルは [slice/](slice/) を参照。

**コア（画像→骨格→知識）**

| ファイル | 責務 |
|---|---|
| `slice/bitmap.py` | PNG/BMPデコード・PNGエンコード（stdlibのみ） |
| `slice/landmarks.py` | 関節語彙・骨格グラフ・左右ミラー |
| `slice/skeleton.py` | Joint/Skeletonモデル（state/basis/confidence） |
| `slice/pose.py` | PoseEstimatorポート + シルエットヒューリスティック |
| `slice/anatomy.py` | 統計的人体モデル（成人/子供/デフォルメ）+ 選択 |
| `slice/predict.py` | 欠損推定（対称ミラー → プライア配置） |
| `slice/knowledge.py` | Knowledge JSON 構築・検証・ファイルストア |
| `slice/pipeline.py` | CLI/REST共通の解析パイプライン |
| `slice/basis.py` | 関節の配置根拠を分類し、`analysis.joint_basis` に使う |
| `slice/rest.py` / `slice/viewer.html` / `slice/__main__.py` | REST API・ビューア・CLI |

**姿勢・形態の意味レイヤ（骨格ベース）**

`angles`（関節角度） `axis`（体軸PCA） `balance`（重心×支持多角形）
`classify`（姿勢分類） `contact`（自己接触） `dominance`（荷重優位側）
`dynamics`（運動含意） `framepos`（構図） `gait`（歩行位相）
`gesture`（ジェスチャ） `ground`（地面/接地） `handpos`（手の位置）
`horizon`（カメラロール） `limbs`（四肢長） `occlusion`（欠損理由）
`plumb`（鉛直整列） `reach`（リーチ包絡） `rom`（可動域監査）
`spine`（脊柱カーブ） `symmetry`（左右対称） `ratio`（比率）
`mass`（体重推定） `style`（スタイル推定）

**シルエット形状・前処理**

`contour`（輪郭） `distfield`（肢体太さ） `mask`（前景マスク）
`topology`（穴/位相） `autocrop`（クロップ提案） `crop` / `pad`
（画像変換） `mirror` / `mutate` / `norm`（座標・反転・変換）
`adapt` / `shadow` / `morph`（堅牢プロファイルの閾値選択・影除去・マスク補正）
`split`（接触した前景成分の分割）

**時系列・照合**

`motion`（フレーム間移動） `smooth`（軌跡平滑） `track`（単一人物のフレーム間追跡）
`reid`（観測した骨格比率の比較。本人確認ではない）
`compare`（ポーズ距離） `signature`（ポーズ指紋）

**評価・QA・データセット**

`evaluate`（正解フィクスチャ） `oks`（COCO類似度） `bench`（回帰ゲート）
`audit`（誠実性リント） `consistency`（骨格健全性） `stats`（死角集計）
`diff`（ドキュメント差分） `dedup`（近重複） `dataset` / `bundle`
（エクスポート/配布） `diag`（失敗診断）
`framefit`（画像端での切り取りの可能性）

**描画・出力**

`render`（PNGオーバーレイ） `svg`（ベクター） `ascii`（ターミナル）
`heatmap` / `paf`（OpenPose式場） `sheet`（コンタクトシート）
`describe`（自然言語説明）

**3D・外部形式**

`lift`（擬似3D） `depth`（単眼3D幾何深度推定・`DepthEstimator`ポート）
`smpl`（SMPL-24 θ/βフィッティング） `mesh`（4ボーンLBSスキニングメッシュ・glTF 2.0/GLB/OBJ出力）
`softbody`（神経サロゲート構成モデル付き体積保存質点-バネ軟組織物理・glTF morph target/圧縮basis） `softbody-train`（検証付き校正モデル学習・CLI/REST/viewer）
`anim3d`（複数フレーム3Dアニメーション・GLB/glTF/3D BVH出力） `unity`（Unity Humanoid対応表・C# AssetPostprocessor・パッケージ出力）
`rig`（骨ツリー） `retarget`（ポーズ転写）
`ik`（2-bone IK） `scale`（実寸換算） `bvh` / `gltf` / `coco`
（標準形式エクスポート） `sample`（部位色） `segment`（部位ラベル）

## テスト

```bash
python3 -m unittest discover -s tests
```

採用判断用ベンチマーク（入力種別ごとの成功率・精度・処理時間）は
`docs/BENCHMARK.md`。再現は `python3 benchmarks/run_benchmark.py`。

## 設計原則

- **Observed / Predicted の完全分離** — 推定は推定と名付ける
- **知識保存、画像は捨てられる** — Knowledge JSON が成果物
- **モデルは候補、断定ではない** — 人体モデル選択も confidence 付き推定
- **依存ゼロ** — 新しい推定器は `PoseEstimator` ポート実装として差し替え可能

## ロードマップ

- Phase 1（本リリース）: 単一画像→骨格推定→全身補完→比率→Knowledge JSON
- Phase 2: 複数モデル切替・姿勢分類・ヒートマップ・データセット管理
- Phase 3: 3D投影（SMPL等価モデル）・Rig・GLTF・Blender/Unity連携

詳細は `docs/` 参照。調査メモは `docs/RESEARCH.md`。
