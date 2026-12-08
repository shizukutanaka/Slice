# Phase 完了基準（定量化版）

「完成度」を感覚でなく**検証可能な条件の充足率**で定義する。
各条件はモジュールの存在・テスト・コマンド実行で確認できる。

検証方法: `python3 -m unittest discover -s tests`（全テスト）と
`python3 -m slice.bench`（精度・速度の回帰ゲート）が基本ゲート。
個別条件は右欄の確認法で点検する。

各表の「済」だけを達成条件として数える。「一部」と「未」は分母にだけ
含める。各 Phase と全体の割合は整数に丸め、表との整合性は
`python3 -m unittest tests.test_phases` で確認できる。

## Phase 1 — 基礎エンジン（10/10 = 100%）

| # | 条件 | 確認 | 状態 |
|---|---|---|---|
| 1 | PNG/BMPを標準ライブラリでデコード | `bitmap.py`, tests/test_bitmap | 済 |
| 2 | 人物シルエット→関節推定 | `pose.py` HeuristicPoseEstimator | 済 |
| 3 | Jointに observed/predicted + confidence + basis | `skeleton.py` | 済 |
| 4 | 欠損を対称+プライアで補完 | `predict.py` | 済 |
| 5 | 比率解析（頭身/四肢/重心/対称） | `ratio.py` | 済 |
| 6 | Knowledge JSON 構築・検証・ストア | `knowledge.py` | 済 |
| 7 | 骨格オーバーレイ描画 | `render.py` | 済 |
| 8 | CLI（analyze/serve/list） | `python3 -m slice --help` | 済 |
| 9 | REST + ビューア | `rest.py`, `viewer.html` | 済 |
| 10 | 自動テストと回帰ゲート | `python3 -m slice.bench` | 済 |

## Phase 2 — 解析の深化（12/14 = 86%）

| # | 条件 | 確認 | 状態 |
|---|---|---|---|
| 1 | 複数人体モデル + 切替 | `anatomy.py`, `--model` | 済 |
| 2 | 姿勢分類 | `classify.py` | 済 |
| 3 | OpenPose式場（heatmap/paf） | `heatmap.py`, `paf.py` | 済 |
| 4 | スタイル推定 | `style.py` | 済 |
| 5 | 時系列（motion/smooth/track） | `motion.py`、`smooth.py`、`slice track` | 済（単一人物の位置による追跡） |
| 6 | 評価ハーネス + OKS | `evaluate.py`, `oks.py` | 済 |
| 7 | 意味レイヤの拡充（角度/バランス/歩行/ジェスチャ等） | `angles.py`他~20層 | 済 |
| 8 | データセット管理（export/bundle/dedup/diff/stats） | 該当モジュール | 済 |
| 9 | 実画像フィクスチャ | [同梱の実写正解データで評価](BENCHMARK.md#benchmark-the-bundled-annotated-photographs) | 一部（宇宙服の実写 2 枚を同梱） |
| 10 | CI | [GitHub Actions](../.github/workflows/test.yml)（Python 3.11・3.12） | 済 |
| 11 | 複数人検出 | `analyze_multi`、`analyze --split-touching` | 一部（接触分離は推定） |
| 12 | 部分人体診断 | Knowledge JSON の `analysis.framefit` / `analysis.occlusion` | 済（切り取り判定は推定） |
| 13 | スキーマv1.1（analysis拡張） | `pipeline.analyze`、`knowledge.SCHEMAS` | 済（関節 state は observed / predicted のみ） |
| 14 | REST認証 | `serve(token=)`、[`tests.test_restauth`](../tests/test_restauth.py) | 済 |

## Phase 3 — 3D人体（9/10 = 90%）

| # | 条件 | 確認 | 状態 |
|---|---|---|---|
| 1 | 擬似3Dリフト | `lift.py` | 済 |
| 2 | 骨ツリー/リグ定義 | `rig.py` | 済 |
| 3 | 体格間リターゲット | `retarget.py` | 済 |
| 4 | 標準形式エクスポート | `bvh.py`, `gltf.py`, `coco.py` | 済 |
| 5 | SMPL対応表 | [関節マッピングと未対応関節](SMPL.md#関節マッピング) | 済 |
| 6 | IK solver | `ik.py` | 済 |
| 7 | 真の深度推定（単眼3D） | `depth.py`（`DepthEstimator` ポート + 幾何短縮推定）、`tests/test_depth.py` | 済（幾何推定; 学習系はポート差し替え可） |
| 8 | SMPL θ/β フィッティング | `smpl.py`（SMPL-24 FK + 10D β / 72D θ フィット）、`tests/test_smpl.py` | 済（中立モデル; 外部SMPLテンプレート読込対応） |
| 9 | メッシュ/スキニング出力 | `mesh.py`（4ボーンLBSスキニング glTF 2.0 / OBJ）、`tests/test_mesh.py` | 済 |
| 9a | 神経サロゲート軟体物理 | `softbody.py`（体積保存つき高速化神経サロゲート変調 mass-spring、PCA圧縮 glTF morph animation）、`tests/test_softbody.py` | 済（決定的プライア同梱; 外部校正モデルを全interfaceで差替・provenance/fingerprint開示・検証付き学習CLI/REST・viewer custom model train/upload・closed-surface volume preservation） |
| 10 | Blender/Unity実連携 | [実ツールでの glTF・BVH 読み込み検証](SMPL.md#blender-での読み込み検証) | 一部（Blender 検証済み、Unity 未検証） |

## 総合スコアの計算

```
完成度 = (達成条件数 / 全条件数) × 100
       = 31/34 ≈ 91%
```

Phase 3 が最重量級（真の3D化）であり、単純平均では
「97%」のような体感値はでない — 項目は粒度が違うため
この表は**進捗の構造**を示すものであって絶対尺度ではない。

## 残りの主要ギャップ（第一原理順）

1. **実写対応** — 同梱の実写フィクスチャは宇宙服の写真 2 枚のみ。
   多様な背景・服装・姿勢の精度は未検証（AUDIT P0-4/P1-12）
2. **複数人** — top-K前景成分を複数Skeleton化。接触分離は
   オプションの推定で、重なりのある人物の検出は保証しない
3. **学習系深度・公式SMPLアセット** — `DepthEstimator` ポートと
   外部テンプレート読込口は実装済みだが、学習済み深度モデルや
   ライセンス付き公式SMPL `.pkl` の実接続は未同梱
4. **Unity 実連携** — Blender での glTF/BVH 読み込みは検証済みだが、
   Unity Editor での読み込みは未検証
