# SMPL / SMPL-X 対応表（Phase 3 設計図）

Sliceの関節語彙を SMPL（24 joints）/ SMPL-X に写す対応表。
Phase 3 の目標「3D人体モデルへの接続」は、まずこの写像が正確
であることにかかっている。未対応関節は推測せず明示する。

## 関節マッピング

| Slice joint | SMPL index | SMPL name | 備考 |
|---|---|---|---|
| pelvis | 0 | pelvis | ルート一致 |
| hip_l | 1 | left_hip | |
| hip_r | 2 | right_hip | |
| spine | 3 | spine1 | SMPLのspineは3分割; Sliceは1点 |
| knee_l | 4 | left_knee | |
| knee_r | 5 | right_knee | |
| chest | 9 | spine3 | Slice"chest"≒SMPL spine3（上胸椎） |
| neck | 12 | neck | |
| head | 15 | head | SMPL headは頭頂ではなく顎基部寄り |
| shoulder_l | 16 | left_shoulder | SMPLは鎖骨基部 |
| shoulder_r | 17 | right_shoulder | |
| elbow_l | 18 | left_elbow | |
| elbow_r | 19 | right_elbow | |
| wrist_l | 20 | left_wrist | |
| wrist_r | 21 | right_wrist | |
| ankle_l | 7 | left_ankle | |
| ankle_r | 8 | right_ankle | |
| foot_l | 10 | left_foot | SMPL foot=足先（つま先） |
| foot_r | 11 | right_foot | |

## Sliceに無いSMPL関節（推測しない）

| SMPL index | name | 補完方針 |
|---|---|---|
| 6 | spine2 | chest–pelvis間を補間可能（predicted） |
| 13,14 | left/right_collar | neck–shoulder間補間 |
| 22,23 | left/right_hand | wrist先端にobserved無し |
|  | eyes/ears (SMPL-X) | 顔情報はSliceの関節語彙外 |
|  | fingers (SMPL-X) | Phase 3後期の拡張ランドマーク待ち |

## 座標系の差異（最重要）

| | Slice | SMPL |
|---|---|---|
| 空間 | 2D画像 px | 3Dメートル空間 |
| y軸 | **下向き**（画像座標） | **上向き**（世界座標） |
| 基準 | 画像左上原点 | pelvisルート相対 |
| 深度 | 無し（`lift`が擬似z推定） | 完全な3D |

変換パイプライン（既存モジュールで構成済み）:

```
Skeleton --(lift: 擬似z推定)--> 深度の診断
  |------(rig: 骨ツリー/長さ/方向)--> リグ定義
  `------(retarget: 別の体格に姿勢を移す)--> 推定骨格
               |------(gltf)--> glTFノード階層
               `------(bvh)--> BVH単一フレーム
```

`python3 examples/demo_3d.py [出力先]` は合成画像から推定・リグ化・
リターゲットを行い、再構成した骨格を `figure.bvh` と `figure.gltf` に出力する。
推定関節は `figure.bvh.json` と glTF のノード `extras` で確認できる。
両形式の出力は平面（Z=0）で、デモ中の `lift` は診断のみ。

### Blender での読み込み検証

デモで生成した `figure.gltf` は Blender の **File → Import → glTF 2.0**
で開ける。関節は親子関係を持つ Empty として読み込まれ、Custom
Properties に `state`、`confidence`、`basis` が残る。
Blender は glTF の Y-up を Z-up に変換するため、平面は Blender では
XZ 平面になる。メッシュ、Armature、アニメーションは含まない。

デモの `figure.bvh` は **File → Import → Motion Capture (.bvh)** から、
**Target: Armature / Forward: Z Forward / Up: -Y Up** で読み込める。
画像の Y-down 座標が Z-up に変換され、XZ 平面上の Armature と
1 フレームのアクションになる。既定の Y Up では上下が逆になる。
終端のオフセットは長さ 0 のため Blender は警告するが、終端の関節位置は
保持される。BVH には推定の由来を格納できないため、別ファイルの
`figure.bvh.json` を参照する。

Blender 4.5.4 LTS で動作確認済み。インポートを再検証するには、
Blender 実行ファイルを `PATH` に置くか `BLENDER_BIN` で指定し、
リポジトリのルートで次を実行する。

```bash
python3 -m unittest tests.test_demo3d -v
```

実際の glTF / BVH インポーターをヘッドレスで起動し、全関節の階層と
変換後の座標に加え、glTF の推定の由来と BVH のフレーム範囲を照合する。
Blender が見つからない場合はインポートテスト 2 件をスキップする。
Unity での読み込みは未検証。

## SMPL化の実装状況

1. **単眼3D深度推定（`slice/depth.py`）** — `DepthEstimator` ポートと
   Taylor (2000) の幾何短縮（foreshortening）に基づく `GeometricDepthEstimator` を実装済み。
   すべての `z` に `z_state: "predicted"`・`z_basis`・`z_uncertainty_px`・`sign_ambiguous` を付与する。
2. **β（形状）・θ（ポーズ）フィッティング（`slice/smpl.py`）** — SMPL-24 運動学木、
   Rodrigues 順運動学、10次元 β 形状基底、および解析的初期化＋減衰座標降下による
   72次元 θ（`global_orient` + `body_pose`）最適化を実装済み。
   外部 SMPL テンプレート JSON は `smpl.load_template()` / `--template` で差し替え可能。
3. **スキニング済みメッシュ出力（`slice/mesh.py`）** — 4ボーン LBS 重み
   （`JOINTS_0` / `WEIGHTS_0`）と `inverseBindMatrices` を持つ自己完結 glTF 2.0 / バイナリ GLB と
   ポーズ済み Wavefront OBJ を出力可能。外部6890頂点SMPLメッシュ JSON は
   `mesh.load_mesh_template()` / `--mesh-template` で読み込み可能。
4. **複数フレーム 3D アニメーション（`slice/anim3d.py`）** — 複数枚の骨格列から
   中央値コンセンサス β と時間平滑化 θ/平行移動を求め、`animations[0]` 付きの
   スキニング済み GLB/glTF 2.0 および複数フレーム 3D BVH（ZXY オイラー角）を出力可能。
   Blender 5.3.0 ヘッドレスでアニメーション付き GLB と 3D BVH の読み込み・フレーム間移動を検証済み。
5. **神経サロゲート軟体物理（`slice/softbody.py`）** — LBS メッシュ頂点を質点化し、
   メッシュ辺バネ・重力・床接触・骨格アンカー・閉曲面体積保存制約を持つ soft-body solver と、
   ひずみ/速度/部位特徴から stiffness・damping・inertia を変調する小さな
   ニューラルネットワークを実装。静的メッシュは glTF morph target、
   アニメーションは morph `weights` トラックとして出力できる。長尺アニメーションは
   フレーム別ターゲット列を uncentered PCA basis と係数ウェイトへ圧縮し、
   GLB サイズと誤差を `morph_compression` メタデータで開示する。
   詳細は `docs/SOFTBODY.md`。
6. **Unity Humanoid ブリッジ（`slice/unity.py`）** — SMPL-24 から Unity `HumanTrait.BoneName`
   （22 ボーン）への対応表、Z反転座標変換、`HumanDescription` JSON、および
   `Editor/SliceHumanoidPostprocessor.cs`（`AssetPostprocessor`）を含む Unity 向けパッケージを出力可能。
   C# スクリプトは `dotnet` でコンパイル検証済みだが、Unity Editor 実機ランタイムでの読み込みは未検証。
7. **CLI** — `python3 -m slice depth <img.png>` / `python3 -m slice smpl <img.png>` /
   `python3 -m slice mesh <img.png> --format glb -o body.glb` /
   `python3 -m slice anim3d f1.png f2.png -o motion.glb` /
   `python3 -m slice unity f1.png f2.png -o unity_pkg/` で実行できる。

## 正直さ契約の継承

3D化しても誠実性契約は維持する: SMPL推定のθ/βは全て
`state:"predicted"`、`lift`の擬似zは`basis`に推定根拠を
記録する。観測できない深度を「観測した」ことにしない。
