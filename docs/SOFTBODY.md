# Neural Surrogate Soft-Body Physics

`slice/softbody.py` は SMPL-24 メッシュの剛体スキニングの上に、予測的な
軟組織ダイナミクスを重ねる。正しい名称は neural surrogate soft-body physics
（神経サロゲート軟体物理）である。小さなニューラルネットワークは実測物理そのものではなく、
構成則応答を近似する surrogate として使う。目的は観測の再構成ではなく、静止画・動画から
作った 3D メッシュに、重力・加速度へ自然に応答する柔らかい表面を与えることだ。
`POST /softbody`・`slice.softbody/1.0` のような短い interface identifier は残し、
ユーザーが見る morph target・report artifact・viewer/docs の機能名は surrogate へ揃える。

## 構成

1. **質点系** — メッシュ頂点を質点、メッシュ辺を粘弾性バネとして扱う。
2. **解剖学的アンカー** — 各頂点の Linear Blend Skinning 位置へ引き戻す。
   骨格に固定された肉そのものではなく、その周囲で有限変形する組織を表す。
3. **神経サロゲート構成モデル** — 6入力→8隠れユニット→3出力の小さな MLP が、
   局所ひずみ・ひずみ速度・速度・アンカー変位・高さ・末端部位度から
   stiffness / damping / inertia のスケールを非線形に変調する。
4. **体積保存** — 閉じた triangle mesh の signed volume と、その厳密な頂点勾配から
   最小ノルム positional projection を各時間刻みで適用する。辺バネだけでは表面が
   体積を失って潰れるため、生体組織に近い非圧縮性を global constraint として近似する。
   初期アンカー姿勢の体積を target とし、既定 `volume_preservation=1.0` では長尺クリップでも
   体積誤差をほぼ 0 に保つ。`0` で無効化でき、開いた mesh や面の向きが矛盾した mesh では自動的に無効になる。
   内圧・組織内流動を解くものではなく、surface-only の近似である。
5. **時間積分** — semi-implicit Euler。床非侵入、摩擦減衰、最大変位制約を持つ。
6. **glTF 出力** — 変位を逆スキニングして bind/rest 空間の morph target に変換する。
   静的メッシュでは `NeuralSurrogateSoftBody` ターゲットに重み 1 を設定し、
   アニメーションでは morph 変位を `weights` トラックで時間補間する。
7. **適応 morph basis** — 長いアニメーションではフレーム別ターゲット列を、
   中心化しない PCA（deflated power iteration）による少数の直行基底へ圧縮する。
   これにより GLB の頂点アニメーションペイロードを大幅に減らし、誤差は
   `morph_compression` report に max/mean の絶対誤差メートルで開示する。
   basis上限内で既定の Frobenius 誤差 0.5% を満たせない場合は圧縮せず、
   exact target へ自動で戻る。

入力特徴と出力名は `slice.softbody.INPUT_NAMES` / `OUTPUT_NAMES` に固定されている。
同梱ネットワークは人体組織の実測で学習したものではなく、決定的な構成プライアである。
校正データがある場合は `NeuralConstitutiveModel.train()` で教師あり学習できる。
外部モデル JSON は `NeuralConstitutiveModel.load()` または CLI `--neural-model` で読み込める。
JSON には任意で `provenance` 文字列を入れられる。export artifact の `neural_model` report は
実際に使われた重みの SHA-256 fingerprint と provenance を開示する。外部重みを同梱プライアと
偽って表示することはなく、provenance が無い外部重みは unspecified として明示される。

## 校正モデルの学習 CLI / REST

校正サンプルがある場合は `softbody-train` が Python コードなしで検証付きの
custom model JSON を作る。入力は `slice.neural-constitutive-samples/1.0` JSONである。

```json
{
  "schema": "slice.neural-constitutive-samples/1.0",
  "provenance": "laboratory indentation fixture 2026-12-07",
  "samples": [
    {
      "input": [0.1, 0.2, 0.05, 0.1, 0.5, 0.2],
      "target": [1.0, 0.95, 1.05]
    }
  ]
}
```

`input` の順序は `INPUT_NAMES` と同じで、solver 内部の正規化済み値である:
anchor displacement は `min(2.5, offset_m * 20)`、speed は `min(2.5, speed_m_s * 0.8)`、
mean absolute strain は `min(2.5, strain * 18)`、mean absolute strain rate は
`min(2.5, rate_per_s * 0.15)`、height fraction と extremity weight は 0..1 である。
`target` は `OUTPUT_NAMES` 順の倍率で、到達可能範囲は stiffness/inertia が0.55..1.25、
damping が0.60..1.20である。範囲外・非有限値・形状不正なサンプルは学習前に拒否する。

```bash
python3 -m slice softbody-train samples.json -o calibrated.json \
  --epochs 200 --learning-rate 0.02 --validation-fraction 0.2
python3 -m slice mesh person.png --softbody --neural-model calibrated.json --format glb -o body.glb
```

stdout の training report は train/validation loss、sample 数、seed、base/final fingerprint を示す。
同じ train/validation 指標は trained model JSON の `training` object にも残り、重みだけでなく
校正品質を後から監査できる（`NeuralConstitutiveModel.from_dict()` はこの監査 metadata を無視し、
重み・provenance だけを読む）。`--base-model existing.json` で既存モデルから継続学習できる。
`--sample-provenance` は sample JSON の provenance を上書きし、trained model JSON と後続 artifact の
provenance に残る。validation loss が増えた場合は warning を出すが、採用可否は利用者の校正データ品質に依存する。

REST では同じ学習 workflow を `POST /softbody-train` に sample JSON body として実行できる。
応答はそのまま `--neural-model` / `neural_model` / viewer upload に使える trained model JSON で、
train/validation loss・base/final fingerprint・warning を `training` object に保持する。

```bash
curl -X POST --data-binary @samples.json \
  'http://127.0.0.1:8000/softbody-train?epochs=200&learning_rate=0.02&validation_fraction=0.2&sample_name=samples.json' \
  -o calibrated.json
```

query parameter は CLI と同じ `epochs` / `learning_rate` / `seed` / `validation_fraction` /
`sample_provenance` に加え、継続学習用の URL-encoded `base_model` JSON を受け付ける。
REST の上限は 100000 samples・2000000 sample-epochs・5000 epochs で、超過時は学習前に 400 を返す。
viewer の「校正 samples JSON」に同じ JSON を選択すると、この endpoint で学習し、現在の custom model があれば
`base_model` として継続学習する。成功した model は自動で preview/download に適用され、「model JSONを保存」から
`calibrated.json` として保存できる。

## API

```python
from slice import mesh, smpl, softbody

fit = smpl.fit(skeleton)
sb = softbody.simulate_mesh(fit, settle_seconds=0.28)  # volume_preservation=1.0 が既定

# glTF / GLB: bind 空間 morph target として埋め込む
gltf_text = mesh.export_skinned_gltf(
    fit,
    extra_morph_targets=[{
        "name": "NeuralSurrogateSoftBody",
        "deltas": sb["rest_deltas"],
        "weight": 1.0,
    }],
    softbody_report=softbody.compact_report(sb),
)

# OBJ / JSON preview: 変形後の頂点を直接使う
obj_text = mesh.export_obj(fit, softbody_result=sb)
```

複数フレームでは `softbody.simulate_clip(clip)` が粒子状態をフレーム間で引き継ぐ。
したがって骨格加速度に対する遅れ・追い越し・減衰する揺れが出る。
`anim3d.export_animated_gltf(clip, softbody_result=sb_clip)` は各フレームの
`rest_deltas` を morph target にし、`weights` アニメーションで時間補間する。
フレーム数が `softbody_basis`（既定12）を超える長いクリップでは、品質目標を満たす範囲で
フレーム変位列を直行する `SoftBodyBasis0..N` morph target とフレームごとの係数ウェイトへ圧縮する。
短いクリップ、圧縮が有益でない場合、品質目標を満たせない場合はフレーム数と同じ exact target を保持し、
`softbody_basis=0` でも圧縮を無効化できる。

## CLI

```bash
# 詳細なシミュレーション JSON
python3 -m slice softbody person.png -o softbody.json

# 静的メッシュに適用（glTF/GLB は morph target、OBJ はベイク）
python3 -m slice mesh person.png --softbody --format glb -o body.glb

# 連続した軟体アニメーション
python3 -m slice anim3d f1.png f2.png f3.png --softbody --format glb -o motion.glb
# 長いクリップの morph payload を basis 8 まで圧縮（既定12、0 は exact）
python3 -m slice anim3d f*.png --softbody --softbody-basis 8 --format glb -o motion.glb

# 複数人シーン / VRM / Unity パッケージ
python3 -m slice scene3d group.png --softbody --format glb -o scene.glb
python3 -m slice vrm person.png --softbody -o avatar.vrm
python3 -m slice unity person.png --softbody -o unity_pkg/

# mesh / anim3d / scene3d / vrm / unity でも同じ外部モデルを使える
python3 -m slice mesh person.png --softbody --neural-model calibrated.json --format glb -o body.glb
python3 -m slice anim3d f*.png --softbody --neural-model calibrated.json --format glb -o motion.glb
```

## REST / ビューア

| 追加インターフェース | 効果 |
|---|---|
| `POST /softbody?settle=0.28` | 静的シミュレーション JSON を返す |
| `POST /mesh?...&softbody=1` | JSON 頂点・OBJ 頂点・glTF/GLB morph target に適用 |
| `POST /anim3d?...&softbody=1&softbody_basis=12` | JSON フレーム頂点と glTF/GLB morph-weight アニメーションに適用。長尺 glTF/GLB は basis圧縮、JSON は exact |
| `POST /scene3d?...&softbody=1&softbody_basis=12` | 複数人メッシュごとの morph target / OBJ / JSON 頂点に適用。長尺 animated scene は basis圧縮 |
| `POST /vrm?...&softbody=1` | VRM avatar に `NeuralSurrogateSoftBody` morph target を追加 |
| `POST /unity?...&softbody=1&softbody_basis=12` | Unity package の GLB/OBJ に適用し `neural_surrogate_softbody.json` を同梱 |
| `POST /softbody-train` | 校正 samples JSON body から検証指標付き trained model JSON を返す。`base_model` で継続学習 |
| ビューア「神経サロゲート軟体物理」 | 3D プレビューと GLB/glTF/OBJ/VRM/Unity/animation download に適用。校正 neural model JSON をアップロード、または samples JSON からブラウザ内で学習した model を全 soft-body request に使い、保存できる |

REST でも同じモデルを `neural_model` query parameter に URL-encoded JSON として渡せる。
これは `/softbody`・`/mesh`・`/anim3d`・`/scene3d`・`/vrm`・`/unity` の soft-body 経路で共通である。
Python クライアント例: `urllib.parse.quote(json.dumps(model_json, separators=(",", ":")), safe="")`。
複数人 scene glTF/GLB では `asset.extras.neural_surrogate_softbody` に人物ごとの report を保持し、
アニメーション・VRM・Unity でも同じ fingerprint/provenance を確認できる。

## 誠実性契約

すべての出力は `state: "predicted"`。これは被写体の軟組織を計測したものではなく、
SMPL メッシュ・重力・骨格運動から予測した視覚的な変形である。`diagnostics` の
max/mean displacement と speed を確認し、用途に合わない大きさであれば採用しないこと。
床面は計測された床ではない。既定では初期フレームの最下端を床平面とみなし、
metric scene や foot-lock 平面が分かる経路ではその平面を明示できる。
接触はいずれも実測ではない。

## 数値上の注意

- 既定の質点・バネ係数は安定性と cm 未満〜数 cm 程度の見た目の変形を優先する。
- 時間刻みは常に 1/240s 以下へ自動細分化される。`substeps_per_frame` は最小分割数で、大きな加速や長いアニメーションでは増やす。
- solver report の `target_volume_m3`・`volume_constraint`・`final_volume_error_percent`（動画は frame diagnostics の `volume_error_percent` と summary の `max_abs_volume_error_percent`）で体積保存を監査できる。projection は厳密な体積勾配を使うが、hard anchor/床制約との両立のため誤差は厳密な 0 を保証しない。
- solver hot loop は dependency-free のまま、MLP 推論の固定幅展開、force buffer 再利用、静止アンカー時の rest length 再利用で高速化されている。体積投影は体積と勾配の1パス計算で、20フレーム fixture でも有限・決定的であることを検証している。
- アニメーション morph compression は既定で有効だが近似である。`morph_compression` の
  `relative_error_target` / `relative_frobenius_error`、`mean_absolute_error_m`、`max_absolute_error_m`、
  `scalar_compression_ratio` を確認し、厳密なフレーム別変位が必要なら basis 0 を使う。
- morph target は重み付き回転ブレンドの逆行列で bind 空間へ戻す。
  通常の LBS 重みでは近似誤差は小さいが、相反する回転を強く混ぜる外部メッシュでは
  逆行列が特異に近づき得る。その場合は変位を 0 に落とし、捏造した変形を出さない。
- BVH は骨格アニメーション形式、VRMA は VRM humanoid bone retarget 形式であり、
  いずれも頂点変形を保持しない。soft-body 変形は glTF / GLB / OBJ / JSON、
  および morph target を保持する VRM / Unity 資産に限られる。
