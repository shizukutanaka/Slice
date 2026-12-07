"""Slice CLI.

    python -m slice analyze <image> [-o knowledge.json]
        [--model adult|child|deformed] [--robust] [--overlay out.png]
        [--store DIR]
    python -m slice batch <dir> --store DIR [--model M] [--robust] [-r]
    python -m slice track <frame> [<frame> ...] [--max-jump-torso N]
    python -m slice audit <image> [--model M] [--robust] [-o audit.json]
        — run every quality layer over one image and print a verdict
    python -m slice audit --store DIR  — audit the stored documents
          (honesty lint, near-duplicates, joint observed-rate)
    python -m slice calib
        — confidence calibration vs ground-truth fixtures
    python -m slice softbody-train samples.json -o calibrated.json
        — train a custom neural soft-body constitutive model
    python -m slice bias
        — per-joint systematic vs random error on fixtures
    python -m slice consistency <image> [--model M] [--robust]
        — skeleton plausibility audit (limb lengths, symmetry, frame)
    python -m slice batch <dir> --store DIR [--model M] [-r]
    python -m slice audit <image|dir> [--model M] [--robust] [-o audit.json]
        — run every quality layer over one image (or a directory)
          and print a verdict
    python -m slice serve [--port 8000] [--store DIR]
    python -m slice serve --keys keys.json
    python -m slice keys issue --keys keys.json --plan pro [--owner NAME]
    python -m slice keys usage --keys keys.json [--month YYYY-MM]
    python -m slice list [--store DIR]
    python -m slice modelchk <image>
        — chosen BODY_MODEL vs measured ratios
    python -m slice priorchk
        — audit the BODY_MODELS prior tables
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import os
import os
import sys
import time
from typing import Optional

from . import (__version__, bench, bitmap, calib, evaluate, knowledge,
               limbcov, pipeline, plans, render, rest, selfcheck, texture3d)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov,
               pipeline, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, compare, diff, evaluate,
               knowledge, limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, knowledge, lift,
               limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, ik, knowledge, limbcov,
               pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, diag, evaluate, knowledge,
               limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, contour, evaluate, knowledge,
               limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, distfield, evaluate, knowledge,
               limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, consistency, evaluate,
               knowledge, limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, gait, knowledge,
               limbcov, pipeline, render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov,
               pipeline, render, rest, selfcheck, storechk)
from . import (__version__, axis, bias, bitmap, calib, contact, dominance,
               evaluate, extjoints, framefit, ground, handpos, horizon,
               knowledge, limbcov, limbs, mass, mirror, pipeline, plumb, reach,
               render, rest, rom, selfcheck, storechk)
from . import (__version__, bitmap, knowledge, pipeline, priorchk,
               render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, priorchk, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, knowledge, pipeline, render, rest,
               mutate, selfcheck)
from . import (__version__, bitmap, knowledge, limbcov, mutate, pipeline,
               render, rest, selfcheck)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               mutate, pipeline, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               mask as _mask_mod, pipeline, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               people, pipeline, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, render, rest, sample, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               norm, pipeline, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, render, repro, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, render, rest, selfcheck, topology, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               modelchk, pipeline, ratio, render, rest, selfcheck, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, render, rest, selfcheck, stability, storechk)
from . import (__version__, bitmap, calib, evaluate, knowledge, limbcov, 
               pipeline, render, rest, rig, selfcheck, storechk)
from .anatomy import BODY_MODELS
from . import (oks)
from . import (balance, classify, contrad)
from . import (reid)
from . import (track)
from . import (describe)
from . import (autocrop, crop)
from . import (ascii, bvh, coco, gltf, heatmap, paf, svg)
from . import (evid)
from . import (imgqual)
from . import (human)
from . import (anim3d, depth, mesh, scene3d, smpl, softbody, unity, vrm, vrma)


def _morph_basis_count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if not 0 <= value <= 128:
        raise argparse.ArgumentTypeError("must be between 0 and 128")
    return value


def _cmd_analyze(a) -> int:
    with open(a.image, "rb") as f:
        raw = f.read()
    if a.multi or a.split_touching:
        return _cmd_analyze_multi(a, raw)
    try:
        doc = pipeline.analyze(raw, model=a.model, source_name=a.image,
                               robust=a.robust)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    out = pipeline.strip_runtime(doc)
    if a.store:
        kid = knowledge.KnowledgeStore(a.store).save(out)
        print(f"saved: {kid}", file=sys.stderr)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(text)
    if a.overlay:
        png = render.overlay_png(doc["_bitmap"], doc["_skeleton"])
        with open(a.overlay, "wb") as f:
            f.write(png)
        print(f"wrote {a.overlay}", file=sys.stderr)
    j = doc["skeleton"]["joints"]
    obs = sum(1 for v in j.values() if v["state"] == "observed")
    pred = sum(1 for v in j.values() if v["state"] == "predicted")
    pose_l = (doc.get("pose") or {}).get("label", "?")
    style_l = (doc.get("style") or {}).get("label", "?")
    bm = doc["skeleton"].get("body_model") or {}
    print(f"joints: {obs} observed / {pred} predicted", file=sys.stderr)
    print(f"pose: {pose_l} | style: {style_l} | model: "
          f"{bm.get('label', '?')} ({bm.get('state', '?')})",
          file=sys.stderr)
    warns = out.get("warnings") or []
    if warns:
        print("warnings: " + ", ".join(warns), file=sys.stderr)
    return 0


def _cmd_batch(a) -> int:
    """Analyze every image under a directory into a KnowledgeStore."""
    import os
    store = knowledge.KnowledgeStore(a.store)
    exts = (".png", ".bmp", ".jpg", ".jpeg", ".webp")
    paths = []
    if a.recursive:
        for root, _dirs, files in os.walk(a.dir):
            paths += [os.path.join(root, f) for f in files]
    else:
        paths = [os.path.join(a.dir, f) for f in os.listdir(a.dir)]
    paths = sorted(p for p in paths
                   if p.lower().endswith(exts))
    saved = failed = 0
    for p in paths:
        try:
            with open(p, "rb") as f:
                raw = f.read()
            doc = pipeline.analyze(raw, model=a.model, source_name=p,
                                   robust=a.robust)
            kid = store.save(pipeline.strip_runtime(doc))
            obs = doc["coverage"]["observed"]
            print(f"{p}: {kid} ({obs} observed)")
            saved += 1
        except (bitmap.UnsupportedFormat, OSError, ValueError) as e:
            print(f"{p}: FAILED {e}", file=sys.stderr)
            failed += 1
    print(f"batch: {saved} saved, {failed} failed "
          f"({len(paths)} images)", file=sys.stderr)
    return 0 if saved else 1


def _cmd_analyze_multi(a, raw) -> int:
    try:
        docs = pipeline.analyze_multi(raw, model=a.model,
                                      source_name=a.image,
                                      robust=a.robust,
                                      split_touching=a.split_touching)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    outs = []
    for d in docs:
        out = pipeline.strip_runtime(d)
        if a.store:
            kid = knowledge.KnowledgeStore(a.store).save(out)
            print(f"saved: {kid}", file=sys.stderr)
        outs.append(out)
    text = json.dumps(outs, ensure_ascii=False, indent=2)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(text)
    if a.overlay:
        print("multi: --overlay skipped (per-person overlay not written)",
              file=sys.stderr)
    print(f"people: {len(outs)}", file=sys.stderr)
    return 0


def _cmd_audit(a) -> int:
    import os
    if a.image and os.path.isdir(a.image):
        return _cmd_audit_dir(a)
    if a.store:
        return _cmd_audit_store(a)
    if not a.image:
        print("audit: image path or --store DIR required",
              file=sys.stderr)
        return 2
    import os
    if os.path.isdir(a.image):
        return _cmd_audit_dir(a)
    with open(a.image, "rb") as f:
        raw = f.read()
    try:
        res = selfcheck.run(raw, model=a.model, source_name=a.image,
                            robust=a.robust)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(json.dumps({k: res[k] for k in
                          ("verdict", "severity", "reasons")},
                         ensure_ascii=False, indent=2))
    print(f"verdict: {res['verdict']} "
          f"({res['n_reasons']} reasons)", file=sys.stderr)
    return 0 if res["verdict"] != "fail" else 1


def _cmd_bench(a) -> int:
    """Accuracy/latency gate over ground-truth fixtures."""
    rep = bench.run(repeats=a.repeats)
    ok, fails = bench.gate(rep)
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"estimate: {rep['ms_per_estimate']}ms/image "
              f"({rep['cases']} cases x{rep['repeats']})")
        print(f"detection={rep['detection_rate']} "
              f"observed={rep['observed_rate']} "
              f"err={rep['mean_error_px']}px "
              f"oks={rep['mean_oks']}")
    for f in fails:
        print(f"FAIL {f}", file=sys.stderr)
    return 0 if ok else 1


def _diff_load(arg, store_dir, model, robust):
    """arg = image path or k_<id> in the store."""
    import os
    if os.path.isfile(arg):
        with open(arg, "rb") as f:
            doc = pipeline.analyze(f.read(), model=model,
                                   source_name=arg, robust=robust)
        return pipeline.strip_runtime(doc)
    return knowledge.KnowledgeStore(store_dir).get(arg)


def _cmd_diff(a) -> int:
    try:
        da = _diff_load(a.a, a.store, a.model, a.robust)
        db = _diff_load(a.b, a.store, a.model, a.robust)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    except (KeyError, OSError) as e:
        print(f"cannot load: {e}", file=sys.stderr)
        return 2
    res = diff.diff(da, db)
    res["pose_distance"] = compare.pose_distance(da, db)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _probe_dispatch(layer, skel, mask):
    """layer name -> result dict, or None on unknown layer."""
    if layer == "axis":
        return {"principal": axis.principal(skel),
                "tilt": axis.tilt(skel)}
    if layer == "plumb":
        return {"line": plumb.line(skel),
                "forward_head": plumb.forward_head(skel),
                "assess": plumb.assess(skel)}
    if layer == "limbs":
        return limbs.profile(skel)
    if layer == "rom":
        return {"check": rom.check(skel),
                "violations": rom.violations(skel)}
    if layer == "contact":
        return contact.summary(skel)
    if layer == "dominance":
        return {"assess": dominance.assess(skel),
                "cues": dominance.cues(skel)}
    if layer == "handpos":
        return {"summary": handpos.summary(skel),
                "positions": handpos.positions(skel)}
    if layer == "framefit":
        return framefit.assess(skel)
    if layer == "ground":
        return {"estimate": ground.estimate(
                    skel, skel.image_height),
                "clearance": ground.clearance(skel)}
    if layer == "reach":
        return reach.workspace(skel)
    if layer == "horizon":
        return horizon.estimate(skel)
    if layer == "mass":
        area = sum(r.count(True) for r in mask)
        return {"estimate": mass.estimate(skel, area),
                "bmi": mass.bmi(skel, area),
                "area_px": area}
    if layer == "extjoints":
        derived = extjoints.derive(skel)
        return {"joints": {n: {"x": j.x, "y": j.y,
                               "confidence": j.confidence,
                               "state": j.state,
                               "basis": j.basis}
                           for n, j in derived.items()},
                "vocabulary": extjoints.vocabulary()}
    return None
_PROBE_LAYERS = ("axis", "plumb", "limbs", "rom", "contact",
                 "dominance", "handpos", "framefit", "ground",
                 "reach", "horizon", "mass", "extjoints")
def _cmd_probe(a) -> int:
    """Run one semantic layer directly on an image."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    small = bmp.downscale(est.max_dim)
    mask = est._mask(small)
    res = _probe_dispatch(a.layer, skel, mask)
    if res is None:
        print(f"unknown layer: {a.layer}", file=sys.stderr)
        return 2
    print(json.dumps({"layer": a.layer, "result": res},
                     ensure_ascii=False, indent=2))
    return 0
def _cmd_mirror(a) -> int:
    """Estimator left/right consistency: est(flip(img)) vs flip(est(img))."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel_a = est.estimate(bmp, a.model or "adult")
    if not skel_a.joints:
        print("no person detected", file=sys.stderr)
        return 1
    expected = mirror.flip_skeleton(skel_a)
    actual = est.estimate(mirror.flip_bitmap(bmp),
                          a.model or "adult")
    drift = {}
    for name, je in expected.joints.items():
        ja = actual.joints.get(name)
        if ja is None:
            drift[name] = None
            continue
        drift[name] = round(math.hypot(
            ja.x - je.x, ja.y - je.y), 2)
    vals = [v for v in drift.values() if v is not None]
    res = {
        "joints_compared": len(vals),
        "missing_in_flipped": [n for n, v in drift.items()
                               if v is None],
        "mean_drift_px": round(
            sum(vals) / len(vals), 2) if vals else 0.0,
        "max_drift": ({"joint": max(drift, key=lambda n:
                                   drift[n] or -1),
                       "px": max(vals)} if vals else None),
        "per_joint": drift,
        "verdict": ("symmetric"
                    if vals and max(vals) <= a.tolerance
                    else "drifted"),
        "tolerance_px": a.tolerance,
        "state": "derived",
        "basis": "est(flip(image)) vs flip(est(image)); "
                 "nonzero drift = estimator left/right bias",
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] == "symmetric" else 1


def _norm_skel(skel):
    """Rebuild `skel` in normalized pose space (pelvis origin,
    torso unit) so cross-resolution comparisons are meaningful."""
    from .skeleton import Joint, Skeleton
    norm = skel.normalized()
    out = Skeleton(1, 1)
    if not norm:
        return out
    out.orientation = dict(skel.orientation)
    out.body_model = dict(skel.body_model)
    for name, pos in norm["joints"].items():
        j = skel.joints[name]
        out.set(Joint(name, pos["x"], pos["y"], j.confidence,
                      state=j.state, basis=j.basis))
    return out


def _cmd_oks(a) -> int:
    """OKS similarity of skeleton B against reference A."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    skels = []
    for p in (a.a, a.b):
        try:
            with open(p, "rb") as f:
                skels.append(_norm_skel(est.estimate(
                    bitmap.decode(f.read()), a.model or "adult")))
        except (bitmap.UnsupportedFormat, OSError) as e:
            print(f"cannot load {p}: {e}", file=sys.stderr)
            return 2
    if not all(sk.joints for sk in skels):
        print("no person in one or both images",
              file=sys.stderr)
        return 1
    score = oks.oks(skels[0], skels[1])
    res = {"oks": score,
           "per_joint": oks.per_joint(skels[0], skels[1]),
           "basis": "COCO OKS in normalized pose space "
                    "(pelvis origin, torso unit)"}
    if score is None:
        print("no comparable joints", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_contrad(a) -> int:
    """Cross-layer contradiction audit (pose/axis/ground/balance)."""
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    layers = {
        "classify": classify.analyze(skel),
        "axis": axis.principal(skel),
        "ground": ground.estimate(skel, skel.image_height),
        "balance": balance.assess(skel),
    }
    layers = {k: v for k, v in layers.items() if v}
    res = contrad.check(layers)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] == "consistent" else 1


def _cmd_reid(a) -> int:
    """Same-person check between two images (bone-ratio matching)."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    feats = []
    for p in (a.a, a.b):
        try:
            with open(p, "rb") as f:
                skel = est.estimate(
                    bitmap.decode(f.read()), a.model or "adult")
        except (bitmap.UnsupportedFormat, OSError) as e:
            print(f"cannot load {p}: {e}", file=sys.stderr)
            return 2
        if not skel.joints:
            print(f"no person in {p}", file=sys.stderr)
            return 1
        feats.append(reid.features(skel))
    res = reid.compare(feats[0], feats[1],
                       threshold=a.threshold)
    res["features_a"] = feats[0]["vector"]
    res["features_b"] = feats[1]["vector"]
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("same_person") else 1


def _cmd_track(a) -> int:
    if not math.isfinite(a.max_jump_torso) or a.max_jump_torso < 0:
        print("--max-jump-torso must be finite and non-negative",
              file=sys.stderr)
        return 2
    est = pipeline.ROBUST_ESTIMATOR if a.robust else pipeline.ESTIMATOR
    frames = []
    frame_size = None
    for path in a.frames:
        try:
            with open(path, "rb") as f:
                bmp = bitmap.decode(f.read())
        except (bitmap.UnsupportedFormat, OSError) as e:
            print(f"cannot load {path}: {e}", file=sys.stderr)
            return 2
        size = (bmp.width, bmp.height)
        if frame_size is not None and size != frame_size:
            print(f"frame dimensions differ: {path}", file=sys.stderr)
            return 2
        frame_size = size
        frames.append(est.estimate(bmp, a.model or "adult"))
    assignments = track.track(frames, max_jump_torso=a.max_jump_torso,
                              match_proportions=a.match_proportions)
    print(json.dumps({"assignments": assignments,
                      "summary": track.summarize(assignments),
                      "max_jump_torso": a.max_jump_torso},
                     ensure_ascii=False, indent=2))
    return 0


def _cmd_describe(a) -> int:
    """Describe one image's figure in a sentence."""
    with open(a.image, "rb") as f:
        raw = f.read()
    try:
        bmp = bitmap.decode(raw)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no figure data")
        return 1
    pose = (classify.analyze(skel) or {}).get("pose")
    print(describe.describe(skel, pose))
    return 0


def _compare_doc(path: str, est, model: str):
    """image or Knowledge JSON -> doc dict (skeleton only used)."""
    if path.endswith(".json") or path.startswith("k_"):
        if path.startswith("k_"):
            path = os.path.join(
                "knowledge_store", path + ".json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "rb") as f:
        bmp = bitmap.decode(f.read())
    skel = est.estimate(bmp, model)
    return {"skeleton": skel.to_dict()}


def _cmd_compare(a) -> int:
    """Normalized pose distance between two images/docs."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        da = _compare_doc(a.a, est, a.model or "adult")
        db = _compare_doc(a.b, est, a.model or "adult")
    except (bitmap.UnsupportedFormat, OSError,
            json.JSONDecodeError) as e:
        print(f"cannot load input: {e}", file=sys.stderr)
        return 2
    res = compare.pose_distance(da, db,
                                min_confidence=a.min_confidence)
    if res is None:
        print("cannot normalize one or both skeletons",
              file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_autocrop(a) -> int:
    """Suggest (and optionally apply) a person-bbox crop."""
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    aspect = None
    if a.aspect:
        try:
            w, h = (float(v) for v in a.aspect.split(":"))
            aspect = w / h if h else None
        except ValueError:
            print("--aspect must be W:H (e.g. 3:4)",
                  file=sys.stderr)
            return 2
    res = autocrop.suggest(bmp, margin=a.margin,
                           aspect=aspect)
    if a.output and res.get("crop"):
        rect = tuple(res["crop"])
        out = crop.crop(bmp, rect)
        with open(a.output, "wb") as f:
            f.write(bitmap.encode_png(out))
        print(f"wrote {a.output} "
              f"({out.width}x{out.height})", file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("crop") else 1


def _cmd_export(a) -> int:
    """Render a skeleton into an external format."""
    with open(a.image, "rb") as f:
        raw = f.read()
    try:
        bmp = bitmap.decode(raw)
    except bitmap.UnsupportedFormat as e:
        print(f"unsupported image: {e}", file=sys.stderr)
        return 2
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    binary = None
    if a.format == "bvh":
        text = bvh.export(skel)
    elif a.format == "gltf":
        text = json.dumps(gltf.to_gltf(skel), ensure_ascii=False)
    elif a.format == "coco":
        text = json.dumps(coco.to_coco(skel), ensure_ascii=False)
    elif a.format == "svg":
        text = svg.render(skel, credit=not a.no_credit)
    elif a.format == "ascii":
        text = ascii.render(skel)
    elif a.format == "paf":
        text = json.dumps(paf.field(skel), ensure_ascii=False)
    elif a.format == "heatmap":
        binary = bitmap.encode_png(heatmap.render(skel))
        text = None
    if a.output:
        if binary is not None:
            with open(a.output, "wb") as f:
                f.write(binary)
        else:
            with open(a.output, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(f"wrote {a.output}", file=sys.stderr)
    elif binary is not None:
        sys.stdout.buffer.write(binary)
    else:
        print(text)
    return 0


def _cmd_evid(a) -> int:
    """Per-joint evidence localization: interior/boundary/off_mask."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    small = bmp.downscale(est.max_dim)
    m = est._mask(small)
    res = evid.locate(skel, m)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if not evid.unsupported(res) else 1


def _cmd_imgqual(a) -> int:
    """Image evidence adequacy before estimation."""
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    res = imgqual.assess(bmp)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] != "inadequate" else 1


def _cmd_human(a) -> int:
    """Person-likeness score per foreground component."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    small = bmp.downscale(est.max_dim)
    w, h = small.width, small.height
    m = est._mask(small)
    labels, sizes = est._label_components(m, w, h)
    comps = []
    for lab in sorted(sizes, key=sizes.get, reverse=True):
        if sizes[lab] < a.min_px:
            continue
        comp = est._component_mask(labels, lab, w, h)
        res = human.assess(comp)
        res["px"] = sizes[lab]
        res["component"] = lab
        comps.append(res)
    out = {"components": comps, "n_components": len(comps)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if not comps:
        return 1
    return 0 if any(c["person_like"] for c in comps) else 1


def _cmd_mask(a) -> int:
    """Foreground mask PNG, or alpha-cutout of the input."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    if a.cutout:
        out = _mask_mod.cutout(bmp, est)
        note = "background alpha=0 at input resolution"
    else:
        small = bmp.downscale(est.max_dim)
        m = _mask_mod.foreground(small, est)
        out = _mask_mod.to_bitmap(m, small.width,
                                  small.height)
        note = ("mask at estimator resolution "
                f"{small.width}x{small.height}")
    with open(a.output, "wb") as f:
        f.write(bitmap.encode_png(out))
    small = bmp.downscale(est.max_dim)
    m = _mask_mod.foreground(small, est)
    print(json.dumps({"output": a.output,
                      "coverage": round(
                          _mask_mod.coverage(m), 4),
                      "size": [out.width, out.height],
                      "basis": note}, ensure_ascii=False))
    return 0


def _cmd_lift(a) -> int:
    """Pseudo-3D joint coordinates from facing cues."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    lifted = lift.lift(skel)
    res = {"joints": lifted,
           "depth_spread": lift.depth_spread(lifted),
           "frame": {"width": skel.image_width,
                     "height": skel.image_height},
           "facing": skel.orientation.get("facing", "unknown"),
           "basis": "z is a cue-driven guess only when side-facing; "
                    "flat 0 otherwise"}
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_depth(a) -> int:
    """Monocular 3D depth estimation via geometric foreshortening."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    res = depth.estimate(skel, bitmap=bmp, model=a.model)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_smpl(a) -> int:
    """Fit SMPL-24 θ/β parameters from a 2D image."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    tpl = None
    if a.template:
        try:
            tpl = smpl.load_template(a.template)
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot load template {a.template}: {e}", file=sys.stderr)
            return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    res = smpl.fit(skel, model=a.model, template=tpl,
                   iterations=a.iterations)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_mesh(a) -> int:
    """Export a skinned SMPL-24 mesh as glTF 2.0 or posed Wavefront OBJ."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    tpl = None
    if a.template:
        try:
            tpl = smpl.load_template(a.template)
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot load template {a.template}: {e}", file=sys.stderr)
            return 2
    mesh_tpl = None
    if a.mesh_template:
        try:
            mesh_tpl = mesh.load_mesh_template(a.mesh_template)
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot load mesh template {a.mesh_template}: {e}",
                  file=sys.stderr)
            return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    fit_res = smpl.fit(skel, model=a.model, template=tpl)
    tex_png = None
    if getattr(a, "texture", False):
        tex_size = int(getattr(a, "texture_size", 256) or 256)
        tex_res = texture3d.bake_texture_from_image(
            bmp, skel, fit_res, size=tex_size, template=tpl
        )
        tex_png = tex_res["png_bytes"]
    inc_morph = bool(getattr(a, "morph_targets", False))
    if getattr(a, "neural_model", None) and not getattr(a, "softbody", False):
        print("--neural-model requires --softbody", file=sys.stderr)
        return 2
    sb_res = None
    sb_gltf = {}
    if getattr(a, "softbody", False):
        try:
            neural = _load_neural_model(getattr(a, "neural_model", None))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        sb_res = softbody.simulate_mesh(
            fit_res,
            mesh_data=mesh_tpl,
            template=tpl,
            neural_model=neural,
            settle_seconds=float(getattr(a, "softbody_settle", 0.28) or 0.28),
        )
        sb_gltf = _softbody_target_args(sb_res)
    if a.format == "glb":
        if not a.output:
            print("--output is required for binary glb format", file=sys.stderr)
            return 2
        blob = mesh.export_skinned_glb(
            fit_res,
            mesh=mesh_tpl,
            template=tpl,
            texture_png=tex_png,
            include_morph_targets=inc_morph,
            **sb_gltf,
        )
        with open(a.output, "wb") as f:
            f.write(blob)
        print(f"wrote {a.output} ({len(blob)} bytes)", file=sys.stderr)
        return 0
    if a.format == "obj":
        if sb_res is not None and a.rest:
            print("--softbody OBJ export requires the fitted pose; omit --rest", file=sys.stderr)
            return 2
        text = mesh.export_obj(fit_res, mesh=mesh_tpl, template=tpl,
                               posed=not a.rest, softbody_result=sb_res)
    else:
        text = mesh.export_skinned_gltf(
            fit_res,
            mesh=mesh_tpl,
            template=tpl,
            texture_png=tex_png,
            include_morph_targets=inc_morph,
            **sb_gltf,
        )
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(text, end="")
    return 0


def _load_neural_model(path: Optional[str]) -> Optional[softbody.NeuralConstitutiveModel]:
    """Load an external constitutive model for CLI commands, or None for the default."""
    if not path:
        return None
    try:
        return softbody.NeuralConstitutiveModel.load(path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot load neural model {path}: {e}") from None


def _softbody_target_args(result: dict) -> dict:
    """glTF morph-target kwargs for a static neural soft-body result."""
    return {
        "extra_morph_targets": [{
            "name": "NeuralSoftBody",
            "deltas": result["rest_deltas"],
            "weight": 1.0,
        }],
        "softbody_report": softbody.compact_report(result),
    }


def _cmd_softbody(a) -> int:
    """Simulate neural soft-body tissue deformation for one image."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    try:
        neural = _load_neural_model(a.neural_model)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    d_res = depth.estimate(skel, model=a.model)
    fit_res = smpl.fit(skel, depth_result=d_res, model=a.model)
    res = softbody.simulate_mesh(
        fit_res,
        neural_model=neural,
        settle_seconds=a.settle,
    )
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        print(text)
    print(
        "softbody: max displacement "
        f"{res['diagnostics']['max_displacement_m']:.4f} m",
        file=sys.stderr,
    )
    return 0


def _cmd_softbody_train(a) -> int:
    """Train and validate a custom neural constitutive model from JSON samples."""
    try:
        with open(a.samples, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"cannot load training samples {a.samples}: {e}", file=sys.stderr)
        return 2
    try:
        samples, embedded_provenance = softbody.parse_training_samples(raw)
    except ValueError as e:
        print(f"invalid training samples: {e}", file=sys.stderr)
        return 2
    try:
        train_samples, validation_samples = softbody.split_training_samples(
            samples, a.validation_fraction, seed=a.seed,
        )
    except ValueError as e:
        print(f"invalid validation split: {e}", file=sys.stderr)
        return 2
    try:
        if a.base_model:
            model = _load_neural_model(a.base_model)
        else:
            model = softbody.NeuralConstitutiveModel.from_dict(
                softbody.DEFAULT_MODEL.to_dict()
            )
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    sample_provenance = (
        a.sample_provenance.strip() if a.sample_provenance is not None else ""
    ) or embedded_provenance or "unspecified"
    provenance = (
        f"supervised training in Slice from {os.path.basename(a.samples)} "
        f"on {len(train_samples)} samples ({a.epochs} epochs, seed {a.seed}); "
        f"sample provenance: {sample_provenance}"
    )
    if len(provenance) > 2000:
        print("training provenance exceeds 2000 characters; shorten sample provenance", file=sys.stderr)
        return 2

    base_fingerprint = softbody.neural_model_report(model)["fingerprint_sha256"]
    initial_train = softbody.training_loss(model, train_samples)
    initial_validation = (
        softbody.training_loss(model, validation_samples) if validation_samples else None
    )
    try:
        model.train(
            train_samples,
            epochs=a.epochs,
            learning_rate=a.learning_rate,
            seed=a.seed,
        )
    except ValueError as e:
        print(f"cannot train neural model: {e}", file=sys.stderr)
        return 2
    model.provenance = provenance
    final_train = softbody.training_loss(model, train_samples)
    final_validation = (
        softbody.training_loss(model, validation_samples) if validation_samples else None
    )

    warnings = []
    if final_train >= initial_train - 1e-12:
        warnings.append(
            "training loss did not decrease; check sample quality, epochs, and learning rate"
        )
    if (
        initial_validation is not None
        and final_validation is not None
        and final_validation > initial_validation + 1e-12
        and final_train < initial_train - 1e-12
    ):
        warnings.append(
            "validation loss increased while training loss decreased; possible overfitting"
        )
    model_doc = model.to_dict()
    model_doc["training"] = {
        "sample_count": len(samples),
        "train_count": len(train_samples),
        "validation_count": len(validation_samples),
        "epochs": a.epochs,
        "learning_rate": a.learning_rate,
        "seed": a.seed,
        "validation_fraction": a.validation_fraction,
        "initial_train_loss": round(initial_train, 8),
        "final_train_loss": round(final_train, 8),
        "initial_validation_loss": (
            round(initial_validation, 8) if initial_validation is not None else None
        ),
        "final_validation_loss": (
            round(final_validation, 8) if final_validation is not None else None
        ),
    }
    try:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(model_doc, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except OSError as e:
        print(f"cannot write neural model {a.output}: {e}", file=sys.stderr)
        return 2

    report = {
        "schema": "slice.neural-constitutive-training/1.0",
        "state": "derived",
        "inputs": list(softbody.INPUT_NAMES),
        "outputs": list(softbody.OUTPUT_NAMES),
        "sample_count": len(samples),
        "train_count": len(train_samples),
        "validation_count": len(validation_samples),
        "epochs": a.epochs,
        "learning_rate": a.learning_rate,
        "seed": a.seed,
        "validation_fraction": a.validation_fraction,
        "initial_train_loss": round(initial_train, 8),
        "final_train_loss": round(final_train, 8),
        "initial_validation_loss": (
            round(initial_validation, 8) if initial_validation is not None else None
        ),
        "final_validation_loss": (
            round(final_validation, 8) if final_validation is not None else None
        ),
        "train_loss_reduction": round(initial_train - final_train, 8),
        "base_fingerprint_sha256": base_fingerprint,
        "fingerprint_sha256": softbody.neural_model_report(model)["fingerprint_sha256"],
        "provenance": model.provenance,
    }
    if warnings:
        report["warnings"] = warnings
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"wrote {a.output}", file=sys.stderr)
    return 0


def _cmd_vrm(a) -> int:
    """Export a VRM 1.0 (VRMC_vrm) humanoid avatar (.vrm) from an image."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    d_res = depth.estimate(skel, model=a.model)
    fit_res = smpl.fit(skel, depth_result=d_res, model=a.model)
    if getattr(a, "neural_model", None) and not bool(getattr(a, "softbody", False)):
        print("--neural-model requires --softbody", file=sys.stderr)
        return 2
    neural = None
    if bool(getattr(a, "softbody", False)):
        try:
            neural = _load_neural_model(getattr(a, "neural_model", None))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
    blob = vrm.export_vrm_from_image(
        bmp,
        skel,
        fit_res,
        depth_result=d_res,
        name=a.name,
        author=a.author,
        bake_texture=not a.no_texture,
        texture_size=a.texture_size,
        include_morph_targets=not a.no_morph_targets,
        rest_pose=not a.posed,
        include_softbody=bool(getattr(a, "softbody", False)),
        neural_model=neural,
    )
    with open(a.output, "wb") as f:
        f.write(blob)
    print(f"wrote {a.output} ({len(blob)} bytes)", file=sys.stderr)
    return 0


def _load_image_sequence(paths: list[str], est, model: str | None):
    skels = []
    for p in paths:
        with open(p, "rb") as f:
            bmp = bitmap.decode(f.read())
        skel = est.estimate(bmp, model or "adult")
        if skel.joints:
            skels.append(skel)
    return skels


def _cmd_anim3d(a) -> int:
    """Export multi-frame 3D SMPL-24 animation as GLB, glTF 2.0, or 3D BVH."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        skels = _load_image_sequence(a.images, est, a.model)
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load image: {e}", file=sys.stderr)
        return 2
    if not skels:
        print("no person detected in any frame", file=sys.stderr)
        return 1
    clip = anim3d.fit_sequence(
        skels, fps=a.fps, smooth_window=a.smooth, model=a.model,
        lock_feet=bool(getattr(a, "lock_feet", False)),
    )
    sb_clip = None
    if getattr(a, "neural_model", None) and not getattr(a, "softbody", False):
        print("--neural-model requires --softbody", file=sys.stderr)
        return 2
    if getattr(a, "softbody", False) and a.format in ("bvh", "vrma"):
        print("--softbody is only supported for glb and gltf animation formats", file=sys.stderr)
        return 2
    if getattr(a, "softbody", False):
        try:
            neural = _load_neural_model(getattr(a, "neural_model", None))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        sb_clip = softbody.simulate_clip(
            clip,
            neural_model=neural,
            substeps_per_frame=int(getattr(a, "softbody_substeps", 4) or 4),
        )
    if a.format == "glb":
        if not a.output:
            print("--output is required for binary glb format", file=sys.stderr)
            return 2
        blob = anim3d.export_animated_glb(
            clip, softbody_result=sb_clip,
            softbody_basis=int(getattr(a, "softbody_basis", 12) or 0),
        )
        with open(a.output, "wb") as f:
            f.write(blob)
        print(f"wrote {a.output} ({len(blob)} bytes, {clip['n_frames']} frames)",
              file=sys.stderr)
        return 0
    if a.format == "vrma":
        if not a.output:
            print("--output is required for binary vrma format", file=sys.stderr)
            return 2
        blob = vrma.export_vrma_bytes(clip, name=getattr(a, "name", "SliceMotion"))
        with open(a.output, "wb") as f:
            f.write(blob)
        print(f"wrote {a.output} ({len(blob)} bytes, {clip['n_frames']} frames)",
              file=sys.stderr)
        return 0
    if a.format == "bvh":
        text = anim3d.export_bvh_3d(clip)
        if a.output:
            with open(a.output, "w", encoding="utf-8") as f:
                f.write(text)
            with open(a.output + ".json", "w", encoding="utf-8") as f:
                json.dump(anim3d.bvh_3d_report(clip), f, indent=2)
            print(f"wrote {a.output} (+ .json sidecar, {clip['n_frames']} frames)",
                  file=sys.stderr)
        else:
            print(text, end="")
        return 0
    text = anim3d.export_animated_gltf(
        clip, softbody_result=sb_clip,
        softbody_basis=int(getattr(a, "softbody_basis", 12) or 0),
    )
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output} ({clip['n_frames']} frames)", file=sys.stderr)
    else:
        print(text, end="")
    return 0


def _cmd_unity(a) -> int:
    """Export a Unity-ready Humanoid package (.glb, .obj, JSON, C# postprocessor)."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        skels = _load_image_sequence(a.images, est, a.model)
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load image: {e}", file=sys.stderr)
        return 2
    if not skels:
        print("no person detected in any frame", file=sys.stderr)
        return 1
    payload = skels[0] if len(skels) == 1 else skels
    if getattr(a, "neural_model", None) and not bool(getattr(a, "softbody", False)):
        print("--neural-model requires --softbody", file=sys.stderr)
        return 2
    neural = None
    if bool(getattr(a, "softbody", False)):
        try:
            neural = _load_neural_model(getattr(a, "neural_model", None))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
    res = unity.export_unity_package(
        payload, a.output, fps=a.fps, model=a.model,
        include_softbody=bool(getattr(a, "softbody", False)),
        softbody_basis=int(getattr(a, "softbody_basis", 12) or 0),
        neural_model=neural,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_scene3d(a) -> int:
    """Reconstruct a multi-person 3D scene (static or animated) and export GLB/glTF/OBJ/JSON."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    fn = est.estimate_split if a.split_touching else est.estimate_multi
    if getattr(a, "neural_model", None) and not bool(getattr(a, "softbody", False)):
        print("--neural-model requires --softbody", file=sys.stderr)
        return 2
    neural = None
    if bool(getattr(a, "softbody", False)):
        try:
            neural = _load_neural_model(getattr(a, "neural_model", None))
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
    img_paths = list(a.images)
    if len(img_paths) > 1:
        frame_skels = []
        for p in img_paths:
            try:
                with open(p, "rb") as f:
                    bmp = bitmap.decode(f.read())
            except (bitmap.UnsupportedFormat, OSError) as e:
                print(f"cannot load {p}: {e}", file=sys.stderr)
                return 2
            frame_skels.append(fn(bmp, a.model or "adult", top_k=a.top_k))
        anim_scene = scene3d.reconstruct_animated_scene(
            frame_skels,
            fps=a.fps,
            smooth_window=a.smooth,
            model=a.model,
            min_separation_m=a.min_separation,
            lock_feet=not a.no_lock_feet,
        )
        if anim_scene["person_count"] == 0:
            print("no person detected", file=sys.stderr)
            return 1
        if a.format == "json":
            text = json.dumps(anim_scene, ensure_ascii=False, indent=2)
            if a.output:
                with open(a.output, "w", encoding="utf-8") as f:
                    f.write(text)
                print(f"wrote {a.output} ({anim_scene['person_count']} people, {anim_scene['n_frames']} frames)", file=sys.stderr)
            else:
                print(text)
            return 0
        if a.format == "obj":
            print("obj format is only supported for single-frame scene3d; use glb or gltf for animations", file=sys.stderr)
            return 2
        if not a.output:
            print(f"--output is required for {a.format} format", file=sys.stderr)
            return 2
        if a.format == "glb":
            blob = scene3d.export_animated_scene_glb(
                anim_scene,
                include_softbody=bool(getattr(a, "softbody", False)),
                softbody_substeps=int(getattr(a, "softbody_substeps", 4) or 4),
                softbody_basis=int(getattr(a, "softbody_basis", 12) or 0),
                neural_model=neural,
            )
            with open(a.output, "wb") as f:
                f.write(blob)
            print(f"wrote {a.output} ({len(blob)} bytes, {anim_scene['person_count']} people, {anim_scene['n_frames']} frames)", file=sys.stderr)
            return 0
        text = scene3d.export_animated_scene_gltf(
            anim_scene,
            include_softbody=bool(getattr(a, "softbody", False)),
            softbody_substeps=int(getattr(a, "softbody_substeps", 4) or 4),
            softbody_basis=int(getattr(a, "softbody_basis", 12) or 0),
            neural_model=neural,
        )
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.output} ({anim_scene['person_count']} people, {anim_scene['n_frames']} frames)", file=sys.stderr)
        return 0

    try:
        with open(img_paths[0], "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {img_paths[0]}: {e}", file=sys.stderr)
        return 2
    skels = fn(bmp, a.model or "adult", top_k=a.top_k)
    scene = scene3d.reconstruct_scene(
        skels,
        model=a.model,
        min_separation_m=a.min_separation,
    )
    if scene["person_count"] == 0:
        print("no person detected", file=sys.stderr)
        return 1
    if a.format == "json":
        text = json.dumps(scene, ensure_ascii=False, indent=2)
        if a.output:
            with open(a.output, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"wrote {a.output} ({scene['person_count']} people)", file=sys.stderr)
        else:
            print(text)
        return 0
    if not a.output:
        print(f"--output is required for {a.format} format", file=sys.stderr)
        return 2
    if a.format == "glb":
        blob = scene3d.export_scene_glb(
            scene, include_softbody=bool(getattr(a, "softbody", False)),
            neural_model=neural,
        )
        with open(a.output, "wb") as f:
            f.write(blob)
        print(f"wrote {a.output} ({len(blob)} bytes, {scene['person_count']} people)", file=sys.stderr)
        return 0
    if a.format == "obj":
        text = scene3d.export_scene_obj(
            scene, include_softbody=bool(getattr(a, "softbody", False)),
            neural_model=neural,
        )
    else:
        text = scene3d.export_scene_gltf(
            scene, include_softbody=bool(getattr(a, "softbody", False)),
            neural_model=neural,
        )
    with open(a.output, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {a.output} ({scene['person_count']} people)", file=sys.stderr)
    return 0


def _cmd_people(a) -> int:
    """Enumerate foreground components as person candidates."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    res = people.candidates(bmp, est, min_frac=a.min_frac)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["candidates"] else 1


def _cmd_sample(a) -> int:
    """Sample colour at each joint; label bare skin vs covered."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    small = bmp.downscale(est.max_dim)
    mask = est._mask(small)
    rep = sample.joints_report(small, skel, mask)
    res = {"joints": rep,
           "cover": sample.body_cover_summary(rep),
           "frame": {"width": small.width,
                     "height": small.height},
           "basis": "skin-like = rgb window; a colour cue, "
                    "not segmentation"}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_ik(a) -> int:
    """2-bone IK: where does the mid joint land."""
    try:
        rx, ry = (float(v) for v in a.root.split(","))
        tx, ty = (float(v) for v in a.target.split(","))
        l1, l2 = (float(v) for v in a.lengths.split(","))
    except ValueError:
        print("root/target/lengths must be comma floats",
              file=sys.stderr)
        return 2
    r = ik.solve_ik((rx, ry), (tx, ty), l1, l2, bend=a.bend)
    if r is None:
        print("degenerate segment lengths", file=sys.stderr)
        return 1
    mid, end = r
    reached = math.hypot(tx - rx, ty - ry) <= l1 + l2 + 1e-6
    res = {"mid": [round(mid[0], 3), round(mid[1], 3)],
           "end": [round(end[0], 3), round(end[1], 3)],
           "angle_deg": ik.bend_angle((rx, ry), mid, end),
           "reached": reached,
           "note": "end is clamped to reach when unreachable"}
    print(json.dumps(res, ensure_ascii=False))
    return 0


def _cmd_diag(a) -> int:
    """Why did detection fail — replay the estimator's gates."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    res = diag.diagnose(bmp, est)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_split(a) -> int:
    """Split a fused silhouette into per-person skeletons."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skels = est.estimate_split(bmp, a.model or "adult",
                               top_k=a.top_k)
    figs = []
    for i, sk in enumerate(skels):
        figs.append({
            "figure": i,
            "joints": {n: {"x": round(j.x, 1),
                           "y": round(j.y, 1),
                           "confidence": j.confidence,
                           "state": j.state}
                       for n, j in sk.joints.items()},
            "observed": sum(1 for j in sk.joints.values()
                            if j.state == "observed"),
            "frame": {"width": sk.image_width,
                      "height": sk.image_height},
        })
    res = {"figures": len(figs), "results": figs,
           "basis": "estimate_split: head-band peaks + geodesic "
                    "watershed; touching people may stay merged"}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if figs else 1


def _cmd_contour(a) -> int:
    """Silhouette contour trace + shape descriptors."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    small = bmp.downscale(est.max_dim)
    m = est._mask(small)
    res = contour.features(m)
    if a.output:
        pts = contour.trace(m)
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump({"contour": pts,
                       "frame": [small.width, small.height]},
                      f)
        print(f"wrote {a.output} ({len(pts)} points)",
              file=sys.stderr)
    res["frame"] = [small.width, small.height]
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["area"] else 1


def _cmd_distfield(a) -> int:
    """Distance transform: local thickness at each joint."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    small = bmp.downscale(est.max_dim)
    w, h = small.width, small.height
    m = est._mask(small)
    dist = distfield.distance_transform(m)
    skel = est.estimate(bmp, a.model or "adult")
    joints = {n: round(distfield.thickness_at(
                      dist, w, j.x, j.y), 2)
              for n, j in skel.joints.items()
              if j.state == "observed"}
    res = {"profile": distfield.thickness_profile(
               dist, w, h, m),
           "joint_thickness_px": joints,
           "frame": [w, h],
           "basis": "chamfer distance transform; thickness = "
                    "2 x local distance"}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["profile"]["max"] else 1


def _cmd_norm(a) -> int:
    """Estimate, then emit the skeleton in another coord frame."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    w, h = skel.image_width, skel.image_height
    if a.unit:
        out = norm.to_unit(skel, w, h)
        mode = "unit (0-1 per frame side)"
    elif a.resize:
        try:
            nw, nh = (int(v) for v in a.resize.split("x"))
        except ValueError:
            print("--resize must be WxH", file=sys.stderr)
            return 2
        out = norm.resize(skel, w, h, nw, nh)
        mode = f"resize {w}x{h} -> {nw}x{nh}"
    else:
        print("specify --unit or --resize WxH", file=sys.stderr)
        return 2
    doc = out.to_dict()
    doc["norm"] = {"mode": mode,
                   "from": [w, h]}
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    return 0


def _cmd_repro(a) -> int:
    """Re-estimate the source image and diff against a stored doc."""
    try:
        with open(a.doc, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"cannot load doc {a.doc}: {e}", file=sys.stderr)
        return 2
    if not isinstance(doc, dict) or "skeleton" not in doc:
        print("doc must be a Knowledge JSON with a skeleton block",
              file=sys.stderr)
        return 2
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    res = repro.verify(doc, bmp, est, tolerance=a.tolerance)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] == "reproducible" else 1


def _cmd_topology(a) -> int:
    """Silhouette topology: components, holes, Euler number."""
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    res = topology.analyze(bmp, min_hole=a.min_hole)
    if res is None:
        print("no foreground detected", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_gait(a) -> int:
    """Gait phase cues over a frame directory."""
    files = sorted(
        os.path.join(a.dir, f) for f in os.listdir(a.dir)
        if os.path.splitext(f)[1].lower() in (".png", ".bmp"))
    if not files:
        print(f"no .png/.bmp in {a.dir}", file=sys.stderr)
        return 2
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    frames = []
    for p in files:
        try:
            with open(p, "rb") as f:
                skel = est.estimate(bitmap.decode(f.read()),
                                    a.model or "adult")
        except (bitmap.UnsupportedFormat, OSError) as e:
            frames.append({"file": os.path.basename(p),
                           "error": str(e)})
            continue
        if not skel.joints:
            frames.append({"file": os.path.basename(p),
                           "state": "no_person"})
            continue
        asmt = gait.assess(skel)
        frames.append({"file": os.path.basename(p),
                       **asmt})
    ok = [f for f in frames if "error" not in f
          and f.get("state") != "no_person"]
    res = {"frames": frames, "analyzed": len(ok),
           "count": len(files)}
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output} ({len(ok)} frames)",
              file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _cmd_modelchk(a) -> int:
    """Audit the chosen BODY_MODEL against measured ratios."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    ratios = ratio.analyze(skel, centroid=skel.centroid)
    res = modelchk.check(skel, ratios)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] == "consistent" else 1


def _cmd_stability(a) -> int:
    """Perturbation probe: joint displacement at threshold +-delta."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    res = stability.probe(bmp, est, a.model or "adult",
                          delta=a.delta)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res["state"] == "unmeasurable":
        return 1
    bad = stability.unstable(res)
    return 0 if not bad else 1


def _cmd_rig(a) -> int:
    """Animation rig: bone hierarchy, lengths, directions."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    bones = rig.build(skel)
    res = {"bones": bones,
           "hierarchy": rig.hierarchy(bones),
           "total_bone_length": rig.total_bone_length(bones),
           "frame": {"width": skel.image_width,
                     "height": skel.image_height},
           "basis": "bone endpoints observed/predicted as given; "
                    "no lengths inferred"}
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit_store(a) -> int:
    res = storechk.audit_store(a.store)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    else:
        out = {k: res[k] for k in ("verdict", "n_docs", "blind_joints",
                                   "reasons")}
        out["reasons"] = out["reasons"][:10]
        print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"store: {res['n_docs']} docs, verdict={res['verdict']} "
          f"({res['n_reasons']} reasons)", file=sys.stderr)
    return 0 if res["verdict"] != "fail" else 1


def _cmd_limbcov(a) -> int:
    """Bone-level silhouette coverage: bones crossing background."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    small = bmp.downscale(est.max_dim)
    m = est._mask(small)
    res = limbcov.check(skel, m)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res["verdict"] == "insufficient":
        return 1
    return 0 if res["verdict"] == "covered" else 1


def _cmd_consistency(a) -> int:
    """Skeleton plausibility audit: limb-length, symmetry, frame rules."""
    est = (pipeline.ROBUST_ESTIMATOR if a.robust
           else pipeline.ESTIMATOR)
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    skel = est.estimate(bmp, a.model or "adult")
    if not skel.joints:
        print("no person detected", file=sys.stderr)
        return 1
    issues = consistency.audit(skel, a.model)
    print(json.dumps({"state": "estimated",
                      "basis": "skeleton plausibility rules "
                               "(limb ratios, symmetry, frame bounds)",
                      "issues": issues,
                      "verdict": "issues" if issues else "consistent"},
                     ensure_ascii=False, indent=2))
    return 1 if issues else 0


def _cmd_calib(a) -> int:
    """Confidence calibration: measured hit rate per reported bin."""
    pairs = [evaluate.draw_case(),
             evaluate.draw_case(width=240, height=320)]
    rep = calib.report(pairs)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    # overconfidence is the dangerous direction: reporting 0.9 when the
    # empirical hit rate is 0.5. Underconfidence is merely conservative.
    # An all-empty table measured nothing — fail rather than pass mute.
    measured = any(b["n"] for b in rep["bins"])
    return 1 if rep["overconfident_bins"] or not measured else 0


def _cmd_bias(a) -> int:
    """Per-joint systematic-error profile over ground-truth fixtures."""
    est = pipeline.ESTIMATOR
    pairs = []
    for bmp, truth in (evaluate.draw_case(),
                       evaluate.draw_case(width=240, height=320)):
        pairs.append((est.estimate(bmp).joints, truth))
    rep = bias.profile(pairs)
    # an entry in joints only means a joint was observed once —
    # "insufficient" is still unmeasured. measured = at least one
    # joint cleared the sample minimum, else the gate passes on
    # zero evidence precisely when the estimator is degraded.
    worst = rep.get("worst_joint")
    rep["state"] = "estimated" if worst is not None else "unmeasured"
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    # unmeasured must not pass; a worst joint beyond the bench gate is
    # a real estimator defect
    if worst is None or worst["mean_error_px"] > 10.0:
        return 1
    return 0


def _cmd_priorchk(a) -> int:
    """Structural audit of the BODY_MODELS prior tables."""
    res = priorchk.audit()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["verdict"] == "sane" else 1


def _parse_rect(s: str):
    try:
        x0, y0, x1, y1 = (int(v) for v in s.split(","))
    except ValueError:
        raise SystemExit("rect must be x0,y0,x1,y1")
    return x0, y0, x1, y1


def _cmd_mutate(a) -> int:
    """Deterministic robustness transforms: noise/occlude/crop."""
    try:
        with open(a.image, "rb") as f:
            bmp = bitmap.decode(f.read())
    except (bitmap.UnsupportedFormat, OSError) as e:
        print(f"cannot load {a.image}: {e}", file=sys.stderr)
        return 2
    if a.noise is not None:
        out = mutate.add_noise(bmp, a.noise, seed=a.seed)
        op = {"op": "noise", "amount": a.noise, "seed": a.seed}
    elif a.occlude:
        x0, y0, x1, y1 = _parse_rect(a.occlude)
        out = mutate.occlude(bmp, x0, y0, x1, y1)
        op = {"op": "occlude", "rect": [x0, y0, x1, y1]}
    elif a.crop:
        x0, y0, x1, y1 = _parse_rect(a.crop)
        out = mutate.crop(bmp, x0, y0, x1, y1)
        op = {"op": "crop", "rect": [x0, y0, x1, y1]}
    else:
        print("specify --noise N, --occlude or --crop",
              file=sys.stderr)
        return 2
    with open(a.output, "wb") as f:
        f.write(bitmap.encode_png(out))
    print(json.dumps({**op, "output": a.output,
                      "size": [out.width, out.height]},
                     ensure_ascii=False))
    return 0


def _cmd_audit_dir(a) -> int:
    """Audit every image under a directory; print a verdict per file."""
    import os
    exts = (".png", ".bmp", ".jpg", ".jpeg", ".webp")
    paths = sorted(os.path.join(a.image, f) for f in os.listdir(a.image)
                   if f.lower().endswith(exts)
                   and os.path.isfile(os.path.join(a.image, f)))
    if not paths:
        print(f"no images under {a.image}", file=sys.stderr)
        return 1
    tally = {"pass": 0, "warn": 0, "fail": 0}
    results = []
    for p in paths:
        try:
            with open(p, "rb") as f:
                raw = f.read()
            res = selfcheck.run(raw, model=a.model, source_name=p,
                                robust=a.robust)
            tally[res["verdict"]] += 1
            results.append({"image": p, **res})
            print(f"{res['verdict']:>4}  {p}  "
                  f"{','.join(res['reasons'][:3])}")
        except (bitmap.UnsupportedFormat, OSError, ValueError) as e:
            tally["fail"] += 1
            results.append({"image": p, "verdict": "fail",
                            "reasons": [str(e)]})
            print(f"fail  {p}  {e}", file=sys.stderr)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump({"results": results, "tally": tally}, f,
                      ensure_ascii=False, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    print(f"audit: {tally['pass']} pass / {tally['warn']} warn / "
          f"{tally['fail']} fail ({len(paths)} images)",
          file=sys.stderr)
    return 0 if not tally["fail"] else 1


def _cmd_serve(a) -> int:
    try:
        rest.serve(port=a.port, store_dir=a.store, token=a.token, keys=a.keys)
    except (OSError, ValueError) as e:
        print(f"cannot start server: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_keys_issue(a) -> int:
    try:
        key = plans.issue_key(a.keys, a.plan, owner=a.owner)
    except (OSError, ValueError) as e:
        print(f"cannot issue API key: {e}", file=sys.stderr)
        return 2
    print(key)
    return 0


def _cmd_keys_usage(a) -> int:
    month = a.month or time.strftime("%Y-%m", time.gmtime())
    try:
        parsed = time.strptime(month, "%Y-%m")
        if time.strftime("%Y-%m", parsed) != month:
            raise ValueError
        now = calendar.timegm(parsed)
        meter = plans.Metering(a.keys)
        rows = meter.report(now=now)
    except (OSError, ValueError) as e:
        print(f"cannot read API usage: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def _cmd_list(a) -> int:
    for item in knowledge.KnowledgeStore(a.store).list():
        print(item["id"], item["created_at"], item.get("body_model"))
    return 0


def _cmd_validate(a) -> int:
    """Validate Knowledge JSON files against the fixed spec
    (docs/KNOWLEDGE_JSON.md). The adopter-side gate: a document that
    arrives from anywhere can be checked with the same `validate`
    the store and bundler use — no second implementation."""
    worst = 0
    for path in a.files:
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"{path}: cannot load: {e}", file=sys.stderr)
            worst = 2
            continue
        if not isinstance(doc, dict):
            print(f"{path}: invalid: not a JSON object")
            worst = max(worst, 1)
            continue
        try:
            errors = knowledge.validate(doc)
        except Exception as e:
            # validate assumes dict-shaped internals; a malformed
            # document must still fail with a reason, not a traceback
            errors = [f"unprocessable document ({e})"]
        if errors:
            print(f"{path}: invalid ({len(errors)} problem(s))")
            for e in errors:
                print(f"  - {e}")
            worst = max(worst, 1)
        else:
            print(f"{path}: valid ({doc.get('schema')})")
    return worst


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="slice", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze one image")
    a.add_argument("image")
    a.add_argument("-o", "--output")
    a.add_argument("--model", choices=sorted(BODY_MODELS), default=None,
                   help="body model to force (default: estimator's own pick)")
    a.add_argument("--robust", action="store_true",
                   help="robust profile: adaptive threshold, shadow "
                        "rejection, mask cleanup (for real photos)")
    a.add_argument("--overlay")
    a.add_argument("--store")
    a.add_argument("--multi", action="store_true",
                   help="analyze separate foreground components (JSON array out)")
    a.add_argument("--split-touching", action="store_true",
                   help="try splitting touching silhouettes (JSON array out)")
    a.set_defaults(fn=_cmd_analyze)

    b = sub.add_parser("batch", help="analyze a directory of images")
    b.add_argument("dir")
    b.add_argument("--store", required=True,
                   help="KnowledgeStore directory to write into")
    b.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    b.add_argument("-r", "--recursive", action="store_true")
    b.add_argument("--robust", action="store_true",
                   help="robust estimation profile")
    b.set_defaults(fn=_cmd_batch)

    au = sub.add_parser("audit", help="run all quality layers on one image")
    au.add_argument("image", nargs="?",
                    help="image file or directory (a store dir needs --store)")
    au.add_argument("--store",
                    help="audit a KnowledgeStore directory instead "
                         "of an image")
    au.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    au.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    au.add_argument("-o", "--output",
                    help="write the full audit JSON (all layers + doc)")
    au.set_defaults(fn=_cmd_audit)

    be = sub.add_parser(
        "bench", help="accuracy/latency gate on fixtures")
    be.add_argument("--repeats", type=int, default=1,
                    help="latency repeats per case")
    be.add_argument("--json", action="store_true",
                    help="print the raw report JSON")
    be.set_defaults(fn=_cmd_bench)

    di = sub.add_parser("diff",
                        help="diff two images or stored documents")
    di.add_argument("a", help="image path or k_<id>")
    di.add_argument("b", help="image path or k_<id>")
    di.add_argument("--store", default="knowledge",
                    help="KnowledgeStore dir for id args")
    di.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    di.add_argument("--robust", action="store_true",
                    help="robust estimation profile (image args only)")
    di.add_argument("-o", "--output",
                    help="write the diff JSON to a file")
    di.set_defaults(fn=_cmd_diff)

    pr = sub.add_parser(
        "probe", help="run one semantic layer on an image")
    pr.add_argument("layer", choices=sorted(_PROBE_LAYERS))
    pr.add_argument("image")
    pr.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    pr.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    pr.set_defaults(fn=_cmd_probe)
    mi = sub.add_parser(
        "mirror",
        help="estimator left/right consistency audit")
    mi.add_argument("image")
    mi.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    mi.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    mi.add_argument("--tolerance", type=float, default=4.0,
                    help="max per-joint drift px for 'symmetric'")
    mi.set_defaults(fn=_cmd_mirror)

    ok = sub.add_parser(
        "oks", help="COCO OKS similarity between two images")
    ok.add_argument("a", help="reference image")
    ok.add_argument("b", help="candidate image")
    ok.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    ok.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ok.set_defaults(fn=_cmd_oks)

    cd = sub.add_parser(
        "contrad", help="cross-layer contradiction audit")
    cd.add_argument("image")
    cd.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    cd.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    cd.set_defaults(fn=_cmd_contrad)

    ri = sub.add_parser(
        "reid", help="same-person check between two images")
    ri.add_argument("a")
    ri.add_argument("b")
    ri.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    ri.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ri.add_argument("--threshold", type=float,
                    default=reid.DEFAULT_THRESHOLD,
                    help="mean |feature diff| below this = same person")
    ri.set_defaults(fn=_cmd_reid)

    tr = sub.add_parser("track",
                        help="track one silhouette across ordered images")
    tr.add_argument("frames", nargs="+", help="same-size frames in time order")
    tr.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    tr.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    tr.add_argument("--max-jump-torso", type=float,
                    default=track.DEFAULT_MAX_JUMP_TORSO,
                    help="maximum link distance in torso lengths")
    tr.add_argument("--match-proportions", action="store_true",
                    help="rule out links when observed bone ratios differ")
    tr.set_defaults(fn=_cmd_track)

    d = sub.add_parser("describe",
                       help="describe one image's figure in a sentence")
    d.add_argument("image")
    d.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    d.add_argument("--robust", action="store_true",
                   help="robust estimation profile")
    d.set_defaults(fn=_cmd_describe)

    cp = sub.add_parser(
        "compare",
        help="pose distance between two images/docs")
    cp.add_argument("a")
    cp.add_argument("b")
    cp.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    cp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    cp.add_argument("--min-confidence", type=float, default=0.0)
    cp.set_defaults(fn=_cmd_compare)

    ac = sub.add_parser(
        "autocrop", help="person-bbox crop suggestion")
    ac.add_argument("image")
    ac.add_argument("--margin", type=float, default=0.1,
                    help="pad fraction around the bbox")
    ac.add_argument("--aspect",
                    help="target aspect as W:H (e.g. 3:4)")
    ac.add_argument("-o", "--output",
                    help="write the cropped PNG here")
    ac.set_defaults(fn=_cmd_autocrop)

    e = sub.add_parser("export",
                       help="render a skeleton into an external format")
    e.add_argument("image")
    e.add_argument("--format", required=True,
                   choices=["bvh", "gltf", "coco", "svg", "ascii",
                            "paf", "heatmap"])
    e.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    e.add_argument("--robust", action="store_true",
                   help="robust estimation profile")
    e.add_argument("--no-credit", action="store_true",
                   help="omit the generator <desc> line from SVG output")
    e.add_argument("-o", "--output",
                   help="output file (default: stdout)")
    e.set_defaults(fn=_cmd_export)

    ev = sub.add_parser(
        "evid", help="per-joint evidence localization")
    ev.add_argument("image")
    ev.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    ev.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ev.set_defaults(fn=_cmd_evid)

    iq = sub.add_parser(
        "imgqual", help="image evidence adequacy")
    iq.add_argument("image")
    iq.set_defaults(fn=_cmd_imgqual)

    hu = sub.add_parser(
        "human", help="person-likeness per component")
    hu.add_argument("image")
    hu.add_argument("--min-px", type=int, default=100,
                    help="min component pixels")
    hu.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    hu.set_defaults(fn=_cmd_human)

    mk = sub.add_parser(
        "mask", help="export the foreground mask PNG")
    mk.add_argument("image")
    mk.add_argument("-o", "--output", required=True)
    mk.add_argument("--cutout", action="store_true",
                    help="write an alpha cutout at full res")
    mk.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    mk.set_defaults(fn=_cmd_mask)

    li = sub.add_parser(
        "lift", help="pseudo-3D joint coordinates")
    li.add_argument("image")
    li.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    li.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    li.add_argument("-o", "--output",
                    help="write the lifted joints JSON")
    li.set_defaults(fn=_cmd_lift)

    dp = sub.add_parser(
        "depth", help="monocular 3D depth estimation (geometric foreshortening)")
    dp.add_argument("image")
    dp.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    dp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    dp.add_argument("-o", "--output",
                    help="write the 3D depth estimate JSON")
    dp.set_defaults(fn=_cmd_depth)

    sp = sub.add_parser(
        "smpl", help="fit SMPL-24 shape (betas) and pose (thetas) parameters")
    sp.add_argument("image")
    sp.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    sp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    sp.add_argument("--template", default=None,
                    help="external SMPL template JSON path")
    sp.add_argument("--iterations", type=int, default=12,
                    help="pose refinement iterations (default 12)")
    sp.add_argument("-o", "--output",
                    help="write the SMPL fit JSON")
    sp.set_defaults(fn=_cmd_smpl)

    ms = sub.add_parser(
        "mesh", help="export parametric SMPL-24 skinned mesh (glTF / GLB / OBJ)")
    ms.add_argument("image")
    ms.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    ms.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ms.add_argument("--format", choices=("gltf", "glb", "obj"), default="gltf",
                    help="output format (default gltf)")
    ms.add_argument("--template", default=None,
                    help="external SMPL joint template JSON path")
    ms.add_argument("--mesh-template", default=None,
                    help="external SMPL skinned mesh JSON path")
    ms.add_argument("--rest", action="store_true",
                    help="for OBJ: export unposed rest T-pose mesh")
    ms.add_argument("--texture", action="store_true",
                    help="bake input photo onto UV atlas and embed PNG texture in glTF/GLB")
    ms.add_argument("--texture-size", type=int, default=256,
                    help="baked UV texture resolution in pixels (default 256)")
    ms.add_argument("--morph-targets", action="store_true",
                    help="export 5 SMPL-beta morph targets (Blender Shape Keys / Unity BlendShapes)")
    ms.add_argument("--softbody", action="store_true",
                    help="add neural soft-body tissue deformation (morph target in glTF/GLB, baked in OBJ)")
    ms.add_argument("--softbody-settle", type=float, default=0.28,
                    help="static soft-body settling time in seconds (default 0.28)")
    ms.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    ms.add_argument("-o", "--output",
                    help="write mesh file (defaults to stdout for gltf/obj)")
    ms.set_defaults(fn=_cmd_mesh)

    sb = sub.add_parser(
        "softbody", help="simulate neural soft-body tissue deformation as JSON")
    sb.add_argument("image")
    sb.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    sb.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    sb.add_argument("--settle", type=float, default=0.28,
                    help="settling time in seconds (default 0.28)")
    sb.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    sb.add_argument("-o", "--output",
                    help="write the soft-body simulation JSON")
    sb.set_defaults(fn=_cmd_softbody)

    st = sub.add_parser(
        "softbody-train",
        help="train a custom neural constitutive model from JSON samples")
    st.add_argument("samples",
                    help="training samples JSON (slice.neural-constitutive-samples/1.0)")
    st.add_argument("-o", "--output", required=True,
                    help="write the trained neural constitutive model JSON")
    st.add_argument("--base-model", default=None,
                    help="continue training from this model JSON instead of the bundled prior")
    st.add_argument("--epochs", type=int, default=100,
                    help="training epochs (default 100)")
    st.add_argument("--learning-rate", type=float, default=0.02,
                    help="backpropagation learning rate (default 0.02)")
    st.add_argument("--seed", type=int, default=0,
                    help="deterministic split/shuffle seed (default 0)")
    st.add_argument("--validation-fraction", type=float, default=0.2,
                    help="holdout fraction in [0, 1) for validation loss (default 0.2)")
    st.add_argument("--sample-provenance", default=None,
                    help="override the sample file provenance embedded in the trained model")
    st.set_defaults(fn=_cmd_softbody_train)

    vr = sub.add_parser(
        "vrm",
        help="export VRM 1.0 (VRMC_vrm) humanoid avatar (.vrm) with photo UV texture and Shape Keys")
    vr.add_argument("image")
    vr.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    vr.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    vr.add_argument("--name", default="SliceAvatar",
                    help="VRM avatar title (default SliceAvatar)")
    vr.add_argument("--author", default="Slice",
                    help="VRM author metadata (default Slice)")
    vr.add_argument("--no-texture", action="store_true",
                    help="skip photo UV texture baking")
    vr.add_argument("--texture-size", type=int, default=256,
                    help="baked UV texture resolution in pixels (default 256)")
    vr.add_argument("--no-morph-targets", action="store_true",
                    help="omit SMPL-beta morph targets")
    vr.add_argument("--posed", action="store_true",
                    help="keep fitted pose instead of VRM 1.0 rest T-pose")
    vr.add_argument("--softbody", action="store_true",
                    help="add neural soft-body deformation as a weighted morph target")
    vr.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    vr.add_argument("-o", "--output", required=True,
                    help="output .vrm file path")
    vr.set_defaults(fn=_cmd_vrm)

    a3 = sub.add_parser(
        "anim3d",
        help="export multi-frame 3D SMPL-24 animation (GLB / glTF / 3D BVH)")
    a3.add_argument("images", nargs="+", help="ordered sequence of frame images")
    a3.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    a3.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    a3.add_argument("--format", choices=("glb", "gltf", "bvh", "vrma"), default="glb",
                    help="output format (default glb)")
    a3.add_argument("--fps", type=float, default=24.0,
                    help="playback frame rate (default 24)")
    a3.add_argument("--smooth", type=int, default=3,
                    help="temporal smoothing window (default 3)")
    a3.add_argument("--lock-feet", action="store_true",
                    help="snap lowest foot to ground_y=0 and damp stance foot slide")
    a3.add_argument("--softbody", action="store_true",
                    help="add continuous neural soft-body vertex animation to glTF/GLB")
    a3.add_argument("--softbody-substeps", type=int, default=4,
                    help="minimum soft-body solver substeps per frame (default 4; solver stays <=1/240s)")
    a3.add_argument("--softbody-basis", type=_morph_basis_count, default=12,
                    help="maximum compressed soft-body morph basis count (default 12; 0 keeps exact per-frame targets)")
    a3.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    a3.add_argument("-o", "--output", help="output file path")
    a3.set_defaults(fn=_cmd_anim3d)

    un = sub.add_parser(
        "unity",
        help="export Unity Humanoid package (.glb, .obj, JSON, C# postprocessor)")
    un.add_argument("images", nargs="+",
                    help="one image (static) or ordered frames (animated)")
    un.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    un.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    un.add_argument("--fps", type=float, default=24.0,
                    help="animation frame rate for multi-frame input (default 24)")
    un.add_argument("--softbody", action="store_true",
                    help="include neural soft-body deformation in GLB/OBJ assets")
    un.add_argument("--softbody-basis", type=_morph_basis_count, default=12,
                    help="maximum compressed animated soft-body morph basis count (default 12; 0 exact)")
    un.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    un.add_argument("-o", "--output", required=True,
                    help="output directory for the Unity package")
    un.set_defaults(fn=_cmd_unity)

    s3 = sub.add_parser(
        "scene3d",
        help="reconstruct multi-person 3D scene (1 image static, 2+ images animated)")
    s3.add_argument("images", nargs="+",
                    help="one image (static) or ordered frames (animated multi-person scene)")
    s3.add_argument("--model", choices=sorted(BODY_MODELS), default=None)
    s3.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    s3.add_argument("--top-k", type=int, default=4,
                    help="maximum people to reconstruct (default 4)")
    s3.add_argument("--split-touching", action="store_true",
                    help="attempt watershed splitting of touching silhouettes")
    s3.add_argument("--min-separation", type=float, default=0.45,
                    help="minimum XZ separation between people in meters (default 0.45)")
    s3.add_argument("--fps", type=float, default=24.0,
                    help="playback frame rate for multi-frame input (default 24)")
    s3.add_argument("--smooth", type=int, default=3,
                    help="temporal smoothing window for multi-frame input (default 3)")
    s3.add_argument("--no-lock-feet", action="store_true",
                    help="disable ground-contact foot locking on multi-frame scenes")
    s3.add_argument("--softbody", action="store_true",
                    help="include neural soft-body deformation in glTF/GLB/OBJ output")
    s3.add_argument("--softbody-substeps", type=int, default=4,
                    help="minimum animated soft-body solver substeps per frame (default 4)")
    s3.add_argument("--softbody-basis", type=_morph_basis_count, default=12,
                    help="maximum compressed animated soft-body morph basis count (default 12; 0 exact)")
    s3.add_argument("--neural-model", default=None,
                    help="external neural constitutive model JSON path")
    s3.add_argument("--format", choices=("glb", "gltf", "obj", "json"),
                    default="glb")
    s3.add_argument("-o", "--output", default=None,
                    help="output path (required for glb/gltf/obj)")
    s3.set_defaults(fn=_cmd_scene3d)

    pp = sub.add_parser(
        "people", help="rank foreground components as people")
    pp.add_argument("image")
    pp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    pp.add_argument("--min-frac", type=float, default=0.02,
                    help="min component fraction (default 0.02)")
    pp.set_defaults(fn=_cmd_people)

    sa = sub.add_parser(
        "sample", help="joint colour sampling (bare vs covered)")
    sa.add_argument("image")
    sa.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    sa.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    sa.set_defaults(fn=_cmd_sample)

    iks = sub.add_parser(
        "ik", help="2-bone IK solver (root,target,lengths)")
    iks.add_argument("--root", required=True, metavar="X,Y")
    iks.add_argument("--target", required=True, metavar="X,Y")
    iks.add_argument("--lengths", required=True, metavar="L1,L2")
    iks.add_argument("--bend", type=float, default=1.0,
                     help="bend direction +1/-1")
    iks.set_defaults(fn=_cmd_ik)

    dg = sub.add_parser(
        "diag", help="diagnose detection (reason codes)")
    dg.add_argument("image")
    dg.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    dg.set_defaults(fn=_cmd_diag)

    sp = sub.add_parser(
        "split", help="watershed-split fused silhouettes")
    sp.add_argument("image")
    sp.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    sp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    sp.add_argument("--top-k", type=int, default=4,
                    help="max figures")
    sp.set_defaults(fn=_cmd_split)

    ct = sub.add_parser(
        "contour", help="silhouette contour + descriptors")
    ct.add_argument("image")
    ct.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ct.add_argument("-o", "--output",
                    help="write the traced contour points JSON")
    ct.set_defaults(fn=_cmd_contour)

    df = sub.add_parser(
        "distfield", help="limb thickness via distance transform")
    df.add_argument("image")
    df.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    df.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    df.set_defaults(fn=_cmd_distfield)

    no = sub.add_parser(
        "norm", help="skeleton in another coordinate frame")
    no.add_argument("image")
    no.add_argument("--unit", action="store_true",
                    help="emit 0-1 normalized coordinates")
    no.add_argument("--resize", metavar="WxH",
                    help="emit joints scaled to WxH")
    no.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    no.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    no.add_argument("-o", "--output",
                    help="write the skeleton JSON")
    no.set_defaults(fn=_cmd_norm)

    rp = sub.add_parser(
        "repro", help="reproducibility check doc vs image")
    rp.add_argument("doc", help="a Knowledge JSON doc")
    rp.add_argument("image")
    rp.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    rp.add_argument("--tolerance", type=float, default=8.0,
                    help="position drift tolerance px")
    rp.set_defaults(fn=_cmd_repro)

    tp = sub.add_parser(
        "topology", help="silhouette topology (holes, Euler)")
    tp.add_argument("image")
    tp.add_argument("--min-hole", type=int, default=12,
                    help="min hole pixels")
    tp.set_defaults(fn=_cmd_topology)

    ga = sub.add_parser(
        "gait", help="gait phase cues over a frame dir")
    ga.add_argument("dir", help="directory of frame images")
    ga.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    ga.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    ga.add_argument("-o", "--output",
                    help="write the gait report JSON")
    ga.set_defaults(fn=_cmd_gait)

    mc = sub.add_parser(
        "modelchk", help="chosen body-model consistency audit")
    mc.add_argument("image")
    mc.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    mc.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    mc.set_defaults(fn=_cmd_modelchk)

    st = sub.add_parser(
        "stability",
        help="joint stability under threshold perturbation")
    st.add_argument("image")
    st.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    st.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    st.add_argument("--delta", type=int, default=10,
                    help="threshold perturbation (default 10)")
    st.set_defaults(fn=_cmd_stability)

    rg = sub.add_parser(
        "rig", help="animation rig export (bones + hierarchy)")
    rg.add_argument("image")
    rg.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    rg.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    rg.add_argument("-o", "--output",
                    help="write the rig JSON here")
    rg.set_defaults(fn=_cmd_rig)

    lc = sub.add_parser(
        "limbcov", help="bone coverage vs silhouette")
    lc.add_argument("image")
    lc.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    lc.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    lc.set_defaults(fn=_cmd_limbcov)

    cb = sub.add_parser(
        "calib", help="confidence calibration vs ground truth")
    cb.set_defaults(fn=_cmd_calib)

    bi = sub.add_parser(
        "bias", help="per-joint systematic vs random error profile")
    bi.set_defaults(fn=_cmd_bias)

    co = sub.add_parser(
        "consistency", help="skeleton plausibility audit")
    co.add_argument("image")
    co.add_argument("--model", choices=sorted(BODY_MODELS),
                    default=None)
    co.add_argument("--robust", action="store_true",
                    help="robust estimation profile")
    co.set_defaults(fn=_cmd_consistency)

    pc = sub.add_parser(
        "priorchk", help="BODY_MODELS structural audit")
    pc.set_defaults(fn=_cmd_priorchk)

    mu = sub.add_parser(
        "mutate", help="robustness transforms (noise/occlude/crop)")
    mu.add_argument("image")
    mu.add_argument("--noise", type=int, default=None,
                    help="uniform noise amplitude (seeded)")
    mu.add_argument("--occlude", metavar="X0,Y0,X1,Y1",
                    help="black-box occlusion rect")
    mu.add_argument("--crop", metavar="X0,Y0,X1,Y1",
                    help="crop rect")
    mu.add_argument("--seed", type=int, default=0,
                    help="noise seed (deterministic)")
    mu.add_argument("-o", "--output", required=True,
                    help="output PNG path")
    mu.set_defaults(fn=_cmd_mutate)

    s = sub.add_parser("serve", help="run the REST viewer server")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--store", default="knowledge")
    s.add_argument("--token", default=None,
                   help="require 'Authorization: Bearer TOKEN' on API "
                        "routes (default: SLICE_TOKEN env, else open)")
    s.add_argument("--keys", default=None,
                   help="require API keys from FILE with monthly quotas "
                        "(default: SLICE_KEYS env)")
    s.set_defaults(fn=_cmd_serve)

    k = sub.add_parser("keys", help="issue API keys and report usage")
    ks = k.add_subparsers(dest="keys_cmd", required=True)
    ki = ks.add_parser("issue", help="issue a key for a plan")
    ki.add_argument("--keys", required=True,
                    help="API keys configuration file")
    ki.add_argument("--plan", required=True)
    ki.add_argument("--owner", default="")
    ki.set_defaults(fn=_cmd_keys_issue)
    ku = ks.add_parser("usage", help="report usage for invoicing")
    ku.add_argument("--keys", required=True,
                    help="API keys configuration file")
    ku.add_argument("--month", default=None, help="UTC month (YYYY-MM)")
    ku.set_defaults(fn=_cmd_keys_usage)

    l = sub.add_parser("list", help="list stored knowledge")
    l.add_argument("--store", default="knowledge")
    l.set_defaults(fn=_cmd_list)

    v = sub.add_parser(
        "validate",
        help="validate Knowledge JSON files against the spec")
    v.add_argument("files", nargs="+",
                   help="Knowledge JSON file(s) to check")
    v.set_defaults(fn=_cmd_validate)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except OSError as e:
        # Input/output path mistakes (missing file, unreadable image,
        # unwritable output) are user errors, not crashes: report them
        # in the same one-line style as "unsupported image" instead of
        # dumping a traceback on the most common first-run failure.
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
