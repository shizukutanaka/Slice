"""REST layer on http.server — stdlib only, single process.

    GET  /                     viewer UI
    POST /analyze[?model=..&save=1]   raw image body -> Knowledge JSON
    POST /analyze?multi=1           -> {"people": [docs], "count": n}
    POST /audit[?model=..&robust=1]  raw image body -> self-audit JSON
    POST /depth[?model=..&robust=1]  raw image body -> monocular 3D depth JSON
    POST /smpl[?model=..&robust=1]   raw image body -> SMPL-24 theta/beta JSON
    POST /mesh[?format=gltf|glb|obj|json&model=..&robust=1&rest=1&texture=1&morph_targets=1&softbody=1] -> 3D mesh
    POST /softbody[?model=..&robust=1&settle=0.28&neural_model=<urlencoded-json>] -> neural surrogate soft-body simulation JSON
    POST /softbody-train[?epochs=100&learning_rate=0.02&seed=0&validation_fraction=0.2] -> trained neural constitutive model JSON
    POST /texture3d[?size=256&format=png|json&model=..&robust=1] -> baked UV photo texture
    POST /vrm[?texture=1&texture_size=256&morph_targets=1&posed=0&softbody=1&name=..&model=..&robust=1] -> VRM 1.0 avatar (.vrm)
    POST /anim3d[?format=glb|gltf|bvh|vrma|json&fps=24&smooth=3&lock_feet=1&softbody=1&softbody_basis=12] -> 3D animation
    POST /vrma[?fps=24&smooth=3&lock_feet=1&name=..] -> VRM Animation 1.0 (.vrma)
    POST /unity[?fps=24&softbody=1&softbody_basis=12&model=..&robust=1] -> Unity Humanoid package (.zip)
    POST /scene3d[?format=glb|gltf|obj|json&top_k=5&split_touching=1&softbody=1&softbody_basis=12] -> multi-person 3D scene

Soft-body endpoints also accept neural_model=<urlencoded slice.neural-constitutive JSON>.
    GET  /knowledge            list stored knowledge ids
    GET  /knowledge/<id>       one stored document
    GET  /overlay/<id>         PNG overlay (requires ?save=1 at analyze)
    GET  /usage                caller's monthly API usage (when metering enabled)
"""

from __future__ import annotations

import base64
import hmac
import io
import ipaddress
import json
import math
import os
import re
import tempfile
import time
import zipfile
from typing import Optional
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from . import (__version__, anim3d, bitmap, depth, knowledge, mesh, pipeline,
               plans, render, scene3d, selfcheck, smpl, softbody, texture3d,
               unity, vrm, vrma)

_VIEWER = os.path.join(os.path.dirname(__file__), "viewer.html")


def _valid_port_text(port: str) -> bool:
    if not port.isdigit():
        return False
    try:
        return int(port) <= 65535
    except ValueError:
        return False


def _host_name(value: str) -> Optional[str]:
    """Split a Host authority, rejecting anything but host[:port]."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if not value or any(ch.isspace() for ch in value):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        name, rest = value[1:end], value[end + 1:]
        if rest and (not rest.startswith(":")
                     or not _valid_port_text(rest[1:])):
            return None
        return name or None
    if value.count(":") > 1:
        return None
    name, sep, port = value.partition(":")
    if sep and not _valid_port_text(port):
        return None
    return name or None


def _is_loopback_hostname(name: Optional[str]) -> bool:
    if name in ("localhost", "localhost."):
        return True
    if not name:
        return False
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _is_loopback_host(value: str) -> bool:
    return _is_loopback_hostname(_host_name(value))


def _neural_model_json_value(raw: str, param: str) -> softbody.NeuralConstitutiveModel:
    if len(raw) > 200_000:
        raise ValueError(f"{param} JSON is too large")
    try:
        return softbody.NeuralConstitutiveModel.from_dict(json.loads(raw))
    except (TypeError, ValueError, KeyError, json.JSONDecodeError) as e:
        raise ValueError(f"invalid {param} JSON: {e}") from None


def _neural_model_from_qs(qs, param: str = "neural_model") -> Optional[softbody.NeuralConstitutiveModel]:
    """Parse an optional URL-encoded neural constitutive model JSON query value."""
    raw = (qs.get(param) or [None])[0]
    if raw in (None, ""):
        return None
    return _neural_model_json_value(raw, param)


def _is_loopback_origin(value: str) -> bool:
    """True only for a serialized http(s) origin on a loopback host."""
    if not isinstance(value, str) or value != value.strip():
        return False
    try:
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        # serialised origins have no path/query/fragment; accepting them
        # would make ambiguous strings count as browser origins
        if parsed.path or parsed.params or parsed.query or parsed.fragment:
            return False
        parsed.port  # raises ValueError for a malformed/out-of-range port
    except ValueError:
        return False
    return _is_loopback_hostname(parsed.hostname)


class Handler(BaseHTTPRequestHandler):
    store: "knowledge.KnowledgeStore" = None  # set by serve()
    # read-through cache only — the overlay PNG itself is persisted
    # beside the doc (see _save_overlay); the dict is bounded so a
    # long-running server doesn't grow it forever
    overlays: dict = {}
    OVERLAY_CACHE_MAX = 128
    token: str = None                         # bearer token; None = open
    metering: Optional["plans.Metering"] = None
    server_version = "Slice/" + __version__

    def log_message(self, fmt, *args):
        pass  # quiet; CLI prints access itself if needed

    # -- helpers ----------------------------------------------------------

    def _json(self, obj, code=200, headers=None, meter_key=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        extra_headers = dict(headers or {})
        if meter_key is not None and 200 <= code < 300:
            usage = self.metering.record(
                meter_key, now=self._billing_now)
            if usage["remaining"] is not None:
                extra_headers["X-Quota-Remaining"] = str(
                    usage["remaining"])
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra_headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body, ctype, code=200, headers=None, meter_key=None):
        extra_headers = dict(headers or {})
        if meter_key is not None and 200 <= code < 300:
            usage = self.metering.record(
                meter_key, now=self._billing_now)
            if usage["remaining"] is not None:
                extra_headers["X-Quota-Remaining"] = str(
                    usage["remaining"])
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra_headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code, msg):
        self._json({"error": msg}, code)

    def _authorized(self, path) -> bool:
        """When a token is configured, API routes require
        `Authorization: Bearer <token>`. `/` and `/health` stay open
        so the viewer page loads and probes work; the data it fetches
        is still gated."""
        if path in ("/", "/health"):
            return True
        auth = self.headers.get("Authorization", "")
        if self.metering is not None:
            if not auth.startswith("Bearer "):
                return False
            return self.metering.plan_for(auth[len("Bearer "):]) is not None
        if not self.token:
            return True
        expected = "Bearer " + self.token
        return hmac.compare_digest(auth, expected)

    def _api_key(self):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[len("Bearer "):]
        return None

    def _require_auth(self) -> bool:
        if self._authorized(urlparse(self.path).path):
            return True
        self._error(401, "unauthorized")
        return False

    def _loopback_boundary(self) -> bool:
        """Reject browser requests that only *reach* loopback by trickery.

        Binding to 127.0.0.1 keeps the network namespace local, but it does
        not stop DNS rebinding (Host is the attacker's domain) or a cross-site
        browser POST (Origin is the attacker's site). Programmatic clients do
        not send Origin, so absence stays acceptable; a present browser origin
        must itself be loopback.
        """
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or not _is_loopback_host(hosts[0]):
            self._error(400, "Host must be a loopback address")
            return False
        origins = self.headers.get_all("Origin", [])
        if origins and (len(origins) != 1
                        or not _is_loopback_origin(origins[0])):
            self._error(403, "browser origin must be loopback")
            return False
        return True

    # -- routes -----------------------------------------------------------

    def do_GET(self):
        if not self._loopback_boundary() or not self._require_auth():
            return
        path = urlparse(self.path).path
        if path == "/":
            with open(_VIEWER, "rb") as f:
                self._bytes(f.read(), "text/html; charset=utf-8")
        elif path == "/health":
            self._json({"ok": True, "version": __version__})
        elif path == "/usage":
            if self.metering is None:
                self._error(404, "metering disabled")
            else:
                self._json(self.metering.usage(self._api_key()))
        elif path == "/knowledge":
            self._json({"items": self.store.list()})
        elif path.startswith("/knowledge/"):
            kid = path.rsplit("/", 1)[-1]
            try:
                self._json(self.store.get(kid))
            except KeyError:
                self._error(404, "not found")
        elif path.startswith("/overlay/"):
            kid = path.rsplit("/", 1)[-1].removesuffix(".png")
            png = self._get_overlay(kid)
            if png:
                self._bytes(png, "image/png")
            else:
                self._error(404, "no overlay")
        else:
            self._error(404, "not found")

    def do_POST(self):
        if not self._loopback_boundary() or not self._require_auth():
            return
        url = urlparse(self.path)
        if url.path not in ("/analyze", "/audit", "/depth", "/smpl", "/mesh",
                            "/softbody", "/softbody-train", "/texture3d", "/vrm", "/vrma",
                            "/anim3d", "/unity", "/scene3d"):
            return self._error(404, "not found")
        meter_key = (self._api_key()
                     if self.metering is not None else None)
        if meter_key is not None:
            self._billing_now = time.time()
            if not self.metering.allowed(
                    meter_key, now=self._billing_now):
                return self._json({
                    "error": "quota exceeded",
                    "usage": self.metering.usage(
                        meter_key, now=self._billing_now),
                }, 429)
        content_length = self.headers.get("Content-Length")
        if content_length is None:
            length = 0
        elif re.fullmatch(r"[+-]?[0-9]+", content_length) is None:
            return self._error(400, "invalid Content-Length")
        else:
            try:
                length = int(content_length)
            except ValueError:
                return self._error(400, "invalid Content-Length")
        if not 0 < length <= 25 * 1024 * 1024:
            return self._error(400, "empty or >25MB body")
        raw = self.rfile.read(length)
        qs = parse_qs(url.query)
        model = (qs.get("model") or [None])[0]
        if url.path == "/audit":
            return self._audit(raw, qs, model, meter_key)
        if url.path == "/depth":
            return self._depth(raw, qs, model, meter_key)
        if url.path == "/smpl":
            return self._smpl(raw, qs, model, meter_key)
        if url.path == "/mesh":
            return self._mesh(raw, qs, model, meter_key)
        if url.path == "/softbody":
            return self._softbody(raw, qs, model, meter_key)
        if url.path == "/softbody-train":
            return self._softbody_train(raw, qs, meter_key)
        if url.path == "/texture3d":
            return self._texture3d(raw, qs, model, meter_key)
        if url.path == "/vrm":
            return self._vrm(raw, qs, model, meter_key)
        if url.path == "/vrma":
            qs_vrma = dict(qs)
            qs_vrma["format"] = ["vrma"]
            return self._anim3d(raw, qs_vrma, model, meter_key)
        if url.path == "/anim3d":
            return self._anim3d(raw, qs, model, meter_key)
        if url.path == "/unity":
            return self._unity(raw, qs, model, meter_key)
        if url.path == "/scene3d":
            return self._scene3d(raw, qs, model, meter_key)
        if qs.get("multi"):
            return self._analyze_multi(raw, qs, model, meter_key)
        try:
            doc = pipeline.analyze(raw, model=model,
                                   source_name=self.headers.get(
                                       "X-Image-Name", ""),
                                   robust=bool(qs.get("robust")))
        except bitmap.UnsupportedFormat as e:
            return self._error(415, str(e))
        except Exception as e:  # noqa: BLE001 - API must not 500-blank
            return self._error(422, f"analysis failed: {e}")
        out = pipeline.strip_runtime(doc)
        if qs.get("save"):
            kid = self.store.save(out)
            out["overlay_url"] = f"/overlay/{kid}.png"
            if doc["_skeleton"].joints:
                self._save_overlay(kid, render.overlay_png(
                    doc["_bitmap"], doc["_skeleton"]))
        self._json(out, meter_key=meter_key)

    def _audit(self, raw, qs, model, meter_key=None):
        try:
            res = selfcheck.run(
                raw, model=model,
                source_name=self.headers.get("X-Image-Name", ""),
                robust=bool(qs.get("robust")))
        except bitmap.UnsupportedFormat as e:
            return self._error(415, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(422, f"audit failed: {e}")
        self._json(res, meter_key=meter_key)

    def _estimate_bmp_and_skeleton(self, raw, qs, model):
        try:
            bmp = bitmap.decode(raw)
        except bitmap.UnsupportedFormat as e:
            self._error(415, str(e))
            return None, None
        except Exception as e:  # noqa: BLE001
            self._error(422, f"decode failed: {e}")
            return None, None
        est = (pipeline.ROBUST_ESTIMATOR if qs.get("robust")
               else pipeline.ESTIMATOR)
        skel = est.estimate(bmp, model or "adult")
        if not skel.joints:
            self._error(422, "no person detected")
            return None, None
        return bmp, skel

    def _estimate_skeleton(self, raw, qs, model):
        _, skel = self._estimate_bmp_and_skeleton(raw, qs, model)
        return skel

    def _depth(self, raw, qs, model, meter_key=None):
        skel = self._estimate_skeleton(raw, qs, model)
        if skel is None:
            return
        self._json(depth.estimate(skel, model=model), meter_key=meter_key)

    def _smpl(self, raw, qs, model, meter_key=None):
        skel = self._estimate_skeleton(raw, qs, model)
        if skel is None:
            return
        self._json(smpl.fit(skel, model=model), meter_key=meter_key)

    def _softbody(self, raw, qs, model, meter_key=None):
        try:
            settle = float((qs.get("settle") or [0.28])[0])
        except ValueError:
            return self._error(400, "invalid settle")
        if settle <= 0 or settle > 5.0:
            return self._error(400, "settle must be in (0, 5] seconds")
        bmp, skel = self._estimate_bmp_and_skeleton(raw, qs, model)
        if skel is None:
            return
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(skel, depth_result=d_res, model=model)
        try:
            neural = _neural_model_from_qs(qs)
        except ValueError as e:
            return self._error(400, str(e))
        res = softbody.simulate_mesh(fit_res, neural_model=neural, settle_seconds=settle)
        return self._json(res, meter_key=meter_key)

    def _softbody_train(self, raw, qs, meter_key=None):
        """Train a neural constitutive model from a JSON sample document."""
        try:
            epochs = int((qs.get("epochs") or [100])[0])
            learning_rate = float((qs.get("learning_rate") or [0.02])[0])
            seed = int((qs.get("seed") or [0])[0])
            validation_fraction = float((qs.get("validation_fraction") or [0.2])[0])
        except (TypeError, ValueError):
            return self._error(400, "invalid softbody training parameters")
        if not 1 <= epochs <= 5000:
            return self._error(400, "epochs must be between 1 and 5000")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0 or learning_rate > 1.0:
            return self._error(400, "learning_rate must be positive, finite, and at most 1")
        if not math.isfinite(validation_fraction) or not 0.0 <= validation_fraction < 1.0:
            return self._error(400, "validation_fraction must be in [0, 1)")

        sample_provenance = (qs.get("sample_provenance") or [None])[0]
        if sample_provenance is not None and len(sample_provenance) > 1600:
            return self._error(400, "sample_provenance is too long")
        sample_name = (qs.get("sample_name") or ["REST training samples"])[0]
        if len(sample_name) > 160:
            return self._error(400, "sample_name is too long")
        try:
            base_model = _neural_model_from_qs(qs, "base_model")
        except ValueError as e:
            return self._error(400, str(e))
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            return self._error(400, f"invalid training samples JSON: {e}")
        try:
            samples, embedded_provenance = softbody.parse_training_samples(doc)
        except ValueError as e:
            return self._error(400, f"invalid training samples: {e}")
        if len(samples) > 100_000:
            return self._error(400, "training samples are limited to 100000 rows")
        if len(samples) * epochs > 2_000_000:
            return self._error(400, "training work is limited to 2000000 sample-epochs")
        try:
            model_doc, report = softbody.train_constitutive_model(
                samples,
                embedded_provenance=embedded_provenance,
                base_model=base_model,
                epochs=epochs,
                learning_rate=learning_rate,
                seed=seed,
                validation_fraction=validation_fraction,
                sample_provenance_override=sample_provenance,
                source_name=sample_name,
            )
        except ValueError as e:
            return self._error(400, f"cannot train neural model: {e}")
        return self._json(
            model_doc,
            headers={"X-Slice-Neural-Model-Fingerprint": report["fingerprint_sha256"]},
            meter_key=meter_key,
        )

    def _mesh(self, raw, qs, model, meter_key=None):
        fmt = ((qs.get("format") or ["gltf"])[0] or "gltf").lower()
        if fmt not in ("gltf", "glb", "obj", "json"):
            return self._error(400, f"unsupported mesh format: {fmt}")
        bmp, skel = self._estimate_bmp_and_skeleton(raw, qs, model)
        if skel is None:
            return
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(skel, depth_result=d_res, model=model)
        want_sb = bool(qs.get("softbody"))
        try:
            sb_settle = float((qs.get("softbody_settle") or [0.28])[0])
        except ValueError:
            return self._error(400, "invalid softbody_settle")
        if want_sb and (sb_settle <= 0 or sb_settle > 5.0):
            return self._error(400, "softbody_settle must be in (0, 5] seconds")
        neural = None
        if want_sb:
            try:
                neural = _neural_model_from_qs(qs)
            except ValueError as e:
                return self._error(400, str(e))
        sb_res = (
            softbody.simulate_mesh(fit_res, neural_model=neural, settle_seconds=sb_settle)
            if want_sb else None
        )
        sb_report = softbody.compact_report(sb_res) if sb_res is not None else None
        sb_targets = ([{
            "name": "NeuralSurrogateSoftBody",
            "deltas": sb_res["rest_deltas"],
            "weight": 1.0,
        }] if sb_res is not None else None)
        want_tex = bool(qs.get("texture"))
        want_morph = bool(qs.get("morph_targets"))
        try:
            tex_size = int((qs.get("texture_size") or [256])[0])
        except ValueError:
            return self._error(400, "invalid texture_size")
        tex_res = None
        if want_tex:
            try:
                tex_res = texture3d.bake_texture_from_image(
                    bmp, skel, fit_res, depth_result=d_res, size=tex_size
                )
            except ValueError as e:
                return self._error(400, str(e))
        if fmt == "json":
            rest_mesh = mesh.build_mesh(fit_res["betas"])
            fk = smpl.forward_kinematics(
                fit_res["betas"], fit_res["thetas"], fit_res["transl"]
            )
            posed = mesh.skin_mesh(rest_mesh, fk)
            if sb_res is not None:
                posed = dict(posed)
                posed["vertices"] = [tuple(map(float, v)) for v in sb_res["vertices"]]
                posed["normals"] = mesh._compute_normals(posed["vertices"], posed["faces"])
            payload = {
                "schema": "slice.smpl.mesh.preview/1.0",
                "state": fit_res["state"],
                "basis": posed["basis"],
                "fit_error_m": fit_res["fit_error_m"],
                "depth_spread_m": d_res["depth_spread_m"],
                "camera_yaw_deg": d_res["camera_yaw_deg"],
                "vertices": [[round(c, 4) for c in v] for v in posed["vertices"]],
                "normals": [[round(c, 4) for c in n] for n in posed["normals"]],
                "faces": [list(f) for f in posed["faces"]],
                "joints_3d": [[round(c, 4) for c in p] for p in fk["joints"]],
                "smpl_joints": list(smpl.SMPL_JOINTS),
                "smpl_parents": list(smpl.SMPL_PARENTS),
                "softbody": sb_report,
            }
            if want_morph:
                m_targets = []
                base_v = posed["vertices"]
                for t_name, b_idx, b_delta in mesh.MORPH_TARGET_SPECS:
                    alt_betas = list(fit_res["betas"])
                    alt_betas[b_idx] = float(alt_betas[b_idx]) + float(b_delta)
                    alt_rest = mesh.build_mesh(alt_betas)
                    alt_fk = smpl.forward_kinematics(
                        alt_betas, fit_res["thetas"], fit_res["transl"]
                    )
                    alt_posed = mesh.skin_mesh(alt_rest, alt_fk)
                    deltas = [
                        [round(a[0] - b[0], 4), round(a[1] - b[1], 4), round(a[2] - b[2], 4)]
                        for a, b in zip(alt_posed["vertices"], base_v)
                    ]
                    m_targets.append({"name": t_name, "deltas": deltas})
                payload["morph_targets"] = m_targets
            if tex_res is not None:
                tex_bmp = bitmap.decode(tex_res["png_bytes"])
                uvs = rest_mesh.get("uvs") or mesh.compute_uvs(rest_mesh["vertices"])
                tw, th = tex_bmp.width, tex_bmp.height
                vcols = []
                for u, v in uvs:
                    tx = max(0, min(tw - 1, int(round(u * (tw - 1)))))
                    ty = max(0, min(th - 1, int(round(v * (th - 1)))))
                    r, g, b, _ = tex_bmp.get(tx, ty)
                    vcols.append([r, g, b])
                payload["vertex_colors"] = vcols
                payload["observed_texel_ratio"] = tex_res["observed_texel_ratio"]
            return self._json(payload, meter_key=meter_key)
        tex_png = tex_res["png_bytes"] if tex_res is not None else None
        if fmt == "glb":
            blob = mesh.export_skinned_glb(
                fit_res, texture_png=tex_png, include_morph_targets=want_morph,
                extra_morph_targets=sb_targets, softbody_report=sb_report,
            )
            return self._bytes(
                blob, "model/gltf-binary",
                headers={"Content-Disposition": 'attachment; filename="slice_body.glb"'},
                meter_key=meter_key,
            )
        if fmt == "obj":
            if want_sb and bool(qs.get("rest")):
                return self._error(400, "softbody OBJ export requires the fitted pose; omit rest=1")
            text = mesh.export_obj(
                fit_res, posed=not bool(qs.get("rest")), softbody_result=sb_res,
            )
            return self._bytes(
                text.encode("utf-8"), "text/plain; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="slice_body.obj"'},
                meter_key=meter_key,
            )
        text = mesh.export_skinned_gltf(
            fit_res, texture_png=tex_png, include_morph_targets=want_morph,
            extra_morph_targets=sb_targets, softbody_report=sb_report,
        )
        return self._bytes(
            text.encode("utf-8"), "model/gltf+json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="slice_body.gltf"'},
            meter_key=meter_key,
        )

    def _texture3d(self, raw, qs, model, meter_key=None):
        fmt = ((qs.get("format") or ["png"])[0] or "png").lower()
        if fmt not in ("png", "json"):
            return self._error(400, f"unsupported texture3d format: {fmt}")
        try:
            size = int((qs.get("size") or [256])[0])
        except ValueError:
            return self._error(400, "invalid size")
        bmp, skel = self._estimate_bmp_and_skeleton(raw, qs, model)
        if skel is None:
            return
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(skel, depth_result=d_res, model=model)
        try:
            tex = texture3d.bake_texture_from_image(
                bmp, skel, fit_res, depth_result=d_res, size=size
            )
        except ValueError as e:
            return self._error(400, str(e))
        if fmt == "json":
            return self._json({
                "schema": tex["schema"],
                "state": tex["state"],
                "basis": tex["basis"],
                "width": tex["width"],
                "height": tex["height"],
                "covered_texels": tex["covered_texels"],
                "observed_texel_ratio": tex["observed_texel_ratio"],
                "png_base64": base64.b64encode(tex["png_bytes"]).decode("ascii"),
            }, meter_key=meter_key)
        return self._bytes(
            tex["png_bytes"], "image/png",
            headers={"Content-Disposition": 'attachment; filename="slice_texture.png"'},
            meter_key=meter_key,
        )

    def _vrm(self, raw, qs, model, meter_key=None):
        try:
            tex_size = int((qs.get("texture_size") or [256])[0])
        except ValueError:
            return self._error(400, "invalid texture_size")
        bmp, skel = self._estimate_bmp_and_skeleton(raw, qs, model)
        if skel is None:
            return
        d_res = depth.estimate(skel, model=model)
        fit_res = smpl.fit(skel, depth_result=d_res, model=model)
        bake_tex = (qs.get("texture") or ["1"])[0] not in ("0", "false", "False")
        inc_morph = (qs.get("morph_targets") or ["1"])[0] not in ("0", "false", "False")
        posed = (qs.get("posed") or ["0"])[0] in ("1", "true", "True")
        name = (qs.get("name") or ["SliceAvatar"])[0] or "SliceAvatar"
        neural = None
        if bool(qs.get("softbody")):
            try:
                neural = _neural_model_from_qs(qs)
            except ValueError as e:
                return self._error(400, str(e))
        try:
            blob = vrm.export_vrm_from_image(
                bmp,
                skel,
                fit_res,
                depth_result=d_res,
                name=name,
                bake_texture=bake_tex,
                texture_size=tex_size,
                include_morph_targets=inc_morph,
                rest_pose=not posed,
                include_softbody=bool(qs.get("softbody")),
                neural_model=neural,
            )
        except ValueError as e:
            return self._error(400, str(e))
        return self._bytes(
            blob, "model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="slice_avatar.vrm"'},
            meter_key=meter_key,
        )

    def _decode_frame_sequence(self, raw, qs, model):
        """Parse JSON `{"frames": ["<base64>", ...], "fps": 24, "smooth": 3}`."""
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._error(400, f"expected JSON frame sequence: {e}")
            return None
        if not isinstance(body, dict) or not isinstance(body.get("frames"), list):
            self._error(400, "JSON body must contain a 'frames' list")
            return None
        frames_b64 = body["frames"]
        if not frames_b64 or len(frames_b64) > 120:
            self._error(400, "frames must contain between 1 and 120 images")
            return None
        try:
            fps = float(body.get("fps") or (qs.get("fps") or [24.0])[0])
            smooth = int(body.get("smooth") or (qs.get("smooth") or [3])[0])
        except (TypeError, ValueError):
            self._error(400, "invalid fps or smooth parameter")
            return None
        if fps <= 0:
            self._error(400, "fps must be positive")
            return None

        est = (pipeline.ROBUST_ESTIMATOR if qs.get("robust")
               else pipeline.ESTIMATOR)
        skels = []
        for idx, item in enumerate(frames_b64):
            if not isinstance(item, str):
                self._error(400, f"frame {idx} must be a base64 string")
                return None
            b64_part = item.split(",", 1)[1] if item.startswith("data:") and "," in item else item
            try:
                img_bytes = base64.b64decode(b64_part)
            except Exception as e:  # noqa: BLE001
                self._error(400, f"frame {idx} invalid base64: {e}")
                return None
            try:
                bmp = bitmap.decode(img_bytes)
            except bitmap.UnsupportedFormat as e:
                self._error(415, f"frame {idx}: {e}")
                return None
            except Exception as e:  # noqa: BLE001
                self._error(422, f"frame {idx} decode failed: {e}")
                return None
            skel = est.estimate(bmp, model or "adult")
            if skel.joints:
                skels.append(skel)
        if not skels:
            self._error(422, "no person detected in any frame")
            return None
        return skels, fps, max(1, smooth)

    def _anim3d(self, raw, qs, model, meter_key=None):
        fmt = ((qs.get("format") or ["glb"])[0] or "glb").lower()
        if fmt not in ("glb", "gltf", "bvh", "vrma", "json"):
            return self._error(400, f"unsupported anim3d format: {fmt}")
        parsed = self._decode_frame_sequence(raw, qs, model)
        if parsed is None:
            return
        skels, fps, smooth = parsed
        lock_feet = bool(qs.get("lock_feet"))
        clip = anim3d.fit_sequence(
            skels, fps=fps, smooth_window=smooth, model=model,
            lock_feet=lock_feet,
        )
        want_sb = bool(qs.get("softbody"))
        try:
            sb_substeps = int((qs.get("softbody_substeps") or [4])[0])
            sb_basis = int((qs.get("softbody_basis") or [12])[0])
        except ValueError:
            return self._error(400, "invalid softbody_substeps or softbody_basis")
        if want_sb and not 1 <= sb_substeps <= 16:
            return self._error(400, "softbody_substeps must be between 1 and 16")
        if not 0 <= sb_basis <= 128:
            return self._error(400, "softbody_basis must be between 0 and 128")
        if want_sb and fmt in ("bvh", "vrma"):
            return self._error(400, "softbody vertex deformation is only supported for glb, gltf, and json")
        neural = None
        if want_sb:
            try:
                neural = _neural_model_from_qs(qs)
            except ValueError as e:
                return self._error(400, str(e))
        sb_clip = (
            softbody.simulate_clip(
                clip, neural_model=neural, substeps_per_frame=sb_substeps,
            )
            if want_sb else None
        )
        if fmt == "json":
            rest_mesh = mesh.build_mesh(clip["betas"])
            frames_out = []
            sb_frames = (sb_clip or {}).get("frames") or []
            for fr in clip["frames"]:
                fk = smpl.forward_kinematics(
                    clip["betas"], fr["thetas"], fr["transl"]
                )
                posed = mesh.skin_mesh(rest_mesh, fk)
                if sb_frames:
                    posed = dict(posed)
                    posed["vertices"] = [tuple(map(float, v)) for v in sb_frames[fr["frame"]]["vertices"]]
                frames_out.append({
                    "frame": fr["frame"],
                    "time_s": fr["time_s"],
                    "fit_error_m": fr["fit_error_m"],
                    "vertices": [[round(c, 4) for c in v] for v in posed["vertices"]],
                    "joints_3d": [[round(c, 4) for c in p] for p in fk["joints"]],
                })
            payload = {
                "schema": "slice.anim3d.preview/1.0",
                "state": clip["state"],
                "basis": clip["basis"],
                "fps": clip["fps"],
                "frame_count": len(frames_out),
                "duration_s": round(max(0, len(frames_out) - 1) / max(1e-6, float(clip["fps"])), 4),
                "faces": [list(f) for f in rest_mesh["faces"]],
                "smpl_joints": list(smpl.SMPL_JOINTS),
                "smpl_parents": list(smpl.SMPL_PARENTS),
                "foot_lock": clip.get("foot_lock"),
                "softbody": softbody.compact_report(sb_clip) if sb_clip is not None else None,
                "frames": frames_out,
            }
            return self._json(payload, meter_key=meter_key)
        if fmt == "vrma":
            anim_name = (qs.get("name") or ["SliceMotion"])[0] or "SliceMotion"
            blob = vrma.export_vrma_bytes(clip, name=anim_name)
            return self._bytes(
                blob, "model/gltf-binary",
                headers={"Content-Disposition": 'attachment; filename="slice_motion.vrma"'},
                meter_key=meter_key,
            )
        if fmt == "bvh":
            text = anim3d.export_bvh_3d(clip)
            return self._bytes(
                text.encode("utf-8"), "text/plain; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="slice_motion_3d.bvh"'},
                meter_key=meter_key,
            )
        if fmt == "gltf":
            text = anim3d.export_animated_gltf(
                clip, softbody_result=sb_clip, softbody_basis=sb_basis,
            )
            return self._bytes(
                text.encode("utf-8"), "model/gltf+json; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="slice_motion.gltf"'},
                meter_key=meter_key,
            )
        blob = anim3d.export_animated_glb(
            clip, softbody_result=sb_clip, softbody_basis=sb_basis,
        )
        return self._bytes(
            blob, "model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="slice_motion.glb"'},
            meter_key=meter_key,
        )

    def _unity(self, raw, qs, model, meter_key=None):
        """Export a Unity Humanoid package (.zip) from 1 image or JSON frame sequence."""
        if raw.lstrip().startswith(b"{"):
            parsed = self._decode_frame_sequence(raw, qs, model)
            if parsed is None:
                return
            skels, fps, _ = parsed
            payload = skels[0] if len(skels) == 1 else skels
        else:
            skel = self._estimate_skeleton(raw, qs, model)
            if skel is None:
                return
            try:
                fps = float((qs.get("fps") or [24.0])[0])
            except ValueError:
                return self._error(400, "invalid fps parameter")
            payload = skel

        try:
            sb_basis = int((qs.get("softbody_basis") or [12])[0])
        except ValueError:
            return self._error(400, "invalid softbody_basis")
        if not 0 <= sb_basis <= 128:
            return self._error(400, "softbody_basis must be between 0 and 128")

        neural = None
        if bool(qs.get("softbody")):
            try:
                neural = _neural_model_from_qs(qs)
            except ValueError as e:
                return self._error(400, str(e))
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as td:
            unity.export_unity_package(
                payload, td, fps=fps, model=model,
                include_softbody=bool(qs.get("softbody")),
                softbody_basis=sb_basis,
                neural_model=neural,
            )
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(td):
                    for fname in sorted(files):
                        full = os.path.join(root, fname)
                        rel = os.path.relpath(full, td)
                        zf.write(full, arcname=rel)
        return self._bytes(
            buf.getvalue(), "application/zip",
            headers={"Content-Disposition": 'attachment; filename="slice_unity_package.zip"'},
            meter_key=meter_key,
        )

    def _scene3d(self, raw, qs, model, meter_key=None):
        """Reconstruct a multi-person 3D metric scene and export GLB/glTF/OBJ/JSON."""
        fmt = ((qs.get("format") or ["glb"])[0] or "glb").lower()
        if fmt not in ("glb", "gltf", "obj", "json"):
            return self._error(400, f"unsupported scene3d format: {fmt}")
        try:
            top_k = int((qs.get("top_k") or [5])[0])
            min_sep = float((qs.get("min_separation") or [0.45])[0])
        except ValueError:
            return self._error(400, "invalid top_k or min_separation parameter")
        if not 1 <= top_k <= 16 or min_sep < 0:
            return self._error(400, "top_k must be 1..16 and min_separation >= 0")
        try:
            sb_substeps = int((qs.get("softbody_substeps") or [4])[0])
            sb_basis = int((qs.get("softbody_basis") or [12])[0])
        except ValueError:
            return self._error(400, "invalid softbody_substeps or softbody_basis")
        if not 1 <= sb_substeps <= 16:
            return self._error(400, "softbody_substeps must be between 1 and 16")
        if not 0 <= sb_basis <= 128:
            return self._error(400, "softbody_basis must be between 0 and 128")
        want_sb = bool(qs.get("softbody"))
        neural = None
        if want_sb:
            try:
                neural = _neural_model_from_qs(qs)
            except ValueError as e:
                return self._error(400, str(e))

        est = (pipeline.ROBUST_ESTIMATOR if qs.get("robust")
               else pipeline.ESTIMATOR)
        fn = est.estimate_split if qs.get("split_touching") else est.estimate_multi

        if raw.lstrip().startswith(b"{"):
            if fmt == "obj":
                return self._error(400, "obj format is only supported for single-frame scene3d")
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:  # noqa: BLE001
                return self._error(400, f"expected JSON frame sequence: {e}")
            if not isinstance(body, dict) or not isinstance(body.get("frames"), list):
                return self._error(400, "JSON body must contain a 'frames' list")
            frames_b64 = body["frames"]
            if not frames_b64 or len(frames_b64) > 120:
                return self._error(400, "frames must contain between 1 and 120 images")
            try:
                fps = float(body.get("fps") or (qs.get("fps") or [24.0])[0])
                smooth = int(body.get("smooth") or (qs.get("smooth") or [3])[0])
            except (TypeError, ValueError):
                return self._error(400, "invalid fps or smooth parameter")
            if fps <= 0:
                return self._error(400, "fps must be positive")
            frame_skels = []
            for idx, item in enumerate(frames_b64):
                if not isinstance(item, str):
                    return self._error(400, f"frame {idx} must be a base64 string")
                b64_part = item.split(",", 1)[1] if item.startswith("data:") and "," in item else item
                try:
                    img_bytes = base64.b64decode(b64_part)
                    bmp = bitmap.decode(img_bytes)
                except bitmap.UnsupportedFormat as e:
                    return self._error(415, f"frame {idx}: {e}")
                except Exception as e:  # noqa: BLE001
                    return self._error(422, f"frame {idx} decode failed: {e}")
                frame_skels.append(fn(bmp, model or "adult", top_k=top_k))
            lock_feet = not bool(qs.get("no_lock_feet"))
            anim_scene = scene3d.reconstruct_animated_scene(
                frame_skels,
                fps=fps,
                smooth_window=max(1, smooth),
                model=model,
                min_separation_m=min_sep,
                lock_feet=lock_feet,
            )
            if anim_scene["person_count"] == 0:
                return self._error(422, "no person detected in any frame")
            if fmt == "json":
                return self._json(anim_scene, meter_key=meter_key)
            if fmt == "gltf":
                text = scene3d.export_animated_scene_gltf(
                    anim_scene,
                    include_softbody=want_sb,
                    softbody_substeps=sb_substeps,
                    softbody_basis=sb_basis,
                    neural_model=neural,
                )
                return self._bytes(
                    text.encode("utf-8"), "model/gltf+json; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="slice_scene_anim.gltf"'},
                    meter_key=meter_key,
                )
            blob = scene3d.export_animated_scene_glb(
                anim_scene,
                include_softbody=want_sb,
                softbody_substeps=sb_substeps,
                softbody_basis=sb_basis,
                neural_model=neural,
            )
            return self._bytes(
                blob, "model/gltf-binary",
                headers={"Content-Disposition": 'attachment; filename="slice_scene_anim.glb"'},
                meter_key=meter_key,
            )

        try:
            bmp = bitmap.decode(raw)
        except bitmap.UnsupportedFormat as e:
            return self._error(415, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(422, f"decode failed: {e}")

        skels = fn(bmp, model or "adult", top_k=top_k)
        scene = scene3d.reconstruct_scene(
            skels, model=model, min_separation_m=min_sep
        )
        if scene["person_count"] == 0:
            return self._error(422, "no person detected")
        if fmt == "json":
            people_out = []
            palette = scene3d._PERSON_PALETTE
            for idx, p in enumerate(scene["people"]):
                fit_res = p["smpl_fit"]
                rest_mesh = mesh.build_mesh(fit_res["betas"])
                fk = smpl.forward_kinematics(
                    fit_res["betas"], fit_res["thetas"], fit_res["transl"]
                )
                posed = mesh.skin_mesh(rest_mesh, fk)
                sb_res = None
                if want_sb:
                    sb_res = softbody.simulate_mesh(fit_res, neural_model=neural)
                    posed = dict(posed)
                    posed["vertices"] = [tuple(map(float, v)) for v in sb_res["vertices"]]
                rgba = palette[idx % len(palette)]
                people_out.append({
                    "index": p["index"],
                    "name": p["name"],
                    "color": [int(round(rgba[0] * 255)),
                              int(round(rgba[1] * 255)),
                              int(round(rgba[2] * 255))],
                    "world_offset_m": p["world_offset_m"],
                    "camera_distance_m": p["camera_distance_m"],
                    "fit_error_m": fit_res["fit_error_m"],
                    "vertices": [[round(c, 4) for c in v] for v in posed["vertices"]],
                    "faces": [list(f) for f in posed["faces"]],
                    "joints_3d": [[round(c, 4) for c in pt] for pt in fk["joints"]],
                    "softbody": softbody.compact_report(sb_res) if sb_res is not None else None,
                })
            payload = {
                "schema": "slice.scene3d.preview/1.0",
                "state": scene["state"],
                "basis": scene["basis"],
                "person_count": scene["person_count"],
                "ground_y_m": scene["ground_y_m"],
                "pairwise_distances_m": scene["pairwise_distances_m"],
                "smpl_joints": list(smpl.SMPL_JOINTS),
                "smpl_parents": list(smpl.SMPL_PARENTS),
                "people": people_out,
            }
            return self._json(payload, meter_key=meter_key)
        if fmt == "obj":
            text = scene3d.export_scene_obj(scene, include_softbody=want_sb, neural_model=neural)
            return self._bytes(
                text.encode("utf-8"), "text/plain; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="slice_scene.obj"'},
                meter_key=meter_key,
            )
        if fmt == "gltf":
            text = scene3d.export_scene_gltf(scene, include_softbody=want_sb, neural_model=neural)
            return self._bytes(
                text.encode("utf-8"), "model/gltf+json; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="slice_scene.gltf"'},
                meter_key=meter_key,
            )
        blob = scene3d.export_scene_glb(scene, include_softbody=want_sb, neural_model=neural)
        return self._bytes(
            blob, "model/gltf-binary",
            headers={"Content-Disposition": 'attachment; filename="slice_scene.glb"'},
            meter_key=meter_key,
        )

    def _overlay_path(self, kid: str) -> str:
        return os.path.join(self.store.root, kid + ".overlay.png")

    def _cache_overlay(self, kid: str, png: bytes) -> None:
        if len(self.overlays) >= self.OVERLAY_CACHE_MAX:
            # insertion-ordered dict: drop the oldest entry
            self.overlays.pop(next(iter(self.overlays)))
        self.overlays[kid] = png

    def _save_overlay(self, kid: str, png: bytes) -> None:
        # persist beside the doc (tmp+replace, same as store.save) so
        # overlay_url survives a restart — memory is just a cache
        tmp = self._overlay_path(kid) + ".tmp"
        with open(tmp, "wb") as f:
            f.write(png)
        os.replace(tmp, self._overlay_path(kid))
        self._cache_overlay(kid, png)

    def _get_overlay(self, kid: str):
        png = self.overlays.get(kid)
        if png is None and re.fullmatch(r"k_[0-9a-f]{12}", kid):
            try:
                with open(self._overlay_path(kid), "rb") as f:
                    png = f.read()
                self._cache_overlay(kid, png)
            except OSError:
                png = None
        return png

    def _analyze_multi(self, raw, qs, model, meter_key=None):
        try:
            docs = pipeline.analyze_multi(
                raw, model=model,
                source_name=self.headers.get("X-Image-Name", ""),
                robust=bool(qs.get("robust")))
        except bitmap.UnsupportedFormat as e:
            return self._error(415, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(422, f"analysis failed: {e}")
        people = []
        for d in docs:
            out = pipeline.strip_runtime(d)
            if qs.get("save"):
                kid = self.store.save(out)
                out["overlay_url"] = f"/overlay/{kid}.png"
                if d["_skeleton"].joints:
                    self._save_overlay(kid, render.overlay_png(
                        d["_bitmap"], d["_skeleton"]))
            people.append(out)
        self._json({"people": people, "count": len(people)},
                   meter_key=meter_key)


def serve(port: int = 8000, store_dir: str = "knowledge",
          token: str = None, keys: str = None):
    keys = keys or os.environ.get("SLICE_KEYS")
    if keys and not os.path.isfile(keys):
        raise ValueError(
            f"API keys file not found: {keys} "
            "(create one with 'slice keys issue')")
    Handler.store = knowledge.KnowledgeStore(store_dir)
    Handler.token = token or os.environ.get("SLICE_TOKEN")
    Handler.metering = plans.Metering(keys) if keys else None
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Slice {__version__} listening on http://127.0.0.1:{port}")
    print(f"Knowledge store: {os.path.abspath(store_dir)}")
    if Handler.metering:
        print(f"auth: api keys + monthly quota ({os.path.abspath(keys)})")
    else:
        print("auth: " + ("bearer token required for API routes"
                         if Handler.token else "open (set SLICE_TOKEN or "
                         "--token to require auth)"))
    httpd.serve_forever()
