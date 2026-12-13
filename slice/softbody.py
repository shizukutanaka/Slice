"""Neural surrogate soft-body tissue dynamics for SMPL-24 meshes (pure Python stdlib).

Slice's mesh is normally rigidly skinned to the SMPL skeleton. This module adds
a predictive soft-tissue layer on top of Linear Blend Skinning: every mesh vertex
becomes a particle, mesh edges become viscoelastic springs, the closed surface
receives a volume-preserving positional constraint, skeletal LBS positions act as
moving anatomical anchors, and a small neural network surrogate modulates the
constitutive response (stiffness, damping, and inertial coupling) from local
strain, strain-rate, speed, body height, and extremity features.

Honesty contract: soft-body deformation is a visual/physical prediction, not a
measurement of the subject's tissue. All outputs are `state = "predicted"` and
include solver diagnostics so callers can inspect magnitude and stability.

The bundled network is a deterministic constitutive prior, not a network trained
on measured human tissue. `NeuralConstitutiveModel.train` and `load` allow a
caller to fit or substitute calibrated weights without changing the solver.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from . import anim3d
from . import mesh as mesh_mod
from . import smpl
from .skeleton import PREDICTED

Vec3 = Tuple[float, float, float]

INPUT_NAMES: Tuple[str, ...] = (
    "anchor_displacement",
    "speed",
    "mean_abs_strain",
    "mean_abs_strain_rate",
    "height_fraction",
    "extremity_weight",
)
OUTPUT_NAMES: Tuple[str, ...] = (
    "stiffness_scale",
    "damping_scale",
    "inertia_scale",
)
TRAINING_SAMPLE_SCHEMA = "slice.neural-constitutive-samples/1.0"
OUTPUT_RANGES: Tuple[Tuple[float, float], ...] = (
    (0.55, 1.25),
    (0.60, 1.20),
    (0.55, 1.25),
)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _finite_scalar(value: object, name: str, error: Optional[str] = None) -> float:
    message = error or f"{name} must be a finite number"
    if not _is_finite_number(value):
        raise ValueError(message)
    try:
        return float(value)
    except OverflowError:
        raise ValueError(message) from None


def _finite_vector(value: object, length: int, label: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must be a list of {length} numbers")
    try:
        out = [float(x) for x in value]
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a list of {length} numbers") from None
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{label} values must be finite")
    return out


def validate_training_sample(sample: object) -> Tuple[List[float], List[float]]:
    """Validate one constitutive training sample and return `(input, target)`.

    Accepted forms are `{"input": [...6...], "target": [...3...]}` (or the
    plural key names) and the compact pair `[input, target]`. Targets are
    constrained to the network's physically reachable output ranges.
    """
    if isinstance(sample, dict):
        x_raw = sample.get("input", sample.get("inputs"))
        y_raw = sample.get("target", sample.get("targets"))
    elif isinstance(sample, (list, tuple)) and len(sample) == 2:
        x_raw, y_raw = sample
    else:
        raise ValueError("sample must be an object or [input, target] pair")
    x = _finite_vector(x_raw, len(INPUT_NAMES), "sample input")
    y = _finite_vector(y_raw, len(OUTPUT_NAMES), "sample target")
    for name, value, (lo, hi) in zip(OUTPUT_NAMES, y, OUTPUT_RANGES):
        if not lo <= value <= hi:
            raise ValueError(
                f"sample target {name}={value} is outside reachable range [{lo}, {hi}]"
            )
    return x, y


def parse_training_samples(raw: object) -> Tuple[List[Tuple[List[float], List[float]]], Optional[str]]:
    """Parse a JSON training-set document into validated `(input, target)` pairs.

    The preferred root is an object with schema
    `slice.neural-constitutive-samples/1.0`, a `samples` list, and an optional
    `provenance` string. A bare sample list is accepted for small experiments.
    Returns `(samples, provenance)`.
    """
    provenance = None
    items = raw
    if isinstance(raw, dict):
        if raw.get("schema") not in (None, TRAINING_SAMPLE_SCHEMA):
            raise ValueError("unsupported neural training sample schema")
        if "samples" not in raw:
            raise ValueError("training sample document missing samples")
        items = raw["samples"]
        prov = raw.get("provenance")
        if prov is not None:
            if not isinstance(prov, str) or len(prov.strip()) > 2000:
                raise ValueError("training sample provenance must be a string of at most 2000 characters")
            provenance = prov.strip() or None
    if not isinstance(items, list):
        raise ValueError("training samples must be a list")
    if not items:
        raise ValueError("training samples must not be empty")
    return [validate_training_sample(item) for item in items], provenance


def training_loss(
    model: "NeuralConstitutiveModel",
    samples: Sequence[Tuple[Sequence[float], Sequence[float]]],
) -> float:
    """Mean squared constitutive-scale loss over validated samples."""
    data = [validate_training_sample(sample) for sample in samples]
    if not data:
        raise ValueError("samples must not be empty")
    total = 0.0
    for x, target in data:
        pred = model.response_scales(x)
        total += sum((pred[k] - target[k]) ** 2 for k in range(len(OUTPUT_NAMES))) / len(OUTPUT_NAMES)
    return total / len(data)


def split_training_samples(
    samples: Sequence[Tuple[Sequence[float], Sequence[float]]],
    validation_fraction: float,
    *,
    seed: int = 0,
) -> Tuple[List[Tuple[List[float], List[float]]], List[Tuple[List[float], List[float]]]]:
    """Deterministically split validated samples into train/validation partitions."""
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    data = [validate_training_sample(sample) for sample in samples]
    if not data:
        raise ValueError("samples must not be empty")
    if validation_fraction == 0.0:
        return data, []
    if len(data) < 2:
        raise ValueError("at least 2 samples are required for validation splitting")
    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    n_val = max(1, int(round(len(data) * validation_fraction)))
    if n_val >= len(data):
        raise ValueError("validation split leaves no training samples")
    val_idx = set(indices[:n_val])
    train = [sample for i, sample in enumerate(data) if i not in val_idx]
    val = [sample for i, sample in enumerate(data) if i in val_idx]
    return train, val


def train_constitutive_model(
    samples: Sequence[Tuple[Sequence[float], Sequence[float]]],
    *,
    embedded_provenance: Optional[str] = None,
    base_model: Optional["NeuralConstitutiveModel"] = None,
    epochs: int = 100,
    learning_rate: float = 0.02,
    seed: int = 0,
    validation_fraction: float = 0.2,
    sample_provenance_override: Optional[str] = None,
    source_name: str = "training samples",
) -> Tuple[dict, dict]:
    """Train a neural constitutive model and return `(model_doc, report)`.

    This is the shared implementation behind the CLI and REST training
    interfaces. It validates the split, preserves audit metadata in the
    returned model document, and never mutates `base_model`.
    """
    data = [validate_training_sample(sample) for sample in samples]
    train_samples, validation_samples = split_training_samples(
        data, validation_fraction, seed=seed,
    )
    if base_model is None:
        model = NeuralConstitutiveModel.from_dict(DEFAULT_MODEL.to_dict())
    else:
        model = NeuralConstitutiveModel.from_dict(base_model.to_dict())

    source_label = " ".join(str(source_name).split())[:160] or "training samples"
    override = (
        sample_provenance_override.strip()
        if sample_provenance_override is not None else ""
    )
    sample_provenance = override or embedded_provenance or "unspecified"
    provenance = (
        f"supervised training in Slice from {source_label} "
        f"on {len(train_samples)} samples ({epochs} epochs, seed {seed}); "
        f"sample provenance: {sample_provenance}"
    )
    if len(provenance) > 2000:
        raise ValueError(
            "training provenance exceeds 2000 characters; shorten sample provenance"
        )

    base_fingerprint = neural_model_report(model)["fingerprint_sha256"]
    initial_train = training_loss(model, train_samples)
    initial_validation = (
        training_loss(model, validation_samples) if validation_samples else None
    )
    model.train(
        train_samples,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
    )
    model.provenance = provenance
    final_train = training_loss(model, train_samples)
    final_validation = (
        training_loss(model, validation_samples) if validation_samples else None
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

    final_fingerprint = neural_model_report(model)["fingerprint_sha256"]
    training = {
        "sample_count": len(data),
        "train_count": len(train_samples),
        "validation_count": len(validation_samples),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "validation_fraction": validation_fraction,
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
        "fingerprint_sha256": final_fingerprint,
    }
    if warnings:
        training["warnings"] = list(warnings)
    model_doc = model.to_dict()
    model_doc["training"] = training

    report = {
        "schema": "slice.neural-constitutive-training/1.0",
        "state": "derived",
        "inputs": list(INPUT_NAMES),
        "outputs": list(OUTPUT_NAMES),
        **training,
        "provenance": model.provenance,
    }
    return model_doc, report


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vdot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vnorm(a: Vec3) -> float:
    return math.sqrt(_vdot(a, a))


def _vunit(a: Vec3) -> Vec3:
    n = _vnorm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def mesh_volume(vertices: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]) -> float:
    """Signed volume enclosed by a consistently oriented triangle mesh."""
    total = 0.0
    for face in faces:
        a = vertices[face[0]]
        b = vertices[face[1]]
        c = vertices[face[2]]
        total += (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0
    return total


def _mesh_volume_and_gradients(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    gradients: Optional[List[List[float]]] = None,
) -> Tuple[float, List[List[float]]]:
    """Signed mesh volume and its exact per-vertex gradients.

    For signed tetrahedral volume ``a · (b × c) / 6``, the gradients are the
    cyclic cross products ``(b × c)/6``, ``(c × a)/6``, and ``(a × b)/6``.
    """
    if gradients is None:
        gradients = [[0.0, 0.0, 0.0] for _ in range(len(vertices))]
    else:
        if len(gradients) != len(vertices):
            raise ValueError("gradients length must match vertices")
        for row in gradients:
            row[0] = 0.0
            row[1] = 0.0
            row[2] = 0.0
    total = 0.0
    for face in faces:
        ia, ib, ic = face[0], face[1], face[2]
        ax, ay, az = vertices[ia]
        bx, by, bz = vertices[ib]
        cx, cy, cz = vertices[ic]
        bc_x = by * cz - bz * cy
        bc_y = bz * cx - bx * cz
        bc_z = bx * cy - by * cx
        total += ax * bc_x + ay * bc_y + az * bc_z

        ga = gradients[ia]
        ga[0] += bc_x
        ga[1] += bc_y
        ga[2] += bc_z

        ca_x = cy * az - cz * ay
        ca_y = cz * ax - cx * az
        ca_z = cx * ay - cy * ax
        gb = gradients[ib]
        gb[0] += ca_x
        gb[1] += ca_y
        gb[2] += ca_z

        ab_x = ay * bz - az * by
        ab_y = az * bx - ax * bz
        ab_z = ax * by - ay * bx
        gc = gradients[ic]
        gc[0] += ab_x
        gc[1] += ab_y
        gc[2] += ab_z
    inv_sixth = 1.0 / 6.0
    for g in gradients:
        g[0] *= inv_sixth
        g[1] *= inv_sixth
        g[2] *= inv_sixth
    return total * inv_sixth, gradients


def _finite_rows(rows: Sequence[Sequence[float]], width: int, label: str) -> List[List[float]]:
    if len(rows) == 0:
        raise ValueError(f"{label} must not be empty")
    out: List[List[float]] = []
    for r, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"{label}[{r}] must have {width} finite numbers")
        vals = [float(v) for v in row]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"{label}[{r}] must contain only finite numbers")
        out.append(vals)
    return out


def _finite_flat(values: Sequence[float], label: str) -> List[float]:
    out: List[float] = []
    for i, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label}[{i}] must be a finite number")
        out.append(fv)
    return out


class NeuralConstitutiveModel:
    """Tiny fully-connected neural network modulating soft-tissue response.

    Architecture: 6 inputs -> tanh(hidden) -> 3 bounded outputs. The outputs
    are scaling factors in physically meaningful ranges:

    - stiffness_scale: 0.55..1.25
    - damping_scale: 0.60..1.20
    - inertia_scale: 0.55..1.25
    """

    input_count = 6
    output_count = 3

    def __init__(
        self,
        hidden_weights: Optional[Sequence[Sequence[float]]] = None,
        hidden_biases: Optional[Sequence[float]] = None,
        output_weights: Optional[Sequence[Sequence[float]]] = None,
        output_biases: Optional[Sequence[float]] = None,
        *,
        provenance: Optional[str] = None,
    ) -> None:
        if hidden_weights is None:
            # Hand-shaped deterministic prior. Each hidden unit is a meaningful
            # nonlinear feature detector; training can replace these values.
            hidden_weights = (
                (0.0, 0.0, 1.0, 0.0, 0.0, 0.0),       # strain
                (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),       # strain-rate
                (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),       # speed
                (1.0, 0.0, 0.8, 0.0, 0.0, 0.0),       # displacement+strain
                (0.0, 0.0, 0.0, 0.0, 1.0, 0.0),       # height fraction
                (0.0, 0.0, 1.0, 0.0, 0.0, -1.0),      # strain/extremity contrast
                (0.0, 0.8, 0.0, 0.7, 0.0, 0.9),       # dynamic extremity
                (1.0, 0.0, 0.0, -0.8, 0.0, 0.0),      # displacement/rate contrast
            )
        if hidden_biases is None:
            hidden_biases = (-0.15, -0.05, -0.05, 0.0, 0.0, 0.0, -0.1, 0.0)
        if output_weights is None:
            output_weights = (
                (0.85, 0.10, 0.00, 0.45, 0.00, 0.20, 0.00, 0.15),
                (0.05, 0.65, 0.35, 0.30, 0.00, 0.00, 0.25, 0.10),
                (0.00, 0.05, 0.20, 0.00, 0.15, 0.00, 0.75, 0.10),
            )
        if output_biases is None:
            output_biases = (0.0, 0.0, 0.0)

        self.hidden_weights = _finite_rows(hidden_weights, self.input_count, "hidden_weights")
        self.hidden_count = len(self.hidden_weights)
        self.hidden_biases = _finite_flat(hidden_biases, "hidden_biases")
        if len(self.hidden_biases) != self.hidden_count:
            raise ValueError("hidden_biases length must match hidden_weights")
        self.output_weights = _finite_rows(output_weights, self.hidden_count, "output_weights")
        if len(self.output_weights) != self.output_count:
            raise ValueError(f"output_weights must have {self.output_count} rows")
        self.output_biases = _finite_flat(output_biases, "output_biases")
        if len(self.output_biases) != self.output_count:
            raise ValueError(f"output_biases must have {self.output_count} values")
        if provenance is not None and not isinstance(provenance, str):
            raise ValueError("provenance must be a string")
        prov = provenance.strip() if provenance is not None else ""
        if len(prov) > 2000:
            raise ValueError("provenance must be at most 2000 characters")
        self.provenance = prov or None

    def _hidden(self, features: Sequence[float]) -> List[float]:
        if len(features) != self.input_count:
            raise ValueError(f"features must have {self.input_count} values")
        return [
            math.tanh(
                self.hidden_biases[j]
                + sum(self.hidden_weights[j][i] * float(features[i]) for i in range(self.input_count))
            )
            for j in range(self.hidden_count)
        ]

    def raw_outputs(self, features: Sequence[float]) -> List[float]:
        h = self._hidden(features)
        return [
            self.output_biases[k]
            + sum(self.output_weights[k][j] * h[j] for j in range(self.hidden_count))
            for k in range(self.output_count)
        ]

    def response_scales(self, features: Sequence[float]) -> Tuple[float, float, float]:
        """Bounded constitutive scales as a tuple, optimized for solver hot loops."""
        if len(features) != self.input_count:
            raise ValueError(f"features must have {self.input_count} values")
        f0 = float(features[0])
        f1 = float(features[1])
        f2 = float(features[2])
        f3 = float(features[3])
        f4 = float(features[4])
        f5 = float(features[5])
        tanh = math.tanh
        hidden: List[float] = []
        for row, bias in zip(self.hidden_weights, self.hidden_biases):
            activation = (
                row[0] * f0
                + row[1] * f1
                + row[2] * f2
                + row[3] * f3
                + row[4] * f4
                + row[5] * f5
            )
            hidden.append(tanh(bias + activation))
        if self.hidden_count == 8:
            h0, h1, h2, h3, h4, h5, h6, h7 = hidden
            raw = [
                bias + (
                    row[0] * h0 + row[1] * h1 + row[2] * h2 + row[3] * h3
                    + row[4] * h4 + row[5] * h5 + row[6] * h6 + row[7] * h7
                )
                for row, bias in zip(self.output_weights, self.output_biases)
            ]
        else:
            raw = [
                bias + sum(w * h for w, h in zip(row, hidden))
                for row, bias in zip(self.output_weights, self.output_biases)
            ]
        return (
            0.90 + 0.35 * tanh(raw[0]),
            0.90 + 0.30 * tanh(raw[1]),
            0.90 + 0.35 * tanh(raw[2]),
        )

    def response(self, features: Sequence[float]) -> dict:
        """Bounded constitutive scales for one particle at one instant."""
        stiffness, damping, inertia = self.response_scales(features)
        return {
            "stiffness_scale": stiffness,
            "damping_scale": damping,
            "inertia_scale": inertia,
        }

    def train(
        self,
        samples: Sequence[Tuple[Sequence[float], Sequence[float]]],
        *,
        epochs: int = 100,
        learning_rate: float = 0.02,
        seed: int = 0,
    ) -> List[float]:
        """Supervised backpropagation training; returns mean squared loss per epoch.

        Targets are the bounded physical scales (stiffness, damping, inertia).
        This is deliberately small and dependency-free so calibration experiments
        can run inside Slice without external ML frameworks.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            # a NaN or fractional count slipped past `epochs <= 0`
            # and escaped as a bare range() TypeError
            raise ValueError("epochs must be a positive integer")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        data = [validate_training_sample(sample) for sample in samples]
        if not data:
            raise ValueError("samples must not be empty")
        rng = random.Random(seed)
        losses: List[float] = []

        def scale_output(raw: Sequence[float]) -> List[float]:
            return [
                0.90 + 0.35 * math.tanh(raw[0]),
                0.90 + 0.30 * math.tanh(raw[1]),
                0.90 + 0.35 * math.tanh(raw[2]),
            ]

        output_ranges = (0.35, 0.30, 0.35)
        for _ in range(epochs):
            rng.shuffle(data)
            total_loss = 0.0
            for x, target in data:
                hidden_pre = []
                hidden = []
                for j in range(self.hidden_count):
                    z = self.hidden_biases[j] + sum(
                        self.hidden_weights[j][i] * x[i] for i in range(self.input_count)
                    )
                    hidden_pre.append(z)
                    hidden.append(math.tanh(z))
                raw = []
                for k in range(self.output_count):
                    raw.append(
                        self.output_biases[k]
                        + sum(self.output_weights[k][j] * hidden[j] for j in range(self.hidden_count))
                    )
                pred = scale_output(raw)
                err = [pred[k] - target[k] for k in range(self.output_count)]
                total_loss += sum(e * e for e in err) / self.output_count

                delta_out = []
                for k in range(self.output_count):
                    dtanh = 1.0 - math.tanh(raw[k]) ** 2
                    delta_out.append((2.0 / self.output_count) * err[k] * output_ranges[k] * dtanh)

                delta_hidden = []
                for j in range(self.hidden_count):
                    downstream = sum(
                        delta_out[k] * self.output_weights[k][j]
                        for k in range(self.output_count)
                    )
                    delta_hidden.append(downstream * (1.0 - hidden[j] ** 2))

                for k in range(self.output_count):
                    for j in range(self.hidden_count):
                        self.output_weights[k][j] -= learning_rate * delta_out[k] * hidden[j]
                    self.output_biases[k] -= learning_rate * delta_out[k]
                for j in range(self.hidden_count):
                    for i in range(self.input_count):
                        self.hidden_weights[j][i] -= learning_rate * delta_hidden[j] * x[i]
                    self.hidden_biases[j] -= learning_rate * delta_hidden[j]
            losses.append(total_loss / len(data))
        self.provenance = (
            f"supervised training in Slice on {len(data)} samples "
            f"({epochs} epochs, seed {seed}); sample provenance supplied externally"
        )
        return losses

    def to_dict(self) -> dict:
        out = {
            "schema": "slice.neural-constitutive/1.0",
            "input_names": list(INPUT_NAMES),
            "output_names": list(OUTPUT_NAMES),
            "hidden_weights": [list(r) for r in self.hidden_weights],
            "hidden_biases": list(self.hidden_biases),
            "output_weights": [list(r) for r in self.output_weights],
            "output_biases": list(self.output_biases),
        }
        if self.provenance is not None:
            out["provenance"] = self.provenance
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> "NeuralConstitutiveModel":
        if not isinstance(raw, dict):
            raise ValueError("neural model root must be an object")
        if raw.get("schema") not in (None, "slice.neural-constitutive/1.0"):
            raise ValueError("unsupported neural model schema")
        for key in ("hidden_weights", "hidden_biases", "output_weights", "output_biases"):
            if key not in raw:
                raise ValueError(f"neural model missing {key}")
        if raw.get("input_names") not in (None, list(INPUT_NAMES)):
            raise ValueError("neural model input_names do not match solver features")
        if raw.get("output_names") not in (None, list(OUTPUT_NAMES)):
            raise ValueError("neural model output_names do not match solver outputs")
        return cls(
            raw["hidden_weights"],
            raw["hidden_biases"],
            raw["output_weights"],
            raw["output_biases"],
            provenance=raw.get("provenance"),
        )

    @classmethod
    def load(cls, path: str) -> "NeuralConstitutiveModel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


DEFAULT_MODEL = NeuralConstitutiveModel()


def _model_fingerprint(model: NeuralConstitutiveModel) -> str:
    payload = {
        "hidden_weights": model.hidden_weights,
        "hidden_biases": model.hidden_biases,
        "output_weights": model.output_weights,
        "output_biases": model.output_biases,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_DEFAULT_MODEL_FINGERPRINT = _model_fingerprint(DEFAULT_MODEL)


def neural_model_report(model: NeuralConstitutiveModel) -> dict:
    """JSON-safe identity/provenance metadata for the active constitutive model."""
    fingerprint = _model_fingerprint(model)
    if model.provenance:
        provenance = model.provenance
    elif model is DEFAULT_MODEL and fingerprint == _DEFAULT_MODEL_FINGERPRINT:
        provenance = "deterministic built-in constitutive prior (replaceable/trainable)"
    elif fingerprint == _DEFAULT_MODEL_FINGERPRINT:
        provenance = "external weights identical to deterministic built-in constitutive prior"
    else:
        provenance = "external custom neural constitutive model (provenance not specified)"
    return {
        "schema": "slice.neural-constitutive/1.0",
        "inputs": list(INPUT_NAMES),
        "outputs": list(OUTPUT_NAMES),
        "fingerprint_sha256": fingerprint,
        "provenance": provenance,
    }


class NeuralSurrogateSoftBodySolver:
    """Volume-preserving mass-spring soft tissue solver on an articulated LBS mesh."""

    def __init__(
        self,
        rest_mesh: dict,
        *,
        neural_model: Optional[NeuralConstitutiveModel] = None,
        particle_mass_kg: float = 0.045,
        anchor_stiffness: float = 42.0,
        spring_stiffness: float = 32.0,
        damping: float = 8.5,
        ground_y: Optional[float] = None,
        max_offset_m: float = 0.16,
        volume_preservation: float = 1.0,
    ) -> None:
        self.mesh = rest_mesh
        self.neural_model = neural_model or DEFAULT_MODEL
        particle_mass = _finite_scalar(particle_mass_kg, "particle_mass_kg")
        if particle_mass <= 0.0:
            raise ValueError("particle_mass_kg must be positive")
        self.particle_mass = max(1e-5, particle_mass)

        anchor_stiffness = _finite_scalar(anchor_stiffness, "anchor_stiffness")
        if anchor_stiffness < 0.0:
            raise ValueError("anchor_stiffness must be non-negative")
        self.anchor_stiffness = anchor_stiffness

        spring_stiffness = _finite_scalar(spring_stiffness, "spring_stiffness")
        if spring_stiffness < 0.0:
            raise ValueError("spring_stiffness must be non-negative")
        self.spring_stiffness = spring_stiffness

        damping = _finite_scalar(damping, "damping")
        if damping < 0.0:
            raise ValueError("damping must be non-negative")
        self.damping = damping

        self.ground_y = (
            _finite_scalar(ground_y, "ground_y", "ground_y must be finite")
            if ground_y is not None else None
        )

        max_offset = _finite_scalar(max_offset_m, "max_offset_m")
        if max_offset <= 0.0:
            raise ValueError("max_offset_m must be positive")
        self.max_offset = max(0.01, max_offset)

        volume_preservation = _finite_scalar(
            volume_preservation,
            "volume_preservation",
            "volume_preservation must be in [0, 1]",
        )
        if not 0.0 <= volume_preservation <= 1.0:
            raise ValueError("volume_preservation must be in [0, 1]")
        self.volume_preservation = volume_preservation

        vertices = rest_mesh["vertices"]
        self.faces = [tuple(int(i) for i in face[:3]) for face in rest_mesh["faces"]]
        self.count = len(vertices)
        edge_use = {}
        edge_orientation = {}
        for face in self.faces:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                if a != b:
                    key = (min(a, b), max(a, b))
                    edge_use[key] = edge_use.get(key, 0) + 1
                    sign = 1 if a < b else -1
                    edge_orientation.setdefault(key, {-1: 0, 1: 0})[sign] += 1
        self.edges = sorted(edge_use)
        self.volume_mesh_watertight = bool(self.edges) and all(
            count == 2 for count in edge_use.values()
        )
        self.volume_mesh_consistent = self.volume_mesh_watertight and all(
            edge_orientation[edge][-1] == 1 and edge_orientation[edge][1] == 1
            for edge in edge_use
        )
        self.volume_mesh_closed = self.volume_mesh_consistent
        self.incident: List[List[int]] = [[] for _ in range(self.count)]
        for ei, (a, b) in enumerate(self.edges):
            self.incident[a].append(ei)
            self.incident[b].append(ei)

        ys = [v[1] for v in vertices]
        y0, y1 = min(ys), max(ys)
        span = max(1e-6, y1 - y0)
        core_joints = {0, 3, 6, 9, 12, 15}
        self.height_fraction = [(v[1] - y0) / span for v in vertices]
        self.extremity_weight = []
        self.masses = []
        for joints, weights in zip(rest_mesh["joints_0"], rest_mesh["weights_0"]):
            extremity = sum(w for j, w in zip(joints, weights) if j not in core_joints)
            extremity = max(0.0, min(1.0, extremity))
            self.extremity_weight.append(extremity)
            # Extremities have a thin soft-tissue shell and respond more loosely;
            # the torso carries more mass per surface vertex.
            self.masses.append(self.particle_mass * (1.25 - 0.35 * extremity))

        self.positions: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self.velocities: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self._forces: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self._volume_gradients: List[List[float]] = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self._prev_strain = [0.0] * len(self.edges)
        self.target_volume: Optional[float] = None

    def reset(self, positions: Sequence[Vec3]) -> None:
        self.positions = [[float(x), float(y), float(z)] for x, y, z in positions]
        self.velocities = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self._prev_strain = [0.0] * len(self.edges)
        # The source image gives no measured floor plane. Default to the
        # lowest point of the initial skinned surface; callers with a metric
        # scene/foot-lock plane can pass that plane explicitly.
        if self.ground_y is None:
            self.ground_y = min(p[1] for p in self.positions)
        target = mesh_volume(self.positions, self.faces)
        self.target_volume = (
            target
            if self.volume_mesh_closed and abs(target) > 1e-12 else None
        )

    def _enforce_volume_preservation(self) -> None:
        """Project positions toward the closed mesh's initial enclosed volume.

        Soft tissue is close to incompressible on the timescales Slice renders.
        Edge springs control deviatoric stretch, but they do not represent the
        much larger bulk modulus of tissue. This first-order constraint uses the
        exact volume gradient of the closed surface and redistributes compression
        over the whole body instead of letting the visual shell collapse.

        `volume_preservation` is the dimensionless projection strength in [0, 1];
        1 enforces near-incompressibility while 0 disables the constraint for
        comparison or debugging. Anchor and floor constraints remain authoritative.
        """
        if self.volume_preservation <= 0.0 or self.target_volume is None:
            return
        volume, gradients = _mesh_volume_and_gradients(
            self.positions, self.faces, self._volume_gradients,
        )
        denominator = 0.0
        for g in gradients:
            denominator += g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
        if denominator < 1e-12:
            return
        target = self.target_volume
        error = volume - target
        scale = self.volume_preservation * error / denominator
        for p, g in zip(self.positions, gradients):
            cx = scale * g[0]
            cy = scale * g[1]
            cz = scale * g[2]
            p[0] -= cx
            p[1] -= cy
            p[2] -= cz

    def _edge_measurements(
        self,
        positions: Sequence[Sequence[float]],
        rest_lengths: Sequence[float],
        dt: float,
    ) -> Tuple[List[float], List[float]]:
        mean_abs = [0.0] * self.count
        mean_rate = [0.0] * self.count
        new_strains: List[float] = []
        sqrt = math.sqrt
        inv_dt = 1.0 / max(1e-6, dt)
        prev_strain = self._prev_strain
        for ei, (a, b) in enumerate(self.edges):
            pa = positions[a]
            pb = positions[b]
            dx = pb[0] - pa[0]
            dy = pb[1] - pa[1]
            dz = pb[2] - pa[2]
            length = sqrt(dx * dx + dy * dy + dz * dz)
            rest = max(1e-6, rest_lengths[ei])
            strain = length / rest - 1.0
            rate = (strain - prev_strain[ei]) * inv_dt
            new_strains.append(strain)
            abs_strain = abs(strain)
            abs_rate = abs(rate)
            mean_abs[a] += abs_strain
            mean_abs[b] += abs_strain
            mean_rate[a] += abs_rate
            mean_rate[b] += abs_rate
        for i in range(self.count):
            n = max(1, len(self.incident[i]))
            mean_abs[i] /= n
            mean_rate[i] /= n
        self._prev_strain = new_strains
        return mean_abs, mean_rate

    def anchor_rest_lengths(self, anchors: Sequence[Vec3]) -> List[float]:
        """Edge rest lengths implied by one anatomical anchor configuration."""
        if len(anchors) != self.count:
            raise ValueError("anchors length must match mesh vertices")
        out: List[float] = []
        sqrt = math.sqrt
        for a, b in self.edges:
            pa = anchors[a]
            pb = anchors[b]
            dx = pb[0] - pa[0]
            dy = pb[1] - pa[1]
            dz = pb[2] - pa[2]
            out.append(max(1e-6, sqrt(dx * dx + dy * dy + dz * dz)))
        return out

    def _enforce_anchor_and_ground_constraints(self, anchors: Sequence[Vec3]) -> None:
        sqrt = math.sqrt
        max_offset = self.max_offset
        ground_y = self.ground_y
        for i in range(self.count):
            pi = self.positions[i]
            vi = self.velocities[i]
            # Soft tissue cannot separate arbitrarily from its anatomical anchor.
            # This projection is a stability constraint, not collision geometry.
            ai = anchors[i]
            ox = pi[0] - ai[0]
            oy = pi[1] - ai[1]
            oz = pi[2] - ai[2]
            dist = sqrt(ox * ox + oy * oy + oz * oz)
            if dist > max_offset:
                scale = max_offset / dist
                pi[0] = ai[0] + ox * scale
                pi[1] = ai[1] + oy * scale
                pi[2] = ai[2] + oz * scale
                vi[0] *= 0.35
                vi[1] *= 0.35
                vi[2] *= 0.35

            # Floor contact: non-penetration plus strongly damped tangential slip.
            if pi[1] < ground_y:
                pi[1] = ground_y
                if vi[1] < 0.0:
                    vi[1] = -vi[1] * 0.05
                vi[0] *= 0.72
                vi[2] *= 0.72

    def step(
        self,
        dt: float,
        anchors: Sequence[Vec3],
        *,
        gravity: Vec3 = (0.0, -9.81, 0.0),
        rest_lengths: Optional[Sequence[float]] = None,
    ) -> None:
        """Advance one semi-implicit Euler step toward current anatomical anchors."""
        if not math.isfinite(dt) or dt <= 0.0:
            # NaN satisfied `dt <= 0` being False and poisoned every
            # position; inf did the same in a single step
            raise ValueError("dt must be positive and finite")
        if len(anchors) != self.count:
            raise ValueError("anchors length must match mesh vertices")

        if rest_lengths is None:
            rest_lengths = self.anchor_rest_lengths(anchors)
        elif len(rest_lengths) != len(self.edges):
            raise ValueError("rest_lengths length must match mesh edges")
        mean_strain, mean_rate = self._edge_measurements(
            self.positions, rest_lengths, dt,
        )

        positions = self.positions
        velocities = self.velocities
        height_fraction = self.height_fraction
        extremity_weight = self.extremity_weight
        model = self.neural_model
        sqrt = math.sqrt
        responses: List[Tuple[float, float, float]] = []
        for i in range(self.count):
            pi = positions[i]
            ai = anchors[i]
            vi = velocities[i]
            ox = pi[0] - ai[0]
            oy = pi[1] - ai[1]
            oz = pi[2] - ai[2]
            offset_len = sqrt(ox * ox + oy * oy + oz * oz)
            speed = sqrt(vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2])
            responses.append(model.response_scales((
                min(2.5, offset_len * 20.0),
                min(2.5, speed * 0.8),
                min(2.5, mean_strain[i] * 18.0),
                min(2.5, mean_rate[i] * 0.15),
                height_fraction[i],
                extremity_weight[i],
            )))

        forces = self._forces
        for row in forces:
            row[0] = 0.0
            row[1] = 0.0
            row[2] = 0.0
        gravity_x, gravity_y, gravity_z = gravity
        anchor_stiffness = self.anchor_stiffness
        base_damping = self.damping
        for i in range(self.count):
            mass = self.masses[i]
            stiffness_scale, damping_scale, inertia_scale = responses[i]
            # The neural inertia scale acts as a local effective-density/mass
            # modulation. Gravitational force scales with the same effective
            # mass, preserving static sag while changing dynamic lag/overshoot.
            eff_mass = mass * inertia_scale
            fi = forces[i]
            vi = velocities[i]
            pi = positions[i]
            ai = anchors[i]
            fi[0] += gravity_x * eff_mass
            fi[1] += gravity_y * eff_mass
            fi[2] += gravity_z * eff_mass
            damp = base_damping * damping_scale
            anchor_pull = anchor_stiffness * stiffness_scale
            fi[0] += anchor_pull * (ai[0] - pi[0]) - damp * vi[0]
            fi[1] += anchor_pull * (ai[1] - pi[1]) - damp * vi[1]
            fi[2] += anchor_pull * (ai[2] - pi[2]) - damp * vi[2]

        spring_stiffness = self.spring_stiffness
        for ei, (a, b) in enumerate(self.edges):
            pa = positions[a]
            pb = positions[b]
            dx = pb[0] - pa[0]
            dy = pb[1] - pa[1]
            dz = pb[2] - pa[2]
            length = sqrt(dx * dx + dy * dy + dz * dz)
            if length < 1e-9:
                continue
            inv_length = 1.0 / length
            ux = dx * inv_length
            uy = dy * inv_length
            uz = dz * inv_length
            va = velocities[a]
            vb = velocities[b]
            rvx = vb[0] - va[0]
            rvy = vb[1] - va[1]
            rvz = vb[2] - va[2]
            rate_damp = 1.6 * (rvx * ux + rvy * uy + rvz * uz)
            stiffness = spring_stiffness * 0.5 * (responses[a][0] + responses[b][0])
            magnitude = stiffness * (length - rest_lengths[ei]) + rate_damp
            fx = ux * magnitude
            fy = uy * magnitude
            fz = uz * magnitude
            fa = forces[a]
            fb = forces[b]
            fa[0] += fx
            fa[1] += fy
            fa[2] += fz
            fb[0] -= fx
            fb[1] -= fy
            fb[2] -= fz

        for i in range(self.count):
            inv_mass = 1.0 / max(1e-6, self.masses[i] * responses[i][2])
            pi = positions[i]
            vi = velocities[i]
            fi = forces[i]
            for c in range(3):
                vi[c] += fi[c] * inv_mass * dt
                pi[c] += vi[c] * dt

        self._enforce_anchor_and_ground_constraints(anchors)
        if self.volume_preservation > 0.0 and self.target_volume is not None:
            self._enforce_volume_preservation()
            # Volume redistribution can push a vertex across the anatomical or floor
            # constraint boundary. Re-apply those hard constraints; a second pass is
            # cheaper and more stable than iterating the coupled nonlinear system.
            self._enforce_anchor_and_ground_constraints(anchors)

    def volume_constraint_report(self) -> str:
        if not self.volume_mesh_watertight:
            return "unavailable_open_mesh"
        if not self.volume_mesh_consistent:
            return "unavailable_inconsistent_winding"
        if self.target_volume is None:
            return "none"
        if self.volume_preservation <= 0.0:
            return "disabled"
        return "closed_surface_projection"

    def positions_tuple(self) -> List[Vec3]:
        return [(p[0], p[1], p[2]) for p in self.positions]


def _mat3_inverse(A: smpl.Mat3) -> Optional[smpl.Mat3]:
    a, b, c = A[0]
    d, e, f = A[1]
    g, h, i = A[2]
    A00 = e * i - f * h
    A01 = -(d * i - f * g)
    A02 = d * h - e * g
    det = a * A00 + b * A01 + c * A02
    if abs(det) < 1e-10:
        return None
    inv_det = 1.0 / det
    return (
        (A00 * inv_det, -(b * i - c * h) * inv_det, (b * f - c * e) * inv_det),
        (A01 * inv_det, (a * i - c * g) * inv_det, -(a * f - c * d) * inv_det),
        (A02 * inv_det, -(a * h - b * g) * inv_det, (a * e - b * d) * inv_det),
    )


def _mat3_vec(A: smpl.Mat3, v: Vec3) -> Vec3:
    return (
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
    )


def rest_space_deltas(mesh_data: dict, fk: dict, world_deltas: Sequence[Vec3]) -> List[Vec3]:
    """Convert posed-world displacement deltas into glTF rest-space morph deltas.

    For a displacement (unlike a position), translations cancel. Slice's inverse
    bind matrices have identity linear parts, so the blended skinning linear map
    is the weighted sum of joint world rotations. Inverting that blend per vertex
    makes the morph target reproduce the posed-world displacement after LBS.

    Precondition: `mesh_data` satisfies the invariants
    `mesh.validate_mesh_dict` checks, as produced by `build_mesh` /
    `load_mesh_template`. The rows are indexed directly here without
    re-checking — a negative joint index would wrap to the last joint's
    rotation and a negative weight can make the blend ill-conditioned —
    and the simulation entry points validate a caller-supplied
    `mesh_data` before it reaches this function.
    """
    out: List[Vec3] = []
    rotations = fk["world_rotations"]
    for delta, joints, weights in zip(world_deltas, mesh_data["joints_0"], mesh_data["weights_0"]):
        blend = [[0.0, 0.0, 0.0] for _ in range(3)]
        for ji, wi in zip(joints, weights):
            if wi == 0.0:
                continue
            R = rotations[ji]
            for r in range(3):
                for c in range(3):
                    blend[r][c] += wi * R[r][c]
        inv = _mat3_inverse(tuple(tuple(row) for row in blend))  # type: ignore[arg-type]
        if inv is None:
            out.append((0.0, 0.0, 0.0))
        else:
            out.append(_mat3_vec(inv, delta))
    return out


def _displacements(vertices: Sequence[Vec3], anchors: Sequence[Vec3]) -> List[Vec3]:
    return [_vsub(v, a) for v, a in zip(vertices, anchors)]


def _diagnostics(displacements: Sequence[Vec3], velocities: Sequence[Sequence[float]]) -> dict:
    mags = [_vnorm(d) for d in displacements]
    speeds = [
        math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        for v in velocities
    ]
    return {
        "max_displacement_m": round(max(mags, default=0.0), 5),
        "mean_displacement_m": round(_mean(mags), 5),
        "max_speed_mps": round(max(speeds, default=0.0), 5),
        "mean_speed_mps": round(_mean(speeds), 5),
    }


def _mesh_and_fk(
    fit: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
) -> Tuple[dict, dict]:
    # A caller-supplied mesh_data bypasses both producers of valid
    # meshes (build_mesh / load_mesh_template), so it is checked
    # against the invariants they guarantee before the solver and
    # skinning consume it — see mesh.validate_mesh_dict for what a
    # malformed dict would otherwise corrupt silently.
    if mesh_data is not None:
        mesh_mod.validate_mesh_dict(mesh_data)
    # Same for a caller-supplied template: it bypasses load_template,
    # and a malformed one would propagate NaN / out-of-range joint
    # positions through the FK anchors into the simulated vertices —
    # see smpl.validate_template_dict.
    if template:
        smpl.validate_template_dict(template)
    # And for the fit dict itself: it bypasses smpl.fit, and a NaN
    # coefficient would propagate through the same FK anchors into the
    # simulated vertices while a missing key escaped as a bare
    # KeyError — see smpl.validate_fit_dict.
    smpl.validate_fit_dict(fit)
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    rest_mesh = mesh_data or mesh_mod.build_mesh(fit["betas"], template=template)
    fk = smpl.forward_kinematics(
        fit["betas"], fit["thetas"], fit["transl"],
        j_template=j_tpl, j_shapedirs=j_sd,
    )
    return rest_mesh, fk


def simulate_mesh(
    fit: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    neural_model: Optional[NeuralConstitutiveModel] = None,
    settle_seconds: float = 0.28,
    dt: float = 1.0 / 240.0,
    ground_y: Optional[float] = None,
    volume_preservation: float = 1.0,
) -> dict:
    """Simulate quasi-static neural surrogate soft tissue for one SMPL fit.

    Returns posed-world deformed vertices, world displacements, rest-space morph
    deltas, and solver diagnostics. The result is suitable for glTF morph-target
    export or direct OBJ/JSON vertex replacement.

    `mesh_data` is an optional prebuilt rest mesh under the same
    contract as the exporters' `mesh=`: a dict from `build_mesh` or
    `load_mesh_template`, checked with `mesh.validate_mesh_dict` when
    caller-supplied (a repeated-index face, for one, would otherwise
    flip the solver's watertightness test and silently disable volume
    preservation).

    `template` is an optional SMPL joint template dict as produced by
    `smpl.load_template`, checked with `smpl.validate_template_dict`
    when caller-supplied.

    `fit` itself is checked with `smpl.validate_fit_dict` (in
    `_mesh_and_fk`, which `simulate_clip`'s first frame also passes
    through).

    The scalar knobs are checked here, at the funnel every caller
    (REST, CLI, scene export) passes through: a NaN `settle_seconds`
    slipped past the old `<= 0` comparison and escaped as a bare
    `round()` error, an infinite one as an OverflowError, and a huge
    one asked for millions of solver steps. The 5-second ceiling is
    the REST boundary's own contract for this parameter, applied here
    so direct callers share it. A non-finite `dt` was worse: `dt=inf`
    took one infinite step and returned NaN vertices as a normal
    result. A NaN `ground_y` silently disabled the ground plane and
    was echoed into the solver report.
    """
    settle_seconds = float(settle_seconds)
    if not math.isfinite(settle_seconds) or settle_seconds <= 0:
        raise ValueError("settle_seconds must be positive and finite")
    if settle_seconds > 5.0:
        raise ValueError("settle_seconds must be at most 5 seconds")
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if ground_y is not None and not math.isfinite(float(ground_y)):
        raise ValueError("ground_y must be finite")
    rest_mesh, fk = _mesh_and_fk(fit, mesh_data=mesh_data, template=template)
    anchors = mesh_mod.skin_mesh(rest_mesh, fk)["vertices"]
    solver = NeuralSurrogateSoftBodySolver(
        rest_mesh,
        neural_model=neural_model,
        ground_y=ground_y,
        volume_preservation=volume_preservation,
    )
    solver.reset(anchors)
    rest_lengths = solver.anchor_rest_lengths(anchors)
    steps = max(1, int(round(settle_seconds / dt)))
    for _ in range(steps):
        solver.step(dt, anchors, rest_lengths=rest_lengths)

    vertices = solver.positions_tuple()
    displacements = _displacements(vertices, anchors)
    rest_deltas = rest_space_deltas(rest_mesh, fk, displacements)
    diag = _diagnostics(displacements, solver.velocities)
    final_volume_error_percent = 0.0
    if solver.target_volume is not None:
        final_volume_error_percent = 100.0 * (
            mesh_volume(vertices, solver.faces) - solver.target_volume
        ) / abs(solver.target_volume)
    return {
        "schema": "slice.softbody/1.0",
        "state": PREDICTED,
        "basis": (
            "volume-preserving mass-spring soft tissue over LBS skeletal anchors "
            "with a neural surrogate constitutive model; predictive tissue dynamics, not measured deformation"
        ),
        "solver": {
            "type": "semi_implicit_euler_mass_spring",
            "particle_count": solver.count,
            "spring_count": len(solver.edges),
            "steps": steps,
            "dt_s": round(dt, 7),
            "settle_seconds": round(steps * dt, 5),
            "ground_y_m": round(solver.ground_y, 4),
            "volume_preservation": solver.volume_preservation,
            "volume_constraint": solver.volume_constraint_report(),
            "target_volume_m3": (
                round(solver.target_volume, 8) if solver.target_volume is not None else None
            ),
            "final_volume_error_percent": round(final_volume_error_percent, 5),
        },
        "neural_model": neural_model_report(neural_model or DEFAULT_MODEL),
        "diagnostics": diag,
        "vertices": vertices,
        "displacements": displacements,
        "rest_deltas": rest_deltas,
    }


def simulate_clip(
    clip: dict,
    *,
    mesh_data: Optional[dict] = None,
    template: Optional[dict] = None,
    neural_model: Optional[NeuralConstitutiveModel] = None,
    substeps_per_frame: int = 4,
    ground_y: Optional[float] = None,
    volume_preservation: float = 1.0,
) -> dict:
    """Simulate continuous neural surrogate soft tissue across an anim3d clip.

    The particle state carries forward across frames, so skeletal acceleration
    produces lag, overshoot, and decaying jiggle instead of independent per-frame
    deformation. Per-frame `rest_deltas` can be exported as morph targets.

    `mesh_data` is an optional prebuilt rest mesh, validated as in
    `simulate_mesh`; `template` likewise.

    `clip` is checked with `anim3d.validate_clip_core` — the subset
    of the `fit_sequence` shape this simulator reads (`betas`, `fps`,
    and each frame's `thetas` / `transl` / `time_s` / `frame`). A
    non-positive or NaN `fps` is rejected rather than clamped: the
    `max(1e-6, ...)` rate clamp below would turn it into a ~240M
    substep frame step that effectively hangs the simulation.
    """
    anim3d.validate_clip_core(clip)
    frames = clip.get("frames") or []
    if not frames:
        raise ValueError("clip contains no frames")
    # The REST boundary caps this parameter at 16; without the same
    # check here, a NaN escaped as a bare int() error and a huge count
    # (10**6 measured) hung the solver for minutes per frame. The
    # range is the boundary's own contract, applied at the funnel.
    if isinstance(substeps_per_frame, bool):
        raise ValueError("substeps_per_frame must be an integer between 1 and 16")
    try:
        requested_substeps = int(substeps_per_frame)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "substeps_per_frame must be an integer between 1 and 16") from None
    if requested_substeps != substeps_per_frame or not 1 <= requested_substeps <= 16:
        raise ValueError("substeps_per_frame must be an integer between 1 and 16")
    fps = max(1e-6, float(clip.get("fps") or 24.0))
    frame_dt = 1.0 / fps
    # `substeps_per_frame` is a requested minimum, not a license to use an
    # unstable explicit step at low fps. Keep the solver at or below the same
    # 240 Hz step used by static settling, while landing exactly on frames.
    max_solver_dt = 1.0 / 240.0
    substeps = max(requested_substeps, int(math.ceil(frame_dt / max_solver_dt)))
    dt = frame_dt / substeps

    first_fit = {
        "betas": clip["betas"],
        "thetas": frames[0]["thetas"],
        "transl": frames[0]["transl"],
    }
    rest_mesh, _ = _mesh_and_fk(first_fit, mesh_data=mesh_data, template=template)
    solver = NeuralSurrogateSoftBodySolver(
        rest_mesh,
        neural_model=neural_model,
        ground_y=ground_y,
        volume_preservation=volume_preservation,
    )

    fks: List[dict] = []
    anchors_seq: List[List[Vec3]] = []
    j_tpl = template["j_template"] if template else smpl.J_TEMPLATE
    j_sd = template["j_shapedirs"] if template else smpl.J_SHAPEDIRS
    for fr in frames:
        fk = smpl.forward_kinematics(
            clip["betas"], fr["thetas"], fr["transl"],
            j_template=j_tpl, j_shapedirs=j_sd,
        )
        fks.append(fk)
        anchors_seq.append(mesh_mod.skin_mesh(rest_mesh, fk)["vertices"])

    # Brief quasi-static settle on frame zero removes the initial anchor mismatch.
    solver.reset(anchors_seq[0])
    initial_rest_lengths = solver.anchor_rest_lengths(anchors_seq[0])
    for _ in range(18):
        solver.step(1.0 / 240.0, anchors_seq[0], rest_lengths=initial_rest_lengths)

    frame_results: List[dict] = []

    def capture(index: int) -> None:
        vertices = solver.positions_tuple()
        displacements = _displacements(vertices, anchors_seq[index])
        volume_error_percent = 0.0
        if solver.target_volume is not None:
            volume_error_percent = 100.0 * (
                mesh_volume(vertices, solver.faces) - solver.target_volume
            ) / abs(solver.target_volume)
        frame_results.append({
            "frame": frames[index]["frame"],
            "time_s": frames[index]["time_s"],
            "vertices": vertices,
            "displacements": displacements,
            "rest_deltas": rest_space_deltas(rest_mesh, fks[index], displacements),
            "diagnostics": {
                **_diagnostics(displacements, solver.velocities),
                "volume_error_percent": round(volume_error_percent, 5),
            },
        })

    capture(0)
    for fi in range(1, len(frames)):
        prev = anchors_seq[fi - 1]
        cur = anchors_seq[fi]
        anchors = [[0.0, 0.0, 0.0] for _ in range(solver.count)]
        for sub in range(1, substeps + 1):
            t = sub / float(substeps)
            inv_t = 1.0 - t
            for vi in range(solver.count):
                p = prev[vi]
                c = cur[vi]
                row = anchors[vi]
                row[0] = p[0] * inv_t + c[0] * t
                row[1] = p[1] * inv_t + c[1] * t
                row[2] = p[2] * inv_t + c[2] * t
            solver.step(dt, anchors)
        capture(fi)

    max_disp = max(fr["diagnostics"]["max_displacement_m"] for fr in frame_results)
    mean_disp = _mean([fr["diagnostics"]["mean_displacement_m"] for fr in frame_results])
    max_abs_volume_error = max(
        abs(fr["diagnostics"]["volume_error_percent"]) for fr in frame_results
    )
    return {
        "schema": "slice.softbody.anim/1.0",
        "state": PREDICTED,
        "basis": (
            "continuous volume-preserving mass-spring soft tissue over animated LBS "
            "skeletal anchors with neural surrogate constitutive modulation; predictive, not measured"
        ),
        "solver": {
            "type": "semi_implicit_euler_mass_spring",
            "particle_count": solver.count,
            "spring_count": len(solver.edges),
            "requested_substeps_per_frame": requested_substeps,
            "substeps_per_frame": substeps,
            "dt_s": round(dt, 7),
            "ground_y_m": round(solver.ground_y, 4),
            "volume_preservation": solver.volume_preservation,
            "volume_constraint": solver.volume_constraint_report(),
            "target_volume_m3": (
                round(solver.target_volume, 8) if solver.target_volume is not None else None
            ),
            "max_abs_volume_error_percent": round(max_abs_volume_error, 5),
        },
        "neural_model": neural_model_report(neural_model or DEFAULT_MODEL),
        "diagnostics": {
            "max_displacement_m": round(max_disp, 5),
            "mean_displacement_m": round(mean_disp, 5),
        },
        "frames": frame_results,
    }


def compress_frame_deltas(
    frame_deltas: Sequence[Sequence[Vec3]],
    *,
    max_basis: int = 12,
    relative_error: float = 0.005,
) -> Optional[dict]:
    """Compress per-frame rest-space morph deltas into an orthonormal basis.

    The compressor is deterministic and dependency-free. It forms the small
    frame-by-frame Gram matrix, extracts dominant eigenvectors by deflated
    power iteration, and lifts them back into vertex space as an uncentered
    PCA basis. Zero is the natural no-deformation state, so the data are not
    mean-centred. Returns None when compression is disabled, the clip is too
    short to benefit, deformation is numerically zero, the requested quality
    target cannot be met within the basis limit, or the compressed payload
    would not be smaller than one target per frame.
    """
    try:
        requested_basis = int(max_basis)
    except (TypeError, ValueError):
        raise ValueError("max_basis must be an integer") from None
    if requested_basis <= 0:
        return None
    if requested_basis > 128:
        raise ValueError("max_basis must be at most 128")
    frames_in = list(frame_deltas)
    if not frames_in:
        raise ValueError("frame_deltas must not be empty")
    n_frames = len(frames_in)
    if n_frames <= requested_basis:
        return None
    vertex_count = len(frames_in[0])
    if vertex_count == 0:
        raise ValueError("frame_deltas must include vertices")

    flats: List[List[float]] = []
    for fi, rows in enumerate(frames_in):
        if len(rows) != vertex_count:
            raise ValueError("all softbody frames must have the same vertex count")
        flat: List[float] = []
        for vi, row in enumerate(rows):
            if len(row) != 3:
                raise ValueError(f"frame_deltas[{fi}][{vi}] must be a 3D vector")
            vals = [float(c) for c in row]
            if any(not math.isfinite(c) for c in vals):
                raise ValueError("frame_deltas must contain only finite numbers")
            flat.extend(vals)
        flats.append(flat)

    dim = vertex_count * 3
    original_energy = sum(x * x for row in flats for x in row)
    if original_energy <= 1e-18:
        return None

    tolerance = max(0.0, float(relative_error))
    limit = min(requested_basis, n_frames)

    # Gram matrix G = X Xᵀ. For animation export the frame count is much
    # smaller than the flattened vertex dimension, making this much cheaper
    # than covariance in vertex space.
    gram = [[0.0] * n_frames for _ in range(n_frames)]
    for i in range(n_frames):
        xi = flats[i]
        for j in range(i + 1):
            xj = flats[j]
            value = sum(xi[k] * xj[k] for k in range(dim))
            gram[i][j] = value
            gram[j][i] = value

    work = [row[:] for row in gram]
    eigenpairs: List[Tuple[float, List[float]]] = []
    captured_energy = 0.0
    for b in range(limit):
        # Deterministic non-axis-aligned initialization avoids pathological
        # orthogonality while keeping exports reproducible.
        v = [
            math.sin((i + 1) * (b + 3) * 12.9898)
            + 0.35 * math.cos((i + 2) * (b + 5) * 4.1414)
            for i in range(n_frames)
        ]
        for _, q in eigenpairs:
            dot = sum(v[i] * q[i] for i in range(n_frames))
            for i in range(n_frames):
                v[i] -= dot * q[i]
        norm = math.sqrt(sum(x * x for x in v))
        if norm <= 1e-14:
            break
        v = [x / norm for x in v]

        previous_lambda = 0.0
        for _iteration in range(160):
            w = [
                sum(work[i][j] * v[j] for j in range(n_frames))
                for i in range(n_frames)
            ]
            for _, q in eigenpairs:
                dot = sum(w[i] * q[i] for i in range(n_frames))
                for i in range(n_frames):
                    w[i] -= dot * q[i]
            norm = math.sqrt(sum(x * x for x in w))
            if norm <= 1e-14:
                break
            v = [x / norm for x in w]
            rayleigh = 0.0
            for i in range(n_frames):
                row_dot = sum(work[i][j] * v[j] for j in range(n_frames))
                rayleigh += v[i] * row_dot
            if abs(rayleigh - previous_lambda) <= max(1e-13, abs(rayleigh) * 1e-11):
                break
            previous_lambda = rayleigh

        eigenvalue = 0.0
        for i in range(n_frames):
            row_dot = sum(work[i][j] * v[j] for j in range(n_frames))
            eigenvalue += v[i] * row_dot
        if eigenvalue <= max(1e-14, original_energy * 1e-14):
            break
        eigenpairs.append((eigenvalue, v))
        captured_energy += eigenvalue
        for i in range(n_frames):
            vi = v[i]
            for j in range(n_frames):
                work[i][j] -= eigenvalue * vi * v[j]
        if captured_energy / original_energy >= 1.0 - tolerance * tolerance:
            break

    basis_count = len(eigenpairs)
    if basis_count == 0:
        return None
    original_scalars = n_frames * dim
    compressed_scalars = basis_count * dim + n_frames * basis_count
    if compressed_scalars >= original_scalars:
        return None

    basis_flat: List[List[float]] = []
    coefficients: List[List[float]] = [[] for _ in range(n_frames)]
    for eigenvalue, v in eigenpairs:
        scale = 1.0 / math.sqrt(eigenvalue)
        unit = [0.0] * dim
        for fi in range(n_frames):
            factor = v[fi] * scale
            row = flats[fi]
            for k in range(dim):
                unit[k] += factor * row[k]
        unit_norm = math.sqrt(sum(x * x for x in unit))
        if unit_norm <= 1e-14:
            continue
        unit = [x / unit_norm for x in unit]
        # Power iteration and deflation are accurate but not exact in finite
        # precision. A final Gram-Schmidt pass makes the exported basis truly
        # orthonormal before coefficients are computed.
        for prior in basis_flat:
            dot = sum(unit[k] * prior[k] for k in range(dim))
            for k in range(dim):
                unit[k] -= dot * prior[k]
        unit_norm = math.sqrt(sum(x * x for x in unit))
        if unit_norm <= 1e-14:
            continue
        unit = [x / unit_norm for x in unit]
        basis_flat.append(unit)

    basis_count = len(basis_flat)
    if basis_count == 0:
        return None
    for fi in range(n_frames):
        coefficients[fi] = [
            sum(flats[fi][k] * unit[k] for k in range(dim))
            for unit in basis_flat
        ]

    total_residual_energy = 0.0
    frame_errors: List[float] = []
    abs_errors: List[float] = []
    for fi in range(n_frames):
        res_e = 0.0
        orig_e = sum(x * x for x in flats[fi])
        row = []
        for k in range(dim):
            reconstructed = sum(
                coefficients[fi][bi] * basis_flat[bi][k]
                for bi in range(basis_count)
            )
            err = flats[fi][k] - reconstructed
            row.append(err)
            res_e += err * err
        total_residual_energy += res_e
        frame_errors.append(math.sqrt(res_e / orig_e) if orig_e > 1e-18 else 0.0)
        for vi in range(vertex_count):
            dx, dy, dz = row[3 * vi], row[3 * vi + 1], row[3 * vi + 2]
            abs_errors.append(math.sqrt(dx * dx + dy * dy + dz * dz))

    basis_deltas: List[List[Vec3]] = []
    for unit in basis_flat:
        basis_deltas.append([
            (unit[3 * vi], unit[3 * vi + 1], unit[3 * vi + 2])
            for vi in range(vertex_count)
        ])

    compressed_scalars = basis_count * dim + n_frames * basis_count
    if compressed_scalars >= original_scalars:
        return None
    measured_relative_error = math.sqrt(total_residual_energy / original_energy)
    if measured_relative_error > tolerance + 1e-12:
        return None
    ratio = original_scalars / float(compressed_scalars)
    return {
        "basis_deltas": basis_deltas,
        "coefficients": coefficients,
        "report": {
            "schema": "slice.softbody.morph-compression/1.0",
            "method": "uncentered_pca_power_iteration",
            "frame_count": n_frames,
            "basis_count": basis_count,
            "requested_max_basis": requested_basis,
            "relative_error_target": round(tolerance, 6),
            "relative_frobenius_error": round(math.sqrt(total_residual_energy / original_energy), 6),
            "mean_frame_relative_error": round(_mean(frame_errors), 6),
            "max_frame_relative_error": round(max(frame_errors, default=0.0), 6),
            "mean_absolute_error_m": round(_mean(abs_errors), 6),
            "max_absolute_error_m": round(max(abs_errors, default=0.0), 6),
            "original_scalar_count": original_scalars,
            "compressed_scalar_count": compressed_scalars,
            "scalar_compression_ratio": round(ratio, 3),
        },
    }


def compact_report(result: dict) -> dict:
    """Small JSON-safe provenance summary for embedding in exports.

    The summary copies six top-level keys verbatim, so a dict that is
    not a simulator result is rejected with a ValueError naming the
    missing key instead of failing with a bare KeyError.
    """
    if not isinstance(result, dict):
        raise ValueError(
            "softbody result must be a dict as produced by "
            "simulate_mesh / simulate_clip"
        )
    for key in ("schema", "state", "basis", "solver", "neural_model", "diagnostics"):
        if key not in result:
            raise ValueError(f"softbody result is missing required key '{key}'")
    return {
        "schema": result["schema"],
        "state": result["state"],
        "basis": result["basis"],
        "solver": result["solver"],
        "neural_model": result["neural_model"],
        "diagnostics": result["diagnostics"],
    }
