"""Neural soft-body tissue dynamics for SMPL-24 meshes (pure Python stdlib).

Slice's mesh is normally rigidly skinned to the SMPL skeleton. This module adds
a predictive soft-tissue layer on top of Linear Blend Skinning: every mesh vertex
becomes a particle, mesh edges become viscoelastic springs, skeletal LBS positions
act as moving anatomical anchors, and a small neural network modulates the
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

import json
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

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


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vscale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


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
        self.hidden_biases = [float(v) for v in hidden_biases]
        if len(self.hidden_biases) != self.hidden_count:
            raise ValueError("hidden_biases length must match hidden_weights")
        self.output_weights = _finite_rows(output_weights, self.hidden_count, "output_weights")
        if len(self.output_weights) != self.output_count:
            raise ValueError(f"output_weights must have {self.output_count} rows")
        self.output_biases = [float(v) for v in output_biases]
        if len(self.output_biases) != self.output_count:
            raise ValueError(f"output_biases must have {self.output_count} values")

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

    def response(self, features: Sequence[float]) -> dict:
        """Bounded constitutive scales for one particle at one instant."""
        r = self.raw_outputs(features)
        return {
            "stiffness_scale": 0.90 + 0.35 * math.tanh(r[0]),
            "damping_scale": 0.90 + 0.30 * math.tanh(r[1]),
            "inertia_scale": 0.90 + 0.35 * math.tanh(r[2]),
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
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        data = [
            ([float(x) for x in x_in], [float(y) for y in y_out])
            for x_in, y_out in samples
        ]
        if not data:
            raise ValueError("samples must not be empty")
        for x_in, y_out in data:
            if len(x_in) != self.input_count or len(y_out) != self.output_count:
                raise ValueError("sample shapes must be 6 inputs and 3 outputs")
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
        return losses

    def to_dict(self) -> dict:
        return {
            "schema": "slice.neural-constitutive/1.0",
            "input_names": list(INPUT_NAMES),
            "output_names": list(OUTPUT_NAMES),
            "hidden_weights": [list(r) for r in self.hidden_weights],
            "hidden_biases": list(self.hidden_biases),
            "output_weights": [list(r) for r in self.output_weights],
            "output_biases": list(self.output_biases),
        }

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
        )

    @classmethod
    def load(cls, path: str) -> "NeuralConstitutiveModel":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


DEFAULT_MODEL = NeuralConstitutiveModel()


class NeuralSoftBodySolver:
    """Mass-spring soft tissue solver constrained to an articulated LBS mesh."""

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
    ) -> None:
        self.mesh = rest_mesh
        self.neural_model = neural_model or DEFAULT_MODEL
        self.particle_mass = max(1e-5, float(particle_mass_kg))
        self.anchor_stiffness = float(anchor_stiffness)
        self.spring_stiffness = float(spring_stiffness)
        self.damping = float(damping)
        self.ground_y = float(ground_y) if ground_y is not None else None
        self.max_offset = max(0.01, float(max_offset_m))

        vertices = rest_mesh["vertices"]
        self.count = len(vertices)
        edges = set()
        for face in rest_mesh["faces"]:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                if a != b:
                    edges.add((min(a, b), max(a, b)))
        self.edges = sorted(edges)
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
        self._prev_strain = [0.0] * len(self.edges)

    def reset(self, positions: Sequence[Vec3]) -> None:
        self.positions = [[float(x), float(y), float(z)] for x, y, z in positions]
        self.velocities = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        self._prev_strain = [0.0] * len(self.edges)
        # The source image gives no measured floor plane. Default to the
        # lowest point of the initial skinned surface; callers with a metric
        # scene/foot-lock plane can pass that plane explicitly.
        if self.ground_y is None:
            self.ground_y = min(p[1] for p in self.positions)

    def _edge_measurements(
        self,
        positions: Sequence[Sequence[float]],
        rest_lengths: Sequence[float],
        dt: float,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        strains: List[float] = []
        strain_rates: List[float] = []
        mean_abs = [0.0] * self.count
        mean_rate = [0.0] * self.count
        for ei, (a, b) in enumerate(self.edges):
            d = (
                positions[b][0] - positions[a][0],
                positions[b][1] - positions[a][1],
                positions[b][2] - positions[a][2],
            )
            length = _vnorm(d)
            rest = max(1e-6, rest_lengths[ei])
            strain = length / rest - 1.0
            rate = (strain - self._prev_strain[ei]) / max(1e-6, dt)
            strains.append(strain)
            strain_rates.append(rate)
            mean_abs[a] += abs(strain)
            mean_abs[b] += abs(strain)
            mean_rate[a] += abs(rate)
            mean_rate[b] += abs(rate)
        for i in range(self.count):
            n = max(1, len(self.incident[i]))
            mean_abs[i] /= n
            mean_rate[i] /= n
        self._prev_strain = strains
        return strains, strain_rates, mean_abs, mean_rate

    def step(
        self,
        dt: float,
        anchors: Sequence[Vec3],
        *,
        gravity: Vec3 = (0.0, -9.81, 0.0),
    ) -> None:
        """Advance one semi-implicit Euler step toward current anatomical anchors."""
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if len(anchors) != self.count:
            raise ValueError("anchors length must match mesh vertices")

        rest_lengths = [
            max(1e-6, _vnorm(_vsub(anchors[b], anchors[a])))
            for a, b in self.edges
        ]
        strains, strain_rates, mean_strain, mean_rate = self._edge_measurements(
            self.positions, rest_lengths, dt,
        )

        responses: List[dict] = []
        for i in range(self.count):
            offset = _vsub(self.positions[i], anchors[i])  # type: ignore[arg-type]
            speed = _vnorm(self.velocities[i])  # type: ignore[arg-type]
            features = (
                min(2.5, _vnorm(offset) * 20.0),
                min(2.5, speed * 0.8),
                min(2.5, mean_strain[i] * 18.0),
                min(2.5, mean_rate[i] * 0.15),
                self.height_fraction[i],
                self.extremity_weight[i],
            )
            responses.append(self.neural_model.response(features))

        forces = [[0.0, 0.0, 0.0] for _ in range(self.count)]
        for i in range(self.count):
            mass = self.masses[i]
            res = responses[i]
            # The neural inertia scale acts as a local effective-density/mass
            # modulation. Gravitational force scales with the same effective
            # mass, preserving static sag while changing dynamic lag/overshoot.
            eff_mass = mass * res["inertia_scale"]
            forces[i][0] += gravity[0] * eff_mass
            forces[i][1] += gravity[1] * eff_mass
            forces[i][2] += gravity[2] * eff_mass
            damp = self.damping * res["damping_scale"]
            for c in range(3):
                forces[i][c] -= damp * self.velocities[i][c]
                forces[i][c] += (
                    self.anchor_stiffness
                    * res["stiffness_scale"]
                    * (anchors[i][c] - self.positions[i][c])
                )

        for ei, (a, b) in enumerate(self.edges):
            pa, pb = self.positions[a], self.positions[b]
            d = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            length = _vnorm(d)
            if length < 1e-9:
                continue
            direction = _vscale(d, 1.0 / length)
            extension = length - rest_lengths[ei]
            rel_v = (
                self.velocities[b][0] - self.velocities[a][0],
                self.velocities[b][1] - self.velocities[a][1],
                self.velocities[b][2] - self.velocities[a][2],
            )
            rate_damp = 1.6 * _vdot(rel_v, direction)
            stiffness = self.spring_stiffness * 0.5 * (
                responses[a]["stiffness_scale"] + responses[b]["stiffness_scale"]
            )
            magnitude = stiffness * extension + rate_damp
            fx, fy, fz = _vscale(direction, magnitude)
            forces[a][0] += fx
            forces[a][1] += fy
            forces[a][2] += fz
            forces[b][0] -= fx
            forces[b][1] -= fy
            forces[b][2] -= fz

        for i in range(self.count):
            inv_mass = 1.0 / max(1e-6, self.masses[i] * responses[i]["inertia_scale"])
            for c in range(3):
                self.velocities[i][c] += forces[i][c] * inv_mass * dt
                self.positions[i][c] += self.velocities[i][c] * dt

            # Soft tissue cannot separate arbitrarily from its anatomical anchor.
            # This projection is a stability constraint, not collision geometry.
            off = _vsub(self.positions[i], anchors[i])  # type: ignore[arg-type]
            dist = _vnorm(off)
            if dist > self.max_offset:
                scale = self.max_offset / dist
                for c in range(3):
                    self.positions[i][c] = anchors[i][c] + off[c] * scale
                    self.velocities[i][c] *= 0.35

            # Floor contact: non-penetration plus strongly damped tangential slip.
            if self.positions[i][1] < self.ground_y:
                self.positions[i][1] = self.ground_y
                if self.velocities[i][1] < 0.0:
                    self.velocities[i][1] = -self.velocities[i][1] * 0.05
                self.velocities[i][0] *= 0.72
                self.velocities[i][2] *= 0.72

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
) -> dict:
    """Simulate quasi-static neural soft tissue for one SMPL fit.

    Returns posed-world deformed vertices, world displacements, rest-space morph
    deltas, and solver diagnostics. The result is suitable for glTF morph-target
    export or direct OBJ/JSON vertex replacement.
    """
    if settle_seconds <= 0:
        raise ValueError("settle_seconds must be positive")
    rest_mesh, fk = _mesh_and_fk(fit, mesh_data=mesh_data, template=template)
    anchors = mesh_mod.skin_mesh(rest_mesh, fk)["vertices"]
    solver = NeuralSoftBodySolver(rest_mesh, neural_model=neural_model, ground_y=ground_y)
    solver.reset(anchors)
    steps = max(1, int(round(settle_seconds / dt)))
    for _ in range(steps):
        solver.step(dt, anchors)

    vertices = solver.positions_tuple()
    displacements = _displacements(vertices, anchors)
    rest_deltas = rest_space_deltas(rest_mesh, fk, displacements)
    diag = _diagnostics(displacements, solver.velocities)
    return {
        "schema": "slice.softbody/1.0",
        "state": PREDICTED,
        "basis": (
            "mass-spring soft tissue over LBS skeletal anchors with a neural "
            "constitutive model; predictive tissue dynamics, not measured deformation"
        ),
        "solver": {
            "type": "semi_implicit_euler_mass_spring",
            "particle_count": solver.count,
            "spring_count": len(solver.edges),
            "steps": steps,
            "dt_s": round(dt, 7),
            "settle_seconds": round(steps * dt, 5),
            "ground_y_m": round(solver.ground_y, 4),
        },
        "neural_model": {
            "schema": "slice.neural-constitutive/1.0",
            "inputs": list(INPUT_NAMES),
            "outputs": list(OUTPUT_NAMES),
            "provenance": "deterministic built-in constitutive prior (replaceable/trainable)",
        },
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
) -> dict:
    """Simulate continuous neural soft tissue across an anim3d clip.

    The particle state carries forward across frames, so skeletal acceleration
    produces lag, overshoot, and decaying jiggle instead of independent per-frame
    deformation. Per-frame `rest_deltas` can be exported as morph targets.
    """
    frames = clip.get("frames") or []
    if not frames:
        raise ValueError("clip contains no frames")
    requested_substeps = max(1, int(substeps_per_frame))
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
    solver = NeuralSoftBodySolver(rest_mesh, neural_model=neural_model, ground_y=ground_y)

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
    for _ in range(18):
        solver.step(1.0 / 240.0, anchors_seq[0])

    frame_results: List[dict] = []

    def capture(index: int) -> None:
        vertices = solver.positions_tuple()
        displacements = _displacements(vertices, anchors_seq[index])
        frame_results.append({
            "frame": frames[index]["frame"],
            "time_s": frames[index]["time_s"],
            "vertices": vertices,
            "displacements": displacements,
            "rest_deltas": rest_space_deltas(rest_mesh, fks[index], displacements),
            "diagnostics": _diagnostics(displacements, solver.velocities),
        })

    capture(0)
    for fi in range(1, len(frames)):
        prev = anchors_seq[fi - 1]
        cur = anchors_seq[fi]
        for sub in range(1, substeps + 1):
            t = sub / float(substeps)
            anchors = [
                (
                    prev[vi][0] * (1.0 - t) + cur[vi][0] * t,
                    prev[vi][1] * (1.0 - t) + cur[vi][1] * t,
                    prev[vi][2] * (1.0 - t) + cur[vi][2] * t,
                )
                for vi in range(solver.count)
            ]
            solver.step(dt, anchors)
        capture(fi)

    max_disp = max(fr["diagnostics"]["max_displacement_m"] for fr in frame_results)
    mean_disp = _mean([fr["diagnostics"]["mean_displacement_m"] for fr in frame_results])
    return {
        "schema": "slice.softbody.anim/1.0",
        "state": PREDICTED,
        "basis": (
            "continuous mass-spring soft tissue over animated LBS skeletal anchors "
            "with neural constitutive modulation; predictive, not measured"
        ),
        "solver": {
            "type": "semi_implicit_euler_mass_spring",
            "particle_count": solver.count,
            "spring_count": len(solver.edges),
            "requested_substeps_per_frame": requested_substeps,
            "substeps_per_frame": substeps,
            "dt_s": round(dt, 7),
            "ground_y_m": round(solver.ground_y, 4),
        },
        "neural_model": {
            "schema": "slice.neural-constitutive/1.0",
            "inputs": list(INPUT_NAMES),
            "outputs": list(OUTPUT_NAMES),
            "provenance": "deterministic built-in constitutive prior (replaceable/trainable)",
        },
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
    """Small JSON-safe provenance summary for embedding in exports."""
    return {
        "schema": result["schema"],
        "state": result["state"],
        "basis": result["basis"],
        "solver": result["solver"],
        "neural_model": result["neural_model"],
        "diagnostics": result["diagnostics"],
    }
