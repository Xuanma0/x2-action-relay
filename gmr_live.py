"""CPU-only camera-landmark adapter for the official ICRA 2026 GMR solver.

One GMRLive per stream. The six keys are left/right shoulder/elbow/wrist,
e.g. left_shoulder. XYZ triples are in metres, +X forward, +Y anatomical
left, +Z up, with the shoulder midpoint as origin. Call calibrate(points)
while the human's arms are at rest, then retarget(points) on valid frames.

Outputs are radians relative to reference_arm_rad, not per-frame increments
and not absolute AimDK arm_pos. There is no camera, transport or robot I/O.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from threading import RLock
import types
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


GMR_COMMIT = "bb1bbe40774794fceb2a7c579a3464a28e68c844"
MODEL_COMMIT = "575cc6b988f976c23550e0db85aa1e5475d3652d"
DEFAULT_CACHE = Path(__file__).resolve().parent / ".gmr_cache"
SOLVER_MODEL = "AgiBot X2 Ultra v1.3.0 passive-fist vendor model"
SIDES = ("left", "right")
POINT_KEYS = tuple(f"{s}_{part}" for s in SIDES for part in ("shoulder", "elbow", "wrist"))
AIMDK_JOINTS = tuple(
    f"{s}_{part}_joint" for s in SIDES
    for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_yaw", "wrist_pitch", "wrist_roll")
)
ACTIVE_INDICES = (0, 1, 3, 7, 8, 10)
ACTIVE_JOINTS = tuple(AIMDK_JOINTS[i] for i in ACTIVE_INDICES)
_EE_BODIES = tuple(f"{s}_{p}_link" for s in SIDES for p in ("elbow", "wrist_yaw"))
_TASK_KEYS = ("left_elbow", "left_wrist", "right_elbow", "right_wrist")
_FIXED_MODELED_INDICES = (2, 4, 9, 11)
_ROOT_KEY = "root"
_ROOT_BODY = "torso_link"
_ROBOT_KEY = "x2_u130_fist_arm6"
_SRC_KEY = "shoulder_centered_landmarks"
_XML_NAME = "x2_fist_arm6.xml"
_CONFIG_NAME = "x2_fist_arm6.ik.json"

_GMR_RAW = f"https://raw.githubusercontent.com/YanjieZe/GMR/{GMR_COMMIT}/"
_MODEL_RAW = f"https://raw.githubusercontent.com/AgibotTech/agibot_x2_urdf/{MODEL_COMMIT}/"
_PINS = {
    "gmr/motion_retarget.py": (_GMR_RAW + "general_motion_retargeting/motion_retarget.py",
                              "3a4f9fb0d13b204c8dcbb2ab62db59bce9de81b1f5911167aa73f079e0c90663"),
    "gmr/params.py": (_GMR_RAW + "general_motion_retargeting/params.py",
                      "3506cdd277375139770b0ced7108719145620a389a8dee85bc6c94c6bf135bef"),
    "gmr/LICENSE": (_GMR_RAW + "LICENSE",
                    "c5a85c0b0012230739a0ab8f30eafba7f8ee7a1b29e025d01e27fa330298e522"),
    "vendor/x2_fist.xml": (_MODEL_RAW + "X2_URDF-v1.3.0/x2_fist.xml",
                           "3d32945e32d36442bc25fef44e4d96ae37fb79355beb8bca327287fbd983d050"),
    "vendor/LICENSE": (_MODEL_RAW + "LICENSE",
                       "d5777bea50dc2cd111845d8a9c51ab990d188ce343b843e5ad3e653b5fa8fdab"),
}
_LOAD_LOCK = RLock()


class RetargetError(RuntimeError):
    """No new deltas were produced. The caller should discard the frame."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _read_verified(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if _sha(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def _fetch_one(root: Path, relative: str) -> None:
    path = root / relative
    url, digest = _PINS[relative]
    try:
        _read_verified(path, digest)
        return
    except (FileNotFoundError, ValueError):
        pass
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "X2-GMR-headless/1"})
            with urlopen(request, timeout=15) as response:
                data = response.read(1 << 20)
            break
        except OSError as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code in (403, 404)):
                raise RuntimeError(f"Could not fetch pinned file {relative}: {url}") from exc
            time.sleep(0.5 * (attempt + 1))
    if _sha(data) != digest:
        raise ValueError(f"Download SHA-256 mismatch: {url}")
    _atomic_write(path, data)


def _derive_mjcf(vendor: bytes) -> bytes:
    """Keep the exact parent transforms, joint axes and bounds for arm FK.

    Fixed at the vendor qpos0 are the floating pelvis, waist and inactive
    hinges. The four frozen but modeled arm hinges can be rebased at runtime.
    No meshes, contacts, sensors or actuators are needed for this IK model.
    """
    original = ET.fromstring(vendor)
    if original.get("model") != "x2_fist":
        raise ValueError("Expected the pinned X2 passive-fist MJCF")
    retained = set()
    model = ET.Element("mujoco", model=_ROBOT_KEY)
    model.append(ET.Element("compiler", angle="radian", eulerseq="XYZ", autolimits="true"))
    model.append(deepcopy(original.find("option")))
    world = ET.SubElement(model, "worldbody")

    def keep_arm_tree(source: ET.Element) -> ET.Element | None:
        subtrees = [node for body in source.findall("body")
                    if (node := keep_arm_tree(body)) is not None]
        if not subtrees and source.get("name") not in _EE_BODIES:
            return None
        attrs = {k: v for k, v in source.attrib.items() if k != "childclass"}
        body = ET.Element("body", attrs)
        for inertial in source.findall("inertial"):
            body.append(deepcopy(inertial))
        for j in source.findall("joint"):
            name = j.attrib["name"]
            if float(j.get("ref", "0")) != 0.0 or j.get("type", "hinge") != "hinge":
                raise ValueError(f"Unexpected joint convention in the pinned arm chain: {name}")
            if name in ACTIVE_JOINTS:
                retained.add(name)
                ET.SubElement(body, "joint", dict(
                    name=name, type="hinge", pos=j.attrib["pos"], axis=j.attrib["axis"],
                    range=j.attrib["range"], limited="true",
                ))
        body.extend(subtrees)
        return body

    for body in original.findall("./worldbody/body"):
        node = keep_arm_tree(body)
        if node is not None:
            world.append(node)
    if retained != set(ACTIVE_JOINTS):
        raise ValueError(f"Active arm joints missing from vendor model: {set(ACTIVE_JOINTS) - retained}")
    ET.indent(model)
    return ET.tostring(model, encoding="utf-8", xml_declaration=True) + b"\n"


def _ik_config() -> bytes:
    def stage(elbow_weight, wrist_weight):
        pairs = ((_ROOT_BODY, _ROOT_KEY, 1.0), *zip(
            _EE_BODIES, _TASK_KEYS, (elbow_weight, wrist_weight) * 2
        ))
        return {body: [target, weight, 0.0, [0., 0., 0.], [1., 0., 0., 0.]]
                for body, target, weight in pairs}
    return (json.dumps(dict(
        human_root_name=_ROOT_KEY, robot_root_name=_ROOT_BODY, ground_height=0.0,
        human_height_assumption=1.0, human_scale_table={n: 1.0 for n in (_ROOT_KEY, *_TASK_KEYS)},
        use_ik_match_table1=True, use_ik_match_table2=True,
        ik_match_table1=stage(20.0, 60.0), ik_match_table2=stage(100.0, 70.0),
    ), indent=2) + "\n").encode("ascii")


def _derived_files(vendor: bytes) -> dict[str, bytes]:
    return {_XML_NAME: _derive_mjcf(vendor), _CONFIG_NAME: _ik_config()}


def prepare_cache(cache_dir: str | Path = DEFAULT_CACHE) -> Path:
    """Download only pinned, hashed sources/licenses and build the arm-only MJCF."""
    root = Path(cache_dir).resolve()
    with ThreadPoolExecutor(max_workers=len(_PINS)) as pool:
        list(pool.map(lambda name: _fetch_one(root, name), _PINS))
    vendor = _read_verified(root / "vendor/x2_fist.xml", _PINS["vendor/x2_fist.xml"][1])
    for name, data in _derived_files(vendor).items():
        path = root / name
        if not path.is_file() or path.read_bytes() != data:
            _atomic_write(path, data)
    return root


def _offline_sources(root: Path) -> dict[str, bytes]:
    try:
        sources = {n: _read_verified(root / n, sha) for n, (_, sha) in _PINS.items()}
        for n, data in _derived_files(sources["vendor/x2_fist.xml"]).items():
            if (root / n).read_bytes() != data:
                raise ValueError(f"Derived file differs from the pinned inputs: {root / n}")
    except (FileNotFoundError, ValueError) as exc:
        raise RetargetError(f"GMR cache missing or invalid. Run gmr_live.py --setup: {exc}") from exc
    return sources


class _MinkABI:
    """Bridge this commit's positional 'limits' to Mink's keyword-only use here.

    The sixth argument in the current Mink signature is safety_break. Do not
    change GMR's stages or replace the real QP, and do not patch Mink globally.
    """
    def __init__(self, mink):
        self.module = mink
        self.qp_calls = 0

    def __getattr__(self, name):
        return getattr(self.module, name)

    def solve_ik(self, configuration, tasks, dt, solver, damping, limits):
        self.qp_calls += 1
        return self.module.solve_ik(configuration, tasks, dt, solver, damping, limits=limits)


def _new_engine(root: Path, sources: dict[str, bytes], mink, verbose: bool):
    # Execute the verified bytes verbatim. A short-lived private package lets
    # the relative params import work without running GMR's eager __init__.
    package_name = "_x2_gmr_pinned_" + GMR_COMMIT[:7]
    package = types.ModuleType(package_name)
    package.__path__ = [str(root / "gmr")]
    params = types.ModuleType(package_name + ".params")
    core = types.ModuleType(package_name + ".motion_retarget")
    modules = (package, params, core)
    with _LOAD_LOCK:
        prior = {m.__name__: sys.modules.get(m.__name__) for m in modules}
        try:
            for module in modules:
                sys.modules[module.__name__] = module
            for n, module in (("gmr/params.py", params), ("gmr/motion_retarget.py", core)):
                module.__file__ = str(root / n)
                module.__package__ = package_name
                exec(compile(sources[n], module.__file__, "exec"), module.__dict__)
        finally:
            for name, module in prior.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    core.ROBOT_XML_DICT[_ROBOT_KEY] = root / _XML_NAME
    core.IK_CONFIG_DICT[_SRC_KEY] = {_ROBOT_KEY: root / _CONFIG_NAME}
    adapter = _MinkABI(mink)
    core.mink = adapter
    if not verbose:
        core.print = lambda *args, **kwargs: None
    engine = core.GeneralMotionRetargeting(_SRC_KEY, _ROBOT_KEY, solver="daqp",
                                            damping=0.5, verbose=verbose)
    return engine, adapter


class GMRLive:
    """Stateful, single-threaded arm retargeter. Construct once per stream.

    reference_arm_rad is a 14-value neutral in AimDK order. Default: vendor
    hinge zero (offline use). Pass the actual upstream bridge's measured
    baseline to model its offsets and joint-limit headroom. Inactive yaw
    joints stay at that baseline in FK. Wrist pitch/roll have no hinge in
    the passive-fist model, but their four AimDK deltas are always zero.
    This validates the pose against the solver model, not hardware identity.
    """

    def __init__(self, reference_arm_rad=None, *, cache_dir=DEFAULT_CACHE, verbose=False):
        import mink
        import mujoco
        import numpy as np
        from scipy.spatial.transform import Rotation
        from qpsolvers import available_solvers

        if "daqp" not in available_solvers:
            raise RetargetError("DAQP missing. Install requirements-camera.txt on the camera PC.")
        self._np = np
        self._mujoco = mujoco
        self._rotation = Rotation
        self.cache_dir = Path(cache_dir).resolve()
        sources = _offline_sources(self.cache_dir)
        self._gmr, self._solver = _new_engine(self.cache_dir, sources, mink, verbose)
        model = self._gmr.model
        if model.nq != len(ACTIVE_INDICES) or model.nv != model.nq or model.nu:
            raise RetargetError("The arm-only model does not contain exactly six solver DoFs")
        self._qidx = np.array([int(model.joint(n).qposadr[0]) for n in ACTIVE_JOINTS])
        self._ranges = np.array([model.joint(n).range.copy() for n in ACTIVE_JOINTS])
        self._root_id = model.body(_ROOT_BODY).id
        self._ee_ids = np.array([model.body(n).id for n in _EE_BODIES])
        self._roll_ids = np.array([model.body(f"{s}_shoulder_roll_link").id for s in SIDES])

        reference = np.zeros(14) if reference_arm_rad is None else np.asarray(reference_arm_rad, dtype=float)
        if reference.shape != (14,) or not np.isfinite(reference).all():
            raise ValueError("reference_arm_rad must have 14 finite values in AimDK order")
        self.reference_arm_rad = tuple(map(float, reference))
        vendor = ET.fromstring(sources["vendor/x2_fist.xml"])
        self._validate_and_freeze_reference(vendor, reference)
        self._q_ref = model.qpos0.copy()
        self._q_ref[self._qidx] = reference[list(ACTIVE_INDICES)]
        self._gmr.configuration.update(self._q_ref)
        data = self._gmr.configuration.data
        self._root = data.xpos[self._root_id].copy()
        self._roll = data.xpos[self._roll_ids].copy()
        elbow = data.xpos[self._ee_ids[::2]]
        wrist = data.xpos[self._ee_ids[1::2]]
        self._segments = np.stack((elbow - self._roll, wrist - elbow), axis=1)
        self._r_length = np.linalg.norm(self._segments, axis=2)
        self._r_dir = self._segments / self._r_length[:, :, None]
        self._r_rot = Rotation.from_quat(data.xquat[self._ee_ids], scalar_first=True)
        self._alignment = None
        self._last_q = self._q_ref.copy()
        self._last_errors = None

    def _validate_and_freeze_reference(self, vendor, reference):
        model, np, mj = self._gmr.model, self._np, self._mujoco
        names = {j.attrib["name"]: (b.attrib["name"], j)
                 for b in vendor.findall(".//body") for j in b.findall("joint")}
        for i in (*ACTIVE_INDICES, *_FIXED_MODELED_INDICES):
            name = AIMDK_JOINTS[i]
            body, joint = names[name]
            lo, hi = map(float, joint.attrib["range"].split())
            q = float(reference[i])
            if not lo <= q <= hi:
                raise ValueError(f"reference_arm_rad[{i}] ({name}) is {q:.6f}; "
                                 f"pinned model limit is [{lo}, {hi}] rad")
            if i not in _FIXED_MODELED_INDICES or q == 0.0:
                continue
            if any(map(float, joint.attrib["pos"].split())) or float(joint.get("ref", "0")):
                raise RetargetError(f"Unexpected fixed hinge anchor: {name}")
            axis = np.asarray(list(map(float, joint.attrib["axis"].split())))
            offset, combined = np.zeros(4), np.zeros(4)
            mj.mju_axisAngle2Quat(offset, axis / np.linalg.norm(axis), q)
            body_id = model.body(body).id
            mj.mju_mulQuat(combined, model.body_quat[body_id], offset)
            model.body_quat[body_id] = combined
        mj.mj_setConst(model, self._gmr.configuration.data)

    @property
    def calibrated(self) -> bool:
        return self._alignment is not None

    @property
    def qp_calls(self) -> int:
        """Cumulative number of upstream GMR -> Mink/DAQP solves."""
        return self._solver.qp_calls

    @property
    def last_target_error_m(self) -> dict[str, float] | None:
        """Cartesian residuals vs. adapted elbow/wrist targets, not camera error."""
        return None if self._last_errors is None else dict(zip(_TASK_KEYS, self._last_errors))

    def _directions(self, points):
        np = self._np
        if not isinstance(points, Mapping):
            raise ValueError("points must map the six POINT_KEYS to XYZ triples")
        try:
            p = np.asarray([points[n] for n in POINT_KEYS], dtype=float)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Expected numeric XYZ triples for {POINT_KEYS}") from exc
        if p.shape != (6, 3) or not np.isfinite(p).all() or np.max(np.abs(p)) > 10:
            raise ValueError("Landmarks must be six finite XYZ triples in metres")
        p = p.reshape(2, 3, 3)
        shoulder_axis = p[0, 0] - p[1, 0]
        if shoulder_axis[1] < 0.08 or not 0.12 <= np.linalg.norm(shoulder_axis) <= 0.85:
            raise ValueError("Shoulders missing, mirrored or incompatible with +Y left and metres")
        segments = np.diff(p, axis=1)
        lengths = np.linalg.norm(segments, axis=2)
        if (lengths < 0.07).any() or (lengths > 0.75).any():
            raise ValueError("Degenerate arm landmark geometry or wrong units")
        return segments / lengths[:, :, None]

    def _targets(self, directions, alignment):
        np = self._np
        local_directions = (alignment @ directions[..., None])[..., 0]
        elbow = self._roll + self._r_length[:, :1] * local_directions[:, 0]
        wrist = elbow + self._r_length[:, 1:] * local_directions[:, 1]
        positions = np.stack((elbow, wrist), axis=1).reshape(4, 3)
        # Orientations are a chart for the SE(3) task, not measured twist.
        # Costs for all orientation channels are zero. Shortest rotations
        # from the reference avoid an arbitrary identity chart as arms lift.
        observed = local_directions.reshape(4, 3)
        rest = self._r_dir.reshape(4, 3)
        quats = [(self._rotation.align_vectors(a, b)[0] * q).as_quat(scalar_first=True)
                 for a, b, q in zip(observed, rest, self._r_rot)]
        human = {_ROOT_KEY: [self._root, [1., 0., 0., 0.]]}
        human.update({n: [p, q] for n, p, q in zip(_TASK_KEYS, positions, quats)})
        return positions, human

    def _solve(self, directions, alignment, start):
        np = self._np
        cfg = self._gmr.configuration
        try:
            positions, targets = self._targets(directions, alignment)
            cfg.update(start)
            q = self._gmr.retarget(targets, offset_to_ground=False)
            active_q = q[self._qidx]
            lo, hi = self._ranges.T
            if (not np.isfinite(q).all() or (active_q < lo - 1e-7).any()
                    or (active_q > hi + 1e-7).any()):
                raise RetargetError("GMR returned a nonfinite or out-of-limits pose")
            q[self._qidx] = np.clip(active_q, lo, hi)
            cfg.update(q)
            errors = np.linalg.norm(cfg.data.xpos[self._ee_ids] - positions, axis=1)
            if not np.isfinite(errors).all():
                raise RetargetError("GMR returned a nonfinite task residual")
        except Exception as exc:
            cfg.update(self._last_q)
            if isinstance(exc, RetargetError):
                raise
            raise RetargetError("GMR could not solve the frame") from exc
        return q, tuple(map(float, errors))

    def calibrate(self, points) -> list[float]:
        """Calibrate with both arms hanging. Return fourteen exact zeros."""
        np = self._np
        u = self._directions(points)
        if (u[:, 0, 2] > -0.65).any() or (u[:, 1, 2] > -0.50).any():
            raise ValueError("Calibration needs both upper arms and forearms hanging down")
        alignment = np.stack([self._rotation.align_vectors(b, a)[0].as_matrix()
                              for a, b in zip(u.reshape(4, 3), self._r_dir.reshape(4, 3))]
                             ).reshape(2, 2, 3, 3)
        q, errors = self._solve(u, alignment, self._q_ref)
        if max(errors) > 1e-7 or np.max(np.abs(q - self._q_ref)) > 1e-6:
            self._gmr.configuration.update(self._last_q)
            raise RetargetError("Calibrated rest did not recover the configured robot reference")
        self._alignment = alignment
        self._last_q = self._q_ref.copy()
        self._gmr.configuration.update(self._last_q)
        self._last_errors = errors
        return [0.0] * len(AIMDK_JOINTS)

    def retarget(self, points, *, calibrate=False) -> list[float]:
        """Warm-start ICRA GMR on a valid frame and return neutral-relative radians.

        Invalid input raises ValueError, unavailable calibration or a failed
        solve raises RetargetError. Neither advances the last accepted pose.
        """
        if calibrate:
            return self.calibrate(points)
        if self._alignment is None:
            raise RetargetError("Call calibrate(points) with the human at rest first")
        u = self._directions(points)
        q, self._last_errors = self._solve(u, self._alignment, self._last_q)
        self._last_q = q
        delta = [0.0] * len(AIMDK_JOINTS)
        for i, value in zip(ACTIVE_INDICES, (q - self._q_ref)[self._qidx]):
            delta[i] = float(value)
        return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--setup", action="store_true", help="fetch/check the pinned headless cache")
    args = parser.parse_args()
    if not args.setup:
        parser.error("choose --setup, or import GMRLive from your camera process")
    cache = prepare_cache(args.cache_dir)
    print(f"Ready: {cache}")
    print(f"GMR {GMR_COMMIT}; {SOLVER_MODEL} source {MODEL_COMMIT}")


if __name__ == "__main__":
    main()
