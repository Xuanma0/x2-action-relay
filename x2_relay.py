#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X2 动作接龙 · 单文件上机版

适用两侧无有源末端的 X2 Ultra / Ultra -N。
在已加载 AimDK 的 PC2 环境运行。probe 只读，只有 --live 才发动作。
上机前由操作者确认机器人站稳并进入 URS。程序不会自动切运动模式。
默认模型 ultra-fist。铭牌写 X2 Ultra -N 时加 --model ultra-n。
"""
from __future__ import annotations
import json

# Official arm limit values selected from AgiBot X2 URDF v1.3.0 / v1.4.0.
# https://github.com/AgibotTech/agibot_x2_urdf/tree/575cc6b988f976c23550e0db85aa1e5475d3652d


_EMBEDDED_LIMITS = {'ultra-fist': {'left_shoulder_pitch_joint': (-3.08, 2.04),
                'left_shoulder_roll_joint': (-0.061, 3.0456),
                'left_shoulder_yaw_joint': (-2.556, 2.556),
                'left_elbow_joint': (-2.3556, 0.0),
                'left_wrist_yaw_joint': (-2.556, 2.556),
                'left_wrist_pitch_joint': None,
                'left_wrist_roll_joint': None,
                'right_shoulder_pitch_joint': (-3.08, 2.04),
                'right_shoulder_roll_joint': (-3.0456, 0.061),
                'right_shoulder_yaw_joint': (-2.556, 2.556),
                'right_elbow_joint': (-2.3556, 0.0),
                'right_wrist_yaw_joint': (-2.556, 2.556),
                'right_wrist_pitch_joint': None,
                'right_wrist_roll_joint': None},
 'ultra-n': {'left_shoulder_pitch_joint': (-3.080506, 2.033309),
             'left_shoulder_roll_joint': (-0.061087, 3.0456),
             'left_shoulder_yaw_joint': (-2.556907, 2.556907),
             'left_elbow_joint': (-2.356194, 0.0),
             'left_wrist_yaw_joint': (-2.556907, 2.556907),
             'left_wrist_pitch_joint': (-0.523599, 0.523599),
             'left_wrist_roll_joint': (-1.50971, 0.724312),
             'right_shoulder_pitch_joint': (-3.080506, 2.033309),
             'right_shoulder_roll_joint': (-3.0456, 0.061087),
             'right_shoulder_yaw_joint': (-2.556907, 2.556907),
             'right_elbow_joint': (-2.356194, 0.0),
             'right_wrist_yaw_joint': (-2.556907, 2.556907),
             'right_wrist_pitch_joint': (-0.523599, 0.523599),
             'right_wrist_roll_joint': (-0.724312, 1.50971)}}

import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
FORMAT = "x2-relay-motion-v1"
FPS = 50
AXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_yaw", "wrist_pitch", "wrist_roll")
JOINTS = tuple(f"{side}_{axis}_joint" for side in ("left", "right") for axis in AXES)
# Kept fixed at measured start pose. Intentionally limited to small shoulder/elbow gestures.
ACTIVE = (0, 1, 3, 7, 8, 10)
MIRROR_SIGN = (1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0)
ZERO = (0.0,) * 14
REFERENCE = (0.0, 0.12, 0.0, -0.27, 0.0, 0.0, 0.0,
             0.0, -0.12, 0.0, -0.27, 0.0, 0.0, 0.0)
MAX_OFFSET = 0.65
MAX_SPEED = 1.05
MAX_ACCEL = 5.0
MODELS = {"ultra-fist": "x2_fist_v130.urdf", "ultra-n": "x2_ultra_n_v140.urdf"}
MENU = {"original": "原样", "mirror": "镜像", "smoke": "小幅试跑"}


class RelayError(ValueError):
    pass


@dataclass(frozen=True)
class Clip:
    id: str
    title: str
    fps: float
    reference: tuple[float, ...]
    offsets: tuple[tuple[float, ...], ...]
    provenance: dict

    @property
    def duration(self) -> float:
        return (len(self.offsets) - 1) / self.fps

    def to_json(self) -> dict:
        return {
            "format": FORMAT, "id": self.id, "title": self.title, "fps": self.fps,
            "joint_names": list(JOINTS), "reference_rad": list(self.reference),
            "offsets_rad": [list(r) for r in self.offsets],
            "provenance": self.provenance,
        }


def number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RelayError("Expected a finite numeric value.")
    value = float(value)
    if not math.isfinite(value):
        raise RelayError("Non-finite numeric value.")
    return value


def vector(data: object, length: int = 14) -> tuple[float, ...]:
    if not isinstance(data, (list, tuple)) or len(data) != length:
        raise RelayError(f"Expected {length} numeric values.")
    return tuple(number(x) for x in data)


def ordered_rows(names: object, rows: object, needed=JOINTS) -> tuple[tuple[float, ...], ...]:
    if not isinstance(names, list) or any(type(n) is not str for n in names):
        raise RelayError("joint_names must be an array of strings.")
    if len(names) != len(set(names)):
        raise RelayError("Duplicate joint name.")
    missing = set(needed) - set(names)
    if missing:
        raise RelayError(f"Missing joint names: {', '.join(sorted(missing))}.")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 3601:
        raise RelayError("Expected 2 to 3601 frames.")
    indices = [names.index(name) for name in needed]
    out = []
    for row in rows:
        vals = vector(row, len(names))
        out.append(tuple(vals[index] for index in indices))
    return tuple(out)


def motion_stats(clip: Clip) -> dict:
    offset = max(abs(x) for row in clip.offsets for x in row)
    speed = max(abs(b - a) for av, bv in zip(clip.offsets, clip.offsets[1:])
                for a, b in zip(av, bv)) * clip.fps
    accel = (max((abs(c - 2 * b + a)
                  for av, bv, cv in zip(clip.offsets, clip.offsets[1:], clip.offsets[2:])
                  for a, b, c in zip(av, bv, cv)), default=0.0) * clip.fps ** 2)
    return {"frames": len(clip.offsets), "duration_s": round(clip.duration, 3),
            "peak_offset_rad": round(offset, 6), "peak_speed_rad_s": round(speed, 6),
            "peak_accel_rad_s2": round(accel, 6)}


def validate_clip(clip: Clip) -> None:
    if clip.fps != FPS or not 1 <= clip.duration <= 20:
        raise RelayError(f"Clip must be {FPS} Hz and between 1 and 20 seconds.")
    if any(abs(x) > 1e-6 for row in (clip.offsets[0], clip.offsets[-1]) for x in row):
        raise RelayError("Clip does not begin and end at zero offset.")
    if any(abs(a) > 1e-7 for row in clip.offsets for j, a in enumerate(row) if j not in ACTIVE):
        raise RelayError("Clip changes an inactive joint (yaw or wrist).")
    stats = motion_stats(clip)
    if (stats["peak_offset_rad"] > MAX_OFFSET or stats["peak_speed_rad_s"] > MAX_SPEED
            or stats["peak_accel_rad_s2"] > MAX_ACCEL):
        raise RelayError(f"Clip exceeds this demo's motion bounds: {stats}")


def load_clip(path: Path) -> Clip:
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise RelayError(f"Missing or unexpectedly large JSON motion: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise RelayError("Unsupported motion format.")
    names = obj.get("joint_names")
    if not isinstance(names, list) or len(names) != len(JOINTS):
        raise RelayError("Action Relay clips use exactly 14 named arm columns.")
    rows = ordered_rows(names, obj.get("offsets_rad"))
    vals = vector(obj.get("reference_rad"))
    reference = tuple(vals[names.index(name)] for name in JOINTS)
    provenance = obj.get("provenance")
    if not isinstance(provenance, dict) or not provenance.get("kind") or not provenance.get("summary"):
        raise RelayError("Missing motion provenance.")
    clip = Clip(str(obj["id"]), str(obj["title"]), number(obj["fps"]), reference, rows, provenance)
    validate_clip(clip)
    return clip


def load_builtin(kind: str) -> Clip:
    if kind not in MENU or kind not in _EMBEDDED_MOTIONS:
        raise RelayError(f"Unknown clip {kind!r}.")
    data = _EMBEDDED_MOTIONS[kind]
    if data["format"] != FORMAT or data["id"] != kind:
        raise RelayError("Invalid built-in clip ID or format.")
    names = data["joint_names"]
    rows = ordered_rows(names, data["offsets_rad"])
    vals = vector(data["reference_rad"])
    reference = tuple(vals[names.index(name)] for name in JOINTS)
    clip = Clip(kind, data["title"], number(data["fps"]), reference, rows,
                dict(data["provenance"]))
    validate_clip(clip)
    return clip


def write_clip(clip: Clip, path: Path) -> None:
    validate_clip(clip)
    data = clip.to_json()
    data["offsets_rad"] = [[round(float(x), 9) for x in row] for row in clip.offsets]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"))+"\n", encoding="utf-8")
    load_clip(path)


def mirror(row: tuple[float, ...]) -> tuple[float, ...]:
    # Only pitch, roll, elbow are used. Pitch and elbow have same polarity;
    # roll is opposite across the sagittal plane in the official URDFs.
    return tuple(row[(j + 7) % 14] * MIRROR_SIGN[j % 7] for j in range(14))


def read_limits(model: str) -> dict[str, tuple[float, float] | None]:
    try:
        return _EMBEDDED_LIMITS[model].copy()
    except KeyError:
        raise RelayError(f"Unknown model {model!r}.") from None


def check_anchor(anchor: tuple[float, ...], limits: dict) -> None:
    vector(anchor)
    # This demo is designed for a relaxed stand, not for starting with raised arms.
    # Practical demo envelopes, not manufacturer operating limits.
    near_neutral = ((-.65, .55), (-.07, .55), (-.75, .75), (-1.05, .045),
                    (-math.inf, math.inf), (-math.inf, math.inf), (-math.inf, math.inf),
                    (-.65, .55), (-.55, .07), (-.75, .75), (-1.05, .045),
                    (-math.inf, math.inf), (-math.inf, math.inf), (-math.inf, math.inf))
    for name, a, env in zip(JOINTS, anchor, near_neutral):
        if not env[0] <= a <= env[1]:
            raise RelayError(f"{name} is not near a relaxed start pose: {a:.3f} rad.")
        bound = limits.get(name)
        if bound is not None and not bound[0] - .005 <= a <= bound[1] + .005:
            raise RelayError(f"Initial {name}={a:.3f} is not inside the model limits.")


def target_frames(clip: Clip, anchor: tuple[float, ...], model: str,
                  scale: float) -> tuple[tuple[float, ...], ...]:
    if not .05 <= number(scale) <= 1.0:
        raise RelayError("Scale must be in [0.05, 1.0].")
    limits = read_limits(model)
    check_anchor(anchor, limits)
    out = []
    for i, offsets in enumerate(clip.offsets):
        frame = tuple(a + scale*b for a,b in zip(anchor, offsets))
        for j in ACTIVE:
            lo, hi = limits[JOINTS[j]]
            if not lo - .005 <= frame[j] <= hi + .005:
                raise RelayError(
                    f"Frame {i}: {JOINTS[j]} would exceed the {model} limit "
                    f"({frame[j]:.3f} rad). Reduce scale or re-select the neutral stance."
                )
        out.append(frame)
    return tuple(out)


def repeatable_pair(original: Clip, mirrored: Clip, tol=2e-7) -> None:
    if len(original.offsets) != len(mirrored.offsets) or original.fps != mirrored.fps:
        raise RelayError("Original and mirror timestamps are different.")
    if any(abs(x-y) > tol for a,b in zip(original.offsets, mirrored.offsets)
           for x,y in zip(mirror(a), b)):
        raise RelayError("Mirror is not a left/right exchange at the recorded arm axes.")

import math
import time
from dataclasses import dataclass
from typing import Protocol


URS = "UPPERBODY_REMOTE_SPLIT"
MAX_ARM_AGE = .20
MAX_MODE_AGE = .65
MAX_TRACK_ERROR = .24
MAX_START_SPEED = .12
MIN_RATE = .5
MAX_RATE = 1.0


@dataclass(frozen=True)
class State:
    positions: tuple[float, ...] | None
    velocities: tuple[float, ...] | None
    arm_seen_s: float
    mode_seen_s: float
    mode: str
    running: bool
    available_names: tuple[str, ...]
    arm_issue: str = ""
    controller_issue: str = ""
    hand_status: tuple[int, int] = (-1, -1)


class IO(Protocol):
    def state(self) -> State: ...
    def spin(self, timeout_s: float) -> None: ...
    def publish(self, target_q: tuple[float, ...]) -> None: ...


def require_state(s: State, now: float, *, still: bool = False) -> tuple[float, ...]:
    if s.controller_issue:
        raise RelayError(s.controller_issue)
    if s.mode_seen_s <= 0 or now - s.mode_seen_s > MAX_MODE_AGE:
        raise RelayError("No recent AimDK motion mode feedback. Run probe in the same SDK environment.")
    if s.mode != URS or not s.running:
        raise RelayError(f"Select a running {URS} with the official controls first (got {s.mode!r}).")
    if s.arm_issue:
        raise RelayError(s.arm_issue)
    if s.positions is None or s.arm_seen_s <= 0 or now - s.arm_seen_s > MAX_ARM_AGE:
        raise RelayError("No recent complete arm feedback. Run probe; no motion sent/continued.")
    if still and (s.velocities is None or max(abs(x) for x in s.velocities) > MAX_START_SPEED):
        raise RelayError("Arms must be at rest before acquiring the neutral pose.")
    return s.positions


def wait_until(io: IO, due: float, clock=time.monotonic) -> None:
    while (remaining := due - clock()) > 0:
        io.spin(min(.012, remaining))


def run_clip(io: IO, clip: Clip, model: str, scale: float, rate: float = 1.0,
             *, clock=time.monotonic) -> dict:
    if not MIN_RATE <= rate <= MAX_RATE:
        raise RelayError(f"Rate must be between {MIN_RATE} and {MAX_RATE}.")
    start = clock()
    anchor = require_state(io.state(), start, still=True)
    # Compute every target, and refuse the entire run if any frame violates bounds.
    frames = target_frames(clip, anchor, model, scale)
    period = 1 / clip.fps
    if rate < 1.0:
        # Preserve AimDK command cadence at slow speeds. Interpolate more samples.
        expanded=[]
        source=frames
        count=int(math.ceil((len(source)-1)/rate))
        for k in range(count+1):
            x=min(len(source)-1,k*rate)
            a=int(x)
            b=min(a+1,len(source)-1)
            expanded.append(tuple(v + (w-v)*(x-a) for v,w in zip(source[a],source[b])))
        frames=tuple(expanded)
    last_publish = clock() - period
    last_target = anchor
    tracking_bad = 0
    hold_n = max(1, round(.34 / period))
    worst = 0.0
    for step in range(len(frames) + hold_n):
        goal = frames[min(step, len(frames)-1)]
        wait_until(io, last_publish + period, clock)
        now = clock()
        if step and now - last_publish > .11:
            raise RelayError("Playback timing stalled. Stopped streaming without forcing a new pose.")
        observed = require_state(io.state(), now, still=(step == 0))
        err = max(abs(a-b) for j,(a,b) in enumerate(zip(observed,last_target)) if j in ACTIVE)
        worst=max(worst,err)
        if step == 0 and err > .05:
            raise RelayError("Measured start pose changed while checking the clip.")
        tracking_bad = tracking_bad+1 if err > MAX_TRACK_ERROR else 0
        if tracking_bad >= max(4, round(.15/period)):
            raise RelayError(f"Arm tracking error {err:.3f} rad. Stopped streaming.")
        io.publish(goal)
        last_publish = clock()
        last_target = goal
    measured = require_state(io.state(), clock())
    return_err = max(abs(measured[j]-anchor[j]) for j in ACTIVE)
    if return_err > .16:
        raise RelayError(f"End pose not verified ({return_err:.3f} rad from start).")
    return {"frames":len(frames), "elapsed_s": round(clock()-start,3),
            "max_tracking_error_rad":round(worst,4), "return_error_rad":round(return_err,4)}

import time
from dataclasses import replace


ARM_TOPIC = "/aima/hal/joint/arm/state"
MODE_TOPIC = "/aima/mc/common/state"
CMD_TOPIC = "/mc/upper_body_command"
NO_DEVICE_MODES = {1, 2, 3, 4}
ACTUATED_HAND_TYPES = {1000, 2000}
NAMED_SLOTS = {name: name for name in JOINTS}
NAMED_SLOTS.update({name.removesuffix("_joint"): name for name in JOINTS})


def enum_value(field, default=-1):
    try:
        return int(getattr(field,"value",field))
    except (TypeError,ValueError):
        return default


def parse_arms(msg, model_limits):
    """Decode names, not array offsets. Pad only URDF fixed wrist slots."""
    raw_names = tuple(str(j.name) for j in msg.joints)
    state = enum_value(getattr(msg,"state",-1))
    if state in NO_DEVICE_MODES:
        return None,None,raw_names,f"Arm group reports an inactive/fault state (state={state})."
    by_name={}
    try:
        for j in msg.joints:
            name=NAMED_SLOTS.get(str(j.name))
            if name is None:
                continue
            if name in by_name:
                raise RelayError("Duplicate arm name in feedback.")
            code=enum_value(getattr(j,"error_code",0),0)
            if code not in (0,-1):
                raise RelayError(f"{name} feedback has nonzero error_code: {code}.")
            by_name[name]=(number(j.position),number(j.velocity))
        missing=[name for name in JOINTS if name not in by_name and model_limits[name] is not None]
        if missing:
            raise RelayError("No feedback for articulated joints: "+", ".join(missing))
        positions=tuple(by_name.get(name,(0.,0.))[0] for name in JOINTS)
        velocities=tuple(by_name.get(name,(0.,0.))[1] for name in JOINTS)
        return positions,velocities,raw_names,""
    except (RelayError, AttributeError) as e:
        return None,None,raw_names,str(e)


def parse_mode(msg):
    info=msg.action_info
    action=str(info.action_desc).strip().upper()
    status=enum_value(info.status)
    pose=enum_value(getattr(msg,"body_status",None))
    fsm=enum_value(getattr(getattr(msg,"fsm_state",None),"current_state",None))
    player=enum_value(getattr(getattr(msg,"motion_status",None),"player_state",None))
    reasons=[]
    if action == URS:
        if pose != 1:
            reasons.append(f"MC body status is not standing (got {pose}).")
        if fsm in (1,4):
            reasons.append(f"MC FSM is starting/in a protective state (got {fsm}).")
        if player in (1,2,3,4):
            reasons.append(f"Another upper-limb preset motion is active or faulted (player={player}).")
    return action, status==100, " ".join(reasons)


def hand_types(msg):
    runtime=getattr(msg,"runtime_model",None)
    return tuple(enum_value(getattr(runtime,f"{side}_hand_status",None))
                 for side in ("left","right"))


def passive_hand_guard(codes):
    if any(code in ACTUATED_HAND_TYPES for code in codes):
        raise RelayError(f"Firmware reports a powered end effector {codes}; this passive-end demo will not send.")
    if any(code < 0 for code in codes):
        raise RelayError(f"No valid hand-type status {codes}; check installed AimDK type with probe.")


def command_message(message_type, q, sequence):
    msg=message_type()
    msg.source="x2_action_relay"
    msg.header.frame_id="mc_upper_body"
    msg.header.sequence=sequence
    # Default zero stamp means use receiver time per the AimDK upper-body guide.
    msg.head_pos=[0.0,0.0]  # ignored in URS, requires two wired slots
    msg.arm_pos=list(vector(q))
    # Documented mode=1 and two slots, as used in the x2ik arm path. 0/[]
    # can drop arm targets on some releases. Two zeros would CLOSE a fitted
    # claw, hence the explicitly passive-ends-only program and model check.
    msg.hand_sub_mode=1
    msg.hand_pos=[0.0,0.0]
    return msg


class AimDK:
    def __init__(self, model, commands=False, command_qos="reliable"):
        if command_qos not in ("reliable","best-effort"):
            raise RelayError("Unknown command QoS.")
        self.command_qos=command_qos
        self._seq=0
        self.model_limits=read_limits(model)
        self.commands=commands
        self.node=None
        self.publisher=None
        self.rclpy=None
        self._cmd_type=None
        self._state=State(None,None,0.,0.,"",False,())
        self._arm_n=0
        self._mode_n=0
        self._last_other_check=0.
        self._other=0

    def __enter__(self):
        try:
            import rclpy
            from rclpy.qos import (QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy)
            from aimdk_msgs.msg import JointStateArray, McCommonState
            if self.commands:
                from aimdk_msgs.msg import UpperBodyCommandArray
                self._cmd_type=UpperBodyCommandArray
        except ImportError as e:
            raise RelayError("请在机器人 PC2 或官方 AimDK 的 ROS 2 Humble 环境运行，"
                             f"并 source 本机 SDK 的 install/setup.bash ({e}).") from None
        self.rclpy=rclpy
        q=QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        rclpy.init(args=[])
        try:
            self.node=rclpy.create_node("x2_action_relay", enable_rosout=False)
            # A volatile subscription receives fresh publications from transient-local
            # publishers but does not recover a retained last sample at connection.
            self.node.create_subscription(JointStateArray,ARM_TOPIC,self._on_arms,q)
            self.node.create_subscription(McCommonState,MODE_TOPIC,self._on_mode,q)
            if self.commands:
                rel=(ReliabilityPolicy.RELIABLE if self.command_qos=="reliable"
                     else ReliabilityPolicy.BEST_EFFORT)
                cmd_qos=QoSProfile(history=HistoryPolicy.KEEP_LAST,depth=1,
                                   reliability=rel,durability=DurabilityPolicy.VOLATILE)
                self.publisher=self.node.create_publisher(self._cmd_type,CMD_TOPIC,cmd_qos)
        except BaseException:
            if self.node is not None:
                self.node.destroy_node()
            rclpy.try_shutdown()
            raise
        return self

    def __exit__(self, *_):
        if self.node is not None:
            self.node.destroy_node()
        if self.rclpy is not None:
            self.rclpy.try_shutdown()

    def _on_arms(self,msg):
        pos, vel, names, issue=parse_arms(msg,self.model_limits)
        self._state=replace(self._state,positions=pos,velocities=vel,available_names=names,
                            arm_seen_s=time.monotonic(),arm_issue=issue)
        self._arm_n += 1

    def _on_mode(self,msg):
        try:
            mode,running,issue=parse_mode(msg)
        except AttributeError as e:
            mode,running,issue="",False,"Unsupported McCommonState field layout: "+str(e)
        codes=hand_types(msg)
        if self.commands:
            try:
                passive_hand_guard(codes)
            except RelayError as e:
                issue=" ".join((issue,str(e))).strip()
        self._state=replace(self._state,mode=mode,mode_seen_s=time.monotonic(),running=running,
                            controller_issue=issue,hand_status=codes)
        self._mode_n += 1

    def state(self):
        return self._state

    def spin(self,timeout_s):
        try:
            self.rclpy.spin_once(self.node,timeout_sec=timeout_s)
        except Exception as e:
            raise RelayError("AimDK connection failed: "+str(e)) from e

    def gather(self,seconds):
        cutoff=time.monotonic()+seconds
        while time.monotonic()<cutoff:
            self.spin(.035)
            if (self._arm_n>=5 and self._mode_n>=2
                    and (not self.commands or self.has_command_reader())):
                break

    def topic_types(self):
        names={ARM_TOPIC,MODE_TOPIC,CMD_TOPIC}
        return {name:types for name,types in self.node.get_topic_names_and_types() if name in names}

    def other_command_publishers(self):
        return max(0,self.node.count_publishers(CMD_TOPIC) - (1 if self.publisher else 0))

    def has_command_reader(self):
        return bool(self.publisher and self.publisher.get_subscription_count())

    def publish(self,target_q):
        if not self.commands or self.publisher is None:
            raise RelayError("Read-only probe cannot send commands.")
        now=time.monotonic()
        if now-self._last_other_check>.25:
            self._other=self.other_command_publishers()
            self._last_other_check=now
            if not self.has_command_reader():
                raise RelayError("AimDK upper-body subscriber lost.")
        if self._other:
            raise RelayError("A second upper-body command publisher appeared.")
        passive_hand_guard(self._state.hand_status)
        self._seq=(self._seq+1) % (2**32)
        self.publisher.publish(command_message(self._cmd_type,target_q,self._seq))

# The input and exact provenance are embedded with the generated joint samples.

_EMBEDDED_MOTIONS = json.loads(r'''{
"original":{"format":"x2-relay-motion-v1","id":"original","title":"原样 · 左臂领动","fps":50,"joint_names":["left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_yaw_joint","left_wrist_pitch_joint","left_wrist_roll_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_yaw_joint","right_wrist_pitch_joint","right_wrist_roll_joint"],"reference_rad":[0.0,0.12,0.0,-0.27,0.0,0.0,0.0,0.0,-0.12,0.0,-0.27,0.0,0.0,0.0],"provenance":{"kind":"retarget-derived","summary":"由注明来源的动作重定向结果生成。取肩肘相对位移，限制动作幅度并补上起止过渡。仅为定制双臂演示，不是原论文的全身部署。","source_fps":30.0,"source_frames":151,"gain":1.0,"source":{"input":"procedural synthetic skeleton, not motion capture or SMPL-X data","method":"TaiE64 NativeGMR with patched upstream GeneralMotionRetargeting._run_ik_stages and Mink/daqp","gmr_commit":"bb1bbe40774794fceb2a7c579a3464a28e68c844","overlay_commit":"bb582d97b43cd0df08953d3347fc4472dad8fa9e","vendor_commit":"575cc6b988f976c23550e0db85aa1e5475d3652d","verification":"verification.json","mirror":false}},"offsets_rad":[
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-6.7e-08,3e-08,0.0,-1.15e-07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-2.76e-07,1.26e-07,0.0,-4.76e-07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-4.98e-07,2.27e-07,0.0,-8.58e-07,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-4.388e-06,1.997e-06,0.0,-7.561e-06,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-1.0339e-05,4.705e-06,0.0,-1.7816e-05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-1.653e-05,7.522e-06,0.0,-2.8484e-05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-4.3928e-05,1.9992e-05,0.0,-7.5709e-05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-7.2157e-05,3.2841e-05,0.0,-0.000124367,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000116267,5.2924e-05,0.0,-0.000200421,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000191997,8.7412e-05,0.0,-0.000331026,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000268833,0.000122405,0.0,-0.000463538,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000398868,0.00018167,0.0,-0.000687961,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000556163,0.000253373,0.0,-0.000959479,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000713961,0.000325305,0.0,-0.001231866,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000989156,0.000450929,0.0,-0.001707537,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.001264259,0.000576512,0.0,-0.00218305,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.001592096,0.000726301,0.0,-0.002750088,0.0,0.0,0.0,3e-09,-3e-09,0.0,-1.4e-08,0.0,0.0,0.0],
[-0.002025929,0.000924743,0.0,-0.003501089,0.0,0.0,0.0,1.1e-08,-1.2e-08,0.0,-5.7e-08,0.0,0.0,0.0],
[-0.002459651,0.001123135,0.0,-0.004251901,0.0,0.0,0.0,1.9e-08,-2.1e-08,0.0,-1e-07,0.0,0.0,0.0],
[-0.003029488,0.001384249,0.0,-0.005239889,0.0,0.0,0.0,2.7e-08,-3e-08,0.0,-1.43e-07,0.0,0.0,0.0],
[-0.003667382,0.001676724,0.0,-0.006346466,0.0,0.0,0.0,3.5e-08,-3.9e-08,0.0,-1.87e-07,0.0,0.0,0.0],
[-0.004305276,0.001969199,0.0,-0.007453043,0.0,0.0,0.0,4.3e-08,-4.9e-08,0.0,-2.3e-07,0.0,0.0,0.0],
[-0.005187538,0.002374897,0.0,-0.008987581,0.0,0.0,0.0,5.1e-08,-5.8e-08,0.0,-2.73e-07,0.0,0.0,0.0],
[-0.0060698,0.002780596,0.0,-0.01052212,0.0,0.0,0.0,5.9e-08,-6.7e-08,0.0,-3.17e-07,0.0,0.0,0.0],
[-0.00704359,0.003229013,0.0,-0.012218038,0.0,0.0,0.0,6.7e-08,-7.6e-08,0.0,-3.6e-07,0.0,0.0,0.0],
[-0.008200438,0.003762869,0.0,-0.014236714,0.0,0.0,0.0,7.5e-08,-8.5e-08,0.0,-4.04e-07,0.0,0.0,0.0],
[-0.009357286,0.004296725,0.0,-0.016255391,0.0,0.0,0.0,8.3e-08,-9.4e-08,0.0,-4.48e-07,0.0,0.0,0.0],
[-0.010710916,0.004923284,0.0,-0.018624027,0.0,0.0,0.0,9.1e-08,-1.04e-07,0.0,-4.93e-07,0.0,0.0,0.0],
[-0.012162937,0.005596194,0.0,-0.021167644,0.0,0.0,0.0,1e-07,-1.13e-07,0.0,-5.38e-07,0.0,0.0,0.0],
[-0.013614959,0.006269104,0.0,-0.02371126,0.0,0.0,0.0,1.09e-07,-1.23e-07,0.0,-5.83e-07,0.0,0.0,0.0],
[-0.015373763,0.007088194,0.0,-0.026806258,0.0,0.0,0.0,1.18e-07,-1.33e-07,0.0,-6.29e-07,0.0,0.0,0.0],
[-0.017132568,0.007907284,0.0,-0.029901255,0.0,0.0,0.0,1.27e-07,-1.42e-07,0.0,-6.75e-07,0.0,0.0,0.0],
[-0.018994745,0.0087763,0.0,-0.033184381,0.0,0.0,0.0,1.36e-07,-1.52e-07,0.0,-7.22e-07,0.0,0.0,0.0],
[-0.021063669,0.009745166,0.0,-0.036843763,0.0,0.0,0.0,1.46e-07,-1.62e-07,0.0,-7.69e-07,0.0,0.0,0.0],
[-0.023132592,0.010714033,0.0,-0.040503145,0.0,0.0,0.0,1.55e-07,-1.72e-07,0.0,-8.17e-07,0.0,0.0,0.0],
[-0.025405476,0.011782932,0.0,-0.04453902,0.0,0.0,0.0,1.6e-07,-1.77e-07,0.0,-8.37e-07,0.0,0.0,0.0],
[-0.027780342,0.012901848,0.0,-0.048763142,0.0,0.0,0.0,1.62e-07,-1.79e-07,0.0,-8.44e-07,0.0,0.0,0.0],
[-0.030155207,0.014020763,0.0,-0.052987264,0.0,0.0,0.0,1.64e-07,-1.81e-07,0.0,-8.5e-07,0.0,0.0,0.0],
[-0.03282503,0.015286904,0.0,-0.057764861,0.0,0.0,0.0,1.68e-07,-1.85e-07,0.0,-8.58e-07,0.0,0.0,0.0],
[-0.035494854,0.016553046,0.0,-0.062542457,0.0,0.0,0.0,1.71e-07,-1.88e-07,0.0,-8.66e-07,0.0,0.0,0.0],
[-0.038257364,0.017866357,0.0,-0.06749708,0.0,0.0,0.0,1.74e-07,-1.91e-07,0.0,-8.75e-07,0.0,0.0,0.0],
[-0.04120525,0.019274009,0.0,-0.072805757,0.0,0.0,0.0,1.79e-07,-1.95e-07,0.0,-8.86e-07,0.0,0.0,0.0],
[-0.044153136,0.02068166,0.0,-0.078114434,0.0,0.0,0.0,1.84e-07,-1.99e-07,0.0,-8.98e-07,0.0,0.0,0.0],
[-0.04727171,0.022178051,0.0,-0.083755389,0.0,0.0,0.0,1.9e-07,-2.03e-07,0.0,-9.11e-07,0.0,0.0,0.0],
[-0.050475628,0.023718813,0.0,-0.089562482,0.0,0.0,0.0,1.96e-07,-2.08e-07,0.0,-9.25e-07,0.0,0.0,0.0],
[-0.053679546,0.025259574,0.0,-0.095369576,0.0,0.0,0.0,2.03e-07,-2.13e-07,0.0,-9.39e-07,0.0,0.0,0.0],
[-0.057113123,0.026922589,0.0,-0.101632966,0.0,0.0,0.0,2.1e-07,-2.19e-07,0.0,-9.55e-07,0.0,0.0,0.0],
[-0.060546701,0.028585604,0.0,-0.107896355,0.0,0.0,0.0,2.18e-07,-2.25e-07,0.0,-9.72e-07,0.0,0.0,0.0],
[-0.064046849,0.030285014,0.0,-0.114294948,0.0,0.0,0.0,2.26e-07,-2.31e-07,0.0,-9.9e-07,0.0,0.0,0.0],
[-0.067680136,0.032057217,0.0,-0.120963945,0.0,0.0,0.0,2.35e-07,-2.38e-07,0.0,-1.01e-06,0.0,0.0,0.0],
[-0.071313424,0.03382942,0.0,-0.127632942,0.0,0.0,0.0,2.44e-07,-2.45e-07,0.0,-1.03e-06,0.0,0.0,0.0],
[-0.075057975,0.035664413,0.0,-0.134533504,0.0,0.0,0.0,2.54e-07,-2.53e-07,0.0,-1.053e-06,0.0,0.0,0.0],
[-0.078858158,0.037530801,0.0,-0.141549848,0.0,0.0,0.0,2.65e-07,-2.61e-07,0.0,-1.076e-06,0.0,0.0,0.0],
[-0.082658341,0.039397189,0.0,-0.148566191,0.0,0.0,0.0,2.76e-07,-2.69e-07,0.0,-1.1e-06,0.0,0.0,0.0],
[-0.086590325,0.041341071,0.0,-0.155865322,0.0,0.0,0.0,2.88e-07,-2.78e-07,0.0,-1.128e-06,0.0,0.0,0.0],
[-0.090522308,0.043284954,0.0,-0.163164452,0.0,0.0,0.0,3e-07,-2.87e-07,0.0,-1.156e-06,0.0,0.0,0.0],
[-0.094486034,0.04524868,0.0,-0.170534492,0.0,0.0,0.0,3.13e-07,-2.96e-07,0.0,-1.185e-06,0.0,0.0,0.0],
[-0.098513246,0.047252094,0.0,-0.178046353,0.0,0.0,0.0,3.27e-07,-3.06e-07,0.0,-1.216e-06,0.0,0.0,0.0],
[-0.102540459,0.049255508,0.0,-0.185558214,0.0,0.0,0.0,3.41e-07,-3.15e-07,0.0,-1.248e-06,0.0,0.0,0.0],
[-0.106606043,0.051285935,0.0,-0.193162654,0.0,0.0,0.0,3.56e-07,-3.26e-07,0.0,-1.281e-06,0.0,0.0,0.0],
[-0.110690814,0.053329868,0.0,-0.200813383,0.0,0.0,0.0,3.71e-07,-3.37e-07,0.0,-1.316e-06,0.0,0.0,0.0],
[-0.114775584,0.055373801,0.0,-0.208464113,0.0,0.0,0.0,3.86e-07,-3.49e-07,0.0,-1.35e-06,0.0,0.0,0.0],
[-0.118879705,0.057438543,0.0,-0.216177332,0.0,0.0,0.0,4.02e-07,-3.61e-07,0.0,-1.388e-06,0.0,0.0,0.0],
[-0.122983825,0.059503284,0.0,-0.223890551,0.0,0.0,0.0,4.18e-07,-3.73e-07,0.0,-1.425e-06,0.0,0.0,0.0],
[-0.12708164,0.061568266,0.0,-0.231598778,0.0,0.0,0.0,4.34e-07,-3.86e-07,0.0,-1.463e-06,0.0,0.0,0.0],
[-0.131166844,0.063633728,0.0,-0.239297021,0.0,0.0,0.0,4.52e-07,-3.98e-07,0.0,-1.504e-06,0.0,0.0,0.0],
[-0.135252048,0.06569919,0.0,-0.246995265,0.0,0.0,0.0,4.7e-07,-4.1e-07,0.0,-1.544e-06,0.0,0.0,0.0],
[-0.139299401,0.067751699,0.0,-0.254632112,0.0,0.0,0.0,4.88e-07,-4.23e-07,0.0,-1.585e-06,0.0,0.0,0.0],
[-0.143327828,0.069797732,0.0,-0.262238261,0.0,0.0,0.0,5.06e-07,-4.37e-07,0.0,-1.627e-06,0.0,0.0,0.0],
[-0.147356256,0.071843764,0.0,-0.26984441,0.0,0.0,0.0,5.24e-07,-4.5e-07,0.0,-1.669e-06,0.0,0.0,0.0],
[-0.151290921,0.073850467,0.0,-0.277283098,0.0,0.0,0.0,5.43e-07,-4.64e-07,0.0,-1.712e-06,0.0,0.0,0.0],
[-0.155225586,0.07585717,0.0,-0.284721785,0.0,0.0,0.0,5.62e-07,-4.78e-07,0.0,-1.755e-06,0.0,0.0,0.0],
[-0.159117118,0.077844315,0.0,-0.29208056,0.0,0.0,0.0,5.81e-07,-4.92e-07,0.0,-1.799e-06,0.0,0.0,0.0],
[-0.162922386,0.079792346,0.0,-0.299279511,0.0,0.0,0.0,6e-07,-5.05e-07,0.0,-1.842e-06,0.0,0.0,0.0],
[-0.166727654,0.081740376,0.0,-0.306478461,0.0,0.0,0.0,6.19e-07,-5.18e-07,0.0,-1.886e-06,0.0,0.0,0.0],
[-0.170424136,0.083636974,0.0,-0.31347231,0.0,0.0,0.0,6.39e-07,-5.32e-07,0.0,-1.929e-06,0.0,0.0,0.0],
[-0.174066225,0.085507854,0.0,-0.320363607,0.0,0.0,0.0,6.58e-07,-5.46e-07,0.0,-1.972e-06,0.0,0.0,0.0],
[-0.177708314,0.087378734,0.0,-0.327254904,0.0,0.0,0.0,6.77e-07,-5.6e-07,0.0,-2.016e-06,0.0,0.0,0.0],
[-0.181155942,0.089155233,0.0,-0.333775917,0.0,0.0,0.0,6.96e-07,-5.73e-07,0.0,-2.059e-06,0.0,0.0,0.0],
[-0.184603569,0.090931732,0.0,-0.34029693,0.0,0.0,0.0,7.15e-07,-5.87e-07,0.0,-2.101e-06,0.0,0.0,0.0],
[-0.187976845,0.092671478,0.0,-0.346676019,0.0,0.0,0.0,7.33e-07,-6e-07,0.0,-2.144e-06,0.0,0.0,0.0],
[-0.191201419,0.094337717,0.0,-0.352771264,0.0,0.0,0.0,7.51e-07,-6.13e-07,0.0,-2.185e-06,0.0,0.0,0.0],
[-0.194425992,0.096003957,0.0,-0.358866508,0.0,0.0,0.0,7.7e-07,-6.26e-07,0.0,-2.226e-06,0.0,0.0,0.0],
[-0.197485216,0.09758736,0.0,-0.364645877,0.0,0.0,0.0,7.87e-07,-6.38e-07,0.0,-2.266e-06,0.0,0.0,0.0],
[-0.200461765,0.099129346,0.0,-0.37026731,0.0,0.0,0.0,8.04e-07,-6.51e-07,0.0,-2.305e-06,0.0,0.0,0.0],
[-0.203438314,0.100671331,0.0,-0.375888743,0.0,0.0,0.0,8.21e-07,-6.63e-07,0.0,-2.344e-06,0.0,0.0,0.0],
[-0.206145971,0.102077222,0.0,-0.380996985,0.0,0.0,0.0,8.38e-07,-6.75e-07,0.0,-2.381e-06,0.0,0.0,0.0],
[-0.208853627,0.103483114,0.0,-0.386105227,0.0,0.0,0.0,8.54e-07,-6.86e-07,0.0,-2.417e-06,0.0,0.0,0.0],
[-0.211466268,0.104840525,0.0,-0.391032483,0.0,0.0,0.0,7.79e-07,-7.56e-07,0.0,-2.601e-06,0.0,0.0,0.0],
[-0.213888879,0.106100976,0.0,-0.395597766,0.0,0.0,0.0,5.24e-07,-9.39e-07,0.0,-3.079e-06,0.0,0.0,0.0],
[-0.216311489,0.107361427,0.0,-0.400163049,0.0,0.0,0.0,2.68e-07,-1.123e-06,0.0,-3.556e-06,0.0,0.0,0.0],
[-0.218536856,0.108520584,0.0,-0.404353547,0.0,0.0,0.0,-4.421e-06,-4.151e-06,0.0,-1.1319e-05,0.0,0.0,0.0],
[-0.220663603,0.109629094,0.0,-0.408356653,0.0,0.0,0.0,-1.1327e-05,-8.601e-06,0.0,-2.2724e-05,0.0,0.0,0.0],
[-0.222790349,0.110737604,0.0,-0.412359759,0.0,0.0,0.0,-1.8233e-05,-1.3051e-05,0.0,-3.4129e-05,0.0,0.0,0.0],
[-0.224616369,0.111690866,0.0,-0.415792954,0.0,0.0,0.0,-4.8525e-05,-3.2512e-05,0.0,-8.399e-05,0.0,0.0,0.0],
[-0.226442389,0.112644127,0.0,-0.41922615,0.0,0.0,0.0,-7.8818e-05,-5.1973e-05,0.0,-0.000133852,0.0,0.0,0.0],
[-0.2281687,0.113545692,0.0,-0.422471033,0.0,0.0,0.0,-0.000125187,-8.1764e-05,0.0,-0.000210183,0.0,0.0,0.0],
[-0.229695593,0.114343865,0.0,-0.425339289,0.0,0.0,0.0,-0.000203711,-0.000132213,0.0,-0.000339454,0.0,0.0,0.0],
[-0.231222486,0.115142038,0.0,-0.428207546,0.0,0.0,0.0,-0.000282234,-0.000182662,0.0,-0.000468725,0.0,0.0,0.0],
[-0.232555987,0.115839607,0.0,-0.430711112,0.0,0.0,0.0,-0.00041331,-0.00026693,0.0,-0.000684696,0.0,0.0,0.0],
[-0.233792792,0.116486873,0.0,-0.433032332,0.0,0.0,0.0,-0.000570661,-0.000368108,0.0,-0.000944017,0.0,0.0,0.0],
[-0.235029597,0.11713414,0.0,-0.435353553,0.0,0.0,0.0,-0.000728013,-0.000469286,0.0,-0.001203337,0.0,0.0,0.0],
[-0.235993057,0.117638829,0.0,-0.43716034,0.0,0.0,0.0,-0.000998366,-0.000643356,0.0,-0.001649653,0.0,0.0,0.0],
[-0.236956517,0.118143518,0.0,-0.438967128,0.0,0.0,0.0,-0.001268719,-0.000817427,0.0,-0.002095968,0.0,0.0,0.0],
[-0.237837252,0.118604968,0.0,-0.440618481,0.0,0.0,0.0,-0.001588661,-0.001023588,0.0,-0.00262468,0.0,0.0,0.0],
[-0.238552535,0.11897994,0.0,-0.441958964,0.0,0.0,0.0,-0.002007782,-0.00129393,0.0,-0.003318186,0.0,0.0,0.0],
[-0.239267818,0.119354912,0.0,-0.443299447,0.0,0.0,0.0,-0.002426903,-0.001564272,0.0,-0.004011693,0.0,0.0,0.0],
[-0.239840448,0.119655209,0.0,-0.444372232,0.0,0.0,0.0,-0.002968743,-0.001914349,0.0,-0.004910164,0.0,0.0,0.0],
[-0.240341752,0.119918168,0.0,-0.445311169,0.0,0.0,0.0,-0.003571942,-0.002304295,0.0,-0.005911119,0.0,0.0,0.0],
[-0.240843056,0.120181127,0.0,-0.446250106,0.0,0.0,0.0,-0.004175141,-0.00269424,0.0,-0.006912073,0.0,0.0,0.0],
[-0.241172204,0.120353868,0.0,-0.446866275,0.0,0.0,0.0,-0.004989873,-0.003222357,0.0,-0.00826874,0.0,0.0,0.0],
[-0.241501352,0.120526608,0.0,-0.447482445,0.0,0.0,0.0,-0.005804605,-0.003750475,0.0,-0.009625408,0.0,0.0,0.0],
[-0.241786937,0.1206765,0.0,-0.448016991,0.0,0.0,0.0,-0.00669452,-0.004328056,0.0,-0.011109674,0.0,0.0,0.0],
[-0.241985395,0.120780696,0.0,-0.448388291,0.0,0.0,0.0,-0.0077348,-0.005004564,0.0,-0.012849138,0.0,0.0,0.0],
[-0.242183853,0.120884891,0.0,-0.448759591,0.0,0.0,0.0,-0.00877508,-0.005681073,0.0,-0.014588602,0.0,0.0,0.0],
[-0.242320544,0.120956671,0.0,-0.449015202,0.0,0.0,0.0,-0.009966873,-0.006458208,0.0,-0.016588333,0.0,0.0,0.0],
[-0.242426352,0.121012243,0.0,-0.449212971,0.0,0.0,0.0,-0.011234423,-0.007285656,0.0,-0.018718198,0.0,0.0,0.0],
[-0.24253216,0.121067816,0.0,-0.449410739,0.0,0.0,0.0,-0.012501973,-0.008113104,0.0,-0.020848063,0.0,0.0,0.0],
[-0.242578645,0.121092244,0.0,-0.44949739,0.0,0.0,0.0,-0.013987705,-0.009087214,0.0,-0.023358537,0.0,0.0,0.0],
[-0.24262513,0.121116673,0.0,-0.449584041,0.0,0.0,0.0,-0.015473437,-0.010061324,0.0,-0.025869012,0.0,0.0,0.0],
[-0.242660919,0.121135486,0.0,-0.449650641,0.0,0.0,0.0,-0.017025776,-0.011080895,0.0,-0.028497962,0.0,0.0,0.0],
[-0.242675315,0.121143066,0.0,-0.449677136,0.0,0.0,0.0,-0.018711326,-0.01219139,0.0,-0.031363865,0.0,0.0,0.0],
[-0.242689711,0.121150647,0.0,-0.449703632,0.0,0.0,0.0,-0.020396876,-0.013301885,0.0,-0.034229768,0.0,0.0,0.0],
[-0.242695838,0.121153888,0.0,-0.449714565,0.0,0.0,0.0,-0.022198248,-0.014493004,0.0,-0.037306888,0.0,0.0,0.0],
[-0.242697829,0.121154958,0.0,-0.449717716,0.0,0.0,0.0,-0.02405753,-0.015724434,0.0,-0.040489618,0.0,0.0,0.0],
[-0.24269982,0.121156029,0.0,-0.449720867,0.0,0.0,0.0,-0.025916813,-0.016955864,0.0,-0.043672347,0.0,0.0,0.0],
[-0.24269999,0.12115615,0.0,-0.449720462,0.0,0.0,0.0,-0.027917582,-0.018288432,0.0,-0.047121859,0.0,0.0,0.0],
[-0.242700161,0.121156271,0.0,-0.449720056,0.0,0.0,0.0,-0.029918351,-0.019621,0.0,-0.050571371,0.0,0.0,0.0],
[-0.242700343,0.121156401,0.0,-0.449719621,0.0,0.0,0.0,-0.031953993,-0.02097951,0.0,-0.054089989,0.0,0.0,0.0],
[-0.242700551,0.121156548,0.0,-0.449719127,0.0,0.0,0.0,-0.03405938,-0.022389906,0.0,-0.057746819,0.0,0.0,0.0],
[-0.242700758,0.121156695,0.0,-0.449718633,0.0,0.0,0.0,-0.036164767,-0.023800301,0.0,-0.061403648,0.0,0.0,0.0],
[-0.24270099,0.121156859,0.0,-0.449718081,0.0,0.0,0.0,-0.038313234,-0.025245271,0.0,-0.065154171,0.0,0.0,0.0],
[-0.242701233,0.121157032,0.0,-0.4497175,0.0,0.0,0.0,-0.040483241,-0.026707528,0.0,-0.06895154,0.0,0.0,0.0],
[-0.242701477,0.121157204,0.0,-0.449716919,0.0,0.0,0.0,-0.042653247,-0.028169784,0.0,-0.072748909,0.0,0.0,0.0],
[-0.242701755,0.121157401,0.0,-0.449716258,0.0,0.0,0.0,-0.04484618,-0.029656156,0.0,-0.076614934,0.0,0.0,0.0],
[-0.242702032,0.121157598,0.0,-0.449715598,0.0,0.0,0.0,-0.047039112,-0.031142528,0.0,-0.08048096,0.0,0.0,0.0],
[-0.242702319,0.121157801,0.0,-0.449714914,0.0,0.0,0.0,-0.049225679,-0.032627395,0.0,-0.084344982,0.0,0.0,0.0],
[-0.242702625,0.121158017,0.0,-0.449714186,0.0,0.0,0.0,-0.051399515,-0.034109252,0.0,-0.088205,0.0,0.0,0.0],
[-0.242702931,0.121158234,0.0,-0.449713458,0.0,0.0,0.0,-0.053573351,-0.035591109,0.0,-0.092065017,0.0,0.0,0.0],
[-0.242703251,0.12115846,0.0,-0.449712697,0.0,0.0,0.0,-0.05570709,-0.037050893,0.0,-0.095871016,0.0,0.0,0.0],
[-0.242703577,0.121158691,0.0,-0.449711919,0.0,0.0,0.0,-0.05782078,-0.03849964,0.0,-0.099650005,0.0,0.0,0.0],
[-0.242703904,0.121158923,0.0,-0.449711141,0.0,0.0,0.0,-0.05993447,-0.039948387,0.0,-0.103428994,0.0,0.0,0.0],
[-0.242704242,0.121159162,0.0,-0.449710336,0.0,0.0,0.0,-0.061949178,-0.041336397,0.0,-0.107054098,0.0,0.0,0.0],
[-0.24270458,0.121159402,0.0,-0.449709531,0.0,0.0,0.0,-0.063963887,-0.042724406,0.0,-0.110679201,0.0,0.0,0.0],
[-0.242704848,0.121159604,0.0,-0.449708593,0.0,0.0,0.0,-0.065933792,-0.044083598,0.0,-0.114230303,0.0,0.0,0.0],
[-0.242704975,0.121159733,0.0,-0.449707388,0.0,0.0,0.0,-0.06781409,-0.045385154,0.0,-0.117633399,0.0,0.0,0.0],
[-0.242705102,0.121159861,0.0,-0.449706183,0.0,0.0,0.0,-0.069694388,-0.046686711,0.0,-0.121036496,0.0,0.0,0.0],
[-0.242701682,0.121158125,0.0,-0.449698371,0.0,0.0,0.0,-0.071464506,-0.047915398,0.0,-0.124251073,0.0,0.0,0.0],
[-0.24269649,0.121155457,0.0,-0.449687256,0.0,0.0,0.0,-0.073179534,-0.049107651,0.0,-0.127371389,0.0,0.0,0.0],
[-0.242691297,0.121152789,0.0,-0.449676141,0.0,0.0,0.0,-0.074894561,-0.050299904,0.0,-0.130491706,0.0,0.0,0.0],
[-0.242666967,0.121140064,0.0,-0.449629311,0.0,0.0,0.0,-0.076419172,-0.051363822,0.0,-0.133278431,0.0,0.0,0.0],
[-0.242642636,0.12112734,0.0,-0.44958248,0.0,0.0,0.0,-0.077943783,-0.05242774,0.0,-0.136065157,0.0,0.0,0.0],
[-0.242604804,0.121107523,0.0,-0.449510428,0.0,0.0,0.0,-0.079398826,-0.053444126,0.0,-0.138727934,0.0,0.0,0.0],
[-0.242539967,0.12107352,0.0,-0.449387931,0.0,0.0,0.0,-0.080714734,-0.054365449,0.0,-0.141142811,0.0,0.0,0.0],
[-0.242475131,0.121039517,0.0,-0.449265435,0.0,0.0,0.0,-0.082030643,-0.055286771,0.0,-0.143557689,0.0,0.0,0.0],
[-0.242364881,0.120981667,0.0,-0.449058046,0.0,0.0,0.0,-0.083200578,-0.056107336,0.0,-0.145709238,0.0,0.0,0.0],
[-0.242231924,0.120911893,0.0,-0.448808211,0.0,0.0,0.0,-0.084297527,-0.056877522,0.0,-0.147729121,0.0,0.0,0.0],
[-0.242098967,0.120842119,0.0,-0.448558376,0.0,0.0,0.0,-0.085394476,-0.057647709,0.0,-0.149749004,0.0,0.0,0.0],
[-0.241865268,0.120719469,0.0,-0.448120082,0.0,0.0,0.0,-0.086271424,-0.058264879,0.0,-0.151368367,0.0,0.0,0.0],
[-0.241631569,0.120596819,0.0,-0.447681787,0.0,0.0,0.0,-0.087148373,-0.05888205,0.0,-0.152987729,0.0,0.0,0.0],
[-0.241352134,0.120450182,0.0,-0.447157864,0.0,0.0,0.0,-0.087955123,-0.059450119,0.0,-0.154478436,0.0,0.0,0.0],
[-0.240981226,0.120255568,0.0,-0.446462681,0.0,0.0,0.0,-0.088621474,-0.059919986,0.0,-0.155711831,0.0,0.0,0.0],
[-0.240610319,0.120060954,0.0,-0.445767498,0.0,0.0,0.0,-0.089287826,-0.060389853,0.0,-0.156945226,0.0,0.0,0.0],
[-0.240121937,0.119804783,0.0,-0.444852162,0.0,0.0,0.0,-0.08982785,-0.060771001,0.0,-0.157946007,0.0,0.0,0.0],
[-0.239574818,0.119517833,0.0,-0.44382675,0.0,0.0,0.0,-0.09030471,-0.061107789,0.0,-0.158830481,0.0,0.0,0.0],
[-0.239027699,0.119230883,0.0,-0.442801339,0.0,0.0,0.0,-0.09078157,-0.061444577,0.0,-0.159714956,0.0,0.0,0.0],
[-0.238268526,0.118832949,0.0,-0.441378061,0.0,0.0,0.0,-0.091100858,-0.061670386,0.0,-0.16030835,0.0,0.0,0.0],
[-0.237509352,0.118435015,0.0,-0.439954784,0.0,0.0,0.0,-0.091420146,-0.061896195,0.0,-0.160901745,0.0,0.0,0.0],
[-0.23667019,0.117995285,0.0,-0.438381209,0.0,0.0,0.0,-0.091698371,-0.062093021,0.0,-0.161419111,0.0,0.0,0.0],
[-0.235671049,0.117471964,0.0,-0.436507036,0.0,0.0,0.0,-0.091894472,-0.062231882,0.0,-0.161784421,0.0,0.0,0.0],
[-0.234671908,0.116948642,0.0,-0.434632864,0.0,0.0,0.0,-0.092090573,-0.062370743,0.0,-0.16214973,0.0,0.0,0.0],
[-0.233499279,0.116334865,0.0,-0.43243213,0.0,0.0,0.0,-0.092226819,-0.062467291,0.0,-0.16240405,0.0,0.0,0.0],
[-0.232239906,0.115675861,0.0,-0.430068114,0.0,0.0,0.0,-0.092333137,-0.062542682,0.0,-0.162602874,0.0,0.0,0.0],
[-0.230980533,0.115016857,0.0,-0.427704099,0.0,0.0,0.0,-0.092439456,-0.062618073,0.0,-0.162801699,0.0,0.0,0.0],
[-0.229447808,0.114215722,0.0,-0.424824461,0.0,0.0,0.0,-0.092486754,-0.062651701,0.0,-0.162891018,0.0,0.0,0.0],
[-0.227915083,0.113414587,0.0,-0.421944823,0.0,0.0,0.0,-0.092534053,-0.06268533,0.0,-0.162980337,0.0,0.0,0.0],
[-0.226289078,0.112565119,0.0,-0.418888815,0.0,0.0,0.0,-0.092570437,-0.062711232,0.0,-0.16304942,0.0,0.0,0.0],
[-0.224476516,0.111618984,0.0,-0.415480067,0.0,0.0,0.0,-0.092584991,-0.062721681,0.0,-0.163078031,0.0,0.0,0.0],
[-0.222663953,0.110672848,0.0,-0.412071319,0.0,0.0,0.0,-0.092599546,-0.062732131,0.0,-0.163106643,0.0,0.0,0.0],
[-0.220664591,0.109630333,0.0,-0.408308469,0.0,0.0,0.0,-0.092605434,-0.062736452,0.0,-0.163119264,0.0,0.0,0.0],
[-0.218571828,0.108539627,0.0,-0.404368568,0.0,0.0,0.0,-0.09260699,-0.062737708,0.0,-0.16312389,0.0,0.0,0.0],
[-0.216479066,0.107448921,0.0,-0.400428667,0.0,0.0,0.0,-0.092608546,-0.062738964,0.0,-0.163128516,0.0,0.0,0.0],
[-0.214111342,0.106217087,0.0,-0.395966196,0.0,0.0,0.0,-0.092608087,-0.062738809,0.0,-0.163129583,0.0,0.0,0.0],
[-0.211743619,0.104985252,0.0,-0.391503724,0.0,0.0,0.0,-0.092607627,-0.062738655,0.0,-0.163130651,0.0,0.0,0.0],
[-0.209287683,0.103708429,0.0,-0.386873201,0.0,0.0,0.0,-0.092607155,-0.062738495,0.0,-0.16313175,0.0,0.0,0.0],
[-0.206655319,0.10234163,0.0,-0.381906574,0.0,0.0,0.0,-0.092606654,-0.062738326,0.0,-0.163132913,0.0,0.0,0.0],
[-0.204022956,0.100974831,0.0,-0.376939948,0.0,0.0,0.0,-0.092606154,-0.062738156,0.0,-0.163134075,0.0,0.0,0.0],
[-0.201224035,0.099523757,0.0,-0.371655644,0.0,0.0,0.0,-0.092605595,-0.062737963,0.0,-0.163135368,0.0,0.0,0.0],
[-0.198341834,0.098030547,0.0,-0.3662125,0.0,0.0,0.0,-0.092605007,-0.062737758,0.0,-0.163136725,0.0,0.0,0.0],
[-0.195459634,0.096537336,0.0,-0.360769357,0.0,0.0,0.0,-0.092604419,-0.062737553,0.0,-0.163138083,0.0,0.0,0.0],
[-0.192346621,0.094928502,0.0,-0.354885232,0.0,0.0,0.0,-0.092603725,-0.062737282,0.0,-0.163139354,0.0,0.0,0.0],
[-0.189233608,0.093319669,0.0,-0.349001106,0.0,0.0,0.0,-0.092603031,-0.062737012,0.0,-0.163140624,0.0,0.0,0.0],
[-0.186051146,0.091676492,0.0,-0.342984391,0.0,0.0,0.0,-0.09260127,-0.062735987,0.0,-0.163139932,0.0,0.0,0.0],
[-0.182729786,0.089964629,0.0,-0.336702496,0.0,0.0,0.0,-0.092597374,-0.062733454,0.0,-0.163135315,0.0,0.0,0.0],
[-0.179408427,0.088252765,0.0,-0.330420602,0.0,0.0,0.0,-0.092593477,-0.06273092,0.0,-0.163130698,0.0,0.0,0.0],
[-0.175965173,0.086481661,0.0,-0.323906782,0.0,0.0,0.0,-0.092581286,-0.06272251,0.0,-0.16311066,0.0,0.0,0.0],
[-0.172460972,0.084680937,0.0,-0.317276999,0.0,0.0,0.0,-0.092564947,-0.062711161,0.0,-0.163082912,0.0,0.0,0.0],
[-0.168956771,0.082880213,0.0,-0.310647216,0.0,0.0,0.0,-0.092548609,-0.062699813,0.0,-0.163055164,0.0,0.0,0.0],
[-0.165297788,0.081006099,0.0,-0.303725228,0.0,0.0,0.0,-0.092505403,-0.062669429,0.0,-0.162977399,0.0,0.0,0.0],
[-0.161638805,0.079131986,0.0,-0.296803241,0.0,0.0,0.0,-0.092462198,-0.062639045,0.0,-0.162899635,0.0,0.0,0.0],
[-0.157938279,0.077238913,0.0,-0.289804044,0.0,0.0,0.0,-0.092403885,-0.062597961,0.0,-0.162793748,0.0,0.0,0.0],
[-0.154154666,0.075307922,0.0,-0.282650429,0.0,0.0,0.0,-0.092315356,-0.062535478,0.0,-0.162631616,0.0,0.0,0.0],
[-0.150371054,0.073376931,0.0,-0.275496814,0.0,0.0,0.0,-0.092226827,-0.062472995,0.0,-0.162469484,0.0,0.0,0.0],
[-0.146525561,0.071419549,0.0,-0.26823177,0.0,0.0,0.0,-0.092093802,-0.062379025,0.0,-0.16222459,0.0,0.0,0.0],
[-0.142649127,0.069448972,0.0,-0.260911012,0.0,0.0,0.0,-0.09193853,-0.062269312,0.0,-0.161938315,0.0,0.0,0.0],
[-0.138772693,0.067478394,0.0,-0.253590254,0.0,0.0,0.0,-0.091783257,-0.062159599,0.0,-0.16165204,0.0,0.0,0.0],
[-0.134836562,0.065486093,0.0,-0.246169527,0.0,0.0,0.0,-0.091537891,-0.061986194,0.0,-0.161198195,0.0,0.0,0.0],
[-0.13090043,0.063493791,0.0,-0.2387488,0.0,0.0,0.0,-0.091292526,-0.06181279,0.0,-0.16074435,0.0,0.0,0.0],
[-0.126955661,0.061500259,0.0,-0.231317849,0.0,0.0,0.0,-0.091008975,-0.06161244,0.0,-0.160219703,0.0,0.0,0.0],
[-0.122993616,0.059504267,0.0,-0.223866449,0.0,0.0,0.0,-0.090649054,-0.061358198,0.0,-0.159553449,0.0,0.0,0.0],
[-0.119031572,0.057508275,0.0,-0.216415049,0.0,0.0,0.0,-0.090289132,-0.061103956,0.0,-0.158887196,0.0,0.0,0.0],
[-0.115075134,0.055521888,0.0,-0.208989656,0.0,0.0,0.0,-0.089838408,-0.060785775,0.0,-0.158052993,0.0,0.0,0.0],
[-0.1111215,0.053540303,0.0,-0.201577268,0.0,0.0,0.0,-0.089342283,-0.060435625,0.0,-0.157134816,0.0,0.0,0.0],
[-0.107167866,0.051558719,0.0,-0.19416488,0.0,0.0,0.0,-0.088846157,-0.060085474,0.0,-0.156216639,0.0,0.0,0.0],
[-0.103257029,0.049609387,0.0,-0.186860576,0.0,0.0,0.0,-0.088198796,-0.059629153,0.0,-0.155019711,0.0,0.0,0.0],
[-0.099346192,0.047660056,0.0,-0.179556272,0.0,0.0,0.0,-0.087551435,-0.059172832,0.0,-0.153822783,0.0,0.0,0.0],
[-0.095460973,0.045727251,0.0,-0.172310416,0.0,0.0,0.0,-0.08685076,-0.058679236,0.0,-0.152528057,0.0,0.0,0.0],
[-0.091626989,0.043827501,0.0,-0.165181456,0.0,0.0,0.0,-0.086043454,-0.058111088,0.0,-0.151037735,0.0,0.0,0.0],
[-0.087793005,0.04192775,0.0,-0.158052496,0.0,0.0,0.0,-0.085236149,-0.05754294,0.0,-0.149547413,0.0,0.0,0.0],
[-0.084032462,0.04007208,0.0,-0.151083278,0.0,0.0,0.0,-0.084320248,-0.056899273,0.0,-0.147859155,0.0,0.0,0.0],
[-0.08030864,0.038238449,0.0,-0.14419393,0.0,0.0,0.0,-0.083350049,-0.056217846,0.0,-0.146071929,0.0,0.0,0.0],
[-0.076584819,0.036404819,0.0,-0.137304583,0.0,0.0,0.0,-0.08237985,-0.05553642,0.0,-0.144284703,0.0,0.0,0.0],
[-0.073003276,0.034652791,0.0,-0.130714997,0.0,0.0,0.0,-0.08124902,-0.054744062,0.0,-0.142207134,0.0,0.0,0.0],
[-0.069421734,0.032900764,0.0,-0.124125411,0.0,0.0,0.0,-0.08011819,-0.053951704,0.0,-0.140129565,0.0,0.0,0.0],
[-0.065897764,0.031180659,0.0,-0.11765407,0.0,0.0,0.0,-0.078936129,-0.053124281,0.0,-0.137960396,0.0,0.0,0.0],
[-0.062488939,0.029524397,0.0,-0.111419218,0.0,0.0,0.0,-0.077651606,-0.052226727,0.0,-0.135608028,0.0,0.0,0.0],
[-0.059080115,0.027868136,0.0,-0.105184366,0.0,0.0,0.0,-0.076367083,-0.051329173,0.0,-0.13325566,0.0,0.0,0.0],
[-0.055805256,0.026284114,0.0,-0.099218556,0.0,0.0,0.0,-0.074987498,-0.050367296,0.0,-0.130735711,0.0,0.0,0.0],
[-0.05259738,0.024736213,0.0,-0.093387267,0.0,0.0,0.0,-0.073560382,-0.049373257,0.0,-0.128131971,0.0,0.0,0.0],
[-0.049389504,0.023188311,0.0,-0.087555979,0.0,0.0,0.0,-0.072133266,-0.048379219,0.0,-0.125528231,0.0,0.0,0.0],
[-0.046408019,0.021759559,0.0,-0.082170072,0.0,0.0,0.0,-0.070578304,-0.047299965,0.0,-0.122703302,0.0,0.0,0.0],
[-0.043426533,0.020330807,0.0,-0.076784165,0.0,0.0,0.0,-0.069023341,-0.046220711,0.0,-0.119878373,0.0,0.0,0.0],
[-0.040527856,0.018944695,0.0,-0.071558059,0.0,0.0,0.0,-0.06743173,-0.045117522,0.0,-0.116991648,0.0,0.0,0.0],
[-0.037794798,0.017643861,0.0,-0.066651558,0.0,0.0,0.0,-0.065766819,-0.043966464,0.0,-0.113981329,0.0,0.0,0.0],
[-0.035061739,0.016343028,0.0,-0.061745056,0.0,0.0,0.0,-0.064101907,-0.042815405,0.0,-0.110971011,0.0,0.0,0.0],
[-0.032506285,0.015131842,0.0,-0.057175176,0.0,0.0,0.0,-0.062377395,-0.041626564,0.0,-0.107863943,0.0,0.0,0.0],
[-0.030039633,0.013965479,0.0,-0.052773607,0.0,0.0,0.0,-0.060623083,-0.040418831,0.0,-0.1047085,0.0,0.0,0.0],
[-0.02757298,0.012799116,0.0,-0.048372039,0.0,0.0,0.0,-0.05886877,-0.039211099,0.0,-0.101553057,0.0,0.0,0.0],
[-0.025385984,0.011771376,0.0,-0.044491776,0.0,0.0,0.0,-0.057047756,-0.037963125,0.0,-0.09829606,0.0,0.0,0.0],
[-0.023198989,0.010743636,0.0,-0.040611514,0.0,0.0,0.0,-0.055226742,-0.036715151,0.0,-0.095039063,0.0,0.0,0.0],
[-0.021107827,0.00976263,0.0,-0.03690722,0.0,0.0,0.0,-0.053391589,-0.035459526,0.0,-0.091763498,0.0,0.0,0.0],
[-0.019208332,0.008875091,0.0,-0.033554861,0.0,0.0,0.0,-0.051528159,-0.034188599,0.0,-0.088450796,0.0,0.0,0.0],
[-0.017308838,0.007987553,0.0,-0.030202502,0.0,0.0,0.0,-0.049664728,-0.032917671,0.0,-0.085138095,0.0,0.0,0.0],
[-0.015602194,0.007192711,0.0,-0.027199529,0.0,0.0,0.0,-0.047790049,-0.03164332,0.0,-0.08181931,0.0,0.0,0.0],
[-0.013991976,0.006444216,0.0,-0.024371249,0.0,0.0,0.0,-0.045909745,-0.030367258,0.0,-0.078497482,0.0,0.0,0.0],
[-0.012381757,0.005695721,0.0,-0.021542969,0.0,0.0,0.0,-0.044029441,-0.029091196,0.0,-0.075175654,0.0,0.0,0.0],
[-0.011055869,0.005082193,0.0,-0.019223863,0.0,0.0,0.0,-0.04215831,-0.027827836,0.0,-0.071891348,0.0,0.0,0.0],
[-0.009729981,0.004468665,0.0,-0.016904757,0.0,0.0,0.0,-0.040287178,-0.026564477,0.0,-0.068607041,0.0,0.0,0.0],
[-0.008494778,0.003897732,0.0,-0.014746472,0.0,0.0,0.0,-0.038427793,-0.025311182,0.0,-0.065350396,0.0,0.0,0.0],
[-0.007440944,0.003411991,0.0,-0.012909829,0.0,0.0,0.0,-0.036591901,-0.024078015,0.0,-0.062149076,0.0,0.0,0.0],
[-0.006387111,0.002926249,0.0,-0.011073185,0.0,0.0,0.0,-0.03475601,-0.022844848,0.0,-0.058947755,0.0,0.0,0.0],
[-0.005501192,0.002518707,0.0,-0.009531975,0.0,0.0,0.0,-0.03296061,-0.021642971,0.0,-0.055830587,0.0,0.0,0.0],
[-0.004699231,0.002150264,0.0,-0.008138482,0.0,0.0,0.0,-0.031185456,-0.020456739,0.0,-0.052755495,0.0,0.0,0.0],
[-0.00389727,0.001781821,0.0,-0.00674499,0.0,0.0,0.0,-0.029410301,-0.019270507,0.0,-0.049680403,0.0,0.0,0.0],
[-0.003318562,0.001516655,0.0,-0.005741875,0.0,0.0,0.0,-0.027720198,-0.018146815,0.0,-0.046771563,0.0,0.0,0.0],
[-0.002739854,0.001251488,0.0,-0.004738759,0.0,0.0,0.0,-0.026030095,-0.017023124,0.0,-0.043862723,0.0,0.0,0.0],
[-0.002223122,0.001014847,0.0,-0.003843516,0.0,0.0,0.0,-0.024375837,-0.015924975,0.0,-0.041021253,0.0,0.0,0.0],
[-0.001830341,0.000835259,0.0,-0.003164019,0.0,0.0,0.0,-0.02279327,-0.014877913,0.0,-0.038314523,0.0,0.0,0.0],
[-0.001437561,0.000655671,0.0,-0.002484521,0.0,0.0,0.0,-0.021210702,-0.013830851,0.0,-0.035607793,0.0,0.0,0.0],
[-0.001141454,0.000520412,0.0,-0.001972701,0.0,0.0,0.0,-0.01971319,-0.012843027,0.0,-0.033056245,0.0,0.0,0.0],
[-0.000893682,0.000407318,0.0,-0.001544721,0.0,0.0,0.0,-0.018258206,-0.011884823,0.0,-0.030582288,0.0,0.0,0.0],
[-0.000645911,0.000294223,0.0,-0.001116741,0.0,0.0,0.0,-0.016803221,-0.010926619,0.0,-0.02810833,0.0,0.0,0.0],
[-0.000504766,0.000229884,0.0,-0.00087307,0.0,0.0,0.0,-0.015492499,-0.010067122,0.0,-0.025892245,0.0,0.0,0.0],
[-0.000363621,0.000165544,0.0,-0.000629398,0.0,0.0,0.0,-0.014181778,-0.009207626,0.0,-0.02367616,0.0,0.0,0.0],
[-0.000246521,0.000112176,0.0,-0.000427242,0.0,0.0,0.0,-0.012923487,-0.008383502,0.0,-0.021551987,0.0,0.0,0.0],
[-0.00017751,8.0748e-05,0.0,-0.000308119,0.0,0.0,0.0,-0.011770059,-0.007630124,0.0,-0.019611638,0.0,0.0,0.0],
[-0.000108499,4.932e-05,0.0,-0.000188996,0.0,0.0,0.0,-0.01061663,-0.006876745,0.0,-0.017671289,0.0,0.0,0.0],
[-6.8096e-05,3.0926e-05,0.0,-0.000119206,0.0,0.0,0.0,-0.009573643,-0.006197011,0.0,-0.015921701,0.0,0.0,0.0],
[-4.1996e-05,1.905e-05,0.0,-7.4081e-05,0.0,0.0,0.0,-0.008585877,-0.005554101,0.0,-0.014267495,0.0,0.0,0.0],
[-1.5896e-05,7.173e-06,0.0,-2.8957e-05,0.0,0.0,0.0,-0.00759811,-0.00491119,0.0,-0.012613289,0.0,0.0,0.0],
[-1.0069e-05,4.526e-06,0.0,-1.877e-05,0.0,0.0,0.0,-0.006779129,-0.004379767,0.0,-0.011247113,0.0,0.0,0.0],
[-4.243e-06,1.88e-06,0.0,-8.583e-06,0.0,0.0,0.0,-0.005960148,-0.003848344,0.0,-0.009880938,0.0,0.0,0.0],
[-2.94e-07,8.8e-08,0.0,-1.631e-06,0.0,0.0,0.0,-0.005196497,-0.00335319,0.0,-0.008608269,0.0,0.0,0.0],
[-9.9e-08,5e-09,0.0,-1.148e-06,0.0,0.0,0.0,-0.004543508,-0.002930576,0.0,-0.007522614,0.0,0.0,0.0],
[9.5e-08,0.0,0.0,-6.65e-07,0.0,0.0,0.0,-0.003890519,-0.002507963,0.0,-0.006436959,0.0,0.0,0.0],
[1.4e-07,0.0,0.0,-4.41e-07,0.0,0.0,0.0,-0.003341952,-0.002153392,0.0,-0.005526433,0.0,0.0,0.0],
[1.1e-07,0.0,0.0,-3.46e-07,0.0,0.0,0.0,-0.002845596,-0.001832842,0.0,-0.00470347,0.0,0.0,0.0],
[8e-08,0.0,0.0,-2.51e-07,0.0,0.0,0.0,-0.00234924,-0.001512293,0.0,-0.003880507,0.0,0.0,0.0],
[5e-08,0.0,0.0,-1.57e-07,0.0,0.0,0.0,-0.001992971,-0.001282613,0.0,-0.003291131,0.0,0.0,0.0],
[2e-08,0.0,0.0,-6.3e-08,0.0,0.0,0.0,-0.001636701,-0.001052934,0.0,-0.002701756,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.001319274,-0.000848375,0.0,-0.002176809,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.00107953,-0.000694056,0.0,-0.001780721,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000839786,-0.000539737,0.0,-0.001384634,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000660608,-0.000424476,0.0,-0.001088859,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000511713,-0.000328745,0.0,-0.000843242,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000362819,-0.000233014,0.0,-0.000597624,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000280342,-0.000180031,0.0,-0.000461723,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000197866,-0.000127048,0.0,-0.000325822,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000130115,-8.3529e-05,0.0,-0.000214201,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-9.1816e-05,-5.8939e-05,0.0,-0.000151141,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-5.3516e-05,-3.4349e-05,0.0,-8.808e-05,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-3.2049e-05,-2.0569e-05,0.0,-5.274e-05,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-1.8998e-05,-1.2192e-05,0.0,-3.1261e-05,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-5.947e-06,-3.816e-06,0.0,-9.781e-06,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-3.728e-06,-2.392e-06,0.0,-6.131e-06,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-1.509e-06,-9.68e-07,0.0,-2.481e-06,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-2.6e-08,-1.6e-08,0.0,-4.1e-08,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-1.5e-08,-9e-09,0.0,-2.4e-08,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-4e-09,-2e-09,0.0,-6e-09,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
]},
"mirror":{"format":"x2-relay-motion-v1","id":"mirror","title":"镜像 · 左右互换","fps":50,"joint_names":["left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_yaw_joint","left_wrist_pitch_joint","left_wrist_roll_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_yaw_joint","right_wrist_pitch_joint","right_wrist_roll_joint"],"reference_rad":[0.0,0.12,0.0,-0.27,0.0,0.0,0.0,0.0,-0.12,0.0,-0.27,0.0,0.0,0.0],"provenance":{"kind":"retarget-derived","summary":"由注明来源的动作重定向结果生成。取肩肘相对位移，限制动作幅度并补上起止过渡。仅为定制双臂演示，不是原论文的全身部署。","source_fps":30.0,"source_frames":151,"gain":1.0,"source":{"input":"procedural synthetic skeleton, not motion capture or SMPL-X data","method":"TaiE64 NativeGMR with patched upstream GeneralMotionRetargeting._run_ik_stages and Mink/daqp","gmr_commit":"bb1bbe40774794fceb2a7c579a3464a28e68c844","overlay_commit":"bb582d97b43cd0df08953d3347fc4472dad8fa9e","vendor_commit":"575cc6b988f976c23550e0db85aa1e5475d3652d","verification":"verification.json","mirror":false},"transformation":"分臂镜像，肩外展符号翻转。"},"offsets_rad":[
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-6.7e-08,-3e-08,-0.0,-1.15e-07,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-2.76e-07,-1.26e-07,-0.0,-4.76e-07,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-4.98e-07,-2.27e-07,-0.0,-8.58e-07,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-4.388e-06,-1.997e-06,-0.0,-7.561e-06,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-1.0339e-05,-4.705e-06,-0.0,-1.7816e-05,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-1.653e-05,-7.522e-06,-0.0,-2.8484e-05,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-4.3928e-05,-1.9992e-05,-0.0,-7.5709e-05,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-7.2157e-05,-3.2841e-05,-0.0,-0.000124367,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000116267,-5.2924e-05,-0.0,-0.000200421,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000191997,-8.7412e-05,-0.0,-0.000331026,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000268833,-0.000122405,-0.0,-0.000463538,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000398868,-0.00018167,-0.0,-0.000687961,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000556163,-0.000253373,-0.0,-0.000959479,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000713961,-0.000325305,-0.0,-0.001231866,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.000989156,-0.000450929,-0.0,-0.001707537,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,-0.001264259,-0.000576512,-0.0,-0.00218305,0.0,0.0,-0.0],
[3e-09,3e-09,-0.0,-1.4e-08,0.0,0.0,-0.0,-0.001592096,-0.000726301,-0.0,-0.002750088,0.0,0.0,-0.0],
[1.1e-08,1.2e-08,-0.0,-5.7e-08,0.0,0.0,-0.0,-0.002025929,-0.000924743,-0.0,-0.003501089,0.0,0.0,-0.0],
[1.9e-08,2.1e-08,-0.0,-1e-07,0.0,0.0,-0.0,-0.002459651,-0.001123135,-0.0,-0.004251901,0.0,0.0,-0.0],
[2.7e-08,3e-08,-0.0,-1.43e-07,0.0,0.0,-0.0,-0.003029488,-0.001384249,-0.0,-0.005239889,0.0,0.0,-0.0],
[3.5e-08,3.9e-08,-0.0,-1.87e-07,0.0,0.0,-0.0,-0.003667382,-0.001676724,-0.0,-0.006346466,0.0,0.0,-0.0],
[4.3e-08,4.9e-08,-0.0,-2.3e-07,0.0,0.0,-0.0,-0.004305276,-0.001969199,-0.0,-0.007453043,0.0,0.0,-0.0],
[5.1e-08,5.8e-08,-0.0,-2.73e-07,0.0,0.0,-0.0,-0.005187538,-0.002374897,-0.0,-0.008987581,0.0,0.0,-0.0],
[5.9e-08,6.7e-08,-0.0,-3.17e-07,0.0,0.0,-0.0,-0.0060698,-0.002780596,-0.0,-0.01052212,0.0,0.0,-0.0],
[6.7e-08,7.6e-08,-0.0,-3.6e-07,0.0,0.0,-0.0,-0.00704359,-0.003229013,-0.0,-0.012218038,0.0,0.0,-0.0],
[7.5e-08,8.5e-08,-0.0,-4.04e-07,0.0,0.0,-0.0,-0.008200438,-0.003762869,-0.0,-0.014236714,0.0,0.0,-0.0],
[8.3e-08,9.4e-08,-0.0,-4.48e-07,0.0,0.0,-0.0,-0.009357286,-0.004296725,-0.0,-0.016255391,0.0,0.0,-0.0],
[9.1e-08,1.04e-07,-0.0,-4.93e-07,0.0,0.0,-0.0,-0.010710916,-0.004923284,-0.0,-0.018624027,0.0,0.0,-0.0],
[1e-07,1.13e-07,-0.0,-5.38e-07,0.0,0.0,-0.0,-0.012162937,-0.005596194,-0.0,-0.021167644,0.0,0.0,-0.0],
[1.09e-07,1.23e-07,-0.0,-5.83e-07,0.0,0.0,-0.0,-0.013614959,-0.006269104,-0.0,-0.02371126,0.0,0.0,-0.0],
[1.18e-07,1.33e-07,-0.0,-6.29e-07,0.0,0.0,-0.0,-0.015373763,-0.007088194,-0.0,-0.026806258,0.0,0.0,-0.0],
[1.27e-07,1.42e-07,-0.0,-6.75e-07,0.0,0.0,-0.0,-0.017132568,-0.007907284,-0.0,-0.029901255,0.0,0.0,-0.0],
[1.36e-07,1.52e-07,-0.0,-7.22e-07,0.0,0.0,-0.0,-0.018994745,-0.0087763,-0.0,-0.033184381,0.0,0.0,-0.0],
[1.46e-07,1.62e-07,-0.0,-7.69e-07,0.0,0.0,-0.0,-0.021063669,-0.009745166,-0.0,-0.036843763,0.0,0.0,-0.0],
[1.55e-07,1.72e-07,-0.0,-8.17e-07,0.0,0.0,-0.0,-0.023132592,-0.010714033,-0.0,-0.040503145,0.0,0.0,-0.0],
[1.6e-07,1.77e-07,-0.0,-8.37e-07,0.0,0.0,-0.0,-0.025405476,-0.011782932,-0.0,-0.04453902,0.0,0.0,-0.0],
[1.62e-07,1.79e-07,-0.0,-8.44e-07,0.0,0.0,-0.0,-0.027780342,-0.012901848,-0.0,-0.048763142,0.0,0.0,-0.0],
[1.64e-07,1.81e-07,-0.0,-8.5e-07,0.0,0.0,-0.0,-0.030155207,-0.014020763,-0.0,-0.052987264,0.0,0.0,-0.0],
[1.68e-07,1.85e-07,-0.0,-8.58e-07,0.0,0.0,-0.0,-0.03282503,-0.015286904,-0.0,-0.057764861,0.0,0.0,-0.0],
[1.71e-07,1.88e-07,-0.0,-8.66e-07,0.0,0.0,-0.0,-0.035494854,-0.016553046,-0.0,-0.062542457,0.0,0.0,-0.0],
[1.74e-07,1.91e-07,-0.0,-8.75e-07,0.0,0.0,-0.0,-0.038257364,-0.017866357,-0.0,-0.06749708,0.0,0.0,-0.0],
[1.79e-07,1.95e-07,-0.0,-8.86e-07,0.0,0.0,-0.0,-0.04120525,-0.019274009,-0.0,-0.072805757,0.0,0.0,-0.0],
[1.84e-07,1.99e-07,-0.0,-8.98e-07,0.0,0.0,-0.0,-0.044153136,-0.02068166,-0.0,-0.078114434,0.0,0.0,-0.0],
[1.9e-07,2.03e-07,-0.0,-9.11e-07,0.0,0.0,-0.0,-0.04727171,-0.022178051,-0.0,-0.083755389,0.0,0.0,-0.0],
[1.96e-07,2.08e-07,-0.0,-9.25e-07,0.0,0.0,-0.0,-0.050475628,-0.023718813,-0.0,-0.089562482,0.0,0.0,-0.0],
[2.03e-07,2.13e-07,-0.0,-9.39e-07,0.0,0.0,-0.0,-0.053679546,-0.025259574,-0.0,-0.095369576,0.0,0.0,-0.0],
[2.1e-07,2.19e-07,-0.0,-9.55e-07,0.0,0.0,-0.0,-0.057113123,-0.026922589,-0.0,-0.101632966,0.0,0.0,-0.0],
[2.18e-07,2.25e-07,-0.0,-9.72e-07,0.0,0.0,-0.0,-0.060546701,-0.028585604,-0.0,-0.107896355,0.0,0.0,-0.0],
[2.26e-07,2.31e-07,-0.0,-9.9e-07,0.0,0.0,-0.0,-0.064046849,-0.030285014,-0.0,-0.114294948,0.0,0.0,-0.0],
[2.35e-07,2.38e-07,-0.0,-1.01e-06,0.0,0.0,-0.0,-0.067680136,-0.032057217,-0.0,-0.120963945,0.0,0.0,-0.0],
[2.44e-07,2.45e-07,-0.0,-1.03e-06,0.0,0.0,-0.0,-0.071313424,-0.03382942,-0.0,-0.127632942,0.0,0.0,-0.0],
[2.54e-07,2.53e-07,-0.0,-1.053e-06,0.0,0.0,-0.0,-0.075057975,-0.035664413,-0.0,-0.134533504,0.0,0.0,-0.0],
[2.65e-07,2.61e-07,-0.0,-1.076e-06,0.0,0.0,-0.0,-0.078858158,-0.037530801,-0.0,-0.141549848,0.0,0.0,-0.0],
[2.76e-07,2.69e-07,-0.0,-1.1e-06,0.0,0.0,-0.0,-0.082658341,-0.039397189,-0.0,-0.148566191,0.0,0.0,-0.0],
[2.88e-07,2.78e-07,-0.0,-1.128e-06,0.0,0.0,-0.0,-0.086590325,-0.041341071,-0.0,-0.155865322,0.0,0.0,-0.0],
[3e-07,2.87e-07,-0.0,-1.156e-06,0.0,0.0,-0.0,-0.090522308,-0.043284954,-0.0,-0.163164452,0.0,0.0,-0.0],
[3.13e-07,2.96e-07,-0.0,-1.185e-06,0.0,0.0,-0.0,-0.094486034,-0.04524868,-0.0,-0.170534492,0.0,0.0,-0.0],
[3.27e-07,3.06e-07,-0.0,-1.216e-06,0.0,0.0,-0.0,-0.098513246,-0.047252094,-0.0,-0.178046353,0.0,0.0,-0.0],
[3.41e-07,3.15e-07,-0.0,-1.248e-06,0.0,0.0,-0.0,-0.102540459,-0.049255508,-0.0,-0.185558214,0.0,0.0,-0.0],
[3.56e-07,3.26e-07,-0.0,-1.281e-06,0.0,0.0,-0.0,-0.106606043,-0.051285935,-0.0,-0.193162654,0.0,0.0,-0.0],
[3.71e-07,3.37e-07,-0.0,-1.316e-06,0.0,0.0,-0.0,-0.110690814,-0.053329868,-0.0,-0.200813383,0.0,0.0,-0.0],
[3.86e-07,3.49e-07,-0.0,-1.35e-06,0.0,0.0,-0.0,-0.114775584,-0.055373801,-0.0,-0.208464113,0.0,0.0,-0.0],
[4.02e-07,3.61e-07,-0.0,-1.388e-06,0.0,0.0,-0.0,-0.118879705,-0.057438543,-0.0,-0.216177332,0.0,0.0,-0.0],
[4.18e-07,3.73e-07,-0.0,-1.425e-06,0.0,0.0,-0.0,-0.122983825,-0.059503284,-0.0,-0.223890551,0.0,0.0,-0.0],
[4.34e-07,3.86e-07,-0.0,-1.463e-06,0.0,0.0,-0.0,-0.12708164,-0.061568266,-0.0,-0.231598778,0.0,0.0,-0.0],
[4.52e-07,3.98e-07,-0.0,-1.504e-06,0.0,0.0,-0.0,-0.131166844,-0.063633728,-0.0,-0.239297021,0.0,0.0,-0.0],
[4.7e-07,4.1e-07,-0.0,-1.544e-06,0.0,0.0,-0.0,-0.135252048,-0.06569919,-0.0,-0.246995265,0.0,0.0,-0.0],
[4.88e-07,4.23e-07,-0.0,-1.585e-06,0.0,0.0,-0.0,-0.139299401,-0.067751699,-0.0,-0.254632112,0.0,0.0,-0.0],
[5.06e-07,4.37e-07,-0.0,-1.627e-06,0.0,0.0,-0.0,-0.143327828,-0.069797732,-0.0,-0.262238261,0.0,0.0,-0.0],
[5.24e-07,4.5e-07,-0.0,-1.669e-06,0.0,0.0,-0.0,-0.147356256,-0.071843764,-0.0,-0.26984441,0.0,0.0,-0.0],
[5.43e-07,4.64e-07,-0.0,-1.712e-06,0.0,0.0,-0.0,-0.151290921,-0.073850467,-0.0,-0.277283098,0.0,0.0,-0.0],
[5.62e-07,4.78e-07,-0.0,-1.755e-06,0.0,0.0,-0.0,-0.155225586,-0.07585717,-0.0,-0.284721785,0.0,0.0,-0.0],
[5.81e-07,4.92e-07,-0.0,-1.799e-06,0.0,0.0,-0.0,-0.159117118,-0.077844315,-0.0,-0.29208056,0.0,0.0,-0.0],
[6e-07,5.05e-07,-0.0,-1.842e-06,0.0,0.0,-0.0,-0.162922386,-0.079792346,-0.0,-0.299279511,0.0,0.0,-0.0],
[6.19e-07,5.18e-07,-0.0,-1.886e-06,0.0,0.0,-0.0,-0.166727654,-0.081740376,-0.0,-0.306478461,0.0,0.0,-0.0],
[6.39e-07,5.32e-07,-0.0,-1.929e-06,0.0,0.0,-0.0,-0.170424136,-0.083636974,-0.0,-0.31347231,0.0,0.0,-0.0],
[6.58e-07,5.46e-07,-0.0,-1.972e-06,0.0,0.0,-0.0,-0.174066225,-0.085507854,-0.0,-0.320363607,0.0,0.0,-0.0],
[6.77e-07,5.6e-07,-0.0,-2.016e-06,0.0,0.0,-0.0,-0.177708314,-0.087378734,-0.0,-0.327254904,0.0,0.0,-0.0],
[6.96e-07,5.73e-07,-0.0,-2.059e-06,0.0,0.0,-0.0,-0.181155942,-0.089155233,-0.0,-0.333775917,0.0,0.0,-0.0],
[7.15e-07,5.87e-07,-0.0,-2.101e-06,0.0,0.0,-0.0,-0.184603569,-0.090931732,-0.0,-0.34029693,0.0,0.0,-0.0],
[7.33e-07,6e-07,-0.0,-2.144e-06,0.0,0.0,-0.0,-0.187976845,-0.092671478,-0.0,-0.346676019,0.0,0.0,-0.0],
[7.51e-07,6.13e-07,-0.0,-2.185e-06,0.0,0.0,-0.0,-0.191201419,-0.094337717,-0.0,-0.352771264,0.0,0.0,-0.0],
[7.7e-07,6.26e-07,-0.0,-2.226e-06,0.0,0.0,-0.0,-0.194425992,-0.096003957,-0.0,-0.358866508,0.0,0.0,-0.0],
[7.87e-07,6.38e-07,-0.0,-2.266e-06,0.0,0.0,-0.0,-0.197485216,-0.09758736,-0.0,-0.364645877,0.0,0.0,-0.0],
[8.04e-07,6.51e-07,-0.0,-2.305e-06,0.0,0.0,-0.0,-0.200461765,-0.099129346,-0.0,-0.37026731,0.0,0.0,-0.0],
[8.21e-07,6.63e-07,-0.0,-2.344e-06,0.0,0.0,-0.0,-0.203438314,-0.100671331,-0.0,-0.375888743,0.0,0.0,-0.0],
[8.38e-07,6.75e-07,-0.0,-2.381e-06,0.0,0.0,-0.0,-0.206145971,-0.102077222,-0.0,-0.380996985,0.0,0.0,-0.0],
[8.54e-07,6.86e-07,-0.0,-2.417e-06,0.0,0.0,-0.0,-0.208853627,-0.103483114,-0.0,-0.386105227,0.0,0.0,-0.0],
[7.79e-07,7.56e-07,-0.0,-2.601e-06,0.0,0.0,-0.0,-0.211466268,-0.104840525,-0.0,-0.391032483,0.0,0.0,-0.0],
[5.24e-07,9.39e-07,-0.0,-3.079e-06,0.0,0.0,-0.0,-0.213888879,-0.106100976,-0.0,-0.395597766,0.0,0.0,-0.0],
[2.68e-07,1.123e-06,-0.0,-3.556e-06,0.0,0.0,-0.0,-0.216311489,-0.107361427,-0.0,-0.400163049,0.0,0.0,-0.0],
[-4.421e-06,4.151e-06,-0.0,-1.1319e-05,0.0,0.0,-0.0,-0.218536856,-0.108520584,-0.0,-0.404353547,0.0,0.0,-0.0],
[-1.1327e-05,8.601e-06,-0.0,-2.2724e-05,0.0,0.0,-0.0,-0.220663603,-0.109629094,-0.0,-0.408356653,0.0,0.0,-0.0],
[-1.8233e-05,1.3051e-05,-0.0,-3.4129e-05,0.0,0.0,-0.0,-0.222790349,-0.110737604,-0.0,-0.412359759,0.0,0.0,-0.0],
[-4.8525e-05,3.2512e-05,-0.0,-8.399e-05,0.0,0.0,-0.0,-0.224616369,-0.111690866,-0.0,-0.415792954,0.0,0.0,-0.0],
[-7.8818e-05,5.1973e-05,-0.0,-0.000133852,0.0,0.0,-0.0,-0.226442389,-0.112644127,-0.0,-0.41922615,0.0,0.0,-0.0],
[-0.000125187,8.1764e-05,-0.0,-0.000210183,0.0,0.0,-0.0,-0.2281687,-0.113545692,-0.0,-0.422471033,0.0,0.0,-0.0],
[-0.000203711,0.000132213,-0.0,-0.000339454,0.0,0.0,-0.0,-0.229695593,-0.114343865,-0.0,-0.425339289,0.0,0.0,-0.0],
[-0.000282234,0.000182662,-0.0,-0.000468725,0.0,0.0,-0.0,-0.231222486,-0.115142038,-0.0,-0.428207546,0.0,0.0,-0.0],
[-0.00041331,0.00026693,-0.0,-0.000684696,0.0,0.0,-0.0,-0.232555987,-0.115839607,-0.0,-0.430711112,0.0,0.0,-0.0],
[-0.000570661,0.000368108,-0.0,-0.000944017,0.0,0.0,-0.0,-0.233792792,-0.116486873,-0.0,-0.433032332,0.0,0.0,-0.0],
[-0.000728013,0.000469286,-0.0,-0.001203337,0.0,0.0,-0.0,-0.235029597,-0.11713414,-0.0,-0.435353553,0.0,0.0,-0.0],
[-0.000998366,0.000643356,-0.0,-0.001649653,0.0,0.0,-0.0,-0.235993057,-0.117638829,-0.0,-0.43716034,0.0,0.0,-0.0],
[-0.001268719,0.000817427,-0.0,-0.002095968,0.0,0.0,-0.0,-0.236956517,-0.118143518,-0.0,-0.438967128,0.0,0.0,-0.0],
[-0.001588661,0.001023588,-0.0,-0.00262468,0.0,0.0,-0.0,-0.237837252,-0.118604968,-0.0,-0.440618481,0.0,0.0,-0.0],
[-0.002007782,0.00129393,-0.0,-0.003318186,0.0,0.0,-0.0,-0.238552535,-0.11897994,-0.0,-0.441958964,0.0,0.0,-0.0],
[-0.002426903,0.001564272,-0.0,-0.004011693,0.0,0.0,-0.0,-0.239267818,-0.119354912,-0.0,-0.443299447,0.0,0.0,-0.0],
[-0.002968743,0.001914349,-0.0,-0.004910164,0.0,0.0,-0.0,-0.239840448,-0.119655209,-0.0,-0.444372232,0.0,0.0,-0.0],
[-0.003571942,0.002304295,-0.0,-0.005911119,0.0,0.0,-0.0,-0.240341752,-0.119918168,-0.0,-0.445311169,0.0,0.0,-0.0],
[-0.004175141,0.00269424,-0.0,-0.006912073,0.0,0.0,-0.0,-0.240843056,-0.120181127,-0.0,-0.446250106,0.0,0.0,-0.0],
[-0.004989873,0.003222357,-0.0,-0.00826874,0.0,0.0,-0.0,-0.241172204,-0.120353868,-0.0,-0.446866275,0.0,0.0,-0.0],
[-0.005804605,0.003750475,-0.0,-0.009625408,0.0,0.0,-0.0,-0.241501352,-0.120526608,-0.0,-0.447482445,0.0,0.0,-0.0],
[-0.00669452,0.004328056,-0.0,-0.011109674,0.0,0.0,-0.0,-0.241786937,-0.1206765,-0.0,-0.448016991,0.0,0.0,-0.0],
[-0.0077348,0.005004564,-0.0,-0.012849138,0.0,0.0,-0.0,-0.241985395,-0.120780696,-0.0,-0.448388291,0.0,0.0,-0.0],
[-0.00877508,0.005681073,-0.0,-0.014588602,0.0,0.0,-0.0,-0.242183853,-0.120884891,-0.0,-0.448759591,0.0,0.0,-0.0],
[-0.009966873,0.006458208,-0.0,-0.016588333,0.0,0.0,-0.0,-0.242320544,-0.120956671,-0.0,-0.449015202,0.0,0.0,-0.0],
[-0.011234423,0.007285656,-0.0,-0.018718198,0.0,0.0,-0.0,-0.242426352,-0.121012243,-0.0,-0.449212971,0.0,0.0,-0.0],
[-0.012501973,0.008113104,-0.0,-0.020848063,0.0,0.0,-0.0,-0.24253216,-0.121067816,-0.0,-0.449410739,0.0,0.0,-0.0],
[-0.013987705,0.009087214,-0.0,-0.023358537,0.0,0.0,-0.0,-0.242578645,-0.121092244,-0.0,-0.44949739,0.0,0.0,-0.0],
[-0.015473437,0.010061324,-0.0,-0.025869012,0.0,0.0,-0.0,-0.24262513,-0.121116673,-0.0,-0.449584041,0.0,0.0,-0.0],
[-0.017025776,0.011080895,-0.0,-0.028497962,0.0,0.0,-0.0,-0.242660919,-0.121135486,-0.0,-0.449650641,0.0,0.0,-0.0],
[-0.018711326,0.01219139,-0.0,-0.031363865,0.0,0.0,-0.0,-0.242675315,-0.121143066,-0.0,-0.449677136,0.0,0.0,-0.0],
[-0.020396876,0.013301885,-0.0,-0.034229768,0.0,0.0,-0.0,-0.242689711,-0.121150647,-0.0,-0.449703632,0.0,0.0,-0.0],
[-0.022198248,0.014493004,-0.0,-0.037306888,0.0,0.0,-0.0,-0.242695838,-0.121153888,-0.0,-0.449714565,0.0,0.0,-0.0],
[-0.02405753,0.015724434,-0.0,-0.040489618,0.0,0.0,-0.0,-0.242697829,-0.121154958,-0.0,-0.449717716,0.0,0.0,-0.0],
[-0.025916813,0.016955864,-0.0,-0.043672347,0.0,0.0,-0.0,-0.24269982,-0.121156029,-0.0,-0.449720867,0.0,0.0,-0.0],
[-0.027917582,0.018288432,-0.0,-0.047121859,0.0,0.0,-0.0,-0.24269999,-0.12115615,-0.0,-0.449720462,0.0,0.0,-0.0],
[-0.029918351,0.019621,-0.0,-0.050571371,0.0,0.0,-0.0,-0.242700161,-0.121156271,-0.0,-0.449720056,0.0,0.0,-0.0],
[-0.031953993,0.02097951,-0.0,-0.054089989,0.0,0.0,-0.0,-0.242700343,-0.121156401,-0.0,-0.449719621,0.0,0.0,-0.0],
[-0.03405938,0.022389906,-0.0,-0.057746819,0.0,0.0,-0.0,-0.242700551,-0.121156548,-0.0,-0.449719127,0.0,0.0,-0.0],
[-0.036164767,0.023800301,-0.0,-0.061403648,0.0,0.0,-0.0,-0.242700758,-0.121156695,-0.0,-0.449718633,0.0,0.0,-0.0],
[-0.038313234,0.025245271,-0.0,-0.065154171,0.0,0.0,-0.0,-0.24270099,-0.121156859,-0.0,-0.449718081,0.0,0.0,-0.0],
[-0.040483241,0.026707528,-0.0,-0.06895154,0.0,0.0,-0.0,-0.242701233,-0.121157032,-0.0,-0.4497175,0.0,0.0,-0.0],
[-0.042653247,0.028169784,-0.0,-0.072748909,0.0,0.0,-0.0,-0.242701477,-0.121157204,-0.0,-0.449716919,0.0,0.0,-0.0],
[-0.04484618,0.029656156,-0.0,-0.076614934,0.0,0.0,-0.0,-0.242701755,-0.121157401,-0.0,-0.449716258,0.0,0.0,-0.0],
[-0.047039112,0.031142528,-0.0,-0.08048096,0.0,0.0,-0.0,-0.242702032,-0.121157598,-0.0,-0.449715598,0.0,0.0,-0.0],
[-0.049225679,0.032627395,-0.0,-0.084344982,0.0,0.0,-0.0,-0.242702319,-0.121157801,-0.0,-0.449714914,0.0,0.0,-0.0],
[-0.051399515,0.034109252,-0.0,-0.088205,0.0,0.0,-0.0,-0.242702625,-0.121158017,-0.0,-0.449714186,0.0,0.0,-0.0],
[-0.053573351,0.035591109,-0.0,-0.092065017,0.0,0.0,-0.0,-0.242702931,-0.121158234,-0.0,-0.449713458,0.0,0.0,-0.0],
[-0.05570709,0.037050893,-0.0,-0.095871016,0.0,0.0,-0.0,-0.242703251,-0.12115846,-0.0,-0.449712697,0.0,0.0,-0.0],
[-0.05782078,0.03849964,-0.0,-0.099650005,0.0,0.0,-0.0,-0.242703577,-0.121158691,-0.0,-0.449711919,0.0,0.0,-0.0],
[-0.05993447,0.039948387,-0.0,-0.103428994,0.0,0.0,-0.0,-0.242703904,-0.121158923,-0.0,-0.449711141,0.0,0.0,-0.0],
[-0.061949178,0.041336397,-0.0,-0.107054098,0.0,0.0,-0.0,-0.242704242,-0.121159162,-0.0,-0.449710336,0.0,0.0,-0.0],
[-0.063963887,0.042724406,-0.0,-0.110679201,0.0,0.0,-0.0,-0.24270458,-0.121159402,-0.0,-0.449709531,0.0,0.0,-0.0],
[-0.065933792,0.044083598,-0.0,-0.114230303,0.0,0.0,-0.0,-0.242704848,-0.121159604,-0.0,-0.449708593,0.0,0.0,-0.0],
[-0.06781409,0.045385154,-0.0,-0.117633399,0.0,0.0,-0.0,-0.242704975,-0.121159733,-0.0,-0.449707388,0.0,0.0,-0.0],
[-0.069694388,0.046686711,-0.0,-0.121036496,0.0,0.0,-0.0,-0.242705102,-0.121159861,-0.0,-0.449706183,0.0,0.0,-0.0],
[-0.071464506,0.047915398,-0.0,-0.124251073,0.0,0.0,-0.0,-0.242701682,-0.121158125,-0.0,-0.449698371,0.0,0.0,-0.0],
[-0.073179534,0.049107651,-0.0,-0.127371389,0.0,0.0,-0.0,-0.24269649,-0.121155457,-0.0,-0.449687256,0.0,0.0,-0.0],
[-0.074894561,0.050299904,-0.0,-0.130491706,0.0,0.0,-0.0,-0.242691297,-0.121152789,-0.0,-0.449676141,0.0,0.0,-0.0],
[-0.076419172,0.051363822,-0.0,-0.133278431,0.0,0.0,-0.0,-0.242666967,-0.121140064,-0.0,-0.449629311,0.0,0.0,-0.0],
[-0.077943783,0.05242774,-0.0,-0.136065157,0.0,0.0,-0.0,-0.242642636,-0.12112734,-0.0,-0.44958248,0.0,0.0,-0.0],
[-0.079398826,0.053444126,-0.0,-0.138727934,0.0,0.0,-0.0,-0.242604804,-0.121107523,-0.0,-0.449510428,0.0,0.0,-0.0],
[-0.080714734,0.054365449,-0.0,-0.141142811,0.0,0.0,-0.0,-0.242539967,-0.12107352,-0.0,-0.449387931,0.0,0.0,-0.0],
[-0.082030643,0.055286771,-0.0,-0.143557689,0.0,0.0,-0.0,-0.242475131,-0.121039517,-0.0,-0.449265435,0.0,0.0,-0.0],
[-0.083200578,0.056107336,-0.0,-0.145709238,0.0,0.0,-0.0,-0.242364881,-0.120981667,-0.0,-0.449058046,0.0,0.0,-0.0],
[-0.084297527,0.056877522,-0.0,-0.147729121,0.0,0.0,-0.0,-0.242231924,-0.120911893,-0.0,-0.448808211,0.0,0.0,-0.0],
[-0.085394476,0.057647709,-0.0,-0.149749004,0.0,0.0,-0.0,-0.242098967,-0.120842119,-0.0,-0.448558376,0.0,0.0,-0.0],
[-0.086271424,0.058264879,-0.0,-0.151368367,0.0,0.0,-0.0,-0.241865268,-0.120719469,-0.0,-0.448120082,0.0,0.0,-0.0],
[-0.087148373,0.05888205,-0.0,-0.152987729,0.0,0.0,-0.0,-0.241631569,-0.120596819,-0.0,-0.447681787,0.0,0.0,-0.0],
[-0.087955123,0.059450119,-0.0,-0.154478436,0.0,0.0,-0.0,-0.241352134,-0.120450182,-0.0,-0.447157864,0.0,0.0,-0.0],
[-0.088621474,0.059919986,-0.0,-0.155711831,0.0,0.0,-0.0,-0.240981226,-0.120255568,-0.0,-0.446462681,0.0,0.0,-0.0],
[-0.089287826,0.060389853,-0.0,-0.156945226,0.0,0.0,-0.0,-0.240610319,-0.120060954,-0.0,-0.445767498,0.0,0.0,-0.0],
[-0.08982785,0.060771001,-0.0,-0.157946007,0.0,0.0,-0.0,-0.240121937,-0.119804783,-0.0,-0.444852162,0.0,0.0,-0.0],
[-0.09030471,0.061107789,-0.0,-0.158830481,0.0,0.0,-0.0,-0.239574818,-0.119517833,-0.0,-0.44382675,0.0,0.0,-0.0],
[-0.09078157,0.061444577,-0.0,-0.159714956,0.0,0.0,-0.0,-0.239027699,-0.119230883,-0.0,-0.442801339,0.0,0.0,-0.0],
[-0.091100858,0.061670386,-0.0,-0.16030835,0.0,0.0,-0.0,-0.238268526,-0.118832949,-0.0,-0.441378061,0.0,0.0,-0.0],
[-0.091420146,0.061896195,-0.0,-0.160901745,0.0,0.0,-0.0,-0.237509352,-0.118435015,-0.0,-0.439954784,0.0,0.0,-0.0],
[-0.091698371,0.062093021,-0.0,-0.161419111,0.0,0.0,-0.0,-0.23667019,-0.117995285,-0.0,-0.438381209,0.0,0.0,-0.0],
[-0.091894472,0.062231882,-0.0,-0.161784421,0.0,0.0,-0.0,-0.235671049,-0.117471964,-0.0,-0.436507036,0.0,0.0,-0.0],
[-0.092090573,0.062370743,-0.0,-0.16214973,0.0,0.0,-0.0,-0.234671908,-0.116948642,-0.0,-0.434632864,0.0,0.0,-0.0],
[-0.092226819,0.062467291,-0.0,-0.16240405,0.0,0.0,-0.0,-0.233499279,-0.116334865,-0.0,-0.43243213,0.0,0.0,-0.0],
[-0.092333137,0.062542682,-0.0,-0.162602874,0.0,0.0,-0.0,-0.232239906,-0.115675861,-0.0,-0.430068114,0.0,0.0,-0.0],
[-0.092439456,0.062618073,-0.0,-0.162801699,0.0,0.0,-0.0,-0.230980533,-0.115016857,-0.0,-0.427704099,0.0,0.0,-0.0],
[-0.092486754,0.062651701,-0.0,-0.162891018,0.0,0.0,-0.0,-0.229447808,-0.114215722,-0.0,-0.424824461,0.0,0.0,-0.0],
[-0.092534053,0.06268533,-0.0,-0.162980337,0.0,0.0,-0.0,-0.227915083,-0.113414587,-0.0,-0.421944823,0.0,0.0,-0.0],
[-0.092570437,0.062711232,-0.0,-0.16304942,0.0,0.0,-0.0,-0.226289078,-0.112565119,-0.0,-0.418888815,0.0,0.0,-0.0],
[-0.092584991,0.062721681,-0.0,-0.163078031,0.0,0.0,-0.0,-0.224476516,-0.111618984,-0.0,-0.415480067,0.0,0.0,-0.0],
[-0.092599546,0.062732131,-0.0,-0.163106643,0.0,0.0,-0.0,-0.222663953,-0.110672848,-0.0,-0.412071319,0.0,0.0,-0.0],
[-0.092605434,0.062736452,-0.0,-0.163119264,0.0,0.0,-0.0,-0.220664591,-0.109630333,-0.0,-0.408308469,0.0,0.0,-0.0],
[-0.09260699,0.062737708,-0.0,-0.16312389,0.0,0.0,-0.0,-0.218571828,-0.108539627,-0.0,-0.404368568,0.0,0.0,-0.0],
[-0.092608546,0.062738964,-0.0,-0.163128516,0.0,0.0,-0.0,-0.216479066,-0.107448921,-0.0,-0.400428667,0.0,0.0,-0.0],
[-0.092608087,0.062738809,-0.0,-0.163129583,0.0,0.0,-0.0,-0.214111342,-0.106217087,-0.0,-0.395966196,0.0,0.0,-0.0],
[-0.092607627,0.062738655,-0.0,-0.163130651,0.0,0.0,-0.0,-0.211743619,-0.104985252,-0.0,-0.391503724,0.0,0.0,-0.0],
[-0.092607155,0.062738495,-0.0,-0.16313175,0.0,0.0,-0.0,-0.209287683,-0.103708429,-0.0,-0.386873201,0.0,0.0,-0.0],
[-0.092606654,0.062738326,-0.0,-0.163132913,0.0,0.0,-0.0,-0.206655319,-0.10234163,-0.0,-0.381906574,0.0,0.0,-0.0],
[-0.092606154,0.062738156,-0.0,-0.163134075,0.0,0.0,-0.0,-0.204022956,-0.100974831,-0.0,-0.376939948,0.0,0.0,-0.0],
[-0.092605595,0.062737963,-0.0,-0.163135368,0.0,0.0,-0.0,-0.201224035,-0.099523757,-0.0,-0.371655644,0.0,0.0,-0.0],
[-0.092605007,0.062737758,-0.0,-0.163136725,0.0,0.0,-0.0,-0.198341834,-0.098030547,-0.0,-0.3662125,0.0,0.0,-0.0],
[-0.092604419,0.062737553,-0.0,-0.163138083,0.0,0.0,-0.0,-0.195459634,-0.096537336,-0.0,-0.360769357,0.0,0.0,-0.0],
[-0.092603725,0.062737282,-0.0,-0.163139354,0.0,0.0,-0.0,-0.192346621,-0.094928502,-0.0,-0.354885232,0.0,0.0,-0.0],
[-0.092603031,0.062737012,-0.0,-0.163140624,0.0,0.0,-0.0,-0.189233608,-0.093319669,-0.0,-0.349001106,0.0,0.0,-0.0],
[-0.09260127,0.062735987,-0.0,-0.163139932,0.0,0.0,-0.0,-0.186051146,-0.091676492,-0.0,-0.342984391,0.0,0.0,-0.0],
[-0.092597374,0.062733454,-0.0,-0.163135315,0.0,0.0,-0.0,-0.182729786,-0.089964629,-0.0,-0.336702496,0.0,0.0,-0.0],
[-0.092593477,0.06273092,-0.0,-0.163130698,0.0,0.0,-0.0,-0.179408427,-0.088252765,-0.0,-0.330420602,0.0,0.0,-0.0],
[-0.092581286,0.06272251,-0.0,-0.16311066,0.0,0.0,-0.0,-0.175965173,-0.086481661,-0.0,-0.323906782,0.0,0.0,-0.0],
[-0.092564947,0.062711161,-0.0,-0.163082912,0.0,0.0,-0.0,-0.172460972,-0.084680937,-0.0,-0.317276999,0.0,0.0,-0.0],
[-0.092548609,0.062699813,-0.0,-0.163055164,0.0,0.0,-0.0,-0.168956771,-0.082880213,-0.0,-0.310647216,0.0,0.0,-0.0],
[-0.092505403,0.062669429,-0.0,-0.162977399,0.0,0.0,-0.0,-0.165297788,-0.081006099,-0.0,-0.303725228,0.0,0.0,-0.0],
[-0.092462198,0.062639045,-0.0,-0.162899635,0.0,0.0,-0.0,-0.161638805,-0.079131986,-0.0,-0.296803241,0.0,0.0,-0.0],
[-0.092403885,0.062597961,-0.0,-0.162793748,0.0,0.0,-0.0,-0.157938279,-0.077238913,-0.0,-0.289804044,0.0,0.0,-0.0],
[-0.092315356,0.062535478,-0.0,-0.162631616,0.0,0.0,-0.0,-0.154154666,-0.075307922,-0.0,-0.282650429,0.0,0.0,-0.0],
[-0.092226827,0.062472995,-0.0,-0.162469484,0.0,0.0,-0.0,-0.150371054,-0.073376931,-0.0,-0.275496814,0.0,0.0,-0.0],
[-0.092093802,0.062379025,-0.0,-0.16222459,0.0,0.0,-0.0,-0.146525561,-0.071419549,-0.0,-0.26823177,0.0,0.0,-0.0],
[-0.09193853,0.062269312,-0.0,-0.161938315,0.0,0.0,-0.0,-0.142649127,-0.069448972,-0.0,-0.260911012,0.0,0.0,-0.0],
[-0.091783257,0.062159599,-0.0,-0.16165204,0.0,0.0,-0.0,-0.138772693,-0.067478394,-0.0,-0.253590254,0.0,0.0,-0.0],
[-0.091537891,0.061986194,-0.0,-0.161198195,0.0,0.0,-0.0,-0.134836562,-0.065486093,-0.0,-0.246169527,0.0,0.0,-0.0],
[-0.091292526,0.06181279,-0.0,-0.16074435,0.0,0.0,-0.0,-0.13090043,-0.063493791,-0.0,-0.2387488,0.0,0.0,-0.0],
[-0.091008975,0.06161244,-0.0,-0.160219703,0.0,0.0,-0.0,-0.126955661,-0.061500259,-0.0,-0.231317849,0.0,0.0,-0.0],
[-0.090649054,0.061358198,-0.0,-0.159553449,0.0,0.0,-0.0,-0.122993616,-0.059504267,-0.0,-0.223866449,0.0,0.0,-0.0],
[-0.090289132,0.061103956,-0.0,-0.158887196,0.0,0.0,-0.0,-0.119031572,-0.057508275,-0.0,-0.216415049,0.0,0.0,-0.0],
[-0.089838408,0.060785775,-0.0,-0.158052993,0.0,0.0,-0.0,-0.115075134,-0.055521888,-0.0,-0.208989656,0.0,0.0,-0.0],
[-0.089342283,0.060435625,-0.0,-0.157134816,0.0,0.0,-0.0,-0.1111215,-0.053540303,-0.0,-0.201577268,0.0,0.0,-0.0],
[-0.088846157,0.060085474,-0.0,-0.156216639,0.0,0.0,-0.0,-0.107167866,-0.051558719,-0.0,-0.19416488,0.0,0.0,-0.0],
[-0.088198796,0.059629153,-0.0,-0.155019711,0.0,0.0,-0.0,-0.103257029,-0.049609387,-0.0,-0.186860576,0.0,0.0,-0.0],
[-0.087551435,0.059172832,-0.0,-0.153822783,0.0,0.0,-0.0,-0.099346192,-0.047660056,-0.0,-0.179556272,0.0,0.0,-0.0],
[-0.08685076,0.058679236,-0.0,-0.152528057,0.0,0.0,-0.0,-0.095460973,-0.045727251,-0.0,-0.172310416,0.0,0.0,-0.0],
[-0.086043454,0.058111088,-0.0,-0.151037735,0.0,0.0,-0.0,-0.091626989,-0.043827501,-0.0,-0.165181456,0.0,0.0,-0.0],
[-0.085236149,0.05754294,-0.0,-0.149547413,0.0,0.0,-0.0,-0.087793005,-0.04192775,-0.0,-0.158052496,0.0,0.0,-0.0],
[-0.084320248,0.056899273,-0.0,-0.147859155,0.0,0.0,-0.0,-0.084032462,-0.04007208,-0.0,-0.151083278,0.0,0.0,-0.0],
[-0.083350049,0.056217846,-0.0,-0.146071929,0.0,0.0,-0.0,-0.08030864,-0.038238449,-0.0,-0.14419393,0.0,0.0,-0.0],
[-0.08237985,0.05553642,-0.0,-0.144284703,0.0,0.0,-0.0,-0.076584819,-0.036404819,-0.0,-0.137304583,0.0,0.0,-0.0],
[-0.08124902,0.054744062,-0.0,-0.142207134,0.0,0.0,-0.0,-0.073003276,-0.034652791,-0.0,-0.130714997,0.0,0.0,-0.0],
[-0.08011819,0.053951704,-0.0,-0.140129565,0.0,0.0,-0.0,-0.069421734,-0.032900764,-0.0,-0.124125411,0.0,0.0,-0.0],
[-0.078936129,0.053124281,-0.0,-0.137960396,0.0,0.0,-0.0,-0.065897764,-0.031180659,-0.0,-0.11765407,0.0,0.0,-0.0],
[-0.077651606,0.052226727,-0.0,-0.135608028,0.0,0.0,-0.0,-0.062488939,-0.029524397,-0.0,-0.111419218,0.0,0.0,-0.0],
[-0.076367083,0.051329173,-0.0,-0.13325566,0.0,0.0,-0.0,-0.059080115,-0.027868136,-0.0,-0.105184366,0.0,0.0,-0.0],
[-0.074987498,0.050367296,-0.0,-0.130735711,0.0,0.0,-0.0,-0.055805256,-0.026284114,-0.0,-0.099218556,0.0,0.0,-0.0],
[-0.073560382,0.049373257,-0.0,-0.128131971,0.0,0.0,-0.0,-0.05259738,-0.024736213,-0.0,-0.093387267,0.0,0.0,-0.0],
[-0.072133266,0.048379219,-0.0,-0.125528231,0.0,0.0,-0.0,-0.049389504,-0.023188311,-0.0,-0.087555979,0.0,0.0,-0.0],
[-0.070578304,0.047299965,-0.0,-0.122703302,0.0,0.0,-0.0,-0.046408019,-0.021759559,-0.0,-0.082170072,0.0,0.0,-0.0],
[-0.069023341,0.046220711,-0.0,-0.119878373,0.0,0.0,-0.0,-0.043426533,-0.020330807,-0.0,-0.076784165,0.0,0.0,-0.0],
[-0.06743173,0.045117522,-0.0,-0.116991648,0.0,0.0,-0.0,-0.040527856,-0.018944695,-0.0,-0.071558059,0.0,0.0,-0.0],
[-0.065766819,0.043966464,-0.0,-0.113981329,0.0,0.0,-0.0,-0.037794798,-0.017643861,-0.0,-0.066651558,0.0,0.0,-0.0],
[-0.064101907,0.042815405,-0.0,-0.110971011,0.0,0.0,-0.0,-0.035061739,-0.016343028,-0.0,-0.061745056,0.0,0.0,-0.0],
[-0.062377395,0.041626564,-0.0,-0.107863943,0.0,0.0,-0.0,-0.032506285,-0.015131842,-0.0,-0.057175176,0.0,0.0,-0.0],
[-0.060623083,0.040418831,-0.0,-0.1047085,0.0,0.0,-0.0,-0.030039633,-0.013965479,-0.0,-0.052773607,0.0,0.0,-0.0],
[-0.05886877,0.039211099,-0.0,-0.101553057,0.0,0.0,-0.0,-0.02757298,-0.012799116,-0.0,-0.048372039,0.0,0.0,-0.0],
[-0.057047756,0.037963125,-0.0,-0.09829606,0.0,0.0,-0.0,-0.025385984,-0.011771376,-0.0,-0.044491776,0.0,0.0,-0.0],
[-0.055226742,0.036715151,-0.0,-0.095039063,0.0,0.0,-0.0,-0.023198989,-0.010743636,-0.0,-0.040611514,0.0,0.0,-0.0],
[-0.053391589,0.035459526,-0.0,-0.091763498,0.0,0.0,-0.0,-0.021107827,-0.00976263,-0.0,-0.03690722,0.0,0.0,-0.0],
[-0.051528159,0.034188599,-0.0,-0.088450796,0.0,0.0,-0.0,-0.019208332,-0.008875091,-0.0,-0.033554861,0.0,0.0,-0.0],
[-0.049664728,0.032917671,-0.0,-0.085138095,0.0,0.0,-0.0,-0.017308838,-0.007987553,-0.0,-0.030202502,0.0,0.0,-0.0],
[-0.047790049,0.03164332,-0.0,-0.08181931,0.0,0.0,-0.0,-0.015602194,-0.007192711,-0.0,-0.027199529,0.0,0.0,-0.0],
[-0.045909745,0.030367258,-0.0,-0.078497482,0.0,0.0,-0.0,-0.013991976,-0.006444216,-0.0,-0.024371249,0.0,0.0,-0.0],
[-0.044029441,0.029091196,-0.0,-0.075175654,0.0,0.0,-0.0,-0.012381757,-0.005695721,-0.0,-0.021542969,0.0,0.0,-0.0],
[-0.04215831,0.027827836,-0.0,-0.071891348,0.0,0.0,-0.0,-0.011055869,-0.005082193,-0.0,-0.019223863,0.0,0.0,-0.0],
[-0.040287178,0.026564477,-0.0,-0.068607041,0.0,0.0,-0.0,-0.009729981,-0.004468665,-0.0,-0.016904757,0.0,0.0,-0.0],
[-0.038427793,0.025311182,-0.0,-0.065350396,0.0,0.0,-0.0,-0.008494778,-0.003897732,-0.0,-0.014746472,0.0,0.0,-0.0],
[-0.036591901,0.024078015,-0.0,-0.062149076,0.0,0.0,-0.0,-0.007440944,-0.003411991,-0.0,-0.012909829,0.0,0.0,-0.0],
[-0.03475601,0.022844848,-0.0,-0.058947755,0.0,0.0,-0.0,-0.006387111,-0.002926249,-0.0,-0.011073185,0.0,0.0,-0.0],
[-0.03296061,0.021642971,-0.0,-0.055830587,0.0,0.0,-0.0,-0.005501192,-0.002518707,-0.0,-0.009531975,0.0,0.0,-0.0],
[-0.031185456,0.020456739,-0.0,-0.052755495,0.0,0.0,-0.0,-0.004699231,-0.002150264,-0.0,-0.008138482,0.0,0.0,-0.0],
[-0.029410301,0.019270507,-0.0,-0.049680403,0.0,0.0,-0.0,-0.00389727,-0.001781821,-0.0,-0.00674499,0.0,0.0,-0.0],
[-0.027720198,0.018146815,-0.0,-0.046771563,0.0,0.0,-0.0,-0.003318562,-0.001516655,-0.0,-0.005741875,0.0,0.0,-0.0],
[-0.026030095,0.017023124,-0.0,-0.043862723,0.0,0.0,-0.0,-0.002739854,-0.001251488,-0.0,-0.004738759,0.0,0.0,-0.0],
[-0.024375837,0.015924975,-0.0,-0.041021253,0.0,0.0,-0.0,-0.002223122,-0.001014847,-0.0,-0.003843516,0.0,0.0,-0.0],
[-0.02279327,0.014877913,-0.0,-0.038314523,0.0,0.0,-0.0,-0.001830341,-0.000835259,-0.0,-0.003164019,0.0,0.0,-0.0],
[-0.021210702,0.013830851,-0.0,-0.035607793,0.0,0.0,-0.0,-0.001437561,-0.000655671,-0.0,-0.002484521,0.0,0.0,-0.0],
[-0.01971319,0.012843027,-0.0,-0.033056245,0.0,0.0,-0.0,-0.001141454,-0.000520412,-0.0,-0.001972701,0.0,0.0,-0.0],
[-0.018258206,0.011884823,-0.0,-0.030582288,0.0,0.0,-0.0,-0.000893682,-0.000407318,-0.0,-0.001544721,0.0,0.0,-0.0],
[-0.016803221,0.010926619,-0.0,-0.02810833,0.0,0.0,-0.0,-0.000645911,-0.000294223,-0.0,-0.001116741,0.0,0.0,-0.0],
[-0.015492499,0.010067122,-0.0,-0.025892245,0.0,0.0,-0.0,-0.000504766,-0.000229884,-0.0,-0.00087307,0.0,0.0,-0.0],
[-0.014181778,0.009207626,-0.0,-0.02367616,0.0,0.0,-0.0,-0.000363621,-0.000165544,-0.0,-0.000629398,0.0,0.0,-0.0],
[-0.012923487,0.008383502,-0.0,-0.021551987,0.0,0.0,-0.0,-0.000246521,-0.000112176,-0.0,-0.000427242,0.0,0.0,-0.0],
[-0.011770059,0.007630124,-0.0,-0.019611638,0.0,0.0,-0.0,-0.00017751,-8.0748e-05,-0.0,-0.000308119,0.0,0.0,-0.0],
[-0.01061663,0.006876745,-0.0,-0.017671289,0.0,0.0,-0.0,-0.000108499,-4.932e-05,-0.0,-0.000188996,0.0,0.0,-0.0],
[-0.009573643,0.006197011,-0.0,-0.015921701,0.0,0.0,-0.0,-6.8096e-05,-3.0926e-05,-0.0,-0.000119206,0.0,0.0,-0.0],
[-0.008585877,0.005554101,-0.0,-0.014267495,0.0,0.0,-0.0,-4.1996e-05,-1.905e-05,-0.0,-7.4081e-05,0.0,0.0,-0.0],
[-0.00759811,0.00491119,-0.0,-0.012613289,0.0,0.0,-0.0,-1.5896e-05,-7.173e-06,-0.0,-2.8957e-05,0.0,0.0,-0.0],
[-0.006779129,0.004379767,-0.0,-0.011247113,0.0,0.0,-0.0,-1.0069e-05,-4.526e-06,-0.0,-1.877e-05,0.0,0.0,-0.0],
[-0.005960148,0.003848344,-0.0,-0.009880938,0.0,0.0,-0.0,-4.243e-06,-1.88e-06,-0.0,-8.583e-06,0.0,0.0,-0.0],
[-0.005196497,0.00335319,-0.0,-0.008608269,0.0,0.0,-0.0,-2.94e-07,-8.8e-08,-0.0,-1.631e-06,0.0,0.0,-0.0],
[-0.004543508,0.002930576,-0.0,-0.007522614,0.0,0.0,-0.0,-9.9e-08,-5e-09,-0.0,-1.148e-06,0.0,0.0,-0.0],
[-0.003890519,0.002507963,-0.0,-0.006436959,0.0,0.0,-0.0,9.5e-08,-0.0,-0.0,-6.65e-07,0.0,0.0,-0.0],
[-0.003341952,0.002153392,-0.0,-0.005526433,0.0,0.0,-0.0,1.4e-07,-0.0,-0.0,-4.41e-07,0.0,0.0,-0.0],
[-0.002845596,0.001832842,-0.0,-0.00470347,0.0,0.0,-0.0,1.1e-07,-0.0,-0.0,-3.46e-07,0.0,0.0,-0.0],
[-0.00234924,0.001512293,-0.0,-0.003880507,0.0,0.0,-0.0,8e-08,-0.0,-0.0,-2.51e-07,0.0,0.0,-0.0],
[-0.001992971,0.001282613,-0.0,-0.003291131,0.0,0.0,-0.0,5e-08,-0.0,-0.0,-1.57e-07,0.0,0.0,-0.0],
[-0.001636701,0.001052934,-0.0,-0.002701756,0.0,0.0,-0.0,2e-08,-0.0,-0.0,-6.3e-08,0.0,0.0,-0.0],
[-0.001319274,0.000848375,-0.0,-0.002176809,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.00107953,0.000694056,-0.0,-0.001780721,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000839786,0.000539737,-0.0,-0.001384634,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000660608,0.000424476,-0.0,-0.001088859,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000511713,0.000328745,-0.0,-0.000843242,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000362819,0.000233014,-0.0,-0.000597624,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000280342,0.000180031,-0.0,-0.000461723,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000197866,0.000127048,-0.0,-0.000325822,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-0.000130115,8.3529e-05,-0.0,-0.000214201,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-9.1816e-05,5.8939e-05,-0.0,-0.000151141,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-5.3516e-05,3.4349e-05,-0.0,-8.808e-05,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-3.2049e-05,2.0569e-05,-0.0,-5.274e-05,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-1.8998e-05,1.2192e-05,-0.0,-3.1261e-05,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-5.947e-06,3.816e-06,-0.0,-9.781e-06,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-3.728e-06,2.392e-06,-0.0,-6.131e-06,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-1.509e-06,9.68e-07,-0.0,-2.481e-06,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-2.6e-08,1.6e-08,-0.0,-4.1e-08,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-1.5e-08,9e-09,-0.0,-2.4e-08,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[-4e-09,2e-09,-0.0,-6e-09,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0],
[0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0,0.0,-0.0,-0.0,0.0,0.0,0.0,-0.0]
]},
"smoke":{"format":"x2-relay-motion-v1","id":"smoke","title":"小幅试跑 · 单臂依次抬起","fps":50,"joint_names":["left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_yaw_joint","left_wrist_pitch_joint","left_wrist_roll_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_yaw_joint","right_wrist_pitch_joint","right_wrist_roll_joint"],"reference_rad":[0.0,0.12,0.0,-0.27,0.0,0.0,0.0,0.0,-0.12,0.0,-0.27,0.0,0.0,0.0],"provenance":{"kind":"authored-smoke","summary":"手工编排小幅肩肘往返，只用于初次联调。"},"offsets_rad":[
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-7.386e-06,4.7e-06,0.0,-8.729e-06,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-5.7392e-05,3.6522e-05,0.0,-6.7827e-05,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000188057,0.000119673,0.0,-0.000222249,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000432606,0.000275295,0.0,-0.000511262,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.000819647,0.000521593,0.0,-0.000968673,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.001373368,0.000873961,0.0,-0.001623071,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.002113738,0.001345106,0.0,-0.002498054,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.003056707,0.001945177,0.0,-0.003612472,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.004214399,0.002681891,0.0,-0.004980654,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.005595317,0.003560656,0.0,-0.006612647,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.007204536,0.004584705,0.0,-0.008514452,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.009043906,0.005755213,0.0,-0.010688252,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.011112247,0.00707143,0.0,-0.013132655,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.013405551,0.008530805,0.0,-0.015842923,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.015917177,0.010129113,0.0,-0.01881121,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.018638054,0.01186058,0.0,-0.022026792,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.021556876,0.013718012,0.0,-0.025476307,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.024660299,0.015692917,0.0,-0.029143989,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.027933145,0.017775638,0.0,-0.033011899,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.031358598,0.019955471,0.0,-0.037060161,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.0349184,0.0222208,0.0,-0.0412672,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.038593054,0.024559216,0.0,-0.045609973,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.04236202,0.026957649,0.0,-0.050064206,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.046203913,0.02940249,0.0,-0.054604625,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.050096704,0.031879721,0.0,-0.059205196,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.054017917,0.034375038,0.0,-0.063839356,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.057944825,0.03687398,0.0,-0.068480248,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.061854657,0.039362054,0.0,-0.073100958,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.065724785,0.041824863,0.0,-0.077674746,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.069532933,0.04424823,0.0,-0.082175284,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.073257368,0.046618325,0.0,-0.086576889,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.076877103,0.048921793,0.0,-0.090854758,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.080372095,0.051145879,0.0,-0.094985203,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.083723441,0.053278553,0.0,-0.098945885,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.08691358,0.055308642,0.0,-0.102716049,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.089926489,0.057225948,0.0,-0.10627676,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.092747884,0.059021381,0.0,-0.109611135,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.095365414,0.060687082,0.0,-0.11270458,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.097768866,0.062216551,0.0,-0.115545023,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.099950359,0.063604774,0.0,-0.118123151,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.101904543,0.064848346,0.0,-0.120432642,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.1036288,0.0659456,0.0,-0.1224704,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.10512344,0.066896735,0.0,-0.124236793,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.106391901,0.067703937,0.0,-0.125735883,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.107440947,0.068371512,0.0,-0.126975665,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.108280867,0.068906006,0.0,-0.127968297,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.108925673,0.069316337,0.0,-0.12873034,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109393298,0.069613917,0.0,-0.129282988,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109705798,0.06981278,0.0,-0.129652306,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109889545,0.06992971,0.0,-0.129869462,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109975431,0.069984365,0.0,-0.129970964,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109999063,0.069999404,0.0,-0.129998893,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.11,0.07,0.0,-0.13,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[-0.109993567,0.069995907,0.0,-0.129992398,0.0,0.0,0.0,-6.433e-06,-4.093e-06,0.0,-7.602e-06,0.0,0.0,0.0],
[-0.109949951,0.06996815,0.0,-0.129940851,0.0,0.0,0.0,-5.0049e-05,-3.185e-05,0.0,-5.9149e-05,0.0,0.0,0.0],
[-0.109835774,0.069895493,0.0,-0.129805915,0.0,0.0,0.0,-0.000164226,-0.000104507,0.0,-0.000194085,0.0,0.0,0.0],
[-0.109621677,0.069759249,0.0,-0.129552892,0.0,0.0,0.0,-0.000378323,-0.000240751,0.0,-0.000447108,0.0,0.0,0.0],
[-0.109282153,0.069543188,0.0,-0.129151635,0.0,0.0,0.0,-0.000717847,-0.000456812,0.0,-0.000848365,0.0,0.0,0.0],
[-0.108795392,0.069233432,0.0,-0.128576373,0.0,0.0,0.0,-0.001204608,-0.000766568,0.0,-0.001423627,0.0,0.0,0.0],
[-0.108143129,0.068818355,0.0,-0.127805516,0.0,0.0,0.0,-0.001856871,-0.001181645,0.0,-0.002194484,0.0,0.0,0.0],
[-0.107310477,0.068288485,0.0,-0.126821473,0.0,0.0,0.0,-0.002689523,-0.001711515,0.0,-0.003178527,0.0,0.0,0.0],
[-0.10628578,0.067636405,0.0,-0.125610467,0.0,0.0,0.0,-0.00371422,-0.002363595,0.0,-0.004389533,0.0,0.0,0.0],
[-0.105060447,0.066856648,0.0,-0.124162346,0.0,0.0,0.0,-0.004939553,-0.003143352,0.0,-0.005837654,0.0,0.0,0.0],
[-0.1036288,0.0659456,0.0,-0.1224704,0.0,0.0,0.0,-0.0063712,-0.0040544,0.0,-0.0075296,0.0,0.0,0.0],
[-0.101987915,0.064901401,0.0,-0.120531172,0.0,0.0,0.0,-0.008012085,-0.005098599,0.0,-0.009468828,0.0,0.0,0.0],
[-0.100137464,0.063723841,0.0,-0.118344276,0.0,0.0,0.0,-0.009862536,-0.006276159,0.0,-0.011655724,0.0,0.0,0.0],
[-0.098079559,0.062414265,0.0,-0.115912206,0.0,0.0,0.0,-0.011920441,-0.007585735,0.0,-0.014087794,0.0,0.0,0.0],
[-0.095818592,0.060975467,0.0,-0.113240154,0.0,0.0,0.0,-0.014181408,-0.009024533,0.0,-0.016759846,0.0,0.0,0.0],
[-0.093361081,0.059411597,0.0,-0.110335823,0.0,0.0,0.0,-0.016638919,-0.010588403,0.0,-0.019664177,0.0,0.0,0.0],
[-0.09071551,0.057728052,0.0,-0.107209239,0.0,0.0,0.0,-0.01928449,-0.012271948,0.0,-0.022790761,0.0,0.0,0.0],
[-0.087892175,0.055931384,0.0,-0.10387257,0.0,0.0,0.0,-0.022107825,-0.014068616,0.0,-0.02612743,0.0,0.0,0.0],
[-0.084903022,0.054029196,0.0,-0.100339935,0.0,0.0,0.0,-0.025096978,-0.015970804,0.0,-0.029660065,0.0,0.0,0.0],
[-0.081761492,0.05203004,0.0,-0.096627217,0.0,0.0,0.0,-0.028238508,-0.01796996,0.0,-0.033372783,0.0,0.0,0.0],
[-0.078482365,0.049943323,0.0,-0.092751885,0.0,0.0,0.0,-0.031517635,-0.020056677,0.0,-0.037248115,0.0,0.0,0.0],
[-0.0750816,0.0477792,0.0,-0.0887328,0.0,0.0,0.0,-0.0349184,-0.0222208,0.0,-0.0412672,0.0,0.0,0.0],
[-0.07157618,0.045548478,0.0,-0.084590031,0.0,0.0,0.0,-0.03842382,-0.024451522,0.0,-0.045409969,0.0,0.0,0.0],
[-0.067983953,0.043262516,0.0,-0.080344672,0.0,0.0,0.0,-0.042016047,-0.026737484,0.0,-0.049655328,0.0,0.0,0.0],
[-0.064323475,0.040933121,0.0,-0.076018652,0.0,0.0,0.0,-0.045676525,-0.029066879,0.0,-0.053981348,0.0,0.0,0.0],
[-0.060613853,0.038572452,0.0,-0.071634553,0.0,0.0,0.0,-0.049386147,-0.031427548,0.0,-0.058365447,0.0,0.0,0.0],
[-0.056874587,0.036192919,0.0,-0.067215421,0.0,0.0,0.0,-0.053125413,-0.033807081,0.0,-0.062784579,0.0,0.0,0.0],
[-0.053125413,0.033807081,0.0,-0.062784579,0.0,0.0,0.0,-0.056874587,-0.036192919,0.0,-0.067215421,0.0,0.0,0.0],
[-0.049386147,0.031427548,0.0,-0.058365447,0.0,0.0,0.0,-0.060613853,-0.038572452,0.0,-0.071634553,0.0,0.0,0.0],
[-0.045676525,0.029066879,0.0,-0.053981348,0.0,0.0,0.0,-0.064323475,-0.040933121,0.0,-0.076018652,0.0,0.0,0.0],
[-0.042016047,0.026737484,0.0,-0.049655328,0.0,0.0,0.0,-0.067983953,-0.043262516,0.0,-0.080344672,0.0,0.0,0.0],
[-0.03842382,0.024451522,0.0,-0.045409969,0.0,0.0,0.0,-0.07157618,-0.045548478,0.0,-0.084590031,0.0,0.0,0.0],
[-0.0349184,0.0222208,0.0,-0.0412672,0.0,0.0,0.0,-0.0750816,-0.0477792,0.0,-0.0887328,0.0,0.0,0.0],
[-0.031517635,0.020056677,0.0,-0.037248115,0.0,0.0,0.0,-0.078482365,-0.049943323,0.0,-0.092751885,0.0,0.0,0.0],
[-0.028238508,0.01796996,0.0,-0.033372783,0.0,0.0,0.0,-0.081761492,-0.05203004,0.0,-0.096627217,0.0,0.0,0.0],
[-0.025096978,0.015970804,0.0,-0.029660065,0.0,0.0,0.0,-0.084903022,-0.054029196,0.0,-0.100339935,0.0,0.0,0.0],
[-0.022107825,0.014068616,0.0,-0.02612743,0.0,0.0,0.0,-0.087892175,-0.055931384,0.0,-0.10387257,0.0,0.0,0.0],
[-0.01928449,0.012271948,0.0,-0.022790761,0.0,0.0,0.0,-0.09071551,-0.057728052,0.0,-0.107209239,0.0,0.0,0.0],
[-0.016638919,0.010588403,0.0,-0.019664177,0.0,0.0,0.0,-0.093361081,-0.059411597,0.0,-0.110335823,0.0,0.0,0.0],
[-0.014181408,0.009024533,0.0,-0.016759846,0.0,0.0,0.0,-0.095818592,-0.060975467,0.0,-0.113240154,0.0,0.0,0.0],
[-0.011920441,0.007585735,0.0,-0.014087794,0.0,0.0,0.0,-0.098079559,-0.062414265,0.0,-0.115912206,0.0,0.0,0.0],
[-0.009862536,0.006276159,0.0,-0.011655724,0.0,0.0,0.0,-0.100137464,-0.063723841,0.0,-0.118344276,0.0,0.0,0.0],
[-0.008012085,0.005098599,0.0,-0.009468828,0.0,0.0,0.0,-0.101987915,-0.064901401,0.0,-0.120531172,0.0,0.0,0.0],
[-0.0063712,0.0040544,0.0,-0.0075296,0.0,0.0,0.0,-0.1036288,-0.0659456,0.0,-0.1224704,0.0,0.0,0.0],
[-0.004939553,0.003143352,0.0,-0.005837654,0.0,0.0,0.0,-0.105060447,-0.066856648,0.0,-0.124162346,0.0,0.0,0.0],
[-0.00371422,0.002363595,0.0,-0.004389533,0.0,0.0,0.0,-0.10628578,-0.067636405,0.0,-0.125610467,0.0,0.0,0.0],
[-0.002689523,0.001711515,0.0,-0.003178527,0.0,0.0,0.0,-0.107310477,-0.068288485,0.0,-0.126821473,0.0,0.0,0.0],
[-0.001856871,0.001181645,0.0,-0.002194484,0.0,0.0,0.0,-0.108143129,-0.068818355,0.0,-0.127805516,0.0,0.0,0.0],
[-0.001204608,0.000766568,0.0,-0.001423627,0.0,0.0,0.0,-0.108795392,-0.069233432,0.0,-0.128576373,0.0,0.0,0.0],
[-0.000717847,0.000456812,0.0,-0.000848365,0.0,0.0,0.0,-0.109282153,-0.069543188,0.0,-0.129151635,0.0,0.0,0.0],
[-0.000378323,0.000240751,0.0,-0.000447108,0.0,0.0,0.0,-0.109621677,-0.069759249,0.0,-0.129552892,0.0,0.0,0.0],
[-0.000164226,0.000104507,0.0,-0.000194085,0.0,0.0,0.0,-0.109835774,-0.069895493,0.0,-0.129805915,0.0,0.0,0.0],
[-5.0049e-05,3.185e-05,0.0,-5.9149e-05,0.0,0.0,0.0,-0.109949951,-0.06996815,0.0,-0.129940851,0.0,0.0,0.0],
[-6.433e-06,4.093e-06,0.0,-7.602e-06,0.0,0.0,0.0,-0.109993567,-0.069995907,0.0,-0.129992398,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.11,-0.07,0.0,-0.13,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.109999115,-0.069999437,0.0,-0.129998954,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.109976764,-0.069985214,0.0,-0.129972539,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.109895479,-0.069933487,0.0,-0.129876476,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.109721443,-0.069822737,0.0,-0.129670796,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.10942522,-0.069634231,0.0,-0.129320715,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.108981577,-0.069351913,0.0,-0.128796409,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.1083693,-0.068962282,0.0,-0.128072809,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.107571016,-0.068454283,0.0,-0.127129383,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.10657301,-0.067819188,0.0,-0.125949921,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.105365047,-0.067050484,0.0,-0.124522328,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.103940188,-0.066143756,0.0,-0.122838404,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.102294613,-0.065096572,0.0,-0.120893634,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.100427436,-0.063908369,0.0,-0.11868697,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.09834053,-0.062580337,0.0,-0.116220626,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.096038339,-0.061115306,0.0,-0.113499855,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.093527703,-0.059517629,0.0,-0.11053274,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.090817678,-0.057793068,0.0,-0.107329983,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.087919349,-0.055948676,0.0,-0.103904685,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.084845655,-0.053992689,0.0,-0.100272138,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.081611206,-0.051934404,0.0,-0.096449607,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.078232104,-0.049784066,0.0,-0.092456123,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.07472576,-0.047552756,0.0,-0.088312262,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.071110714,-0.045252272,0.0,-0.084039935,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.067406455,-0.042895017,0.0,-0.079662174,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.06363324,-0.04049388,0.0,-0.075202921,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.059811915,-0.038062128,0.0,-0.070686808,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.055963729,-0.035613282,0.0,-0.066138952,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.05211016,-0.033161011,0.0,-0.061584734,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.048272729,-0.03071901,0.0,-0.057049589,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.044472824,-0.028300888,0.0,-0.052558792,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.040731514,-0.025920055,0.0,-0.048137244,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.037069373,-0.023589601,0.0,-0.043809259,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.033506297,-0.021322189,0.0,-0.039598351,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.030061323,-0.019129933,0.0,-0.035527018,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.026752449,-0.017024285,0.0,-0.03161653,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.023596454,-0.015015925,0.0,-0.027886718,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.020608716,-0.013114638,0.0,-0.024355755,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.017803033,-0.011329203,0.0,-0.021039948,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.01519144,-0.00966728,0.0,-0.01795352,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.012784029,-0.008135291,0.0,-0.015108398,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.01058877,-0.006738308,0.0,-0.012514001,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.00861133,-0.005479937,0.0,-0.010177026,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.006854888,-0.004362201,0.0,-0.008101231,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.005319961,-0.003385429,0.0,-0.006287226,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.004004218,-0.002548139,0.0,-0.004732257,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.002902302,-0.00184692,0.0,-0.003429994,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.00200565,-0.001276323,0.0,-0.002370314,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.001302308,-0.000828742,0.0,-0.001539092,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000776756,-0.000494299,0.0,-0.000917984,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000409721,-0.000260732,0.0,-0.000484216,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.000178005,-0.000113276,0.0,-0.000210369,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-5.4293e-05,-3.455e-05,0.0,-6.4165e-05,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,-6.984e-06,-4.444e-06,0.0,-8.253e-06,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],
[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
]}
}''')

#!/usr/bin/env python3

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path



def emit(data):
    print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)


def offline(variant: str, model: str, scale: float) -> dict:
    clip=load_builtin(variant)
    targets=target_frames(clip,clip.reference,model,scale)
    return {"hardware_connected":False,"model":model,"clip":clip.id,"title":clip.title,
            "scale":scale,**motion_stats(clip),"source":clip.provenance,
            "reference_peak_rad":round(max(abs(y-x) for frame in targets
                            for x,y in zip(clip.reference,frame)),6)}


def check():
    clips={n:load_builtin(n) for n in MENU}
    repeatable_pair(clips["original"],clips["mirror"])
    for model in MODELS:
        for n in MENU:
            target_frames(clips[n],clips[n].reference,model,1.0)
    emit({"offline":"pass","hardware_connected":False,"active_axes":"shoulder pitch/roll and elbows",
          "models":list(MODELS),"clips":[{"id":n,**motion_stats(c),"source":c.provenance["kind"]}
                                         for n,c in clips.items()]})
    return 0


def with_error_help(fn):
    try:
        return fn()
    except (RelayError, OSError, KeyError, ImportError, RuntimeError) as e:
        print(f"未完成 · {e}",file=sys.stderr,flush=True)
        return 2


def run_probe(args):
    with AimDK(model=args.model,commands=False) as io:
        io.gather(args.timeout)
        snap=io.state()
        data=asdict(snap)
        data["model"]=args.model
        data["joint_order"]=list(JOINTS)
        data["ROS_DOMAIN_ID"]=os.environ.get("ROS_DOMAIN_ID","0 (default)")
        data["topic_types"]=io.topic_types()
        now=time.monotonic()
        data["arm_age_s"]=round(now-data.pop("arm_seen_s"),3) if snap.arm_seen_s else None
        if snap.arm_seen_s == 0:
            data.pop("arm_seen_s",None)
        data["mode_age_s"]=round(now-data.pop("mode_seen_s"),3) if snap.mode_seen_s else None
        if snap.mode_seen_s == 0:
            data.pop("mode_seen_s",None)
        data["read_only"]=True
        data["arm_command_publishers_seen"]=io.other_command_publishers()
        emit(data)
        if args.save:
            args.save.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        return 0 if snap.positions is not None and bool(snap.mode) else 2


def run_play(args, name):
    if not args.live:
        emit(offline(name,args.model,args.scale))
        return 0
    clip=load_builtin(name)
    with AimDK(model=args.model, commands=True, command_qos=args.command_qos) as io:
        io.gather(args.timeout)
        if io.other_command_publishers():
            raise RelayError("Another publisher is active on the upper-body command topic. Close it first.")
        if not io.has_command_reader():
            raise RelayError("No AimDK motion controller subscribing to upper-body commands.")
        print(f"真机准备 · {clip.title} · 幅度 {args.scale:.0%} · 速度 {args.rate:.0%}")
        outcome=run_clip(io,clip,args.model,args.scale,args.rate)
        emit({"clip":name,"hardware_playback":True,"measured_return":True,**outcome})
    return 0


def run_menu(args):
    print("X2 动作接龙 ("+("真机模式" if args.live else "离线预览校验")+")")
    while True:
        try:
            choice=input("[1] 原样  [2] 镜像  [0] 小幅试跑  [q] 退出 > ").strip().lower()
        except EOFError:
            return 0
        if choice in ("q","quit","exit"):
            return 0
        name={"1":"original","2":"mirror","0":"smoke"}.get(choice)
        if name is None:
            continue
        result=with_error_help(lambda: run_play(args,name))
        if result and args.live:
            return result
        if args.live:
            # Avoid rapid ROS node joins on the robot (see vendor SDK note).
            time.sleep(.6)


def add_model(parser):
    parser.add_argument("--model",choices=list(MODELS),default="ultra-fist",
                        help="Original X2 Ultra with passive fists; use ultra-n for X2 Ultra -N.")


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("check",help="Offline validation of the supplied clips and mirror pair.")
    probe=sub.add_parser("probe",help="Read-only ROS 2 mode and arm feedback. Never publishes motion.")
    add_model(probe)
    probe.add_argument("--timeout",type=float,default=5.)
    probe.add_argument("--save",type=Path)
    for cmd in ("play","menu"):
        item=sub.add_parser(cmd,help="Inspect a clip offline by default; --live enables robot playback.")
        if cmd=="play":
            item.add_argument("name",choices=list(MENU))
        add_model(item)
        item.add_argument("--live",action="store_true",help="Actually publish commands. Operator must have selected URS.")
        item.add_argument("--scale",type=float,default=.6,help="Arm excursion relative to the measured neutral pose (0.05–1.0).")
        item.add_argument("--rate",type=float,default=1.,help="Playback speed (0.5–1.0).")
        item.add_argument("--command-qos",choices=("reliable","best-effort"),default="reliable",
                          help="AimDK SDK example defaults to reliable; use best-effort per local SDK if needed.")
        item.add_argument("--timeout",type=float,default=5.)
    args=p.parse_args()
    if hasattr(args,"timeout") and not 2 <= args.timeout <= 20:
        p.error("--timeout must be between 2 and 20 seconds.")
    return args


if __name__=="__main__":
    args=parse()
    try:
        fun={"check":lambda:check(),"probe":lambda:run_probe(args),
             "play":lambda:run_play(args,args.name),"menu":lambda:run_menu(args)}[args.cmd]
        raise SystemExit(with_error_help(fun))
    except KeyboardInterrupt:
        print("\n退出 · 若在实机模式，已停止程序发轨迹。这不是急停，请用机器人原有操作器。",
              file=sys.stderr,flush=True)
        raise SystemExit(130)
