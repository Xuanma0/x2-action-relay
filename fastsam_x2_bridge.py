"""Fast SAM 3D Body (ECCV 2026) -> existing SONIC X2 wire adapter.

The unmodified Fast SAM publisher supplies root-local SMPL joints and a
WXYZ root quaternion. The unmodified SONIC X2 deploy consumes them through
its native pico_intent port. No pose estimator, IK, policy or motor control
runs in this process. Wrist fields are neutral, as in the existing X2
sender's --no-wrist-follow option. No hand, gamepad or planner packets are
sent. Use the X2 deploy's own standing and operator controls.

inspect: read the camera publisher without sending anything to the X2.
bridge: forward native intent packets, disarmed until 'a' + Enter.
check: exercise packet conversion and the bridge's stream gate locally.
pc2-check: inspect the 31-joint body feedback contract without publishing.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import ipaddress
import json
import math
import queue
import struct
import sys
import threading
import time


FAST_SAM_REV = "d72aa36913a1673ace029d345f437561a85ec9e2"
SONIC_X2_REV = "29066c7ca41126ad5299f0515fbb01d9f982bb65"
SONIC_X2_MODEL_REV = "f576dd02ba447385c2455079a1c88f9d4b050e0d"
SOURCE_TOPIC = b"pose"
DESTINATION_TOPIC = b"pico_intent"
HEADER_BYTES = 1280
INPUT_LAYOUT = [
    {"name": "frame_index", "dtype": "i64", "shape": [1]},
    {"name": "body_quat", "dtype": "f64", "shape": [1, 4]},
    {"name": "smpl_joints", "dtype": "f64", "shape": [1, 24, 3]},
    {"name": "smpl_pose", "dtype": "f64", "shape": [1, 21, 3]},
]
OUTPUT_LAYOUT = [
    {"name": "smpl_joints", "dtype": "f32", "shape": [72]},
    {"name": "human_quat", "dtype": "f32", "shape": [4]},
    {"name": "engaged", "dtype": "f32", "shape": [1]},
    {"name": "wrist_pr", "dtype": "f32", "shape": [4]},
    {"name": "wrist_yaw", "dtype": "f32", "shape": [2]},
    {"name": "frame_index", "dtype": "i64", "shape": [1]},
]
INPUT_BODY = struct.Struct("<q139d")
OUTPUT_BODY = struct.Struct("<83fq")
BODY_SIGNATURE = struct.Struct("<76f")
WARM_FRAMES = 25
STALE_S = 0.32
ROBOT_JOINTS = {
    "head": ("head_yaw", "head_pitch"),
    "waist": ("waist_yaw", "waist_pitch", "waist_roll"),
    "arm": tuple(f"{side}_{axis}" for side in ("left", "right") for axis in
                 ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_yaw", "wrist_pitch", "wrist_roll")),
    "leg": tuple(f"{side}_{axis}" for side in ("left", "right") for axis in
                 ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")),
}


def header(version, fields):
    blob = json.dumps({"v": version, "endian": "le", "count": 1, "fields": fields},
                      separators=(",", ":")).encode("utf-8")
    return blob.ljust(HEADER_BYTES, b"\0")


OUT_HEADER = header(4, OUTPUT_LAYOUT)
IN_HEADER = header(2, INPUT_LAYOUT)
IN_PREFIX_BYTES = len(SOURCE_TOPIC) + HEADER_BYTES
OUT_PREFIX_BYTES = len(DESTINATION_TOPIC) + HEADER_BYTES


@dataclass(frozen=True)
class FastSamPose:
    frame: int
    quat_wxyz: tuple[float, ...]
    smpl_joints: tuple[float, ...]

    def signature(self):
        # Compare in the receiving 32-bit representation. The official
        # camera publisher can repeat the same interpolated pose on failure.
        return BODY_SIGNATURE.pack(*self.smpl_joints, *self.quat_wxyz)


def decode_camera(packet: bytes) -> FastSamPose:
    if not packet.startswith(SOURCE_TOPIC) or len(packet) != IN_PREFIX_BYTES + INPUT_BODY.size:
        raise ValueError("not a Fast SAM single-frame pose packet")
    received_header = json.loads(packet[len(SOURCE_TOPIC):IN_PREFIX_BYTES].split(b"\0", 1)[0])
    if received_header != {"v": 2, "endian": "le", "count": 1, "fields": INPUT_LAYOUT}:
        raise ValueError("unexpected Fast SAM v2 shape, dtype or field order")
    index, *numbers = INPUT_BODY.unpack_from(packet, IN_PREFIX_BYTES)
    if index < 0 or not all(map(math.isfinite, numbers)):
        raise ValueError("invalid index or non-finite camera output")
    quat = tuple(numbers[:4])
    joints = tuple(numbers[4:76])
    if not .97 <= math.hypot(*quat) <= 1.03:
        raise ValueError("published root quaternion is not unit length")
    if max(map(abs, joints)) > 3.5 or math.hypot(*joints[:3]) > .025:
        raise ValueError("expected root-local human SMPL joints in metres")
    # Fast SAM's prepare_publish_pose() already formats the pose for Pico/
    # SONIC. Do not apply another rotation, scale, or retargeting transform.
    return FastSamPose(index, quat, joints)


def pack_intent(pose: FastSamPose, engaged: bool) -> bytes:
    # Equivalent to the X2 sender's --no-wrist-follow. Sending the yaw
    # references explicitly avoids passing measured yaw back into the model
    # as a dangling operator target. These are observations, not motor commands.
    neutral_wrists = (0.0,) * 6
    body = OUTPUT_BODY.pack(*pose.smpl_joints, *pose.quat_wxyz,
                            float(engaged), *neutral_wrists, pose.frame)
    return DESTINATION_TOPIC + OUT_HEADER + body


class StreamGate:
    """Fresh input is a transport requirement, not a new motion policy."""
    def __init__(self):
        self.pose = None
        self.arrived = None
        self.changed = None
        self.good_frames = 0
        self.engaged = False
        self.signature = None

    def pause(self):
        self.engaged = False

    def expire(self, now):
        if self.arrived is None or self.changed is None:
            return False
        if now - self.arrived >= STALE_S or now - self.changed >= STALE_S:
            was_engaged = self.engaged
            self.good_frames = 0
            self.engaged = False
            return was_engaged
        return False

    def accept(self, pose, now):
        self.expire(now)
        if self.pose is not None and pose.frame <= self.pose.frame:
            self.good_frames = 0
            self.engaged = False
            self.signature = None
            self.changed = None
        signature = pose.signature()
        if self.signature != signature:
            self.changed = now
            self.signature = signature
        if self.changed is not None and now - self.changed < STALE_S:
            self.good_frames += 1
        self.pose = pose
        self.arrived = now

    def arm(self, now):
        self.expire(now)
        if self.good_frames < WARM_FRAMES:
            return False
        self.engaged = True
        return True


def output(message):
    print(message, flush=True)


def terminal_input(commands):
    for line in sys.stdin:
        cmd = line.strip().lower()
        if cmd in ("a", "p", "q"):
            commands.put(cmd)
            if cmd == "q":
                return
        else:
            output("Use a + Enter to engage, p + Enter to pause, q + Enter to exit.")
    commands.put("q")


def run_wire(args):
    try:
        import zmq
    except ImportError as exc:
        raise ValueError("Install pyzmq in the camera computer's Python environment.") from exc

    sending = args.action == "bridge"
    interactive = sending and not args.disarmed_only
    if interactive and not sys.stdin.isatty():
        raise ValueError("Interactive bridge needs a terminal. Use --disarmed-only for noninteractive checks.")
    ctx = zmq.Context()
    gate = StreamGate()
    sub = ctx.socket(zmq.SUB)
    pub = None
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt(zmq.CONFLATE, 1)
    sub.setsockopt(zmq.SUBSCRIBE, SOURCE_TOPIC)
    sub.setsockopt(zmq.MAXMSGSIZE, 8192)
    commands = queue.SimpleQueue()
    accepted = rejected = 0
    try:
        sub.connect(args.source)
        if sending:
            pub = ctx.socket(zmq.PUB)
            pub.setsockopt(zmq.LINGER, 100)
            pub.setsockopt(zmq.SNDHWM, 4)
            pub.setsockopt(zmq.IMMEDIATE, 1)
            pub.connect(f"tcp://{args.pc2}:{args.port}")
            output(f"SONIC X2 intent target {args.pc2}:{args.port}. Starting DISARMED.")
        else:
            output(f"Inspecting {args.source}. No intent is sent.")
        if interactive:
            output("a + Enter engage | p + Enter pause | q + Enter quit")
            threading.Thread(target=terminal_input, args=(commands,), daemon=True).start()

        then = time.monotonic()
        report_at = then + 1.
        while not args.seconds or time.monotonic() - then < args.seconds:
            if sub.poll(30):
                data = sub.recv()
                was_engaged = gate.engaged
                try:
                    gate.accept(decode_camera(data), time.monotonic())
                except (ValueError, UnicodeError, struct.error) as exc:
                    rejected += 1
                    gate.pause()
                    gate.good_frames = 0
                    if was_engaged:
                        output(f"Disarmed on invalid camera data ({exc}).")
                        if pub is not None and gate.pose is not None:
                            pub.send(pack_intent(gate.pose, False))
                else:
                    accepted += 1
                    if was_engaged and not gate.engaged:
                        output("Disarmed on interrupted camera input. Press a after it recovers.")
                    if pub is not None:
                        pub.send(pack_intent(gate.pose, gate.engaged))

            now = time.monotonic()
            if gate.expire(now):
                output("Disarmed on stale/frozen camera pose. Press a after it recovers.")
                pub.send(pack_intent(gate.pose, False))
            while not commands.empty():
                command = commands.get_nowait()
                if command == "q":
                    return 0
                if command == "p":
                    gate.pause()
                    if gate.pose is not None:
                        pub.send(pack_intent(gate.pose, False))
                    output("Paused.")
                if command == "a":
                    if gate.arm(now):
                        output("Engaged. SONIC X2's own operator controls determine robot authority.")
                    else:
                        output("Not engaged. Waiting for fresh, continuous Fast SAM pose.")
            if now >= report_at:
                index = "-" if gate.pose is None else gate.pose.frame
                output(f"Fast SAM frames={accepted} invalid={rejected} latest={index} "
                       f"engaged={int(gate.engaged)}")
                report_at = now + 1.
        if not accepted:
            raise ValueError("no valid Fast SAM pose packets observed")
        return 0
    finally:
        if pub is not None:
            # Drop intent authority on operator exit; the X2's existing
            # freshness watchdog also handles the bridge disappearing.
            if gate.pose is not None:
                pub.send(pack_intent(gate.pose, False))
            pub.close()
        sub.close()
        ctx.term()


def check():
    # Synthetic protocol fixture only. It does not stand in for Fast SAM inference.
    q = (.8, 0., 0., .6)
    joints = (0., 0., 0.) + tuple(.005 * i for i in range(69))
    axis_angle = (0.,) * 63
    prefix = SOURCE_TOPIC + IN_HEADER

    def fixture(index, vector=joints):
        return prefix + INPUT_BODY.pack(index, *q, *vector, *axis_angle)

    p = decode_camera(fixture(10))
    packet = pack_intent(p, True)
    assert packet[:OUT_PREFIX_BYTES] == DESTINATION_TOPIC + OUT_HEADER
    items = OUTPUT_BODY.unpack_from(packet, OUT_PREFIX_BYTES)
    assert items[76] == 1.0 and items[77:83] == (0.,)*6 and items[-1] == 10
    assert items[:76] == BODY_SIGNATURE.unpack(BODY_SIGNATURE.pack(*(joints+q)))
    off = OUTPUT_BODY.unpack_from(pack_intent(p, False), OUT_PREFIX_BYTES)
    assert off[76] == 0.0 and off[-1] == 10
    for invalid in (fixture(-1), fixture(11, (math.nan,) + joints[1:]), fixture(11)[:-1]):
        try:
            decode_camera(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid pose packet")

    gate = StreamGate()
    assert not gate.arm(0.)
    for i in range(WARM_FRAMES):
        moving = (*joints[:-1], joints[-1] + .0005 * i)
        gate.accept(decode_camera(fixture(i, moving)), i*.020)
    assert gate.arm(.49)
    # Regularly arriving network packets can still be a frozen camera.
    now = .50
    for i in range(30, 60):
        gate.accept(decode_camera(fixture(i)), now)
        now += .020
    assert not gate.engaged and not gate.arm(now)
    for i in range(60, 60 + WARM_FRAMES):
        gate.accept(decode_camera(fixture(i, (*joints[:-1], joints[-1] + .001*i))), now)
        now += .020
    assert gate.arm(now) and gate.expire(now + STALE_S)
    assert not gate.engaged
    output(json.dumps({"fast_sam_v2_to_sonic_x2_v4": "PASS", "pose_math_changed": False,
                       "unmodified_wxyz_order": True, "camera_loss_disarms": True,
                       "frozen_frame_disarms": True, "robot_connected": False}))
    return 0


def check_pc2():
    """Read the actual groups required by the X2 fork (not a model guess)."""
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from aimdk_msgs.msg import JointStateArray, McCommonState
        from x2_relay import enum_value, hand_types, parse_mode
    except ImportError as exc:
        raise ValueError("Run pc2-check after sourcing the PC2's AimDK ROS 2 environment.") from exc
    received = {}
    health = {}
    mc = {}

    def read_group(group):
        def callback(message):
            names = [str(joint.name).removesuffix("_joint") for joint in message.joints]
            state = enum_value(message.state)
            errors = [joint.name for joint in message.joints
                      if enum_value(getattr(joint, "error_code", 0)) not in (0, -1)
                      or not math.isfinite(joint.position) or not math.isfinite(joint.velocity)]
            received[group] = names
            health[group] = state not in (1, 2, 3, 4) and not errors
        return callback

    def read_mc(message):
        mode, running, issue = parse_mode(message)
        mc.update(mode=mode, running=running, issue=issue, hand_types=list(hand_types(message)))

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("fastsam_x2_readonly_check", enable_rosout=False)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        for group in ROBOT_JOINTS:
            node.create_subscription(JointStateArray, f"/aima/hal/joint/{group}/state",
                                     read_group(group), qos)
        node.create_subscription(McCommonState, "/aima/mc/common/state", read_mc, qos)
        until = time.monotonic() + 5.
        while time.monotonic() < until and (len(received) < len(ROBOT_JOINTS) or not mc):
            rclpy.spin_once(node, timeout_sec=.04)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

    differences = {
        group: {"missing": sorted(set(expected) - set(received.get(group, ()))),
                "extra": sorted(set(received.get(group, ())) - set(expected)),
                "duplicates": len(received.get(group, ())) != len(set(received.get(group, ()))),
                "ordered": tuple(received.get(group, ())) == expected,
                "feedback_ok": bool(health.get(group))}
        for group, expected in ROBOT_JOINTS.items()
    }
    body_ok = all(diff["ordered"] and diff["feedback_ok"] for diff in differences.values())
    no_hands = mc.get("hand_types") == [0, 0]
    output(json.dumps({"read_only": True, "body31_feedback_ok": body_ok,
                       "no_powered_hands_reported": no_hands, "groups": differences,
                       "measured_counts": {group: len(items) for group, items in received.items()},
                       "motion_control": mc, "stand_default": mc.get("mode") == "STAND_DEFAULT"},
                      indent=2))
    return 0 if body_ok and no_hands else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        f"Upstream Fast SAM commit {FAST_SAM_REV}. Existing SONIC X2 commit {SONIC_X2_REV}. "
        f"Verified X2 graph: tinkerbuggy/sonic-x2 at {SONIC_X2_MODEL_REV}, "
        "demo_20260909/incumbent_39k/x2_sonic_39000_dual.onnx."
    ))
    sub = parser.add_subparsers(dest="action", required=True)
    inp = sub.add_parser("inspect", help="Inspect the upstream camera publisher; no outbound packets.")
    link = sub.add_parser("bridge", help="Forward v4 intent to the existing SONIC X2 deploy.")
    link.add_argument("--pc2", required=True, help="IPv4 address of the simulator/PC2 intent receiver.")
    link.add_argument("--port", type=int, default=5573)
    link.add_argument("--disarmed-only", action="store_true",
                      help="Send only engaged=0 for transport checks.")
    for child in (inp, link):
        child.add_argument("--source", default="tcp://127.0.0.1:5556")
        child.add_argument("--seconds", type=float, default=0.,
                           help="Exit after this many seconds (0 is until stopped).")
    sub.add_parser("check", help="Test protocol and stream gating without hardware.")
    sub.add_parser("pc2-check", help="Read PC2 robot feedback. Never publishes commands.")
    args = parser.parse_args()
    if args.action in ("inspect", "bridge"):
        if not math.isfinite(args.seconds) or args.seconds < 0.:
            parser.error("--seconds must be finite and nonnegative")
    if args.action == "bridge":
        try:
            address = ipaddress.IPv4Address(args.pc2)
        except ValueError:
            parser.error("--pc2 must be the intended simulator or robot's IPv4 address")
        if address.is_unspecified or address.is_multicast or not 1 <= args.port <= 65535:
            parser.error("--pc2 and --port must identify a single receiver")
    try:
        if args.action == "check":
            return check()
        if args.action == "pc2-check":
            return check_pc2()
        return run_wire(args)
    except ValueError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
