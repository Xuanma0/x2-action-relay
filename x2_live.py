"""Earlier arm-only prototype (MediaPipe/GMR), not the Fast SAM 3D Body paper.

For the ECCV Fast SAM camera + SONIC X2 deployment path, see fastsam_x2_bridge.py.

Camera PC needs requirements-camera.txt. The PC2 relay only needs the existing
Python 3.10+ / AimDK ROS 2 environment and x2_relay.py. Non-live follow only
prints statistics. Use "probe" before attempting "follow --live".
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from getpass import getpass
import hashlib
import hmac
import ipaddress
import json
import math
import secrets
import socket
import socketserver
import sys
import threading
import time

import x2_relay as sdk

MODEL = "ultra-fist"
PERIOD = .020
FRESH_S = .230
MAX_LINE = 768
MAX_OFFSET = .65
MAX_V = .75
MAX_A = 3.
NEUTRAL_ERROR = .070
ACTIVE = frozenset(sdk.ACTIVE)
# Extra absolute range for the passive-fist standing demo, not hardware limits.
SOFT = {0: (-.80, .65), 1: (-.052, .74), 3: (-1.60, 0.0),
        7: (-.80, .65), 8: (-.74, .052), 10: (-1.60, 0.0)}
STAND = ((-.70, .58), (-.061, .41), (-.40, .40), (-1.28, .0),
         (-.70, .58), (-.41, .061), (-.40, .40), (-1.28, .0))
STAND_AXES = (0, 1, 2, 3, 7, 8, 9, 10)


def now():
    return time.monotonic()


def say(message):
    print(message, flush=True)


def clamp(value, lo, hi):
    return min(hi, max(lo, value))


def signed(key, label, body):
    return hmac.digest(key, label + body, "sha256").hex().encode("ascii")


def line(reader):
    data = reader.readline(MAX_LINE + 1)
    if not data or len(data) > MAX_LINE or not data.endswith(b"\n"):
        raise ConnectionError("Camera stream closed or packet too long.")
    return data[:-1]


def check_offsets(offsets):
    q = sdk.vector(offsets)
    if any(abs(q[j]) > MAX_OFFSET + 1e-8 for j in ACTIVE):
        raise ValueError("GMR packet exceeds the live amplitude envelope.")
    if any(abs(q[j]) > 1e-8 for j in range(14) if j not in ACTIVE):
        raise ValueError("GMR packet changes a disabled axis.")
    return q


@dataclass(frozen=True)
class Frame:
    seq: int
    expires: float
    offsets: tuple[float, ...]


class LatestPose:
    def __init__(self):
        self._sample = None
        self._seq = 0
        self._lock = threading.Lock()
        self._reference = sdk.REFERENCE
        self._revision = 0

    def set(self, offsets, captured_s, revision=None):
        q = check_offsets(offsets)
        captured_s = sdk.number(captured_s)
        with self._lock:
            if revision is not None and revision != self._revision:
                return False
            self._seq += 1
            self._sample = (self._seq, captured_s, q)
        return True

    def reference(self):
        with self._lock:
            return self._revision, self._reference

    def arm_reference(self, reference):
        q = sdk.vector(reference)
        Slew(q, 1.)
        with self._lock:
            self._reference = q
            self._revision += 1
            self._sample = None

    def clear(self):
        with self._lock:
            self._sample = None

    def report(self):
        with self._lock:
            if self._sample is not None:
                seq, captured_s, q = self._sample
                age = now() - captured_s
                if 0 <= age < FRESH_S:
                    return [seq, round(age + .000001, 6), q]
            return None


class PoseServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, bind, port, key, latest):
        self.key = key
        self.latest = latest
        self._thread = None
        self._clients = threading.BoundedSemaphore(4)
        self._session = threading.Lock()
        super().__init__((bind, port), PoseHandler)

    def process_request(self, request, client_address):
        if not self._clients.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._clients.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._clients.release()

    def __enter__(self):
        self._thread = threading.Thread(
            target=self.serve_forever, kwargs={"poll_interval": .05}, daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *_):
        self.latest.clear()
        self.shutdown()
        self.server_close()


class PoseHandler(socketserver.StreamRequestHandler):
    timeout = .50
    disable_nagle_algorithm = True

    def handle(self):
        has_reference = False
        try:
            while True:
                mac, nonce, request = line(self.rfile).split(b" ", 2)
                if len(nonce) != 32 or not hmac.compare_digest(
                    mac, signed(self.server.key, b"x2-poll-2 ", nonce + b" " + request)
                ):
                    return
                if request == b"poll":
                    payload = self.server.latest.report()
                else:
                    if has_reference or not request.startswith(b"anchor:"):
                        raise ValueError("Invalid stream request.")
                    if not self.server._session.acquire(blocking=False):
                        raise ValueError("A follower is already active.")
                    has_reference = True
                    self.server.latest.arm_reference(json.loads(request[7:]))
                    payload = "ready"
                body = json.dumps(payload, separators=(",", ":")).encode("ascii")
                self.wfile.write(signed(self.server.key, b"x2-pose-2 ", nonce + b" " + body)
                                 + b" " + body + b"\n")
        except (OSError, ValueError):
            pass
        finally:
            if has_reference:
                self.server.latest.clear()
                self.server._session.release()


def exchange(sock, reader, key, request):
    nonce = secrets.token_hex(16).encode("ascii")
    started = now()
    content = nonce + b" " + request
    sock.sendall(signed(key, b"x2-poll-2 ", content) + b" " + content + b"\n")
    mac, body = line(reader).split(b" ", 1)
    if not hmac.compare_digest(mac, signed(key, b"x2-pose-2 ", nonce + b" " + body)):
        raise ValueError("Camera authentication failed.")
    return json.loads(body), started


def query_pose(sock, reader, key, last):
    data, started = exchange(sock, reader, key, b"poll")
    if data is None:
        return None
    if not isinstance(data, list) or len(data) != 3 or type(data[0]) is not int or data[0] < 1:
        raise ValueError("Invalid live pose packet.")
    seq, age, offsets = data
    age = sdk.number(age)
    if not 0 <= age <= FRESH_S:
        raise ValueError("Invalid camera frame age.")
    # Full RTT is a conservative bound for time in flight. Clocks need not match.
    expires = started + FRESH_S - age
    if last is not None:
        if seq < last.seq:
            raise ValueError("Pose sequence went backwards.")
        if seq == last.seq:
            expires = min(expires, last.expires)
    q = check_offsets(offsets)
    return Frame(seq, expires, q) if now() < expires else None


class CameraFeed:
    def __init__(self, host, port, key, reference=None):
        self.host, self.port, self.key = host, port, key
        self.reference = reference
        self.pose: Frame | None = None
        self.status = "Connecting to camera."
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._receive, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join(.75)

    def _receive(self):
        try:
            with socket.create_connection((self.host, self.port), timeout=2) as sock:
                sock.settimeout(.17)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with sock.makefile("rb") as reader:
                    if self.reference is not None:
                        payload = json.dumps(self.reference, separators=(",", ":")).encode("ascii")
                        if exchange(sock, reader, self.key, b"anchor:" + payload)[0] != "ready":
                            raise ValueError("Camera rejected the measured anchor.")
                    last = None
                    while not self.closed.is_set():
                        start = now()
                        fresh = query_pose(sock, reader, self.key, last)
                        if fresh is not None:
                            last = fresh
                        self.status = "Tracking." if fresh else "Camera paused or tracking is stale."
                        self.pose = fresh
                        self.closed.wait(max(0., PERIOD - (now() - start)))
        except (OSError, ValueError) as e:
            self.status = f"Camera stream disconnected or key rejected ({e})."
            self.pose = None
            self.closed.set()

    def current(self):
        frame = self.pose
        return frame if frame is not None and frame.expires > now() else None


class Slew:
    def __init__(self, anchor, scale, *, model=MODEL):
        limits = sdk.read_limits(model)
        self.anchor = sdk.vector(anchor)
        self.prev = tuple(anchor)
        self.velocity = sdk.ZERO
        self.scale = scale
        self.bounds = {}
        for j, name in enumerate(sdk.JOINTS):
            if limits[name] is not None:
                lo, hi = limits[name]
                if not lo <= anchor[j] <= hi:
                    raise sdk.RelayError(f"{name} starts outside the model bounds.")
        # URS can rest with bent elbows; do not reuse the offline clip's
        # narrower home window and do not issue a command to change the stance.
        for j, (lo, hi) in zip(STAND_AXES, STAND):
            if not lo <= anchor[j] <= hi:
                raise sdk.RelayError(f"{sdk.JOINTS[j]} is outside the standing start range ({anchor[j]:.3f} rad).")
        for j in ACTIVE:
            lo, hi = limits[sdk.JOINTS[j]]
            s_lo, s_hi = SOFT[j]
            # Some relaxed stances rest exactly on a limit. Keep the anchor
            # reachable without allowing further motion toward that limit.
            self.bounds[j] = (max(lo, min(s_lo, anchor[j])),
                              min(hi, max(s_hi, anchor[j])))

    @staticmethod
    def brake(distance):
        # Leave enough distance to brake even if the incoming goal reverses.
        return (math.sqrt((MAX_A * PERIOD)**2 + 2*MAX_A*max(0., distance))
                - MAX_A * PERIOD)

    def step(self, offsets):
        target, vel = list(self.anchor), list(sdk.ZERO)
        for j in ACTIVE:
            q, v = self.prev[j], self.velocity[j]
            lo, hi = self.bounds[j]
            desired = clamp(self.anchor[j] + self.scale * offsets[j], lo, hi)
            rate = clamp(6. * (desired - q), -MAX_V, MAX_V)
            rate = clamp(rate, -self.brake(q - lo), self.brake(hi - q))
            rate = clamp(rate, v - MAX_A * PERIOD, v + MAX_A * PERIOD)
            target[j] = clamp(q + PERIOD * rate, lo, hi)
            vel[j] = (target[j] - q) / PERIOD
        self.prev, self.velocity = tuple(target), tuple(vel)
        return self.prev


def read_passive_state(io, *, still=False):
    state = io.state()
    joints = sdk.require_state(state, now(), still=still)
    # The English and Chinese AimDK docs enumerate powered hands differently
    # (1/2 and 1000/2000). Accept only the unpopulated-type signal for live arms.
    if state.hand_status != (0, 0):
        raise sdk.RelayError(
            f"Expected no powered end effector on either arm. Probe reported {state.hand_status}."
        )
    return joints


def ready_at_neutral(feed, io, timeout):
    cutoff = now() + timeout
    count, last, neutral_since = 0, None, 0.
    while now() < cutoff:
        if feed.closed.is_set():
            raise sdk.RelayError(feed.status)
        frame = feed.current()
        if frame is None or max(map(abs, frame.offsets)) > NEUTRAL_ERROR:
            count, last, neutral_since = 0, None, 0.
        elif frame.seq != last:
            last = frame.seq
            if not count:
                neutral_since = now()
            count += 1
            if count >= 6 and now() - neutral_since >= .25:
                return
        if io:
            io.spin(.012)
        else:
            time.sleep(.012)
    raise sdk.RelayError("No steady neutral camera pose. Recalibrate with both arms relaxed.")


def run_follow(feed, io=None, *, scale=.70, start_timeout=90., seconds=0., reference=None,
               report=say):
    if io:
        if not io.has_command_reader():
            raise sdk.RelayError("No AimDK reader matched /mc/upper_body_command. "
                                 "Check its subscriber QoS with ros2 topic info -v; "
                                 "for a RELIABLE reader use --command-qos reliable.")
        if io.other_command_publishers():
            raise sdk.RelayError("Another upper-body publisher is active.")
        read_passive_state(io, still=True)
    report("Waiting for the camera operator to calibrate, arms at rest.")
    ready_at_neutral(feed, io, start_timeout)
    anchor = read_passive_state(io, still=True) if io else sdk.REFERENCE
    if reference is not None and max(abs(a-b) for a, b in zip(anchor, reference)) > .06:
        raise sdk.RelayError("X2 changed posture during calibration. Stop and reconnect at its standing pose.")
    controller = Slew(anchor, scale)
    report("Following at 50 Hz." if io else "Dry-run following at 50 Hz. No ROS commands.")
    begin = now()
    due = begin
    last = begin - PERIOD
    tracking_bad = 0
    steps = 0
    seen, last_seq = 0, None
    max_move = 0.
    next_status = begin + 1.
    while not seconds or now() - begin < seconds:
        if io:
            sdk.wait_until(io, due, now)
        else:
            time.sleep(max(0., due - now()))
        timestamp = now()
        frame = feed.current()
        if frame is None:
            raise sdk.RelayError("Camera paused, lost pose or disconnected. No further commands.")
        if timestamp - last > .105:
            raise sdk.RelayError("Control loop stalled. No further commands.")
        if io:
            measured = read_passive_state(io)
            err = max(abs(measured[j] - controller.prev[j]) for j in ACTIVE)
            still_err = max(abs(measured[j] - anchor[j]) for j in range(14) if j not in ACTIVE)
            tracking_bad = tracking_bad + 1 if err > .23 else 0
            if tracking_bad >= 8 or still_err > .20:
                raise sdk.RelayError(f"Arm failed to track ({max(err, still_err):.3f} rad). No further commands.")
        goal = controller.step(frame.offsets)
        if now() >= frame.expires:
            raise sdk.RelayError("Camera frame expired before publication.")
        if io:
            io.publish(goal)
        max_move = max(max_move, max(abs(a - q) for a, q in zip(anchor, goal)))
        if frame.seq != last_seq:
            seen += 1
            last_seq = frame.seq
        steps += 1
        last = now()
        due = last + PERIOD
        if not io and timestamp >= next_status:
            report(f"Dry run: {seen} camera poses, {steps} targets, peak {max_move:.3f} rad")
            next_status = timestamp + 1.
    return {"camera_frames": seen, "targets": steps, "peak_offset_rad": round(max_move, 4)}


def run_pc2(args):
    secret = getpass("Camera session key: ").strip()
    if len(secret) != 32 or any(ch not in "0123456789abcdef" for ch in secret.lower()):
        raise ValueError("Use the 32-character camera session key printed by the camera PC.")
    key = bytes.fromhex(secret)
    if args.live:
        say("AimDK live mode. X2 Ultra passive-fist only, with vendor standing/URS already selected.")
    context = (sdk.AimDK(MODEL, commands=True, command_qos=args.command_qos)
               if args.live else nullcontext(None))
    with context as io:
        if io:
            io.gather(5.)
        reference = read_passive_state(io, still=True) if io else sdk.REFERENCE
        Slew(reference, args.scale)
        with CameraFeed(args.host, args.port, key, reference) as feed:
            result = run_follow(feed, io, scale=args.scale,
                                start_timeout=args.wait, seconds=args.seconds, reference=reference)
            say(json.dumps(result))


def point_baseline(samples):
    return {k: tuple(sum(p[k][i] for p in samples) / len(samples) for i in range(3))
            for k in samples[0]}


def down_at_sides(points):
    # Accept straight or bent forearms, but not a T pose or elevated elbows.
    for side in ("left", "right"):
        sh = points[f"{side}_shoulder"]
        el = points[f"{side}_elbow"]
        if sh[2] - el[2] < .115 or abs(sh[1] - el[1]) > .14:
            return False
    return True


class CameraSession:
    def __init__(self, solver, latest, *, mirror=False):
        self.solver = solver
        self.latest = latest
        self.mirror = mirror
        self.history = deque()
        self.phase = "paused"
        self.last_valid_s = 0.
        self.status = "C: calibrate | P: pause | Esc: quit"
        self.revision = 0

    def start(self):
        self.latest.clear()
        self.history.clear()
        self.phase = "calibrating"
        self.status = "Hold both arms down at your sides"

    def pause(self, message="Paused. Press C to calibrate again."):
        self.latest.clear()
        self.history.clear()
        self.phase = "paused"
        self.status = message

    def frame(self, result):
        captured = result.captured_s
        points = result.points if 0. <= now() - captured < .16 else None
        if self.phase == "paused":
            return None
        if self.phase == "calibrating":
            if points is None or not down_at_sides(points):
                self.history.clear()
                self.status = "Face camera, keep both hips and arms visible"
                return None
            self.history.append((captured, points))
            while self.history and captured - self.history[0][0] > .95:
                self.history.popleft()
            if len(self.history) < 7 or captured - self.history[0][0] < .70:
                return None
            samples = [p for _, p in self.history]
            middle = point_baseline(samples)
            move = max(math.dist(p[k], middle[k]) for p in samples for k in p)
            if move > .050:
                self.status = "Hold still for calibration"
                return None
            try:
                self.solver.calibrate(middle)
            except (RuntimeError, ValueError) as exc:
                self.pause("Calibration failed. Press C to retry.")
                say(f"Calibration: {exc}")
                return None
            self.phase = "tracking"
            self.last_valid_s = captured
            self.status = "Tracking GMR | P: pause | Esc: quit"
        if points is None:
            if now() - self.last_valid_s > .145:
                self.pause("Tracking lost. Press C to recalibrate.")
            return None
        try:
            raw = sdk.vector(tuple(float(x) for x in self.solver.retarget(points)))
            offsets = tuple(clamp(q, -MAX_OFFSET, MAX_OFFSET) if j in ACTIVE else q
                            for j, q in enumerate(raw))
            if self.mirror:
                offsets = sdk.mirror(offsets)
            if not self.latest.set(offsets, captured, self.revision):
                return None
        except (RuntimeError, ValueError) as exc:
            self.pause("GMR paused. Press C to recalibrate.")
            say(f"GMR: {exc}")
            return None
        self.last_valid_s = captured
        self.history.clear()
        return offsets


def run_camera(args):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("On the camera PC run: python -m pip install -r requirements-camera.txt") from exc
    from vision import PoseCamera
    from gmr_live import GMRLive, prepare_cache

    latest = LatestPose()
    cache = prepare_cache()
    solver = GMRLive(sdk.REFERENCE, cache_dir=cache)
    session = CameraSession(solver, latest, mirror=args.mirror)
    key = secrets.token_bytes(16)
    address = str(ipaddress.IPv4Address(args.bind))
    context = (nullcontext(None) if args.preview
               else PoseServer(address, args.port, key, latest))
    with context, PoseCamera(args.device, args.pose_model, args.confidence, draw_overlay=True) as camera:
        tag = "X2 | Live camera + GMR"
        if args.preview:
            say("Camera preview only. No network server.")
        else:
            say(f"Camera address {address}:{args.port}  |  Session key {key.hex()}")
        say("Click the camera window. C calibrates, P pauses, Esc quits.")
        print_ready = True
        try:
            while True:
                result = camera.next_frame()
                revision, reference = latest.reference()
                if revision != session.revision:
                    session.pause("PC2 connected. Press C to calibrate.")
                    session.solver = GMRLive(reference, cache_dir=cache)
                    session.revision = revision
                    say("PC2 anchor received. Press C with your arms relaxed.")
                offsets = session.frame(result)
                if offsets is not None and print_ready:
                    say("Calibrated. Keep still until the PC2 terminal says Following.")
                    print_ready = False
                if session.phase != "tracking":
                    print_ready = True
                canvas = result.overlay if result.overlay is not None else result.bgr
                cv2.putText(canvas, session.status, (10, canvas.shape[0] - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, .60, (40, 230, 255), 2, cv2.LINE_AA)
                cv2.imshow(tag, canvas)
                keypress = cv2.waitKey(1) & 0xff
                if keypress in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(tag, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if keypress in (ord("c"), ord("C")):
                    session.start()
                if keypress in (ord("p"), ord("P")):
                    session.pause()
        finally:
            latest.clear()
            cv2.destroyAllWindows()


def run_check():
    import random

    # Exercise pose sampler and actual localhost wire protocol without ROS.
    key = secrets.token_bytes(16)
    latest = LatestPose()
    # Synthetic bent-elbow standing pose for a repeatable range regression.
    anchor = (.40, -.04, -.02, -1.15, 0., 0., 0.,
              .39, .04, .02, -1.12, 0., 0., 0.)
    ctrl = Slew(anchor, .9)
    rng = random.Random(2710)
    for step in range(3200):
        prev, old_v = ctrl.prev, ctrl.velocity
        # Both rapidly changing input and long excursions to the joint caps.
        offsets = tuple(rng.uniform(-.65, .65) if j in ACTIVE else 0.
                        for j in range(14))
        if step % 480 < 240:
            offsets = tuple((.65 if step % 480 < 120 else -.65) if j in ACTIVE else 0.
                            for j in range(14))
        pose = ctrl.step(offsets)
        assert max(abs(x - y) for x, y in zip(prev, pose)) <= PERIOD * MAX_V + 1e-8
        assert max(abs(x - y) for x, y in zip(old_v, ctrl.velocity)) <= PERIOD * MAX_A + 1e-8
        assert all(ctrl.bounds[j][0] <= pose[j] <= ctrl.bounds[j][1] for j in ACTIVE)
        assert all(pose[j] == anchor[j] for j in range(14) if j not in ACTIVE)

    finished = threading.Event()
    offset = tuple(-.36 if j == 0 else 0. for j in range(14))
    with PoseServer("127.0.0.1", 0, key, latest) as server:
        port = server.server_address[1]
        with CameraFeed("127.0.0.1", port, secrets.token_bytes(16)) as mismatch:
            assert mismatch.closed.wait(.6), "accepted connection with incorrect key"
        with CameraFeed("127.0.0.1", port, key) as feed:
            def source():
                start = now()
                while not finished.is_set():
                    elapsed = now() - start
                    latest.set(sdk.ZERO if elapsed < .47 else offset, now())
                    finished.wait(.031)
            task = threading.Thread(target=source, daemon=True)
            task.start()
            try:
                result = run_follow(feed, scale=.8, seconds=.77, start_timeout=2., report=lambda _: None)
            finally:
                finished.set()
                task.join(.5)
            assert result["peak_offset_rad"] > .15 and result["camera_frames"] >= 12, result
            t = now()
            while feed.current() and now() - t < FRESH_S + .14:
                time.sleep(.01)
            assert feed.current() is None, "expired pose survived"
    say(json.dumps({"loopback": result, "slew_steps": 3200,
                    "wrong_key_rejected": True, "stale_pose_rejected": True}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cam = sub.add_parser("camera", help="Open one ordinary RGB webcam and run live GMR.")
    cam.add_argument("--bind", default="127.0.0.1", help="Camera PC's LAN IPv4 address, or 127.0.0.1 for local tests.")
    cam.add_argument("--port", type=int, default=24680)
    cam.add_argument("--device", type=int, default=0)
    cam.add_argument("--pose-model", help="Optional local MediaPipe Lite .task file.")
    cam.add_argument("--confidence", type=float, default=.55)
    cam.add_argument("--preview", action="store_true", help="Show pose preview and run GMR, never open a relay socket.")
    cam.add_argument("--mirror", action="store_true", help="Swap left and right at the command output.")
    follow = sub.add_parser("follow", help="Receive current pose targets; default is dry run.")
    follow.add_argument("host", help="Camera PC address displayed by camera.")
    follow.add_argument("--port", type=int, default=24680)
    follow.add_argument("--live", action="store_true", help="Enable actual AimDK upper-arm publication.")
    follow.add_argument("--scale", type=float, default=.70)
    follow.add_argument("--command-qos", choices=("best-effort", "reliable"), default="best-effort")
    follow.add_argument("--wait", type=float, default=90., help="Seconds to wait for camera calibration.")
    follow.add_argument("--seconds", type=float, default=0., help="Dry-run time after calibration (0 means until stopped).")
    sub.add_parser("check", help="Run localhost network and slew-limit tests. No camera or hardware.")
    args = parser.parse_args(argv)
    if hasattr(args, "port") and not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.command == "follow" and not (
        .05 <= args.scale <= 1. and 3 <= args.wait <= 600 and 0 <= args.seconds <= 600
        and (not args.live or args.seconds == 0)
    ):
        parser.error("scale .05..1, wait 3..600 seconds; --seconds is for dry run only")
    try:
        {"camera": run_camera, "follow": run_pc2, "check": lambda _: run_check()}[args.command](args)
    except KeyboardInterrupt:
        print("\nStopped sending. Use the X2's own stop controls if needed.", file=sys.stderr)
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
