# pnp.py -- robot interface for the final project: arm moves, gripper, camera, block geometry.
# Control commands used (handout section 3.2): safe_move_to_position, safe_move_to_touch,
# open_gripper, close_gripper. Everything else only reads the robot state (get_...).

import numpy as np
import rospy
from math import pi, cos, atan2
from core.utils import time_in_seconds as now
from kin import fk_T, ik, pose, VMAX

Z = np.array([0.0, 0.0, 1.0])

# Timing model of safe_move_to_position / safe_move_to_touch (fitted to the real controller):
# duration = max joint distance / VMAX / ratio (at least MIN_DUR / ratio) + a learned overhead.
SPEED_RATIO = 0.15
TOUCH_RATIO = 0.05
MIN_DUR = 0.5
# CLOSE_WAIT = 1.5        # real robot: s after close_gripper() before we assume the block is held
# OPEN_WAIT = 1.0         # real robot: s after each open_gripper()
# OPEN_TRIES = 2          # real robot: open_gripper() is sent this many times (in case one is ignored)
PAIR_RECT = [False]     # hardware: merge two cube detections next to each other into a rectangle
RECT_IDS = set()        # block ids found to be rectangles during the match


def log(*a):
    print("[%7.2f]" % (now() - log.t0), *a, flush=True)


log.t0 = 0.0


def block_id(name):
    digits = "".join(ch for ch in name.split('_')[0] if ch.isdigit())
    return int(digits) if digits else -1


def is_rect(name):
    return name.startswith('rect') or block_id(name) in RECT_IDS


# merge_pairs: on hardware a rectangle can show up as two cube tags 4-6 cm apart at the same
# height. Replace such a pair by one rectangle detection (long axis along the pair).
def merge_pairs(dets, halves):
    names = [n for n in dets if not n.startswith('rect')]
    used = set()
    out = dict(dets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a in used or b in used or ('dynamic' in a) != ('dynamic' in b):
                continue
            pa, pb = dets[a][:3, 3], dets[b][:3, 3]
            if 0.040 < np.linalg.norm(pa[:2] - pb[:2]) < 0.062 and abs(pa[2] - pb[2]) < 0.02:
                used.update((a, b))
                halves.update((a, b))
                la = np.array([pb[0] - pa[0], pb[1] - pa[1], 0.0])
                la /= np.linalg.norm(la)
                T = np.eye(4)
                T[:3, 0] = la
                T[:3, 1] = np.cross(Z, la)
                T[:3, 2] = Z
                T[:3, 3] = 0.5 * (pa + pb)
                lo, hi = sorted((block_id(a), block_id(b)))
                out.pop(a, None)
                out.pop(b, None)
                out["rect%dx%d_%s" % (lo, hi, 'dynamic' if 'dynamic' in a else 'static')] = T
    for n in list(out):
        if n in halves:
            out.pop(n)
    return out


class Robot:
    def __init__(self, arm, detector, sim=True):
        self.sim = sim
        self.arm = arm
        self.detector = detector
        self.H_ee_cam = detector.get_H_ee_camera()
        self.grip_thread = None
        self.t_cmd = 0.0
        self.opened = False                       # last gripper command was "open"
        self.busy_until = 0.0                     # gripper busy until this time
        self.grip_busy = 5.0 if sim else 0.4
        self.halves = set()
        self.over = 0.75                          # learned overhead of safe_move_to_position (s)
        self.touch_over = -0.2 if sim else 0.6    # learned overhead of safe_move_to_touch (s)
        self.max_err = 0.0
        self.seg_err = 0.0
        self.moves = 0
        self.move_time = 0.0
        self.touches = 0

    # ---------------- timing model ----------------
    def touch_time(self, qa, qb):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / TOUCH_RATIO + self.touch_over

    def pos_time(self, qa, qb):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / SPEED_RATIO + self.over

    # grasp descents use safe_move_to_touch, place descents safe_move_to_position
    def desc_time(self, qa, qb):
        return self.touch_time(qa, qb)

    def traj_time(self, qa, qb):
        d = np.abs(np.array(qb, float) - np.array(qa, float))
        return max(float(np.max(d / VMAX)), MIN_DUR) / TOUCH_RATIO

    def desc_nominal(self):
        return MIN_DUR / TOUCH_RATIO + self.touch_over

    def path_time(self, Q):
        return sum(self.pos_time(a, b) for a, b in zip(Q[:-1], Q[1:]) if np.abs(np.array(b, float) - np.array(a, float)).max() > 0.002)

    # ---------------- arm motion ----------------
    # move_blocking: one safe_move_to_position (or safe_move_to_touch) call. Learns the real
    # overhead of each call to keep the timing model accurate. Returns True on contact.
    def move_blocking(self, q_target, touch=False):
        q_target = np.array(q_target, float)
        q0 = self.q()
        if np.abs(q_target - q0).max() <= 0.002:
            return False
        t0 = now()
        hit = False
        if touch:
            est = self.touch_time(q0, q_target) - self.touch_over
            try:
                hit = bool(self.arm.safe_move_to_touch(q_target, timeout=est + 2.0))
            except TypeError:
                hit = bool(self.arm.safe_move_to_touch(q_target))
            self.touches += 1
        else:
            est = self.pos_time(q0, q_target) - self.over
            self.arm.safe_move_to_position(q_target)
        took = now() - t0
        e = float(np.abs(self.q() - q_target).max())
        self.moves += 1
        self.move_time += took
        if e < 0.01 and not hit:
            if touch:
                self.touch_over = float(np.clip(0.6 * self.touch_over + 0.4 * (took - est), -1.5, 2.5))
            else:
                self.over = float(np.clip(0.7 * self.over + 0.3 * (took - est), 0.3, 2.0))
        self.max_err = max(self.max_err, e)
        self.seg_err = max(self.seg_err, e)
        if e > 0.01 and not touch:
            log("  move stopped %.3f rad short of its target" % e)
            hit = True
        return hit

    def reset_err(self):
        e = self.seg_err
        self.seg_err = 0.0
        return e

    def q(self):
        return np.array(self.arm.get_positions())

    # go: move through the waypoints one blocking move at a time
    def go(self, waypoints, settle=0.08, tol=0.01):
        t0 = now()
        n0 = self.moves
        est = self.path_time([self.q()] + [np.array(w, float) for w in waypoints])
        for w in waypoints:
            self.move_blocking(w)
        if self.moves > n0:
            log("  move %d wp expected %.2f s, took %.2f s, end err %.4f" % (self.moves - n0, est, now() - t0, self.reset_err()))

    # go_guarded: final descent. kind="grasp" uses safe_move_to_touch (stops on contact).
    def go_guarded(self, q_target, kind="place"):
        t0 = now()
        touch = kind == "grasp"
        hit = self.move_blocking(q_target, touch=touch)
        log("  %s descent with %s took %.2f s%s" % (kind, "safe_move_to_touch" if touch else "safe_move_to_position", now() - t0, ", contact" if hit else ""))
        return hit

    # recover: after an unexpected contact: lift 6 cm, then go to q_safe
    def recover(self, q_safe):
        self.sleep_until(now() + 0.3)
        q = self.q()
        Tu = fk_T(q).copy()
        Tu[2, 3] += 0.06
        qu = ik(Tu, q, center_gain=0.0)
        self.go(([qu] if qu is not None else []) + [q_safe])

    def wait_still(self, vel_tol=0.012, hold=0.10, timeout=1.2):
        vel_tol = max(vel_tol, 0.03)
        timeout = min(timeout, 0.3)
        hold = min(hold, 0.08)
        r = rospy.Rate(100)
        t0 = now()
        t_ok = None
        while now() - t0 < timeout and not rospy.is_shutdown():
            v = float(np.abs(np.array(self.arm.get_velocities())).max())
            if v < vel_tol:
                if t_ok is None:
                    t_ok = now()
                elif now() - t_ok >= hold:
                    return True
            else:
                t_ok = None
            r.sleep()
        return False

    def sleep_until(self, t):
        r = rospy.Rate(100)
        while now() < t and not rospy.is_shutdown():
            r.sleep()

    # ---------------- gripper: open_gripper() / close_gripper() only ----------------
    # Each command is called directly; the program waits until the call returns.
    def gripper(self, cmd):
        t0 = now()
        log("  %s_gripper() called" % cmd)
        if cmd == 'open':
            self.arm.open_gripper()
        else:
            self.arm.close_gripper()
        log("  %s_gripper() returned after %.2f s" % (cmd, now() - t0))
        self.opened = cmd == 'open'
        self.busy_until = now()

    # finger gap from the sensor (both fingers added). Logged only, never used for decisions.
    def width(self):
        return float(np.sum(self.arm.get_gripper_state()['position']))

    def ensure_open(self):
        if not self.opened:
            self.gripper('open')
        return True

    def close_on_block(self, issue=True):
        if issue:
            self.gripper('close')
        w = self.width()
        log("close: sensor reads %.4f" % w)
        return w

    def open_release(self):
        self.gripper('open')
        log("open: sensor reads %.4f" % self.width())

    # ---------------- camera ----------------
    # detect: all blocks in the current camera frame, in the robot base frame
    def detect(self):
        T0e = fk_T(self.q())
        out = {}
        for name, P in self.detector.get_detections():
            out[name] = T0e @ self.H_ee_cam @ P
        if PAIR_RECT[0]:
            out = merge_pairs(out, self.halves)
        return out, now()

    # detect_avg: n frames, median position (less noise for the static scan)
    def detect_avg(self, n=6, dt=0.06):
        acc = {}
        last = {}
        for i in range(n):
            dets, t = self.detect()
            for name, T in dets.items():
                acc.setdefault(name, []).append(T[:3, 3].copy())
                last[name] = T
            if i < n - 1:
                self.sleep_until(now() + dt)
        out = {}
        for name, ps in acc.items():
            if len(ps) * 2 >= n:
                T = last[name].copy()
                T[:3, 3] = np.median(np.array(ps), axis=0)
                out[name] = T
        return out, now()


def move_time(rb, qa, qb):
    return rb.pos_time(qa, qb) + 0.05 * float(np.abs(np.array(qb, float) - np.array(qa, float)).max())


# detect_best: several frames of the turntable; per block keep the sighting that is furthest
# along the rotation (compensated by omega to a common time) -> robust to stale frames.
def detect_best(rb, centre, omega, n=5, dt=0.05):
    samples = []
    for i in range(n):
        samples.append(rb.detect())
        if i < n - 1:
            rb.sleep_until(now() + dt)
    out = {}
    t_ref = samples[-1][1]
    for dets, t in samples:
        for name, T in dets.items():
            a = atan2(T[1, 3] - centre[1], T[0, 3] - centre[0]) + omega * (t_ref - t)
            if name not in out:
                out[name] = (a, T, t)
            else:
                d = (a - out[name][0] + pi) % (2 * pi) - pi
                if d * (1.0 if omega >= 0 else -1.0) > 0:
                    out[name] = (a, T, t)
    return {k: (v[1], v[2]) for k, v in out.items()}


def horiz(v):
    v = np.array([v[0], v[1], 0.0])
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


# block_info: centre and the horizontal directions the fingers can close along.
# Cube: both side directions. Flat rectangle: only across its short side.
def block_info(name, Tb):
    R = Tb[:3, :3]
    p = Tb[:3, 3].copy()
    if is_rect(name):
        long_axis = R[:, 0]
        if abs(long_axis[2]) < 0.5:
            la = horiz(long_axis)
            f = np.cross(Z, la)
            return dict(name=name, p=p, rect=True, fingers=[f], long=la, upright=False)
        cols = [c for c in (horiz(R[:, i]) for i in range(1, 3)) if c is not None]
        return dict(name=name, p=p, rect=True, fingers=cols, long=Z.copy(), upright=True)
    k = int(np.argmax(np.abs(R[2, :])))
    idx = [i for i in range(3) if i != k]
    u = horiz(R[:, idx[0]])
    v = np.cross(Z, u)
    return dict(name=name, p=p, rect=False, fingers=[u, v], long=None, upright=False)


# ee_pose: hand pose with the fingers along s*f, tilted by `tilt` toward direction d
def ee_pose(p, f, s, tilt, d):
    y = s * f
    a = -Z * cos(tilt) + d * np.sin(tilt)
    x = np.cross(y, a)
    return pose(p, np.column_stack([x, y, a]))


def tilt_dirs(f, radial):
    d = np.cross(f, Z)
    if np.dot(d, radial) < 0:
        d = -d
    return d


def hand_up_x(T):
    return float(T[2, 0])
