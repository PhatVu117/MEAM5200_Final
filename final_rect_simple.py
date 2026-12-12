# =====================================================================================
# final_rect_simple.py -- MEAM 5200 Pick and Place, Team 15 (gripper: close_gripper only)
# =====================================================================================
# Strategy:
#   1. Static blocks first (guaranteed points): the 3 static cubes go on the CUBE TOWER,
#      the static rectangle lies FLAT on its own RECT STACK next to it.
#   2. Then turntable cubes, one by one, on top of the rectangle.
#   3. A decision loop picks the next job (static / turntable / watch) from the time left.
# Gripper: only open_gripper() / close_gripper(); a grasp is assumed to succeed (no width check).
# A missed block is noticed by the camera check after placing.
#
# Run:  python final_rect_simple.py                 static blocks only (hardware)
#       FULL=1 python final_rect_simple.py          static + turntable
# Settings (environment variables):
#   FULL=1        hardware: also do the turntable (always on in simulation)
#   MATCH         match length in s (default 300; MATCH=180 for 3 minutes)
#   Z_OFFSET      platform height correction in m, from height_test.py (default 0)
#   XC            close the fingers when the block has moved XC m past the grasp point (default 0)
#   CAM_DX        static grasps: move the hand this far (m) toward the camera side of the hand
#                 (+ = toward the camera). Use it if the fingers grip the cubes off-centre.
#   DYN_TILTS     hand tilts (rad) allowed for turntable grasps (default "0,0.35" = 0 and 20 deg)
#   TOWER_X/Y, RECT_X/Y   where the two stacks go (written for blue, mirrored for red)
# Files: kin.py (FK/IK), pnp.py (robot interface), this file (strategy).
# Everything printed also goes to logs/final_<team>_<date>.log.
# Frames: robot base frame. self.s = +1 blue, -1 red: every y below is written for blue.

import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one thread for numpy/numba (steadier timing next to ROS)
import numpy as np
from math import pi, sin, cos, atan2

import rospy
from core.interfaces import ArmController
from core.interfaces import ObjectDetector
from core.utils import time_in_seconds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kin import fk_T, ik, pose, rotz, DOWN, limit_margin, warmup
from pnp import Robot, log, block_info, ee_pose, tilt_dirs, hand_up_x, Z, now, move_time, detect_best, is_rect, block_id
import pnp


# Simulation or real robot? HW=1 / HW=0 forces it, otherwise /use_sim_time (true only in Gazebo).
def _is_sim():
    v = os.environ.get("HW", "")
    if v in ("0", "1"):
        return v == "0"
    try:
        return bool(rospy.get_param("/use_sim_time", False))
    except Exception:
        return True


SIM = _is_sim()
E = os.environ.get

# ---------------- settings you may change on the command line ----------------
FULL = E("FULL", "0") == "1"
DYNAMIC = SIM or FULL                       # do the turntable stage
MATCH = float(E("MATCH", "300"))
Z_OFFSET = float(E("Z_OFFSET", "0"))
XC = float(E("XC", "0.0"))
DYN_TILTS = E("DYN_TILTS", "0,0.35")
CAM_DX = float(E("CAM_DX", "0.0"))
RECT_X = float(E("RECT_X", "0.52"))
RECT_Y = float(E("RECT_Y", "-0.11"))

# ---------------- fixed tuning values ----------------
TABLE_Z = 0.200 + Z_OFFSET                  # platform surface height (m)
BLOCK = 0.0508 if SIM else 0.050            # block size (m)
CLOSE_LAT = 0.3                             # s from "close" until the fingers grip
HOVER_LEAD = 1.25                           # hover pose lead, x descent time
HOVER_SLACK = 1.7                           # spare time needed to reach the hover pose (s)
DYN_AGE = 45.0                              # ignore turntable sightings older than this (s)
LAG = 0.15                                  # camera latency (s)
PRE_H = 0.035                               # hand stops 3.5 cm above the place pose first
PLAT_MARGIN = 0.012                         # flat rectangle stays this far inside the platform edge
CARRY_OK = 8.5                              # accept a turntable plan at once if its carry is <= 8.5 s
KNOT_V = 0.4                                # max joint speed between tracking knots (rad/s)
NAVG = 1 if SIM else 6                      # camera frames averaged for the static scan
OMEGA0 = 0.0523                             # first guess of the turntable speed (rad/s)
pnp.PAIR_RECT[0] = not SIM                  # hardware: two cube tags side by side = rectangle


# =====================================================================================
# Game: match state and all decisions
# =====================================================================================
class Game:
    def __init__(self, robot, team):
        self.rb = robot
        self.s = 1.0 if team == 'blue' else -1.0
        s = self.s
        self.static_c = np.array([0.562, 0.169 * s])      # static platform centre
        self.goal_c = np.array([0.562, -0.169 * s])       # goal platform centre
        self.table_c = np.array([0.0, -0.990 * s])        # turntable centre
        # Two stacks. self.tower / top / top_xy / q_goal_seed / q_goal0 / pl_cache always describe
        # the CURRENT stack (self.cur); select() swaps them, so the planning code works on either.
        self.tower = np.array([float(E("TOWER_X", "0.60")), float(E("TOWER_Y", "-0.24")) * s])
        self.top = TABLE_Z
        self.cur = 'tower'
        self.stacks = {'rect': dict(tower=np.array([RECT_X, RECT_Y * s]), top=TABLE_Z, top_xy=None,
                                    q_goal_seed=None, q_goal0=None, pl_cache={})}
        self.rect_ok = False      # rectangle is on the rect stack -> turntable cubes go there
        self.rect_lost = False    # rect stack failed -> turntable cubes go to the cube tower
        self.count = 0            # blocks placed
        self.omega = OMEGA0       # turntable speed (rad/s)
        self.omega_ok = False
        self.dyn = {}             # last sighting of every turntable block {name: {T, t}}
        self.hist = {}            # angle history per turntable block (to measure omega)
        self.taken = set()        # turntable blocks already grabbed
        self.t_end = None
        self.q_goal_seed = None
        self.q_goal0 = None
        self.pl_cache = {}        # cached placement plans
        self.top_xy = None        # measured x,y of the stack top (from the placement check)
        self.tower_id = 0
        self.static_infos = None
        self.static_done = set()
        self.static_left = 4
        self.bad_static = {}
        self.under_xy = []
        self.empty_scans = 0
        self.q_scan = None        # joint pose for the static scan
        self.q_obs = None         # joint pose for watching the turntable

    def left(self):
        return self.t_end - now()

    # ---------------- the two stacks ----------------
    _STACK_KEYS = ('tower', 'top', 'top_xy', 'q_goal_seed', 'q_goal0', 'pl_cache')

    def select(self, name):
        if name == self.cur:
            return
        saved = {k: getattr(self, k) for k in self._STACK_KEYS}
        for k, v in self.stacks[name].items():
            setattr(self, k, v)
        self.stacks[self.cur] = saved
        self.cur = name

    # the stack that is NOT selected: (x, y of its top, height of its top)
    def other_stack(self):
        o = self.stacks['rect' if self.cur == 'tower' else 'tower']
        xy = o['tower'] if o['top_xy'] is None else o['top_xy']
        return xy, o['top']

    def dyn_target(self):
        return 'rect' if (self.rect_ok and not self.rect_lost) else 'tower'

    # does the hand stay clear of the OTHER stack on the path qa -> qb?
    def other_clear(self, qa, qb, carry=0.0, n=10):
        oxy, otop = self.other_stack()
        if otop < TABLE_Z + 0.5 * BLOCK:
            return True
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        for i in range(0, n + 1):
            q = qa + (qb - qa) * (i / float(n))
            for pt, r in self.hand_spheres(q, carry):
                if pt[2] - r < otop + 0.010 and np.hypot(pt[0] - oxy[0], pt[1] - oxy[1]) < 0.036 + r + 0.012:
                    return False
        return True

    # does a flat rectangle released with hand pose T stay on the goal platform?
    def rect_on_platform(self, T):
        half = 0.125 - PLAT_MARGIN
        for sgn in (1.0, -1.0):
            for w in (1.0, -1.0):
                e = T[:3, 3] + sgn * T[:3, 0] * BLOCK + w * T[:3, 1] * BLOCK / 2
                if abs(e[0] - self.goal_c[0]) > half or abs(e[1] - self.goal_c[1]) > half:
                    return False
        return True

    # mv(): nominal duration of one blocking move; t_desc(): grasp descent + closing latency
    def mv(self):
        return pnp.MIN_DUR / pnp.SPEED_RATIO + self.rb.over

    def t_desc(self):
        return self.rb.desc_nominal() + CLOSE_LAT

    # ---------------- turntable grasp timing ----------------
    # make_knots: hover and grasp poses in time. The hover time is set so that the blocking
    # descent + closing latency ends exactly at the closing time t_close.
    def make_knots(self, Tg, tg, seed, t_desc, t_hold, back):
        rb = self.rb
        knots = self.track_knots(Tg, tg, seed, HOVER_LEAD * rb.desc_nominal(), t_hold, back)
        if knots is None:
            return None
        knots[0] = (self.t_close(Tg, tg) - rb.desc_time(knots[0][1], knots[1][1]) - CLOSE_LAT, knots[0][1], knots[0][2])
        return knots

    # entry_ok: will the OPEN fingers fit around the moving block during the descent?
    # Samples the descent and the predicted block pose at the same moments; the gap needed
    # across the fingers must stay below 40 mm (half the 80 mm opening) minus a margin.
    def entry_ok(self, name, qh, qg, t_start, margin=0.004):
        rb = self.rb
        qh = np.array(qh, dtype=float)
        qg = np.array(qg, dtype=float)
        dur = rb.traj_time(qh, qg)
        h = np.array([BLOCK / 2] * 3)
        if is_rect(name):
            h[0] = BLOCK
        worst = 0.0
        t_shut = rb.desc_time(qh, qg) + CLOSE_LAT
        for tau in list(np.linspace(0.3, 1.0, 15)) + [0.5 + 0.5 * t_shut / dur, t_shut / dur]:
            sfrac = 1.0 if tau >= 1.0 else 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            T = fk_T(qh + (qg - qh) * sfrac)
            Tb = self.block_at(name, t_start + tau * dur)
            d = T[:3, :3].T @ (Tb[:3, 3] - T[:3, 3])
            Rb = T[:3, :3].T @ Tb[:3, :3]
            hx = float(np.abs(Rb[0, :]) @ h)
            hy = float(np.abs(Rb[1, :]) @ h)
            hz = float(np.abs(Rb[2, :]) @ h)
            if d[2] - hz > 0.014 or abs(d[0]) - hx > 0.013:
                continue
            need = abs(float(d[1])) + hy
            worst = max(worst, need)
            if need > 0.040 - margin:
                return False, worst
        return True, worst

    # t_close: grasp time + XC / block speed (close once the block is XC further into the fingers)
    def t_close(self, Tg, tg):
        v = abs(self.omega) * float(np.linalg.norm(Tg[:2, 3] - self.table_c))
        return tg + XC / max(v, 0.004)

    # ---------------- collision checks for carrying ----------------
    # obst_pts: points to avoid for a block (a rectangle: centre and both ends)
    def obst_pts(self, name, T):
        p = T[:3, 3]
        if not is_rect(name):
            return [p.copy()]
        la = T[:3, 0]
        return [p.copy(), p + la * BLOCK / 2, p - la * BLOCK / 2]

    # lift_free: the lift qa -> qb must not dip and must stay 4.5 cm from neighbouring blocks
    def lift_free(self, qa, qb, obst, carry):
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        za = fk_T(qa)[2, 3]
        for sfrac in (0.03, 0.08, 0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0):
            q = qa + (qb - qa) * sfrac
            if fk_T(q)[2, 3] < za - 0.0005:
                return "dips"
            for pt, r in self.hand_spheres(q, carry):
                for o in obst:
                    if np.linalg.norm(pt - o) < r + 0.045:
                        return "passes a neighbour"
        return ""

    # drop_straight: is qa -> qb a clean vertical drop (x,y within 8 mm, z only going down)?
    def drop_straight(self, qa, qb):
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        pb = fk_T(qb)[:3, 3]
        z_prev = None
        for sfrac in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9):
            p = fk_T(qa + (qb - qa) * sfrac)[:3, 3]
            if np.hypot(p[0] - pb[0], p[1] - pb[1]) > 0.008 or (z_prev is not None and p[2] > z_prev + 0.0005):
                return False
            z_prev = p[2]
        return True

    # carry_wps: route from the grasp to the place pre-pose. Options in order: direct,
    # "from 10/16/22 cm above" (then a vertical drop), "lift first" (via the pose above the
    # grasp) and combinations; the first that passes lift_free and path_clear wins.
    # On hardware only routes that lift first are allowed.
    def carry_wps(self, pl, via, obst):
        rb = self.rb
        start = rb.q()
        carry = 0.034
        qp = pl['qp']
        tail = [pl['qpre']]
        opts = [("direct", [], tail)]
        tops = []
        for dz in (0.10, 0.16, 0.22):
            Tt = fk_T(qp).copy()
            Tt[2, 3] += dz
            qt = ik(Tt, pl['qpre'], center_gain=0.0)
            if qt is not None and self.drop_straight(qt, qp):
                tops.append((dz, qt))
        for dz, qt in tops:
            opts.append(("from %.0f cm above" % (dz * 100), [], [qt]))
        if via is not None:
            opts.append(("lift first", [via], tail))
            for dz, qt in tops:
                opts.append(("lift first, from %.0f cm above" % (dz * 100), [via], [qt]))
        if not rb.sim and via is not None:
            opts = [o for o in opts if o[1]]
        why = []
        for label, head, tl in opts:
            seq = [start] + head + tl
            bad = self.lift_free(seq[0], seq[1], obst, carry)
            if not bad and not all(self.path_clear(u, v, carry) for u, v in zip(seq[:-1], seq[1:])):
                bad = "passes the tower"
            if not bad:
                if why:
                    log("  carry: %s (%s)" % (label, "; ".join(why)))
                return head + tl
            why.append("%s %s" % (label, bad))
        log("  carry: no checked route (%s), using the default" % "; ".join(why))
        return ([via] if via is not None else []) + tail

    # scan_pose: hand pointing down with yaw `yaw` at height z, CAMERA (not hand) above cam_xy
    def scan_pose(self, cam_xy, z, yaw):
        R = rotz(yaw) @ DOWN
        cam = getattr(self.rb, 'H_ee_cam', None)
        off = R @ (np.array([cam[0, 3], cam[1, 3], 0.0]) if cam is not None else np.array([0.04243, 0.0, 0.0]))
        p = np.array([cam_xy[0] - off[0], cam_xy[1] - off[1], z])
        return pose(p, R)

    # cam_dir: horizontal unit vector from the hand centre toward the camera, for hand pose T
    def cam_dir(self, T):
        cam = getattr(self.rb, 'H_ee_cam', None)
        v = np.array([cam[0, 3], cam[1, 3], 0.0]) if cam is not None else np.array([1.0, 0.0, 0.0])
        w = T[:3, :3] @ v
        w[2] = 0.0
        return w / np.linalg.norm(w)

    # solve: IK with several seeds, first success wins
    def solve(self, T, seeds):
        for sd in seeds:
            if sd is None:
                continue
            q = ik(T, sd)
            if q is not None:
                return q
        return None

    # ---------------- placing ----------------
    # plan_place: how to put the held block on the current stack.
    #   tilt = hand tilt of the grasp (the block keeps it); rect = holding the rectangle.
    # Target = stack top + half a block + 3 mm. If the placement check found the top off-centre
    # (top_xy), aim 12 mm from it toward the stack axis to pull a leaning stack back.
    # Poses: qp place, qpre 3.5 cm above, qret 8 cm back, qview further back (to look at it).
    # Cost = predicted move time (+2 s near joint limits); the cheapest hand orientation wins.
    def plan_place(self, tilt, c, rect=False, q_from=None):
        rb = self.rb
        txy = self.tower.copy()
        if self.top_xy is not None:
            off = self.tower - self.top_xy
            n_off = np.linalg.norm(off)
            if n_off > 0.012:
                txy = self.top_xy + off / n_off * 0.012
        p = np.array([txy[0], txy[1], self.top + BLOCK / 2 + 0.003])
        rad = np.array([self.tower[0], self.tower[1], 0.0])
        rad /= np.linalg.norm(rad)
        tan = np.cross(Z, rad)
        q_ref = rb.q() if q_from is None else q_from
        best = None
        # fingers along the tangent; on the rect stack also along the radial direction
        # (the wide hand body then stays clear of the cube tower beside it)
        frames = []
        for y in ((tan, -tan, rad, -rad) if (self.cur == 'rect' and tilt < 1e-3) else (tan, -tan)):
            a = -Z * cos(tilt) + rad * sin(tilt)
            x = np.cross(y, a)
            if tilt > 1e-3 and x[2] * c < 0:
                continue
            frames.append(np.column_stack([x, y, a]))
        for R in frames:
            y, a = R[:, 1], R[:, 2]
            key = float(np.dot(y, tan)) > 0
            T = pose(p, R)
            seeds = [sd for sd in (self.q_goal_seed, self.q_goal0, rb.q()) if sd is not None]
            qp = self.solve(T, seeds)
            if qp is None:
                continue
            carry = 0.032
            # pre / retreat / view poses with small IK steps (center_gain=0 keeps the arm shape)
            Tpre = T.copy()
            Tpre[2, 3] += PRE_H
            qpre = ik(Tpre, qp, center_gain=0.0)
            if qpre is None:
                Tpre = T.copy()
                Tpre[:3, 3] -= a * 0.06
                qpre = ik(Tpre, qp, center_gain=0.0)
            if qpre is None:
                continue
            Tret = T.copy()
            Tret[:3, 3] -= a * 0.08
            qret = ik(Tret, qp, center_gain=0.0)
            if qret is None:
                Tret = T.copy()
                Tret[:3, 3] -= a * 0.05
                qret = ik(Tret, qp, center_gain=0.0)
            if qret is None:
                continue
            qview = None
            for back in ((0.24, 0.20, 0.16) if rect else (0.16, 0.13)):
                Tv = T.copy()
                Tv[:3, 3] -= a * back
                qview = ik(Tv, qret, center_gain=0.0)
                if qview is not None:
                    break
            # a flat rectangle must not overhang the platform; descent, release and retreat
            # must keep the hand away from the OTHER stack
            if rect and not self.rect_on_platform(T):
                continue
            if not (self.other_clear(qpre, qp, carry) and self.other_clear(qp, qret)
                    and (qview is None or self.other_clear(qret, qview))):
                continue
            m = move_time(rb, q_ref, qp) + (2.0 if limit_margin(qp) < 0.12 else 0.0)
            if best is None or m < best['cost']:
                best = dict(qp=qp, qpre=qpre, qret=qret, qview=qview, m=m, cost=m, y=y.copy(), tilt=tilt, target=p.copy(), key=key)
        return best

    # hand_spheres: the hand as spheres (fingertips, palm, body, wrist) + optional carried block
    def hand_spheres(self, q, carry=0.0):
        T = fk_T(q)
        p, x, y, a = T[:3, 3], T[:3, 0], T[:3, 1], T[:3, 2]
        pts = [(p + y * 0.045, 0.02), (p - y * 0.045, 0.02), (p - a * 0.16, 0.05), (p - a * 0.075 + x * 0.06, 0.035), (p - a * 0.075 - x * 0.06, 0.035)]
        for k in (-0.075, -0.0375, 0.0, 0.0375, 0.075):
            pts.append((p - a * 0.075 + y * k, 0.04))
        if carry > 0:
            pts.append((p, carry))
        return pts

    # path_clear: sample qa -> qb; no sphere may come below a stack top + 8 mm inside that
    # stack's column (radius 36 mm + sphere + 12 mm). Checks both stacks.
    def path_clear(self, qa, qb, carry=0.0, n=10, top=None):
        top = self.top if top is None else top
        txy = self.tower if self.top_xy is None else self.top_xy
        cols = [(txy, top), self.other_stack()]
        cols = [(xy, t) for xy, t in cols if t >= TABLE_Z + 0.5 * BLOCK]
        if not cols:
            return True
        qa = np.array(qa, dtype=float)
        qb = np.array(qb, dtype=float)
        for i in range(1, n + 1):
            q = qa + (qb - qa) * (i / float(n))
            for pt, r in self.hand_spheres(q, carry):
                for cxy, ctop in cols:
                    if pt[2] - r < ctop + 0.008 and np.hypot(pt[0] - cxy[0], pt[1] - cxy[1]) < 0.036 + r + 0.012:
                        return False
        return True

    # exit_wps: leaving the stack toward `dest`. If the straight path clips the stack, add a
    # lift of 10 or 18 cm and/or a detour pose beside it; first clear option wins.
    def exit_wps(self, retreat, dest):
        rb = self.rb
        start = np.array(retreat if retreat is not None else rb.q(), dtype=float)
        base = [retreat] if retreat is not None else []
        if self.path_clear(start, dest):
            return base
        T = fk_T(start)
        lifts = []
        for dz in (0.10, 0.18):
            Tl = T.copy()
            Tl[2, 3] = max(T[2, 3], self.top + 0.04) + dz
            ql = ik(Tl, start, center_gain=0.0)
            if ql is not None:
                lifts.append(ql)
        rad = np.array([self.tower[0], self.tower[1], 0.0])
        rad /= np.linalg.norm(rad)
        tan = np.cross(Z, rad)
        qx = None
        for y in (tan, -tan):
            ax = -Z * cos(0.6) + rad * sin(0.6)
            Tx = pose(np.array([self.tower[0], self.tower[1], self.top + 0.16]) - rad * 0.14, np.column_stack([np.cross(y, ax), y, ax]))
            qc = ik(Tx, start)
            if qc is not None and (qx is None or np.abs(qc - start).max() < np.abs(qx - start).max()):
                qx = qc
        options = [[l] for l in lifts] + ([[qx]] if qx is not None else []) + [[l, qx] for l in lifts if qx is not None]
        for opt in options:
            seq = [start] + opt + [dest]
            if all(self.path_clear(u, v) for u, v in zip(seq[:-1], seq[1:])):
                log("  detour around the tower (%d extra waypoint%s)" % (len(opt), "" if len(opt) == 1 else "s"))
                return base + opt
        log("  no clear way around the tower found, lifting first")
        return base + (options[-1] if options else [])

    # grasp_candidates: every (tilt, finger direction, sign, tilt direction); tilts point outward
    def grasp_candidates(self, info, tilts):
        p = info['p']
        rad = np.array([p[0], p[1], 0.0])
        rad /= np.linalg.norm(rad)
        out = []
        for tilt in tilts:
            for f in info['fingers']:
                d = tilt_dirs(f, rad)
                if tilt > 1e-3 and np.dot(d, rad) < 0.5:
                    continue
                for sg in (1.0, -1.0):
                    out.append((tilt, f, sg, d))
        return out

    # place(): carry the held block to the current stack and release it.
    #   1. carry along a checked route (carry_wps)
    #   2. turntable blocks: shift the place pose by `off` (how far the block sat from the
    #      predicted spot) so the BLOCK lands on the stack axis
    #   3. descent with safe_move_to_position, open_gripper(), stack top += one block
    #   4. placement check: look at the block from qview; small error -> remember the measured
    #      top x,y; large error -> tower_lost(). Returns where the arm ended.
    def place(self, pl, rect=False, name=None, via=None, obst=None, off=None):
        rb = self.rb
        rb.go(self.carry_wps(pl, via, obst or []), settle=0.05, tol=0.006)
        rb.wait_still(vel_tol=0.05, hold=0.08, timeout=0.6)
        delta = 0.0      # finger readings are not trusted: no off-centre correction
        Tp = fk_T(pl['qp'])
        shift = -delta * Tp[:3, 1]
        shift[2] = 0.0
        along = 0.0
        if off is not None and 0.002 < np.hypot(off[0], off[2]) < 0.02:
            shift = shift - (Tp[:3, 0] * off[0] + Tp[:3, 2] * off[2])
            along = float(off[0])
        if np.linalg.norm(shift) > 0.0015:
            fixed = {}
            ok = True
            for k in ('qp', 'qpre', 'qret', 'qview'):
                if pl.get(k) is None:
                    fixed[k] = None
                    continue
                Tk = fk_T(pl[k])
                Tk[:3, 3] += shift
                qk = ik(Tk, pl[k], center_gain=0.0)
                if qk is None:
                    if k in ('qp', 'qpre'):
                        ok = False
                        break
                    fixed[k] = pl[k]
                else:
                    fixed[k] = qk
            if ok:
                pl = dict(pl)
                pl.update(fixed)
                log("  block sits %+.1f mm off centre between the fingers and %+.1f mm along them, hand shifted to compensate" % (delta * 1e3, along * 1e3))
        contact = rb.go_guarded(pl['qp'])
        rb.wait_still(hold=0.08, timeout=0.6)
        if contact:
            log("contact during final descent, releasing here")
        rb.open_release()
        rb.sleep_until(now() + 0.12)
        expect = np.array([pl['target'][0], pl['target'][1], self.top + BLOCK / 2])
        self.top += BLOCK
        self.count += 1
        if rect and self.cur == 'rect':
            self.rect_ok = True            # turntable cubes now go on top of the rectangle
        self.q_goal_seed = pl['qp']
        log("placed #%d, tower top %.3f, max track err %.3f" % (self.count, self.top, rb.max_err))
        if name is not None and pl.get('qview') is not None:
            rb.go([pl['qview']], settle=0.05, tol=0.004)
            rb.wait_still()
            dets, t = rb.detect()
            if name in dets:
                p = dets[name][:3, 3]
                e = p - expect
                log("  verify %s: placed error dx %+.1f dy %+.1f dz %+.1f mm" % (name, e[0] * 1e3, e[1] * 1e3, e[2] * 1e3))
                if abs(e[2]) > 0.02 or np.hypot(e[0], e[1]) > 0.03:
                    self.tower_lost(dets)
                else:
                    if rb.sim:
                        self.top = float(p[2]) + BLOCK / 2
                    self.top_xy = np.array([p[0], p[1]])
                    self.pl_cache = {}
            else:
                log("  verify %s: not visible" % name)
            return pl['qview']
        return pl['qret']

    # tower_lost: the placed block is not where expected. Re-read the stack height from blocks
    # on its axis. Nothing there: rect stack -> give it up (turntable cubes go to the cube
    # tower); cube tower -> start a new tower at another spot.
    def tower_lost(self, dets):
        if self.cur == 'rect':
            best = None
            for n, T in dets.items():
                p = T[:3, 3]
                if np.hypot(p[0] - self.tower[0], p[1] - self.tower[1]) < 0.04 and p[2] > TABLE_Z:
                    if best is None or p[2] > best:
                        best = p[2]
            if best is not None:
                self.top = TABLE_Z + BLOCK * round((best + BLOCK / 2 - TABLE_Z) / BLOCK)
                log("  rect stack problem: top reset to %.3f from detection" % self.top)
            else:
                self.rect_lost = True
                log("  rect stack lost: turntable blocks go to the cube tower from now on")
            self.pl_cache = {}
            self.top_xy = None
            return
        best = None
        for n, T in dets.items():
            p = T[:3, 3]
            if np.hypot(p[0] - self.tower[0], p[1] - self.tower[1]) < 0.03 and p[2] > TABLE_Z:
                zt = p[2] + (BLOCK / 2 if (is_rect(n) and abs(T[2, 0]) > 0.7) else 0.0)
                if best is None or zt > best:
                    best = zt
        if best is not None:
            self.top = TABLE_Z + BLOCK * round((best + BLOCK / 2 - TABLE_Z) / BLOCK)
            log("  tower problem: top reset to %.3f from detection" % self.top)
        else:
            self.tower_id += 1
            alts = [np.array([0.50, -0.20]), np.array([0.50, -0.32]), np.array([0.62, -0.26])]
            rsx = self.stacks['rect']['tower']     # never next to the rect stack
            alts = [v for v in alts if np.hypot(v[0] - rsx[0], v[1] * self.s - rsx[1]) > 0.15] or alts
            a = alts[self.tower_id % len(alts)]
            self.tower = np.array([a[0], a[1] * self.s])
            self.top = TABLE_Z
            self.q_goal_seed = None
            log("  tower problem: no block on axis, starting a new tower at %s" % np.round(self.tower, 3).tolist())
        self.pl_cache = {}
        self.top_xy = None

    # static_cycle: pick ONE static block and place it.
    #   1. scan (first time, or after a stacked block was taken): detect static blocks
    #   2. a block lying UNDER a stacked block is the rectangle (hardware tags may not say "rect")
    #   3. cubes before the rectangle, highest first; height snapped to a block level
    #   4. top-down grasp candidates, each with a placement plan; +5 s if the fingers would
    #      open toward a neighbour closer than 16 cm; cheapest wins
    #   5. 9 cm above -> safe_move_to_touch descent (contact too high -> back off) -> close -> place
    def static_cycle(self, retreat):
        rb = self.rb
        q_scan = self.q_scan
        if self.static_infos is None:
            rb.go(self.exit_wps(retreat, q_scan) + [q_scan], settle=0.05, tol=0.004)
            retreat = None
            rb.wait_still()
            dets, t = rb.detect_avg(NAVG) if NAVG > 1 else rb.detect()
            found = {n: T for n, T in dets.items() if 'static' in n and np.linalg.norm(T[:2, 3] - self.static_c) < 0.2 and T[2, 3] > TABLE_Z - 0.02}
            for n, T in found.items():
                if T[2, 3] > TABLE_Z + BLOCK * 1.1 and all(np.linalg.norm(T[:2, 3] - u) > 0.03 for u in self.under_xy):
                    self.under_xy.append(T[:2, 3].copy())
            for n, T in found.items():
                if T[2, 3] < TABLE_Z + BLOCK * 0.9 and not is_rect(n) and any(np.linalg.norm(T[:2, 3] - u) < 0.075 for u in self.under_xy):
                    if not any(np.linalg.norm(T2[:2, 3] - T[:2, 3]) < 0.075 and T2[2, 3] > TABLE_Z + BLOCK * 1.1 for T2 in found.values()):
                        pnp.RECT_IDS.add(block_id(n))
                        log("  %s was under a stacked block, treating it as the rectangular block" % n)
            self.static_infos = [block_info(n, T) for n, T in found.items()]
            for i in self.static_infos:
                i['T'] = found[i['name']]
            if not rb.sim:
                log("  static scan: " + ", ".join("%s (%.3f %.3f %.3f)%s" % (i['name'], i['p'][0], i['p'][1], i['p'][2], " RECT" if i['rect'] else "") for i in self.static_infos))
        infos = [i for i in self.static_infos if i['name'] not in self.static_done and self.bad_static.get(i['name'], 0) < 2]
        self.static_left = len(infos)
        if not infos:
            if not rb.sim and self.empty_scans < 2 and len(self.static_done) < 3:
                self.empty_scans += 1
                self.static_left = 1
                self.static_infos = None
                log("  no static block to pick in this scan, looking again")
            return retreat
        self.empty_scans = 0
        info = sorted(infos, key=lambda i: (i['rect'], -i['p'][2]))[0]
        self.select('rect' if info['rect'] else 'tower')
        p = info['p'].copy()
        p[2] = TABLE_Z + BLOCK / 2 + BLOCK * round((p[2] - TABLE_Z - BLOCK / 2) / BLOCK)
        info['p'] = p
        others = [o['p'] for o in infos if o is not info and abs(o['p'][2] - p[2]) < 0.03]
        best = None
        for tilt, f, sg, d in self.grasp_candidates(info, [0.0]):
            Tg = ee_pose(p, f, sg, tilt, d)
            if CAM_DX != 0.0:
                Tg[:3, 3] += CAM_DX * self.cam_dir(Tg)
            qg = self.solve(Tg, [q_scan, rb.q()])
            if qg is None:
                continue
            Tpre = Tg.copy()
            Tpre[2, 3] += 0.09
            qpre = ik(Tpre, qg, center_gain=0.0)
            if qpre is None:
                continue
            pl = self.plan_place(tilt, hand_up_x(Tg), info['rect'], q_from=qg)
            if pl is None:
                continue
            m = move_time(rb, rb.q(), qg) + pl['m'] + (2.0 if limit_margin(qg) < 0.12 else 0.0)
            for o in others:
                v = o[:2] - p[:2]
                dist = np.linalg.norm(v)
                if dist < 0.16 and abs(np.dot(v / dist, f[:2])) > 0.5:
                    m += 5.0
            if best is None or m < best['m']:
                best = dict(qg=qg, qpre=qpre, pl=pl, m=m, Tg=Tg)
        if best is None:
            log("no plan for", info['name'])
            self.static_done.add(info['name'])
            self.static_left -= 1
            return None
        rb.go(self.exit_wps(retreat, best['qpre']) + [best['qpre']], settle=0.05, tol=0.01)
        rb.ensure_open()
        rb.wait_still(vel_tol=0.03, hold=0.1, timeout=0.8)
        touched = rb.go_guarded(best['qg'], kind="grasp")
        rb.wait_still(hold=0.08, timeout=0.6)
        short = float(fk_T(rb.q())[2, 3] - fk_T(best['qg'])[2, 3])
        if touched and short > 0.008:
            log("touched something %.0f mm above the grasp height on %s, backing off" % (short * 1e3, info['name']))
            self.bad_static[info['name']] = self.bad_static.get(info['name'], 0) + 1
            rb.go([best['qpre']], settle=0.1, tol=0.01)
            self.static_infos = None
            return best['qpre']
        w = rb.close_on_block()
        log("static grasp", info['name'], "width %.4f" % w)
        self.static_done.add(info['name'])
        self.static_left -= 1
        if not rb.sim and p[2] > TABLE_Z + BLOCK:
            self.static_infos = None       # a stacked block was taken: scan again next time
        obst = [pt for o in (self.static_infos or infos) if o is not info and o['name'] not in self.static_done for pt in self.obst_pts(o['name'], o['T'])]
        return self.place(best['pl'], info['rect'], info['name'], via=best['qpre'], obst=obst)

    # ---------------- turntable model ----------------
    # block_at: predicted pose at time t = last sighting rotated by omega * (t - t_seen)
    def block_at(self, name, t):
        rec = self.dyn[name]
        Tb, t0 = rec['T'], rec['t']
        dth = rec.get('w', self.omega) * (t - t0)
        R = rotz(dth)
        T = np.eye(4)
        T[:3, :3] = R @ Tb[:3, :3]
        c = np.array([self.table_c[0], self.table_c[1], 0.0])
        T[:3, 3] = c + R @ (Tb[:3, 3] - c)
        T[2, 3] = TABLE_Z + BLOCK / 2
        return T

    def on_table(self, T):
        return np.linalg.norm(T[:2, 3] - self.table_c) < 0.33 and T[2, 3] < TABLE_Z + 0.06

    # observe: look at the turntable and update every block's last sighting. Once a block has
    # been tracked for >= 6 s, its angle drift refines omega (median over blocks).
    # Returns how many turntable blocks are visible.
    def observe(self, dt=0.3):
        rb = self.rb
        c = self.table_c
        ang = lambda T: atan2(T[1, 3] - c[1], T[0, 3] - c[0])
        wrap = lambda a: (a + pi) % (2 * pi) - pi
        rb.wait_still()
        best = detect_best(rb, c, self.omega, n=max(3, int(dt / 0.05)), dt=0.05)
        seen = []
        rates = []
        for n, (T, t) in best.items():
            if 'dynamic' not in n or n in self.taken or not self.on_table(T):
                continue
            seen.append(n)
            r = float(np.linalg.norm(T[:2, 3] - c))
            h = self.hist.setdefault(n, [])
            if h and abs(h[-1][2] - r) > 0.012:
                del h[:]
            h.append((t, ang(T), r))
            while h and t - h[0][0] > 45.0:
                h.pop(0)
            if len(h) >= 2 and t - h[0][0] >= 6.0:
                gap = t - h[0][0]
                res = wrap(ang(T) - h[0][1] - self.omega * gap)
                if abs(res) < 0.3:
                    rates.append(self.omega + res / gap)
            self.dyn[n] = dict(T=T, t=t - LAG)
        if rates:
            self.omega = float(np.median(rates))
            self.omega_ok = True
        for n in list(self.dyn):
            if n not in self.taken and n not in seen and now() - self.dyn[n]['t'] > 60.0:
                del self.dyn[n]
        return len(seen)

    # measure_omega: first speed estimate from two looks 2 s apart (accepted if 0.015-0.1 rad/s)
    def measure_omega(self, gap=2.0):
        rb = self.rb
        c = self.table_c
        ang = lambda T: atan2(T[1, 3] - c[1], T[0, 3] - c[0])
        rb.wait_still()
        a = detect_best(rb, c, self.omega, n=4, dt=0.05)
        rb.sleep_until(now() + gap)
        b = detect_best(rb, c, self.omega, n=4, dt=0.05)
        rates = []
        for n, (T2, t2) in b.items():
            if n in a and 'dynamic' in n and self.on_table(T2) and self.on_table(a[n][0]) and t2 - a[n][1] > 0.5 * gap:
                d = (ang(T2) - ang(a[n][0]) + pi) % (2 * pi) - pi
                rates.append(d / (t2 - a[n][1]))
        if rates:
            w = float(np.median(rates))
            if 0.015 < abs(w) < 0.1:
                self.omega = w
                self.omega_ok = True
        seen = 0
        for n, (T2, t2) in b.items():
            if 'dynamic' in n and n not in self.taken and self.on_table(T2):
                self.dyn[n] = dict(T=T2, t=t2 - LAG)
                self.hist.setdefault(n, []).append((t2, ang(T2), float(np.linalg.norm(T2[:2, 3] - c))))
                seen += 1
        log("turntable speed measured: %.4f rad/s from %d blocks" % (self.omega, len(rates)))
        return seen

    # place_cached: placement plans are cached per stack height / tilt / side (planning is slow)
    def place_cached(self, tilt, c, rect, q_from):
        key = (self.count, round(tilt, 3), c > 0, rect)
        if key not in self.pl_cache:
            self.pl_cache[key] = self.plan_place(tilt, c, rect, q_from=q_from)
        return self.pl_cache[key]

    # track_knots: hover pose (t_desc before tg, `back` back along the approach) and the grasp
    # pose at tg, +0.45, +0.9 and +t_hold rotated with the turntable. A plan is rejected if the
    # joints would need more than KNOT_V between knots.
    def track_knots(self, Tg, tg, seed, t_desc, t_hold, back):
        c3 = np.array([self.table_c[0], self.table_c[1], 0.0])
        a = Tg[:3, 2]
        knots = []
        for dtk, bk in ((-t_desc, back), (0.0, 0.0), (0.45, 0.0), (0.9, 0.0), (t_hold, 0.0)):
            Rk = rotz(self.omega * dtk)
            Tk = np.eye(4)
            Tk[:3, :3] = Rk @ Tg[:3, :3]
            Tk[:3, 3] = c3 + Rk @ (Tg[:3, 3] - c3) - (Rk @ a) * bk
            qk = ik(Tk, seed if not knots else knots[-1][1], max_iter=60, center_gain=0.0)
            if qk is None:
                return None
            knots.append((tg + dtk, qk, Tk))
        for (ta, qa, _), (tb, qb, _) in zip(knots[:-1], knots[1:]):
            if np.abs(qb - qa).max() / (tb - ta) > KNOT_V:
                return None
        return knots

    # plan_dynamic: WHEN and HOW to grab turntable block `name`. For grasp times tg = t_min,
    # t_min+1, ...: predicted pose (skip if out of reach), grasp candidates (small tilt first,
    # hand x along the block's motion so it slides into the open fingers), IK, entry_ok,
    # enough time to reach the hover, a placement plan and a lift pose 8 cm above the grasp.
    # The first plan whose carry takes <= CARRY_OK s is returned, else the best slow one.
    def plan_dynamic(self, name, tilts, t_min, t_desc=None, t_hold=1.3, horizon=14.0, step=1.0, back=0.14):
        t_desc = self.t_desc() if t_desc is None else t_desc
        rb = self.rb
        qr = rb.q()
        shoulder = np.array([0.0, 0.0, 0.333])
        for tg in np.arange(t_min, t_min + horizon, step):
            Tb = self.block_at(name, tg)
            info = block_info(name, Tb)
            p = info['p']
            if np.hypot(p[0], p[1]) > 0.87:
                continue
            rel = p[:2] - self.table_c
            up = -np.array([-rel[1], rel[0]]) * (1.0 if self.omega >= 0 else -1.0)
            cands = self.grasp_candidates(info, tilts)
            cands.sort(key=lambda cd: (tilts.index(cd[0]), -float(np.dot(ee_pose(p, cd[1], cd[2], cd[0], cd[3])[:2, 0], up))))
            slow = None
            for tilt, f, sg, d in cands:
                Tg = ee_pose(p, f, sg, tilt, d)
                a = Tg[:3, 2]
                if abs(float(np.dot(Tg[:2, 0], up))) < 0.7 * np.linalg.norm(Tg[:2, 0]) * np.linalg.norm(up):
                    continue
                if np.linalg.norm(p - a * 0.21 - shoulder) > 0.85:
                    continue
                qg = self.solve(Tg, [self.q_table_seed, qr])
                if qg is None:
                    continue
                knots = self.make_knots(Tg, tg, qg, t_desc, t_hold, back)
                if knots is None:
                    continue
                fits, need = self.entry_ok(name, knots[0][1], knots[1][1], knots[0][0])
                if not fits:
                    continue
                dur = rb.path_time([qr, knots[0][1]])
                if now() + dur + HOVER_SLACK > knots[0][0]:
                    continue
                pl = self.place_cached(tilt, hand_up_x(Tg), info['rect'], knots[1][1])
                if pl is None:
                    continue
                kl = knots[1]
                Tl = kl[2].copy()
                Tl[2, 3] += 0.08
                ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                if ql is None:
                    Tl = kl[2].copy()
                    Tl[:3, 3] -= Tl[:3, 2] * 0.08
                    ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                if ql is None:
                    continue
                res = dict(name=name, tg=tg, knots=knots, pl=pl, ql=ql, tilt=tilt, dur=dur, cand=(tilt, f, sg, d), t_desc=t_desc, t_hold=t_hold, back=back, rect=info['rect'])
                if pl['m'] <= CARRY_OK:
                    return res
                if slow is None or pl['m'] < slow['pl']['m']:
                    slow = res
            if slow is not None:
                return slow
        return None

    # earliest: first time (0.5 s steps) the block is inside the reach radius
    def earliest(self, name, t_min, horizon=22.0, step=0.5):
        for tg in np.arange(t_min, t_min + horizon, step):
            p = self.block_at(name, tg)[:3, 3]
            if np.hypot(p[0], p[1]) < 0.86:
                return float(tg)
        return None

    # refine: at the hover pose, look at the target again (camera is close now) and update
    # the grasp if the new plan is close to the old one
    def refine(self, pln):
        rb = self.rb
        name = pln['name']
        if not rb.wait_still(vel_tol=0.05, hold=0.06, timeout=max(0.05, pln['knots'][0][0] - now() - 0.25)):
            log("  no refine: arm not still in time")
            return False
        best = detect_best(rb, self.table_c, self.omega, n=4, dt=0.04)
        if name not in best or not self.on_table(best[name][0]):
            log("  no refine: %s not visible from hover" % name)
            return False
        for n2, (T2, t2) in best.items():
            if n2 != name and 'dynamic' in n2 and n2 not in self.taken and self.on_table(T2):
                self.dyn[n2] = dict(T=T2, t=t2 - LAG)
        dets = {name: best[name][0]}
        t = best[name][1]
        old = self.block_at(name, t - LAG)
        self.dyn[name] = dict(T=dets[name], t=t - LAG)
        Tb = self.block_at(name, pln['tg'])
        info = block_info(name, Tb)
        tilt, f0, sg, d0 = pln['cand']
        best = None
        for f in info['fingers']:
            for sgn in (1.0, -1.0):
                rad = np.array([info['p'][0], info['p'][1], 0.0])
                rad /= np.linalg.norm(rad)
                d = tilt_dirs(f, rad)
                Tg = ee_pose(info['p'], f, sgn, tilt, d)
                dev = np.linalg.norm(Tg[:3, :3] - pln['knots'][1][2][:3, :3])
                if best is None or dev < best[0]:
                    best = (dev, Tg)
        if best is None or best[0] > 0.6:
            return False
        knots = self.make_knots(best[1], pln['tg'], pln['knots'][1][1], pln['t_desc'], pln['t_hold'], pln['back'])
        if knots is None or np.abs(knots[1][1] - pln['knots'][1][1]).max() > 0.12 or np.abs(knots[0][1] - pln['knots'][0][1]).max() > 0.12:
            return False
        shift = np.linalg.norm(old[:2, 3] - dets[name][:2, 3])
        log("  refined %s at hover: prediction was off by %.1f mm" % (name, shift * 1e3))
        pln['knots'] = knots
        return True

    # ambush: the sighting is old and the block is not visible from the hover: wait there until
    # it comes into view, then reschedule the grasp a little ahead of it
    def ambush(self, pln, wait=5.0):
        rb = self.rb
        name = pln['name']
        t_end = now() + wait
        rb.wait_still(vel_tol=0.05, hold=0.06, timeout=0.8)
        tilt, f0, sg0, d0 = pln['cand']
        while now() < t_end and not rospy.is_shutdown():
            best = detect_best(rb, self.table_c, self.omega, n=3, dt=0.04)
            if name in best and self.on_table(best[name][0]):
                self.dyn[name] = dict(T=best[name][0], t=best[name][1] - LAG)
                for extra in (self.mv() + 0.8, self.mv() + 1.6):
                    tg = now() + self.t_desc() + extra
                    info = block_info(name, self.block_at(name, tg))
                    choice = None
                    for f in info['fingers']:
                        for sgn in (1.0, -1.0):
                            rad = np.array([info['p'][0], info['p'][1], 0.0])
                            rad /= np.linalg.norm(rad)
                            Tg = ee_pose(info['p'], f, sgn, tilt, tilt_dirs(f, rad))
                            dev = np.linalg.norm(Tg[:3, :3] - fk_T(rb.q())[:3, :3])
                            if choice is None or dev < choice[0]:
                                choice = (dev, Tg)
                    if choice is None or choice[0] > 0.8:
                        continue
                    knots = self.make_knots(choice[1], tg, rb.q(), pln['t_desc'], pln['t_hold'], pln['back'])
                    if knots is None:
                        continue
                    kl = knots[1]
                    Tl = kl[2].copy()
                    Tl[2, 3] += 0.08
                    ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                    if ql is None:
                        Tl = kl[2].copy()
                        Tl[:3, 3] -= Tl[:3, 2] * 0.08
                        ql = ik(Tl, kl[1], max_iter=60, center_gain=0.0)
                    if ql is None:
                        continue
                    rb.go([knots[0][1]], settle=0.0, tol=0.02)
                    pln['knots'] = knots
                    pln['tg'] = tg
                    pln['ql'] = ql
                    log("  %s came into view at the hover, grasp rescheduled in %.1f s" % (name, tg - now()))
                    return True
            rb.sleep_until(now() + 0.15)
        return False

    # obs_config: turntable viewing pose: hand at (0, -0.52*s, 0.58) tilted 0.6 rad toward the
    # turntable; the IK solution farthest from the joint limits wins
    def obs_config(self):
        s = self.s
        p = np.array([0.0, -0.52 * s, 0.58])
        f = np.array([1.0, 0.0, 0.0])
        d = np.array([0.0, -s, 0.0])
        best = None
        for sg in (1.0, -1.0):
            T = ee_pose(p, f, sg, 0.6, d)
            for seed in (self.rb.q(), np.array([-1.3 * s, 0.2, -0.2 * s, -1.5, 0.2 * s, 2.2, 0.8]), np.array([-1.3 * s, 0.2, -0.2 * s, -1.5, 0.2 * s, 2.2, -0.8])):
                q = ik(T, seed)
                if q is not None and (best is None or limit_margin(q) > limit_margin(best)):
                    best = q
        return best

    # static_need: predicted time of one static cycle
    def static_need(self):
        return 3 * self.mv() + self.rb.desc_nominal() + 3.5

    # progress: how far a turntable block has travelled past the point nearest to the robot
    # (bigger = it leaves the reachable zone sooner)
    def progress(self, name, t):
        p = self.block_at(name, t)[:2, 3] - self.table_c
        near = -self.table_c
        a = atan2(p[1], p[0]) - atan2(near[1], near[0])
        return ((a + pi) % (2 * pi) - pi) * (1.0 if self.omega >= 0 else -1.0)

    # best_dynamic: choose the next turntable cube. t_min = earliest grasp time we can manage;
    # every fresh, not-taken cube gets a plan; among plans within 0.6 s of the earliest, take
    # the one that has progressed most (it would be lost first).
    def best_dynamic(self, extra=0.0):
        rb = self.rb
        t_plan = now()
        tilts = [float(v) for v in DYN_TILTS.split(",") if v.strip()] or ([0.0, 0.35, 0.55, 0.75] if self.top < TABLE_Z + 5.5 * BLOCK else [0.6, 0.75, 0.45])
        qr0 = rb.q()
        travel = rb.path_time([qr0, self.q_obs]) if np.abs(qr0 - self.q_obs).max() > 0.05 else 0.0
        t_min = max(t_plan + travel + HOVER_SLACK + 0.4 + self.t_desc() + extra + self.lead, rb.busy_until + 0.3)
        cands = []
        for name in list(self.dyn):
            if name in self.taken or t_plan - self.dyn[name]['t'] > DYN_AGE or is_rect(name):
                continue
            te = self.earliest(name, t_min)
            if te is not None:
                cands.append((te, -self.progress(name, te), name))
        plans = []
        best_tg = None
        for te, _, name in sorted(cands):
            if best_tg is not None and te > best_tg + 0.6:
                continue
            pln = self.plan_dynamic(name, tilts, te)
            if pln is not None:
                pln['prog'] = self.progress(name, pln['tg'])
                plans.append(pln)
                best_tg = pln['tg'] if best_tg is None else min(best_tg, pln['tg'])
        if not plans:
            return None
        tg0 = min(p['tg'] for p in plans)
        near = [p for p in plans if p['tg'] <= tg0 + 0.6]
        pln = max(near, key=lambda p: p['prog'])
        pln['t_plan'] = now() - t_plan
        return pln

    # dynamic_cycle: execute a turntable plan: go to the hover pose, refine the prediction
    # there (old sighting -> ambush; nothing seen -> back to watching), then dynamic_grasp().
    def dynamic_cycle(self, retreat, pln):
        rb = self.rb
        q_obs = self.q_obs
        name = pln['name']
        log("target %s tg in %.2f s tilt %.2f (planning %.2f s, obs age %.1f s)" % (name, pln['tg'] - now(), pln['tilt'], pln['t_plan'], now() - self.dyn[name]['t']))
        wps = self.exit_wps(retreat, pln['knots'][0][1]) + [pln['knots'][0][1]]
        need = rb.path_time([rb.q()] + wps)
        if now() + need + 1.2 > pln['knots'][0][0]:
            self.lead = min(self.lead + 0.5, 3.0)
            log("plan too late, lead %.1f" % self.lead)
            return retreat
        self.lead = max(self.lead - 0.25, 0.0)
        rb.go(wps, settle=0.05, tol=0.01)
        if not rb.opened:
            rb.ensure_open()
        age = now() - self.dyn[name]['t']
        refined = False
        if pln['knots'][0][0] - now() > 0.35:
            refined = self.refine(pln)
        if not refined and age > 10.0:
            refined = self.ambush(pln, wait=min(14.0, max(5.0, pln['knots'][0][0] - now() + 2.5)))
            if not refined:
                log("  no fresh view of %s (obs age %.1f s), observing again" % (name, age))
                rb.go([q_obs], settle=0.05, tol=0.004)
                self.observe(0.25)
                return None
        return self.dynamic_grasp(pln)

    # dynamic_grasp: an INTERCEPT. The hand waits at the hover pose (fingers open, straddling
    # the block's path) and starts ONE safe_move_to_touch descent at t_go, so that descent +
    # closing latency ends at t_close, when the block is between the fingers.
    # Contact above the grasp height -> back off. After the grasp, `off` = how far the block
    # sat from the predicted spot; place() shifts the placement to cancel it.
    def dynamic_grasp(self, pln):
        rb = self.rb
        q_obs = self.q_obs
        name = pln['name']
        Tgk = pln['knots'][1][2]
        qg = pln['knots'][1][1]
        t_c = self.t_close(Tgk, pln['tg'])
        t_go = t_c - (rb.desc_time(rb.q(), qg) + CLOSE_LAT)
        if now() > t_go + 1.2:
            log("arrived late at hover (%.1f s)" % (now() - t_go))
            return None
        if now() > t_go + 0.3:
            log("  %.1f s late at hover" % (now() - t_go))
        rb.sleep_until(t_go)
        rb.reset_err()
        t0 = now()
        hit = rb.move_blocking(qg, touch=True)
        short = float(fk_T(rb.q())[2, 3] - Tgk[2, 3])
        log("  grasp descent with safe_move_to_touch took %.2f s, ended %.2f s before the planned closing time%s" % (now() - t0, t_c - CLOSE_LAT - now(), (", contact %.0f mm above the grasp height" % (short * 1e3)) if hit else ""))
        if hit and short > 0.006:
            log("contact while descending on %s, backing off" % name)
            rb.recover(q_obs)
            self.dyn.pop(name, None)
            self.observe(0.25)
            return None
        t_issue = now()
        rb.gripper('close')
        w = rb.close_on_block(issue=False)
        log("dyn grasp %s width %.4f" % (name, w))
        self.taken.add(name)
        Th = fk_T(rb.q())
        d = self.block_at(name, t_issue + CLOSE_LAT)[:3, 3] - Th[:3, 3]
        d[2] = 0.0
        off = Th[:3, :3].T @ d
        obst = [pt for n in self.dyn if n != name and n not in self.taken and now() - self.dyn[n]['t'] < 60.0 for pt in self.obst_pts(n, self.block_at(n, now()))]
        return self.place(pln['pl'], pln['rect'], name, via=pln['ql'], obst=obst, off=off)

    # =====================================================================================
    # run(): the decision loop
    # =====================================================================================
    # While more than 8 s remain:
    #   static    if static blocks are left (static first), or time is only enough for them
    #   dynamic   if a turntable plan's grasp is within 6.5 s of when we are free, and
    #             grasp + carry + place fits in the time left
    #   observe   otherwise: go to the view pose and watch the turntable
    # Each cycle returns where the arm ended ("retreat"), the start of the next one.
    def run(self):
        rb = self.rb
        self.lead = 0.0
        self.q_scan = ik(self.scan_pose(self.static_c, 0.50, 0.0), rb.q())
        self.q_obs = self.obs_config()
        self.q_table_seed = self.q_obs
        log("gripper width at start %.4f" % rb.width())
        rb.gripper('open')
        rb.busy_until = now() + rb.grip_busy
        retreat = None
        self.q_goal0 = ik(pose([self.tower[0], self.tower[1], 0.45], rotz(atan2(self.tower[1], self.tower[0])) @ DOWN), rb.q())
        rs = self.stacks['rect']['tower']
        self.stacks['rect']['q_goal0'] = ik(pose([rs[0], rs[1], 0.45], rotz(atan2(rs[1], rs[0])) @ DOWN), rb.q())
        log("stacks: cube tower at %s, rect stack at %s, match %.0f s" % (np.round(self.tower, 3).tolist(), np.round(rs, 3).tolist(), MATCH))
        while self.left() > 8 and not rospy.is_shutdown():
            self.select(self.dyn_target())    # turntable plans are made for this stack
            do_static = self.static_left > 0
            t_ready = max(now(), rb.busy_until)
            pln = self.best_dynamic() if (DYNAMIC and self.omega_ok and not do_static) else None
            if do_static and self.left() < self.static_left * (self.static_need() - 1.0) + 8:
                choice = 'static'
            elif pln is not None and pln['tg'] <= t_ready + 6.5:
                choice = 'dynamic'
            elif do_static:
                choice = 'static'
            elif pln is not None:
                choice = 'dynamic'
            else:
                choice = 'observe'
            if choice == 'static':
                if self.left() < self.static_need():
                    break
                retreat = self.static_cycle(retreat)
            elif choice == 'dynamic':
                after = 1.0 + 3 * self.mv() + 1.2
                if self.left() < (pln['tg'] - now()) + after:
                    if do_static and self.left() >= self.static_need():
                        retreat = self.static_cycle(retreat)
                        continue
                    break
                retreat = self.dynamic_cycle(retreat, pln)
            else:
                if not DYNAMIC:
                    break
                rb.go(self.exit_wps(retreat, self.q_obs) + [self.q_obs], settle=0.05, tol=0.004)
                retreat = None
                if not self.omega_ok:
                    n = self.measure_omega()
                    if not self.omega_ok:
                        n = self.observe(0.3)
                else:
                    n = self.observe(0.3)
                if now() - getattr(self, 't_waitlog', 0.0) > 5.0:
                    self.t_waitlog = now()
                    log("waiting at the turntable, visible %d omega %.4f" % (n, self.omega))
        if retreat is not None:
            rb.go([retreat], settle=0.1, tol=0.01)


# Tee: everything printed goes to the screen and to the log file
class Tee:
    def __init__(self, path, stream):
        self.f = open(path, "w")
        self.stream = stream

    def write(self, data):
        self.stream.write(data)
        self.f.write(data)
        self.f.flush()

    def flush(self):
        self.stream.flush()
        self.f.flush()


# ================================ main ================================
# Same start as the TA's final.py (team from the launch file, start pose, wait for ENTER).
# All computation starts after ENTER: log file, IK warm-up, Robot + Game, run.
if __name__ == "__main__":
    try:
        team = rospy.get_param("team")
    except KeyError:
        print('Team must be red or blue - make sure you are running final.launch!')
        exit()

    rospy.init_node("team_script")

    arm = ArmController()
    detector = ObjectDetector()

    start_position = np.array([-0.01779206, -0.76012354, 0.01978261, -2.34205014, 0.02984053, 1.54119353, 0.75344866])
    arm.safe_move_to_position(start_position)

    print("\n****************")
    if team == 'blue':
        print("** BLUE TEAM  **")
    else:
        print("**  RED TEAM  **")
    print("****************")
    input("\nWaiting for start... Press ENTER to begin!\n")
    print("Go!\n")

    t_start = time_in_seconds()
    log.t0 = t_start
    try:
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        import time as _time
        sys.stdout = Tee(os.path.join(log_dir, "final_%s_%s.log" % (team, _time.strftime("%m%d_%H%M%S"))), sys.stdout)
    except Exception as ex:
        print("no log file:", ex)
    print("%s, team %s, match %.0f s, turntable %s, Z_OFFSET %+.4f m, CAM_DX %+.4f m, gripper: close_gripper only"
          % ("SIMULATION" if SIM else "HARDWARE", team, MATCH, "on" if DYNAMIC else "off", Z_OFFSET, CAM_DX), flush=True)
    warmup()
    log("kinematics ready")
    robot = Robot(arm, detector, sim=SIM)
    game = Game(robot, team)
    game.t_end = t_start + MATCH
    try:
        game.run()
    finally:
        log("finished: %d blocks placed, max track err %.3f" % (game.count, robot.max_err))
        if robot.moves:
            log("%d blocking moves (%d of them safe_move_to_touch), %.2f s each on average" % (robot.moves, robot.touches, robot.move_time / robot.moves))
