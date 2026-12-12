# =====================================================================================
# kin.py -- fast kinematics for the Franka Panda (FK, Jacobian, IK)
# =====================================================================================
# This replaces our Lab 2/3 FK and IK. Same math, written so it runs very fast:
#   * fkjac(q)  : forward kinematics AND the geometric Jacobian in ONE pass
#   * ik(T, seed): damped-least-squares IK with a null-space pull toward a "posture"
# If the 'numba' package is installed, the @njit functions are compiled to machine code
# the first time they are called (that first call takes a few seconds, see warm.py).
# After that, one IK solve takes well under a millisecond, so final.py can afford to try
# MANY grasp/placement candidates and many future times for the turntable.
# Without numba everything still works, only slower (the njit decorator becomes a no-op).

import numpy as np
from math import pi, sin, cos

# numba is optional. If it is missing, define a fake 'njit' that just returns the
# function unchanged, so the rest of the file does not need to care.
try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap

# Joint limits of the Panda (rad), from the Franka datasheet (same as the lab handout).
# CENTER = middle of each joint's range; used as the default "posture" that IK pulls toward,
# which keeps solutions away from the limits.
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
CENTER = 0.5 * (LOWER + UPPER)
RANGE = UPPER - LOWER
# Maximum joint speeds (rad/s) from the datasheet. Used to estimate how long a move takes
# (pnp.py) and to scale streamed trajectories.
VMAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])
# IK never returns a joint closer than MARGIN (0.05 rad) to a limit (see _LO/_HI below).
MARGIN = 0.05

# Denavit-Hartenberg parameters of the Panda (standard DH, same table as Lab 2).
# The last row (d = 0.210) already includes the flange-to-fingertip offset, so fk_T
# gives the pose of the point between the fingertips (the "end effector").
# DH_OFF: joint 7 has a -pi/4 offset (the hand is mounted rotated 45 deg on the flange).
DH_A = np.array([0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0])
DH_ALPHA = np.array([-pi / 2, pi / 2, pi / 2, -pi / 2, pi / 2, pi / 2, 0.0])
DH_D = np.array([0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.210])
DH_OFF = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -pi / 4])


# fkjac(q): forward kinematics + Jacobian together.
#   T   : 4x4 pose of the end effector in the base frame
#   org : origin of every frame 0..7 (org[7] = end effector)
#   axs : z axis of frames 0..6 = rotation axis of joints 1..7
# Jacobian of a revolute joint i (geometric, base frame):
#   linear part  = z_i x (o_ee - o_i)
#   angular part = z_i
# That is exactly the Lab 3 formula, computed in the same loop as FK to save time.
@njit(cache=True, nogil=True)
def fkjac(q):
    T = np.eye(4)
    org = np.zeros((8, 3))
    axs = np.zeros((7, 3))
    for i in range(7):
        axs[i, 0] = T[0, 2]
        axs[i, 1] = T[1, 2]
        axs[i, 2] = T[2, 2]
        th = q[i] + DH_OFF[i]
        ct = np.cos(th)
        st = np.sin(th)
        ca = np.cos(DH_ALPHA[i])
        sa = np.sin(DH_ALPHA[i])
        # Standard DH transform A_i = Rz(theta) Tz(d) Tx(a) Rx(alpha), written out element by element
        # (numba is fastest with explicit element assignments).
        A = np.zeros((4, 4))
        A[0, 0] = ct
        A[0, 1] = -st * ca
        A[0, 2] = st * sa
        A[0, 3] = DH_A[i] * ct
        A[1, 0] = st
        A[1, 1] = ct * ca
        A[1, 2] = -ct * sa
        A[1, 3] = DH_A[i] * st
        A[2, 1] = sa
        A[2, 2] = ca
        A[2, 3] = DH_D[i]
        A[3, 3] = 1.0
        T = T @ A
        org[i + 1, 0] = T[0, 3]
        org[i + 1, 1] = T[1, 3]
        org[i + 1, 2] = T[2, 3]
    # Build the 6x7 Jacobian. Rows 0-2: linear velocity (cross product written out by hand).
    # Rows 3-5: angular velocity.
    J = np.zeros((6, 7))
    for i in range(7):
        rx = org[7, 0] - org[i, 0]
        ry = org[7, 1] - org[i, 1]
        rz = org[7, 2] - org[i, 2]
        J[0, i] = axs[i, 1] * rz - axs[i, 2] * ry
        J[1, i] = axs[i, 2] * rx - axs[i, 0] * rz
        J[2, i] = axs[i, 0] * ry - axs[i, 1] * rx
        J[3, i] = axs[i, 0]
        J[4, i] = axs[i, 1]
        J[5, i] = axs[i, 2]
    return T, J


# rot_err(Rt, Rc): orientation error from current Rc to target Rt as an axis-angle vector
# (axis * angle), same idea as calcAngDiff in Lab 3 but robust near 180 deg:
#   Re = Rt Rc^T is the rotation still to do.
#   w = vee(skew part of Re) = sin(angle) * axis.
#   angle from atan2(sin, cos) so it is accurate for every angle.
@njit(cache=True, nogil=True)
def rot_err(Rt, Rc):
    Re = Rt @ Rc.T
    w = np.zeros(3)
    w[0] = 0.5 * (Re[2, 1] - Re[1, 2])
    w[1] = 0.5 * (Re[0, 2] - Re[2, 0])
    w[2] = 0.5 * (Re[1, 0] - Re[0, 1])
    s = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    c = 0.5 * (Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0)
    ang = np.arctan2(s, c)
    # Special case: sin(angle) ~ 0. Either no rotation (cos > 0) or exactly 180 deg, where the
    # skew part vanishes; then the axis is read from the diagonal of Re.
    if s < 1e-9:
        if c > 0:
            return np.zeros(3)
        k = 0
        if Re[1, 1] > Re[0, 0]:
            k = 1
        if Re[2, 2] > Re[k, k]:
            k = 2
        ax = np.zeros(3)
        den = np.sqrt(max((Re[k, k] + 1.0) / 2.0, 1e-12))
        for i in range(3):
            ax[i] = (Re[i, k] + (1.0 if i == k else 0.0)) / 2.0 / den
        return ang * ax
    return w / s * ang


# ik_core: the IK solver (runs inside numba).
#   T        target pose (4x4)
#   seed     start configuration
#   max_iter iterations allowed (default 120)
#   tol_p    position tolerance (m), tol_r orientation tolerance (rad)
#   post     "posture": configuration the null space pulls toward (CENTER by default)
#   gain     strength of that pull (center_gain); 0 = no pull (used for small follow-up
#            moves so the arm stays in the same configuration as the seed)
#   lam      damping of the damped least squares
#   lo, hi   joint limits with margin; q is clipped into them every step
# Method (Lab 3 "J_pseudo + null space", plus damping and step limits):
#   e   = [position error; orientation error], capped at length 0.5 so far targets do
#         not cause huge steps
#   J+  = J^T (J J^T + lam^2 I)^-1     damped pseudo-inverse: stays well-behaved near
#                                      singularities (plain pinv blows up there)
#   dq  = J+ e + (I - J+ J) dq0         task step + null-space step toward the posture
#   dq is scaled down so no joint moves more than 0.3 rad per iteration
# Returns (converged?, q).
@njit(cache=True, nogil=True)
def ik_core(T, seed, max_iter, tol_p, tol_r, post, gain, lam, lo, hi):
    q = np.minimum(np.maximum(seed, lo), hi)
    eye6 = np.eye(6)
    eye7 = np.eye(7)
    for it in range(max_iter):
        Tc, J = fkjac(q)
        dp = T[:3, 3] - Tc[:3, 3]
        w = rot_err(np.ascontiguousarray(T[:3, :3]), np.ascontiguousarray(Tc[:3, :3]))
        np_ = np.sqrt(dp[0] ** 2 + dp[1] ** 2 + dp[2] ** 2)
        nw = np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
        if np_ < tol_p and nw < tol_r:
            return True, q
        e = np.zeros(6)
        e[:3] = dp
        e[3:] = w
        n = np.sqrt(np_ * np_ + nw * nw)
        if n > 0.5:
            e = e * 0.5 / n
        JJt = J @ J.T + lam * lam * eye6
        Jp = J.T @ np.linalg.inv(JJt)
        dq = Jp @ e
        # Null-space term: move toward the posture, normalised by each joint's range.
        # (I - J+ J) projects it so it does not disturb the end-effector pose.
        dq0 = gain * (post - q) / (hi - lo) * 0.3
        dq = dq + (eye7 - Jp @ J) @ dq0
        m = np.max(np.abs(dq))
        if m > 0.3:
            dq = dq * 0.3 / m
        q = np.minimum(np.maximum(q + dq, lo), hi)
    return False, q


# Joint limits shrunk by MARGIN: IK solutions always keep 0.05 rad clearance from the limits.
_LO = LOWER + MARGIN
_HI = UPPER - MARGIN


# ---------------- Plain Python wrappers (what the other files call) ----------------
# fk_T(q): end-effector pose only.   jac(q): Jacobian only.
def fk_T(q):
    return fkjac(np.asarray(q, dtype=np.float64))[0]


def jac(q):
    return fkjac(np.asarray(q, dtype=np.float64))[1]


# ik(T, seed, ...): returns q (7,) if it converged, otherwise None.
# Typical use in final.py:
#   ik(T, seed)                  normal solve, pulled toward the middle of the joint ranges
#   ik(T, seed, center_gain=0.0) small offset from a known solution (e.g. "5 cm above
#                                the grasp pose"): no pull, so the arm keeps the same shape
def ik(T, seed, max_iter=120, tol_p=2e-4, tol_r=2e-3, center_gain=0.3, posture=None, lam=0.02):
    post = CENTER if posture is None else np.asarray(posture, dtype=np.float64)
    ok, q = ik_core(np.ascontiguousarray(T, dtype=np.float64), np.asarray(seed, dtype=np.float64).copy(), max_iter, tol_p, tol_r, post, center_gain, lam, _LO, _HI)
    return q if ok else None


# ik_multi: try several seeds, return the first that converges.
def ik_multi(T, seeds, **kw):
    for s in seeds:
        q = ik(T, s, **kw)
        if q is not None:
            return q
    return None


# Elementary rotations about z, y, x.
def rotz(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def roty(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def rotx(a):
    return np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])


# DOWN: hand pointing straight down (z of the hand = -z of the base), fingers along base y.
# pose(p, R): build a 4x4 from position + rotation.
DOWN = np.diag([1.0, -1.0, -1.0])


def pose(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# limit_margin(q): smallest distance of any joint to its limit. final.py adds a time
# penalty to candidates with small margin (< 0.12 rad), preferring comfortable poses.
def limit_margin(q):
    return float(np.min(np.minimum(q - LOWER, UPPER - q)))


# warmup(): one FK and one IK call so numba compiles everything BEFORE the match clock
# matters (the first compile can take several seconds).
def warmup():
    q = CENTER.copy()
    T = fk_T(q)
    ik(T, q + 0.1)
