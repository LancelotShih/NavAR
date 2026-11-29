"""Navigation prototype: fit a scripted route onto the walkable ground the floor model finds.

Usage (from the repo root):
    python -m src.navigate data/videos/clip.mp4                       # route: configs/routes/clip.txt
    python -m src.navigate data/videos/clip.mp4 --route other.txt
    python -m src.navigate data/videos/clip.mp4 --horizon 0.48 --hfov 75   # camera guesses

The route file stands in for a routing service (Google Maps, OpenStreetMap): one line per
instruction, "m:ss instruction", each holding until the next line. Instructions:
    straight   follow the walkable ground ahead
    left/right add a turn onto walkable ground opening to that side, once one is in view
    cross      crossing a street: draw straight ahead, ignoring the floor mask
               (the model was trained to call crosswalks road, so the mask would block the path)
    arrive     end of route: stop drawing the path

Per frame:
  1. floor probability from the U-Net, averaged with previous frames so it doesn't flicker
  2. bird's-eye view: assume flat ground and a level camera at a known height, and project the
     probability onto a top-down map in metres (a straight sidewalk becomes a straight strip)
  3. plan in metres: score straight headings from the walker by how much walkable ground lies
     along them, bridging short gaps (people, holes in the mask); the path stops where the
     walkable ground ends. For left/right, look for walkable ground opening to that side.
  4. smooth the heading, length and turn over time, so walking straight gives a steady arrow
  5. project the path back into the frame as a ribbon on the ground, plus a bird's-eye inset

This only demonstrates the last step of navigation (route -> walkable ground). It doesn't
localise the walker or compute routes; see the report for what a real system would add.

This script is temporary.

Will be appended later to support google maps navigational commands
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from src.dataset import build_transform
from src.model import build_model
from src.predict import best_checkpoint, predict
from src.video import H264Writer

REPO = Path(__file__).resolve().parent.parent
INSTRUCTIONS = {"straight", "left", "right", "cross", "arrive"}
TEXT = {"straight": "Continue straight", "left": "Turn left", "right": "Turn right",
        "cross": "Cross the street", "arrive": "You have arrived"}
LEAD_S = 3.0          # switch to (and announce) the next instruction this many seconds early
SMOOTH = 0.5          # weight of the newest frame in the probability average (1 = no smoothing)
WORK_H = 240          # rows the mask is processed at (the full-size frame is only for drawing)
PATH_BGR = (255, 160, 0)   # light blue path
FLOOR_BGR = (0, 255, 0)

# bird's-eye map and planner, all in metres
CELL = 0.1            # map cell size
X_RANGE = 15.0        # map covers x (right of the walker) from -X_RANGE to X_RANGE
Z_FAR = 35.0          # and z (ahead of the walker) up to this far
STEP = 0.2            # spacing of samples along a path
HALF_WIDTH = 0.5      # a path is scored over this much ground either side (about a person's width)
GAP = 2.5             # walkable ground interrupted by less than this is treated as continuous
MAX_LEN = 15.0        # the mask is unreliable further away, so the arrow stops by here
LOOK = 6.0            # on walkable ground, headings are judged on this many metres ahead
SHORT_LEN = 4.0       # and the arrow is at most this long (from the bottom of the frame)
CENTRED_NEAR = 12.0   # on walkable ground, strong preference for straight on (10 deg costs 2 m)
TURN_S = 4.0          # a left/right instruction becomes "straight" this long after its time
EDGE_MARGIN = 1.0     # on walkable ground, keep at least this far from its edges (curb, wall)
MERGE = 3.0           # a sideways correction is made over this many metres, then straight on
JOINT_ON, JOINT_OFF = 0.6, 0.4   # show the joint once the correction exceeds JOINT_ON metres;
                                 # hide it again below JOINT_OFF (so it doesn't flicker)
OFFSET_RATE = 0.1     # how fast the sideways correction follows the new estimate per frame
HEADINGS = np.radians(np.arange(-45, 45.1, 1.5))   # candidate directions, 0 = straight ahead
TURN_ANGLES = np.radians(np.arange(60, 111, 5))    # a turn leaves the main path at these angles
TURN_MIN = 3.0        # a turn needs at least this many metres of walkable ground
HEADING_RATE = 0.08   # fraction of the way the heading moves toward the new best per frame
LENGTH_RATE = 0.2     # same for the path length and the turn's position
STICKY = 8.0          # score penalty (metres per radian) for turning away from the current heading
CENTRED = 2.0         # small penalty (metres per radian) for headings away from straight ahead


class Camera:
    """Flat-ground pinhole camera: ground point (x right, z ahead, metres) -> pixel (u, v).

    Assumes a level camera (no roll; pitch folded into where the horizon sits), with the
    horizon at `horizon` x image height, a horizontal field of view of `hfov` degrees, and the
    lens `height` metres above the ground.
    """

    def __init__(self, w: int, h: int, hfov: float, horizon: float, height: float):
        self.w, self.h = w, h
        self.f = (w / 2) / np.tan(np.radians(hfov) / 2)
        self.cx, self.yh, self.height = w / 2, horizon * h, height

    def project(self, x, z):
        return self.cx + self.f * x / z, self.yh + self.f * self.height / z

    @property
    def z_near(self) -> float:
        # nearest ground the camera can see: the bottom row of the image
        return self.f * self.height / (self.h - 1 - self.yh)


def vanishing_height(frame: np.ndarray) -> float | None:
    """Horizon height (fraction of the frame) from where the scene's slanted lines meet.

    Curbs, lane lines and building edges run toward the vanishing point, which sits on the
    horizon. Find straight line segments, intersect pairs that slope opposite ways, and take
    the length-weighted median height of the crossings. None if there are too few lines.
    """
    w0 = frame.shape[1]
    s = 480 / w0 if w0 > 480 else 1.0                       # work on a small copy: much faster
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if segs is None:
        return None
    segs = segs.reshape(-1, 4)
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    angle = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    keep = (length > 0.04 * w) & (angle > 10) & (angle < 75)   # slanted: not walls' verticals or horizontals
    segs, d, length = segs[keep], d[keep], length[keep]
    if len(segs) < 4:
        return None
    a, b = d[:, 1], -d[:, 0]                                  # each line as a*x + b*y = c
    c = a * segs[:, 0] + b * segs[:, 1]
    falls = np.sign(d[:, 0] * d[:, 1])
    ys, weights = [], []
    for i in range(len(segs) - 1):
        det = a[i] * b[i + 1:] - a[i + 1:] * b[i]
        ok = np.abs(det) > 1e-6
        det = np.where(ok, det, 1)
        x = (c[i] * b[i + 1:] - c[i + 1:] * b[i]) / det
        y = (a[i] * c[i + 1:] - a[i + 1:] * c[i]) / det
        sel = ok & (x > 0.1 * w) & (x < 0.9 * w) & (y > 0.15 * h) & (y < 0.75 * h) & (falls[i + 1:] != falls[i])
        ys.append(y[sel])
        weights.append((length[i] * length[i + 1:])[sel])
    ys, weights = np.concatenate(ys), np.concatenate(weights)
    if len(ys) < 5:
        return None
    order = np.argsort(ys)
    cum = np.cumsum(weights[order])
    return float(ys[order][np.searchsorted(cum, cum[-1] / 2)] / h)


class HorizonTracker:
    """Horizon height over time: the vanishing point every few frames, median of the recent
    ones (drops one-off mistakes, e.g. when people fill the frame), then eased toward.
    A phone would get this from its motion sensors; a video only has the pixels."""

    def __init__(self, start: float = 0.5, every: int = 3, window: int = 15):
        self.value, self.every, self.recent = start, every, []
        self.window = window

    def update(self, frame: np.ndarray, i: int) -> float:
        if i % self.every == 0:
            est = vanishing_height(frame)
            if est is not None:
                self.recent = (self.recent + [est])[-self.window:]
        if self.recent:
            target = float(np.clip(np.median(self.recent), 0.3, 0.65))
            self.value += 0.3 * (target - self.value)
        return self.value


class BirdsEye:
    """Top-down map of the floor probability on a CELL-metre grid in front of the walker."""

    def __init__(self, cam: Camera):
        self.z0 = cam.z_near
        self.xs = np.arange(-X_RANGE, X_RANGE + 1e-6, CELL)
        self.zs = np.arange(self.z0, Z_FAR, CELL)
        X, Z = np.meshgrid(self.xs, self.zs)
        u, v = cam.project(X, Z)
        self.map_u, self.map_v = u.astype(np.float32), v.astype(np.float32)

    def warp(self, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # (top, corridor): top is the probability per cell (-1 = out of view); corridor is
        # the same averaged over HALF_WIDTH to each side, i.e. "is there room for a person here"
        top = cv2.remap(prob.astype(np.float32), self.map_u, self.map_v, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        known = (top >= 0).astype(np.float32)
        k = int(2 * HALF_WIDTH / CELL) | 1
        num = cv2.blur(np.where(known > 0, top, 0), (k, 1))
        den = cv2.blur(known, (k, 1))
        corridor = np.where(den > 0.5, num / np.maximum(den, 1e-6), -1).astype(np.float32)
        return np.where(known > 0, top, -1), corridor

    def sample(self, grid: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        # grid values at ground points (nearest cell); -1 outside the map
        xi = np.round((x + X_RANGE) / CELL).astype(int)
        zi = np.round((z - self.z0) / CELL).astype(int)
        inside = (xi >= 0) & (xi < len(self.xs)) & (zi >= 0) & (zi < len(self.zs))
        out = np.full(x.shape, -1.0, np.float32)
        out[inside] = grid[zi[inside], xi[inside]]
        return out


def extent(p: np.ndarray, gap: float) -> tuple[int, int, float] | None:
    """Walkable stretch along one ray of samples p (-1 = out of view).

    Returns (first, last, metres): the first walkable sample, the last one before a gap longer
    than `gap` metres or the edge of the view, and how many walkable metres lie in between.
    None if nothing along the ray is walkable.
    """
    walk = p > 0.5
    idx = np.flatnonzero(walk)
    if not len(idx):
        return None
    first = idx[0]
    blind = np.flatnonzero(p[first:] < 0)
    if len(blind):
        idx = idx[idx < first + blind[0]]
    breaks = np.flatnonzero(np.diff(idx) * STEP > gap)
    last = idx[breaks[0]] if len(breaks) else idx[-1]
    return int(first), int(last), float(walk[first:last + 1].sum() * STEP)


def runs(row: np.ndarray) -> list[tuple[int, int]]:
    # [start, end) of each stretch of True values in a 1-D boolean array
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def segment(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    # points from p toward q (q itself left for the next segment), about STEP apart
    n = max(1, int(np.ceil(np.linalg.norm(q - p) / STEP)))
    return p + np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p)


class Planner:
    """Chooses the path on the bird's-eye map and keeps it steady from frame to frame.

    The path runs from the walker along `heading`, from `start` to `end` metres. If the walker
    is too close to an edge of the walkable ground (or off it), the path has one joint: it
    moves sideways by `offset` metres over the first MERGE metres, then carries on straight.
    It can end in a turn of `turn_len` metres at angle `turn_dir`, `turn_at` metres along.
    """

    def __init__(self, bev: BirdsEye):
        self.bev = bev
        self.r = np.arange(0, Z_FAR * 1.5, STEP)       # distances along a ray
        self.reset()

    def reset(self):
        self.heading = 0.0
        self.start: float | None = None   # where the arrow begins and ends along the heading, metres
        self.end: float | None = None
        self.turn: tuple[float, float, float] | None = None  # (turn_at, turn_dir, turn_len), smoothed
        self.turn_votes = 0       # how consistently a turn has been seen lately
        self.missing = 0
        self.offset = 0.0         # sideways correction in metres (+ = right), smoothed
        self.merging = False      # whether the joint is shown

    def ray(self, grid, x0, z0, angle, length):
        r = self.r[self.r <= length]
        return self.bev.sample(grid, x0 + r * np.sin(angle), z0 + r * np.cos(angle))

    def best_near(self, corridor: np.ndarray) -> float | None:
        # On walkable ground: the heading with the clearest next few metres, strongly
        # preferring straight on. Gaps shorter than GAP (people) count as clear, so a crowd
        # ahead doesn't make a side heading look better just because more floor shows there.
        best, best_score = None, -np.inf
        for a in HEADINGS:
            near = self.bev.z0 / np.cos(a)                    # bottom of the frame
            e = extent(self.ray(corridor, 0, 0, a, near + LOOK), GAP)
            if e is None or e[0] * STEP - near > GAP:         # blocked from the start
                continue
            clear = e[1] * STEP - near
            score = clear - CENTRED_NEAR * abs(a) - STICKY * abs(a - self.heading)
            if score > best_score:
                best, best_score = a, score
        return best

    def best_far(self, corridor: np.ndarray, prefer: int) -> float | None:
        # Off walkable ground (e.g. in the road): head for the most walkable ground in view,
        # not too far off. `prefer` (+1 right, -1 left, 0 either) is the side the walker
        # should land on after a turn; the other side is ruled out (None if nothing's left).
        best, best_score = None, -np.inf
        for a in HEADINGS:
            if prefer and np.sign(a) == -prefer:
                continue
            e = extent(self.ray(corridor, 0, 0, a, Z_FAR * 1.5), GAP)
            if e is None:
                continue
            first, _, metres = e
            lead_in = max(0.0, first * STEP - self.bev.z0 / np.cos(a))   # distance to reach it
            score = metres - 0.5 * lead_in - STICKY * abs(a - self.heading) - CENTRED * abs(a)
            if score > best_score:
                best, best_score = a, score
        return best

    def lateral_target(self, top: np.ndarray) -> float | None:
        """Where across the walkable ground to walk, as a sideways offset in metres (+ = right).

        Look at a band 0.5-3.5 m beyond the bottom of the frame, across the heading. Find the
        walkable stretch the walker is on (or nearest to), bridging gaps under 0.8 m (people).
        Stay where you are if that's at least EDGE_MARGIN from both edges; otherwise move in
        just far enough. An edge that runs out of view isn't known, so it isn't avoided.
        """
        h = self.heading
        along = self.bev.z0 / np.cos(h) + np.arange(0.5, 3.6, 0.25)
        across = np.arange(-5.0, 5.01, 0.1)
        x = along[:, None] * np.sin(h) + across[None, :] * np.cos(h)
        z = along[:, None] * np.cos(h) - across[None, :] * np.sin(h)
        vals = self.bev.sample(top, x, z)
        known = (vals >= 0).sum(0)
        seen = known > len(along) // 2
        walk = seen & ((vals > 0.5).sum(0) > known / 2)
        # bridge short gaps (people standing on the sidewalk) between walkable stretches
        for a, b in runs(~walk):
            if a > 0 and b < len(walk) and (b - a) * 0.1 < 0.8 and seen[a:b].all():
                walk[a:b] = True
        stretches = runs(walk)
        if not stretches:
            return None
        mid = len(across) // 2                                # the walker's own line
        a, b = min(stretches, key=lambda r: 0 if r[0] <= mid < r[1] else min(abs(r[0] - mid), abs(r[1] - 1 - mid)))
        lo, hi = across[a], across[b - 1]
        margin = min(EDGE_MARGIN, (hi - lo) / 2)
        target = 0.0
        if a > 0 and seen[a - 1]:                             # left edge is in view
            target = max(target, lo + margin)
        if b < len(walk) and seen[b]:                         # right edge is in view
            target = min(target, hi - margin)
        return float(target)

    def update(self, corridor: np.ndarray, instruction: str, off_path: bool = False,
               prefer: int = 0, top: np.ndarray | None = None) -> np.ndarray:
        # 1. best heading, then ease toward it
        best = self.best_far(corridor, prefer) if off_path else self.best_near(corridor)
        if best is None and off_path and prefer:   # right side not in view yet: keep straight on
            best = 0.0
        if best is None and off_path:
            self.missing += 1
            if self.missing > 10:   # keep the last path a third of a second, then drop it
                self.start = self.end = self.turn = None
            return self.polyline()
        self.missing = 0
        if best is not None:        # on walkable ground with nothing clear: keep going straight on
            self.heading += HEADING_RATE * (best - self.heading)

        # 2. sideways correction (on walkable ground only; off it, the long arrow does the job)
        target = self.lateral_target(top) if (top is not None and not off_path) else None
        self.offset += OFFSET_RATE * ((target if target is not None else 0.0) - self.offset)
        if abs(self.offset) > JOINT_ON:
            self.merging = True
        elif abs(self.offset) < JOINT_OFF:
            self.merging = False
        ox, oz = self.side_shift()

        # 3. arrow length: short on the sidewalk; when off it, long enough to reach it
        start = self.bev.z0 / np.cos(self.heading)           # bottom of the frame
        e = extent(self.ray(corridor, ox, oz, self.heading, Z_FAR * 1.5), GAP)
        if off_path:
            if e is not None:
                end = min(e[0] * STEP + 3.0, MAX_LEN)        # up to the sidewalk and a bit along it
            elif prefer:
                end = start + SHORT_LEN                      # waiting for the right side to show up
            else:
                return self.polyline()
        elif e is None or e[0] * STEP - start > GAP:
            end = start + SHORT_LEN                          # blocked right ahead: still point the way
        else:
            end = float(np.clip(e[1] * STEP, start + 2.0, start + SHORT_LEN))
        if self.start is None or self.end is None:
            self.start, self.end = start, end
        else:
            self.start += LENGTH_RATE * (start - self.start)
            self.end += LENGTH_RATE * (end - self.end)

        # 4. a turn, if asked for and some walkable ground opens to that side
        found = self.find_turn(corridor, instruction) if instruction in ("left", "right") else None
        self.turn_votes = min(8, self.turn_votes + 1) if found else max(0, self.turn_votes - 1)
        if found and self.turn is not None:
            (o1, o2, o3), (n1, n2, n3) = self.turn, found
            self.turn = (o1 + LENGTH_RATE * (n1 - o1), o2 + LENGTH_RATE * (n2 - o2),
                         o3 + LENGTH_RATE * (n3 - o3))
        elif found:
            self.turn = found
        if self.turn_votes == 0:
            self.turn = None
        return self.polyline()

    def find_turn(self, corridor, instruction):
        # nearest point along the main path where walkable ground leaves to that side
        sign = 1 if instruction == "right" else -1
        if self.start is None or self.end is None:   # no arrow yet
            return None
        ox, oz = self.side_shift()
        for at in np.arange(max(self.start, 1.0), self.end + 3.0, 1.0):
            x0, z0 = ox + at * np.sin(self.heading), oz + at * np.cos(self.heading)
            options = []
            for t in TURN_ANGLES:
                d = self.heading + sign * t
                e = extent(self.ray(corridor, x0, z0, d, 10.0), 1.0)
                if e and e[0] * STEP <= 1.5 and e[2] >= TURN_MIN:
                    options.append((e[2], d, e[1] * STEP))
            if options:
                _, d, length = max(options)   # the option with the most walkable metres
                return float(at), d, length
        return None

    def side_shift(self) -> tuple[float, float]:
        # the sideways correction as a ground offset (x, z), perpendicular to the heading
        o = self.offset if self.merging else 0.0
        return o * np.cos(self.heading), -o * np.sin(self.heading)

    def polyline(self) -> np.ndarray:
        # the path as ground points (x, z), about STEP apart
        if self.start is None or self.end is None or self.end <= self.start:
            return np.zeros((0, 2))
        turn = self.turn if self.turn_votes >= 4 else None   # only once it's been seen a few times
        stop = min(self.end, turn[0]) if turn is not None else self.end
        d = np.array([np.sin(self.heading), np.cos(self.heading)])
        shift = np.array(self.side_shift())
        start = self.start * d                                # bottom of the frame, walker's line
        if self.merging:
            stop = max(stop, self.start + MERGE + 2.5)        # room to merge and then go straight
            corners = [start, (self.start + MERGE) * d + shift, stop * d + shift]
        else:
            corners = [start, stop * d]
        pts = [segment(p, q) for p, q in zip(corners, corners[1:])]
        if turn is not None:
            at, turn_dir, length = turn
            p = at * d + shift
            pts.append(segment(p, p + length * np.array([np.sin(turn_dir), np.cos(turn_dir)])))
        return np.concatenate(pts)


def draw_path(frame: np.ndarray, pts: np.ndarray, cam: Camera, half_width: float = 0.3) -> None:
    # the path as a ribbon lying on the ground, with an arrowhead, projected into the frame
    pts = pts[pts[:, 1] > 0.5]
    if len(pts) < 3:
        return
    d = np.gradient(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.stack([d[:, 1], -d[:, 0]], 1)                      # sideways, in the ground plane
    head = min(len(pts) - 1, int(1.0 / STEP))                 # arrowhead is 1 m long
    body = pts[:-head]
    left, right = body + half_width * n[:-head], body - half_width * n[:-head]
    tip, base, nb = pts[-1], pts[-head - 1], n[-head - 1]
    arrow = np.array([base + 2.2 * half_width * nb, tip, base - 2.2 * half_width * nb])

    def to_px(g):
        u, v = cam.project(g[:, 0], g[:, 1])
        return np.stack([u, v], 1).round().astype(np.int32)

    layer = frame.copy()
    if len(body) >= 2:
        cv2.fillPoly(layer, [to_px(np.concatenate([left, right[::-1]]))], PATH_BGR, cv2.LINE_AA)
    cv2.fillPoly(layer, [to_px(arrow)], PATH_BGR, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.75, frame, 0.25, 0, dst=frame)


def draw_inset(frame: np.ndarray, top: np.ndarray, bev: BirdsEye, pts: np.ndarray) -> None:
    # bird's-eye view in the top-right corner: what the planner sees, far away at the top
    xr, zr = 10.0, 30.0
    xi = slice(int((X_RANGE - xr) / CELL), int((X_RANGE + xr) / CELL))
    zi = slice(0, int((zr - bev.z0) / CELL))
    view = top[zi, xi][::-1]
    img = np.full(view.shape + (3,), 40, np.uint8)
    seen = view >= 0
    img[seen] = (90, 90, 90)
    img[view > 0.5] = (0, 170, 0)
    if len(pts) >= 2:
        px = np.stack([(pts[:, 0] + xr) / CELL, (zr - pts[:, 1]) / CELL], 1).round().astype(np.int32)
        cv2.polylines(img, [px], False, PATH_BGR, 3, cv2.LINE_AA)
    h, w = frame.shape[:2]
    s = 0.38 * h / img.shape[0]
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    cv2.circle(img, (img.shape[1] // 2, img.shape[0] - 4), 5, (255, 255, 255), -1)   # near edge of view
    m = int(0.015 * w)
    frame[m:m + img.shape[0], w - m - img.shape[1]:w - m] = img
    cv2.rectangle(frame, (w - m - img.shape[1], m), (w - m, m + img.shape[0]), (255, 255, 255), 1)


def read_route(path: Path) -> list[tuple[float, str]]:
    # "m:ss instruction" (or "ss instruction") lines; '#' starts a comment
    route = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"(?:(\d+):)?(\d+(?:\.\d+)?)\s+(\w+)", line)
        if not m or m[3] not in INSTRUCTIONS:
            raise SystemExit(f"{path}:{n}: expected 'm:ss instruction' with one of {sorted(INSTRUCTIONS)}: {line!r}")
        route.append((int(m[1] or 0) * 60 + float(m[2]), m[3]))
    if not route:
        raise SystemExit(f"{path}: no instructions")
    return sorted(route)


def instruction_at(route, t: float) -> tuple[str, str, str | None, float | None]:
    # (instruction to follow now, instruction in effect, next instruction, seconds until it).
    # The next one takes over LEAD_S seconds early, the way "turn right ahead" comes before the
    # corner; a left/right turn is over TURN_S seconds after its time, then it's "straight".
    current, since, nxt, until = route[0][1], route[0][0], None, None
    for start, ins in route:
        if t >= start:
            current, since = ins, start
        else:
            nxt, until = ins, start - t
            break
    if current in ("left", "right") and t - since > TURN_S:
        current = "straight"
    follow = nxt if nxt is not None and until is not None and until <= LEAD_S else current
    return follow, current, nxt, until


def draw_text(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    # instruction box in the top-left corner
    w = frame.shape[1]
    s = w / 900
    y = int(12 * s)
    for text, colour in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, max(1, int(2 * s)))
        cv2.rectangle(frame, (int(8 * s), y), (int(20 * s) + tw, y + th + int(14 * s)), (0, 0, 0), -1)
        cv2.putText(frame, text, (int(14 * s), y + th + int(6 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * s, colour, max(1, int(2 * s)), cv2.LINE_AA)
        y += th + int(20 * s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--route", type=Path, help="default: configs/routes/<video name>.txt")
    ap.add_argument("--ckpt", type=Path, help="checkpoint (default: best val IoU under runs/)")
    ap.add_argument("--out", type=Path, help="default: outputs/video/<name>_nav.mp4")
    ap.add_argument("--threshold", type=float, default=0.5, help="walkable if probability > this")
    ap.add_argument("--horizon", type=float,
                    help="fix the horizon height (fraction of the frame); default: estimate it every frame")
    ap.add_argument("--hfov", type=float, default=75.0, help="camera's horizontal field of view, degrees")
    ap.add_argument("--cam-height", type=float, default=1.4, help="camera height above the ground, metres")
    ap.add_argument("--no-inset", action="store_true", help="don't draw the bird's-eye view")
    args = ap.parse_args()

    route = read_route(args.route or REPO / "configs" / "routes" / f"{args.video.stem}.txt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt or best_checkpoint(), map_location=device,
                                     weights_only=False)["model"])
    transform = build_transform(train=False)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_path = args.out or REPO / "outputs" / "video" / f"{args.video.stem}_nav.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer, avg, log, i = None, None, [], 0
    work_w = 0                            # set from the first frame
    planner = None
    horizon = HorizonTracker()
    off_frames = 0                        # consecutive frames off walkable ground
    on_frames = 0                         # consecutive frames on it
    warn_after = int(0.5 * fps)           # warn (and search further) once it has lasted half a second
    landing, last_current = 0, None       # side to rejoin the sidewalk on after a turn (+1 right)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if writer is None:
            writer = H264Writer(out_path, w, h, fps)
            work_w = round(w * WORK_H / h)
        # the camera tilts as the walker moves, so the ground geometry is rebuilt every frame
        hz = args.horizon if args.horizon is not None else horizon.update(frame, i)
        cam = Camera(w, h, args.hfov, hz, args.cam_height)
        bev = BirdsEye(Camera(work_w, WORK_H, args.hfov, hz, args.cam_height))
        if planner is None:
            planner = Planner(bev)
        planner.bev = bev
        t = i / fps
        follow, current, nxt, until = instruction_at(route, t)
        # After a turn, the sidewalk the walker was heading for ends up on the side opposite the
        # turn (cross, then turn right: it's on your left; the one on your right is where you
        # came from). Remember that until they're back on walkable ground for a second.
        if current in ("left", "right") and current != last_current:
            landing = -1 if current == "right" else 1
        if current == "cross":
            landing = 0
        last_current = current

        prob = predict(model, transform, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), device)
        small = cv2.resize(prob, (work_w, WORK_H), interpolation=cv2.INTER_AREA)
        avg = small if avg is None else SMOOTH * small + (1 - SMOOTH) * avg
        walk = avg > args.threshold
        top, corridor = bev.warp(avg)

        # light floor tint underneath, so you can see what the path is following
        floor_full = cv2.resize(walk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        tinted = cv2.addWeighted(frame, 0.7, np.full_like(frame, FLOOR_BGR), 0.3, 0)
        cv2.copyTo(tinted, floor_full, frame)

        # is the walker on walkable ground: the first 2 m of visible ground straight ahead
        near = top[: int(2.0 / CELL), int((X_RANGE - HALF_WIDTH) / CELL): int((X_RANGE + HALF_WIDTH) / CELL)]
        on_walkable = bool((near > 0.5).mean() > 0.3)
        band = top[: int(5.0 / CELL)]
        cols = np.flatnonzero((band > 0.5).any(axis=0))
        side = None
        if not on_walkable and len(cols):
            side = "left" if bev.xs[cols].mean() < 0 else "right"

        lines, pts = [], np.zeros((0, 2))
        if follow in ("cross", "arrive"):  # the mask isn't followed here; start fresh afterwards
            planner.reset()
            off_frames, on_walkable, side = 0, True, None
        if follow == "arrive":
            lines.append((TEXT["arrive"], (255, 255, 255)))
        elif follow == "cross":
            r = np.arange(bev.z0, 10.0, STEP)
            pts = np.stack([np.zeros_like(r), r], 1)
            lines.append((TEXT["cross"], (255, 255, 255)))
        else:
            off_frames = 0 if on_walkable else off_frames + 1
            on_frames = on_frames + 1 if on_walkable else 0
            if on_frames >= fps:          # back on the sidewalk: the turn's landing side is done
                landing = 0
            off_path = off_frames >= warn_after
            pts = planner.update(corridor, follow, off_path, landing if off_path else 0, top)
            lines.append((TEXT[follow], (255, 255, 255)))
            if off_path:
                if landing:                      # after a turn, the side we're steering to
                    side = "left" if landing < 0 else "right"
                elif len(pts) and side:          # otherwise the side the arrow points to
                    side = "left" if planner.heading < 0 else "right"
                lines.append((f"Off walkable area: sidewalk to the {side}" if side
                              else "Off walkable area: no sidewalk in view", (0, 0, 255)))
        draw_path(frame, pts, cam)
        if not args.no_inset:
            draw_inset(frame, top, bev, pts)
        if nxt is not None and until is not None and until <= LEAD_S + 2 and nxt != follow:
            lines.insert(0, (f"{TEXT[nxt]} in {until:.0f} s", (0, 220, 255)))
        cv2.putText(frame, f"{int(t // 60)}:{t % 60:04.1f}", (int(w * 0.02), h - int(h * 0.03)),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 1500, (255, 255, 255), max(1, w // 600), cv2.LINE_AA)
        draw_text(frame, lines)
        writer.write(frame)

        guided = follow not in ("cross", "arrive")
        log.append({"t": round(t, 3), "instruction": follow, "on_walkable": int(on_walkable),
                    "nearest_side": side or "",
                    "heading_deg": round(float(np.degrees(planner.heading)), 2) if guided else "",
                    "path_m": round(float(np.hypot(*(pts[-1] - pts[0]))) if len(pts) > 1 else 0.0, 2),
                    "turn_shown": int(guided and planner.turn is not None and planner.turn_votes >= 4),
                    "horizon": round(hz, 3),
                    "offset_m": round(planner.offset if planner.merging else 0.0, 2) if guided else "",
                    "floor_share": round(float(walk.mean()), 4)})
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    if not log:
        raise SystemExit("no frames read")

    with open(out_path.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
    guided = [r for r in log if r["heading_deg"] != ""]
    if guided:
        heading = np.array([r["heading_deg"] for r in guided], float)
        jitter = np.abs(np.diff(heading)).mean() if len(heading) > 1 else 0.0
        print(f"{len(log)} frames; {len(guided)} following the mask: "
              f"{sum(1 - r['on_walkable'] for r in guided)} off walkable ground, "
              f"{sum(r['path_m'] < 1 for r in guided)} with no path, "
              f"{sum(r['turn_shown'] for r in guided)} showing a turn; "
              f"heading changes {jitter:.2f} deg/frame on average")
    print(f"wrote {out_path} and {out_path.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
