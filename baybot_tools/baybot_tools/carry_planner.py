"""carry_planner.py - plan how to grab an object and carry it to the bay, from anywhere.

Plain Python + numpy, no ROS, unit-tested (test/test_carry_planner.py).

Why a planner of our own: Nav2 plans for the robot on its own. While carrying,
BayBot is a different shape: the gripper arms, fingers and the caged object stick
out up to 0.8 m in front and 0.55 m to each side. And a ball only stays caged if
the robot turns ON THE SPOT and then drives STRAIGHT (curves and speed changes
shake it loose). So the carry route is a list of straight legs with on-the-spot
turns between them, checked against the map for the real shape of the robot.

The robot is modelled as points along its outline (chassis, wheels, V-plough,
arms, fingers) for each gripper pose, plus the caged object as a circle. Every
check transforms those points into the world and asks the clearance function how
far each one is from the nearest obstacle.

    clearance(xs, ys)   numpy arrays of world points -> distance (m) to the nearest
                        obstacle. At run time it comes from the SLAM map (walls,
                        pillars, bay) plus the other objects the camera measured.

Planning steps
  1. GRAB: try 16 approach directions. One is usable if the robot can stand behind
     the object with the gripper stowed, swing the arms open, drive onto the object
     and close the fingers round it (it may push the object on a little first,
     close_after, to find room for the fingers).
  2. SEARCH: Dijkstra over a grid of robot (base) positions, 0.3 m apart.
       straight leg  the caged robot's outline must stay clear all along it
       turn          the outline must stay clear while it turns on the spot
     cost = metres driven + turn_cost x radians turned (turns are slow and risky)
  3. GOAL: end at goal_base facing north (straight at the bay), driving the last
     leg straight north from pre_goal_base, so the object arrives lined up with
     the bay opening.
  4. SHORTCUT: drop grid points where one straight leg can replace several.
"""
import heapq
import math

import numpy as np

# ---------- robot geometry (base_footprint frame, metres; see the URDF) ----------
HINGE = (0.235, 0.235)      # arm hinges at the tips of the V-plough (x, |y|)
ARM_LEN = 0.47
FINGER_LEN = 0.46
PAD = 0.012                 # half the plate thickness

# gripper pose name -> (left arm direction, left finger angle relative to the arm)
# (the same numbers as baybot_tools/gripper.py)
POSES = {
    'stow': (math.pi, math.pi),
    'ready_large': (0.66, math.pi),
    'hold_large': (0.66, -1.88),
    'ready_small': (0.20, math.pi),
    'hold_small': (-0.30, math.pi),
}


def _segment_points(x1, y1, x2, y2, spacing=0.05):
    n = max(1, int(math.hypot(x2 - x1, y2 - y1) / spacing))
    return [(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n) for k in range(n + 1)]


def body_points(arm, finger):
    """Outline points (N x 2 array) of the robot with the gripper at (arm, finger)."""
    pts = []
    # chassis x -0.22..0.08, y -0.15..0.15, and the wheels out to |y| = 0.195
    for x1, y1, x2, y2 in [(-0.22, -0.15, 0.08, -0.15), (0.08, -0.15, 0.08, 0.15),
                           (0.08, 0.15, -0.22, 0.15), (-0.22, 0.15, -0.22, -0.15),
                           (-0.06, 0.195, 0.06, 0.195), (-0.06, -0.195, 0.06, -0.195)]:
        pts += _segment_points(x1, y1, x2, y2)
    # V-plough
    pts += _segment_points(0.09, 0.0, 0.235, 0.23) + _segment_points(0.09, 0.0, 0.235, -0.23)
    for side in (1, -1):
        hx, hy = HINGE[0], side * HINGE[1]
        a = side * arm
        ex, ey = hx + ARM_LEN * math.cos(a), hy + ARM_LEN * math.sin(a)
        pts += _segment_points(hx, hy, ex, ey)
        f = a + side * finger
        pts += _segment_points(ex, ey, ex + FINGER_LEN * math.cos(f), ey + FINGER_LEN * math.sin(f))
    return np.array(pts)


def blend(pose_a, pose_b, u):
    """Gripper angles part-way (u = 0..1) between two named poses, as the joints move."""
    a1, f1 = POSES[pose_a]
    a2, f2 = POSES[pose_b]
    return a1 + (a2 - a1) * u, f1 + (f2 - f1) * u


def poses_for_radius(radius):
    """(ready, hold) gripper pose names for an object of this radius."""
    return ('ready_large', 'hold_large') if radius > 0.2 else ('ready_small', 'hold_small')


def _angle_diff(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def _signed(a, b):
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


class CarryPlanner:
    """Plans the grab direction and the carry legs for one object."""

    def __init__(self, clearance, radius, hold, gap, bounds=(-3.8, 3.8, -3.8, 3.8),
                 step=0.3, margin=0.04, turn_cost=0.4):
        self.clearance = clearance
        self.radius = radius
        self.hold = hold
        self.gap = gap
        self.bounds = bounds
        self.step = step
        self.margin = margin
        self.turn_cost = turn_cost
        self.ready, self.hold_pose = poses_for_radius(radius)
        self.caged = body_points(*POSES[self.hold_pose])
        self.opened = body_points(*POSES[self.ready])
        self.stowed = body_points(*POSES['stow'])
        self._turn_cache = {}
        self._leg_cache = {}
        self._grid = None

    # ---------- shape checks ----------
    def _clear(self, poses, points, with_object):
        """True if the outline `points` is clear at every pose in `poses` (K x 3)."""
        poses = np.atleast_2d(np.asarray(poses, dtype=float))
        c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
        wx = poses[:, 0][:, None] + c * points[:, 0] - s * points[:, 1]
        wy = poses[:, 1][:, None] + s * points[:, 0] + c * points[:, 1]
        if np.min(self.clearance(wx.ravel(), wy.ravel())) < PAD + self.margin:
            return False
        if with_object:
            ox = poses[:, 0] + self.hold * np.cos(poses[:, 2])
            oy = poses[:, 1] + self.hold * np.sin(poses[:, 2])
            if np.min(self.clearance(ox, oy)) < self.radius + self.margin:
                return False
        return True

    def leg_ok(self, p, q, points=None, with_object=True, spacing=0.06):
        """True if the robot can drive straight from base p to base q."""
        key = (p, q)
        if points is None and key in self._leg_cache:
            return self._leg_cache[key]
        heading = math.atan2(q[1] - p[1], q[0] - p[0])
        n = max(1, int(math.hypot(q[0] - p[0], q[1] - p[1]) / spacing))
        u = np.linspace(0.0, 1.0, n + 1)
        poses = np.column_stack([p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u,
                                 np.full(n + 1, heading)])
        ok = self._clear(poses, self.caged if points is None else points, with_object)
        if points is None:
            self._leg_cache[key] = ok
        return ok

    def turn_ok(self, p, h_from, h_to):
        """True if the caged robot can turn on the spot at p from h_from to h_to."""
        delta = _signed(h_to, h_from)
        if abs(delta) < 0.05:
            return True
        if self._full_turn_ok(p):
            return True
        key = (p, round(h_from, 2), round(h_to, 2))
        if key not in self._turn_cache:
            n = max(2, int(abs(delta) / 0.12))
            hs = h_from + delta * np.linspace(0.0, 1.0, n + 1)
            poses = np.column_stack([np.full(n + 1, p[0]), np.full(n + 1, p[1]), hs])
            self._turn_cache[key] = self._clear(poses, self.caged, True)
        return self._turn_cache[key]

    def _sweep_ok(self, base, heading, pose_a, pose_b, with_object, steps=12):
        """True if the gripper can move from pose_a to pose_b at this base pose."""
        for k in range(steps + 1):
            if not self._clear([(base[0], base[1], heading)],
                               body_points(*blend(pose_a, pose_b, k / steps)), with_object):
                return False
        return True

    # ---------- grabbing ----------
    def grab_options(self, obj, close_options=(0.0, 0.3, 0.6, 0.9, 1.2, 1.5),
                     extra_gaps=(0.0, 0.3, 0.6, -0.2, -0.4), directions=16):
        """Usable grabs: list of (heading, gap, close_after, base after closing).

        For each approach heading: stand `gap` behind the object (trying further
        back, or closer in, if there is no room to open the arms there), open the gripper, drive
        onto the object, then push it on by close_after until there is room for the
        fingers to close round it.
        """
        options = []
        for k in range(directions):
            h = 2.0 * math.pi * k / directions
            hx, hy = math.cos(h), math.sin(h)
            touch = (obj[0] - self.hold * hx, obj[1] - self.hold * hy)
            gap = None
            for extra in extra_gaps:
                g = max(0.05, self.gap + extra)
                stand = (obj[0] - (self.hold + g) * hx, obj[1] - (self.hold + g) * hy)
                if (self._sweep_ok(stand, h, 'stow', self.ready, False)
                        and self.leg_ok(stand, touch, self.opened, with_object=False)):
                    gap = g
                    break
            if gap is None:
                continue
            for close_after in close_options:
                base = (round(touch[0] + close_after * hx, 3), round(touch[1] + close_after * hy, 3))
                if close_after > 0 and not self.leg_ok(touch, base, self.opened, with_object=True):
                    break
                if self._sweep_ok(base, h, self.ready, self.hold_pose, True):
                    options.append((h, gap, close_after, base))
                    break
        return options

    # ---------- search ----------
    def _grid_points(self):
        """Grid of base positions where the robot fits with the gripper stowed."""
        if self._grid is None:
            xmin, xmax, ymin, ymax = self.bounds
            xs = np.arange(xmin, xmax + 1e-9, self.step)
            ys = np.arange(ymin, ymax + 1e-9, self.step)
            gx, gy = np.meshgrid(xs, ys, indexing='ij')
            ok = self.clearance(gx.ravel(), gy.ravel()) >= 0.36
            self._grid = {}
            for (i, j), good in zip(np.ndindex(gx.shape), ok):
                if good:
                    self._grid[(i, j)] = (round(float(gx[i, j]), 3), round(float(gy[i, j]), 3))
        return self._grid

    def _near(self, p, radius):
        grid = self._grid_points()
        xmin, _, ymin, _ = self.bounds
        ci, cj = int(round((p[0] - xmin) / self.step)), int(round((p[1] - ymin) / self.step))
        k = int(math.ceil(radius / self.step)) + 1
        out = []
        for i in range(ci - k, ci + k + 1):
            for j in range(cj - k, cj + k + 1):
                q = grid.get((i, j))
                if q is not None and q != p and math.hypot(q[0] - p[0], q[1] - p[1]) <= radius + 1e-6:
                    out.append(q)
        return out

    # 8 grid directions (E, NE, N, ... ) as angles
    DIRS = [math.atan2(dj, di) for di, dj in
            [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]]

    def _full_turn_ok(self, p):
        """True if the caged robot can spin a full circle at p (quick test)."""
        if not hasattr(self, '_reach'):
            pts = np.vstack([self.caged, [[self.hold + self.radius, 0.0]]])
            self._reach = float(np.max(np.hypot(pts[:, 0], pts[:, 1])))
        c = float(self.clearance(np.array([p[0]]), np.array([p[1]]))[0])
        return c >= self._reach + PAD + self.margin

    def _turn(self, p, h_from, h_to):
        """Cost of turning on the spot at p, or None if the caged robot cannot."""
        if _angle_diff(h_from, h_to) > 0.05:
            if not (self._full_turn_ok(p) or self.turn_ok(p, h_from, h_to)):
                return None
        return self.turn_cost * _angle_diff(h_from, h_to)

    def _build_cost_to_go(self, pre, north):
        """Backward Dijkstra: for every grid point p and leaving direction h,
        depart[(p, h)] = (cost to reach the goal by leaving p in direction h, next point).
        """
        depart = {}
        on_grid = set(self._grid_points().values())
        queue, counter, done = [], 0, set()
        # arriving at pre with heading h costs only the final turn to north
        for p in self._near(pre, 3 * self.step):
            h = math.atan2(pre[1] - p[1], pre[0] - p[0])
            t = self._turn(pre, h, north)
            if t is not None and self.leg_ok(p, pre):
                d = math.hypot(pre[0] - p[0], pre[1] - p[1]) + t
                if d < depart.get((p, round(h, 2)), (math.inf,))[0]:
                    depart[(p, round(h, 2))] = (d, pre, h)
                    counter += 1
                    heapq.heappush(queue, (d, counter, p, h))
        while queue:
            cost, _, q, h = heapq.heappop(queue)
            if (q, round(h, 2)) in done:
                continue
            done.add((q, round(h, 2)))
            # arriving at q with heading g, then leaving with h: predecessors of q
            for g in self.DIRS:
                t = self._turn(q, g, h)
                if t is None:
                    continue
                p = (round(q[0] - self.step * round(math.cos(g)), 3),
                     round(q[1] - self.step * round(math.sin(g)), 3))
                if p not in on_grid or not self.leg_ok(p, q):
                    continue
                d = cost + t + math.hypot(q[0] - p[0], q[1] - p[1])
                if d < depart.get((p, round(g, 2)), (math.inf,))[0]:
                    depart[(p, round(g, 2))] = (d, q, g)
                    counter += 1
                    heapq.heappush(queue, (d, counter, p, g))
        return depart

    def _arrive(self, q, h, pre, north):
        """Cheapest (cost, leaving heading) after arriving at q with heading h."""
        if q == pre:
            t = self._turn(pre, h, north)
            return (math.inf, None) if t is None else (t, None)
        best = (math.inf, None)
        for out in self.DIRS:
            entry = self._depart.get((q, round(out, 2)))
            if entry is None:
                continue
            t = self._turn(q, h, out)
            if t is not None and t + entry[0] < best[0]:
                best = (t + entry[0], out)
        # leaving straight for the goal from near it (any angle)
        entry_h = math.atan2(pre[1] - q[1], pre[0] - q[0])
        entry = self._depart.get((q, round(entry_h, 2)))
        if entry is not None:
            t = self._turn(q, h, entry_h)
            if t is not None and t + entry[0] < best[0]:
                best = (t + entry[0], entry_h)
        return best

    def plan(self, obj, goal_base, pre_goal_base):
        """Plan the grab and the carry for an object at `obj`.

        The robot must end at goal_base facing north, driving the last leg
        straight north from pre_goal_base.
        Returns {heading, gap, close_after, waypoints: [base positions]} (waypoints[0]
        is the base when the gripper has closed, waypoints[-1] is goal_base) or None.
        """
        goal = (round(goal_base[0], 3), round(goal_base[1], 3))
        pre = (round(pre_goal_base[0], 3), round(pre_goal_base[1], 3))
        north = math.pi / 2
        if getattr(self, '_goal', None) != (goal, pre):
            self._goal = (goal, pre)
            self._goal_ok = self.leg_ok(pre, goal)
            self._depart = self._build_cost_to_go(pre, north) if self._goal_ok else {}
        if not self._goal_ok:
            return None
        best = None
        for h0, gap, close_after, start in self.grab_options(obj):
            links = self._near(start, 1.0)
            if math.hypot(pre[0] - start[0], pre[1] - start[1]) <= 1.5:
                links.append(pre)
            for q in links:
                h = math.atan2(q[1] - start[1], q[0] - start[0])
                t = self._turn(start, h0, h)
                if t is None or not self.leg_ok(start, q):
                    continue
                rest, _ = self._arrive(q, h, pre, north)
                total = close_after + t + math.hypot(q[0] - start[0], q[1] - start[1]) + rest
                if total < math.inf and (best is None or total < best[0]):
                    best = (total, h0, gap, close_after, start, q, h)
        if best is None:
            return None
        _, h0, gap, close_after, start, q, h = best
        points = [start, q]
        while q != pre:
            _, out = self._arrive(q, h, pre, north)
            _, nxt, h = self._depart[(q, round(out, 2))]
            q = nxt
            points.append(q)
        points = self._shortcut(points, h0, north) + [goal]
        return {'heading': h0, 'gap': gap, 'close_after': close_after, 'waypoints': points}

    def _shortcut(self, points, heading, final_heading):
        """Replace runs of grid legs with single straight legs where that is also clear."""
        out = [points[0]]
        i, h = 0, heading
        last = len(points) - 1
        while i < last:
            j = last
            while j > i + 1:
                p, q = points[i], points[j]
                new_h = math.atan2(q[1] - p[1], q[0] - p[0])
                if j == last:
                    nxt = final_heading
                else:
                    r = points[j + 1]
                    nxt = math.atan2(r[1] - q[1], r[0] - q[0])
                if self.turn_ok(p, h, new_h) and self.leg_ok(p, q) and self.turn_ok(q, new_h, nxt):
                    break
                j -= 1
            h = math.atan2(points[j][1] - points[i][1], points[j][0] - points[i][0])
            out.append(points[j])
            i = j
        return out

    # ---------- plan B: push it somewhere roomier first ----------
    def plan_nudge(self, obj, min_room=0.5, roll=0.4, avoid=None,
                   distances=(0.6, 1.0, 1.4, 1.8, 2.2), directions=16):
        """Find a straight push (gripper stowed, object in the V) to a roomier spot.

        Used when the object cannot be caged where it is (too close to walls or
        pillars for the arms and fingers) or when it blocks the way to the bay.
        The object may roll on after the push, so the line is checked `roll`
        metres further for the object alone. Of the possible ends (at least
        `min_room` of clearance, and not inside the `avoid` box (xmin, xmax,
        ymin, ymax), e.g. the area in front of the bay) it picks the roomiest,
        preferring short pushes. The mission re-measures the object afterwards
        and tries to plan again, nudging up to three times.
        Returns {heading, start, end, object_end} (base positions) or None.
        """
        best = None
        for k in range(directions):
            h = 2.0 * math.pi * k / directions
            hx, hy = math.cos(h), math.sin(h)
            stand = (round(obj[0] - (self.hold + self.gap) * hx, 3),
                     round(obj[1] - (self.hold + self.gap) * hy, 3))
            if not self._clear([(stand[0], stand[1], h)], self.stowed, False):
                continue
            for d in distances:
                end_obj = (obj[0] + d * hx, obj[1] + d * hy)
                end = (round(end_obj[0] - self.hold * hx, 3), round(end_obj[1] - self.hold * hy, 3))
                if not self.leg_ok(stand, end, self.stowed, with_object=False):
                    break
                if not self._object_line_ok(obj, (end_obj[0] + roll * hx, end_obj[1] + roll * hy)):
                    break
                if avoid is not None and (avoid[0] <= end_obj[0] <= avoid[1]
                                          and avoid[2] <= end_obj[1] <= avoid[3]):
                    continue
                room = float(self.clearance(np.array([end_obj[0]]), np.array([end_obj[1]]))[0])
                if room >= min_room:
                    score = 0.3 * d - room
                    if best is None or score < best[0]:
                        best = (score, {'heading': h, 'start': stand, 'end': end,
                                        'object_end': end_obj})
        return None if best is None else best[1]

    def _object_line_ok(self, a, b, spacing=0.05):
        """True if the object alone can roll in a straight line from a to b."""
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / spacing))
        u = np.linspace(0.0, 1.0, n + 1)
        xs, ys = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
        return bool(np.min(self.clearance(xs, ys)) >= self.radius + self.margin)

    def plan_push_route(self, obj, goal_base, pre_goal_base, goal_room=0.6, max_checks=60,
                        turn_cost=2.0, avoid=None):
        """Plan C: a route of straight pushes (gripper stowed, object in the V, NOT
        caged) to a spot where the object can be caged and carried to the bay.

        Used when the object is somewhere too tight for the open gripper to get
        it out (the caged large sphere is 1.1 m wide). Each leg is one straight
        push: the robot gets behind the object, pushes it along the line and
        stops. Changing direction means getting behind it again, so it costs
        turn_cost. The goal is the nearest grid point with at least goal_room of
        clearance from which plan() finds a caged route.
        Returns a list of object positions [start, ..., end] or None.
        """
        on_grid = set(self._grid_points().values())
        self.plan(obj, goal_base, pre_goal_base)       # builds the cost-to-go table
        connected = {p for (p, _h) in self._depart}    # caged robot can reach the bay from here
        start = (round(obj[0], 3), round(obj[1], 3))
        queue, counter = [(0.0, 0, start, None, None)], 0
        came, done, checks = {}, set(), 0
        while queue:
            cost, _, p, h, parent = heapq.heappop(queue)
            key = (p, None if h is None else round(h, 2))
            if key in done:
                continue
            done.add(key)
            came[key] = parent
            if parent is not None and checks < max_checks:
                inside = avoid is not None and (avoid[0] <= p[0] <= avoid[1]
                                                and avoid[2] <= p[1] <= avoid[3])
                room = float(self.clearance(np.array([p[0]]), np.array([p[1]]))[0])
                near_connected = any(q in connected for q in self._near(p, 0.5))
                if room >= goal_room and not inside and near_connected:
                    checks += 1
                    if self.plan(p, goal_base, pre_goal_base) is not None:
                        path, k = [], key
                        while k is not None:
                            path.append(k[0])
                            k = came[k]
                        return self._merge_straight(path[::-1])
            for q in self._near(p, 1.5 * self.step) if p in on_grid else self._near(p, 0.6):
                d = math.atan2(q[1] - p[1], q[0] - p[0])
                if not self._push_ok(p, q, d, new_approach=(h is None or _angle_diff(d, h) > 0.05)):
                    continue
                counter += 1
                step = math.hypot(q[0] - p[0], q[1] - p[1])
                change = 0.0 if h is None or _angle_diff(d, h) <= 0.05 else turn_cost
                heapq.heappush(queue, (cost + step + change, counter, q, d, key))
        return None

    def _push_ok(self, a, b, heading, new_approach):
        """True if the stowed robot can push the object straight from a to b."""
        hx, hy = math.cos(heading), math.sin(heading)
        if new_approach:
            # stand behind it: normally `gap` back, closer in if that is blocked
            for g in (self.gap, 0.25, 0.05):
                stand = (a[0] - (self.hold + g) * hx, a[1] - (self.hold + g) * hy)
                if self._clear([(stand[0], stand[1], heading)], self.stowed, False):
                    break
            else:
                return False
        else:
            stand = (a[0] - self.hold * hx, a[1] - self.hold * hy)
        end = (b[0] - self.hold * hx, b[1] - self.hold * hy)
        return (self.leg_ok(stand, end, self.stowed, with_object=False)
                and self._object_line_ok(a, b))

    @staticmethod
    def _merge_straight(points):
        """Merge consecutive legs that go the same way into one."""
        out = [points[0]]
        for i in range(1, len(points) - 1):
            a, b, c = out[-1], points[i], points[i + 1]
            h1 = math.atan2(b[1] - a[1], b[0] - a[0])
            h2 = math.atan2(c[1] - b[1], c[0] - b[0])
            if _angle_diff(h1, h2) > 0.05:
                out.append(b)
        out.append(points[-1])
        return out
