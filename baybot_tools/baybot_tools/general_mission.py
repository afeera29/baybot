"""general_mission.py - deliver the three objects wherever they are (any layout).

The fixed-layout mission (mission.py, mission_fixed.yaml) follows routes planned
by hand for the supplied layout. This mode plans everything at run time, so it
also works for `layout:=random`:

  1. SURVEY      Nav2 to lookout points spread over the arena; at each one turn a
                 full circle and measure every object the camera sees. Stop as
                 soon as all objects have been seen.
  For each object (large sphere first, so it ends at the back of the bay):
  2. LOOK CLOSER Nav2 to a point about 1.3 m from the rough position and measure
                 it again (camera distance estimates are best close up).
  3. CLEAR LANE  if another object sits in the area in front of the bay, push it
                 out of the way first (it would block the final approach).
  4. PLAN        carry_planner: the grab direction and straight carry legs for the
                 robot with the object caged, checked on the SLAM map for the
                 real outline of arms, fingers and object, ending on this
                 object's lane, facing the bay.
                 If no plan exists (the object is too close to walls/pillars for
                 the 1.1 m wide caged robot), plan a route of plain pushes (V-plough,
                 gripper stowed) to roomier ground, do it, measure again, re-plan.
  5. GRAB        Nav2 behind the object, line up with the camera, open, drive onto
                 it and close the gripper on the move (as in mission.py).
  6. CARRY       each leg: turn on the spot, drive straight.
  7. INTO BAY    open and stow the gripper, then push the object straight along its
                 lane into the bay (large: centre, deep; small sphere left, cylinder
                 right, in front of it), and back out.

Only the robot's own sensors and the SLAM map are used: object positions come
from the camera, the robot's position from AMCL. No Gazebo ground truth.
"""
import math
import time

import cv2
import numpy as np

from baybot_tools.carry_planner import CarryPlanner
from baybot_tools.gripper import poses_for
from baybot_tools.mission import Mission, MissionAborted, CAMERA
from baybot_tools.mission_geometry import (START_POSE_WORLD, hold_distance,
                                           object_from_detection)

# Area in front of the bay that must be free for the final approach (world, m)
APPROACH_ZONE = (-0.9, 0.9, -1.0, 1.6)


def in_box(p, box):
    """True if point p is inside box (xmin, xmax, ymin, ymax)."""
    return box[0] <= p[0] <= box[1] and box[2] <= p[1] <= box[3]


class MapClearance:
    """Distance (m) from world points to the nearest wall/pillar on the SLAM map.

    Built once from the OccupancyGrid with OpenCV's distance transform. Unknown
    cells count as obstacles, to be safe.
    """

    def __init__(self, grid, extra_margin=0.03):
        info = grid.info
        data = np.array(grid.data, dtype=np.int16).reshape(info.height, info.width)
        free = (data == 0).astype(np.uint8)
        self.dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * info.resolution - extra_margin
        self.res = info.resolution
        self.ox, self.oy = info.origin.position.x, info.origin.position.y
        q = info.origin.orientation
        self.oyaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def __call__(self, xs, ys):
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        # world -> map frame (the map starts at the start pad)
        sx, sy, syaw = START_POSE_WORLD
        dx, dy = xs - sx, ys - sy
        mx = math.cos(syaw) * dx + math.sin(syaw) * dy
        my = -math.sin(syaw) * dx + math.cos(syaw) * dy
        # map frame -> grid cell
        c, s = math.cos(-self.oyaw), math.sin(-self.oyaw)
        gx = c * (mx - self.ox) - s * (my - self.oy)
        gy = s * (mx - self.ox) + c * (my - self.oy)
        j = np.floor(gx / self.res).astype(int)
        i = np.floor(gy / self.res).astype(int)
        h, w = self.dist.shape
        inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        out = np.zeros(xs.shape)
        out[inside] = self.dist[i[inside], j[inside]]
        return out


class GeneralMission(Mission):
    """Mission that plans grabs and carry routes at run time (any layout)."""

    def __init__(self, io, nav, plan):
        super().__init__(io, nav, plan)
        self.known = {}          # name -> (x, y) measured by the camera
        self.delivered = set()
        self.map_clear = None

    # ---------- the map ----------
    def wait_for_map(self, timeout=20.0):
        """Build the clearance function from the SLAM map."""
        end = time.time() + timeout
        while self.io.map_msg is None and time.time() < end:
            time.sleep(0.2)
        if self.io.map_msg is None:
            raise MissionAborted('no /map received (is navigation.launch.py running?)')
        self.map_clear = MapClearance(self.io.map_msg)

    def clearance_without(self, name):
        """Clearance function: the map plus every other undelivered object we know of."""
        others = [(xy, self.plan['objects'][n]['radius'])
                  for n, xy in self.known.items() if n != name and n not in self.delivered]

        def clear(xs, ys):
            out = self.map_clear(xs, ys)
            for (ox, oy), r in others:
                out = np.minimum(out, np.hypot(np.asarray(xs) - ox, np.asarray(ys) - oy) - r)
            return out
        return clear

    def planner_for(self, name):
        cfg = self.plan['objects'][name]
        return CarryPlanner(self.clearance_without(name), cfg['radius'],
                            hold_distance(cfg['radius']), float(cfg['approach_gap']))

    def lane_goal(self, cfg):
        """(goal_base, pre_goal_base): where the robot stops, facing the bay, before letting go."""
        hold = hold_distance(cfg['radius'])
        x, release_y = cfg['lane_x'], cfg['release_y']
        return (x, release_y - hold), (x, release_y - hold - 0.4)

    # ---------- finding objects ----------
    def survey(self, names):
        """Visit lookouts, turning a full circle at each, until every object is seen."""
        estimates = {n: [] for n in names}
        robot = self.pose()
        lookouts = sorted(self.plan['lookouts'],
                          key=lambda p: math.hypot(p[0] - robot[0], p[1] - robot[1]))
        for lx, ly in lookouts:
            if all(len(estimates[n]) >= 3 for n in names):
                break
            if any(math.hypot(lx - x, ly - y) < 0.8 for x, y in self.known.values()):
                continue  # an object is sitting there: Nav2 cannot see small objects
            yaw = math.atan2(-ly, -lx)  # face the arena centre
            try:
                self.go_to((lx, ly, yaw), 'lookout')
            except MissionAborted as err:
                self.log.warn(f'{err}: skipping this lookout')
                continue
            self.spin_and_collect(names, estimates)
            for n in names:
                if estimates[n]:
                    self.known[n] = self.average(estimates[n])
                    self.state['measured'][n] = [round(c, 2) for c in self.known[n]]
            self.report(f'Survey: seen {", ".join(n for n in names if estimates[n]) or "nothing yet"}')
        missing = [n for n in names if n not in self.known]
        if missing:
            self.log.warn(f'Survey did not find: {", ".join(missing)}')

    def spin_and_collect(self, names, estimates):
        """Turn a full circle, measuring every object near the image centre."""
        self.report('Turning a full circle, measuring every object it sees')
        turned, last = 0.0, self.pose()[2]
        while turned < 2.0 * math.pi:
            robot = self.pose()
            for n in names:
                cfg = self.plan['objects'][n]
                t = self.io.targets.get(cfg['detector'])
                if t is not None and t.z > 0.0 and abs(t.x) < 0.3:
                    est = object_from_detection(robot, t.x, t.y, CAMERA, cfg['target_height'])
                    if est is not None:
                        dist = math.hypot(est[0] - robot[0], est[1] - robot[1])
                        estimates[n].append((est, dist))
            self.io.drive(0.0, self.plan['search_turn_speed'])
            time.sleep(0.1)
            yaw = self.pose()[2]
            turned += abs(math.atan2(math.sin(yaw - last), math.cos(yaw - last)))
            last = yaw
        self.stop()

    @staticmethod
    def average(estimates):
        """Weighted mean of (position, distance) estimates; close views count most."""
        best = sorted(estimates, key=lambda e: e[1])[:8]
        weights = [1.0 / max(0.5, d) ** 2 for _, d in best]
        x = sum(w * e[0] for w, (e, _) in zip(weights, best)) / sum(weights)
        y = sum(w * e[1] for w, (e, _) in zip(weights, best)) / sum(weights)
        return (x, y)

    def look_closer(self, name):
        """Nav2 to a point ~1.3 m from the object, face it and measure it again."""
        cfg = self.plan['objects'][name]
        obj = self.known[name]
        robot = self.pose()
        clear = self.clearance_without(name)
        base_angle = math.atan2(robot[1] - obj[1], robot[0] - obj[0])
        for offset in (0.0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8, math.pi):
            a = base_angle + offset
            p = (obj[0] + 1.3 * math.cos(a), obj[1] + 1.3 * math.sin(a))
            if clear(np.array([p[0]]), np.array([p[1]]))[0] >= 0.45:
                try:
                    self.go_to((p[0], p[1], a + math.pi), 'a closer look')
                    break
                except MissionAborted:
                    continue
        self.face(obj)
        try:
            self.known[name] = self.measure(cfg)
        except MissionAborted:
            self.known[name] = self.search(cfg, max_turn=2.0 * math.pi)
        return self.known[name]

    def find(self, name):
        """Make sure we know where an object is (survey the lookouts if not)."""
        if name not in self.known:
            self.survey([name])
        if name not in self.known:
            raise MissionAborted(f'{name} not found from any lookout')
        return self.look_closer(name)

    # ---------- pushing without the cage ----------
    def push_object(self, name, a, b):
        """One straight push with the V-plough (gripper stowed): object from a to b."""
        cfg = self.plan['objects'][name]
        hold = hold_distance(cfg['radius'])
        self.grip('stow', wait=0.5)
        self.get_behind(a, b, hold, float(cfg['approach_gap']))
        a = self.aim(cfg, a)
        self.report(f'Pushing {name} (not caged) to ({b[0]:.2f}, {b[1]:.2f})')
        self.push(a, b, hold)
        self.back_off(0.4)
        time.sleep(1.0)  # let it stop rolling
        self.face(b)
        try:
            self.known[name] = self.measure(cfg)
        except MissionAborted:
            self.known[name] = self.search(cfg, max_turn=2.0 * math.pi)
        self.state['measured'][name] = [round(c, 2) for c in self.known[name]]
        return self.known[name]

    def clear_lane(self, name):
        """Push any other undelivered object out of the area in front of the bay."""
        for other in list(self.known):
            if other == name or other in self.delivered or not in_box(self.known[other], APPROACH_ZONE):
                continue
            self.report(f'{other} is in front of the bay: moving it out of the way first')
            nudge = self.planner_for(other).plan_nudge(self.known[other], avoid=APPROACH_ZONE)
            if nudge is None:
                self.log.warn(f'Cannot move {other} out of the way')
                continue
            self.push_object(other, self.known[other], nudge['object_end'])

    # ---------- one object ----------
    def deliver(self, name):
        """Find, plan, grab, carry and push one object into the bay."""
        cfg = self.plan['objects'][name]
        hold = hold_distance(cfg['radius'])
        ready, hold_pose = poses_for(cfg['radius'])
        self.state['objects'][name] = 'active'
        self.report(f'===== {name} =====', current=name, route=[])
        self.grip('stow', wait=0.5)
        obj = self.find(name)
        self.clear_lane(name)
        goal, pre = self.lane_goal(cfg)

        plan = None
        for attempt in range(4):
            self.report(f'Planning how to grab and carry {name}')
            planner = self.planner_for(name)
            plan = planner.plan(obj, goal, pre)
            if plan is not None:
                break
            self.report(f'{name} is too boxed in to cage here: planning pushes to roomier ground')
            route = planner.plan_push_route(obj, goal, pre, avoid=APPROACH_ZONE)
            if route is None:
                nudge = planner.plan_nudge(obj)
                if nudge is None:
                    raise MissionAborted('no way to grab it or push it anywhere better')
                route = [obj, nudge['object_end']]
            self.state['route'] = [list(p) for p in route]
            for a, b in zip(route[:-1], route[1:]):
                obj = self.push_object(name, obj, b)
        if plan is None:
            raise MissionAborted('could not plan a carry after 4 tries')

        heading = plan['heading']
        target = (obj[0] + math.cos(heading), obj[1] + math.sin(heading))
        self.state['route'] = [list(obj)] + [list(p) for p in plan['waypoints']]
        self.report(f'Plan: grab heading {math.degrees(heading):.0f} deg, '
                    f'{len(plan["waypoints"]) - 1} carry legs')

        # grab
        self.get_behind(obj, target, hold, plan['gap'])
        obj = self.aim(cfg, obj)
        self.grip(ready)
        self.capture(cfg, hold_pose, obj, plan['close_after'])

        # carry: turn on the spot, drive straight, for each leg
        for wp in plan['waypoints'][1:]:
            self.face(wp)
            x, y, _ = self.pose()
            self.push((x, y), wp, 0.0)

        # into the bay along this object's lane
        self.face((cfg['lane_x'], 3.0))
        self.grip(ready)
        self.grip('stow')
        x, y, _ = self.pose()
        start = (cfg['lane_x'], y + hold)
        self.report(f'Pushing {name} straight into the bay')
        self.push(start, (cfg['lane_x'], cfg['target_y']), hold)
        self.back_off(0.9)
        self.delivered.add(name)
        self.report(f'{name}: done')

    def run(self):
        """Survey, then deliver every object in the plan's order."""
        only = self.io.only
        names = [only] if only and only != 'all' else self.plan['order']
        self.report('Mission started (general mode: plans at run time)',
                    objects={n: 'waiting' for n in names}, started=time.time())
        self.wait_for_map()
        self.survey(list(self.plan['order']))
        for name in names:
            try:
                self.deliver(name)
                self.state['objects'][name] = 'done'
            except MissionAborted as err:
                self.stop()
                self.log.error(f'{name}: {err}')
                self.state['objects'][name] = f'failed: {err}'
            self.report(current='')
        took = time.time() - self.state['started']
        summary = ', '.join(f'{k} {v}' for k, v in self.state['objects'].items())
        self.report(f'Mission finished in {took / 60:.1f} min: {summary}', finished=time.time())
