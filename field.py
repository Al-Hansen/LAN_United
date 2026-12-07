from __future__ import annotations
import math


def wrap_angle_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def body_to_world(forward, right, heading_deg):
    t = math.radians(heading_deg)
    return forward * math.sin(t) + right * math.cos(t), forward * math.cos(t) - right * math.sin(t)


def world_to_body(dx, dy, heading_deg):
    t = math.radians(heading_deg)
    return dx * math.sin(t) + dy * math.cos(t), dx * math.cos(t) - dy * math.sin(t)


def heading_toward(dx, dy):
    return math.degrees(math.atan2(dx,dy))


def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])


def normalize(vx,vy):
    d = math.hypot(vx,vy)
    if d < 1e-9:
        return 0.0,0.0
    return vx/d,vy/d


class Field:
    def __init__(self, cfg):
        self.cfg = cfg
        self.half_width = cfg['width_m'] / 2
        self.half_length = cfg['length_m'] / 2

    def attack_goal(self, name):
        if name not in ('north','south'):
            raise ValueError(f'Invalid goal name: {name}')
        return (0.0,self.half_length if name=='north' else -self.half_length)

    def goal_for_order(self, order):
        if tuple(order) == ('A','B'):
            return 'north'  # purple left, green right while facing the goal
        if tuple(order) == ('B','A'):
            return 'south'  # green left, purple right while facing the goal
        return None

    def marker_world_points(self, goal_name):
        """3D coordinates (m), corresponding to four observed square CENTERS.

        A calibration prerequisite is measuring these center coordinates.
        Bottom marker centers are 2 in above floor; top centers use the
        team's measured 24 in height (optional for normal localization).
        """
        if goal_name not in ('north','south'):
            raise ValueError(goal_name)
        x = self.cfg['marker_center_x_m']
        y = (self.half_length if goal_name=='north' else -self.half_length)
        y += (1 if goal_name=='north' else -1) * self.cfg['marker_y_offset_from_field_end_m']
        left_x, right_x = (-x,x) if goal_name=='north' else (x,-x)
        top_z = self.cfg['marker_top_center_z_m']
        bottom_z = self.cfg['marker_bottom_center_z_m']
        return {'top_left':(left_x,y,top_z),
                'top_right':(right_x,y,top_z),
                'bottom_left':(left_x,y,bottom_z),
                'bottom_right':(right_x,y,bottom_z)}

    def marker_world_corners(self, goal_name):
        """3-D outer corners of every 4in marker on the vertical goal plane.

        Each tuple is (top-left, top-right, bottom-right, bottom-left)
        as seen when looking straight into that goal from the playing field.
        Any two opposite-color squares can provide eight point correspondences.
        """
        centers = self.marker_world_points(goal_name)
        half = self.cfg['marker_side_m']/2.0
        # Facing north goal, viewer's right is +X; facing south it is -X.
        horizontal_sign = 1 if goal_name == 'north' else -1
        out = {}
        for key, (x,y,z) in centers.items():
            d = horizontal_sign * half
            out[key] = ((x-d, y, z+half),
                        (x+d, y, z+half),
                        (x+d, y, z-half),
                        (x-d, y, z-half))
        return out

    def goal_box_world_corners(self,goal_name):
        """Four corners of the 48x24 inch FLOOR rectangle at either goal.

        Order is FAR left, FAR right, NEAR right, NEAR left, as viewed by a
        camera facing the goal from the playing field; Z=0 on the mat.
        The two boxes are IDENTICAL: their color alone never tells which
        goal (north/south) the robot is facing.
        """
        if goal_name not in ('north','south'):
            raise ValueError(goal_name)
        half=self.cfg['goal_box_width_m']/2
        y_goal=self.half_length if goal_name=='north' else -self.half_length
        y_near=y_goal + (-1 if goal_name=='north' else 1)*self.cfg['goal_box_depth_m']
        left,right=(-half,half) if goal_name=='north' else (half,-half)
        return ((left,y_goal,0.0), (right,y_goal,0.0),
                (right,y_near,0.0), (left,y_near,0.0))

    def contains_robot_center(self,x,y,margin=None):
        """Conservative eroded polygon, including 12-in angled corners."""
        m = self.cfg['robot_boundary_margin_m'] if margin is None else margin
        wx = self.half_width - abs(x)
        wy = self.half_length - abs(y)
        if wx < m or wy < m:
            return False
        # Distance from 45-degree diagonal border = (wx+wy-chamfer)/sqrt(2)
        return wx + wy >= self.cfg['corner_chamfer_m'] + math.sqrt(2)*m

    def shot_corridor_blocked(self,ball,goal,robots,radius):
        """Any mapped robot too close to the intended ball-to-goal segment?"""
        bx,by = ball
        gx,gy = goal
        dx,dy = gx-bx, gy-by
        den = dx*dx+dy*dy
        if den <= 1e-9:
            return True
        for point in robots:
            rx,ry = point[:2]
            t = max(0.0,min(1.0,((rx-bx)*dx+(ry-by)*dy)/den))
            if t < 0.02 or t > 1.0:
                continue
            if math.hypot(rx-(bx+t*dx),ry-(by+t*dy)) < radius:
                return True
        return False
