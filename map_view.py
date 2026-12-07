from __future__ import annotations
import math


def render_map(world, navigator=None, now=None, team=None, width=480, height=660,
               debug=None):
    import cv2
    import numpy as np
    import time

    now = time.monotonic() if now is None else now
    f = world.field
    img = np.full((height, width, 3), (42, 46, 46), dtype=np.uint8)
    scale = min((width - 58) / f.cfg['width_m'], (height - 88) / f.cfg['length_m'])

    def pix(x, y):
        return int(round(width / 2 + x * scale)), int(round((height - 16) / 2 - y * scale))

    x, y, c = f.half_width, f.half_length, f.cfg['corner_chamfer_m']
    corners = [(-x+c,y), (x-c,y), (x,y-c), (x,-y+c),
               (x-c,-y), (-x+c,-y), (-x,-y+c), (-x,y-c)]
    cv2.polylines(img, [np.asarray([pix(*v) for v in corners], np.int32)], True,
                  (95, 165, 150), 2, cv2.LINE_AA)
    goal_half_w = f.cfg['goal_width_m'] / 2
    for name in ('north', 'south'):
        gy = f.attack_goal(name)[1]
        box = f.goal_box_world_corners(name)
        cv2.rectangle(img, pix(*box[0][:2]), pix(*box[2][:2]), (78,78,78), -1)
        cv2.line(img, pix(-goal_half_w, gy), pix(goal_half_w, gy), (215,215,215), 5)
        for key, point in f.marker_world_points(name).items():
            if key.startswith('bottom_'):
                purple = ((name=='north' and key=='bottom_left') or
                          (name=='south' and key=='bottom_right'))
                color = (170,70,170) if purple else (70,165,70)
                cv2.circle(img, pix(point[0],point[1]), 5, color, -1)
    cv2.line(img, pix(-x,0), pix(x,0), (90,110,110), 1)

    status, pose = (world.localization_status(now) if hasattr(world,'localization_status')
                    else ('TRUSTED',world.pose(now)) if world.pose(now) is not None
                    else ('NO POSE',None))
    if pose is not None:
        center = pix(pose.x, pose.y)
        color=(255,160,35) if status=='TRUSTED' else (160,160,160)
        cv2.circle(img, center, 8, color, -1 if status=='TRUSTED' else 2)
        angle = math.radians(pose.yaw_deg)
        head = pix(pose.x + .23*math.sin(angle), pose.y + .23*math.cos(angle))
        cv2.arrowedLine(img, center, head, color, 2, tipLength=.35)
        if status=='APPROX':
            cv2.putText(img,'APPROX', (center[0]+10,center[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX,.4,(190,190,190),1)
    # Map tracks generated from approximate poses are too unreliable to plot.
    if status=='TRUSTED':
        ball = world.active_ball(now)
        if ball is not None:
            cv2.circle(img, pix(*ball.position(now)), 9, (45,45,240), -1)
        for track in world.robots:
            if now-track.timestamp <= world.cfg['max_robot_age_s']:
                pt = pix(*track.position(now))
                cv2.circle(img, pt, 9, (45,195,220), 2)
                cv2.putText(img, track.label[:1].upper(), (pt[0]+11, pt[1]+3),
                            cv2.FONT_HERSHEY_SIMPLEX, .35, (170,220,225), 1)
        if navigator is not None and getattr(navigator,'nav_mode','MAPPED')=='MAPPED':
            line = []
            if pose is not None:
                line.append(pix(pose.x,pose.y))
            line += [pix(*xy) for xy in getattr(navigator,'path', [])]
            if len(line) > 1:
                cv2.polylines(img, [np.asarray(line, np.int32)], False, (220,170,65), 1)
            # V2.5.5: show the planned shooting-side staging point and
            # intended goal-facing orientation (not a live steering command).
            stage=getattr(navigator,'path_goal',None)
            ball_for_stage=getattr(navigator,'ball_for_path',None)
            if stage is not None and ball_for_stage is not None and team in navigator.teams:
                goal=f.attack_goal(navigator.teams[team]['attack_goal'])
                gx,gy=goal[0]-ball_for_stage[0],goal[1]-ball_for_stage[1]
                norm=math.hypot(gx,gy)
                if norm>0.001:
                    center=pix(*stage)
                    tip=pix(stage[0]+.24*gx/norm,stage[1]+.24*gy/norm)
                    cv2.circle(img,center,6,(255,210,100),2,cv2.LINE_AA)
                    cv2.arrowedLine(img,center,tip,(255,210,100),2,cv2.LINE_AA,tipLength=.35)
    cv2.putText(img, 'ESTIMATES ONLY - NOT COLLISION SAFE', (8,18),
                cv2.FONT_HERSHEY_SIMPLEX, .46, (225,225,225), 1)
    nav_name = getattr(navigator,'state','MAP')
    cv2.putText(img, f'{nav_name} | {team or "?"} | {status}', (8,height-10),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (225,225,225), 1)
    if debug is None:
        return img  # compatibility: legacy 480x660 map when no status requested

    panel_width = 760
    panel = np.full((height,panel_width,3),(29,33,37),dtype=np.uint8)
    y_text=22
    x_text=12

    def line(value='', section=False, color=None, max_lines=2):
        nonlocal y_text
        if section:
            y_text += 6
        text = str(value)
        # OpenCV doesn't wrap text; explicitly wrap in short chunks.
        pieces=[]
        while len(text)>48:
            loc=text.rfind(' ',0,49)
            if loc<20: loc=48
            pieces.append(text[:loc])
            text=text[loc:].lstrip()
        pieces.append(text)
        if len(pieces) > max_lines:
            pieces = pieces[:max_lines]
            pieces[-1] = pieces[-1][:45] + '...'
        for piece in pieces:
            if y_text>=height-12:
                return
            cv2.putText(panel,piece,(x_text,y_text),cv2.FONT_HERSHEY_SIMPLEX,
                        .45 if section else .39,
                        color or ((210,210,210) if not section else (150,220,220)),
                        1,cv2.LINE_AA)
            y_text += 16 if section else 15

    def pretty_motion(label,motion):
        if motion is None: return f'{label}: n/a'
        return (f'{label}: f={motion.forward:+.2f} '
                f's={motion.strafe:+.2f} y={motion.yaw:+.2f}')

    line('SOCCER ROBOT V3.2 / LIVE DEBUG',section=True)
    drive_state = 'armed' if debug.get('drive_armed') else 'disarmed'
    line(f'Mode {debug.get("mode", "map")}   Team {team or "?"}   Drive {drive_state}')
    card = debug.get('color_correction', {})
    card_label = (' F:' + ('on' if card.get('front') else 'off') +
                  ' R:' + ('on' if card.get('rear') else 'off')) if card else ''
    line('Lighting: '+str(debug.get('lighting_profile','default')) + card_label)
    line('Nav: '+str(debug.get('nav_mode',getattr(navigator,'nav_mode','N/A'))))
    line('State: '+str(debug.get('state',nav_name)))
    line('Action: '+str(debug.get('reason','')))
    if navigator is not None:
        stage=getattr(navigator,'path_goal',None)
        if getattr(navigator,'nav_mode',None)=='MAPPED' and stage is not None:
            line(f'Goal-facing stage: ({stage[0]:+.2f}, {stage[1]:+.2f}) m')
        elif getattr(navigator,'nav_mode',None)=='RELATIVE':
            aligned_since=getattr(navigator,'relative_preaim_since',None)
            if aligned_since is not None:
                line(f'Goal-facing pre-aim: {max(0.,now-aligned_since):.2f} s')
    line('LOCALIZATION',section=True)
    line('Pose: '+status)
    if pose is not None:
        line(f'x={pose.x:+.2f} y={pose.y:+.2f} yaw={pose.yaw_deg:+.1f} deg')
        line(f'src={pose.source} age={max(0,now-pose.timestamp):.2f}s')
    for camera in ('front','rear'):
        info=getattr(world,'last_pose_diagnostics',{}).get(camera,{})
        count=info.get('corners',0)
        pts=info.get('centers',0)
        age=now-info['stamp'] if info.get('stamp') is not None else None
        line(f'{camera}: corners={count} centers={pts} '
             f'age={age:.2f}s' if age is not None else f'{camera}: no pose measurements')
        line(camera+' reason: '+info.get('reason','unknown'))
    line('VISION (image-relative)',section=True)
    for camera in ('front','rear'):
        obs=debug.get(camera)
        if obs is None: continue
        ball_x=f'{obs.ball.x:+.2f}' if obs.ball else 'none'
        goal_order=debug.get('goal_order')
        goal=obs.goal_for(goal_order) if goal_order else None
        goal_x=f'{goal.x:+.2f}' if goal else 'none'
        line(f'{camera}: ball x={ball_x} goal x={goal_x}')
        line(f'  hats={len(obs.robots)} goals={len(obs.goals)} '
             f'age={debug.get(camera+"_age",float("inf")):.2f}s')
        line(f'  height rejected={obs.diagnostics.get("hat_extent_rejected",0)} '
             f'uncertain={obs.diagnostics.get("hat_extent_uncertain",0)}')
        if not obs.diagnostics.get('hats_enabled', True):
            line('  HATS OFF', color=(80,100,255))
        if obs.ball:
            line(f'  confidence={getattr(obs.ball,"confidence",1.):.2f} '
                 f'partial={int(getattr(obs.ball,"partial",False))} close={int(getattr(obs.ball,"close_visible",False))}')
    # Separate columns keep blocking reasons visible instead of clipping the
    # bottom of a long localization/debug panel.
    x_text=392
    y_text=22
    line('SENSORS / DRIVE',section=True)
    fault = debug.get('loop_fault_details', {})
    if fault:
        line(f'STOP LATCHED: {fault.get("elapsed_ms",0):.0f}ms > '
             f'{fault.get("limit_ms",0):.0f}ms', color=(80,100,255))
        line('Fault stage: '+str(fault.get('slowest_stage') or fault.get('checkpoint')),
             color=(80,100,255))
    line('Safety: '+('; '.join(debug.get('safety_reasons',())) or 'none'))
    sensor=debug.get('sensor')
    if sensor:
        line(f'enable={int(sensor.run_enabled)} penalty={int(sensor.penalty_mode)} '
             f'ToF={sensor.tof_cm if sensor.tof_cm is not None else "?"}cm')
        active=[k.replace('ir_','') for k,v in sensor.boundaries.items() if v]
        line('IR active: '+(', '.join(active) if active else 'none'))
        line(f'Kicker: timed unspool; BACK={int(sensor.return_limit)}')
        if not sensor.healthy: line('FAULT: '+sensor.fault)
    line(pretty_motion('Requested',debug.get('requested')))
    line(pretty_motion('Selected body',debug.get('applied')))
    wheels=debug.get('wheel_throttles')
    if wheels:
        line('Wheel commands: '+', '.join(f'{k}={v:+.2f}' for k,v in wheels.items()))
    drive_status=debug.get('drive_status',{})
    if drive_status:
        line('Drive: '+str(drive_status.get('status',drive_status.get('reason','n/a'))), max_lines=1)
    line(f"Kicker armed={int(bool(debug.get('kicker_armed',False)))} "
         f"state={debug.get('kicker_state','IDLE')}")
    line('Firing guard: '+str(debug.get('guard_reason','not checked')))
    line('TRACKING / TIMING',section=True)
    tracking=debug.get('tracking',{})
    if tracking:
        line('Forward: '+str(tracking.get('vision_resume') or tracking.get('forward_block_reason','n/a')))
    line(f'Control {debug.get("loop_hz",0.):.1f}Hz '
         f'work {debug.get("loop_work_ms",0.):.1f}ms')
    slowest = debug.get('loop_slowest_stage')
    stages = debug.get('loop_stages_ms', {})
    line(f'Slowest: {slowest or "n/a"} {stages.get(slowest,0):.1f}ms')
    display_perf = debug.get('display_performance', {})
    power = debug.get('power', {})
    if display_perf:
        line(f'GUI {display_perf.get("render_ms",0):.0f}ms / dropped {display_perf.get("dropped",0)} | Pi {power.get("hex","n/a")}', max_lines=1)
    else:
        line(f'Stopped warmup: {debug.get("startup_ms",0):.0f}ms')
    for camera,perf in debug.get('performance',{}).items():
        line(f'{camera}: {perf.get("vision_fps",0.):.1f}fps '
             f'age={perf.get("frame_age_ms")}ms', max_lines=1)
        if perf.get('error'): line('ERROR: '+perf['error'], color=(80,100,255))
    line('HAT DISTANCE EVIDENCE',section=True)
    hat_context = debug.get('hat_context', {})
    line(hat_context.get('status', 'No metric assessment yet'))
    line(f'Outside field={hat_context.get("outside_field_count",0)} '
         f'beyond ball={hat_context.get("approach_beyond_ball_count",0)}')
    line('Approach: '+hat_context.get('approach_reason', 'not evaluated'))
    for camera in ('front', 'rear'):
        records = hat_context.get(camera, [])
        # Keep the nearest known range visible; full per-hat reasons are in
        # the HATS log and camera overlays, without overflowing the panel.
        known = [item for item in records if item.get('body_range_m')]
        if known:
            item = min(known, key=lambda entry: entry['body_range_m'][0])
            lo, hi = item['body_range_m']
            line(f'{camera} {item["color"]}: est {lo:.2f}..{hi:.2f}m', max_lines=1)
        elif records:
            line(f'{camera}: '+records[0].get('reason','range unknown'), max_lines=1)
    return np.concatenate([img,panel],axis=1)


def draw_world(world, now, width=480, height=660):
    return render_map(world, now=now, width=width, height=height)
