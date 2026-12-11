#!/usr/bin/env python3
"""Replay a finished run in RViz (runs inside the ROS 2 Humble container `final_mot_rviz`).

  scripts/dev.sh replay outputs/run/<run> [--tag dev_submission|submission_1|submission_2] [--seq M02]
                                          [--fps 5] [--start 0] [--once]
Reads only files (run CSVs, images, poses, Dev GT) and publishes display topics; it never writes.

Frames: map = sequence reference frame of the released ego poses (x fwd, y left, z up);
        ego  = current ego (TF map -> ego from T_reference_from_ego); camera = optical frame.
Topics:
  /mot/image (+ /mot/camera_info)  image with measurement boxes, output ids and Dev GT marks
  /mot/tracks   output tracks: sphere + "#id cls" + 3 s trail (blue Car, orange Scooter)
  /mot/meas     all lifted measurements of this frame (small cubes, same colours, faint)
  /mot/gt       Dev GT: green TRACK / red IGNORE discs (r = 1 m) with ids and trails
  /mot/scope    ROI box (x 0-80, y +-35) and the camera FOV wedge, in the ego frame
  /mot/ego_path ego trajectory;  /mot/status  frame id and counts
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mot.dataset import DATASETS, iter_frames  # noqa: E402

RGB = {'Car': (0.1, 0.5, 1.0), 'Scooter': (1.0, 0.55, 0.0)}
BGR = {'Car': (255, 128, 0), 'Scooter': (0, 140, 255)}
IMG_SCALE = 0.5


def quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    return q


def tf(parent, child, T, stamp):
    m = TransformStamped()
    m.header.frame_id, m.child_frame_id, m.header.stamp = parent, child, stamp
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
    q = quat(T[:3, :3])
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = map(float, q)
    return m


def col(rgb, a=1.0):
    return ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(a))


def P(x):
    return Point(x=float(x[0]), y=float(x[1]), z=float(x[2]))


def proj(calib, xyz):
    pc = calib.T_cam_ego[:3, :3] @ np.asarray(xyz, float) + calib.T_cam_ego[:3, 3]
    if pc[2] <= 0.2:
        return None
    uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), calib.K, calib.D)
    return tuple(int(round(v)) for v in uv[0, 0])


class Replay(Node):
    def __init__(self, a):
        super().__init__('mot_replay')
        self.a = a
        run = Path(a.run)
        if not run.is_absolute():
            run = ROOT / run
        self.run = run
        track, role = ('02', 'development') if a.tag == 'dev_submission' else (
            ('01', 'test') if a.tag == 'submission_1' else ('02', 'test'))
        self.det, self.trk = defaultdict(list), defaultdict(list)
        for r in csv.DictReader(open(run / ('%s_detections.csv' % a.tag))):
            self.det[r['Id']].append(r)
        for r in csv.DictReader(open(run / ('%s_tracks.csv' % a.tag))):
            self.trk[r['Id']].append(r)
        self.gt = {}
        if role == 'development':
            self.gt = {r['Id']: json.loads(r['Target']) for r in
                       csv.DictReader(open(DATASETS['02'] / 'development/development_solution.csv'))}
        self.frames = [f for f in iter_frames(DATASETS[track], role, only_seq=[a.seq] if a.seq else None)]
        self.frames = self.frames[a.start:]
        info = json.loads((run / 'test_info.json').read_text())
        h = info.get('dev_hota') or {}
        self.title = '%s %s  %s' % (run.name, info.get('variant', ''), ('Dev HOTA %.2f' % h['score']) if h else '')
        self.pub = {k: self.create_publisher(MarkerArray, '/mot/' + k, 10) for k in ('tracks', 'meas', 'gt', 'scope', 'status')}
        self.pimg = self.create_publisher(Image, '/mot/image', 10)
        self.pinfo = self.create_publisher(CameraInfo, '/mot/camera_info', 10)
        self.ppath = self.create_publisher(PathMsg, '/mot/ego_path', 10)
        self.tfb = TransformBroadcaster(self)
        self.get_logger().info('%d frames, %s' % (len(self.frames), self.title))

    def play(self):
        while rclpy.ok():
            trails, gtrails, path, seq = defaultdict(lambda: deque(maxlen=30)), defaultdict(lambda: deque(maxlen=30)), [], None
            for fr in self.frames:
                if fr.seq != seq:
                    trails.clear()
                    gtrails.clear()
                    path = []
                    seq = fr.seq
                t0 = time.time()
                self.publish(fr, trails, gtrails, path)
                time.sleep(max(0.0, 1.0 / self.a.fps - (time.time() - t0)))
                if not rclpy.ok():
                    return
            if self.a.once:
                return

    def publish(self, fr, trails, gtrails, path):
        st = self.get_clock().now().to_msg()
        Tw = fr.T_ref_ego
        to_w = lambda x: Tw[:3, :3] @ np.asarray(x, float) + Tw[:3, 3]  # noqa: E731
        self.tfb.sendTransform([tf('map', 'ego', Tw, st),
                                tf('ego', 'camera', np.linalg.inv(fr.calib.T_cam_ego), st)])
        # image
        im = cv2.imread(str(fr.image_path))
        for r in self.det[fr.id]:
            x1, y1, x2, y2 = (int(float(r[k])) for k in ('x1', 'y1', 'x2', 'y2'))
            cv2.rectangle(im, (x1, y1), (x2, y2), BGR[r['cls']], 2)
            cv2.putText(im, '%.0fm' % float(r['zc']), (x1, y2 + 18), 0, 0.6, BGR[r['cls']], 2)
        g = self.gt.get(fr.id, {})
        for kind, c in (('targets', (0, 220, 0)), ('ignore', (0, 0, 240))):
            for o in g.get(kind, []):
                uv = proj(fr.calib, o['xyz'])
                if uv:
                    cv2.drawMarker(im, uv, c, cv2.MARKER_TILTED_CROSS, 22, 3)
        for r in self.trk[fr.id]:
            uv = proj(fr.calib, [float(r[k]) for k in ('x', 'y', 'z')])
            if uv:
                cv2.circle(im, uv, 9, BGR[r['cls']], -1)
                cv2.putText(im, '#%s' % r['track_id'], (uv[0] + 8, uv[1] - 8), 0, 0.9, (255, 255, 255), 3)
        cv2.putText(im, fr.id + ('  DUP' if fr.duplicate else ''), (12, 40), 0, 1.2, (255, 255, 255), 3)
        im = cv2.resize(im, None, fx=IMG_SCALE, fy=IMG_SCALE)
        msg = Image()
        msg.header.frame_id, msg.header.stamp = 'camera', st
        msg.height, msg.width, msg.encoding, msg.step = im.shape[0], im.shape[1], 'bgr8', im.shape[1] * 3
        msg.data = im.tobytes()
        self.pimg.publish(msg)
        ci = CameraInfo()
        ci.header = msg.header
        ci.height, ci.width = msg.height, msg.width
        K = fr.calib.K.copy()
        K[:2] *= IMG_SCALE
        ci.k = K.flatten().tolist()
        ci.d = fr.calib.D.tolist()
        ci.distortion_model = 'plumb_bob'
        ci.p = np.hstack([K, np.zeros((3, 1))]).flatten().tolist()
        ci.r = np.eye(3).flatten().tolist()
        self.pinfo.publish(ci)
        # markers
        def ma():
            m = Marker()
            m.action = Marker.DELETEALL
            return MarkerArray(markers=[m])

        def mk(ns, i, typ, frame='map'):
            m = Marker()
            m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = frame, st, ns, i, typ
            m.pose.orientation.w = 1.0
            return m
        T = ma()
        live = set()
        for k, r in enumerate(self.trk[fr.id]):
            w = to_w([float(r[c]) for c in ('x', 'y', 'z')])
            key = (r['track_id'], r['cls'])
            trails[key].append(w)
            live.add(key)
            s = mk('trk', k, Marker.SPHERE)
            s.pose.position = P(w)
            s.scale.x = s.scale.y = s.scale.z = 1.2
            s.color = col(RGB[r['cls']])
            t = mk('trk_txt', k, Marker.TEXT_VIEW_FACING)
            t.pose.position = P(w + [0, 0, 1.6])
            t.scale.z = 1.0
            t.color = col((1, 1, 1))
            t.text = '#%s %s' % (r['track_id'], r['cls'][0])
            T.markers += [s, t]
        for k, (key, tr) in enumerate(trails.items()):
            if key in live and len(tr) > 1:
                l = mk('trail', k, Marker.LINE_STRIP)
                l.scale.x = 0.25
                l.color = col(RGB[key[1]], 0.8)
                l.points = [P(p) for p in tr]
                T.markers.append(l)
        self.pub['tracks'].publish(T)
        M = ma()
        for k, r in enumerate(self.det[fr.id]):
            m = mk('meas', k, Marker.CUBE)
            m.pose.position = P(to_w([float(r[c]) for c in ('x', 'y', 'z')]))
            m.scale.x = m.scale.y = m.scale.z = 0.5
            m.color = col(RGB[r['cls']], 0.45)
            M.markers.append(m)
        self.pub['meas'].publish(M)
        G = ma()
        k = 0
        for kind, c in (('targets', (0.1, 0.9, 0.1)), ('ignore', (0.95, 0.1, 0.1))):
            for o in g.get(kind, []):
                w = to_w(o['xyz'])
                gtrails[o['id']].append(w)
                d = mk('gt', k, Marker.CYLINDER)
                d.pose.position = P(w)
                d.scale.x = d.scale.y = 2.0
                d.scale.z = 0.15
                d.color = col(c, 0.5)
                t = mk('gt_txt', k, Marker.TEXT_VIEW_FACING)
                t.pose.position = P(w + [0, 0, -1.2])
                t.scale.z = 0.8
                t.color = col(c)
                t.text = o['id']
                G.markers += [d, t]
                if len(gtrails[o['id']]) > 1:
                    l = mk('gt_trail', k, Marker.LINE_STRIP)
                    l.scale.x = 0.15
                    l.color = col(c, 0.6)
                    l.points = [P(p) for p in gtrails[o['id']]]
                    G.markers.append(l)
                k += 1
        self.pub['gt'].publish(G)
        # scope (ego frame): ROI rectangle on the road plane, FOV wedge
        S = MarkerArray()
        roi = mk('roi', 0, Marker.LINE_STRIP, 'ego')
        roi.scale.x = 0.2
        roi.color = col((0.8, 0.8, 0.8), 0.6)
        roi.points = [P(p) for p in ([0, -35, -1.8], [80, -35, -1.8], [80, 35, -1.8], [0, 35, -1.8], [0, -35, -1.8])]
        half = np.arctan2(fr.calib.width / 2, fr.calib.K[0, 0])
        fov = mk('fov', 1, Marker.LINE_STRIP, 'ego')
        fov.scale.x = 0.15
        fov.color = col((1, 1, 0.3), 0.6)
        fov.points = [P([80, 80 * np.tan(half), -1.8]), P([0, 0, -1.8]), P([80, -80 * np.tan(half), -1.8])]
        txt = mk('status', 2, Marker.TEXT_VIEW_FACING, 'ego')
        txt.pose.position = P([0, 0, 8])
        txt.scale.z = 1.5
        txt.color = col((1, 1, 1))
        txt.text = '%s | %s | meas %d  out %d  GT %d/%d' % (
            self.title, fr.id, len(self.det[fr.id]), len(self.trk[fr.id]),
            len(g.get('targets', [])), len(g.get('ignore', [])))
        S.markers = [roi, fov, txt]
        self.pub['scope'].publish(S)
        path.append(Tw[:3, 3].copy())
        pm = PathMsg()
        pm.header.frame_id, pm.header.stamp = 'map', st
        for p in path:
            ps = PoseStamped()
            ps.header = pm.header
            ps.pose.position = P(p)
            ps.pose.orientation.w = 1.0
            pm.poses.append(ps)
        self.ppath.publish(pm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tag', default='dev_submission')
    ap.add_argument('--seq', default=None)
    ap.add_argument('--fps', type=float, default=5.0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    rclpy.init()
    node = Replay(a)
    try:
        node.play()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
