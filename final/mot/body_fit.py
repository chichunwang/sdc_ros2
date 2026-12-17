"""Causal, metric 3D car template matching on an estimated road plane."""
from itertools import product

import cv2
import numpy as np


# Body coordinates: fractions of length, width and height from the footprint centre.
# +longitudinal is the front. Taper the upper cabin and inset the wheels.
POINTS = np.array([
    [.50,.5,.09],[.50,-.5,.09],[-.50,-.5,.09],[-.50,.5,.09],
    [.50,.47,.49],[.50,-.47,.49],[-.50,-.47,.55],[-.50,.47,.55],
    [.19,.38,1.],[.19,-.38,1.],[-.34,-.38,1.],[-.34,.38,1.],
    [.31,.45,0],[.31,-.45,0],[-.31,-.45,0],[-.31,.45,0],
    [.46,.42,.43],[.46,-.42,.43],[-.48,-.44,.49],[-.48,.44,.49],
    [.32,.47,.59],[.32,-.47,.59],[-.41,-.47,.62],[-.41,.47,.62],
    [.1,.39,1.],[.1,-.39,1.],[-.12,-.39,1.],[-.12,.39,1.],
    [.12,.42,.78],[.12,-.42,.78],[-.22,-.42,.78],[-.22,.42,.78],
    [.12,.47,.55],[.12,-.47,.55],[-.22,-.47,.55],[-.22,.47,.55],
    [.12,.49,.42],[.12,-.49,.42],[-.22,-.49,.42],[-.22,.49,.42],
], float)
EDGES = [(i,j) for start in (0,4,8,20) for i,j in
         [(start+k,start+(k+1)%4) for k in range(4)]]
EDGES += [(i,i+4) for i in range(4)] + [(i+20,i+8) for i in range(4)]
EDGES += [(4,20),(5,21),(6,22),(7,23)]
DEFAULT = np.array([4.4, 1.82, 1.58])
SCALES = np.array([.46, .15, .19])


def body_points(grid, poses):
    """Rows: ground x,y, yaw in radians, physical length,width,height in metres."""
    poses = np.atleast_2d(poses).astype(float)
    centre = grid.surface(poses[:,:2])
    heading = np.column_stack((np.cos(poses[:,2]),np.sin(poses[:,2]),np.zeros(len(poses))))
    side = np.cross(grid.up,heading)
    side /= np.linalg.norm(side,axis=1)[:,None]
    axes = np.stack((np.cross(side,grid.up),side,np.broadcast_to(grid.up,side.shape)),axis=1)
    return centre[:,None,:] + (POINTS[None,:,:]*poses[:,None,3:]) @ axes


def project(grid, poses):
    """Vectorised five-coefficient plumb-bob projection, no Jacobian allocation."""
    pc = (body_points(grid,poses)-grid.camera) @ grid.R.T
    x,y = (pc[:,:,:2]/np.maximum(pc[:,:,2:],.2)).transpose(2,0,1)
    k1,k2,p1,p2,k3 = grid.D.ravel()
    r = x*x+y*y
    k = 1+r*(k1+r*(k2+r*k3))
    u = grid.K[0,0]*(x*k+2*p1*x*y+p2*(r+2*x*x))+grid.K[0,2]
    v = grid.K[1,1]*(y*k+p1*(r+2*y*y)+2*p2*x*y)+grid.K[1,2]
    return np.stack((u,v),axis=-1)


def lane_axis(grid, plane_info, direction):
    """Use a marking vanishing point only when compatible with observed motion."""
    if not plane_info or plane_info.get('status') != 'used':
        return None
    ref = plane_info.get('refine') or {}
    if 'b' not in ref:
        return None
    b = grid.R.T @ np.linalg.solve(grid.K,ref['b'])
    choices = []
    for axis in (np.cross(grid.up,b), b):
        d = axis[:2].copy()
        if np.linalg.norm(d) < 1e-6:
            continue
        d /= np.linalg.norm(d)
        if d @ direction < 0:
            d = -d
        choices.append((d @ direction, np.arctan2(d[1],d[0])))
    if choices and max(choices)[0] >= np.cos(np.deg2rad(15)):
        return max(choices)[1]
    return None


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


class Appearance:
    """Scores in the current crop. Hide foreground pixels before computing support."""
    def __init__(self, image, box, blockers):
        l,t,r,b=box
        self.x,self.y=max(0,int(l-(r-l)*.5)),max(0,int(t-(b-t)*.4))
        roi=image[self.y:int(b+(b-t)*.4),self.x:int(r+(r-l)*.5)]
        self.gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY).astype(np.float32)
        smooth=cv2.GaussianBlur(self.gray,(5,5),1.2)
        edge=np.abs(cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3))
        self.edge=cv2.GaussianBlur(np.minimum(edge/150.,1.),(5,5),1.4)
        blue,green,red=cv2.split(roi.astype(np.float32))
        tail=np.clip((red-np.maximum(blue,green)-15.)/65.,0.,1.)
        white=np.clip((smooth-165.)/75.,0.,1.)
        # A bright local contrast is required to avoid all-white body panels.
        head=white*np.clip((smooth-cv2.GaussianBlur(smooth,(0,0),5))/35.,0.,1.)
        kernel=np.ones((5,5),np.uint8)
        self.tail=cv2.dilate(tail,kernel)
        self.head=cv2.dilate(head,kernel)
        self.visible=np.ones(roi.shape[:2],bool)
        for a,y,c,d in blockers:
            self.visible[max(0,int(y)-self.y-2):max(0,int(d)-self.y+3),
                         max(0,int(a)-self.x-2):max(0,int(c)-self.x+3)]=False

    def cues(self, uv, left):
        # Sample the near side only. Longitudinal rear and front are not interchangeable.
        x=np.rint(uv[:,:,0]-self.x).astype(int)
        y=np.rint(uv[:,:,1]-self.y).astype(int)
        h,w=self.gray.shape
        ok=(x>=0)&(x<w)&(y>=0)&(y<h)
        x,y=x.clip(0,w-1),y.clip(0,h-1)
        ok &= self.visible[y,x]
        def side(field, first):
            inds=np.where(left[:,None],[0,3],[1,2])+first
            return field[np.arange(len(uv))[:,None],inds]
        edge=self.edge[y,x]
        roof=np.mean((edge*ok)[:,[8,9,10,11,24,25,26,27]],axis=1)
        glass=self.gray[y,x]
        contrast=np.clip((side(glass,36)-side(glass,28))/65.,0.,1.)
        valid=side(ok,28)&side(ok,32)&side(ok,36)
        window=(valid*(.5*contrast+.5*side(edge,32))).mean(axis=1)
        lights=np.column_stack(((self.head[y,x]*ok)[:,16:18].max(axis=1),
                                (self.tail[y,x]*ok)[:,18:20].max(axis=1)))
        return roof,window,lights.max(axis=1)


def heading_prior(last, time, yaw):
    """Advance the previous fit by observed turning. Relax after a gap or a sharp change."""
    if last is None:
        return None
    stamp, _, previous, motion = last
    dt = time - stamp
    turn = wrap(yaw-motion)
    if not 0. < dt <= .3 or abs(turn) > np.deg2rad(30.):
        return None
    # Decay the body-versus-velocity offset, not the actual change in course.
    predicted = yaw + wrap(previous-motion)*np.exp(-dt/.35)
    return predicted, np.deg2rad(3. + 45.*dt)


def match(grid, image, event, seed, yaw, dimensions, lane, stable=False, heading=None):
    """Coarse-to-fine bounded search with separate image, shape and motion terms."""
    l,t,r,b=event['box']
    frame=Appearance(image,event['box'],event['blocked'])
    # A truncated side only bounds the silhouette. Do not reward a shorter car.
    left_cut=any(a<=l+3 and c>=l-3 for a,_,c,_ in event['blocked'])
    right_cut=any(a<=r+3 and c>=r-3 for a,_,c,_ in event['blocked'])
    bottom_cut=any(a<=(l+r)/2<=c for a,_,c,_ in event['blocked'])
    tyres=event['anchors']
    ray=seed[:2]-grid.camera[:2]
    ray=ray/np.linalg.norm(ray)
    lat=np.array([-ray[1],ray[0]])
    def score(poses):
        uv=project(grid,poses)
        # Projected limits from the hull and tyre contacts.
        lo=uv[:,:16].min(axis=1)
        hi=uv[:,:16].max(axis=1)
        edges=np.column_stack((lo[:,0]-l,lo[:,1]-t,hi[:,0]-r,hi[:,1]-b))
        if left_cut:
            edges[:,0]=np.maximum(0.,edges[:,0])
        if right_cut:
            edges[:,2]=np.minimum(0.,edges[:,2])
        if bottom_cut:
            edges[:,3]=np.minimum(0.,edges[:,3])
        scale=max(2.,.045*(b-t))
        extent=np.mean(np.minimum((edges/scale)**2,9.),axis=1)
        left=ray[0]*np.sin(poses[:,2])-ray[1]*np.cos(poses[:,2])>0
        roof,window,light=frame.cues(uv,left)
        tyre=np.zeros(len(poses))
        if tyres:
            idx=np.where(left[:,None],[12,15],[13,14])
            contacts=uv[np.arange(len(poses))[:,None],idx]
            err=np.linalg.norm(contacts[:,:,None,:]-np.array(tyres)[None,None,:,:2],axis=3)
            if len(tyres)==2:
                err=np.minimum(err[:,0,0]**2+err[:,1,1]**2,err[:,0,1]**2+err[:,1,0]**2)/2
            else:
                err=err[:,:,0].min(axis=1)**2
            tyre=np.exp(-.5*err/(1.6*scale)**2)
        delta=poses[:,:2]-seed[:2]
        motion=(delta@lat/.42)**2+(delta@ray/1.2)**2+(wrap(poses[:,2]-yaw)/.32)**2
        shape=np.sum(((poses[:,3:]-dimensions)/SCALES)**2,axis=1)
        paint=0. if lane is None else .2*np.minimum(1.,(wrap(poses[:,2]-lane)/.28)**2)
        cost=.65*extent+.25*motion+(.42 if stable else .18)*shape+paint
        if heading is not None:
            mean, sigma = heading
            cost += .5*(wrap(poses[:,2]-mean)/sigma)**2
        cost-=1.35*roof+1.15*window+.6*light+1.65*tyre
        return cost,np.column_stack((extent,roof,window,light,tyre))
    # Search in transverse/radial coordinates so sampling is independent of azimuth.
    def hypotheses(q, offsets):
        d=np.asarray(offsets,float)
        d[:,:2]=d[:,:2] @ np.stack((lat,ray))
        d[:,2]=np.deg2rad(d[:,2])
        result=q+d
        result[:,3:]=np.clip(result[:,3:],[3.5,1.55,1.30],[5.35,2.10,2.05])
        return result
    q=np.r_[seed[:2],yaw,dimensions]
    if heading is not None:
        q[2] = heading[0]
    def offsets(step):
        return (0,) if stable else (0, -step, step)
    coarse=list(product((0,-.34,.34),(0,-.85,.85,-1.7,1.7),(0,-12,12,-24,24),
                        offsets(.38), (0,), offsets(.14)))
    poses=hypotheses(q,coarse)
    c,_=score(poses)
    q=poses[c.argmin()]
    fine=list(product((0,-.14,.14),(0,-.38,.38),(0,-5,5), offsets(.16), offsets(.13), offsets(.07)))
    poses=hypotheses(q,fine)
    cost,cues=score(poses)
    k=cost.argmin()
    return poses[k],cues[k],float(c[0]-cost[k])



def correct_body(frame, di, history, z, velocity, covariance, T_we, mode):
    """Adjust the reporting observation only. Never move association state or past outputs."""
    event = frame.events.get(di)
    if not event or event['method'] == 'border':
        return z
    history[:] = [entry for entry in history if 0 < frame.time-entry[0] <= 1.][-7:]
    m = frame.meas[di]
    l, t, r, b = m.box
    if m.score < .5 or b-t < 32 or r-l < 1.35*(b-t) or event['cover'] > .7:
        return z
    R, p = T_we[:3, :3], T_we[:3, 3]
    v = (np.r_[velocity, 0.] @ R)[:2]
    speed = np.linalg.norm(v)
    if speed < max(2., 1.7*np.sqrt(max(0., np.linalg.eigvalsh(covariance)[-1]))):
        return z
    grid = frame.grid
    obs = (z-p) @ R
    if grid.R[2] @ (obs-grid.camera) < 3.:
        return z
    direction = v/speed
    yaw = np.arctan2(direction[1], direction[0])
    lane = lane_axis(grid, frame.plane_info, direction)
    clear = not event['blocked']
    sizes = [entry[1] for entry in history if entry[1] is not None]
    ready = len(sizes) >= 2
    if not clear and not ready:
        return z
    dims = np.median(sizes, axis=0) if ready else DEFAULT
    if getattr(frame, 'color', None) is None:
        frame.color = cv2.imread(str(frame.path))
        if frame.color is None:
            raise FileNotFoundError(frame.path)
    event['box'] = m.box
    heading = None
    if mode == 'continuous' and history:
        heading = heading_prior(history[-1], frame.time, yaw)
    pose, cues, gain = match(grid, frame.color, event, obs, yaw, dims, lane,
                             stable=not clear, heading=heading)
    extent, roof, window, light, tyre = cues
    support = sum([roof > .13, window > .22, light > .25, tyre > .35])
    good = extent < 2.5 and support >= 2
    if good and (clear or mode == 'continuous'):
        history.append((frame.time, pose[3:].copy() if clear else None, pose[2], yaw))
    centre = grid.surface(pose[:2])[0] + grid.up*pose[5]/2
    delta = centre - obs
    if mode in ('bearing', 'continuous'):
        ray = obs-grid.camera
        delta -= ray*((grid.R[2] @ delta)/(grid.R[2] @ ray))
    apply = bool(good and gain > .1 and (mode != 'partial' or (not clear and event['cover'] >= .1)))
    # Limit the influence of the correlated measurement, especially in depth.
    if apply:
        delta *= min(.35, .24/max(1e-6, np.linalg.norm(delta)))
    else:
        delta[:] = 0.
    event['body'] = dict(pose=pose, cues=cues, gain=gain, before=obs, after=obs+delta,
                         centre=centre, prior=dims, yaw=yaw, lane=lane, applied=apply,
                         stable=not clear, ready=ready)
    return z + R @ delta if apply else z
