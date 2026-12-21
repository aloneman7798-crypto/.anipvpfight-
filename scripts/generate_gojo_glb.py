import json, struct, math, os
import numpy as np
from scipy.spatial.transform import Rotation

class GLBBuilder:
    def __init__(self):
        self.nodes=[]; self.meshes=[]; self.materials=[]; self.animations=[]
        self.bin=bytearray(); self.bufferViews=[]; self.accessors=[]; self.root=0
    def material(self,name,color,metallic=0,roughness=.65,emissive=None):
        d={"name":name,"pbrMetallicRoughness":{"baseColorFactor":color,"metallicFactor":metallic,"roughnessFactor":roughness}}
        if emissive: d["emissiveFactor"]=emissive
        self.materials.append(d); return len(self.materials)-1
    def node(self,name,parent=None,translation=(0,0,0),rotation=(0,0,0,1),scale=None):
        n={"name":name,"translation":list(map(float,translation)),"rotation":list(map(float,rotation))}
        if scale is not None:n["scale"]=list(map(float,scale))
        self.nodes.append(n); idx=len(self.nodes)-1
        if parent is not None:self.nodes[parent].setdefault('children',[]).append(idx)
        return idx
    def add_blob(self,data,target=None):
        while len(self.bin)%4:self.bin.append(0)
        off=len(self.bin); self.bin.extend(data)
        v={"buffer":0,"byteOffset":off,"byteLength":len(data)}
        if target:v['target']=target
        self.bufferViews.append(v); return len(self.bufferViews)-1
    def accessor(self,view,component,count,typ,minv=None,maxv=None):
        a={"bufferView":view,"componentType":component,"count":count,"type":typ}
        if minv is not None:a['min']=list(map(float,minv))
        if maxv is not None:a['max']=list(map(float,maxv))
        self.accessors.append(a); return len(self.accessors)-1
    def mesh_node(self,parent,name,geom,mat,translation=(0,0,0),rotation=(0,0,0,1)):
        p,n,ind=geom
        p=np.asarray(p,dtype=np.float32); n=np.asarray(n,dtype=np.float32); ind=np.asarray(ind,dtype=np.uint16 if len(p)<65536 else np.uint32)
        pv=self.add_blob(p.tobytes(),34962); nv=self.add_blob(n.tobytes(),34962); iv=self.add_blob(ind.tobytes(),34963)
        pa=self.accessor(pv,5126,len(p),'VEC3',p.min(axis=0),p.max(axis=0))
        na=self.accessor(nv,5126,len(n),'VEC3')
        ia=self.accessor(iv,5123 if ind.dtype==np.uint16 else 5125,len(ind),'SCALAR')
        self.meshes.append({"name":name,"primitives":[{"attributes":{"POSITION":pa,"NORMAL":na},"indices":ia,"material":mat,"mode":4}]})
        ni=self.node(name,parent,translation,rotation); self.nodes[ni]['mesh']=len(self.meshes)-1
        return ni
    def sphere(self,rx=1,ry=1,rz=1,segments=16,rings=12):
        p=[]; n=[]; idx=[]
        for j in range(rings+1):
            v=j/rings; phi=math.pi*v
            for i in range(segments+1):
                u=i/segments; th=2*math.pi*u
                nx=math.sin(phi)*math.cos(th); ny=math.cos(phi); nz=math.sin(phi)*math.sin(th)
                p.append((nx*rx,ny*ry,nz*rz))
                nn=np.array([nx/max(rx,1e-6),ny/max(ry,1e-6),nz/max(rz,1e-6)]); nn=nn/(np.linalg.norm(nn)+1e-9); n.append(nn)
        for j in range(rings):
            for i in range(segments):
                a=j*(segments+1)+i; b=a+segments+1
                idx.extend([a,b,a+1,a+1,b,b+1])
        return p,n,idx
    def cylinder(self,r0=.1,r1=.1,h=.3,segments=12):
        p=[]; n=[]; idx=[]
        for y,r in [(-h/2,r0),(h/2,r1)]:
            for i in range(segments+1):
                a=2*math.pi*i/segments; p.append((r*math.cos(a),y,r*math.sin(a)))
                nn=np.array([math.cos(a), (r0-r1)/max(h,1e-6),math.sin(a)]); nn/=np.linalg.norm(nn); n.append(nn)
        for i in range(segments):
            a=i;b=i+segments+1;idx.extend([a,b,a+1,a+1,b,b+1])
        for y,r,sign in [(-h/2,r0,-1),(h/2,r1,1)]:
            center=len(p);p.append((0,y,0));n.append((0,sign,0))
            start=len(p)
            for i in range(segments+1):
                a=2*math.pi*i/segments;p.append((r*math.cos(a),y,r*math.sin(a)));n.append((0,sign,0))
            for i in range(segments):
                if sign>0:idx.extend([center,start+i,start+i+1])
                else:idx.extend([center,start+i+1,start+i])
        return p,n,idx
    def box(self,x=.2,y=.2,z=.2):
        p=[];n=[];idx=[]
        faces=[((1,0,0),[(x/2,-y/2,-z/2),(x/2,y/2,-z/2),(x/2,y/2,z/2),(x/2,-y/2,z/2)]),
        ((-1,0,0),[(-x/2,-y/2,z/2),(-x/2,y/2,z/2),(-x/2,y/2,-z/2),(-x/2,-y/2,-z/2)]),
        ((0,1,0),[(-x/2,y/2,-z/2),(-x/2,y/2,z/2),(x/2,y/2,z/2),(x/2,y/2,-z/2)]),
        ((0,-1,0),[(-x/2,-y/2,z/2),(-x/2,-y/2,-z/2),(x/2,-y/2,-z/2),(x/2,-y/2,z/2)]),
        ((0,0,1),[(x/2,-y/2,z/2),(x/2,y/2,z/2),(-x/2,y/2,z/2),(-x/2,-y/2,z/2)]),
        ((0,0,-1),[(-x/2,-y/2,-z/2),(-x/2,y/2,-z/2),(x/2,y/2,-z/2),(x/2,-y/2,-z/2)])]
        for norm,verts in faces:
            base=len(p);p.extend(verts);n.extend([norm]*4);idx.extend([base,base+1,base+2,base,base+2,base+3])
        return p,n,idx
    def quat(self,euler):
        return Rotation.from_euler('xyz',euler).as_quat().tolist()
    def add_animation(self,name,duration,tracks):
        samplers=[];channels=[]
        for nodeidx,path,keys in tracks:
            times=np.asarray([k[0] for k in keys],dtype=np.float32)
            vals=np.asarray([k[1] for k in keys],dtype=np.float32)
            tv=self.add_blob(times.tobytes()); ta=self.accessor(tv,5126,len(times),'SCALAR',[float(times.min())],[float(times.max())])
            typ='VEC4' if path=='rotation' else 'VEC3'
            vv=self.add_blob(vals.tobytes()); va=self.accessor(vv,5126,len(vals),typ)
            samplers.append({"input":ta,"output":va,"interpolation":"LINEAR"})
            channels.append({"sampler":len(samplers)-1,"target":{"node":nodeidx,"path":path}})
        self.animations.append({"name":name,"samplers":samplers,"channels":channels})
    def export(self,path):
        doc={"asset":{"version":"2.0","generator":"Custom procedural character builder"},"scene":0,"scenes":[{"nodes":[self.root]}],"nodes":self.nodes,"meshes":self.meshes,"materials":self.materials,"buffers":[{"byteLength":len(self.bin)}],"bufferViews":self.bufferViews,"accessors":self.accessors,"animations":self.animations}
        js=json.dumps(doc,separators=(',',':')).encode('utf-8')
        while len(js)%4:js+=b' '
        while len(self.bin)%4:self.bin.append(0)
        total=12+8+len(js)+8+len(self.bin)
        with open(path,'wb') as f:
            f.write(struct.pack('<4sII',b'glTF',2,total));f.write(struct.pack('<I4s',len(js),b'JSON'));f.write(js);f.write(struct.pack('<I4s',len(self.bin),b'BIN\x00'));f.write(self.bin)

b=GLBBuilder()
skin=b.material('Porcelain skin',[.91,.73,.65,1],0,.72)
hair=b.material('Silver white hair',[.91,.95,1,1],.06,.34,[.045,.055,.09])
hairShade=b.material('Hair shadow',[.48,.57,.72,1],.05,.48)
cloth=b.material('Midnight uniform',[.018,.025,.055,1],.18,.48)
cloth2=b.material('Uniform panels',[.045,.058,.105,1],.16,.5)
seam=b.material('Cobalt seam',[.08,.35,.72,1],.35,.34,[.025,.11,.3])
blind=b.material('Matte black blindfold',[.006,.009,.018,1],.02,.28)
boot=b.material('Boot leather',[.025,.033,.055,1],.12,.62)
metal=b.material('Silver details',[.43,.57,.78,1],.72,.28)
mouthmat=b.material('Mouth detail',[.17,.055,.065,1],0,.7)

root=b.node('Gojo_Custom_Rig'); b.root=root
pelvis=b.node('Hips',root,(0,1.02,0))
b.mesh_node(pelvis,'Pelvis',b.sphere(.25,.2,.17,18,12),cloth)
spine=b.node('Spine',pelvis,(0,.11,0))
b.mesh_node(spine,'Torso',b.sphere(.33,.43,.205,20,16),cloth)
b.mesh_node(spine,'Chest_Panel',b.box(.34,.28,.035),cloth2,(0,.37,.19))
b.mesh_node(spine,'Jacket_Lapel_L',b.box(.09,.34,.045),cloth2,(-.12,.30,.22),(0,0,-.22,math.cos(.11)))
b.mesh_node(spine,'Jacket_Lapel_R',b.box(.09,.34,.045),cloth2,(.12,.30,.22))
b.mesh_node(spine,'Collar',b.cylinder(.14,.11,.12,16),cloth2,(0,.70,0))
b.mesh_node(spine,'Waist_Belt',b.cylinder(.245,.245,.07,20),seam,(0,-.02,0))
for s in [-1,1]:
    b.mesh_node(spine,f'Coat_Tail_{s}',b.box(.19,.42,.055),cloth2,(s*.17,-.30,-.04),(0,0,s*.08,0))
neck=b.node('Neck',spine,(0,.74,0))
b.mesh_node(neck,'Neck_Mesh',b.cylinder(.085,.075,.16,14),skin)
head=b.node('Head',neck,(0,.16,.01))
b.mesh_node(head,'Face',b.sphere(.205,.255,.185,24,18),skin,(0,.04,0))
b.mesh_node(head,'Nose',b.sphere(.027,.043,.028,10,8),skin,(0,-.005,.183))
b.mesh_node(head,'Mouth',b.box(.055,.009,.009),mouthmat,(0,-.105,.18))
b.mesh_node(head,'Blindfold_Front',b.box(.405,.092,.055),blind,(0,.075,.169))
b.mesh_node(head,'Blindfold_Side_L',b.box(.045,.085,.23),blind,(-.19,.075,.025))
b.mesh_node(head,'Blindfold_Side_R',b.box(.045,.085,.23),blind,(.19,.075,.025))
b.mesh_node(head,'Blindfold_Glint',b.box(.29,.006,.008),metal,(0,.112,.2))
b.mesh_node(head,'Hair_Cap',b.sphere(.222,.15,.205,20,14),hair,(0,.245,-.005))

def align_y(vec):
    v=np.array(vec,dtype=float);v/=np.linalg.norm(v)
    q=Rotation.align_vectors([v],[[0,1,0]])[0].as_quat()
    return q.tolist()
spikes=[((-0.15,.29,-.02),(-.7,.8,-.25),.095,.31),((-0.06,.34,.015),(-.25,1,.05),.09,.34),((.04,.34,0),(.18,1,.08),.09,.36),((.14,.29,-.01),(.65,.82,-.18),.10,.32),((-.20,.23,-.02),(-.9,.45,-.2),.085,.27),((.20,.22,-.02),(.9,.48,-.22),.085,.28),((-.12,.28,-.13),(-.45,.65,-.75),.09,.30),((.09,.30,-.14),(.32,.68,-.72),.09,.31),((-.04,.25,.13),(-.15,.55,1),.075,.25),((.15,.24,.08),(.7,.5,.5),.075,.23)]
for i,(pos,d,r,h) in enumerate(spikes):
    b.mesh_node(head,f'Hair_Spike_{i}',b.cylinder(r,0,h,10),hair,pos,align_y(d))
for s in [-1,1]:
    b.mesh_node(head,f'Side_Lock_{s}',b.cylinder(.065,.018,.27,12),hair,(s*.18,.12,.02),align_y((s*.35,-1,.1)))
b.mesh_node(spine,'High_Collar_Front',b.box(.27,.16,.08),cloth2,(0,.70,.16))
b.mesh_node(spine,'Cuff_Emblem',b.box(.05,.13,.012),seam,(0,.12,.214))

arm_nodes={}; finger_nodes={}
for side,label in [(-1,'Left'),(1,'Right')]:
    shoulder=b.node(label+'Shoulder',spine,(side*.34,.57,0))
    b.mesh_node(shoulder,label+'_Shoulder_Cap',b.sphere(.14,.15,.14,14,10),cloth2)
    upper=b.node(label+'UpperArm',shoulder,(0,-.07,0));arm_nodes[label+'UpperArm']=upper
    b.mesh_node(upper,label+'_UpperSleeve',b.cylinder(.115,.095,.34,14),cloth2,(0,-.18,0))
    b.mesh_node(upper,label+'_Upper_Arm',b.cylinder(.072,.065,.30,12),skin,(0,-.18,.006))
    elbow=b.node(label+'LowerArm',upper,(0,-.36,0));arm_nodes[label+'LowerArm']=elbow
    b.mesh_node(elbow,label+'_ForeSleeve',b.cylinder(.095,.075,.34,14),cloth,(0,-.17,0))
    b.mesh_node(elbow,label+'_ForearmSkin',b.cylinder(.062,.052,.30,12),skin,(0,-.17,.008))
    b.mesh_node(elbow,label+'_Cuff',b.cylinder(.099,.099,.055,14),seam,(0,-.31,0))
    wrist=b.node(label+'Hand',elbow,(0,-.35,0));arm_nodes[label+'Hand']=wrist
    b.mesh_node(wrist,label+'_Palm',b.sphere(.072,.095,.037,14,10),skin,(0,-.035,.005))
    for fi,fx in enumerate([-.048,-.016,.016,.048]):
        froot=b.node(f'{label}Finger{fi+1}',wrist,(fx,-.105,.005))
        finger_nodes[f'{label}Finger{fi+1}']=froot
        leng=[.105,.125,.112,.09][fi]
        b.mesh_node(froot,f'{label}_Finger{fi+1}_Base',b.cylinder(.018,.014,leng,9),skin,(0,-leng/2,0))
        joint=b.node(f'{label}Finger{fi+1}Mid',froot,(0,-leng,0));finger_nodes[f'{label}Finger{fi+1}Mid']=joint
        b.mesh_node(joint,f'{label}_Finger{fi+1}_Tip',b.cylinder(.014,.009,leng*.62,8),skin,(0,-leng*.31,0))
    thumb=b.node(label+'Thumb',wrist,(side*.066,-.025,0));finger_nodes[label+'Thumb']=thumb
    b.mesh_node(thumb,label+'_Thumb_Base',b.cylinder(.022,.016,.105,9),skin,(side*.035,-.045,.015),b.quat((0,0,side*.5)))
    thumb2=b.node(label+'ThumbTip',thumb,(side*.065,-.075,.015));finger_nodes[label+'ThumbTip']=thumb2
    b.mesh_node(thumb2,label+'_Thumb_Tip',b.cylinder(.016,.01,.065,8),skin,(side*.012,-.03,.01))

leg_nodes={}
for side,label in [(-1,'Left'),(1,'Right')]:
    hip=b.node(label+'Hip',pelvis,(side*.145,-.12,0));leg_nodes[label+'Hip']=hip
    b.mesh_node(hip,label+'_Thigh',b.cylinder(.135,.105,.39,16),cloth,(0,-.205,0))
    b.mesh_node(hip,label+'_Thigh_Front',b.box(.15,.26,.025),cloth2,(0,-.19,.101))
    knee=b.node(label+'Knee',hip,(0,-.405,0));leg_nodes[label+'Knee']=knee
    b.mesh_node(knee,label+'_Shin',b.cylinder(.105,.078,.38,16),cloth,(0,-.19,0))
    b.mesh_node(knee,label+'_Shin_Guard',b.box(.12,.25,.028),cloth2,(0,-.18,.076))
    ankle=b.node(label+'Ankle',knee,(0,-.38,0));leg_nodes[label+'Ankle']=ankle
    b.mesh_node(ankle,label+'_Boot',b.sphere(.112,.13,.19,16,12),boot,(0,-.06,.07))
    b.mesh_node(ankle,label+'_Boot_Sole',b.box(.22,.045,.30),metal,(0,-.16,.075))
for side,label in [(-1,'Left'),(1,'Right')]:
    b.mesh_node(spine,label+'_Shoulder_Trim',b.box(.14,.025,.16),seam,(side*.34,.49,.01))

idle=[]
for name,base,amp in [('Spine',(0,0,0),(.025,.018,.012)),('Head',(0,0,0),(.012,.025,.01)),('LeftUpperArm',(0,0,0),(.012,0,.012)),('RightUpperArm',(0,0,0),(.012,0,-.012))]:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name)
    idle.append((ni,'rotation',[(0,b.quat(base)),(.6,b.quat((amp[0],amp[1],amp[2]))),(1.2,b.quat(base)),(1.8,b.quat((-amp[0],-amp[1],-amp[2]))),(2.4,b.quat(base))]))
b.add_animation('Idle',2.4,idle)
walk=[]
for name,amount in [('LeftHip',.55),('RightHip',.55),('LeftKnee',.38),('RightKnee',.38),('LeftUpperArm',.34),('RightUpperArm',.34),('Spine',.045)]:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name)
    if name=='LeftHip': keys=[(0,(amount,0,0)),(.25,(0,0,0)),(.5,(-amount,0,0)),(.75,(0,0,0)),(1,(amount,0,0))]
    elif name=='RightHip': keys=[(0,(-amount,0,0)),(.25,(0,0,0)),(.5,(amount,0,0)),(.75,(0,0,0)),(1,(-amount,0,0))]
    elif name=='LeftKnee': keys=[(0,(.05,0,0)),(.25,(amount,0,0)),(.5,(.05,0,0)),(.75,(0,0,0)),(1,(.05,0,0))]
    elif name=='RightKnee': keys=[(0,(.05,0,0)),(.25,(0,0,0)),(.5,(.05,0,0)),(.75,(amount,0,0)),(1,(.05,0,0))]
    elif name=='LeftUpperArm': keys=[(0,(-amount,0,0)),(.5,(amount,0,0)),(1,(-amount,0,0))]
    elif name=='RightUpperArm': keys=[(0,(amount,0,0)),(.5,(-amount,0,0)),(1,(amount,0,0))]
    else: keys=[(0,(0,0,0)),(.25,(amount,0,0)),(.5,(0,0,0)),(.75,(-amount,0,0)),(1,(0,0,0))]
    walk.append((ni,'rotation',[(t,b.quat(e)) for t,e in keys]))
b.add_animation('Walk',1.0,walk)
punch=[]
for name,keys in [
 ('Spine',[(0,(0,0,0)),(.12,(.0,.22,0)),(.32,(.03,-.12,0)),(.7,(0,0,0))]),
 ('RightUpperArm',[(0,(0,0,0)),(.14,(-1.25,-.08,-.12)),(.30,(-1.42,-.08,-.12)),(.7,(0,0,0))]),
 ('RightLowerArm',[(0,(0,0,0)),(.14,(-.45,0,0)),(.30,(-.12,0,0)),(.7,(0,0,0))]),
 ('LeftUpperArm',[(0,(0,0,0)),(.18,(-.25,0,.12)),(.38,(.12,0,.05)),(.7,(0,0,0))]),
 ('Head',[(0,(0,0,0)),(.18,(.03,.08,0)),(.7,(0,0,0))])]:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name);punch.append((ni,'rotation',[(t,b.quat(e)) for t,e in keys]))
b.add_animation('Punch',.7,punch)
kick=[]
for name,keys in [
 ('Spine',[(0,(0,0,0)),(.18,(0,-.14,0)),(.43,(0,.18,0)),(.9,(0,0,0))]),
 ('RightHip',[(0,(0,0,0)),(.18,(-.28,0,0)),(.42,(-1.22,0,-.22)),(.57,(-.72,0,-.15)),(.9,(0,0,0))]),
 ('RightKnee',[(0,(0,0,0)),(.18,(.15,0,0)),(.42,(.72,0,0)),(.57,(.18,0,0)),(.9,(0,0,0))]),
 ('LeftHip',[(0,(0,0,0)),(.2,(.18,0,0)),(.45,(.28,0,.05)),(.9,(0,0,0))]),
 ('LeftUpperArm',[(0,(0,0,0)),(.25,(-.6,0,.4)),(.5,(-.45,0,.3)),(.9,(0,0,0))]),
 ('RightUpperArm',[(0,(0,0,0)),(.25,(-.45,0,-.3)),(.5,(-.25,0,-.2)),(.9,(0,0,0))])]:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name);kick.append((ni,'rotation',[(t,b.quat(e)) for t,e in keys]))
b.add_animation('Kick',.9,kick)
mudra=[]
pose_nodes=['LeftUpperArm','RightUpperArm','LeftLowerArm','RightLowerArm','LeftHand','RightHand','Spine','Neck']
for name in pose_nodes:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name)
    if name=='LeftUpperArm': pose=(-1.0,0,-.36)
    elif name=='RightUpperArm':pose=(-1.0,0,.36)
    elif name=='LeftLowerArm':pose=(-.28,0,.1)
    elif name=='RightLowerArm':pose=(-.28,0,-.1)
    elif name=='LeftHand':pose=(.12,0,-.42)
    elif name=='RightHand':pose=(.12,0,.42)
    elif name=='Spine':pose=(-.08,0,0)
    else:pose=(.04,0,0)
    mudra.append((ni,'rotation',[(0,b.quat((0,0,0))),(.65,b.quat(pose)),(1.35,b.quat(pose)),(6.25,b.quat(pose)),(7.5,b.quat((0,0,0))),(8.0,b.quat((0,0,0)))]))
for name in [n['name'] for n in b.nodes if 'Finger' in n['name'] or 'Thumb' in n['name']]:
    ni=next(i for i,n in enumerate(b.nodes) if n['name']==name)
    mudra.append((ni,'rotation',[(0,b.quat((0,0,0))),(.65,b.quat((.38,0,0))),(6.25,b.quat((.38,0,0))),(7.5,b.quat((0,0,0))),(8.0,b.quat((0,0,0)))]))
b.add_animation('Mudra',8.0,mudra)

out=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','gojo-custom.glb')) if os.path.basename(os.path.dirname(__file__))=='scripts' else '/mnt/data/gojo-custom.glb'
b.export(out)
print('created',out,'bytes',os.path.getsize(out),'nodes',len(b.nodes),'meshes',len(b.meshes),'animations',[a['name'] for a in b.animations])
