import json, struct, os, math, sys
import numpy as np
from scipy.spatial.transform import Rotation

SOURCE = sys.argv[1] if len(sys.argv) > 1 else 'gojo-rigged.glb'
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else 'gojo-rigged.fixed.glb'

raw = open(SOURCE, 'rb').read()
magic, version, total = struct.unpack_from('<4sII', raw, 0)
assert magic == b'glTF' and version == 2 and total == len(raw)
pos = 12
doc = None
binary = None
while pos < len(raw):
    n, kind = struct.unpack_from('<I4s', raw, pos); pos += 8
    chunk = raw[pos:pos+n]; pos += n
    if kind == b'JSON': doc = json.loads(chunk.decode('utf-8'))
    elif kind == b'BIN\x00': binary = bytearray(chunk)
assert doc is not None and binary is not None

# Strip the previous experimental rig and leave the four original model meshes/textures intact.
source_node_count = 17
nodes = doc['nodes'][:source_node_count]
nodes[2]['children'] = [3]
for node in nodes:
    node.pop('skin', None)
for mesh in doc['meshes']:
    for primitive in mesh.get('primitives', []):
        primitive['attributes'].pop('JOINTS_0', None)
        primitive['attributes'].pop('WEIGHTS_0', None)
doc['nodes'] = nodes
doc.pop('skins', None)
doc.pop('animations', None)
doc['scenes'][0]['nodes'] = [0]

views = doc['bufferViews']
accessors = doc['accessors']

def accessor_values(ai):
    a = accessors[ai]
    view = views[a['bufferView']]
    sizes = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
    comps = sizes[a['type']]
    types = {5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
    dtype = types[a['componentType']]
    offset = view.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = view.get('byteStride', np.dtype(dtype).itemsize*comps)
    if stride == np.dtype(dtype).itemsize*comps:
        out = np.frombuffer(binary, dtype=dtype, count=a['count']*comps, offset=offset).reshape(a['count'], comps).copy()
    else:
        out = np.empty((a['count'], comps), dtype=dtype)
        for k in range(a['count']):
            out[k] = np.frombuffer(binary, dtype=dtype, count=comps, offset=offset+k*stride)
    if a.get('normalized'):
        if np.issubdtype(dtype, np.signedinteger):
            out = np.maximum(out.astype(np.float32)/float(np.iinfo(dtype).max), -1.0)
        else:
            out = out.astype(np.float32)/float(np.iinfo(dtype).max)
    return out

# Restore normals and UVs to standard FLOAT accessors: no quantization extension is needed.
def append_view(data, target=None):
    while len(binary) % 4: binary.append(0)
    offset = len(binary); binary.extend(data)
    v = {'buffer':0, 'byteOffset':offset, 'byteLength':len(data)}
    if target is not None: v['target'] = target
    views.append(v)
    return len(views)-1

def append_accessor(view_index, component_type, count, typ, minv=None, maxv=None):
    a = {'bufferView':view_index, 'componentType':component_type, 'count':int(count), 'type':typ}
    if minv is not None: a['min'] = np.asarray(minv, dtype=float).tolist()
    if maxv is not None: a['max'] = np.asarray(maxv, dtype=float).tolist()
    accessors.append(a)
    return len(accessors)-1

for mesh in doc['meshes']:
    for primitive in mesh['primitives']:
        attrs = primitive['attributes']
        for key in ('NORMAL', 'TEXCOORD_0'):
            ai = attrs[key]
            values = accessor_values(ai).astype('<f4')
            if key == 'NORMAL':
                values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
            view = append_view(values.tobytes(), 34962)
            old = accessors[ai]
            old.clear(); old.update({'bufferView':view, 'componentType':5126, 'count':len(values), 'type':'VEC3' if key=='NORMAL' else 'VEC2'})

def node_matrix(node):
    if 'matrix' in node:
        return np.asarray(node['matrix'], dtype=np.float64).reshape((4,4), order='F')
    t = np.asarray(node.get('translation', [0,0,0]), dtype=float)
    q = np.asarray(node.get('rotation', [0,0,0,1]), dtype=float)
    s = np.asarray(node.get('scale', [1,1,1]), dtype=float)
    m = np.eye(4); m[:3,:3] = Rotation.from_quat(q).as_matrix() @ np.diag(s); m[:3,3] = t
    return m

global_mats = {}
def visit(i, parent):
    global_mats[i] = parent @ node_matrix(nodes[i])
    for child in nodes[i].get('children', []): visit(child, global_mats[i])
for root in doc['scenes'][0]['nodes']: visit(root, np.eye(4))
mesh_nodes = [i for i,n in enumerate(nodes) if 'mesh' in n]
assert len(mesh_nodes) == 4, f'Expected 4 original mesh nodes, got {len(mesh_nodes)}'
mesh_world = global_mats[mesh_nodes[0]]
for ni in mesh_nodes[1:]:
    assert np.allclose(global_mats[ni], mesh_world, atol=1e-5), 'Source meshes use different bind transforms; separate skins are required.'

# Full human biped skeleton positioned in the actual character scene coordinates.
joints = []
def add(name, parent, point):
    joints.append({'name':name, 'parent':parent, 'p':np.asarray(point, dtype=np.float64)})

# Fit the skeleton in the original mesh coordinate system.
# The source model's head is near max(Y) and its feet are near min(Y);
# using metre-scale positive Y landmarks here caused the old rig to miss the mesh entirely.
world_cloud=[]
for ni in mesh_nodes:
    mesh_index=nodes[ni]['mesh']
    primitive=doc['meshes'][mesh_index]['primitives'][0]
    local=accessor_values(primitive['attributes']['POSITION']).astype(np.float64)
    world=(mesh_world @ np.c_[local, np.ones(len(local))].T).T[:,:3]
    world_cloud.append(world)
all_points=np.concatenate(world_cloud,axis=0)
bounds_min=all_points.min(axis=0); bounds_max=all_points.max(axis=0)
height=float(bounds_max[1]-bounds_min[1])
half_width=float((bounds_max[0]-bounds_min[0])*.5)
z_mid=float((bounds_min[2]+bounds_max[2])*.5)
assert height>0.1 and half_width>0.05, (bounds_min,bounds_max)
top=float(bounds_max[1]); bottom=float(bounds_min[1])
def y_at(frac):
    return top-height*frac
def x_at(frac):
    return half_width*frac

joints=[]
def add(name,parent,point):
    joints.append({'name':name,'parent':parent,'p':np.asarray(point,dtype=np.float64)})

# Landmarks are expressed as proportions of the actual uploaded mesh.
# This keeps every joint inside the model regardless of the source asset's unit scale.
add('Hips',None,(0,y_at(.67),z_mid))
add('Spine','Hips',(0,y_at(.56),z_mid))
add('Chest','Spine',(0,y_at(.45),z_mid))
add('UpperChest','Chest',(0,y_at(.36),z_mid))
add('Neck','UpperChest',(0,y_at(.22),z_mid))
add('Head','Neck',(0,y_at(.12),z_mid))
for side,label in [(-1,'Left'),(1,'Right')]:
    shoulder=(side*x_at(.32),y_at(.37),z_mid)
    upper=(side*x_at(.55),y_at(.45),z_mid)
    elbow=(side*x_at(.80),y_at(.55),z_mid)
    wrist=(side*x_at(.90),y_at(.62),z_mid)
    add(label+'Shoulder','UpperChest',shoulder)
    add(label+'UpperArm',label+'Shoulder',upper)
    add(label+'LowerArm',label+'UpperArm',elbow)
    add(label+'Hand',label+'LowerArm',wrist)
    # Four articulated fingers and thumb on each hand.
    for fi,spread in enumerate([-.032,-.010,.010,.032],1):
        root=(wrist[0]+side*spread*.35,wrist[1]-.012,z_mid+.006)
        finger=f'{label}Finger{fi}'
        add(finger,label+'Hand',root)
        mid=(root[0]+side*.014,root[1]-.012,z_mid+.009)
        add(finger+'Mid',finger,mid)
        tip=(mid[0]+side*.012,mid[1]-.010,z_mid+.010)
        add(finger+'Tip',finger+'Mid',tip)
    add(label+'Thumb',label+'Hand',(wrist[0]-side*.012,wrist[1]-.005,z_mid+.018))
    add(label+'ThumbTip',label+'Thumb',(wrist[0]-side*.030,wrist[1]-.012,z_mid+.022))
for side,label in [(-1,'Left'),(1,'Right')]:
    hip=(side*x_at(.18),y_at(.68),z_mid)
    knee=(side*x_at(.20),y_at(.82),z_mid)
    ankle=(side*x_at(.20),y_at(.95),z_mid)
    foot=(side*x_at(.20),bottom+height*.018,z_mid+.018)
    toe=(side*x_at(.20),bottom+height*.004,z_mid+.042)
    add(label+'Hip','Hips',hip)
    add(label+'Knee',label+'Hip',knee)
    add(label+'Ankle',label+'Knee',ankle)
    add(label+'Foot',label+'Ankle',foot)
    add(label+'Toe',label+'Foot',toe)

name_to_index = {j['name']:i for i,j in enumerate(joints)}
assert len(joints) == 52

# Keep the skeleton as a separate scene root in the final Y-up coordinate system.
armature_idx = len(nodes)
nodes.append({'name':'HOLLOW_ARMATURE','children':[]})
doc['scenes'][0]['nodes'].append(armature_idx)
node_index = {}
for j in joints:
    parent_idx = armature_idx if j['parent'] is None else node_index[j['parent']]
    parent_point = np.zeros(3) if j['parent'] is None else next(x['p'] for x in joints if x['name']==j['parent'])
    local = j['p'] - parent_point
    ni = len(nodes)
    nodes.append({'name':j['name'], 'translation':local.astype(float).tolist()})
    nodes[parent_idx].setdefault('children', []).append(ni)
    node_index[j['name']] = ni

segments=[]
for j in joints:
    if j['parent'] is not None:
        parent_p = next(x['p'] for x in joints if x['name']==j['parent'])
        segments.append((name_to_index[j['name']], parent_p, j['p']))
seg_a=np.asarray([s[1] for s in segments]); seg_b=np.asarray([s[2] for s in segments])
seg_d=seg_b-seg_a; seg_len2=np.maximum((seg_d*seg_d).sum(1),1e-10)
seg_ids=np.asarray([s[0] for s in segments], dtype=np.uint16)

def four_weights(points):
    diff=points[:,None,:]-seg_a[None,:,:]
    t=np.clip(np.sum(diff*seg_d[None,:,:], axis=2)/seg_len2[None,:], 0, 1)
    closest=seg_a[None,:,:]+t[:,:,None]*seg_d[None,:,:]
    dist=np.sqrt(np.sum((points[:,None,:]-closest)**2, axis=2))
    nearest=np.argpartition(dist, 4, axis=1)[:,:4]
    d=np.take_along_axis(dist, nearest, axis=1)
    # Tight, local blending limits cross-talk between nearby limbs while retaining
    # smooth transitions at shoulders, elbows, hips and knees.
    weights=1.0/np.maximum(d, .018)**2.7
    weights/=weights.sum(axis=1, keepdims=True)
    return seg_ids[nearest], weights.astype('<f4')

for ni in mesh_nodes:
    mesh_index=nodes[ni]['mesh']
    primitive=doc['meshes'][mesh_index]['primitives'][0]
    local_positions=accessor_values(primitive['attributes']['POSITION']).astype(np.float64)
    world_positions=(mesh_world @ np.c_[local_positions, np.ones(len(local_positions))].T).T[:,:3]
    joint_ids, weights=four_weights(world_positions)
    jv=append_view(joint_ids.astype('<u2').tobytes(), 34962)
    wv=append_view(weights.tobytes(), 34962)
    primitive['attributes']['JOINTS_0']=append_accessor(jv,5123,len(joint_ids),'VEC4')
    primitive['attributes']['WEIGHTS_0']=append_accessor(wv,5126,len(weights),'VEC4')
    nodes[ni]['skin']=0

ibms=[]
for j in joints:
    jm=np.eye(4); jm[:3,3]=j['p']
    ibm=np.linalg.inv(jm) @ mesh_world
    ibms.append(ibm.T.reshape(-1))
ibms=np.asarray(ibms,dtype='<f4')
iv=append_view(ibms.tobytes())
ia=append_accessor(iv,5126,len(ibms),'MAT4')
doc['skins']=[{'name':'CompleteCharacterSkin','inverseBindMatrices':ia,'skeleton':node_index['Hips'],'joints':[node_index[j['name']] for j in joints]}]

def quat(e): return Rotation.from_euler('xyz', e).as_quat().astype('<f4')
def add_clip(name, tracks):
    samplers=[]; channels=[]
    for bone, path, keys in tracks:
        times=np.asarray([k[0] for k in keys], dtype='<f4')
        values=np.asarray([quat(k[1]) for k in keys], dtype='<f4') if path=='rotation' else np.asarray([k[1] for k in keys], dtype='<f4')
        tv=append_view(times.tobytes()); ta=append_accessor(tv,5126,len(times),'SCALAR',[float(times.min())],[float(times.max())])
        vv=append_view(values.tobytes()); va=append_accessor(vv,5126,len(values),'VEC4' if path=='rotation' else 'VEC3')
        samplers.append({'input':ta,'output':va,'interpolation':'LINEAR'})
        channels.append({'sampler':len(samplers)-1,'target':{'node':node_index[bone],'path':path}})
    doc['animations'].append({'name':name,'samplers':samplers,'channels':channels})
doc['animations']=[]

# High-density keyframe clips. The tracks deliberately cover the whole body,
# including shoulder, elbow, wrist, fingers, hips, knees, ankles and toes.
def add_rotation_tracks(target, entries):
    for bone,keys in entries:
        target.append((bone,'rotation',keys))
def finger_tracks(target, curl_keys, spread=0.0):
    for j in joints:
        n=j['name']
        if 'Finger' in n or 'Thumb' in n:
            scale=1.0 if 'Mid' in n or 'Tip' in n else .72
            target.append((n,'rotation',[(t,(v*scale,spread*(1 if 'Left' in n else -1),0)) for t,v in curl_keys]))

idle=[]
add_rotation_tracks(idle,[
 ('Hips',[(0,(0,0,0)),(.5,(.012,.015,0)),(1,(0,0,0)),(1.5,(-.012,-.015,0)),(2,(0,0,0)),(2.5,(.012,.01,0)),(3,(0,0,0)),(3.5,(-.01,-.01,0)),(4,(0,0,0))]),
 ('Spine',[(0,(0,0,0)),(.5,(-.018,0,.008)),(1,(0,0,0)),(1.5,(.018,0,-.008)),(2,(0,0,0)),(2.5,(-.014,0,.006)),(3,(0,0,0)),(3.5,(.014,0,-.006)),(4,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.5,(-.028,0,0)),(1,(0,0,0)),(1.5,(.028,0,0)),(2,(0,0,0)),(2.5,(-.022,0,0)),(3,(0,0,0)),(3.5,(.022,0,0)),(4,(0,0,0))]),
 ('Head',[(0,(0,0,0)),(1,(.012,.025,0)),(2,(0,0,0)),(3,(.012,-.025,0)),(4,(0,0,0))]),
 ('LeftShoulder',[(0,(0,0,.025)),(1,(.018,.012,.045)),(2,(0,0,.025)),(3,(-.018,-.012,.008)),(4,(0,0,.025))]),
 ('RightShoulder',[(0,(0,0,-.025)),(1,(.018,-.012,-.045)),(2,(0,0,-.025)),(3,(-.018,.012,-.008)),(4,(0,0,-.025))]),
 ('LeftUpperArm',[(0,(0,0,.12)),(1,(.025,.02,.16)),(2,(0,0,.12)),(3,(-.02,-.02,.09)),(4,(0,0,.12))]),
 ('RightUpperArm',[(0,(0,0,-.12)),(1,(.025,-.02,-.16)),(2,(0,0,-.12)),(3,(-.02,.02,-.09)),(4,(0,0,-.12))]),
 ('LeftLowerArm',[(0,(0,0,-.04)),(1,(.025,.015,-.08)),(2,(0,0,-.04)),(3,(-.02,-.015,-.02)),(4,(0,0,-.04))]),
 ('RightLowerArm',[(0,(0,0,.04)),(1,(.025,-.015,.08)),(2,(0,0,.04)),(3,(-.02,.015,.02)),(4,(0,0,.04))]),
 ('LeftHand',[(0,(0,0,0)),(1,(.035,.02,.025)),(2,(0,0,0)),(3,(-.025,-.02,-.02)),(4,(0,0,0))]),
 ('RightHand',[(0,(0,0,0)),(1,(.035,-.02,-.025)),(2,(0,0,0)),(3,(-.025,.02,.02)),(4,(0,0,0))])
])
finger_tracks(idle,[(0,.035),(1,.11),(2,.035),(3,.08),(4,.035)],.025)
add_clip('Idle',idle)

walk=[]
walk_times=[0,.15,.30,.45,.60,.75,.90,1.05,1.20]
def cycle_keys(values):
    return [(t,values[min(i,len(values)-1)]) for i,t in enumerate(walk_times)]
add_rotation_tracks(walk,[
 ('Hips',cycle_keys([(0,0,0),(.03,.015,0),(.01,0,0),(-.03,-.015,0),(0,0,0),(.03,.015,0),(.01,0,0),(-.03,-.015,0),(0,0,0)])),
 ('Spine',cycle_keys([(0,0,0),(.035,0,.015),(0,0,0),(-.035,0,-.015),(0,0,0),(.035,0,.015),(0,0,0),(-.035,0,-.015),(0,0,0)])),
 ('Chest',cycle_keys([(0,0,0),(-.025,0,0),(0,0,0),(.025,0,0),(0,0,0),(-.025,0,0),(0,0,0),(.025,0,0),(0,0,0)])),
 ('LeftHip',cycle_keys([(.42,0,0),(.18,0,0),(-.32,0,0),(-.08,0,0),(.42,0,0),(.18,0,0),(-.32,0,0),(-.08,0,0),(.42,0,0)])),
 ('RightHip',cycle_keys([(-.32,0,0),(-.08,0,0),(.42,0,0),(.18,0,0),(-.32,0,0),(-.08,0,0),(.42,0,0),(.18,0,0),(-.32,0,0)])),
 ('LeftKnee',cycle_keys([(.04,0,0),(.28,0,0),(.72,0,0),(.18,0,0),(.04,0,0),(.28,0,0),(.72,0,0),(.18,0,0),(.04,0,0)])),
 ('RightKnee',cycle_keys([(.72,0,0),(.18,0,0),(.04,0,0),(.28,0,0),(.72,0,0),(.18,0,0),(.04,0,0),(.28,0,0),(.72,0,0)])),
 ('LeftAnkle',cycle_keys([(-.12,0,0),(.02,0,0),(.18,0,0),(.04,0,0),(-.12,0,0),(.02,0,0),(.18,0,0),(.04,0,0),(-.12,0,0)])),
 ('RightAnkle',cycle_keys([(.18,0,0),(.04,0,0),(-.12,0,0),(.02,0,0),(.18,0,0),(.04,0,0),(-.12,0,0),(.02,0,0),(.18,0,0)])),
 ('LeftFoot',cycle_keys([(.02,0,0),(-.06,0,0),(-.12,0,0),(.01,0,0),(.02,0,0),(-.06,0,0),(-.12,0,0),(.01,0,0),(.02,0,0)])),
 ('RightFoot',cycle_keys([(-.12,0,0),(.01,0,0),(.02,0,0),(-.06,0,0),(-.12,0,0),(.01,0,0),(.02,0,0),(-.06,0,0),(-.12,0,0)])),
 ('LeftShoulder',cycle_keys([(0,0,.025),(0,.08,.08),(0,0,.025),(0,-.08,-.025),(0,0,.025),(0,.08,.08),(0,0,.025),(0,-.08,-.025),(0,0,.025)])),
 ('RightShoulder',cycle_keys([(0,0,-.025),(0,-.08,-.025),(0,0,-.025),(0,.08,-.08),(0,0,-.025),(0,-.08,-.025),(0,0,-.025),(0,.08,-.08),(0,0,-.025)])),
 ('LeftUpperArm',cycle_keys([(0,0,.12),(0,.18,.42),(0,0,.12),(0,-.18,-.12),(0,0,.12),(0,.18,.42),(0,0,.12),(0,-.18,-.12),(0,0,.12)])),
 ('RightUpperArm',cycle_keys([(0,0,-.12),(0,-.18,-.12),(0,0,-.12),(0,.18,-.42),(0,0,-.12),(0,-.18,-.12),(0,0,-.12),(0,.18,-.42),(0,0,-.12)])),
 ('LeftLowerArm',cycle_keys([(0,0,-.04),(.12,0,-.16),(0,0,-.04),(-.08,0,.05),(0,0,-.04),(.12,0,-.16),(0,0,-.04),(-.08,0,.05),(0,0,-.04)])),
 ('RightLowerArm',cycle_keys([(0,0,.04),(-.08,0,.05),(0,0,.04),(.12,0,.16),(0,0,.04),(-.08,0,.05),(0,0,.04),(.12,0,.16),(0,0,.04)])),
 ('LeftHand',cycle_keys([(0,0,0),(.02,.03,.04),(0,0,0),(-.02,-.03,-.04),(0,0,0),(.02,.03,.04),(0,0,0),(-.02,-.03,-.04),(0,0,0)])),
 ('RightHand',cycle_keys([(0,0,0),(-.02,.03,-.04),(0,0,0),(.02,-.03,.04),(0,0,0),(-.02,.03,-.04),(0,0,0),(.02,-.03,.04),(0,0,0)]))
])
finger_tracks(walk,[(0,.06),(.15,.12),(.30,.07),(.45,.13),(.60,.06),(.75,.12),(.90,.07),(1.05,.13),(1.20,.06)],.015)
add_clip('Walk',walk)

punch=[]
add_rotation_tracks(punch,[
 ('Hips',[(0,(0,0,0)),(.15,(0,.16,0)),(.32,(0,-.20,0)),(.48,(0,-.12,0)),(.70,(0,.04,0)),(.96,(0,0,0))]),
 ('Spine',[(0,(0,0,0)),(.15,(.02,.12,0)),(.32,(.02,-.18,0)),(.48,(0,-.10,0)),(.70,(0,.03,0)),(.96,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.15,(.01,.10,0)),(.32,(.02,-.12,0)),(.48,(0,-.08,0)),(.70,(0,.02,0)),(.96,(0,0,0))]),
 ('Head',[(0,(0,0,0)),(.15,(.02,.06,0)),(.32,(-.025,-.08,0)),(.55,(.015,0,0)),(.96,(0,0,0))]),
 ('LeftShoulder',[(0,(0,0,.025)),(.15,(0,.2,.18)),(.32,(0,.35,.25)),(.55,(0,.12,.08)),(.96,(0,0,.025))]),
 ('LeftUpperArm',[(0,(0,0,.12)),(.15,(0,.40,.50)),(.32,(0,.58,.60)),(.55,(0,.24,.28)),(.96,(0,0,.12))]),
 ('LeftLowerArm',[(0,(0,0,-.04)),(.15,(.25,0,-.25)),(.32,(.32,0,-.35)),(.55,(.12,0,-.12)),(.96,(0,0,-.04))]),
 ('RightShoulder',[(0,(0,0,-.025)),(.12,(0,-.28,-.16)),(.30,(0,-.46,-.06)),(.40,(0,-.24,-.02)),(.70,(0,-.06,-.01)),(.96,(0,0,-.025))]),
 ('RightUpperArm',[(0,(0,0,-.12)),(.12,(0,-.75,-.18)),(.30,(0,-1.28,.05)),(.40,(0,-.92,.12)),(.70,(0,-.22,-.02)),(.96,(0,0,-.12))]),
 ('RightLowerArm',[(0,(0,0,.04)),(.12,(.42,-.08,.12)),(.30,(.12,-.12,.02)),(.40,(.20,-.05,0)),(.70,(.05,0,0)),(.96,(0,0,.04))]),
 ('RightHand',[(0,(0,0,0)),(.12,(.10,0,-.10)),(.30,(0,0,-.18)),(.40,(.03,0,-.08)),(.96,(0,0,0))])
])
finger_tracks(punch,[(0,.08),(.12,.28),(.30,.55),(.40,.48),(.70,.20),(.96,.08)],.02)
add_clip('Punch',punch)

kick=[]
add_rotation_tracks(kick,[
 ('Hips',[(0,(0,0,0)),(.18,(.05,-.14,0)),(.38,(0,.20,0)),(.58,(0,.10,0)),(.82,(0,-.04,0)),(1.12,(0,0,0))]),
 ('Spine',[(0,(0,0,0)),(.18,(.08,-.14,0)),(.38,(.02,.22,0)),(.58,(0,.12,0)),(.82,(0,-.03,0)),(1.12,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.18,(.04,-.10,0)),(.38,(0,.14,0)),(.58,(0,.08,0)),(1.12,(0,0,0))]),
 ('LeftHip',[(0,(0,0,0)),(.18,(.18,0,.06)),(.38,(.25,0,.10)),(.58,(.08,0,.04)),(1.12,(0,0,0))]),
 ('LeftKnee',[(0,(0,0,0)),(.38,(.28,0,0)),(.58,(.16,0,0)),(1.12,(0,0,0))]),
 ('RightHip',[(0,(0,0,0)),(.18,(-.38,0,-.08)),(.38,(-1.35,0,-.12)),(.58,(-.92,0,-.08)),(.82,(-.20,0,0)),(1.12,(0,0,0))]),
 ('RightKnee',[(0,(0,0,0)),(.18,(.68,0,0)),(.38,(.18,0,0)),(.58,(.34,0,0)),(.82,(.12,0,0)),(1.12,(0,0,0))]),
 ('RightAnkle',[(0,(0,0,0)),(.38,(-.18,0,0)),(.58,(.14,0,0)),(1.12,(0,0,0))]),
 ('LeftShoulder',[(0,(0,0,.025)),(.18,(0,.28,.2)),(.38,(0,.42,.32)),(.58,(0,.18,.12)),(1.12,(0,0,.025))]),
 ('LeftUpperArm',[(0,(0,0,.12)),(.18,(0,.50,.55)),(.38,(0,.68,.68)),(.58,(0,.28,.30)),(1.12,(0,0,.12))]),
 ('RightShoulder',[(0,(0,0,-.025)),(.18,(0,-.25,-.12)),(.38,(0,-.42,-.25)),(.58,(0,-.18,-.10)),(1.12,(0,0,-.025))]),
 ('RightUpperArm',[(0,(0,0,-.12)),(.18,(0,-.52,-.38)),(.38,(0,-.72,-.50)),(.58,(0,-.26,-.22)),(1.12,(0,0,-.12))]),
 ('LeftLowerArm',[(0,(0,0,-.04)),(.38,(.30,0,-.20)),(.58,(.12,0,-.06)),(1.12,(0,0,-.04))]),
 ('RightLowerArm',[(0,(0,0,.04)),(.38,(.30,0,.20)),(.58,(.12,0,.06)),(1.12,(0,0,.04))])
])
finger_tracks(kick,[(0,.08),(.18,.22),(.38,.48),(.58,.30),(1.12,.08)],.02)
add_clip('Kick',kick)

mudra=[]
add_rotation_tracks(mudra,[
 ('Hips',[(0,(0,0,0)),(.8,(.02,0,0)),(1.7,(0,0,0)),(7.3,(0,0,0)),(8.1,(.01,0,0)),(9.2,(0,0,0))]),
 ('Spine',[(0,(0,0,0)),(.8,(-.04,0,0)),(1.7,(-.08,0,0)),(7.3,(-.08,0,0)),(8.1,(.03,0,0)),(9.2,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.8,(-.05,0,0)),(1.7,(-.10,0,0)),(7.3,(-.10,0,0)),(8.1,(.04,0,0)),(9.2,(0,0,0))]),
 ('Neck',[(0,(0,0,0)),(.8,(.02,0,0)),(1.7,(.05,0,0)),(7.3,(.05,0,0)),(8.1,(0,0,0)),(9.2,(0,0,0))]),
 ('LeftShoulder',[(0,(0,0,.025)),(.75,(0,.30,.18)),(1.7,(0,.48,.28)),(7.3,(0,.48,.28)),(8.1,(0,.14,.08)),(9.2,(0,0,.025))]),
 ('LeftUpperArm',[(0,(0,0,.12)),(.75,(0,.74,.48)),(1.7,(0,1.12,.55)),(7.3,(0,1.12,.55)),(8.1,(0,.32,.18)),(9.2,(0,0,.12))]),
 ('LeftLowerArm',[(0,(0,0,-.04)),(.75,(.18,.44,-.42)),(1.7,(.22,.62,-.58)),(7.3,(.22,.62,-.58)),(8.1,(.08,.18,-.12)),(9.2,(0,0,-.04))]),
 ('LeftHand',[(0,(0,0,0)),(.75,(.08,.20,-.12)),(1.7,(.12,.28,-.20)),(7.3,(.12,.28,-.20)),(8.1,(.04,.08,-.04)),(9.2,(0,0,0))]),
 ('RightShoulder',[(0,(0,0,-.025)),(.75,(0,-.30,-.18)),(1.7,(0,-.48,-.28)),(7.3,(0,-.48,-.28)),(8.1,(0,-.14,-.08)),(9.2,(0,0,-.025))]),
 ('RightUpperArm',[(0,(0,0,-.12)),(.75,(0,-.74,-.48)),(1.7,(0,-1.12,-.55)),(7.3,(0,-1.12,-.55)),(8.1,(0,-.32,-.18)),(9.2,(0,0,-.12))]),
 ('RightLowerArm',[(0,(0,0,.04)),(.75,(.18,-.44,.42)),(1.7,(.22,-.62,.58)),(7.3,(.22,-.62,.58)),(8.1,(.08,-.18,.12)),(9.2,(0,0,.04))]),
 ('RightHand',[(0,(0,0,0)),(.75,(.08,-.20,.12)),(1.7,(.12,-.28,.20)),(7.3,(.12,-.28,.20)),(8.1,(.04,-.08,.04)),(9.2,(0,0,0))])
])
finger_tracks(mudra,[(0,.02),(.75,.22),(1.7,.62),(7.3,.62),(8.1,.24),(9.2,.02)],.08)
add_clip('Mudra',mudra)
for key in ('extensionsUsed','extensionsRequired'):
    if key in doc:
        doc[key]=[x for x in doc[key] if x!='KHR_mesh_quantization']
        if not doc[key]: doc.pop(key)
doc['asset']['generator']='Original uploaded character with corrected full-body biped skinning'
doc.setdefault('extras',{})['rigging']={'jointCount':len(joints),'meshParts':len(mesh_nodes),'weightInfluences':4,'clips':['Idle','Walk','Punch','Kick','Mudra'],'bindPose':'fitted to original mesh silhouette','revision':4}
doc['buffers'][0]['byteLength']=len(binary)
js=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode('utf-8')
while len(js)%4: js+=b' '
while len(binary)%4: binary.append(0)
out_len=12+8+len(js)+8+len(binary)
with open(OUTPUT,'wb') as f:
    f.write(struct.pack('<4sII',b'glTF',2,out_len))
    f.write(struct.pack('<I4s',len(js),b'JSON')); f.write(js)
    f.write(struct.pack('<I4s',len(binary),b'BIN\x00')); f.write(binary)
print('WROTE',OUTPUT,'bytes',os.path.getsize(OUTPUT),'nodes',len(doc['nodes']),'joints',len(joints),'meshes',len(mesh_nodes),'animations',[a['name'] for a in doc['animations']])
