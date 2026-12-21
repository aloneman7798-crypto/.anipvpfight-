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

# Joint positions are fitted to the uploaded model's measured front/side silhouette.
# The arm chains follow the diagonal arms; the leg chains sit inside the visible trouser/boot geometry.
add('Hips', None, (0,2.82,0.0))
add('Spine', 'Hips', (0,3.55,0.0))
add('Chest', 'Spine', (0,4.34,0.0))
add('UpperChest', 'Chest', (0,4.88,0.0))
add('Neck', 'UpperChest', (0,5.78,0.0))
add('Head', 'Neck', (0,6.18,0.0))
for side, label in [(-1,'Left'), (1,'Right')]:
    add(label+'Shoulder', 'UpperChest', (side*.48,4.98,0.0))
    add(label+'UpperArm', label+'Shoulder', (side*1.34,4.43,-.015))
    add(label+'LowerArm', label+'UpperArm', (side*1.96,3.66,-.025))
    add(label+'Hand', label+'LowerArm', (side*2.16,3.34,-.035))
    for fi, dx in enumerate([-.055,-.018,.018,.055], 1):
        rootp = (side*2.16 + dx*.45, 3.32 + (fi-2.5)*.006, -.025)
        finger = f'{label}Finger{fi}'
        add(finger, label+'Hand', rootp)
        mid = (rootp[0]+side*.035, rootp[1]-.025, rootp[2]+.012)
        add(finger+'Mid', finger, mid)
        tip = (mid[0]+side*.035, mid[1]-.018, mid[2]+.012)
        add(finger+'Tip', finger+'Mid', tip)
    add(label+'Thumb', label+'Hand', (side*2.08,3.43,.075))
    add(label+'ThumbTip', label+'Thumb', (side*2.01,3.37,.13))
for side, label in [(-1,'Left'), (1,'Right')]:
    add(label+'Hip', 'Hips', (side*.40,2.82,0.0))
    add(label+'Knee', label+'Hip', (side*.54,1.43,.025))
    add(label+'Ankle', label+'Knee', (side*.57,.43,.015))
    add(label+'Foot', label+'Ankle', (side*.57,.15,.17))
    add(label+'Toe', label+'Foot', (side*.57,.075,.39))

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
    # Softer multi-bone blending avoids hard seams at elbows, hips and knees.
    weights=1.0/np.maximum(d, .10)**2.35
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

# Animation clips use visible rotations on shoulders, elbows, wrists and finger joints.
# The original rest pose has the arms angled outward, so Idle gently relaxes them toward the body.
idle=[]
for bone,base,amp in [
    ('Spine',(0,0,0),(.025,.018,.012)),
    ('Chest',(0,0,0),(.018,0,.012)),
    ('Head',(0,0,0),(.015,.025,.01)),
    ('LeftShoulder',(0,0,.04),(.035,.015,.025)),
    ('RightShoulder',(0,0,-.04),(.035,-.015,-.025)),
    ('LeftUpperArm',(0,0,.22),(.035,.025,.08)),
    ('RightUpperArm',(0,0,-.22),(.035,-.025,-.08)),
    ('LeftLowerArm',(0,0,-.12),(.025,.02,.08)),
    ('RightLowerArm',(0,0,.12),(.025,-.02,-.08)),
    ('LeftHand',(.04,0,.06),(.08,.04,.05)),
    ('RightHand',(.04,0,-.06),(.08,-.04,-.05))]:
    keys=[(0,base),(.6,tuple(base[i]+amp[i] for i in range(3))),(1.2,base),
          (1.8,tuple(base[i]-amp[i] for i in range(3))),(2.4,base)]
    idle.append((bone,'rotation',keys))
for j in joints:
    if 'Finger' in j['name'] or 'Thumb' in j['name']:
        curl=.13 if 'Mid' not in j['name'] else .18
        idle.append((j['name'],'rotation',[(0,(.02,0,0)),(.6,(curl,0,0)),(1.2,(.02,0,0)),(1.8,(-.04,0,0)),(2.4,(.02,0,0))]))
add_clip('Idle',idle)

walk=[]
for bone,keys in [
 ('Spine',[(0,(0,0,0)),(.25,(.06,0,0)),(.5,(0,0,0)),(.75,(-.06,0,0)),(1,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.25,(-.04,0,0)),(.5,(0,0,0)),(.75,(.04,0,0)),(1,(0,0,0))]),
 ('LeftHip',[(0,(.52,0,0)),(.25,(0,0,0)),(.5,(-.52,0,0)),(.75,(0,0,0)),(1,(.52,0,0))]),
 ('RightHip',[(0,(-.52,0,0)),(.25,(0,0,0)),(.5,(.52,0,0)),(.75,(0,0,0)),(1,(-.52,0,0))]),
 ('LeftKnee',[(0,(.05,0,0)),(.25,(.62,0,0)),(.5,(.05,0,0)),(.75,(.08,0,0)),(1,(.05,0,0))]),
 ('RightKnee',[(0,(.05,0,0)),(.25,(.08,0,0)),(.5,(.05,0,0)),(.75,(.62,0,0)),(1,(.05,0,0))]),
 ('LeftAnkle',[(0,(-.08,0,0)),(.25,(.15,0,0)),(.5,(-.08,0,0)),(.75,(.02,0,0)),(1,(-.08,0,0))]),
 ('RightAnkle',[(0,(-.08,0,0)),(.25,(.02,0,0)),(.5,(-.08,0,0)),(.75,(.15,0,0)),(1,(-.08,0,0))]),
 ('LeftShoulder',[(0,(0,0,.04)),(.25,(0,.12,.08)),(.5,(0,0,.04)),(.75,(0,-.12,0)),(1,(0,0,.04))]),
 ('RightShoulder',[(0,(0,0,-.04)),(.25,(0,-.12,0)),(.5,(0,0,-.04)),(.75,(0,.12,-.08)),(1,(0,0,-.04))]),
 ('LeftUpperArm',[(0,(0,0,.22)),(.25,(0,.18,.62)),(.5,(0,0,.22)),(.75,(0,-.18,-.18)),(1,(0,0,.22))]),
 ('RightUpperArm',[(0,(0,0,-.22)),(.25,(0,-.18,.18)),(.5,(0,0,-.22)),(.75,(0,.18,-.62)),(1,(0,0,-.22))]),
 ('LeftLowerArm',[(0,(0,0,-.12)),(.25,(.18,0,.16)),(.5,(0,0,-.12)),(.75,(-.08,0,-.18)),(1,(0,0,-.12))]),
 ('RightLowerArm',[(0,(0,0,.12)),(.25,(-.08,0,.18)),(.5,(0,0,.12)),(.75,(.18,0,-.16)),(1,(0,0,.12))]),
 ('LeftHand',[(0,(.04,0,.06)),(.25,(.12,.08,.14)),(.5,(.04,0,.06)),(.75,(-.05,-.05,-.08)),(1,(.04,0,.06))]),
 ('RightHand',[(0,(.04,0,-.06)),(.25,(-.05,.05,.08)),(.5,(.04,0,-.06)),(.75,(.12,-.08,-.14)),(1,(.04,0,-.06))])]:
    walk.append((bone,'rotation',keys))
add_clip('Walk',walk)

punch=[]
for bone,keys in [
 ('Spine',[(0,(0,0,0)),(.12,(0,.20,0)),(.30,(.04,-.16,0)),(.48,(0,-.08,0)),(.78,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.12,(0,.10,0)),(.30,(.02,-.12,0)),(.78,(0,0,0))]),
 ('LeftShoulder',[(0,(0,0,.04)),(.15,(0,.22,.12)),(.34,(0,.32,.14)),(.78,(0,0,.04))]),
 ('LeftUpperArm',[(0,(0,0,.22)),(.15,(0,.35,.42)),(.34,(0,.55,.48)),(.52,(0,.3,.28)),(.78,(0,0,.22))]),
 ('LeftLowerArm',[(0,(0,0,-.12)),(.15,(.15,0,-.35)),(.34,(.20,0,-.48)),(.78,(0,0,-.12))]),
 ('RightShoulder',[(0,(0,0,-.04)),(.12,(0,-.32,-.12)),(.28,(0,-.48,-.10)),(.45,(0,-.32,-.06)),(.78,(0,0,-.04))]),
 ('RightUpperArm',[(0,(0,0,-.22)),(.12,(0,-.75,-.10)),(.28,(0,-1.30,-.18)),(.42,(0,-1.05,-.12)),(.78,(0,0,-.22))]),
 ('RightLowerArm',[(0,(0,0,.12)),(.12,(.35,-.10,.10)),(.28,(.10,-.18,.04)),(.42,(.22,-.12,.08)),(.78,(0,0,.12))]),
 ('RightHand',[(0,(.04,0,-.06)),(.12,(.10,0,-.12)),(.28,(0,0,-.2)),(.78,(.04,0,-.06))]),
 ('Head',[(0,(0,0,0)),(.18,(.03,.08,0)),(.78,(0,0,0))])]:
    punch.append((bone,'rotation',keys))
add_clip('Punch',punch)

kick=[]
for bone,keys in [
 ('Spine',[(0,(0,0,0)),(.18,(0,-.16,0)),(.42,(0,.20,0)),(.62,(0,.08,0)),(.95,(0,0,0))]),
 ('Chest',[(0,(0,0,0)),(.18,(0,-.08,0)),(.42,(0,.12,0)),(.95,(0,0,0))]),
 ('RightHip',[(0,(0,0,0)),(.16,(-.22,0,0)),(.42,(-1.22,0,-.08)),(.60,(-.72,0,-.04)),(.95,(0,0,0))]),
 ('RightKnee',[(0,(0,0,0)),(.16,(.18,0,0)),(.42,(.75,0,0)),(.60,(.22,0,0)),(.95,(0,0,0))]),
 ('RightAnkle',[(0,(0,0,0)),(.42,(-.2,0,0)),(.60,(.1,0,0)),(.95,(0,0,0))]),
 ('LeftHip',[(0,(0,0,0)),(.18,(.18,0,0)),(.42,(.32,0,.06)),(.62,(.16,0,0)),(.95,(0,0,0))]),
 ('LeftKnee',[(0,(0,0,0)),(.25,(.28,0,0)),(.42,(.42,0,0)),(.95,(0,0,0))]),
 ('LeftUpperArm',[(0,(0,0,.22)),(.25,(0,.25,.5)),(.48,(0,.30,.42)),(.95,(0,0,.22))]),
 ('RightUpperArm',[(0,(0,0,-.22)),(.25,(0,-.22,-.48)),(.48,(0,-.28,-.35)),(.95,(0,0,-.22))]),
 ('LeftLowerArm',[(0,(0,0,-.12)),(.30,(.24,0,-.25)),(.95,(0,0,-.12))]),
 ('RightLowerArm',[(0,(0,0,.12)),(.30,(.24,0,.25)),(.95,(0,0,.12))])]:
    kick.append((bone,'rotation',keys))
add_clip('Kick',kick)

mudra=[]
poses={
 'LeftShoulder':(0,.70,.08),'RightShoulder':(0,-.70,-.08),
 'LeftUpperArm':(0,1.00,.40),'RightUpperArm':(0,-1.00,-.40),
 'LeftLowerArm':(.15,.55,-.58),'RightLowerArm':(.15,-.55,.58),
 'LeftHand':(.12,.25,-.28),'RightHand':(.12,-.25,.28),
 'Spine':(-.08,0,0),'Chest':(-.08,0,0),'Neck':(.04,0,0)}
for bone,pose in poses.items():
    neutral={
     'LeftShoulder':(0,0,.04),'RightShoulder':(0,0,-.04),
     'LeftUpperArm':(0,0,.22),'RightUpperArm':(0,0,-.22),
     'LeftLowerArm':(0,0,-.12),'RightLowerArm':(0,0,.12),
     'LeftHand':(.04,0,.06),'RightHand':(.04,0,-.06),
     'Spine':(0,0,0),'Chest':(0,0,0),'Neck':(0,0,0)}
    base=neutral.get(bone,(0,0,0))
    mudra.append((bone,'rotation',[(0,base),(.65,pose),(1.35,pose),(6.25,pose),(7.5,base),(8.0,base)]))
for j in joints:
    if 'Finger' in j['name'] or 'Thumb' in j['name']:
        mudra.append((j['name'],'rotation',[(0,(.02,0,0)),(.65,(.62,0,0)),(6.25,(.62,0,0)),(7.5,(.02,0,0)),(8.0,(.02,0,0))]))
add_clip('Mudra',mudra)
for key in ('extensionsUsed','extensionsRequired'):
    if key in doc:
        doc[key]=[x for x in doc[key] if x!='KHR_mesh_quantization']
        if not doc[key]: doc.pop(key)
doc['asset']['generator']='Original uploaded character with corrected full-body biped skinning'
doc.setdefault('extras',{})['rigging']={'jointCount':len(joints),'meshParts':len(mesh_nodes),'weightInfluences':4,'clips':['Idle','Walk','Punch','Kick','Mudra'],'bindPose':'fitted to original mesh silhouette','revision':3}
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
