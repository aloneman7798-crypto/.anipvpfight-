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

add('Hips', None, (0,3.55,0.0))
add('Spine', 'Hips', (0,3.95,0.0))
add('Chest', 'Spine', (0,4.72,0.0))
add('UpperChest', 'Chest', (0,5.12,0.0))
add('Neck', 'UpperChest', (0,5.78,0.0))
add('Head', 'Neck', (0,6.04,0.0))
for side, label in [(-1,'Left'), (1,'Right')]:
    add(label+'Shoulder', 'UpperChest', (side*.30,5.39,0.0))
    add(label+'UpperArm', label+'Shoulder', (side*1.10,4.64,0.0))
    add(label+'LowerArm', label+'UpperArm', (side*1.88,3.86,0.0))
    add(label+'Hand', label+'LowerArm', (side*2.12,3.57,0.0))
    for fi, dx in enumerate([-.055,-.018,.018,.055], 1):
        rootp = (side*2.13+dx,3.51,.015)
        finger = f'{label}Finger{fi}'
        add(finger, label+'Hand', rootp)
        mid = (rootp[0]+side*.008, rootp[1]-.12, rootp[2]+.006)
        add(finger+'Mid', finger, mid)
        tip = (mid[0]+side*.006, mid[1]-.095, mid[2]+.003)
        add(finger+'Tip', finger+'Mid', tip)
    add(label+'Thumb', label+'Hand', (side*2.07,3.62,.075))
    add(label+'ThumbTip', label+'Thumb', (side*1.99,3.56,.12))
for side, label in [(-1,'Left'), (1,'Right')]:
    add(label+'Hip', 'Hips', (side*.34,3.34,0.0))
    add(label+'Knee', label+'Hip', (side*.43,1.77,.02))
    add(label+'Ankle', label+'Knee', (side*.45,.45,.015))
    add(label+'Foot', label+'Ankle', (side*.45,.17,.13))
    add(label+'Toe', label+'Foot', (side*.45,.10,.34))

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
    weights=1.0/np.maximum(d, .055)**3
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

idle=[]
for bone,amp in [('Spine',(.015,.018,.012)),('Chest',(.012,0,.008)),('Head',(.01,.015,0)),('LeftUpperArm',(0,0,.018)),('RightUpperArm',(0,0,-.018))]:
    idle.append((bone,'rotation',[(0,(0,0,0)),(.6,amp),(1.2,(0,0,0)),(1.8,tuple(-v for v in amp)),(2.4,(0,0,0))]))
add_clip('Idle',idle)

walk=[]
for bone, amount in [('LeftHip',.48),('RightHip',.48),('LeftKnee',.42),('RightKnee',.42),('LeftUpperArm',.22),('RightUpperArm',.22),('Spine',.035)]:
    if bone=='LeftHip': keys=[(0,(amount,0,0)),(.25,(0,0,0)),(.5,(-amount,0,0)),(.75,(0,0,0)),(1,(amount,0,0))]
    elif bone=='RightHip': keys=[(0,(-amount,0,0)),(.25,(0,0,0)),(.5,(amount,0,0)),(.75,(0,0,0)),(1,(-amount,0,0))]
    elif bone=='LeftKnee': keys=[(0,(.05,0,0)),(.25,(amount,0,0)),(.5,(.05,0,0)),(.75,(0,0,0)),(1,(.05,0,0))]
    elif bone=='RightKnee': keys=[(0,(.05,0,0)),(.25,(0,0,0)),(.5,(.05,0,0)),(.75,(amount,0,0)),(1,(.05,0,0))]
    elif bone=='LeftUpperArm': keys=[(0,(0,0,-amount)),(.5,(0,0,amount)),(1,(0,0,-amount))]
    elif bone=='RightUpperArm': keys=[(0,(0,0,amount)),(.5,(0,0,-amount)),(1,(0,0,amount))]
    else: keys=[(0,(0,0,0)),(.25,(amount,0,0)),(.5,(0,0,0)),(.75,(-amount,0,0)),(1,(0,0,0))]
    walk.append((bone,'rotation',keys))
add_clip('Walk',walk)

punch=[]
for bone,keys in [
 ('Spine',[(0,(0,0,0)),(.12,(0,.12,0)),(.32,(.02,-.08,0)),(.72,(0,0,0))]),
 ('RightShoulder',[(0,(0,0,0)),(.14,(0,.12,-.1)),(.3,(0,-.1,-.08)),(.72,(0,0,0))]),
 ('RightUpperArm',[(0,(0,0,0)),(.14,(0,-.7,.3)),(.30,(0,-1.05,.25)),(.72,(0,0,0))]),
 ('RightLowerArm',[(0,(0,0,0)),(.14,(0,-.12,.15)),(.30,(0,.1,.05)),(.72,(0,0,0))]),
 ('LeftUpperArm',[(0,(0,0,0)),(.18,(0,.12,-.12)),(.38,(0,-.06,.08)),(.72,(0,0,0))]),
 ('Head',[(0,(0,0,0)),(.18,(.03,.05,0)),(.72,(0,0,0))])]: punch.append((bone,'rotation',keys))
add_clip('Punch',punch)

kick=[]
for bone,keys in [
 ('Spine',[(0,(0,0,0)),(.18,(0,-.1,0)),(.43,(0,.13,0)),(.9,(0,0,0))]),
 ('RightHip',[(0,(0,0,0)),(.18,(-.2,0,0)),(.42,(-1.05,0,-.08)),(.57,(-.55,0,-.05)),(.9,(0,0,0))]),
 ('RightKnee',[(0,(0,0,0)),(.18,(.1,0,0)),(.42,(.65,0,0)),(.57,(.18,0,0)),(.9,(0,0,0))]),
 ('LeftHip',[(0,(0,0,0)),(.2,(.12,0,0)),(.45,(.22,0,.03)),(.9,(0,0,0))]),
 ('LeftUpperArm',[(0,(0,0,0)),(.25,(0,0,.25)),(.5,(0,0,.15)),(.9,(0,0,0))]),
 ('RightUpperArm',[(0,(0,0,0)),(.25,(0,0,-.25)),(.5,(0,0,-.15)),(.9,(0,0,0))])]: kick.append((bone,'rotation',keys))
add_clip('Kick',kick)

mudra=[]
poses={'LeftUpperArm':(0,0,.72),'RightUpperArm':(0,0,-.72),'LeftLowerArm':(0,0,-.48),'RightLowerArm':(0,0,.48),'LeftHand':(.08,0,.25),'RightHand':(.08,0,-.25),'Spine':(-.05,0,0),'Chest':(-.06,0,0),'Neck':(.03,0,0)}
for bone,pose in poses.items(): mudra.append((bone,'rotation',[(0,(0,0,0)),(.65,pose),(1.35,pose),(6.25,pose),(7.5,(0,0,0)),(8,(0,0,0))]))
for j in joints:
    if 'Finger' in j['name'] or 'Thumb' in j['name']:
        mudra.append((j['name'],'rotation',[(0,(0,0,0)),(.65,(.35,0,0)),(6.25,(.35,0,0)),(7.5,(0,0,0)),(8,(0,0,0))]))
add_clip('Mudra',mudra)

for key in ('extensionsUsed','extensionsRequired'):
    if key in doc:
        doc[key]=[x for x in doc[key] if x!='KHR_mesh_quantization']
        if not doc[key]: doc.pop(key)
doc['asset']['generator']='Original uploaded character with corrected full-body biped skinning'
doc.setdefault('extras',{})['rigging']={'jointCount':len(joints),'meshParts':len(mesh_nodes),'weightInfluences':4,'clips':['Idle','Walk','Punch','Kick','Mudra'],'bindPose':'identity scene-space skeleton'}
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
