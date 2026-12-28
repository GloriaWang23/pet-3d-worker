"""把骨骼结果换到最终成品上：形状和贴图用 end-编号，骨头和权重取自骨骼结果里最近的点。python skin.py 骨骼.glb 成品.glb 输出.glb"""
import json,struct,sys,numpy as np
from scipy.spatial import cKDTree
CT={5126:'f4',5125:'u4',5123:'u2',5121:'u1',5120:'i1'};NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def rd(f):
    b=open(f,'rb').read();n=struct.unpack('<I',b[12:16])[0];return json.loads(b[20:20+n]),b[28+n:]
def ac(g,b,i):
    a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t=np.dtype(CT[a['componentType']]);k=NC[a['type']];st=v.get('byteStride',t.itemsize*k)
    return np.lib.stride_tricks.as_strided(np.frombuffer(b,t,offset=o,count=(st*(a['count']-1))//t.itemsize+k),(a['count'],k),(st,t.itemsize))
def go(rf,ef,of):
    r,rb=rd(rf);e,eb=rd(ef);A=r['meshes'][0]['primitives'][0]['attributes'];nd=e['nodes'][0];s=np.array(nd['scale']);t=np.array(nd['translation'])
    P=ac(e,eb,e['meshes'][0]['primitives'][0]['attributes']['POSITION'])/65535.*s+t;R=ac(r,rb,A['POSITION']);J=ac(r,rb,A['JOINTS_0']);W=ac(r,rb,A['WEIGHTS_0'])
    d,i=cKDTree(R).query(P);J=J[i].astype('u1');W=np.round(W[i]/W[i].sum(1,keepdims=True)*255).astype(int);W[np.arange(len(W)),W.argmax(1)]+=255-W.sum(1);W=W.astype('u1')
    I=ac(r,rb,r['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);D=np.eye(4);D[:3,:3]=np.diag(s);D[:3,3]=t;I=(I@D).transpose(0,2,1).astype('f4').reshape(-1,16)
    eb=eb[:e['buffers'][0]['byteLength']];
    def add(a,ct,ty,**k):
        nonlocal eb
        eb+=b'\0'*(-len(eb)%4);x=a.tobytes();e['bufferViews'].append(dict(buffer=0,byteOffset=len(eb),byteLength=len(x)));eb+=x;e['accessors'].append(dict(bufferView=len(e['bufferViews'])-1,componentType=ct,count=len(a),type=ty,**k));return len(e['accessors'])-1
    at=e['meshes'][0]['primitives'][0]['attributes'];at['JOINTS_0']=add(J,5121,'VEC4');at['WEIGHTS_0']=add(W,5121,'VEC4',normalized=True)
    N=[{k:v for k,v in n.items()} for n in r['nodes']]
    for n in N:
        if 'mesh' in n: n.clear();n.update(mesh=0,skin=0,name='pet')
    e['nodes']=N;e['skins']=[dict(r['skins'][0],inverseBindMatrices=add(I,5126,'MAT4'))];e['scenes']=r['scenes'];e['scene']=r.get('scene',0);eb+=b'\0'*(-len(eb)%4);e['buffers'][0]['byteLength']=len(eb)
    j=json.dumps(e,separators=(',',':')).encode();j+=b' '*(-len(j)%4);open(of,'wb').write(struct.pack('<III',0x46546C67,2,28+len(j)+len(eb))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(eb),0x4E4942)+eb)
    print(of,round((28+len(j)+len(eb))/1e6,2),'MB 最近点距离 中位/最大',d.mean().round(4),d.max().round(4))
if __name__=='__main__': go(*sys.argv[1:4])
