import json,struct,io,numpy as np,numba as nb
from PIL import Image
UP=np.array([0,1.,0])
def load(f):
    """读 GLB。颜色有三种：贴图 T+U；每点颜色 C（0-255）；都没有（只有形状）。合并所有部件并套上节点变换"""
    b=open(f,'rb').read();n=struct.unpack('<I',b[12:16])[0];g=json.loads(b[20:20+n]);B=b[28+n:];Z={5120:np.int8,5121:np.uint8,5122:np.int16,5123:np.uint16,5125:np.uint32,5126:np.float32}
    def acc(i,k):
        a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);t=np.dtype(Z[a['componentType']]);w=v.get('byteStride') or t.itemsize*k
        r=np.ndarray((a['count'],k),t,B,o,(w,t.itemsize)).copy();return r/np.iinfo(t).max if a.get('normalized') else r
    def mat(d):
        if 'matrix' in d: return np.array(d['matrix'],float).reshape(4,4).T
        M=np.eye(4);x,y,z,w=d.get('rotation',[0,0,0,1]);R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]);M[:3,:3]=R*np.array(d.get('scale',[1,1,1]));M[:3,3]=d.get('translation',[0,0,0]);return M
    V,F,U,C,k,P=[],[],[],[],0,None
    def walk(i,M):
        nonlocal k,P
        d=g['nodes'][i];M=M@mat(d)
        if 'mesh' in d:
            for p in g['meshes'][d['mesh']]['primitives']:
                A=p['attributes'];v=acc(A['POSITION'],3)@M[:3,:3].T+M[:3,3];f=acc(p['indices'],1).reshape(-1,3).astype(np.int64);V.append(v);F.append(f+k);k+=len(v);P=P or p
                if 'TEXCOORD_0' in A: U.append(acc(A['TEXCOORD_0'],2))
                if 'COLOR_0' in A: a=g['accessors'][A['COLOR_0']];C.append(acc(A['COLOR_0'],4 if a['type']=='VEC4' else 3)[:,:3])
        for j in d.get('children',[]): walk(j,M)
    for i in g['scenes'][g.get('scene',0)]['nodes']: walk(i,np.eye(4))
    m=dict(V=np.concatenate(V).astype(np.float64),F=np.concatenate(F),U=None,T=None,C=None)
    t=g.get('materials',[{}])[P.get('material',0)].get('pbrMetallicRoughness',{}).get('baseColorTexture') if g.get('materials') else None
    if t and U:
        t=g['textures'][t['index']];s=t.get('source');s=t['extensions']['EXT_texture_webp']['source'] if s is None else s;v=g['bufferViews'][g['images'][s]['bufferView']];o=v.get('byteOffset',0);m['T']=np.array(Image.open(io.BytesIO(B[o:o+v['byteLength']])).convert('RGB'))
    if U: m['U']=np.concatenate(U).astype(np.float64)
    if m['T'] is None and C: m['C']=np.clip(np.concatenate(C),0,1)**(1/2.2)*255  # 每点颜色按规定是线性的，转回普通颜色
    return m
def colored(m): return m['T'] is not None or m['C'] is not None
def paint(m,tid,bc):
    """模型自己的颜色画到屏幕上；没颜色就全灰"""
    q=tid>=0;o=np.zeros(tid.shape+(3,));c=lambda A:at(A,m['F'],tid[q],bc[q])
    o[q]=samp(m['T'],c(m['U'])) if m['T'] is not None else c(m['C']) if m['C'] is not None else 128;return o
WORKERS=-1  # 找最近点用几个线程；线上按容器分到的 CPU 数设
THREADS=8  # 同时画几个角度
def geom(path,V,F,U=None):
    """只写形状（可带展开坐标），给显卡步骤用"""
    ps=[V.astype(np.float32).tobytes(),F.astype(np.uint32).tobytes()]+([U.astype(np.float32).tobytes()] if U is not None else []);bv,o=[],0
    for x in ps: bv.append(dict(buffer=0,byteOffset=o,byteLength=len(x)));o+=len(x)
    ac=[dict(bufferView=0,componentType=5126,count=len(V),type='VEC3',min=V.min(0).tolist(),max=V.max(0).tolist()),dict(bufferView=1,componentType=5125,count=F.size,type='SCALAR')]+([dict(bufferView=2,componentType=5126,count=len(U),type='VEC2')] if U is not None else [])
    j=json.dumps(dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,**({'TEXCOORD_0':2} if U is not None else {})),indices=1)])],accessors=ac,bufferViews=bv,buffers=[dict(byteLength=o)])).encode();j+=b' '*(-len(j)%4)
    open(path,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+o)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',o,b'BIN\0')+b''.join(ps))
@nb.njit(cache=True,nogil=True)
def raster(P,F,W,H):
    """P: 每点 (x,y 像素, z 越大越近)。返回 三角号、重心坐标、深度"""
    tid=np.full((H,W),-1,np.int64);zb=np.full((H,W),-1e9);bc=np.zeros((H,W,3),np.float32)
    for t in range(len(F)):
        a,b,c=P[F[t,0]],P[F[t,1]],P[F[t,2]];ar=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if abs(ar)<1e-12: continue
        x0=max(0,int(np.ceil(min(a[0],b[0],c[0])-.5)));x1=min(W-1,int(np.floor(max(a[0],b[0],c[0])-.5)));y0=max(0,int(np.ceil(min(a[1],b[1],c[1])-.5)));y1=min(H-1,int(np.floor(max(a[1],b[1],c[1])-.5)))
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px=x+.5;py=y+.5
                w1=((px-a[0])*(c[1]-a[1])-(py-a[1])*(c[0]-a[0]))/ar;w2=((b[0]-a[0])*(py-a[1])-(b[1]-a[1])*(px-a[0]))/ar;w0=1-w1-w2
                if w0<-1e-6 or w1<-1e-6 or w2<-1e-6: continue
                z=w0*a[2]+w1*b[2]+w2*c[2]
                if z>zb[y,x]: zb[y,x]=z;tid[y,x]=t;bc[y,x,0]=w0;bc[y,x,1]=w1;bc[y,x,2]=w2
    return tid,bc,zb
@nb.njit(cache=True,nogil=True)
def hits(P,F,W,H):
    """每个三角面在这个角度看不看得到"""
    t=raster(P,F,W,H)[0];o=np.zeros(len(F),np.int64)
    for y in range(H):
        for x in range(W):
            if t[y,x]>=0: o[t[y,x]]=1
    return o
@nb.njit(cache=True,nogil=True)
def _at(A,F,t,b):
    n,k=len(t),A.shape[1];o=np.empty((n,k))
    for i in range(n):
        x,y,z=F[t[i],0],F[t[i],1],F[t[i],2];p,q,r=np.float64(b[i,0]),np.float64(b[i,1]),np.float64(b[i,2])
        for j in range(k): o[i,j]=A[x,j]*p+A[y,j]*q+A[z,j]*r
    return o
def at(A,F,t,b):
    """只算给定的点：t 是每个点所在的三角面，b 是它在面里的位置"""
    return _at(np.ascontiguousarray(A,np.float64),np.ascontiguousarray(F,np.int64),np.ascontiguousarray(t,np.int64),np.ascontiguousarray(b,np.float32))
def warm():
    """把编译的几个函数各跑一遍：构建镜像时存下编译结果，启动时读进来"""
    P,F=np.zeros((3,3)),np.zeros((1,3),np.int64);raster(P,F,8,8);hits(P,F,8,8);at(P,F,F[0,:1],np.zeros((1,3),np.float32))
def interp(A,F,tid,bc):
    o=np.zeros(tid.shape+(A.shape[1],));m=tid>=0;o[m]=at(A,F,tid[m],bc[m]);return o
def samp(T,uv):
    """双线性，uv 原点左上，单位 0-1"""
    import cv2;h,w=T.shape[:2];s=uv.shape[:-1];q=uv.reshape(1,-1,2).astype(np.float32) if uv.ndim!=3 else uv.astype(np.float32)
    if q.shape[1]>32000: n=q.shape[1];p=-n%32000;q=np.concatenate([q,np.zeros((1,p,2),np.float32)],1).reshape(-1,32000,2);r=cv2.remap(T,q[...,0]*w-.5,q[...,1]*h-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);return r.reshape(-1,*r.shape[2:])[:n].reshape(*s,*r.shape[2:])
    r=cv2.remap(T,q[...,0]*w-.5,q[...,1]*h-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);return r.reshape(*s,*r.shape[2:])
def proj(V,d,c,hw,hh,W,H):
    d=np.asarray(d,float);d/=np.linalg.norm(d);R=np.cross(UP,d);R/=np.linalg.norm(R);Y=np.cross(d,R);q=V-c
    return np.stack([(q@R/hw+1)/2*W,(1-q@Y/hh)/2*H,q@d],-1)
def frame(V,yaw):
    F=np.round([np.sin(yaw),0,np.cos(yaw)]);R=np.cross(F,UP);return dict(front=F,right=R,left=-R,back=-F)
def shot(m,T,yaw,a,el=.05,S=600,zoom=1,at=None,shade=False):
    """从正面转 a 弧度看"""
    V=m['V'];lo,hi=V.min(0),V.max(0);c=(lo+hi)/2 if at is None else at;h=(hi-lo).max()*.56/zoom;y=yaw+a;d=[np.sin(y)*np.cos(el),np.sin(el),np.cos(y)*np.cos(el)]
    k=2 if S<=700 else 1;P=proj(V,d,c,h,h,S*k,S*k);tid,bc,_=raster(P,m['F'],S*k,S*k);im=np.full((S*k,S*k,3),(185,188,179),np.uint8);q=tid>=0
    if shade:
        a_,b_,c_=[V[m['F'][:,i]] for i in range(3)];n=np.cross(b_-a_,c_-a_);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12;l=(n[tid[q]]@(np.array(d)/np.linalg.norm(d)));im[q]=np.where(l[:,None]>0,60+190*l[:,None],np.array([255,60,60]))
    else: im[q]=paint(m if T is m['T'] else dict(m,T=T),tid,bc)[q]
    return np.array(Image.fromarray(im).resize((S,S),Image.BOX))
