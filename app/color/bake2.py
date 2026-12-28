"""BLIP-3D 官方导出 + 标准四面图 → 手机版模型（颜色写进文件）。全自动，不逐只调。
python bake.py <official.glb> <四面图前缀 v-1-sheet> <输出.glb> [面数]"""
import sys,time,cv2;cv2.setNumThreads(2);from reg import *;import lib
import fast_simplification as fs,xatlas
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd,sparse as sp
def weld(V,F):
    q,i,inv=np.unique(np.round(V,6),axis=0,return_index=True,return_inverse=True);F=inv.reshape(-1)[F];return V[i],F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
def outer(V,F,n=48,S=800,ring=2,votes=1):
    """只留从外面看得到的面，丢掉内层和碎渣"""
    k=np.zeros(len(F),int);c=(V.min(0)+V.max(0))/2;h=np.linalg.norm(np.ptp(V,axis=0))/2
    for i in range(n):
        y=1-2*(i+.5)/n;r=np.sqrt(1-y*y);a=i*2.39996;t,_,_=raster(proj(V,[np.cos(a)*r,y,np.sin(a)*r],c,h,h,S,S),F,S,S);k[np.unique(t[t>=0])]+=1
    if votes==0: return k
    k=k>=votes
    for _ in range(ring): v=np.zeros(len(V),bool);v[F[k]]=1;k|=v[F].any(1)
    F=F[k];G=sp.coo_matrix((np.ones(len(F)*2),(np.r_[F[:,0],F[:,1]],np.r_[F[:,1],F[:,2]])),(len(V),)*2);_,l=sp.csgraph.connected_components(G,False);b=np.bincount(l[F[:,0]]);F=F[b[l[F[:,0]]]>max(60,b.max()*.002)];u,i=np.unique(F,return_inverse=True);return V[u],i.reshape(-1,3)
def lining(V,F,R=128,faces=5000):
    """表面下约 0.8% 身长处垫一层内衬：毛缝、小洞看进去是同色的毛，不会透到身体另一侧"""
    from skimage.measure import marching_cubes
    lo=V.min(0);s=np.ptp(V,axis=0).max()/R;P=6;n=np.ceil(np.ptp(V,axis=0)/s).astype(int)+2*P;g=np.zeros(n,bool);a,b,c=(V[F[:,i]] for i in range(3))
    for u in np.linspace(0,1,6):
        for w in np.linspace(0,1-u,max(1,int(6*(1-u)))): q=((a*(1-u-w)+b*u+c*w-lo)/s).astype(int)+P;g[q[:,0],q[:,1],q[:,2]]=1
    st=nd.generate_binary_structure(3,1);g=nd.binary_dilation(g,st);l,_=nd.label(~g);g=nd.binary_erosion(l!=l[0,0,0],nd.generate_binary_structure(3,3),iterations=2);g=nd.binary_erosion(g,st);l,k=nd.label(g)
    if k: b=np.bincount(l.ravel());b[0]=0;g=np.isin(l,np.nonzero(b>30)[0])
    if not g.any(): return V[:0],F[:0]
    v,f,_,_=marching_cubes(nd.gaussian_filter(g.astype(np.float32),.8),.5);v,f=fs.simplify(v.astype(np.float32),f[:,::-1].astype(np.int32),max(0,1-faces/len(f)));return (v-P+.5)*s+lo,f.astype(np.int64)
def normals(V,F,it=0):
    fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);N=np.zeros_like(V);[np.add.at(N,F[:,k],fn) for k in range(3)];N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if it:
        n=len(V);i=np.r_[F[:,0],F[:,1],F[:,2]];j=np.r_[F[:,1],F[:,2],F[:,0]];A=sp.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),(n,n)).tocsr()+sp.eye(n)
        for _ in range(it): N=A@N;N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    return N
def smooth(V,F,it):
    n=len(V);i=np.r_[F[:,0],F[:,1],F[:,2]];j=np.r_[F[:,1],F[:,2],F[:,0]];A=sp.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),(n,n)).tocsr();A=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A
    for _ in range(it): V=.4*V+.6*(A@V)
    return V
def calm(V,F,it=0,box=.56):
    """脸部碎毛抹平：只动头部正面，边缘渐变接回身体；一正一反交替抹，去掉小褶皱但不缩小鼻子和头。V 已转成正面朝 +z"""
    if not it: return V
    lo,hi=V.min(0),V.max(0);H=hi[1]-lo[1];up=V[:,1]>lo[1]+.6*H;cx=np.median(V[up,0]);s=box*H;x=(V[:,0]-cx)/s;y=(V[:,1]-(hi[1]+.04*H-s/2))/s
    zf=np.percentile(V[up&(np.hypot(x,y)<.4),2],99);w=np.clip((.44-np.hypot(x,y))/.12,0,1)*np.clip((V[:,2]-(zf-.55*s))/(.15*s),0,1);w=w*w*(3-2*w)
    n=len(V);i=np.r_[F[:,0],F[:,1],F[:,2]];j=np.r_[F[:,1],F[:,2],F[:,0]];A=sp.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),(n,n)).tocsr();A.data[:]=1
    k=np.nonzero(w>0)[0];B=sp.diags(1/np.maximum(np.asarray(A[k].sum(1)).ravel(),1))@A[k];V=V.copy();wk=w[k][:,None]
    for _ in range(it):
        for l in (.6,-.61): V[k]+=l*wk*(B@V-V[k])
    return V
def turn(V,yaw,up='y'):
    """转成 y 朝上、正面朝 +z"""
    V=V@{'y':np.eye(3),'z':np.array([[1,0,0],[0,0,-1],[0,1,0.]]),'-z':np.array([[1,0,0],[0,0,1],[0,-1,0.]])}[up];c,s=np.cos(yaw),np.sin(yaw);return V@np.array([[c,0,s],[0,1,0],[-s,0,c]])
def orient(m,sh,free=False):
    """每个朝向从四面各拍一张，和四面图比轮廓、颜色、长宽比，挑差异最小的。free：单图模型水平朝向不定，细查所有角度；值是这个模型固定的上方向（y / z / -z）"""
    Q=64 if free else 96;col=colored(m)
    sm={n:(cv2.resize(i[PAD:-PAD,PAD:-PAD],(Q,Q),interpolation=cv2.INTER_AREA)/255.,cv2.resize(a[PAD:-PAD,PAD:-PAD],(Q,Q),interpolation=cv2.INTER_AREA)>128,(a.shape[1]-2*PAD)/(a.shape[0]-2*PAD)) for n,(i,a) in sh.items()}
    def err(yaw,up):
        V=turn(m['V'],yaw,up);c=(V.min(0)+V.max(0))/2;z=np.ptp(V,axis=0);e=0
        for n,d in frame(V,0).items():
            hw=abs(z@np.cross(UP,d))/2;t,b,_=raster(proj(V,d,c,hw,z[1]/2,Q*2,Q*2),m['F'],Q*2,Q*2);t,b=t[::2,::2],b[::2,::2];g=t>=0;im=paint(m,t,b)/255.;s,a,r=sm[n];e+=((a!=g)*1.+(a&g)*(abs(s-im).mean(2) if col else 0)).mean()+abs(np.log(hw/(z[1]/2)/r))
        return e
    if not free: e=[err(q*np.pi/2,'y') for q in range(4)];return int(np.argmin(e))*np.pi/2,'y',[round(float(x),2) for x in e]
    u=free;_,y=min((err(q*np.pi/12,u),q*np.pi/12) for q in range(24));L2=[(err(y+np.radians(k),u),y+np.radians(k),u) for k in(-9,-6,-3,0,3,6,9)];e,y,u=min(L2);return y,u,[round(float(e),2)]
def uvpix(U,F,S,H=None): P=np.c_[U*[S,H or S],np.zeros(len(U))];return raster(P,F,S,H or S)
def save(f,V,N,U,F,T,q=88,NM=None):
    lo,hi=V.min(0),V.max(0);s=(hi-lo).max();Vq=np.round((V-lo)/s*65535).astype(np.uint16);b=io.BytesIO();Image.fromarray(T).save(b,'WEBP',quality=q,method=6)
    parts=[np.c_[Vq,np.zeros(len(V),np.uint16)].astype(np.uint16).tobytes(),np.c_[np.round(N*127),np.zeros(len(V))].astype(np.int8).tobytes(),np.round(np.clip(U,0,1)*65535).astype(np.uint16).tobytes(),F.astype(np.uint32).tobytes(),b.getvalue()]
    if NM is not None: b2=io.BytesIO();Image.fromarray(NM).save(b2,'WEBP',quality=80,method=4);parts.append(b2.getvalue())
    bv,blob=[],b''
    for i,x in enumerate(parts): bv.append({'buffer':0,'byteOffset':len(blob),'byteLength':len(x),**({'byteStride':[8,4,4][i],'target':34962} if i<3 else {'target':34963} if i==3 else {})});blob+=x+b'\0'*(-len(x)%4)
    A=lambda i,t,n,c,**k:{'bufferView':i,'componentType':c,'count':n,'type':t,**k}
    g={'asset':{'version':'2.0'},'extensionsUsed':['KHR_mesh_quantization','EXT_texture_webp'],'extensionsRequired':['KHR_mesh_quantization','EXT_texture_webp'],'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'translation':lo.tolist(),'scale':[float(s)]*3}],
       'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0}]}],'materials':[{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':1},'doubleSided':True}],
       'textures':[{'extensions':{'EXT_texture_webp':{'source':0}}}],'images':[{'bufferView':4,'mimeType':'image/webp'}],'accessors':[A(0,'VEC3',len(V),5123,normalized=True,min=(Vq.min(0)/1).astype(int).tolist(),max=(Vq.max(0)/1).astype(int).tolist()),A(1,'VEC3',len(V),5120,normalized=True),A(2,'VEC2',len(V),5123,normalized=True),A(3,'SCALAR',F.size,5125)],'bufferViews':bv,'buffers':[{'byteLength':len(blob)}]}
    if NM is not None: g['materials'][0]['normalTexture']={'index':1};g['textures'].append({'extensions':{'EXT_texture_webp':{'source':1}}});g['images'].append({'bufferView':5,'mimeType':'image/webp'})
    j=json.dumps(g).encode();j+=b' '*(-len(j)%4);open(f,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(blob))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\0')+blob)
def relief(V0,F0,V,N,U,F,tid,bc,TS,k=4):
    """把高清形状的细毛起伏记到贴图里：每个贴图点找最近的高清表面朝向，换算到低模表面坐标（glTF 规定的方向）"""
    g=tid>=0;X=interp(V,F,tid,bc)[g];n=interp(N,F,tid,bc)[g];n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;V0,F0=weld(V0,F0);N0=normals(V0,F0);d,i=cKDTree(V0).query(X,k,workers=lib.WORKERS);c=N0[i];w=np.clip((c*n[:,None]).sum(-1),0,1)/(d+1e-4);h=(c*w[...,None]).sum(1);bad=w.sum(1)<1e-6;h[bad]=n[bad];h/=np.linalg.norm(h,axis=1,keepdims=True)+1e-9
    a,b_,c_=(V[F[:,j]] for j in range(3));ua,ub,uc=(U[F[:,j]] for j in range(3));e1,e2,q1,q2=b_-a,c_-a,ub-ua,uc-ua;s=np.sign(q1[:,0]*q2[:,1]-q1[:,1]*q2[:,0])[:,None];t=(e1*q2[:,1:]-e2*q1[:,1:])*s;b=(e2*q1[:,:1]-e1*q2[:,:1])*s;f=tid[g]
    o=lambda x,y:(lambda z:z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12))(x-(x*y).sum(1,keepdims=True)*y)
    T_=o(t[f],n);B_=o(b[f],n);m=np.stack([(h*T_).sum(1),-(h*B_).sum(1),np.clip((h*n).sum(1),.15,1)],-1);m/=np.linalg.norm(m,axis=1,keepdims=True);M=np.full((*tid.shape,3),(128,128,255),np.uint8);M[g]=np.round((m*.5+.5)*255);i=nd.distance_transform_edt(~g,return_distances=False,return_indices=True);return M[i[0],i[1]]
def undercoat(m,sh,yaw):
    """没颜色的模型先上一遍底色：正面看得到的地方以正面图为准，其余用别的面。后面靠它对齐、查错位"""
    V,F=m['V'],m['F'];c=(V.min(0)+V.max(0))/2;z=np.ptp(V,axis=0);Nv=normals(V,F,6);C=np.zeros((len(V),3));w_=np.zeros(len(V));fr=frame(V,yaw)
    def one(nd_):
        n,d=nd_
        im,al=sh[n];S,k=bleed(im,al);hw=abs(z@np.cross(UP,d))/2;hh=z[1]/2;R,q,hd=view(m,V,d,c,hw,hh,im,al,fr['front']);w=align(R,q,S,al,hd,False).astype(np.float32);H,W=al.shape
        P=proj(V,d,c,hw,hh,W-2*PAD,H-2*PAD);P[:,:2]+=PAD;_,_,zb=raster(P,F,W,H);zb=np.where(zb<-1e8,-9,zb);uv=P[:,:2]/[W,H];vis=np.clip((P[:,2]-samp(nd.maximum_filter(zb,3).astype(np.float32),uv)+.016)/.008,0,1);f=np.clip(Nv@d,0,1)*vis
        a=f**2.5*(f>.12)*(50. if n=='front' else 1.);return samp(w,uv)*a[:,None],a
    with ThreadPoolExecutor(4) as ex:
        for x,a in ex.map(one,fr.items()): C+=x;w_+=a
    ok=w_>1e-4;C[ok]/=w_[ok][:,None]
    if (~ok).any(): _,i=cKDTree(V[ok]).query(V[~ok],workers=lib.WORKERS);C[~ok]=C[ok][i]
    return C
def facepick(V,F,q,hd,d,c,hw,hh,W,H):
    """挑出脸：头部、朝前、正面看得到的三角面"""
    P=proj(V,d,c,hw,hh,W-2*PAD,H-2*PAD);P[:,:2]+=PAD;_,_,zb=raster(P,F,W,H);zb=np.where(zb<-1e8,-9,zb);ce=P[F].mean(1);uv=ce[:,:2]/[W,H];fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);fn/=np.linalg.norm(fn,axis=1,keepdims=True)+1e-12
    s=(samp(hd.astype(np.float32),uv)>.35)&(fn@d>.25)&(ce[:,2]-samp(zb.astype(np.float32),uv)>-.02);import scipy.sparse as sp;f=F[s]
    if len(f)<200: return np.zeros(len(F),bool),P
    n=len(V);g=sp.coo_matrix((np.ones(2*len(f)),(np.r_[f[:,0],f[:,1]],np.r_[f[:,1],f[:,2]])),(n,n));_,l=sp.csgraph.connected_components(g,False);k=np.bincount(l[f[:,0]]);i=np.nonzero(s)[0];s[i[k[l[f[:,0]]]<60]]=False
    e=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],1);key=e[:,0]*n+e[:,1];_,inv=np.unique(key,return_inverse=True);inv=inv.ravel();ok=(fn@d>.03)&(samp(hd.astype(np.float32),uv)>.3)&(ce[:,2]-samp(zb.astype(np.float32),uv)>-.08);t3=np.tile(np.arange(len(F)),3)
    for _ in range(6): cnt=np.bincount(inv,weights=s[t3].astype(float));nb=np.bincount(t3,weights=cnt[inv]-s[t3]);s|=(nb>=2)&ok  # 夹在脸中间的小碎面并进来
    return s,P
def offface(hd):
    """正面图脸中间已整体对准，不再查色差；只查两侧（耳朵、脸颊外沿）"""
    xs=np.nonzero((hd>.5).any(0))[0];x=np.arange(hd.shape[1]);u=np.abs(x-(xs.min()+xs.max())/2)/((xs.max()-xs.min())/2+1e-6) if len(xs) else np.ones(len(x));return np.clip((u-.6)/.15,0,1)[None].astype(np.float32)
def strict(hd,sg):
    """侧面图：头的前半截（有眼睛的地方）查得严，后半截（脖子长毛）查得松"""
    xs=np.nonzero((hd>.5).any(0))[0]
    if not len(xs): return 0.
    t=(np.arange(hd.shape[1])-xs.min())/(np.ptp(xs)+1e-6);t=t if sg>0 else 1-t;return np.clip((t-.4)/.15,0,1)[None]
def main(src,pre,out,faces=55000,TS=2048,free=False,donor=None,unwrap=None,fill=None,bump=True,hires=None,calm_it=0,on_mesh=None):
    """hires：正面图的高清版，脸部单独占一块贴图直接用它；donor：没颜色的模型从同位置的另一个模型借颜色来对齐；unwrap(V,F)→(V,F,U)：换成显卡展开；fill(V,F,U)→贴图：看不到的地方换一个颜色来源"""
    t0=time.time();T_={};last=[t0]
    def tm(s,k=None):
        t=time.time();print(f'  {t-t0:5.1f}s {s}',flush=True)
        if k: T_[k]=round(t-last[0],2);last[0]=t
    m=load(src);
    if donor is not None: d=load(donor) if isinstance(donor,str) else donor;_,i=cKDTree(d['V']).query(m['V'],workers=lib.WORKERS);m['C']=d['C'][i] if d['T'] is None else samp(d['T'],d['U'][i]).astype(np.float64)
    col=colored(m);sh={n:sheetcut(f'{pre}-{n}.png') for n in('front','right','left','back')};yaw,up,sc=orient(m,sh,free);m['V']=turn(m['V'],yaw,up);yaw0,yaw=yaw,0.;tm(f'朝向 {yaw0:.2f} {up} {sc}','定朝向')
    if calm_it: m['V']=calm(m['V'],m['F'],calm_it);tm(f'脸部抹平 {calm_it}','脸部抹平')
    uc=not col
    if uc: m['C']=undercoat(m,sh,yaw);col=True;tm('底色','底色')
    V0=m['V'];c=(V0.min(0)+V0.max(0))/2;z=np.ptp(V0,axis=0);VS=[]
    # 1 减面
    V,F=weld(V0,m['F']);n0=len(F);V,F=outer(V,F);n1=len(F)
    if n1>faces: v,f=fs.simplify(V.astype(np.float32),F.astype(np.int32),1-faces/n1,agg=3);V,F=weld(v.astype(np.float64),f.astype(np.int64))
    V,F=outer(V,F,64,900,1,2)
    v,f=lining(V,F);tm(f'内衬 {len(f)} 面');F=np.r_[F,f+len(V)];V=np.r_[V,v]
    Ns=normals(V,F,6);N1=normals(V,F,1);tm(f'面 {n0} → 外层 {n1} → {len(F)}','减面')
    HT=TS;sel=None
    if hires:
        im,al=sh['front'];H_,W_=al.shape;d0=frame(V0,yaw)['front'];hw0=abs(z@np.cross(UP,d0))/2;_,q0,hd0=view(m,V0,d0,c,hw0,z[1]/2,im,al,d0);sel,P0=facepick(V,F,q0,hd0,d0,c,hw0,z[1]/2,W_,H_)
    Fa=F[~sel] if sel is not None and sel.any() else F;ur=np.unique(Fa);rm=np.zeros(len(V),np.int64);rm[ur]=np.arange(len(ur));Vr,Fr=V[ur],rm[Fa]
    if unwrap: V2,F2,U=unwrap(Vr,Fr);d_,vm=cKDTree(Vr).query(V2,workers=lib.WORKERS);assert d_.max()<np.ptp(V,axis=0).max()*1e-4;ms=f'显卡展开 {len(V2)} 点'
    else:
        at=xatlas.Atlas();Vs=smooth(Vr,Fr,8);at.add_mesh(Vs.astype(np.float32),Fr.astype(np.uint32));co=xatlas.ChartOptions();co.max_iterations=1;co.normal_deviation_weight=1.;co.max_cost=4.;po=xatlas.PackOptions();po.resolution=TS;po.padding=3;po.bilinear=True;po.bruteForce=False;at.generate(co,po);vm,F2,U=at[0];F2=F2.astype(np.int64);U=U.astype(np.float64);ms=f'展开 {at.chart_count} 块'
    vm=ur[vm];fs0=len(F2)
    if len(Fa)<len(F):  # 脸：按正面投影铺进单独一条 TS×(TS/2)
        E=TS//2;HT=TS+E;Fs=F[sel];uf=np.unique(Fs);rm[uf]=np.arange(len(uf))+len(vm);p=P0[uf,:2];lo_,hi_=p.min(0),p.max(0);k_=min((TS-12)/(hi_-lo_)[0],(E-60)/(hi_-lo_)[1]);U=np.r_[U*[1,TS/HT],((p-lo_)*k_+[6,6+TS])/[TS,HT]];F2=np.r_[F2,rm[Fs]];vm=np.r_[vm,uf];ms+=f'，脸 {len(Fs)} 面，放大 {k_:.1f} 倍'
    tm(ms,'展开')
    tid,bc,_=uvpix(U,F2,TS,HT)
    if HT>TS:
        miss=np.nonzero(np.bincount(tid[tid>=0],minlength=len(F2))==0)[0];Vm=V[vm];ar=np.linalg.norm(np.cross(Vm[F2[miss,1]]-Vm[F2[miss,0]],Vm[F2[miss,2]]-Vm[F2[miss,0]]),axis=1);miss=miss[np.argsort(-ar)][:TS//4*11];q_=np.arange(len(miss));cx,cy=q_%(TS//4)*4,HT-48+q_//(TS//4)*4
        vm=np.r_[vm,vm[F2[miss]].ravel()];F2=F2.copy();F2[miss]=len(U)+np.arange(3*len(miss)).reshape(-1,3);U=np.r_[U,np.repeat(np.c_[(cx+2)/TS,(cy+2)/HT],3,0)]
        for a in range(4):
            for b_ in range(4): tid[cy+a,cx+b_]=miss;bc[cy+a,cx+b_]=1/3
        print(f'  没分到贴图的小面 {len(miss)}')
    if on_mesh: on_mesh(V[vm],F2)  # 形状到这里就定了，后面只剩上色：骨骼可以同时开始
    g=tid>=0;X=interp(V[vm],F2,tid,bc)[g];Nn=interp(Ns[vm],F2,tid,bc)[g];Nn/=np.linalg.norm(Nn,axis=1,keepdims=True)+1e-9
    # 2 四面图对齐并取色
    lo=np.zeros((len(X),3));hi=np.zeros((len(X),3));wl=np.zeros(len(X));wh=np.zeros(len(X));l2=np.zeros((len(X),3));w2=np.zeros(len(X))
    fr0=frame(V0,yaw);FL={};ZB={};ST={};BD={}
    def one(nd_):
        n,d=nd_
        im,al=sh[n];S,k=bleed(im,al);hw=abs(z@np.cross(UP,d))/2;hh=z[1]/2;R,q,hd=view(m,V0,d,c,hw,hh,im,al,frame(V0,yaw)['front']);w,fld=align(R,q,S,al,hd,col,True);H,W=al.shape;FL[n]=fld;sg=lambda x:cv2.GaussianBlur(x,(0,0),5);gx=sg(1+np.gradient(fld[...,0],axis=1).astype(np.float32));gy=sg(1+np.gradient(fld[...,1],axis=0).astype(np.float32));ST[n]=np.clip((cv2.GaussianBlur(nd.minimum_filter(np.minimum(gx,gy),9),(0,0),4)-.4)/.25,0,1).astype(np.float32) if col else np.ones(al.shape,np.float32);lb=[lab3(x,q) for x in (R,w)]
        k_=strict(hd,np.cross(UP,d)@fr0['front']) if n in('left','right') else 0.;e=np.abs(lb[0]-lb[1])*[1.,.8,.8];bad=nd.maximum_filter(np.clip((e.max(-1)-(1-.5*k_))/(.5-.2*k_),0,1)*hd,13);bad=cv2.GaussianBlur(bad.astype(np.float32),(0,0),4)*(1. if col else 0.)*(offface(hd) if n=='front' else 1.);BD[n]=bad  # 只查头部：图上和模型上颜色差太多，多半是没对准的眼睛或嘴，不采用
        w=w.astype(np.float32)  # 图上和模型上深浅差太多：多半是没对准的眼睛或嘴，不采用
        P=proj(V,d,c,hw,hh,W-2*PAD,H-2*PAD);P[:,:2]+=PAD;_,_,zb=raster(P,F,W,H);zb=np.where(zb<-1e8,-9,zb);mx=nd.maximum_filter(zb,3);mn=nd.minimum_filter(zb,3);edge=(mx-mn)>.035;dist=nd.distance_transform_edt(~edge)
        ZB[n]=nd.maximum_filter(zb,3).astype(np.float32);L=cv2.GaussianBlur(w,(0,0),9);Hh=w-L;Q=proj(X,d,c,hw,hh,W-2*PAD,H-2*PAD);Q[:,:2]+=PAD;uv=Q[:,:2]/[W,H];zz=samp(nd.maximum_filter(zb,3).astype(np.float32),uv);vis=np.clip((Q[:,2]-zz+.016)/.008,0,1);f=np.clip(Nn@d,0,1)*vis;ramp=np.clip(samp(dist.astype(np.float32),uv)/10,0,1);f0=f*ramp;ok=(1-samp(bad,uv))**2*samp(ST[n],uv)
        a=f0**2.5*(f0>.12)*ok;b=f0**8*ok**2+1e-9*a;a2=(np.abs(Nn@d)+.05)**2*np.clip((Q[:,2]-zz+.07)/.05,0,1)**2*ok;Lu=samp(L,uv);return a,b,a2,Lu,samp(Hh,uv)
    with ThreadPoolExecutor(4) as ex: rs4=list(ex.map(one,fr0.items()))
    for a,b,a2,Lu,Hu in rs4: wl+=a;wh+=b;w2+=a2;l2+=Lu*a2[:,None];lo+=Lu*a[:,None];hi+=Hu*b[:,None]
    C=lo/np.maximum(wl,1e-9)[:,None]+hi/np.maximum(wh,1e-30)[:,None]*(wl>0)[:,None];conf=np.clip((wl-.015)/.08,0,1);conf=conf*conf*(3-2*conf);tm(f'取色 覆盖 {(conf>.5).mean():.0%}','对齐取色')
    # 3 看不到的地方：用模型自带颜色，按附近看得到处的色差校正
    if fill: K=np.asarray(fill(V[vm],F2,U)).astype(np.float64);X1=X;K=cv2.resize(K,(TS,TS),interpolation=cv2.INTER_AREA)[g];tm('补色来源','补色模型')
    elif m['T'] is not None: t1,b1,_=uvpix(m['U'],m['F'],1024);g1=t1>=0;X1=interp(V0,m['F'],t1,b1)[g1];K=cv2.resize(m['T'],(1024,1024),interpolation=cv2.INTER_AREA)[g1].astype(np.float64)
    elif col and not uc: X1,K=V0,m['C']  # 底色只用来对齐和查错位；看不到的地方按附近毛色平滑过渡
    else: K=None
    rs=np.random.default_rng(0);s=np.nonzero(conf>.95)[0];s=rs.choice(s,min(30000,len(s)),replace=False);seen=lo[s]/wl[s][:,None];dd,j=cKDTree(X[s]).query(V,48,workers=lib.WORKERS);qq=seen[j];need=conf<.999
    if K is not None:
        T1=cKDTree(X1);_,i=T1.query(X[s],8,workers=lib.WORKERS);D=seen-np.median(K[i],axis=1);ww=1/(dd+.01)**2;Dv=((D[j]*ww[...,None]).sum(1)/ww.sum(1)[:,None])[vm];ql=np.percentile(qq,4,axis=1)[vm]-12;qh=np.percentile(qq,96,axis=1)[vm]+8
        if fill: base=K[need]
        else: _,i=T1.query(X[need],3,workers=lib.WORKERS);base=np.median(K[i],axis=1)
        fb=np.clip(base+interp(Dv,F2,tid,bc)[g][need],interp(ql,F2,tid,bc)[g][need],interp(qh,F2,tid,bc)[g][need])
    else: fb=interp(np.median(qq,axis=1)[vm],F2,tid,bc)[g][need]
    k2=np.clip(w2[need]/.02,0,1)[:,None]*.9;fb=fb*(1-k2)+np.clip(l2[need]/np.maximum(w2[need],1e-9)[:,None],interp(np.percentile(qq,10,axis=1)[vm],F2,tid,bc)[g][need],interp(np.percentile(qq,90,axis=1)[vm],F2,tid,bc)[g][need])*k2;C[need]=C[need]*conf[need][:,None]+fb*(1-conf[need][:,None]);tm('补色','补色')
    if hires:  # 脸部高清：所有头部表面都按同一套权重取高清正面图，平滑接回，不分在哪块贴图
        Q=proj(X,d0,c,hw0,z[1]/2,W_-2*PAD,H_-2*PAD);Q[:,:2]+=PAD;uv=Q[:,:2]/[W_,H_];n_=Nn@d0;h=np.nonzero((samp(hd0.astype(np.float32),uv)>.35)&(n_>.15))[0];uv=uv[h];Q=Q[h]
        s_=Q[:,:2]+samp(FL['front'],uv);a=np.array(Image.open(f'{pre}-front.png').convert('RGBA'))[...,3]>128;_,l_,st,_=cv2.connectedComponentsWithStats(a.astype(np.uint8));k=1+st[1:,4].argmax();HI=np.array(Image.open(hires).convert('RGB')).astype(np.float32);o=(s_-PAD+[st[k,0],st[k,1]])/[a.shape[1],a.shape[0]]
        ins=cv2.erode((l_==k).astype(np.uint8),np.ones((13,13))).astype(np.float32);ins=samp(cv2.GaussianBlur(ins,(0,0),4),o);wf=np.clip((n_[h]-.15)/.35,0,1)*np.clip((samp(hd0.astype(np.float32),uv)-.35)/.45,0,1)*np.clip((ins-.55)*2.3,0,1)*np.clip((Q[:,2]-samp(ZB['front'],uv)+.15)/.04,0,1);wf=wf*samp(ST['front'],uv)*(1-samp(BD['front'],uv));wf=(wf*wf*(3-2*wf))[:,None];hc=samp(HI,o);e_=(wf[:,0]>.05)&(wf[:,0]<.6)&(conf[h]>.9);df=np.median(C[h][e_]-hc[e_],0) if e_.sum()>200 else 0.;C[h]=C[h]*(1-wf)+np.clip(hc+df*(1-wf),0,255)*wf;tm('脸部高清','脸部高清')
    T=np.zeros((HT,TS,3),np.uint8);T[g]=np.clip(C,0,255);i=nd.distance_transform_edt(~g,return_distances=False,return_indices=True);T=T[i[0],i[1]]
    NM=relief(V0,m['F'],V[vm],N1[vm],U,F2,tid,bc,TS) if bump else None;tm('起伏图','起伏图')
    save(out,V[vm],N1[vm],U,F2,T,NM=NM);import os;tm(f'写出 {os.path.getsize(out)/1e6:.2f} MB','写文件');return dict(V=V[vm],F=F2,U=U,T=T,C=None,yaw=yaw,time=T_,yaw0=yaw0,cover=round(float((conf>.5).mean()),3),mb=round(os.path.getsize(out)/1e6,2),faces=len(F2))
def sheet(m,out):
    """8 个角度预览图：上两排带颜色，下两排白模"""
    a=(0,.7854,1.5708,2.3562,3.1416,-2.3562,-1.5708,-.7854);c=[shot(m,m['T'],0,x,S=420) for x in a];w=[shot(m,m['T'],0,x,S=420,shade=True) for x in a];Image.fromarray(np.vstack([np.hstack(x) for x in(c[:4],c[4:],w[:4],w[4:])])).save(out,quality=88)
if __name__=='__main__':
    m=main(*sys.argv[1:4],free=next((x[5:] for x in sys.argv[4:] if x.startswith('free=')),False));sheet(m,sys.argv[3][:-4]+'.jpg');print(m['time'])
