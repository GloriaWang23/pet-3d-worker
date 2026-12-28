"""上色里几段纯 CPU 的计算，放到独立进程里同时跑。放在线程里会互相抢 Python 的锁，4 张图一起对齐反而慢 5 倍。
主程序启动时 start(n) 开好 n 个进程；没开就在当前线程里直接算，结果一样。"""
import io,os,pickle,queue,subprocess,sys;from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np;from PIL import Image;from scipy import ndimage as nd,sparse as sp;from scipy.optimize import minimize;from scipy.spatial import cKDTree
import lib;from lib import at
def weld(V,F):
    q,i,inv=np.unique(np.round(V,6),axis=0,return_index=True,return_inverse=True);F=inv.reshape(-1)[F];return V[i],F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
def normals(V,F,it=0):
    fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);N=np.zeros_like(V);[np.add.at(N,F[:,k],fn) for k in range(3)];N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    if it:
        n=len(V);i=np.r_[F[:,0],F[:,1],F[:,2]];j=np.r_[F[:,1],F[:,2],F[:,0]];A=sp.coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),(n,n)).tocsr()+sp.eye(n)
        for _ in range(it): N=A@N;N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    return N
def feat(im,mk,s):
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32); m=mk.astype(np.float32); B=lambda x,k:cv2.GaussianBlur(x,(0,0),k)
    f=B(g*m,s)/(B(m,s)+1e-3); b=B(g*m,s*5)/(B(m,s*5)+1e-3); c=im.max(-1).astype(np.float32)-im.min(-1);cf=B(c*m,s)/(B(m,s)+1e-3);cb=B(c*m,s*5)/(B(m,s*5)+1e-3);return np.stack([np.minimum(f-b,0)*m,np.maximum(cf-cb,0)*m*.8],-1)   # 比周围暗的（眼、鼻、嘴）＋比周围颜色鲜艳的（深色猫的黄绿眼睛）
def fit1(R,q,S,al,hd,wd):
    """整张脸只允许：左右平移、上下平移、宽窄、高矮、上下轻微弯；外加头的轻微侧转；不会把脸扭歪"""
    k=4;H,W=q.shape;h,w=H//k,W//k;rs=lambda x:cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA);r,s=rs(R),rs(S);qm=rs(q.astype(np.float32))>.6;am=rs((al>128).astype(np.float32))>.6;hh=rs(hd.astype(np.float32))*qm
    ys,xs=np.nonzero(hh>.5);y0,y1=ys.min(),ys.max();cx=(xs.min()+xs.max())/2;hw=(xs.max()-xs.min())/2;cy,hy=(y0+y1)/2,(y1-y0)/2;Y,X=np.mgrid[:h,:w].astype(np.float32);u,v=(X-cx)/hw,(Y-cy)/hy;wt=hh*np.exp(-(u/wd)**4)
    def mp(p): return cx+hw*(p[0]+u*(1+p[2])+p[5]*(u*u-.3)).astype(np.float32),cy+hy*(p[1]+v*(1+p[3])+p[4]*(v*v-.4)).astype(np.float32)
    best=None
    for sg in (3.,1.6):
        A=feat(r,qm,sg);B=feat(s,am,sg);W3=wt[...,None];mn=lambda x:x-(x*W3).sum((0,1))/wt.sum();a=mn(A);na=np.sqrt((a*a*W3).sum())
        def cost(p):
            mx,my=mp(p);b=cv2.remap(B,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR,borderValue=0);b=mn(b);return -(a*b*W3).sum()/(na*np.sqrt((b*b*W3).sum())+1e-6)+.6*(p[0]**2*4+p[1]**2+p[2]**2+p[3]**2+p[4]**2+p[5]**2*1.5)
        if best is None: st=[np.array([tx,t,sx,sy,0.,0.]) for tx in(-.14,-.07,0,.07,.14) for t in np.linspace(-.3,.3,9) for sx in(-.15,0,.15) for sy in(-.15,0,.15)];st=sorted(st,key=cost)[:6]
        else: st=[best.x]
        rs_=[minimize(cost,x,method='Nelder-Mead',options=dict(maxiter=360,xatol=1e-3,fatol=1e-4,initial_simplex=np.vstack([x]+[x+d for d in np.eye(6)*.06]))) for x in st];best=min(rs_,key=lambda t:t.fun)
    p=best.x;Y,X=np.mgrid[:H,:W].astype(np.float32);cx,cy,hw,hy=[t*k for t in(cx,cy,hw,hy)];u,v=(X-cx)/hw,(Y-cy)/hy
    T=np.stack([cx+hw*(p[0]+u*(1+p[2])+p[5]*(u*u-.3))-X,cy+hy*(p[1]+v*(1+p[3])+p[4]*(v*v-.4))-Y],-1).astype(np.float32);return T,p,-best.fun
def relief(V0,F0,V,N,U,F,tid,bc,TS,k=4):
    """把高清形状的细毛起伏记到贴图里：每个贴图点找最近的高清表面朝向，换算到低模表面坐标（glTF 规定的方向）。返回存好的图片"""
    g=tid>=0;f=tid[g];w3=bc[g];X=at(V,F,f,w3);n=at(N,F,f,w3);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;V0,F0=weld(V0,F0);N0=normals(V0,F0);d,i=cKDTree(V0).query(X,k,workers=lib.WORKERS);c=N0[i];w=np.clip((c*n[:,None]).sum(-1),0,1)/(d+1e-4);h=(c*w[...,None]).sum(1);bad=w.sum(1)<1e-6;h[bad]=n[bad];h/=np.linalg.norm(h,axis=1,keepdims=True)+1e-9
    a,b_,c_=(V[F[:,j]] for j in range(3));ua,ub,uc=(U[F[:,j]] for j in range(3));e1,e2,q1,q2=b_-a,c_-a,ub-ua,uc-ua;s=np.sign(q1[:,0]*q2[:,1]-q1[:,1]*q2[:,0])[:,None];t=(e1*q2[:,1:]-e2*q1[:,1:])*s;b=(e2*q1[:,:1]-e1*q2[:,:1])*s
    o=lambda x,y:(lambda z:z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12))(x-(x*y).sum(1,keepdims=True)*y)
    T_=o(t[f],n);B_=o(b[f],n);m=np.stack([(h*T_).sum(1),-(h*B_).sum(1),np.clip((h*n).sum(1),.15,1)],-1);m/=np.linalg.norm(m,axis=1,keepdims=True);M=np.full((*tid.shape,3),(128,128,255),np.uint8);M[g]=np.round((m*.5+.5)*255);i=nd.distance_transform_edt(~g,return_distances=False,return_indices=True);b2=io.BytesIO();Image.fromarray(M[i[0],i[1]]).save(b2,'WEBP',quality=80,method=4);return b2.getvalue()
class Proc:
    def __init__(s): s.p=subprocess.Popen([sys.executable,os.path.abspath(__file__),str(lib.WORKERS)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def call(s,*job): pickle.dump(job,s.p.stdin,5);s.p.stdin.flush();return pickle.load(s.p.stdout)
_open=False;IDLE=queue.Queue();EX=ThreadPoolExecutor(9)
def start(n):
    global _open
    _open=n>0
    for _ in range(n): IDLE.put(Proc())
def _run(name,a):
    p=IDLE.get()
    try: ok,r=p.call(name,a)
    except (OSError,EOFError,pickle.PickleError) as e:  # 进程没了：补一个新的，这次在这里算完
        print(f'solo {name}: {type(e).__name__}, restarted',flush=True);p.p.kill();p=Proc();ok,r=True,globals()[name](*a)
    finally: IDLE.put(p)
    if not ok: raise r
    return r
def submit(name,*a): return EX.submit(_run,name,a) if _open else EX.submit(globals()[name],*a)
def _serve():
    out=os.fdopen(os.dup(1),'wb');os.dup2(2,1);cv2.setNumThreads(2);lib.WORKERS=int(sys.argv[1]);lib.warm()
    while True:
        try: name,a=pickle.load(sys.stdin.buffer)
        except EOFError: return
        try: r=True,globals()[name](*a)
        except Exception as e: r=False,e
        pickle.dump(r,out,5);out.flush()
if __name__=='__main__': _serve()
