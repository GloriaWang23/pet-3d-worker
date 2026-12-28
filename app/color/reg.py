"""四面图对齐到模型：先按外框，再用光流把五官、花纹对到模型自己的位置上"""
import cv2,time;from scipy.optimize import minimize;from scipy import ndimage as nd;from lib import *;from gpu import loc,coarse,lab3
PAD=24
def sheetcut(f):
    a=np.array(Image.open(f).convert('RGBA'));A=a[...,3]>128;n,l,s,_=cv2.connectedComponentsWithStats(A.astype(np.uint8));A=l==1+s[1:,4].argmax();ys,xs=np.nonzero(A);y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1
    im=np.zeros((y1-y0+2*PAD,x1-x0+2*PAD,3),np.uint8);al=np.zeros(im.shape[:2],np.uint8);im[PAD:-PAD,PAD:-PAD]=a[y0:y1,x0:x1,:3];al[PAD:-PAD,PAD:-PAD]=A[y0:y1,x0:x1]*255
    return im,al
def bleed(im,al,er=7):
    """收边去掉混进来的背景灰，再用最近的内部颜色填满外面"""
    from scipy import ndimage as nd
    k=nd.binary_erosion(al>128,iterations=er);i=nd.distance_transform_edt(~k,return_distances=False,return_indices=True);o=im[i[0],i[1]];b=cv2.GaussianBlur(o,(0,0),2);o=np.where(k[...,None],o,b);return o,k
def view(m,V,d,c,hw,hh,im,al,fr=None):
    H,W=al.shape;P=proj(V,d,c,hw,hh,W-2*PAD,H-2*PAD);P[:,:2]+=PAD;tid,bc,zb=raster(P,m['F'],W,H);q=tid>=0;R=np.zeros((H,W,3),np.uint8);R[q]=paint(m,tid,bc)[q]
    if fr is None: return R,q,zb
    X=interp(V,m['F'],tid,bc);a=X@fr;v=V@fr;lo,hi=v.min(),v.max();y0,y1=V[:,1].min(),V[:,1].max()  # 头部：最前面 30%、上半部分
    hd=np.clip((a-(hi-.30*(hi-lo)))/(.05*(hi-lo)),0,1)*np.clip((X[...,1]-(y0+.52*(y1-y0)))/(.06*(y1-y0)),0,1)*q;return R,q,cv2.GaussianBlur(cv2.dilate(hd.astype(np.float32),np.ones((25,25))),(0,0),14)
def flow(R,q,S,k,it=2):
    g=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2GRAY);A=k>0
    def pack(im,mk): return np.clip(128+loc(g(im),mk)*32+np.where(mk,0,-110),0,255).astype(np.uint8)
    a,b=pack(R,q),pack(S,A);H,W=a.shape;fl=np.zeros((H,W,2),np.float32)
    D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);D.setFinestScale(1);D.setPatchSize(12);D.setPatchStride(4);D.setVariationalRefinementAlpha(40.);D.setVariationalRefinementIterations(10)
    fl=D.calc(a,b,None);w=q.astype(np.float32);sm=lambda s:np.stack([cv2.GaussianBlur(fl[...,i]*w,(0,0),s) for i in(0,1)],-1)/(cv2.GaussianBlur(w,(0,0),s)[...,None]+1e-4)
    fl=np.stack([cv2.medianBlur(fl[...,i],5) for i in(0,1)],-1)
    # 只信有明显特征的地方（眼鼻、花纹边、轮廓），毛茸茸的平坦区跟着邻近特征走，免得把毛扭弯
    x=cv2.GaussianBlur(a.astype(np.float32),(0,0),4);gm=np.hypot(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1));w=q*(.003+np.clip(gm/60,0,1.5)**2).astype(np.float32);f1=sm(8);f2=sm(28);c=cv2.GaussianBlur(w,(0,0),8)[...,None];c=np.clip(c/.12,0,1);return (f1*c+f2*(1-c)).astype(np.float32)
def warp(S,fl):
    H,W=fl.shape[:2];y,x=np.mgrid[:H,:W].astype(np.float32);return cv2.remap(S,x+fl[...,0],y+fl[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def feat(im,mk,s):
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32); m=mk.astype(np.float32); B=lambda x,k:cv2.GaussianBlur(x,(0,0),k)
    f=B(g*m,s)/(B(m,s)+1e-3); b=B(g*m,s*5)/(B(m,s*5)+1e-3); c=im.max(-1).astype(np.float32)-im.min(-1);cf=B(c*m,s)/(B(m,s)+1e-3);cb=B(c*m,s*5)/(B(m,s*5)+1e-3);return np.stack([np.minimum(f-b,0)*m,np.maximum(cf-cb,0)*m*.8],-1)   # 比周围暗的（眼、鼻、嘴）＋比周围颜色鲜艳的（深色猫的黄绿眼睛）
def fit(*a):
    """宽窄两种看脸范围各对一次，取更像的（垂耳会干扰宽范围）"""
    return max((fit1(*a,wd) for wd in (.75,.45)),key=lambda t:t[2])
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
def align(R,q,S,al,hd,color=True,ret=False):
    """身体按外形平缓对齐；头部只允许整体平移、缩放、轻微弯，对准眼鼻嘴。最后从原图一次取色，不反复插值"""
    H,W=q.shape;yx=np.mgrid[:H,:W].astype(np.float32);T=np.zeros((H,W,2),np.float32);g=np.full_like(S,128);w,A=(S if color else g),al
    for i in range(2):
        fl=coarse(R,q,w,A);T=fl+cv2.remap(T,yx[1]+fl[...,0],yx[0]+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);w=warp(S if color else g,T);A=warp(al,T)
    m=q.astype(np.float32);bl=lambda x,s:cv2.resize(cv2.GaussianBlur(cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),s/4),(W,H),interpolation=cv2.INTER_LINEAR)
    G=np.stack([bl(T[...,i]*m,45) for i in(0,1)],-1)/(bl(m,45)[...,None]+1e-4);T=G
    if color:
        try: F_,p,sc=fit(R,q,S,al,hd)
        except ValueError: sc=0
        print(f'    头部对齐 {sc:.2f}',p.round(2) if sc else '',flush=True)
        if sc>.3: h=np.clip(bl(hd.astype(np.float32),24)*1.15,0,1)[...,None];T=F_*h+G*(1-h)
    T=T.astype(np.float32);return (warp(S,T),T) if ret else warp(S,T)
