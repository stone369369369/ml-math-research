import numpy as np
import torch
import json
from pathlib import Path

# Directional derivatives; the selector never sees the reference derivative.
def estimates(f, w, v, eps):
    hs = np.logspace(-1, -9, 17)
    vals = []
    for h in hs:
        p, m = w+float(h)*v, w-float(h)*v
        a, b = float(f(p)), float(f(m))
        vals.append(((a-b)/(2*h), max(abs(a), abs(b))))
    d = np.array([z[0] for z in vals]); scale = np.array([z[1] for z in vals])
    # Grid ratio is sqrt(10), not two; use its actual square.
    q = hs[0]/hs[1]
    r = (q*q*d[1:]-d[:-1])/(q*q-1)
    score = abs(d[1:]-d[:-1])/(q*q-1) + eps*scale[1:]/hs[1:]
    j = int(np.argmin(score))
    return {'fixed': d[6], 'adaptive': d[j+1], 'richardson': r[j]}, hs[j+1], d

def loss(w):
    return np.mean(np.exp(w))

def attn(w, x):
    q = x @ w
    scores = q @ x.T / np.sqrt(x.shape[-1])
    a = torch.softmax(scores, dim=-1)
    return (a @ x).square().mean()

def run():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    rows=[]; curves=[]; hv_errors=[]; ad_errors=[]
    for trial in range(8):
        w = rng.normal(0, .5, (4, 4)); v = rng.normal(size=w.shape); v /= np.linalg.norm(v)
        ref = float(np.sum(np.exp(w)*v)/w.size)
        wt=torch.tensor(w,requires_grad=True); vt=torch.tensor(v)
        g,=torch.autograd.grad(wt.exp().mean(),wt,create_graph=True)
        hv,=torch.autograd.grad((g*vt).sum(),wt)
        ad_errors.append(float(np.max(abs(g.detach().numpy()-np.exp(w)/w.size))))
        hv_errors.append(float(np.linalg.norm(hv.numpy()-np.exp(w)*v/w.size)))
        x = torch.tensor(rng.normal(size=(5,4)))
        t = torch.tensor(w,requires_grad=True)
        g,=torch.autograd.grad(attn(t,x),t,create_graph=True)
        ar=float((g*vt).sum().detach())
        hv,=torch.autograd.grad((g*vt).sum(),t)
        def grad(z):
            z=z.detach().requires_grad_(); return torch.autograd.grad(attn(z,x),z)[0]
        fd_hv=(grad(t+1e-4*vt)-grad(t-1e-4*vt))/(2e-4)
        rows.append({'model':'attention HVP','precision':'fp64','trial':trial,'method':'gradient central','error':float(torch.linalg.vector_norm(fd_hv-hv)), 'h':1e-4})
        for model, reference in [('matrix exp',ref),('attention',ar)]:
            for precision in ['fp64','fp32','mixed-bf16']:
                if precision=='mixed-bf16' and model=='matrix exp': continue
                if model=='matrix exp':
                    dt=np.float64 if precision=='fp64' else np.float32
                    f=loss; ww=w.astype(dt); vv=v.astype(dt); eps=np.finfo(dt).eps
                else:
                    dt=torch.float64 if precision=='fp64' else torch.float32
                    ww=torch.tensor(w,dtype=dt); vv=torch.tensor(v,dtype=dt); xx=x.to(dt)
                    eps=2**-7 if precision=='mixed-bf16' else torch.finfo(dt).eps
                    def f(z):
                        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=precision=='mixed-bf16'):
                            return attn(z,xx)
                est,h,ds=estimates(f,ww,vv,eps)
                for method,val in est.items(): rows.append({'model':model,'precision':precision,'trial':trial,'method':method,'error':abs(float(val)-reference),'h':float(1e-4 if method=='fixed' else h)})
                if trial==0:
                    curves.append({'model':model,'precision':precision,'h':np.logspace(-1,-9,17).tolist(),'error':abs(ds-reference).tolist()})
    groups={}
    for r in rows: groups.setdefault((r['model'],r['precision'],r['method']),[]).append(r['error'])
    summary=[{'model':k[0],'precision':k[1],'method':k[2],'median_abs_error':float(np.median(v)),'max_abs_error':max(v)} for k,v in groups.items()]
    out={'seed':42,'trials':8,'numpy':np.__version__,'torch':torch.__version__,'matrix_grad_autograd_max_error':max(ad_errors),'matrix_hvp_max_error':max(hv_errors),'summary':summary,'rows':rows,'curves':curves}
    root=Path(__file__).parent
    (root/'results.json').write_text(json.dumps(out,indent=2))
    import matplotlib.pyplot as plt
    for c in curves:
        plt.loglog(c['h'],np.maximum(c['error'],1e-18),label=c['model']+' '+c['precision'])
    plt.xlabel('Perturbation h'); plt.ylabel('Absolute directional derivative error'); plt.legend(); plt.tight_layout(); plt.savefig(root/'error_curves.svg'); plt.close()
    print(json.dumps(summary,indent=2)); print(max(ad_errors),max(hv_errors))

if __name__=='__main__': run()
