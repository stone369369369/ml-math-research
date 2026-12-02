"""CPU pilot experiments; each seed uses a held-out test set where applicable."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from probability.numpy_models import NaiveBayes, Logistic, AttentionLM, VAE, policy_gradient, step, softmax


def nb(seed, backend='numpy'):
    rng=np.random.default_rng(seed)
    y=rng.integers(0,2,1200)
    x=(rng.random((1200,12)) < (.25+.5*y[:,None])).astype(float)
    x[:,6:]=x[:,:6]  # duplicated evidence violates conditional independence
    out={}
    for name,cols in [('duplicated',12),('deduplicated',6)]:
        m=NaiveBayes().fit(x[:800,:cols],y[:800])
        p=m.predict_proba(x[800:,:cols])
        if backend=='torch':
            from probability import torch_models as tm
            import torch
            prior,probs=tm.naive_bayes(tm.tensor(x[:800,:cols]),torch.tensor(y[:800]))
            p=tm.nb_predict(tm.tensor(x[800:,:cols]),prior,probs).numpy()
        out[name]={'accuracy':float(np.mean(p.argmax(1)==y[800:])),
                   'nll':float(-np.log(p[np.arange(400),y[800:]]).mean())}
    return out


def logistic(seed, backend='numpy'):
    rng=np.random.default_rng(seed)
    x=np.column_stack((rng.normal(size=(1000,5))*[1,1,3,8,15],np.ones(1000)))
    y=(rng.random(1000)<1/(1+np.exp(-x@np.array([1,-1,.4,.1,.1,.5])))).astype(float)
    out={}
    for name,lam in [('unregularized',0.),('ridge',.05)]:
        m=Logistic(x.shape[1]); h=[]
        for _ in range(150):
            loss,g=m.loss_grad(x[:700],y[:700],lam)
            if backend=='torch':
                from probability import torch_models as tm
                w=tm.tensor(m.w,True); objective=tm.logistic(tm.tensor(x[:700]),tm.tensor(y[:700]),w,lam)
                objective.backward(); loss,g=objective.item(),w.grad.numpy()
            m.w-=.025*g; h.append(float(loss))
        out[name]={'test_nll':float(m.loss_grad(x[700:],y[700:])[0]),
                   'condition':float(np.linalg.cond(m.hessian(x[:700],lam))), 'curve':h}
    return out


def autograd(params, objective):
    from probability import torch_models as tm
    p={n:tm.tensor(v,True) for n,v in params.items()}
    loss=objective(p); loss.backward()
    return loss.item(),{n:v.grad.numpy() for n,v in p.items()}


def lm(seed, backend='numpy'):
    rng=np.random.default_rng(seed)
    x=rng.integers(0,8,(512,7))
    # A two-step copying task rewards use of preceding positions.
    x[:,2:]=np.tile(x[:,:2],(1,4))[:,:5]
    out={}
    for name in ('attention','no_attention'):
        batches=np.random.default_rng(seed+100)
        m=AttentionLM(8,16,np.random.default_rng(seed))
        if name=='no_attention': m.params['V'][:]=0
        curve=[]
        for _ in range(180):
            idx=batches.integers(0,384,32)
            loss,g,_=m.loss_grad(x[idx,:-1],x[idx,1:])
            if backend=='torch':
                from probability import torch_models as tm
                import torch
                loss,g=autograd(m.params,lambda p:tm.lm_loss(torch.tensor(x[idx,:-1]),torch.tensor(x[idx,1:]),p))
            if name=='no_attention': g['V'][:]=0
            step(m.params,g,.2); curve.append(float(loss))
        loss,_,p=m.loss_grad(x[384:,:-1],x[384:,1:]); out[name]={'test_nll':float(loss),'perplexity':float(np.exp(loss)), 'curve':curve}
    return out


def vae(seed, backend='numpy'):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(900,2))@np.array([[2,1,0,1],[-1,0,2,1]]) + .1*rng.normal(size=(900,4))
    out={}
    for beta in (.1,1.):
        batches=np.random.default_rng(seed+100)
        m=VAE(4,2,np.random.default_rng(seed)); curve=[]
        for _ in range(250):
            batch=x[batches.integers(0,700,32)]
            eps=batches.normal(size=(32,2))
            loss,g,_,_=m.loss_grad(batch,eps,beta)
            if backend=='torch':
                from probability import torch_models as tm
                loss,g=autograd(m.params,lambda p:tm.vae(tm.tensor(batch),tm.tensor(eps),p,beta))
            step(m.params,g,.02); curve.append(float(loss))
        _,_,recon,kl=m.loss_grad(x[700:],np.random.default_rng(123).normal(size=(200,2)),beta)
        out[str(beta)]={'reconstruction':float(recon),'kl':float(kl),'curve':curve}
    return out


def rl(seed, backend='numpy'):
    out={}
    x=np.eye(3)
    reward=np.array([[.8,.3],[.3,.8],[.2,.9]])
    for method in ('REINFORCE','PPO','unclipped'):
        rng=np.random.default_rng(seed); w=np.zeros((3,2)); curve=[]; kl=[]
        for _ in range(100):
            s=rng.integers(0,3,128); xx=x[s]; p=softmax(xx@w)
            a=(rng.random(128)>p[:,0]).astype(int)
            r=(rng.random(128)<reward[s,a]).astype(float)
            adv=r-(r.sum()-r)/(len(r)-1); old=p[np.arange(len(a)),a]
            before=softmax(x@w)
            for _ in range(4):
                # Four passes over the rollout for PPO; one on-policy update for REINFORCE.
                old_prob=None if method=='REINFORCE' else old
                clip=.2 if method=='PPO' else float('inf')
                _,g=policy_gradient(w,xx,a,adv,old_prob,clip)
                if backend=='torch':
                    from probability import torch_models as tm
                    import torch
                    tw=tm.tensor(w,True)
                    loss=tm.policy(tw,tm.tensor(xx),torch.tensor(a),tm.tensor(adv),tm.tensor(old_prob) if old_prob is not None else None,clip)
                    loss.backward(); g=tw.grad.numpy()
                w-=.8*g
                if method=='REINFORCE': break
            after=softmax(x@w); curve.append(float(np.mean((after*reward).sum(1))))
            kl.append(float(np.mean((before*np.log(before/after)).sum(1))))
        out[method]={'expected_reward':curve[-1],'mean_update_kl':float(np.mean(kl)),'curve':curve}
    return out


def main():
    import torch
    torch.set_num_threads(1)
    root=Path(__file__).parent / 'results'; root.mkdir(exist_ok=True)
    results={f.__name__:[f(s) for s in (11,22,33)] for f in (nb,logistic,lm,vae,rl)}
    torch_results={f.__name__:[f(s,'torch') for s in (11,22,33)] for f in (nb,logistic,lm,vae,rl)}
    max_difference=max(float(np.max(np.abs(np.asarray(run[m][k])-np.asarray(other[m][k]))))
                       for name in results for run,other in zip(results[name],torch_results[name])
                       for m in run for k in run[m])
    (root/'backend_check.json').write_text(json.dumps({'numpy':np.__version__,'torch':torch.__version__,'max_absolute_difference':max_difference},indent=2)+'\n')
    if max_difference>1e-7: raise RuntimeError(f'Backend discrepancy: {max_difference}')
    (root/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(name,runs) in zip(axes.flat,results.items()):
        for method in runs[0]:
            if 'curve' in runs[0][method]:
                a=np.array([r[method]['curve'] for r in runs]); m=a.mean(0); sd=a.std(0)
                ax.plot(m,label=method); ax.fill_between(np.arange(len(m)),m-sd,m+sd,alpha=.15)
            else:
                a=[r[method]['nll'] for r in runs]; ax.bar(method,np.mean(a),yerr=np.std(a))
        ax.set_title(name); ax.set_ylabel('NLL' if name=='nb' else 'Expected reward' if name=='rl' else 'Training objective'); ax.legend() if name!='nb' else None
    axes.flat[-1].axis('off'); fig.tight_layout(); fig.savefig(root/'comparison.svg'); plt.close(fig)
    svg=root/'comparison.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    for name,runs in results.items():
        print(name)
        for method in runs[0]:
            print(method,{k:round(float(np.mean([r[method][k] for r in runs])),5) for k in runs[0][method] if k!='curve'})


if __name__=='__main__': main()
