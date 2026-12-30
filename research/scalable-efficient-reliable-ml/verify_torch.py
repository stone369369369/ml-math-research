"""Independent autograd checks. Run with PyTorch installed; float64, CPU."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from experiment import ALPHA, dataset, grad, hvp, features, aggregate

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def tensor(x, requires_grad=False):
    return torch.tensor(x, dtype=torch.float64, requires_grad=requires_grad)


def torch_attention(tokens, Q, K, V):
    q, k, v = tokens @ Q, tokens @ K, tokens @ V
    a = torch.softmax(q @ k.transpose(-1,-2) / q.shape[-1]**0.5, dim=-1)
    pooled = (tokens+a@v).mean(dim=1)
    scale = tensor(np.geomspace(.15,2.,pooled.shape[-1]))
    return torch.cat((pooled*scale,torch.ones(len(tokens),1,dtype=pooled.dtype)),dim=1)


def derivatives(X,y,w,v):
    X,y,w,v = tensor(X),tensor(y),tensor(w,True),tensor(v)
    loss = F.binary_cross_entropy_with_logits(X@w,y)+ALPHA*(w@w)/2
    g, = torch.autograd.grad(loss,w,create_graph=True)
    H_v, = torch.autograd.grad(g@v,w)
    return g.detach().numpy(),H_v.detach().numpy()


def main():
    rng=np.random.default_rng(15)
    tokens=rng.normal(size=(8,6,12))
    Q,K,V=[rng.normal(size=(12,12))/np.sqrt(12) for _ in range(3)]
    expected=features(tokens,Q,K,V)
    actual=torch_attention(*map(tensor,(tokens,Q,K,V))).detach().numpy()
    errors={'attention_feature':float(np.max(abs(actual-expected)))}
    parts=dataset(11)[:3]
    X=np.concatenate([x for x,_ in parts]); y=np.concatenate([y for _,y in parts])
    w=rng.normal(size=X.shape[1]); v=rng.normal(size=w.size)
    g,h=derivatives(X,y,w,v)
    local=[derivatives(x,y,w,v) for x,y in parts]
    weights=np.array([len(x) for x,_ in parts])/len(X)
    errors.update(gradient=float(np.linalg.norm(g-grad(X,y,w))),
                  hvp=float(np.linalg.norm(h-hvp(X,w,v))),
                  shard_gradient=float(np.linalg.norm(weights@np.stack([a for a,_ in local])-g)),
                  shard_hvp=float(np.linalg.norm(weights@np.stack([b for _,b in local])-h)),
                  shard_numpy_hvp=float(np.linalg.norm(h-aggregate(parts,w,v))))
    # Distinct extension: differentiate through the attention projections
    # (not just the head); compare the full parameter HVP against central FD.
    flat=np.concatenate([Q.ravel(),K.ravel(),V.ravel(),w])
    direction=rng.normal(size=flat.size); direction/=np.linalg.norm(direction)
    inputs=tensor(tokens); labels=tensor(rng.binomial(1,.5,size=len(tokens)))
    def end_to_end_gradient(a, create_graph=False):
        a=tensor(a,True)
        projections=[a[j*144:(j+1)*144].reshape(12,12) for j in range(3)]
        logits=torch_attention(inputs,*projections)@a[432:]
        loss=F.binary_cross_entropy_with_logits(logits,labels)+ALPHA*(a@a)/2
        g,=torch.autograd.grad(loss,a,create_graph=create_graph)
        return a,g
    a,g=end_to_end_gradient(flat,True)
    hv,=torch.autograd.grad(g@tensor(direction),a)
    eps=1e-5
    gplus=end_to_end_gradient(flat+eps*direction)[1].detach().numpy()
    gminus=end_to_end_gradient(flat-eps*direction)[1].detach().numpy()
    errors['end_to_end_attention_hvp_fd']=float(np.linalg.norm(hv.detach().numpy()-(gplus-gminus)/(2*eps)))
    assert max(v for k,v in errors.items() if k!='end_to_end_attention_hvp_fd') < 1e-10,errors
    assert errors['end_to_end_attention_hvp_fd'] < 1e-7,errors
    result={'status':'executed PyTorch verification','torch_version':torch.__version__,'errors':errors}
    (Path(__file__).parent/'torch_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
