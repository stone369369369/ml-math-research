import math
import numpy as np


class Value:
    def __init__(self, data, parents=()):
        self.data = float(data); self.grad = 0.; self.parents = parents
    @staticmethod
    def coerce(x): return x if isinstance(x, Value) else Value(x)
    def __add__(self, other):
        other = self.coerce(other); return Value(self.data+other.data, ((self,1.),(other,1.)))
    __radd__ = __add__
    def __mul__(self, other):
        other = self.coerce(other); return Value(self.data*other.data, ((self,other.data),(other,self.data)))
    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + -self.coerce(other)
    def __rsub__(self, other): return self.coerce(other) + -self
    def __pow__(self, p): return Value(self.data**p, ((self,p*self.data**(p-1)),))
    def tanh(self):
        z = math.tanh(self.data); return Value(z, ((self,1-z*z),))
    def backward(self):
        topo, seen = [], set()
        def visit(node):
            if node in seen: return
            seen.add(node)
            for p,_ in node.parents: visit(p)
            topo.append(node)
        visit(self)
        for node in topo: node.grad = 0.
        self.grad = 1.
        for node in reversed(topo):
            for parent, derivative in node.parents: parent.grad += node.grad*derivative


def fn(x,y): return (x*y+x).tanh()+(x-y)**2


def run(plt,out):
    rng = np.random.default_rng(42)
    points = rng.normal(size=(100,2)); errors=[]; exact=[]; numerical=[]
    def scalar(x,y): return np.tanh(x*y+x)+(x-y)**2
    for a,b in points:
        x,y=Value(a),Value(b); z=fn(x,y); z.backward()
        eps=1e-5
        g=np.array([(scalar(a+eps,b)-scalar(a-eps,b))/(2*eps),(scalar(a,b+eps)-scalar(a,b-eps))/(2*eps)])
        ad=np.array([x.grad,y.grad]); errors.append(np.max(np.abs(g-ad))); exact.extend(ad); numerical.extend(g)
    fig,ax=plt.subplots(1,2,figsize=(9,4)); ax[0].scatter(exact,numerical,s=10); ax[0].set(xlabel='automatic gradient',ylabel='finite difference',title='Gradient agreement'); ax[1].hist(np.log10(np.maximum(errors,1e-16)),bins=20); ax[1].set(xlabel='log10 max absolute error',title='100 seeded points'); fig.tight_layout(); fig.savefig(out/'autodiff.png',dpi=160); plt.close(fig)
    return {'points':len(points),'max_abs_error':float(max(errors)),'median_abs_error':float(np.median(errors))}
