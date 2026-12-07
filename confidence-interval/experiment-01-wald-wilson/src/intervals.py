import numpy as np
from scipy.stats import norm

def intervals(k,n,alpha=.05):
    q=np.asarray(k,dtype=float)/n
    z=norm.ppf(1-alpha/2)
    d=z*np.sqrt(q*(1-q)/n)
    a=1+z*z/n
    c=(q+z*z/(2*n))/a
    s=z*np.sqrt(q*(1-q)/n+z*z/(4*n*n))/a
    return {"Wald":(q-d,q+d),"Wilson":(np.maximum(0,c-s),np.minimum(1,c+s))}
