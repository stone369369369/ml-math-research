import numpy as np


def loss_grad_hessian(theta, x, y):
    # A one-hidden-unit tanh network: prediction = v*tanh(w*x).
    w,v=theta; a=np.tanh(w*x); d=x*(1-a*a); dd=-2*x*x*a*(1-a*a)
    r=v*a-y; J=np.column_stack([v*d,a]); g=J.T@r/len(x)
    H=J.T@J/len(x)+np.array([[np.mean(r*v*dd),np.mean(r*d)],[np.mean(r*d),0.]])
    return np.mean(r*r)/2,g,H


def run(plt,out):
    x=np.linspace(-2,2,81); y=1.5*np.tanh(1.2*x)
    grid=np.linspace(-2.5,2.5,101); Z=np.array([[loss_grad_hessian([w,v],x,y)[0] for w in grid] for v in grid]); theta=np.array([.15,.2]); trace=[theta.copy()]; eigs=[]
    for _ in range(150):
        _,g,H=loss_grad_hessian(theta,x,y); eigs.append(np.linalg.eigvalsh(H)); theta-=.08*g; trace.append(theta.copy())
    trace=np.array(trace); eigs=np.array(eigs); fig,ax=plt.subplots(1,2,figsize=(10,4)); c=ax[0].contourf(grid,grid,np.log10(Z+1e-5),levels=30); fig.colorbar(c,ax=ax[0],label='log10 half MSE'); ax[0].plot(*trace.T,color='white'); ax[0].set(xlabel='w',ylabel='v',title='Loss landscape + GD trajectory'); ax[1].plot(eigs[:,0],label='min eigenvalue'); ax[1].plot(eigs[:,1],label='max eigenvalue'); ax[1].axhline(0,color='black',lw=.7); ax[1].legend(); ax[1].set(xlabel='iteration',title='Hessian spectrum'); fig.tight_layout(); fig.savefig(out/'hessian.png',dpi=160); plt.close(fig)
    L,g,H=loss_grad_hessian(theta,x,y); eps=1e-5; Hnum=np.column_stack([(loss_grad_hessian(theta+eps*v,x,y)[1]-loss_grad_hessian(theta-eps*v,x,y)[1])/(2*eps) for v in np.eye(2)])
    return {'initial_loss':loss_grad_hessian(trace[0],x,y)[0],'final_loss':L,'final_parameters':theta.tolist(),'origin_eigenvalues':np.linalg.eigvalsh(loss_grad_hessian([0,0],x,y)[2]).tolist(),'final_eigenvalues':np.linalg.eigvalsh(H).tolist(),'hessian_check_max_error':float(np.max(np.abs(H-Hnum)))}
