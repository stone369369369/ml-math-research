from .feature_correlation import run
if __name__=="__main__":
    for n in (50,200,1000):
        for rho in (0,.9):
            run(rho,n=n)
