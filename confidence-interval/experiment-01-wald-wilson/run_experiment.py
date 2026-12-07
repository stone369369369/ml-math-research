import numpy as np
from src.exact_coverage import evaluate

def main():
    rng=np.random.default_rng(20261207)
    print("n,p,method,exact,mc,mcse,mean_width")
    for n in [10,30,100,500]:
        for p in [.02,.1,.5]:
            counts=rng.binomial(n,p,10000)
            for name,exact,mc,mcse,width in evaluate(n,p,counts):
                print(f"{n},{p},{name},{exact:.8f},{mc:.8f},{mcse:.8f},{width:.8f}")

if __name__=="__main__":
    main()
