from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from projects import regression, optimizers, autodiff, jacobian, hessian

ROOT=Path(__file__).resolve().parent


def main():
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    results={}
    for module in [regression,optimizers,autodiff,jacobian,hessian]:
        name=module.__name__.split('.')[-1]
        results[name]=module.run(plt,out)
        print('Completed:',name)
    (out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    from make_reports import write_reports
    write_reports(ROOT,results)


if __name__=='__main__': main()
