from .coverage_experiment import run
if __name__ == "__main__":
    for n in (10,30,100,500):
        for p in (.02,.1,.5):
            run(n,p)
