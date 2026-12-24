"""Recompute worked numerical examples in README section 5.1 without altering original results."""
import csv
import json
from pathlib import Path
import numpy as np
import experiment as ex

OUT = Path(__file__).resolve().parent / "results"

def load(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))

def find(rows, **keys):
    matches = [r for r in rows if all(r[k] == str(v) for k,v in keys.items())]
    assert len(matches)==1, (keys,len(matches))
    return matches[0]

def check(actual, expected, *, atol=1e-12, rtol=1e-10):
    np.testing.assert_allclose(actual, float(expected), atol=atol, rtol=rtol)

def main():
    scalar, chains, runs, layers, summary, contrasts = [
        load(name) for name in ("scalar_precision.csv","scalar_chain.csv","training_runs.csv",
        "layer_diagnostics.csv","summary.csv","paired_ablation.csv")]
    tau=.01
    zcrit=np.log((1+np.sqrt(1-4*tau))/(1-np.sqrt(1-4*tau)))
    check(ex.slope(zcrit),tau)
    p32=next(r for r in ex.scalar() if r["z"]==20 and r["dtype"]=="float32")
    old=find(scalar,z=20,dtype="float32")
    for k in ("sigmoid","reference_slope","product_slope","stable_slope","product_relative_error","stable_relative_error"):
        check(p32[k],old[k])
    h=1e-5
    z=5.
    pplus=float(ex.sigmoid(z+h));pminus=float(ex.sigmoid(z-h))
    dplus=float(ex.slope(z+h));dminus=float(ex.slope(z-h))
    fd=(pplus-pminus)/(2*h); fd2=(dplus-dminus)/(2*h)
    d=float(ex.slope(z)); d2=d*(1-2*float(ex.sigmoid(z)))
    assert abs(fd-d)<1e-9 and abs(fd2-d2)<1e-9
    # Replicate the test() initialization, and independently perturb one parameter.
    rng=np.random.default_rng(9)
    xx=rng.normal(size=(5,3));yy=np.array([[0],[1],[1],[0],[1]],float)
    ww=[rng.normal(size=s)*.3 for s in [(3,3),(3,3),(3,1)]]
    bb=[rng.normal(size=(1,a.shape[1]))*.2 for a in ww]
    dw,db,*_=ex.gradient(xx,yy,ww,bb,"sigmoid")
    oldw=float(ww[0][0,0])
    ww[0][0,0]=oldw+h; plus=float(ex.objective(ex.forward(xx,ww,bb,"sigmoid")[-1],yy))
    ww[0][0,0]=oldw-h; minus=float(ex.objective(ex.forward(xx,ww,bb,"sigmoid")[-1],yy))
    ww[0][0,0]=oldw
    fdw=(plus-minus)/(2*h)
    tiny_manual=float(dw[0][0,0])
    assert abs(fdw-tiny_manual)<1e-9
    tests=ex.test()
    # Check chain with fixed biases, including an actual product of local slopes.
    x0=1.; a=4.; zstar=5.; pstar=float(ex.sigmoid(zstar))
    bs=[zstar-a*x0]+[zstar-a*pstar]*7
    hh=x0; product=1.; zs=[]
    for b in bs:
        zz=a*hh+b; zs.append(zz); product*=a*ex.slope(zz); hh=float(ex.sigmoid(zz))
    np.testing.assert_allclose(zs,zstar)
    chain=find(chains,z=5,gain=4,depth=8)
    check(product,chain["gradient_ratio"],atol=0)
    # Recreate stored train data, matched initialization and one actual SGD update.
    seed=11;depth=2
    x,y,xt,yt=ex.data(seed)
    rng=np.random.default_rng(seed)
    allx=rng.normal(size=(512,16)); traw=rng.normal(size=16)
    teacher_norm=float(np.linalg.norm(traw)); v=traw/teacher_norm
    np.testing.assert_array_equal(x,allx[:256]);np.testing.assert_array_equal(y[:,0],(allx[:256]@v>0))
    w,b=ex.init(seed,depth,1,0);w4,b4=ex.init(seed,depth,4,5)
    np.testing.assert_array_equal(w4[0],4*w[0]);np.testing.assert_array_equal(w4[-1],w[-1])
    hs,zs,ds,t=ex.forward(x,w,b,"sigmoid")
    d3=np.where(y==1,-ex.sigmoid(-t),ex.sigmoid(t))/len(x)
    d2batch=(d3@w[2].T)*ds[1]
    entering=d2batch@w[1].T
    d1=entering*ds[0]
    dw,db,*_=ex.gradient(x,y,w,b,"sigmoid")
    np.testing.assert_allclose(dw[0],x.T@d1)
    wnext=[wk-ex.LR*gk for wk,gk in zip(w,dw)]
    bnext=[bk-ex.LR*gk for bk,gk in zip(b,db)]
    row0=find(runs,seed=seed,depth=depth,gain=1,bias=0,activation="sigmoid",step=0)
    row1=find(runs,seed=seed,depth=depth,gain=1,bias=0,activation="sigmoid",step=1)
    train0=float(ex.objective(t,y)); train1=float(ex.objective(ex.forward(x,wnext,bnext,"sigmoid")[-1],y))
    ttest=ex.forward(xt,w,b,"sigmoid")[-1]
    testloss=float(ex.objective(ttest,yt)); correct=int(np.sum((ttest>=0)==yt))
    g1=float(np.linalg.norm(dw[0]));g2=float(np.linalg.norm(dw[1]))
    check(train0,row0["train_loss"]);check(train1,row1["train_loss"])
    check(g1,row0["first_grad_norm"]); check(g1/g2,row0["gradient_ratio"])
    check(testloss,row0["test_loss"]); check(correct/256,row0["test_accuracy"])
    l1=find(layers,seed=seed,depth=depth,gain=1,bias=0,activation="sigmoid",step=0,layer=1)
    for k,value in dict(z_mean=np.mean(zs[0]),z_rms=np.sqrt(np.mean(zs[0]**2)),slope_mean=np.mean(ds[0]),
                        small_slope_fraction=np.mean(ds[0]<.01),weight_grad_norm=g1).items():
        check(value,l1[k])
    l16=find(runs,seed=seed,depth=16,gain=1,bias=5,activation="sigmoid",step=0)
    w16,b16=ex.init(seed,16,1,5)
    slopes16=ex.forward(x,w16,b16,"sigmoid")[2]
    count16=int(np.sum(np.stack(slopes16)<.01))
    check(count16/(256*16*16),l16["small_slope_fraction"])
    # Paired seed-wise actual low-slope results, depth 16 at initialization.
    cells=[]; inter=[]
    for s in ex.SEEDS:
        vals=[float(find(runs,seed=s,depth=16,activation="sigmoid",gain=g,bias=bb,step=0)["small_slope_fraction"]) for g,bb in [(1,0),(4,0),(1,5),(4,5)]]
        interaction=vals[3]-vals[1]-vals[2]+vals[0]
        inter.append(interaction);cells.append({"seed":s,"a":vals[0],"b":vals[1],"c":vals[2],"d":vals[3],"interaction":interaction})
    iv=np.array(inter); mr=float(iv.mean());sd=float(iv.std(ddof=1))
    contrast=find(contrasts,depth=16,step=0,metric="small_slope_fraction",contrast="gain_bias_interaction")
    check(mr,contrast["mean"]);check(sd,contrast["sd"])
    finalacc=[float(find(runs,seed=s,depth=16,activation="sigmoid",gain=1,bias=0,step=150)["test_accuracy"]) for s in ex.SEEDS]
    sr=find(summary,activation="sigmoid",depth=16,gain=1,bias=0,step=150)
    check(np.mean(finalacc),sr["test_accuracy_mean"]);check(np.std(finalacc,ddof=1),sr["test_accuracy_sd"])
    check(np.median(finalacc),sr["test_accuracy_median"])
    assert len(scalar)==27 and len(chains)==90 and len(runs)==375 and len(layers)==3250 and len(summary)==75 and len(contrasts)==72
    def f(v): return float(v)
    result={
        "status":"PASS",
        "step_1":{"threshold":tau,"boundary":f(zcrit),"grid_rows":len(scalar)},
        "step_2":p32,
        "step_3":{"z":z,"h":h,"p_plus":pplus,"p_minus":pminus,"slope_plus":dplus,"slope_minus":dminus,
                  "first_fd":fd,"first_exact":d,"second_fd":fd2,"second_exact":d2,
                  "tiny_weight":oldw,"loss_plus":plus,"loss_minus":minus,"tiny_weight_fd":fdw,
                  "tiny_weight_manual":tiny_manual,
                  "all_tests":tests},
        "step_4":{"a":a,"zstar":zstar,"x0":x0,"pstar":pstar,"bias_first":bs[0],"bias_later":bs[1],
                  "local_factor":f(a*ex.slope(zstar)),"ratio_L8":f(product),"log10_ratio":f(np.log10(product))},
        "step_5":{"seed":seed,"teacher_raw_norm":teacher_norm,"x0_first4":x[0,:4].tolist(),
                  "v_first4":v[:4].tolist(),"dot_first4":f(x[0,:4]@v[:4]),"dot_last12":f(x[0,4:]@v[4:]),
                  "margin":f(x[0]@v),"label":f(y[0,0]),"train_positive":int(y.sum()),"test_positive":int(yt.sum())},
        "step_6":{"w_base00":f(w[0][0,0]),"w_gain4_00":f(w4[0][0,0]),"w_readout00":f(w[2][0,0]),
                  "z_initial_00":f(zs[0][0,0]),"z_bias5_same_gain_00":f(zs[0][0,0]+5),
                  "z_gain4_bias5_00":f(x[0]@w4[0][:,0]+5)},
        "step_7":{"z1_00":f(zs[0][0,0]),"z1_first4_dot":f(x[0,:4]@w[0][:4,0]),
                  "z1_last12_dot":f(x[0,4:]@w[0][4:,0]),"h1_00":f(hs[1][0,0]),"d1_00":f(ds[0][0,0]),
                  "z2_00":f(zs[1][0,0]),"z2_first4_dot":f(hs[1][0,:4]@w[1][:4,0]),"z2_last12_dot":f(hs[1][0,4:]@w[1][4:,0]),"h2_00":f(hs[2][0,0]),"d2_00":f(ds[1][0,0]),
                  "logit_0":f(t[0,0]),"logit_first4_dot":f(hs[2][0,:4]@w[2][:4,0]),"logit_last12_dot":f(hs[2][0,4:]@w[2][4:,0]),"probability_0":f(ex.sigmoid(t[0,0])),"label_0":f(y[0,0]),
                  "loss_0":f(np.logaddexp(0,(1-2*y[0,0])*t[0,0])),"delta3_0":f(d3[0,0]),
                  "delta2_00":f(d2batch[0,0]),"delta1_before_gate_00":f(entering[0,0]),"delta1_before_gate_first4":f(d2batch[0,:4]@w[1][0,:4]),"delta1_before_gate_last12":f(d2batch[0,4:]@w[1][0,4:]),"delta1_00":f(d1[0,0]),
                  "first_sample_weight00_contribution":f(x[0,0]*d1[0,0]),
                  "rest255_weight00_contribution":f(x[1:,0]@d1[1:,0]),"batch_weight00_grad":f(dw[0][0,0]),
                  "weight00_old":f(w[0][0,0]),"weight00_new":f(wnext[0][0,0]),
                  "bias00_grad":f(db[0][0,0]),"bias00_new":f(bnext[0][0,0]),
                  "train_loss_step0":train0,"train_loss_step1":train1},
        "step_8":{"layer_elements":int(zs[0].size),"z_sum":f(zs[0].sum()),"z_squared_sum":f(np.sum(zs[0]**2)),
                  "slope_sum":f(ds[0].sum()),"small_count":int(np.sum(ds[0]<.01)),
                  "z_mean":f(zs[0].mean()),"z_rms":f(np.sqrt(np.mean(zs[0]**2))),"slope_mean":f(ds[0].mean()),
                  "G1_squared":f(np.sum(dw[0]**2)),"G1":g1,"G2":g2,"ratio":g1/g2,
                  "depth16_gain1_bias5_small_count_seed11":count16,
                  "depth16_gain1_bias5_total":256*16*16,"test_correct":correct,"test_loss":testloss},
        "step_9":{"cells":cells,"interaction_mean":mr,"interaction_sd":sd,"interaction_median":f(np.median(iv)),
                  "interaction_squared_deviation_sum":f(np.sum((iv-mr)**2)),"finalacc":finalacc,
                  "finalacc_mean":f(np.mean(finalacc)),"finalacc_sd":f(np.std(finalacc,ddof=1)),
                  "finalacc_median":f(np.median(finalacc))},
        "step_10":{"rows":{"scalar":len(scalar),"chain":len(chains),"training":len(runs),"layer":len(layers),"summary":len(summary),"contrast":len(contrasts)},
                   "figure_point_depth16_gain1_bias0":{"initial_G1_median":f(find(summary,activation="sigmoid",depth=16,gain=1,bias=0,step=0)["first_grad_norm_median"]),
                       "final_accuracy_percent":100*f(sr["test_accuracy_mean"]),"accuracy_sd_percentage_points":100*f(sr["test_accuracy_sd"])}}
    }
    (OUT/"methodology_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
