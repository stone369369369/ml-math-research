// Node.js 18+. Controlled exact-spectrum experiment; no neural training.
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296;};}
function run(){
const rows=[];
for(const seed of [11,22,33,44,55]) for(const regime of ['diffuse','heterogeneous']) {
const random=rng(seed), d=128, alpha=2;
const lam=Array.from({length:d},(_,i)=>i<8?80-i*5:regime==='diffuse'?6:0.2+14*(d-i)/(d-8));
const queries=(n,shift=false)=>Array.from({length:n},()=>lam.map((_,i)=>(2*random()-1)*(shift&&i>95?5:1)));
const cal=queries(48), val=queries(48), test=queries(128), shifted=queries(128,true);
const ref=q=>q.reduce((s,x,i)=>s+x*x/(alpha+lam[i]),0);
const parts=(q,k)=>[q.slice(0,k).reduce((s,x,i)=>s+x*x/(alpha+lam[i]),0),q.slice(k).reduce((s,x)=>s+x*x,0)];
const err=(qs,k,c)=>qs.reduce((s,q)=>{const [h,b]=parts(q,k);return s+Math.abs(h+c*b-ref(q))/ref(q)},0)/qs.length;
const fit=k=>{let num=0,den=0;for(const q of cal){const [h,b]=parts(q,k),r=ref(q);num+=b*(r-h)/(r*r);den+=b*b/(r*r);}return Math.max(1/(alpha+lam[k]),Math.min(1/alpha,num/den));};
let selected;
for(const k of [4,8,16,32,64]){const c=fit(k),e=err(val,k,c);selected={k,c,e};if(e<=.05)break;}
const {k,c,e}=selected;
for(const [method,tail] of [['prior',1/alpha],['trace',1/(alpha+lam.slice(k).reduce((a,b)=>a+b,0)/(d-k))],['query',c]])rows.push({seed,regime,method,k,tail,tau:1/tail-alpha,validation:err(val,k,tail),test:err(test,k,tail),shifted:err(shifted,k,tail),target_met:e<=.05});
if(regime==='diffuse'&&k>=8&&err(test,k,c)>1e-10)throw Error('isotropic tail recovery');
}
return rows;
}
console.log(JSON.stringify(run(),null,2));