/**
 * Experiment 06: certified quadratic-form approximation under iteration budgets.
 * Reproduce: node run.js > reproduced.csv
 * Synthetic SPD operator H = D + vv^T; no trained neural network.
 * All solver HVP counts include one final independently recomputed residual.
 * The analytic oracle is used for evaluation only.
 * Original arithmetic and RNG sequence retained for reproducibility.
 */
let seed=7;
function rng(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed+.5)/4294967296}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const add=(a,b,t)=>a.map((x,i)=>x+t*b[i]);
// PCG recurrence: diagonal = ones for ordinary CG, diag(H) for Jacobi PCG.
// The provisional stopping rule uses the recursive residual; the reported
// certificate uses the recomputed residual, not the provisional one.
function solve(mv,g,diag,cap,tol,alpha){
 let u=g.map(()=>0),r=g.slice(),z=r.map((x,i)=>x/diag[i]),p=z.slice(),rz=dot(r,z),calls=0;
 for(let j=0;j<cap;j++){
  if(dot(r,r)/alpha<=tol*Math.max(2*dot(g,u)-dot(u,g.map((x,i)=>x-r[i])),1e-30))break;
  let h=mv(p);calls++;let a=rz/dot(p,h);u=add(u,p,a);r=add(r,h,-a);
  if(dot(r,r)<1e-28)break;
  z=r.map((x,i)=>x/diag[i]);let next=dot(r,z);p=add(z,p,next/rz);rz=next;
 }
 // One extra product recomputes the true residual and the quadratic lower bound.
 let hu=mv(u);calls++;r=add(g,hu,-1);
 let lower=2*dot(g,u)-dot(u,hu),upper=lower+dot(r,r)/alpha;
 return {lower,upper,calls,cert:lower>0&&(upper-lower)<=tol*lower};
}
// Paired factorial design: each method and cap sees identical queries.
// Report means over 32 queries within each seed/dimension/spectral-ratio cell.
function run(){
 let rows=[];
 for(let s of [7,17,27,37,47])for(let d of [64,256])for(let cond of [100,10000]){
  seed=s;let lam=Array.from({length:d},(_,i)=>Math.pow(cond,i/(d-1)));
  // Diagonal plus rank-one update. Exact oracle via Sherman-Morrison.
  let v=lam.map(x=>Math.sqrt(x)*(2*rng()-1)/Math.sqrt(d));
  let mv=x=>{let b=dot(v,x);return x.map((a,i)=>lam[i]*a+v[i]*b)};
  let diag=lam.map((x,i)=>x+v[i]*v[i]);
  let queries=Array.from({length:32},()=>lam.map(()=>2*rng()-1));
  for(let method of ['CG','JacobiPCG'])for(let cap of [4,8,16,32,64,128]){
   let error=0,cost=0,cert=0,viol=0;
   for(let g of queries){
    let a=g.reduce((t,x,i)=>t+x*x/lam[i],0),b=g.reduce((t,x,i)=>t+x*v[i]/lam[i],0),c=v.reduce((t,x,i)=>t+x*x/lam[i],0),truth=a-b*b/(1+c);
    let z=solve(mv,g,method==='CG'?lam.map(()=>1):diag,cap,.01,1);
    error+=Math.abs(z.lower-truth)/truth;cost+=z.calls;cert+=Number(z.cert);viol+=Number(truth<z.lower-1e-9||truth>z.upper+1e-9);
   }
   rows.push([s,d,cond,method,cap,error/32,cost/32,cert/32,viol]);
  }
 }
 return rows;
}
const rows=run();
const header='seed,d,base_condition,method,iteration_cap,mean_relative_error,mean_hvp,certified_fraction,bound_violations';
console.log(header+'\n'+rows.map(r=>r.join(',')).join('\n'));
