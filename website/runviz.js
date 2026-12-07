/* Central viewer: the run browser's Network and Timeline views for the featured runs.
   Reads the network files listed in featured.json (copied into featured/ by scripts/data/build_site_runs.py). If those files are missing, it draws a labelled simulated preview instead. */
{
const $=id=>document.getElementById(id);
const root=$('rv');
if(root){
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
const S={runs:[],view:'net',colour:'shard',t:0,T:1,playing:false,timer:0,show:0};
const SLOTS=['s1','s2','s3','s4','s5','s6','s7','s8'];

/* ---------- colour ---------- */
function rgb(s){const m=s.match(/[\d.]+/g)||[0,0,0];return m.slice(0,3).map(Number)}
function mix(a,b,f){const A=rgb(a),B=rgb(b);return `rgb(${A.map((v,i)=>Math.round(v+(B[i]-v)*f)).join(',')})`}
function colourOf(side,v){
 const c=Theme.c;
 if(!side||v===null||v===undefined)return c.ink3;
 if(side.type==='num'){return v<0.5?mix(c.wrong,c.ink3,v/0.5):mix(c.ink3,c.accent,(v-0.5)/0.5)}
 if(side.status){const k=side.cats[v];return k==='right'?c.accent:k==='wrong'?c.wrong:c.ink3}
 return v<SLOTS.length?c[SLOTS[v]]:c.ink3;
}
const colouring=(g,key)=>(g.colourings||[]).find(x=>x.key===key)||null;

/* ---------- per-run precomputation ---------- */
function prep(g){
 const m=g.messages,M=m.id.length,n=g.n;
 const cit=Array.from({length:M},()=>[]);m.refs.forEach((rs,i)=>rs.forEach(j=>cit[j].push(i)));
 // final agent-to-agent weights for the layout
 const W=new Map();
 for(let i=0;i<M;i++){const a=m.author[i];for(const j of m.refs[i]){const b=m.author[j];if(a===b)continue;const k=a<b?a*1e4+b:b*1e4+a;W.set(k,(W.get(k)||0)+1)}}
 g._cit=cit;g._W=W;g._pos=layout(n,W);
 return g;
}
function layout(n,W){ // Fruchterman-Reingold on the final graph, fixed for the replay
 let s=12345;const r=()=>(s=s*16807%2147483647)/2147483647;
 const P=Array.from({length:n},(_,i)=>({x:Math.cos(i/n*6.283)*0.4+r()*0.05,y:Math.sin(i/n*6.283)*0.4+r()*0.05}));
 const E=[...W.entries()].map(([k,w])=>[Math.floor(k/1e4),k%1e4,Math.log1p(w)]);
 const k=Math.sqrt(1/Math.max(n,1))*0.9;let temp=0.1;
 for(let it=0;it<350;it++){
  const D=P.map(()=>({x:0,y:0}));
  for(let a=0;a<n;a++)for(let b=a+1;b<n;b++){let dx=P[a].x-P[b].x,dy=P[a].y-P[b].y,d=Math.hypot(dx,dy)||1e-4;const f=k*k/d;dx/=d;dy/=d;D[a].x+=dx*f;D[a].y+=dy*f;D[b].x-=dx*f;D[b].y-=dy*f}
  for(const[a,b,w]of E){let dx=P[a].x-P[b].x,dy=P[a].y-P[b].y,d=Math.hypot(dx,dy)||1e-4;const f=d*d/k*w*0.35;dx/=d;dy/=d;D[a].x-=dx*f;D[a].y-=dy*f;D[b].x+=dx*f;D[b].y+=dy*f}
  for(let a=0;a<n;a++){D[a].x-=P[a].x*0.6;D[a].y-=P[a].y*0.6;const d=Math.hypot(D[a].x,D[a].y)||1e-4,lim=Math.min(d,temp);P[a].x+=D[a].x/d*lim;P[a].y+=D[a].y/d*lim}
  temp*=0.985;
 }
 const deg=new Array(n).fill(0);for(const[a,b]of E){deg[a]++;deg[b]++}
 const core=P.filter((p,i)=>deg[i]>0),Q=core.length?core:P;
 let x0=1/0,x1=-1/0,y0=1/0,y1=-1/0;for(const p of Q){x0=Math.min(x0,p.x);x1=Math.max(x1,p.x);y0=Math.min(y0,p.y);y1=Math.max(y1,p.y)}
 const cl=v=>Math.max(0,Math.min(1,v));
 return P.map(p=>({x:cl((p.x-x0)/((x1-x0)||1)),y:cl((p.y-y0)/((y1-y0)||1))}));
}

/* ---------- drawing ---------- */
function sizeCanvas(cv){const d=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;if(cv.width!==Math.round(w*d)||cv.height!==Math.round(h*d)){cv.width=Math.round(w*d);cv.height=Math.round(h*d)}const x=cv.getContext('2d');x.setTransform(d,0,0,d,0,0);return[x,w,h]}
function draw(R){
 const g=R.g,[x,w,h]=sizeCanvas(R.cv),c=Theme.c,t=S.t,m=g.messages,M=m.id.length;
 x.clearRect(0,0,w,h);R.hits=[];
 const col=colouring(g,S.colour);
 const cnt=new Int32Array(M),recv=new Int32Array(g.n),msgs=new Int32Array(g.n),E=new Map();
 for(let i=0;i<M;i++){if(m.step[i]>t)continue;const a=m.author[i];msgs[a]++;for(const j of m.refs[i]){cnt[j]++;const b=m.author[j];if(a===b)continue;recv[b]++;const k=a*1e4+b;E.set(k,(E.get(k)||0)+1)}}
 if(S.view==='net'){
  const pad=22,X=p=>pad+p.x*(w-2*pad),Y=p=>pad+p.y*(h-2*pad);let mx=1;for(const v of E.values())mx=Math.max(mx,v);
  x.lineCap='round';
  for(const[k,v]of E){const a=Math.floor(k/1e4),b=k%1e4,A=g._pos[a],B=g._pos[b];x.globalAlpha=0.05+0.45*v/mx;x.strokeStyle=c.ink2;x.lineWidth=0.5+2.4*v/mx;x.beginPath();x.moveTo(X(A),Y(A));x.lineTo(X(B),Y(B));x.stroke()}
  x.globalAlpha=1;
  const side=col&&col.agent;
  const order=[...Array(g.n).keys()].sort((a,b)=>recv[a]-recv[b]);
  for(const a of order){const p=g._pos[a],px=X(p),py=Y(p),r=Math.min(3.5+1.5*Math.sqrt(recv[a]),26);
   x.beginPath();x.arc(px,py,r,0,7);
   const fill=colourOf(side,side?side.values[a]:null);
   if(!msgs[a]){x.strokeStyle=fill;x.lineWidth=1.5;x.stroke()}else{x.fillStyle=fill;x.fill();x.strokeStyle=c.bg;x.lineWidth=1.5;x.stroke()}
   R.hits.push([px,py,r+3,`Agent ${a}${side&&side.values[a]!=null?', '+(side.type==='num'?Math.round(100*side.values[a])+'% of its judged messages right':side.cats[side.values[a]]):''}: ${msgs[a]} messages, cited ${recv[a]} times by other agents`]);
  }
 }else{
  const L=8,Rr=8,Tp=8,B=8,side=col&&col.message,aside=col&&col.agent;
  const rows=[...Array(g.n).keys()];
  if(aside&&aside.type==='cat')rows.sort((a,b)=>((aside.values[a]??99)-(aside.values[b]??99))||a-b);
  const rowOf=new Int32Array(g.n);rows.forEach((a,i)=>rowOf[a]=i);
  const X=s=>L+(s/Math.max(1,S.T))*(w-L-Rr),Y=a=>Tp+(rowOf[a]+0.5)/g.n*(h-Tp-B);
  x.strokeStyle=c.ink2;x.lineWidth=0.6;x.globalAlpha=0.16;x.beginPath();
  for(let i=0;i<M;i++){if(m.step[i]>t)continue;const xi=X(m.step[i]),yi=Y(m.author[i]);for(const j of m.refs[i]){x.moveTo(xi,yi);x.lineTo(X(m.step[j]),Y(m.author[j]))}}
  x.stroke();x.globalAlpha=1;
  const idx=[];for(let i=0;i<M;i++)if(m.step[i]<=t)idx.push(i);idx.sort((a,b)=>cnt[a]-cnt[b]);
  for(const i of idx){const r=Math.min(1.5+1.1*Math.sqrt(cnt[i]),13),px=X(m.step[i]),py=Y(m.author[i]),v=side?side.values[i]:null;
   x.beginPath();x.arc(px,py,r,0,7);x.fillStyle=colourOf(side,v);x.globalAlpha=v==null&&side?0.45:0.95;x.fill();
   if(r>4){x.globalAlpha=1;x.strokeStyle=c.bg;x.lineWidth=1;x.stroke()}
   if(cnt[i]>0||r>2)R.hits.push([px,py,Math.max(r,3)+2,`Agent ${m.author[i]}, step ${m.step[i]}${v!=null&&side?' ('+side.cats[v]+')':''}, cited ${cnt[i]} times: ${(m.sub_task[i]||m.artifact[i]||'').replace(/\s+/g,' ').slice(0,140)}`]);
  }
  x.globalAlpha=1;
 }
}
function drawAll(){for(const R of S.runs)draw(R);$('rv-step').textContent=`step ${S.t} of ${S.T}`;$('rv-slider').value=S.t}

/* ---------- legend and facts ---------- */
function legend(){
 const g=S.runs[0]&&S.runs[0].g;if(!g)return;const col=colouring(g,S.colour);const side=col&&(S.view==='net'?col.agent:col.message);const c=Theme.c;let h='';
 if(!side){h='<span>Colour: none for this view</span>'}
 else if(side.type==='num'){h=`<span>Share of an agent's checked messages that are right: 0%<span class="ramp" style="background:linear-gradient(90deg,${c.wrong},${c.ink3},${c.accent})"></span>100%</span>`}
 else{const cats=new Set();for(const R of S.runs){const cc=colouring(R.g,S.colour);const sd=cc&&(S.view==='net'?cc.agent:cc.message);if(sd)sd.cats.forEach(k=>cats.add(k))}
  const list=[...cats];h=list.slice(0,8).map((k,i)=>`<span><i style="background:${colourOf(side,side.cats.indexOf(k)>=0?side.cats.indexOf(k):i)}"></i>${k.replace(/_/g,' ')}</span>`).join('')+(list.length>8?'<span><i style="background:var(--ink3)"></i>other</span>':'')}
 if(side.status)h+='<span><i style="background:var(--ink3)"></i>no checkable claim</span>';
 h+=S.view==='net'?'<span>Dot size: citations from other agents</span><span>Hollow: has not published yet</span>':'<span>Rows: agents. Left to right: time</span><span>Dot size: times cited</span>';
 $('rv-legend').innerHTML=h;
 for(const b of root.querySelectorAll('[data-colour]')){const cc=colouring(g,b.dataset.colour);const sd=cc&&(S.view==='net'?cc.agent:cc.message);b.disabled=!sd||!sd.values.some(v=>v!=null);b.setAttribute('aria-pressed',String(b.dataset.colour===S.colour))}
}
function facts(R){
 const f=Object.fromEntries(R.g.facts||[]);const pick=[['Pairs found (swarm)','pairs found'],['… to another agent','citations between agents'],['Messages','messages']];
 R.el.querySelector('.rv-facts').innerHTML=pick.filter(([k])=>f[k]).map(([k,l])=>`<span><b>${String(f[k]).replace(/ of \d+$/,'')}</b> ${l}</span>`).join('');
}

/* ---------- controls ---------- */
function setView(v){S.view=v;for(const b of root.querySelectorAll('[data-view]'))b.setAttribute('aria-pressed',String(b.dataset.view===v));
 const g=S.runs[0].g,cc=colouring(g,S.colour),sd=cc&&(v==='net'?cc.agent:cc.message);if(!sd||!sd.values.some(x=>x!=null))S.colour=(g.colourings||[]).find(c=>(v==='net'?c.agent:c.message).values.some(x=>x!=null))?.key||S.colour;
 legend();drawAll()}
function stop(){S.playing=false;clearInterval(S.timer);$('rv-play').textContent=S.t>=S.T?'Replay':'Play'}
function play(){if(S.playing){stop();return}if(S.t>=S.T)S.t=0;S.playing=true;$('rv-play').textContent='Pause';const inc=Math.max(1,Math.round(S.T/180));
 S.timer=setInterval(()=>{S.t=Math.min(S.T,S.t+inc);drawAll();if(S.t>=S.T)stop()},60)}
root.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
root.querySelectorAll('[data-colour]').forEach(b=>b.onclick=()=>{S.colour=b.dataset.colour;legend();drawAll()});
root.querySelectorAll('[data-show]').forEach(b=>b.onclick=()=>{S.show=+b.dataset.show;root.querySelectorAll('[data-show]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));S.runs.forEach((R,i)=>R.el.classList.toggle('on',i===S.show));drawAll()});
$('rv-play').onclick=play;
$('rv-slider').oninput=e=>{stop();S.t=+e.target.value;drawAll()};

/* ---------- hover ---------- */
function hover(R,e){const r=R.cv.getBoundingClientRect(),px=e.clientX-r.left,py=e.clientY-r.top;let best=null,bd=1e9;for(const h of R.hits){const d=Math.hypot(h[0]-px,h[1]-py);if(d<h[2]&&d<bd){bd=d;best=h}}showTip(best?best[3]:'',e.clientX,e.clientY)}

/* ---------- simulated preview (only when the exported runs are missing) ---------- */
function simRun(within,refRate,repRight,seed){
 let s=seed;const r=()=>(s=s*16807%2147483647)/2147483647;
 const n=64,SH=8,T=200,author=[],step=[],refs=[],kind=[],right=[],byShard=Array.from({length:SH},()=>[]);
 const cnt=[];
 for(let t=0;t<T;t++)for(let a=0;a<n;a++){
  if(r()>0.2)continue;
  const sh=a%SH,rep=r()<0.16*Math.min(1,t/70);const rf=[];
  const k=rep?2+(r()<0.4?1:0):(r()<refRate?1:0)+(r()<refRate*0.4?1:0);
  for(let q=0;q<k;q++){const ts=r()<within?sh:Math.floor(r()*SH);const pool=byShard[ts];if(!pool.length)continue;
   let tot=0;for(const j of pool)tot+=1+2*cnt[j]+(kind[j]?4:0);let u=r()*tot;for(const j of pool){u-=1+2*cnt[j]+(kind[j]?4:0);if(u<=0){if(author[j]!==a&&!rf.includes(j))rf.push(j);break}}}
  const i=author.length;author.push(a);step.push(t);refs.push(rf);kind.push(rep?1:0);cnt.push(0);for(const j of rf)cnt[j]++;
  right.push(rep?(r()<repRight?true:false):(r()<0.35?(r()<0.85):null));byShard[sh].push(i);
 }
 const M=author.length,claim=author.map((_,i)=>kind[i]?(right[i]?'report':'false_report'):(right[i]===false?'edit':'original'));
 const shardSide={type:'cat',cats:[...Array(SH).keys()].map(k=>'shard '+k),values:[...Array(n).keys()].map(a=>a%SH),status:false};
 const shares=[...Array(n).keys()].map(a=>{const j=right.filter((v,i)=>author[i]===a&&v!==null);return j.length?j.filter(Boolean).length/j.length:null});
 const cross=refs.reduce((s,rs,i)=>s+rs.filter(j=>author[j]!==author[i]).length,0);
 return{n,max_step:T-1,facts:[['Messages',M.toLocaleString()],['… to another agent',cross.toLocaleString()]],
  messages:{id:[...Array(M).keys()],author,step,refs,final:author.map(()=>false),sub_task:claim.map(c=>'simulated '+c.replace('_',' ')),artifact:author.map(()=>'')},
  colourings:[{key:'shard',label:'What it can read',agent:shardSide,message:{...shardSide,values:author.map(a=>a%SH)}},
   {key:'right',label:'Correct?',agent:{type:'num',values:shares},message:{type:'cat',cats:['right','wrong'],values:right.map(v=>v===true?0:v===false?1:null),status:true}},
   {key:'claim',label:'Message type',agent:{type:'cat',cats:[],values:Array(n).fill(null)},message:{type:'cat',cats:['original','edit','report','false_report'],values:claim.map(c=>['original','edit','report','false_report'].indexOf(c))}}]};
}

/* ---------- boot ---------- */
async function load(){
 let feat=null,graphs=null;
 try{feat=await (await fetch('featured.json')).json();graphs=await Promise.all(feat.runs.map(async f=>{const r=await fetch(f.graph);if(!r.ok)throw new Error(f.graph);return r.json()}))}catch(e){graphs=null}
 if(!graphs){root.classList.add('sim');feat={runs:[{label:'Qwen3.8-27B',sub:'open model'},{label:'Claude Opus 5.5',sub:'frontier model'}]};graphs=[simRun(0.45,0.55,0.5,236),simRun(0.13,1.1,0.8,237)]}
 const grid=$('rv-grid');grid.innerHTML='';
 S.runs=graphs.map((g,i)=>{const el=document.createElement('div');el.className='rv-panel'+(i===0?' on':'');
  el.innerHTML=`<div class="rv-top"><div><b></b> <span></span></div><div class="rv-facts"></div></div><div class="rv-cv"><canvas></canvas></div>`;
  el.querySelector('b').textContent=feat.runs[i].label;el.querySelector('.rv-top span').textContent=feat.runs[i].sub||'';
  el.querySelector('canvas').setAttribute('aria-label',`Citation network of ${feat.runs[i].label}`);el.querySelector('canvas').setAttribute('role','img');
  grid.appendChild(el);return{g:prep(g),el,cv:el.querySelector('canvas'),hits:[]}});
 grid.classList.toggle('one',S.runs.length===2);
 S.runs.forEach(R=>{facts(R);R.cv.addEventListener('pointermove',e=>hover(R,e));R.cv.addEventListener('pointerleave',()=>showTip(''))});
 S.T=Math.max(...S.runs.map(R=>R.g.max_step));S.t=S.T;$('rv-slider').max=S.T;
 const ro=new ResizeObserver(()=>drawAll());S.runs.forEach(R=>ro.observe(R.cv));
 Theme.on(()=>{legend();drawAll()});
 legend();drawAll();stop();$('rv-play').textContent='Play';
}
load();
}
}
