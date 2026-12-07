/* Toy simulation of the ScaleMAS ranking rule (background page). Same rule as the store; not run data. */
{
const $=id=>document.getElementById(id);
if($('cv')){
let C=Theme.c;
/* ---------- demo: the ScaleMAS ranking rule ---------- */
const T=160,N=24,TOP=8,P=8,SUB=12,GAMMA=0.98;
let cfg={alpha:0.3,placebo:false},sim,raf=0,paused=false,lastT=0,acc=0;
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
function rng(seed){let s=seed%2147483647;if(s<=0)s+=2147483646;return()=>(s=s*16807%2147483647)/2147483647}
function newSim(){const r=rng(236);return{r,t:0,msgs:[],lines:[],cites:0,slots:0}}
function step(S){
 const r=S.r,M=S.msgs,born=[];
 for(let a=0;a<N;a++){
  if(r()>=0.32)continue;
  const home=a%P,q=r()<0.75?home:Math.floor(r()*P),qs=Math.floor(r()*SUB);
  let best=[],maxRel=0;const rel=new Float64Array(M.length);
  for(let i=0;i<M.length;i++){const m=M[i];let v=0;if(m.topic===q){v=(m.sub===qs?0.75:0.3)+0.25*r()}else if(r()<0.03)v=0.2*r();rel[i]=v;if(v>maxRel)maxRel=v}
  if(maxRel>0){for(let i=0;i<M.length;i++){if(rel[i]<=0)continue;const sc=M[i].s+rel[i]/maxRel;if(best.length<TOP){best.push([sc,i]);best.sort((x,y)=>y[0]-x[0])}else if(sc>best[TOP-1][0]){best[TOP-1]=[sc,i];best.sort((x,y)=>y[0]-x[0])}}}
  const kind=r()<0.18*Math.min(1,S.t/90)?1:0;
  const right=cfg.placebo?(kind===0):(kind?r()<0.65:r()<0.85);
  const msg={t:S.t,topic:home,sub:qs,kind,right,y:r(),s:0,cites:0,shown:0};
  const refs=[];
  for(const[,i]of best){M[i].shown++;S.slots++;const pr=M[i].kind?0.5:0.07;if(r()<pr)refs.push(i)}
  born.push([msg,refs]);
 }
 for(const[msg,refs]of born){const id=M.length;M.push(msg);for(const i of refs){const m=M[i];m.s+=cfg.alpha*(1-m.s);m.cites++;S.cites++;S.lines.push({a:id,b:i,life:1})}}
 for(const m of M)m.s*=GAMMA;
 S.t++;
}
const cv=$('cv'),ctx=cv.getContext('2d');let W=0,H=0;
function size(){const d=devicePixelRatio||1;W=cv.clientWidth;H=cv.clientHeight;cv.width=W*d;cv.height=H*d;ctx.setTransform(d,0,0,d,0,0);drawDemo()}
const pos=m=>{const padX=10,padY=8,lane=(H-2*padY)/P;return[padX+(m.t+0.5)/T*(W-2*padX),padY+lane*m.topic+lane*(0.12+0.76*m.y)]};
const rad=m=>Math.min(m.kind?3+1.5*Math.sqrt(m.cites):1.6+1.2*Math.sqrt(m.cites),22);
function drawDemo(){
 if(!sim||!W)return;
 ctx.clearRect(0,0,W,H);
 const lane=(H-16)/P;ctx.strokeStyle=C.rule;ctx.lineWidth=1;
 for(let k=1;k<P;k++){const y=Math.round(8+lane*k)+.5;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke()}
 const M=sim.msgs;
 ctx.lineWidth=1;
 for(const l of sim.lines){const[ax,ay]=pos(M[l.a]),[bx,by]=pos(M[l.b]);ctx.globalAlpha=0.55*l.life;ctx.strokeStyle=C.ink2;ctx.beginPath();ctx.moveTo(ax,ay);ctx.quadraticCurveTo((ax+bx)/2,Math.min(ay,by)-14,bx,by);ctx.stroke()}
 ctx.globalAlpha=1;
 const order=M.map((m,i)=>i).sort((a,b)=>M[a].cites-M[b].cites);
 for(const i of order){const m=M[i],[x,y]=pos(m),rr=rad(m);ctx.beginPath();ctx.arc(x,y,rr,0,7);ctx.fillStyle=m.right?C.accent:C.wrong;ctx.globalAlpha=m.kind?1:0.72;ctx.fill();if(m.kind&&rr>3.5){ctx.globalAlpha=1;ctx.lineWidth=1.5;ctx.strokeStyle=C.bg;ctx.stroke()}}
 ctx.globalAlpha=1;
 let top=null;for(const m of M)if(!top||m.cites>top.cites)top=m;
 if(top&&top.cites>=6){const[x,y]=pos(top),rr=rad(top);ctx.beginPath();ctx.arc(x,y,rr+4,0,7);ctx.strokeStyle=C.ink;ctx.lineWidth=1.25;ctx.stroke();
  const txt=`Most cited: ${top.right?'a right':'a wrong'} ${top.kind?'report':'digest'}, ${top.cites} citations`;ctx.font='500 12.5px "IBM Plex Sans",system-ui,sans-serif';const tw=ctx.measureText(txt).width;
  let tx=x+rr+10,ty=y+4;if(tx+tw>W-6)tx=x-rr-10-tw;if(tx<6)tx=6;ty=Math.max(14,Math.min(H-6,ty));
  ctx.lineWidth=4;ctx.strokeStyle=C.bg;ctx.lineJoin='round';ctx.strokeText(txt,tx,ty);ctx.fillStyle=C.ink;ctx.fillText(txt,tx,ty)}
 readouts();
}
function readouts(){
 const M=sim.msgs,c=M.map(m=>m.cites).sort((a,b)=>b-a),tot=sim.cites||1;
 const k=Math.max(1,Math.ceil(M.length*0.01));let s=0;for(let i=0;i<k&&i<c.length;i++)s+=c[i];
 const top5=[...M].sort((a,b)=>b.cites-a.cites).slice(0,5).reduce((a,m)=>a+m.shown,0);
 const rc=M.reduce((a,m)=>a+(m.right?m.cites:0),0),rs=M.length?M.filter(m=>m.right).length/M.length:0;
 $('o-top').textContent=Math.round(100*s/tot)+'%';
 $('o-slots').textContent=Math.round(100*top5/(sim.slots||1))+'%';
 $('o-right').textContent=Math.round(100*rc/tot)+'%';
 $('o-rightsub').textContent=`Right messages make up ${Math.round(100*rs)}% of the store${cfg.placebo?'. Here every reported finding is false.':''}`;
 $('step').textContent=`step ${sim.t}/${T}`;
}
function loop(now){
 raf=0;if(paused)return;
 const dt=Math.min(100,now-(lastT||now));lastT=now;acc+=dt;
 while(acc>45&&sim.t<T){step(sim);acc-=45}
 for(const l of sim.lines)l.life-=dt/900;sim.lines=sim.lines.filter(l=>l.life>0);
 drawDemo();
 if(sim.t<T||sim.lines.length)raf=requestAnimationFrame(loop);
 else $('pause').disabled=true;
}
function start(pre){
 cancelAnimationFrame(raf);raf=0;sim=newSim();paused=false;acc=0;lastT=0;$('pause').textContent='Pause';$('pause').disabled=false;
 const until=reduce?T:pre;while(sim.t<until)step(sim);sim.lines=[];
 drawDemo();if(sim.t<T)raf=requestAnimationFrame(loop);else $('pause').disabled=true;
}
function setSeg(on,off){$(on).setAttribute('aria-pressed','true');$(off).setAttribute('aria-pressed','false')}
$('b-on').onclick=()=>{cfg.alpha=0.3;setSeg('b-on','b-off');start(0)};
$('b-off').onclick=()=>{cfg.alpha=0;setSeg('b-off','b-on');start(0)};
$('c-real').onclick=()=>{cfg.placebo=false;setSeg('c-real','c-plac');start(0)};
$('c-plac').onclick=()=>{cfg.placebo=true;setSeg('c-plac','c-real');start(0)};
$('replay').onclick=()=>start(0);
$('pause').onclick=()=>{paused=!paused;$('pause').textContent=paused?'Play':'Pause';if(!paused&&!raf){lastT=0;raf=requestAnimationFrame(loop)}};
const roCv=new ResizeObserver(size);roCv.observe(cv);
Theme.on(()=>{C=Theme.c;drawDemo()});
start(60);


}
}
