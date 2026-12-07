/* Shared helpers: resolved theme colours for canvas, theme-change hooks, and a tooltip for anything with data-tip. */
{
const listeners=[];
function resolve(){
 const p=document.createElement('span');document.body.appendChild(p);const out={};
 for(const k of ['bg','ink','ink2','ink3','rule','panel','accent','wrong','s1','s2','s3','s4','s5','s6','s7','s8']){p.style.color=`var(--${k})`;out[k]=getComputedStyle(p).color}
 p.remove();return out;
}
window.Theme={c:resolve(),on(fn){listeners.push(fn)}};
const fire=()=>{Theme.c=resolve();for(const f of listeners){try{f()}catch(e){console.error(e)}}};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',fire);
new MutationObserver(fire).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});

const tip=document.createElement('div');tip.className='tip';tip.setAttribute('role','tooltip');document.body.appendChild(tip);
window.showTip=(text,x,y)=>{if(!text){tip.style.opacity=0;return}tip.textContent=text;const w=tip.offsetWidth,h=tip.offsetHeight;tip.style.left=Math.max(8,Math.min(x+14,innerWidth-w-8))+'px';tip.style.top=(y+16+h>innerHeight?y-h-10:y+16)+'px';tip.style.opacity=1};
document.addEventListener('pointermove',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');if(t)showTip(t.getAttribute('data-tip'),e.clientX,e.clientY);else if(!e.target.closest('canvas'))showTip('')});
}
