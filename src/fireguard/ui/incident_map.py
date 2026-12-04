"""Small inline v2 component for map selection and direct building relocation."""
from collections.abc import Callable

import streamlit as st

_MAP = st.components.v2.component(
    'fireguard_incident_map',
    html='<div id="map"></div>',
    css='''
    #map svg { width:100%; height:auto; max-height:calc(100vh - 240px); display:block; user-select:none; }
    [data-asset]:focus { outline:2px solid #e04f4f; }
    [data-asset] { pointer-events:bounding-box; }
    ''',
    js='''
const instances=new WeakMap();
export default function({data,parentElement,setTriggerValue}) {
  let state=instances.get(parentElement);
  if (!state) {state={vehicles:new Map()};instances.set(parentElement,state);}
  for(const vehicle of state.vehicles.values()) if(vehicle.raf) cancelAnimationFrame(vehicle.raf);
  const root=parentElement.querySelector('#map');
  root.innerHTML=data.svg;
  const svg=root.querySelector('svg');
  const motion=data.motion || {};
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  for(const item of motion.vehicles || []) {
    const crew=[...svg.querySelectorAll('[data-vehicle]')].find(e=>e.dataset.vehicle===item.id);
    if(!crew) continue;
    let vehicle=state.vehicles.get(item.id);
    if(!vehicle) {vehicle={id:null,animation:null,raf:null};state.vehicles.set(item.id,vehicle);}
    if(!motion.running || reduced) {
      vehicle.id=motion.id;vehicle.animation=null;
      vehicle.position=[Number(crew.dataset.cx)/20-.5,Number(crew.dataset.cy)/16-.5];
    } else if(vehicle.id!==motion.id) {
      vehicle.id=motion.id;
      const path=item.path || [];
      if(path.length>1) {
        const start=vehicle.position || path[0];
        vehicle.animation={path:[start,...path.slice(1)],costs:item.costs||[],start:performance.now()};
      } else vehicle.animation=null;
    }
    const effects=[...crew.querySelectorAll('[data-active-spray]'),
      ...[...svg.querySelectorAll('[data-wet-arrival]')].filter(e=>e.dataset.wetArrival===item.id)];
    const fireBeforeArrival=[...svg.querySelectorAll('[data-fire-before-arrival]')].find(e=>e.dataset.fireBeforeArrival===item.id);
    crew.dataset.animating='false';
    if(!vehicle.animation) continue;
    const animation=vehicle.animation;
    const lengths=animation.path.slice(1).map((p,i)=>animation.costs[i] ?? Math.hypot(p[0]-animation.path[i][0],p[1]-animation.path[i][1]));
    const total=lengths.reduce((a,b)=>a+b,0);
    const draw=now=>{
      const progress=Math.min(1,Math.max(0,(now-animation.start)/900));
      let distance=progress*total,index=0;
      while(index<lengths.length-1 && distance>lengths[index]) {distance-=lengths[index];index++;}
      const a=animation.path[index],b=animation.path[index+1];
      const ratio=lengths[index]>0?Math.min(1,distance/lengths[index]):1;
      const x=(a[0]+(b[0]-a[0])*ratio+.5)*20,y=(a[1]+(b[1]-a[1])*ratio+.5)*16;
      vehicle.position=[x/20-.5,y/16-.5];
      const cx=Number(crew.dataset.cx),cy=Number(crew.dataset.cy);
      crew.setAttribute('transform',`translate(${x-cx},${y-cy})`);
      crew.dataset.animating=progress<1?'true':'false';
      if(fireBeforeArrival) fireBeforeArrival.style.visibility=progress<1?'visible':'hidden';
      for(const effect of effects) effect.style.visibility=progress<1?'hidden':'visible';
      crew.querySelector('[data-truck-body]')?.setAttribute('transform',`rotate(${Math.atan2((b[1]-a[1])*16,(b[0]-a[0])*20)*180/Math.PI} ${cx} ${cy})`);
      if(progress<1) vehicle.raf=requestAnimationFrame(draw);
    };
    draw(performance.now());
  }
  let drag=null;
  const position=e=>{
    const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return [Math.round(p.x/20-.5),Math.round(p.y/16-.5)];
  };
  const placing=['Fire start','Crew start'].includes(data.mode);
  svg.style.cursor=placing ? 'crosshair' : 'default';
  const ghost=document.createElementNS('http://www.w3.org/2000/svg','g');
  ghost.setAttribute('pointer-events','none');
  ghost.innerHTML='<circle r="13" fill="white" fill-opacity=".8" stroke="#6553a1" stroke-width="2"/><text text-anchor="middle" y="4" font-size="11" fill="#6553a1">'+(data.mode==='Fire start'?'F':'S')+'</text>';
  ghost.style.display='none';svg.append(ghost);
  const snapped=cell=> data.mode==='Fire start' ? cell : data.nodes.reduce((a,b)=>Math.hypot(b[0]-cell[0],b[1]-cell[1])<Math.hypot(a[0]-cell[0],a[1]-cell[1])?b:a);
  svg.onpointermove=e=>{
    if (!placing) return;
    const p=snapped(position(e));ghost.style.display='';ghost.setAttribute('transform',`translate(${(p[0]+.5)*20},${(p[1]+.5)*16})`);
  };
  svg.onpointerleave=()=>{ghost.style.display='none';};
  svg.onpointerdown=e=>{
    if (!placing) return;
    e.preventDefault();
    setTriggerValue('event',{kind:data.mode,cell:position(e),revision:data.revision});
  };
  for (const item of svg.querySelectorAll('[data-asset]')) {
    item.onpointerdown=e=>{
      if (placing) return;
      e.stopPropagation();
      const id=item.dataset.asset;
      if (data.mode!=='Buildings' || !item.dataset.asset) {
        setTriggerValue('event',{kind:'select',id}); return;
      }
      e.preventDefault();
      item.setPointerCapture(e.pointerId);
      drag={item,id,start:position(e),x:Number(item.dataset.x),y:Number(item.dataset.y),cell:null};
      item.style.cursor='grabbing';
    };
    item.onpointermove=e=>{
      if (!drag || drag.item!==item) return;
      drag.cell=position(e);
      item.setAttribute('transform',`translate(${(drag.cell[0]-drag.x)*20},${(drag.cell[1]-drag.y)*16})`);
      item.style.opacity='.8';
    };
    item.onpointerup=e=>{
      if (!drag || drag.item!==item) return;
      const {id,cell}=drag; drag=null;
      item.removeAttribute('transform'); item.style.opacity='1'; item.style.cursor='grab';
      if (cell) setTriggerValue('event',{kind:'move',id,cell,revision:data.revision});
      else setTriggerValue('event',{kind:'select',id});
    };
    item.onpointercancel=()=>{drag=null;item.removeAttribute('transform');item.style.opacity='1';};
    item.onkeydown=e=>{
      const id=item.dataset.asset;
      const steps={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
      if (data.mode==='Buildings' && item.dataset.asset && steps[e.key]) {
        e.preventDefault(); const [dx,dy]=steps[e.key];
        setTriggerValue('event',{kind:'move',id,cell:[Number(item.dataset.x)+dx,Number(item.dataset.y)+dy],revision:data.revision});
      } else if (e.key==='Enter' || e.key===' ') {
        e.preventDefault(); setTriggerValue('event',{kind:'select',id});
      }
    };
  }
  // Each new render cancels previous frames above. Cleanup must not cancel
  // a newer render's frame through the shared vehicle state.
  return ()=>{};
}
''',
)


def incident_map(svg: str, *, mode: str, nodes: list[tuple[float,float]], revision: int,
                 on_event: Callable[[], None], motion: dict | None = None) -> None:
    _MAP(data={'svg':svg,'mode':mode,'nodes':nodes,'revision':revision,'motion':motion},
         key='incident_map',on_event_change=on_event)
