import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";

type AP = { apId: string; coordinate: [number, number] };
type Robot = { robotId: string; channel: number; coordinate: [number, number] };
type Frame = { t: number; robotList: Robot[] };
type SimData = {
  fps:number; bounds:{w:number;h:number}; channels:number[]; apList:AP[]; frames:Frame[]; seed:number;
};

type AllocRobotMetrics = {
  robotId: string;
  coordinate: [number, number];
  currentChannel: number;
  assignedChannel: number;
  qualityEff: Record<number, number>;   // (0..1)
};
type AllocationFrame = {
  t: number;
  mapping: Record<string, number>;  // robotId -> channel
  metrics: { utility:number; interference_index?: number };
  robots: AllocRobotMetrics[];
};

// Remove greedy-eff; keep only Random, Greedy-Base, Our solution (ppo)
type Mode = "random" | "greedy-base" | "ppo";

const CH_COLORS = ["#2563eb","#ef4444","#16a34a"]; // 3 channels only
const colorForChannel = (channels:number[], ch:number)=> {
  const idx = channels.indexOf(ch);
  return idx>=0 ? CH_COLORS[idx] : "#64748b";
};

const movingAverage = (arr:number[], w:number)=>{
  if(!arr.length) return [];
  const out:number[]=[]; let sum=0;
  for(let i=0;i<arr.length;i++){ sum+=arr[i]; if(i>=w) sum-=arr[i-w]; out.push(i>=w-1?sum/w:sum/(i+1)); }
  return out;
};

function avg(arr:number[], n:number){
  if(!arr.length || n<=0) return 0;
  const take = Math.min(arr.length, n);
  let s = 0;
  for(let i=arr.length - take; i<arr.length; i++) s += arr[i];
  return s / take;
}
function avgFirst(arr:number[], n:number){
  if(!arr.length || n<=0) return 0;
  const take = Math.min(arr.length, n);
  let s = 0;
  for(let i=0;i<take;i++) s += arr[i];
  return s / take;
}

export default function App(){
  const [sim, setSim] = useState<SimData|null>(null);
  const [allocBase, setAllocBase] = useState<AllocationFrame[]|null>(null); // baseline
  const [allocPPO,  setAllocPPO ] = useState<AllocationFrame[]|null>(null); // our solution
  const [mode, setMode] = useState<Mode>("ppo");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const rafRef = useRef<number|null>(null);
  const lastTickRef = useRef<number>(0);

  const scale = 20, margin = 40;
  const width  = useMemo(()=> sim ? sim.bounds.w*scale+margin*2 : 800, [sim]);
  const height = useMemo(()=> sim ? sim.bounds.h*scale+margin*2 : 600, [sim]);

  const fetchSim = async ()=>{
    const res = await fetch("http://localhost:8000/simulate");
    const data: SimData = await res.json();
    setSim(data);
    setAllocBase(null);
    setAllocPPO(null);
    setT(0);
  };

  const allocateBaseline = async (which: "random"|"greedy-base")=>{
    if(!sim) return;
    const ep = which==="random" ? "allocate_random" : "allocate_greedy_base";
    const res = await fetch(`http://localhost:8000/${ep}`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({ channels: sim.channels, apList: sim.apList, frames: sim.frames })
    });
    const data = await res.json();
    setAllocBase(data.frames);
  };

  const allocatePPO = async ()=>{
    if(!sim) return;
    const res = await fetch("http://localhost:8000/allocate_sequence", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({ channels: sim.channels, apList: sim.apList, frames: sim.frames })
    });
    const data = await res.json();
    setAllocPPO(data.frames);
  };

  const runBoth = async (baselineKind: "random"|"greedy-base")=>{
    await allocateBaseline(baselineKind);
    await allocatePPO();
  };

  const tick = useCallback((now:number)=>{
    if(!sim || !playing) return;
    const fpsInterval = 1000/(sim.fps||5);
    if(now - lastTickRef.current >= fpsInterval){
      setT(prev => (prev+1) % sim.frames.length);
      lastTickRef.current = now;
    }
    rafRef.current = requestAnimationFrame(tick);
  },[sim, playing]);

  useEffect(()=>{
    if(playing){
      lastTickRef.current = performance.now();
      rafRef.current = requestAnimationFrame(tick);
    }else if(rafRef.current){
      cancelAnimationFrame(rafRef.current); rafRef.current = null;
    }
    return ()=> { if(rafRef.current) cancelAnimationFrame(rafRef.current); };
  },[playing, tick]);

  const frame = sim ? sim.frames[t] : null;

  // which allocation drives the map display
  const allocActive = useMemo(()=>{
    if(mode==="ppo") return allocPPO;
    return allocBase;
  },[mode, allocBase, allocPPO]);

  const mappingActive = useMemo(()=>{
    if(!allocActive || !frame) return null;
    const f = allocActive.find(a=>a.t===frame.t);
    return f?.mapping ?? null;
  },[allocActive, frame]);

  // Utility: baseline vs Our solution
  const utilBase = useMemo(()=> (allocBase ? allocBase.map(a=>a.metrics.utility) : []), [allocBase]);
  const utilPPO  = useMemo(()=> (allocPPO  ? allocPPO .map(a=>a.metrics.utility)  : []), [allocPPO ]);
  const utilDelta= useMemo(()=> utilBase.length && utilPPO.length ? utilPPO.map((v,i)=> v - (utilBase[i]??0)) : [], [utilBase, utilPPO]);
  const utilPPOsm= useMemo(()=> movingAverage(utilPPO, 9), [utilPPO]);

  const UtilityChart = ()=>{
    const W=720,H=200,pad=30;
    const xs=(i:number,n:number)=> pad + (W-2*pad)*(n<=1?0.5:i/(n-1));
    const ys=(v:number,min:number,max:number)=> H-pad - (H-2*pad)*((v-min)/((max-min)||1));
    const N=Math.max(utilBase.length, utilPPO.length);
    if(!N) return <div className="text-gray-600 text-sm">Click “Run Baseline + Our solution” to compare.</div>;
    const all=[...utilBase,...utilPPO,...utilPPOsm].filter(Number.isFinite);
    const min=Math.min(...all), max=Math.max(...all);

    const pathOf=(series:number[], color:string, w:number, op=1)=>{
      const d=series.map((v,i)=>`${i===0?'M':'L'}${xs(i,N)},${ys(v,min,max)}`).join(' ');
      return <path d={d} fill="none" stroke={color} strokeWidth={w} opacity={op}/>;
    };
    const barsDelta = utilDelta.map((d,i)=>(
      <rect key={i}
        x={xs(i,N)-1} y={Math.min(ys(d,min,max), ys(0,min,max))}
        width={2}
        height={Math.abs(ys(d,min,max)-ys(0,min,max))}
        fill={d>=0?"#16a34a":"#ef4444"} opacity={0.25}/>
    ));

    return (
      <svg width={W} height={H} className="rounded border bg-white">
        <text x={8} y={16} fontSize={12} fill="#111827">Utility: Baseline vs Our solution (Δ band)</text>
        {barsDelta}
        {pathOf(utilBase, "#94a3b8", 1.5, 0.9)}
        {/* {pathOf(utilPPO, "#60a5fa", 1.5, 0.7)} */}
        {pathOf(utilPPOsm, "#2563eb", 2.5, 1)}
        <line x1={pad} y1={H-pad} x2={W-pad} y2={H-pad} stroke="#e5e7eb"/>
        <line x1={pad} y1={pad} x2={pad} y2={H-pad} stroke="#e5e7eb"/>
        <text x={W-pad} y={H-8} fontSize={10} fill="#6b7280">t</text>
      </svg>
    );
  };

  // Timelines for channels per AGV
  const timelines = useMemo(()=>{
    const build = (frames: AllocationFrame[]|null)=>{
      if(!frames || !frames.length) return {};
      const ids = new Set<string>();
      frames[0]?.robots.forEach(r=>ids.add(r.robotId));
      const map: Record<string, number[]> = {};
      Array.from(ids).forEach(id=> map[id]=[]);
      frames.forEach(f=>{
        const m=f.mapping;
        Object.keys(map).forEach(id=>{
          map[id].push(m[id] ?? 0);
        });
      });
      return map;
    };
    return { base: build(allocBase), ppo: build(allocPPO) };
  },[allocBase, allocPPO]);

  // switches in last 50 frames
  const switchesLast = useMemo(()=>{
    const calc = (frames: AllocationFrame[]|null)=>{
      if(!frames || frames.length<2) return {total:0, perAGV:{} as Record<string,number>};
      const perAGV: Record<string,number> = {};
      const N = frames.length;
      const S = Math.max(1, N-50);
      for(let i=S;i<N;i++){
        const prev = frames[i-1].mapping, cur = frames[i].mapping;
        Object.keys(cur).forEach(id=>{
          if(prev[id]!==undefined && cur[id]!==undefined && prev[id]!==cur[id]){
            perAGV[id]=(perAGV[id]||0)+1;
          }
        });
      }
      return { total: Object.values(perAGV).reduce((a,b)=>a+b,0), perAGV };
    };
    return { base: calc(allocBase), ppo: calc(allocPPO) };
  },[allocBase, allocPPO]);

  const mapFrame = frame;
  const activeMapping = mappingActive;

  const first20Base = avgFirst(utilBase, 20).toFixed(3);
  const first20PPO  = avgFirst(utilPPO,  20).toFixed(3);
  const last20Base  = avg(utilBase, 20).toFixed(3);
  const last20PPO   = avg(utilPPO,  20).toFixed(3);
  const deltaLast20 = (avg(utilPPO,20) - avg(utilBase,20)).toFixed(3);

  return (
    <div className="relative p-6 space-y-6">
    {/* Top-right logo */}
    <a
      className="absolute right-4 top-4 block"
    >
      <img
        src="/logo.png"        // served from /public
        className="h-20 w-auto"  // tweak size here
      />
    </a>
      <h1 className="text-2xl font-semibold">Intelligent Channel Allocations</h1>

      {/* Controls */}
      <div className="flex flex-wrap items-center gap-2">
        <button className="px-3 py-2 bg-gray-100 rounded" onClick={fetchSim}>Generate Dataset</button>

        <div className="flex items-center gap-2 ml-2">
          <span className="text-sm text-gray-700">Baseline:</span>
          <button className={`px-2 py-1 rounded ${mode==='random'?'bg-gray-800 text-white':'bg-gray-100'}`} onClick={()=>setMode('random')}>Random</button>
          <button className={`px-2 py-1 rounded ${mode==='greedy-base'?'bg-gray-800 text-white':'bg-gray-100'}`} onClick={()=>setMode('greedy-base')}>Greedy-Base</button>
          <button className={`px-2 py-1 rounded ${mode==='ppo'?'bg-blue-700 text-white':'bg-blue-100 text-blue-900'}`} onClick={()=>setMode('ppo')}>Our solution</button>
        </div>

        <button
          className="px-3 py-2 bg-blue-600 text-white rounded ml-2"
          onClick={()=>runBoth(mode==='ppo'?'random':mode)}
          disabled={!sim}
          title="Runs baseline (according to selected mode) and Our solution for the same dataset"
        >
          Run Baseline + Our solution
        </button>

        <button className="px-3 py-2 bg-green-600 text-white rounded" onClick={()=>setPlaying(p=>!p)} disabled={!sim}>
          {playing ? "Pause" : "Play"}
        </button>
      </div>

      {/* Utility chart */}
      <UtilityChart />

      {/* Headline deltas */}
      {(utilBase.length && utilPPO.length) ? (
        <div className="flex flex-wrap gap-6 text-sm text-gray-700">
          <div>
            <div className="font-medium">Avg Utility (first 20)</div>
            <div>Baseline: {first20Base}</div>
            <div>Our solution: {first20PPO}</div>
          </div>
          <div>
            <div className="font-medium">Avg Utility (last 20)</div>
            <div>Baseline: {last20Base}</div>
            <div>Our solution: {last20PPO}</div>
          </div>
          <div>
            <div className="font-medium">Δ Utility (last 20)</div>
            <div className="text-green-700">{deltaLast20}</div>
          </div>
          {allocPPO?.length ? (
            <div>
              <div className="font-medium">Interference (current t)</div>
              <div className="text-gray-700">{(allocPPO[t]?.metrics.interference_index ?? 0).toFixed(3)}</div>
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Timelines */}
      {(sim && (allocBase || allocPPO)) ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <TimelinePanel title="Baseline" timelines={buildTimelines(allocBase)} channels={sim.channels} />
          <TimelinePanel title="Our solution" timelines={buildTimelines(allocPPO)} channels={sim.channels} />
        </div>
      ) : null}

      {/* Switch counters (last 50 frames) */}
      {(switchesLast.base.total || switchesLast.ppo.total) ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-6">
          <SwitchTile title="Switches (last 50) — Baseline" data={switchesLast.base.perAGV} />
          <SwitchTile title="Switches (last 50) — Our solution" data={switchesLast.ppo.perAGV} />
        </div>
      ) : null}

      {/* Map */}
      <div className="border rounded overflow-auto" style={{maxHeight: 720}}>
        <svg width={width} height={height} style={{ background: "#fafafa" }}>
          <text x={8} y={16} fontSize={10} fill="#6b7280">(0,0)</text>

          {/* APs */}
          {sim?.apList.map((ap)=>{
            const [ax,ay]=ap.coordinate; const x=ax*scale+margin, y=ay*scale+margin;
            return (
              <g key={ap.apId}>
                <circle cx={x} cy={y} r={7} fill="#111827" />
                <text x={x + 10} y={y + 4} fontSize={11} fill="#111827">{ap.apId}</text>
              </g>
            );
          })}

          {/* Co-channel interference links (thickness ~ proximity) */}
          {frame && mappingActive && sim && (() => {
            const items: JSX.Element[] = [];
            for(let i=0;i<frame.robotList.length;i++){
              for(let j=i+1;j<frame.robotList.length;j++){
                const ri=frame.robotList[i], rj=frame.robotList[j];
                const chi = mappingActive[ri.robotId] ?? ri.channel;
                const chj = mappingActive[rj.robotId] ?? rj.channel;
                if(chi===chj){
                  const xi=ri.coordinate[0]*scale+margin, yi=ri.coordinate[1]*scale+margin;
                  const xj=rj.coordinate[0]*scale+margin, yj=rj.coordinate[1]*scale+margin;
                  const d = Math.hypot(ri.coordinate[0]-rj.coordinate[0], ri.coordinate[1]-rj.coordinate[1]);
                  const thickness = 1 + 4*Math.exp(-d/8);
                  const color = colorForChannel(sim.channels, chi);
                  items.push(<line key={`L-${i}-${j}`} x1={xi} y1={yi} x2={xj} y2={yj} stroke={color} strokeWidth={thickness} strokeDasharray="6 6" opacity={0.5}/>);
                }
              }
            }
            return items;
          })()}

          {/* Robots */}
          {frame && sim && frame.robotList.map(r=>{
            const x=r.coordinate[0]*scale+margin, y=r.coordinate[1]*scale+margin;
            const ch = mappingActive?.[r.robotId] ?? r.channel;
            const color = colorForChannel(sim.channels, ch);
            return (
              <g key={r.robotId}>
                <circle cx={x} cy={y} r={6} fill={color} stroke="#fff" strokeWidth={2}/>
                <text x={x + 10} y={y + 4} fontSize={11} fill="#111827">{`AGV-${r.robotId} · ch${ch}`}</text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Per-AGV effective quality per channel (current frame) */}
      {allocActive && frame && (()=> {
        const f = allocActive.find(a=>a.t===frame.t);
        const robots = f?.robots ?? [];
        return robots.length ? (
          <div className="space-y-4">
            <h2 className="text-lg font-semibold">Per-AGV Effective Quality (current frame)</h2>
            <div className="overflow-x-auto border rounded">
              <table className="min-w-full text-sm">
                <thead>
                  <tr className="text-left border-b">
                    <th className="py-2 px-2">AGV</th>
                    <th className="py-2 px-2">Position</th>
                    <th className="py-2 px-2">Current→Assigned</th>
                    {sim!.channels.map(ch=>(
                      <th className="py-2 px-2" key={ch}>ch{ch}<div className="text-[10px] text-gray-500">eff q</div></th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {robots.map(rm=>{
                    return (
                      <tr key={rm.robotId} className="border-b">
                        <td className="py-2 px-2 font-medium">AGV-{rm.robotId}</td>
                        <td className="py-2 px-2 text-gray-600">
                          ({rm.coordinate[0].toFixed(2)},{rm.coordinate[1].toFixed(2)})
                        </td>
                        <td className="py-2 px-2">
                          <span className="px-2 py-0.5 rounded text-white" style={{background: colorForChannel(sim!.channels, rm.currentChannel)}}>ch{rm.currentChannel}</span>
                          <span className="mx-1">→</span>
                          <span className="px-2 py-0.5 rounded text-white" style={{background: colorForChannel(sim!.channels, rm.assignedChannel)}}>ch{rm.assignedChannel}</span>
                        </td>
                        {sim!.channels.map(ch=>{
                          const q   = rm.qualityEff[ch];
                          const barW = Math.max(0, Math.min(1, q||0))*80;
                          return (
                            <td key={ch} className="py-2 px-2">
                              <div className="w-20 h-2 bg-gray-200 rounded">
                                <div className="h-2 rounded" style={{width: `${barW}px`, background: colorForChannel(sim!.channels, ch)}} />
                              </div>
                              <div className="text-[10px] text-right text-gray-500">{q?.toFixed(2) ?? "-"}</div>
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="text-sm text-gray-600">“eff q” = base RSSI − co-channel interference.</div>
          </div>
        ) : null;
      })()}
    </div>
  );
}

function buildTimelines(frames: AllocationFrame[]|null){
  if(!frames || !frames.length) return {};
  const ids = new Set<string>();
  frames[0]?.robots.forEach(r=>ids.add(r.robotId));
  const map: Record<string, number[]> = {};
  Array.from(ids).forEach(id=> map[id]=[]);
  frames.forEach(f=>{
    const m=f.mapping;
    Object.keys(map).forEach(id=>{
      map[id].push(m[id] ?? 0);
    });
  });
  return map;
}

function TimelinePanel({title, timelines, channels}:{title:string; timelines:Record<string,number[]>; channels:number[];}){
  const ids = Object.keys(timelines||{});
  if(!ids.length) return <div className="text-sm text-gray-600 border rounded p-3">{title}: run allocations first.</div>;
  return (
    <div className="border rounded p-3">
      <div className="font-medium mb-2">{title} — Channel Timelines</div>
      <div className="space-y-1">
        {ids.sort().map(id=>{
          const series = timelines[id]; const N = series.length;
          return (
            <div key={id} className="flex items-center gap-2">
              <div className="w-16 text-xs text-gray-700">AGV-{id}</div>
              <svg width={Math.max(240, N)} height={12} className="rounded border">
                {series.map((ch,i)=>{
                  const x=i, w=1; const color=colorForChannel(channels, ch);
                  return <rect key={i} x={x} y={0} width={w} height={12} fill={color}/>;
                })}
              </svg>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SwitchTile({title, data}:{title:string; data:Record<string,number>}){
  const entries = Object.entries(data||{});
  if(!entries.length) return <div className="text-sm text-gray-600 border rounded p-3">{title}: n/a</div>;
  const total = entries.reduce((a, [,v])=>a+v,0);
  return (
    <div className="border rounded p-3">
      <div className="font-medium mb-2">{title}</div>
      <div className="text-sm text-gray-700 mb-2">Total: {total}</div>
      <div className="grid grid-cols-2 gap-2 text-sm">
        {entries.sort().map(([id, v])=>(
          <div key={id} className="flex justify-between"><span>AGV-{id}</span><span>{v}</span></div>
        ))}
      </div>
    </div>
  );
}
