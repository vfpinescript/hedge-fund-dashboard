/* Hedge Fund v2 — Quant Desk dashboard */
const INSTRUMENTS = ["XAUUSD","EURUSD","GBPUSD","USDJPY","AUDUSD","USOIL","ES1!","NQ1!"];
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const fmtPct = v => (v==null||isNaN(v)) ? "–" : (v*100).toFixed(2)+"%";
const fmtNum = v => (v==null||isNaN(v)) ? "–" : (v===Infinity?"∞":v.toFixed(2));
const fmtInt = v => (v==null) ? "–" : Math.round(v);

const PLOT_CFG = {displayModeBar:false, responsive:true};
const axis = {gridcolor:"#1e2530", zerolinecolor:"#2a3341", tickfont:{size:11}, showline:false};
const baseLayout = extra => Object.assign({
  paper_bgcolor:"transparent", plot_bgcolor:"transparent",
  font:{color:"#7c8698", family:"-apple-system,Inter,sans-serif"},
  margin:{l:44,r:16,t:10,b:34}, xaxis:{...axis}, yaxis:{...axis}, showlegend:false, hovermode:"x unified"
}, extra||{});

/* ---------- tabs ---------- */
function showTab(name){
  document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("active", x.dataset.tab===name));
  ["strategies","matrix","forward","leaderboard","analytics","anomaly","macro","news","congress","pairs","live","signals","lab"].forEach(v=>
    document.getElementById("view-"+v).classList.toggle("hidden", v!==name));
  if(name==="leaderboard" && !window._lbLoaded){ loadLeaderboard(); window._lbLoaded=1; }
  if(name==="matrix" && !window._matrixLoaded){ loadMatrix(); window._matrixLoaded=1; }
  if(name==="forward" && !window._fwdLoaded){ loadForward(); window._fwdLoaded=1; }
  if(name==="analytics" && !window._anLoaded){ loadAnalytics(); window._anLoaded=1; }
  if(name==="anomaly" && !window._anomLoaded){ loadAnomaly(); window._anomLoaded=1; }
  if(name==="macro" && !window._macroLoaded){ loadMacro(); window._macroLoaded=1; }
  if(name==="news" && !window._newsLoaded){ initNews(); window._newsLoaded=1; }
  if(name==="congress" && !window._congLoaded){ loadCongress(); window._congLoaded=1; }
  if(name==="pairs" && !window._pairsLoaded){ loadPairs(); window._pairsLoaded=1; }
  if(name==="live" && !window._liveLoaded){ loadLive(); window._liveLoaded=1; }
  if(name==="signals" && !window._sigLoaded){ loadSignals(); window._sigLoaded=1; }
  if(name==="lab" && !window._labLoaded){ loadLab(); window._labLoaded=1; }
}
document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>showTab(t.dataset.tab));

/* ---------- leaderboard ---------- */
async function loadLeaderboard(){
  const body=document.getElementById("leaderboardBody");
  let d;
  try{ d=await (await fetch("/api/leaderboard")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d && d.computing){ body.innerHTML=`<div class="loading">Building the leaderboard (first load computes it, then it caches)… auto-refreshing.</div>`; setTimeout(loadLeaderboard,8000); return; }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  const col=v=>v==null?"":v>=0?"var(--pos)":"var(--neg)";
  const lt=d.long_term.map((x,i)=>`<tr class="lb-row" data-strat="${x.strategy_id}" data-asset="${x.asset}" style="cursor:pointer">
     <td class="cell num muted">${i+1}</td>
     <td class="rowhead" style="min-width:250px">${x.strategy} · <b>${x.asset}</b></td>
     <td class="cell num" style="color:${col(x.total_return)}">${x.total_return}%</td>
     <td class="cell num" style="color:${col(x.sharpe)}">${x.sharpe}</td>
     <td class="cell num">${x.sortino}</td>
     <td class="cell num" style="color:var(--neg)">${x.max_dd}%</td>
     <td class="cell num muted">${x.days}</td></tr>`).join("");
  const st=d.short_term.map((x,i)=>`<tr class="lb-row" data-strat="${x.strategy_id}" data-asset="${x.asset}" style="cursor:pointer">
     <td class="cell num muted">${i+1}</td>
     <td class="rowhead" style="min-width:250px">${x.strategy} · <b>${x.asset}</b></td>
     <td class="cell num" style="color:${col(x.return)}">${x.return}%</td>
     <td class="cell num" style="color:${col(x.sharpe)}">${x.sharpe}</td>
     <td class="cell num">${x.sortino}</td>
     <td class="cell num" style="color:var(--neg)">${x.max_dd}%</td>
     <td class="cell num muted">${x.days}</td></tr>`).join("");
  body.innerHTML=`
   <div class="card" style="margin-bottom:18px">
     <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap"><h3>Long-Term Profits · Top 20</h3>
       <span class="muted" style="font-size:12px">Forward test · ranked by Forward Sharpe (consistency) · <span style="color:var(--pos)">REAL</span></span></div>
     <div class="matrix-wrap"><table class="mtx" style="font-size:12.5px"><thead><tr>
       <th class="rowhead corner">#</th><th class="rowhead">Strategy · Asset</th><th>Return</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>Days</th></tr></thead><tbody>${lt}</tbody></table></div>
   </div>
   <div class="card">
     <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap"><h3>Short-Term Profits · Top 20</h3>
       <span class="muted" style="font-size:12px">Forward test · ${d.forward_days} out-of-sample days since ${d.forward_start} · <span style="color:var(--pos)">REAL</span>, small sample</span></div>
     <div class="matrix-wrap"><table class="mtx" style="font-size:12.5px"><thead><tr>
       <th class="rowhead corner">#</th><th class="rowhead">Strategy · Asset</th><th>Return</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>Days</th></tr></thead><tbody>${st}</tbody></table></div>
   </div>`;
  body.querySelectorAll("tr.lb-row").forEach(tr=>tr.onclick=()=>{
    // open the forward-test chart popup, same as the Forward Test page
    if(tr.dataset.asset && tr.dataset.asset!=="undefined") openForwardChart(tr.dataset.strat, tr.dataset.asset);
  });
}

/* ---------- strategies ---------- */
const METRICS = [
  ["cagr","CAGR (annualized)","pct","blue"],["max_drawdown","Max Drawdown","pct","red"],
  ["sharpe","Sharpe Ratio","num",""],["win_rate","Win Rate","pct",""],
  ["profit_factor","Profit Factor","num",""],["sortino","Sortino Ratio","num",""],
  ["avg_win","Avg Win","pct","blue"],["avg_loss","Avg Loss","pct","red"],
  ["risk_reward","Risk–Reward Ratio","num",""],["max_win_streak","Max Win Streak","int",""],
  ["time_in_dd","Time in DD","pct",""],["max_loss_streak","Max Losing Streak","int",""],
];
let ASSET_GROUPS={}, PAIR_GROUPS={}, COMPOSITE_GROUPS={}, PRUNED={}, STRAT_MODE={}, CUR_STRAT="reversal_7", CUR_ASSET=null;

async function loadStrategies(){
  const lib = await (await fetch("/api/strategy_library")).json();
  const picker=document.getElementById("stratPicker");
  picker.innerHTML=lib.strategies.map(s=>`<option value="${s.id}">${s.name}</option>`).join("");
  lib.strategies.forEach(s=>STRAT_MODE[s.id]=s.mode||"");
  if([...picker.options].some(o=>o.value===CUR_STRAT)) picker.value=CUR_STRAT; else CUR_STRAT=picker.value;
  ASSET_GROUPS=lib.instrument_groups;
  PAIR_GROUPS=lib.pair_instruments||{};
  COMPOSITE_GROUPS=lib.composite_instruments||{};
  PRUNED=lib.pruned||{};
  picker.onchange=()=>{ CUR_STRAT=picker.value; renderAssetList(); };
  renderAssetList();
}

function renderAssetList(){
  // Pairs Stat-Arb swaps in the pair universe; composites swap in PORTFOLIO.
  const mode = STRAT_MODE[CUR_STRAT];
  const groups = mode==="pairs" ? PAIR_GROUPS : mode==="composite" ? COMPOSITE_GROUPS : ASSET_GROUPS;
  const list=document.getElementById("stratList");
  let html="";
  // hide assets this strategy lost on in BOTH backtest and forward test
  const pruned=new Set(PRUNED[CUR_STRAT]||[]);
  for(const [g,all] of Object.entries(groups)){
    const syms=all.filter(x=>!pruned.has(x));
    if(!syms.length) continue;
    html+=`<div class="list-head">${g}</div>`;
    for(const s of syms) html+=`<div class="strat-item" data-asset="${s}"><div class="si-top"><span class="si-name">${s}</span></div></div>`;
  }
  list.innerHTML=html;
  list.querySelectorAll(".strat-item").forEach(el=>el.onclick=()=>selectAsset(el.dataset.asset));
  const items=[...list.querySelectorAll(".strat-item")];
  const keep=CUR_ASSET && items.find(el=>el.dataset.asset===CUR_ASSET);
  const target=keep?CUR_ASSET:(items[0]&&items[0].dataset.asset);
  if(target) selectAsset(target);
}

function selectAsset(asset){
  CUR_ASSET=asset;
  document.querySelectorAll("#stratList .strat-item").forEach(x=>x.classList.toggle("active", x.dataset.asset===asset));
  renderRun(CUR_STRAT, asset);
}

// entry point from the Strategy Matrix: set strategy + asset, then show the page
function openStrategy(strat, asset){
  CUR_STRAT=strat; CUR_ASSET=asset;
  const picker=document.getElementById("stratPicker"); if(picker && [...picker.options].some(o=>o.value===strat)) picker.value=strat;
  showTab("strategies");
  renderAssetList();
}

function dsrChip(dsr, verdict){
  if(dsr==null || isNaN(dsr)) return "";
  const col=verdict==="robust"?"var(--pos)":verdict==="inconclusive"?"var(--warn)":"var(--neg)";
  return `<div style="text-align:right">
    <div style="font-size:10px;color:var(--mut);text-transform:uppercase;letter-spacing:.9px">Overfitting check · DSR</div>
    <div style="font-family:var(--mono);font-size:22px;font-weight:700;color:${col}">${(dsr*100).toFixed(1)}%</div>
    <div style="font-size:11px;color:${col};font-weight:600">${verdict}</div></div>`;
}

async function renderRun(strat, asset){
  const box=document.getElementById("stratDetail");
  box.innerHTML=`<div class="loading">Backtesting ${strat} on ${asset}…</div>`;
  let d;
  try{ d=await (await fetch(`/api/strategy_run?strategy=${encodeURIComponent(strat)}&instrument=${encodeURIComponent(asset)}`)).json(); }
  catch(e){ box.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ box.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  const m=d.metrics;
  const metricHTML=METRICS.map(([k,label,fmt,color])=>{
    let v=m[k], disp=fmt==="pct"?fmtPct(v):fmt==="int"?fmtInt(v):fmtNum(v);
    let c=color; if(!c && fmt==="pct") c=(v>=0?"":"red");
    return `<div class="metric"><div class="ml">${label}</div><div class="mv ${c}">${disp}</div></div>`;
  }).join("");
  const cagr=m.cagr, cagrCls=cagr>=0?"blue":"red";
  const yrs=(d.equity.dates.length/252);
  box.innerHTML=`
    <div class="detail-head">
      <div><h1>${d.strategy}</h1>
        <div class="desc">${asset} · net of costs · ${d.equity.dates.length} days</div>
        <span class="badge-insample">IN-SAMPLE · IDEALIZED BACKTEST</span></div>
      ${dsrChip(d.dsr,d.dsr_verdict)}
    </div>
    <div class="mgrid" style="margin-bottom:22px">${metricHTML}</div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:baseline"><h3>CAGR · compound annual growth</h3>
        <span class="muted" style="font-size:12px">Strategy vs Buy &amp; Hold</span></div>
      <div class="pnl-big" style="color:var(--${cagrCls})">${fmtPct(cagr)}<span style="font-size:13px;color:var(--mut)"> / yr</span></div>
      <div class="muted" style="font-size:12px;margin:-6px 0 4px">Cumulative compounded over ~${yrs.toFixed(1)}y: ${fmtPct(m.total_return)} — a headline total-return figure compounds to look huge and is not achievable as a single realized number; CAGR is the honest annual rate.</div>
      <div class="chart" id="eqChart" style="height:320px"></div></div>
    <div class="card-row">
      <div class="card"><h3>Drawdown</h3><div class="sub">Underwater equity</div>
        <div class="chart" id="ddChart" style="height:240px"></div></div>
      <div class="card"><h3>Monthly Returns</h3><div class="sub">Calendar heatmap</div>
        <div id="heat" style="padding:14px 6px"></div></div>
    </div>`;
  Plotly.newPlot("eqChart",[
    {x:d.equity.dates,y:d.equity.strategy,type:"scatter",mode:"lines",name:"Strategy",line:{color:"#6d97cf",width:2.4},fill:"tozeroy",fillcolor:"rgba(109,151,207,.08)"},
    {x:d.equity.dates,y:d.equity.buyhold,type:"scatter",mode:"lines",name:"Buy & Hold",line:{color:"#7c8698",width:1.5,dash:"dash"}}
  ],baseLayout({yaxis:{...axis,ticksuffix:"%"},showlegend:true,legend:{orientation:"h",y:1.1,font:{size:11}}}),PLOT_CFG);
  Plotly.newPlot("ddChart",[{x:d.drawdown.dates,y:d.drawdown.values,type:"scatter",mode:"lines",line:{color:"#d76b63",width:1},fill:"tozeroy",fillcolor:"rgba(215,107,99,.25)"}],baseLayout({yaxis:{...axis,ticksuffix:"%"}}),PLOT_CFG);
  renderHeat(d.monthly);
}

function renderHeat(monthly){
  let h=`<div class="heat"><div></div>`+MONTHS.map(m=>`<div class="hh">${m}</div>`).join("");
  for(const y of monthly.years){
    h+=`<div class="hy">${y}</div>`;
    monthly.grid[y].forEach(v=>{
      if(v==null){h+=`<div class="hc empty"></div>`;return;}
      const a=Math.min(.85,Math.abs(v)/7*.8+.14);
      const bg=v>=0?`rgba(79,174,130,${a})`:`rgba(215,107,99,${a})`;
      h+=`<div class="hc" style="background:${bg}">${v.toFixed(1)}</div>`;
    });
  }
  h+=`</div>`;
  document.getElementById("heat").innerHTML=h;
}

/* ---------- live signals ---------- */
function fillSelect(id){ const sel=document.getElementById(id);
  sel.innerHTML=INSTRUMENTS.map(i=>`<option value="${i}">${i}</option>`).join(""); return sel; }

async function loadSignals(){
  const sel=fillSelect("signalInstrument");
  sel.onchange=()=>renderSignals(sel.value);
  renderSignals(sel.value);
}
async function renderSignals(inst){
  const body=document.getElementById("signalsBody");
  body.innerHTML=`<div class="loading">Running committee on ${inst}…</div>`;
  const r=await (await fetch("/api/signals?instrument="+encodeURIComponent(inst))).json();
  if(r.error){body.innerHTML=`<div class="loading">Error: ${r.error}</div>`;return;}
  const d=r.decision, dir=d.direction, conv=Math.round(d.conviction*100);
  const dcls=dir==="bull"?"dir-bull":dir==="bear"?"dir-bear":"dir-neutral";
  const votes=d.votes.map(v=>agentCard(v.agent,"directional",v.dir,v.conviction,v.why)).join("");
  const risks=d.risk.map(x=>agentCard(x.agent,"risk",x.veto?"VETO":`×${x.scale}`,null,x.why)).join("");
  body.innerHTML=`
    <div class="decision-banner">
      <div class="dir-chip ${dcls}">${dir.toUpperCase()}</div>
      <div><div class="muted" style="font-size:12px">${inst} · ${r.last_price} · as of ${r.as_of}</div>
        <div style="font-weight:700;margin-top:2px">Committee decision · conviction ${conv}%</div></div>
      <div class="conv-bar"><div class="muted" style="font-size:11px">conviction × risk scale = ${(d.conviction*d.risk_scale).toFixed(2)}</div>
        <div class="conv-track"><div class="conv-fill" style="width:${conv}%"></div></div></div>
    </div>
    <div class="sec-title">Directional agents (vote)</div>
    <div class="agent-grid">${votes}</div>
    <div class="sec-title">Risk agents (scale / veto)</div>
    <div class="agent-grid">${risks}</div>`;
}
function agentCard(name,role,verdict,conv,why){
  let vc = verdict==="bull"?"var(--green)":verdict==="bear"?"var(--red)":
    (verdict==="VETO"?"var(--red)":verdict==="abstain"?"var(--muted2)":"var(--text)");
  const convTxt = conv!=null?` · ${(conv*100).toFixed(0)}%`:"";
  return `<div class="agent"><div class="a-top"><span class="a-name">${name}</span>
    <span class="a-role">${role}</span></div>
    <div class="a-verdict" style="color:${vc}">${String(verdict).toUpperCase()}${convTxt}</div>
    <div class="a-why">${why||""}</div></div>`;
}

/* ---------- strategy matrix ---------- */
let MATRIX=null;
function matrixColor(v, metric){
  if(v==null) return "transparent";
  // DSR: colour by its ACTUAL verdict bands, not a 0.5-centred scale. The
  // meaningful cutoffs are 0.95 (robust) and 0.60 (inconclusive); below 0.60 is
  // "likely overfit". A 44% is tentative, not disastrous, so it must not look as
  // red as a true 0%.
  if(metric==="dsr"){
    if(v>=0.95) return `rgba(79,174,130,${0.4+0.4*Math.min(1,(v-0.95)/0.05)})`;   // green = robust
    if(v>=0.60) return `rgba(214,170,69,${0.16+0.5*((v-0.60)/0.35)})`;            // amber = inconclusive
    return `rgba(215,107,99,${0.08+0.42*((0.60-v)/0.60)})`;                       // red = overfit (deeper toward 0)
  }
  const ranges={cagr:[-25,25], total_return:[-60,60], sharpe:[-1,1], sortino:[-1.5,1.5]};
  const [lo,hi]=ranges[metric]||[-1,1];
  let x=Math.max(0,Math.min(1,(v-lo)/(hi-lo)));
  const a=Math.abs(x-0.5)*2*0.55+0.06;
  return x>=0.5 ? `rgba(79,174,130,${a})` : `rgba(215,107,99,${a})`;
}
function matrixVal(cell, metric){
  if(!cell) return null;
  return metric==="dsr" ? cell.dsr : cell[metric];
}
function matrixDisp(cell, metric){
  const v=matrixVal(cell,metric);
  if(v==null) return "–";
  if(metric==="total_return"||metric==="cagr") return v.toFixed(0)+"%";
  if(metric==="dsr") return (v*100).toFixed(0)+"%";
  return v.toFixed(2);
}
async function loadMatrix(){
  const body=document.getElementById("matrixBody");
  let d;
  try{ d=await (await fetch("/api/strategy_matrix")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d && d.computing){
    body.innerHTML=`<div class="loading">Computing the full grid — every strategy on all ${d.assets_total||""} assets plus the pairs (~2,400 backtests). It runs once then caches; this can take a few minutes. Auto-refreshing…</div>`;
    setTimeout(loadMatrix, 12000); return;
  }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  MATRIX=d;
  document.getElementById("matrixMetric").onchange=renderMatrix;
  renderMatrix();
}
function renderMatrix(){
  const metric=document.getElementById("matrixMetric").value;
  const S=MATRIX.strategies;
  let h=`<div class="matrix-wrap"><table class="mtx"><thead><tr><th class="rowhead corner">Asset \\ Strategy</th>`;
  h+=S.map(s=>`<th title="${s.name}">${s.name.replace(/ \(.*\)/,"")}</th>`).join("");
  h+=`</tr></thead><tbody>`;
  for(const row of MATRIX.rows){
    h+=`<tr><td class="rowhead">${row.asset}</td>`;
    for(const s of S){
      const cell=row.cells[s.id];
      if(!cell){ h+=`<td class="cell na">–</td>`; continue; }
      const v=matrixVal(cell,metric);
      h+=`<td class="cell" style="background:${matrixColor(v,metric)}" data-strat="${s.id}" data-asset="${row.asset}"
        title="${row.asset} · ${s.name}\nreturn ${cell.total_return}%  Sharpe ${cell.sharpe}  Sortino ${cell.sortino}  DSR ${(cell.dsr*100).toFixed(0)}% (${cell.verdict})">${matrixDisp(cell,metric)}</td>`;
    }
    h+=`</tr>`;
  }
  const legend = metric==="dsr"
    ? `<span style="color:#d66b63">red = likely overfit (&lt;60%)</span> · <span style="color:#d6aa45">amber = inconclusive (60–95%)</span> · <span style="color:#4fae82">green = robust (&gt;95%)</span>. Most cells are red, and that is the honest result: most simple strategies are noise. The few green cells are the real edges. Click any cell to open it.`
    : `Lower<span class="mtx-swatch"></span>Higher · click any cell to open it on the Strategies page. Colour = ${metric.replace("_"," ")}.`;
  h+=`</tbody></table></div><div class="mtx-legend">${legend}</div>`;
  const body=document.getElementById("matrixBody");
  body.innerHTML=h;
  body.querySelectorAll("td.cell[data-strat]").forEach(td=>td.onclick=()=>openStrategy(td.dataset.strat, td.dataset.asset));
}

/* ---------- composite forward track (append-only live record) ---------- */
async function loadCompositeTrack(){
  const box=document.getElementById("compositeTrack");
  if(!box) return;
  let d;
  try{ d=await (await fetch("/api/forward_track")).json(); }
  catch(e){ return; }
  if(!d || d.error || !d.rows) return;
  const col=v=>v==null?"var(--mut)":v>=0?"var(--pos)":"var(--neg)";
  const maxDays=Math.max(0,...d.rows.map(r=>r.days||0));
  const rows=d.rows.map(r=>`<tr>
      <td class="rowhead" style="min-width:260px">${r.name}</td>
      <td class="cell num" style="color:${col(r.return)}">${r.return==null?"–":r.return+"%"}</td>
      <td class="cell num" style="color:${col(r.sharpe)}">${r.sharpe==null?"–":r.sharpe}</td>
      <td class="cell num" style="color:var(--neg)">${r.max_dd==null?"–":r.max_dd+"%"}</td>
      <td class="cell num muted">${r.days}</td></tr>`).join("");
  box.innerHTML=`<div class="card" style="padding:16px 18px;margin-bottom:16px;border:1px solid var(--gold)">
    <div style="display:flex;gap:28px;align-items:baseline;flex-wrap:wrap;margin-bottom:${maxDays?'10px':'0'}">
      <div><h3 style="margin:0">Portfolio Composites · Live Forward Record</h3>
        <div class="muted" style="font-size:12px">Append-only: each day's return is recorded once and frozen, never recomputed. The only true out-of-sample evidence for these books.</div></div>
      <div><div class="ml">Inception</div><div class="mv" style="font-size:16px">${d.inception}</div></div>
      <div><div class="ml">Days recorded</div><div class="mv" style="font-size:16px">${maxDays}</div></div>
    </div>
    ${maxDays? `<div class="matrix-wrap"><table class="mtx" style="font-size:12.5px"><thead><tr>
      <th class="rowhead corner">Composite</th><th>Return %</th><th>Sharpe</th><th>Max DD %</th><th>Days</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`
      : `<div class="muted" style="font-size:13px;padding:4px 0">Recording begins at the next market close. These composites were frozen on ${d.inception}; genuine out-of-sample results accrue from that date, so there is nothing to show yet. Backtest metrics are on the Backtest and Strategy Matrix tabs.</div>`}
    </div>`;
}

/* ---------- forward test ---------- */
let FWD=null, FWD_SORT="sharpe";
async function loadForward(){
  loadCompositeTrack();
  const body=document.getElementById("forwardBody");
  let d;
  try{ d=await (await fetch("/api/forward_test")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d && d.computing){
    body.innerHTML=`<div class="loading">Computing out-of-sample performance across the full universe plus pairs (~2,400 combinations). It runs once then caches; this can take a few minutes. Auto-refreshing…</div>`;
    setTimeout(loadForward, 12000); return;
  }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  FWD=d;
  renderForward();
}
function renderForward(){
  const rows=[...FWD.rows].sort((a,b)=> (b[FWD_SORT]??-1e9)-(a[FWD_SORT]??-1e9));
  const days=FWD.rows[0]?FWD.rows[0].days:0;
  const col=v=>v==null?"":v>=0?"var(--pos)":"var(--neg)";
  const hd=(k,l)=>`<th class="sortable" data-k="${k}" style="cursor:pointer${FWD_SORT===k?';color:var(--gold)':''}">${l}${FWD_SORT===k?' ▾':''}</th>`;
  let h=`<div class="card" style="padding:16px 18px;margin-bottom:16px">
    <div style="display:flex;gap:28px;align-items:baseline;flex-wrap:wrap">
      <div><div class="ml">Tracking since</div><div class="mv" style="font-size:16px">${FWD.start}</div></div>
      <div><div class="ml">Out-of-sample days</div><div class="mv" style="font-size:16px">${days}</div></div>
      <div><div class="ml">Combinations tracked</div><div class="mv" style="font-size:16px">${FWD.n}</div></div>
      <div class="muted" style="font-size:12px;max-width:420px">Ranked by out-of-sample ${FWD_SORT}. Small samples so far: treat as accruing evidence, not proof.</div>
    </div></div>
    <div class="matrix-wrap"><table class="mtx" style="font-size:12.5px"><thead><tr>
      <th class="rowhead corner">Strategy · Asset</th>${hd("return","Return %")}${hd("sharpe","Sharpe")}${hd("sortino","Sortino")}${hd("max_dd","Max DD %")}${hd("rr","Return/Risk")}<th>Days</th></tr></thead><tbody>`;
  for(const r of rows){
    h+=`<tr class="fwd-row" data-strat="${r.strategy_id}" data-asset="${r.asset}" style="cursor:pointer">
      <td class="rowhead" style="min-width:230px">${r.strategy} · <b>${r.asset}</b></td>
      <td class="cell num" style="color:${col(r.return)}">${r.return}%</td>
      <td class="cell num" style="color:${col(r.sharpe)}">${r.sharpe}</td>
      <td class="cell num" style="color:${col(r.sortino)}">${r.sortino}</td>
      <td class="cell num" style="color:var(--neg)">${r.max_dd}%</td>
      <td class="cell num">${r.rr==null?"–":r.rr}</td>
      <td class="cell num muted">${r.days}</td></tr>`;
  }
  h+=`</tbody></table></div>`;
  const body=document.getElementById("forwardBody"); body.innerHTML=h;
  body.querySelectorAll("th.sortable").forEach(th=>th.onclick=()=>{ FWD_SORT=th.dataset.k; renderForward(); });
  body.querySelectorAll("tr.fwd-row").forEach(tr=>tr.onclick=()=>openForwardChart(tr.dataset.strat, tr.dataset.asset));
}

/* forward-test chart modal — shows the out-of-sample equity curve since the
   tracking start (NOT the in-sample backtest). */
function closeFwdModal(){ document.getElementById("fwdModal").classList.add("hidden"); }
document.getElementById("fwdModalClose").onclick=closeFwdModal;
document.getElementById("fwdModal").onclick=e=>{ if(e.target.id==="fwdModal") closeFwdModal(); };
document.addEventListener("keydown",e=>{ if(e.key==="Escape") closeFwdModal(); });

async function openForwardChart(strat, asset){
  const modal=document.getElementById("fwdModal");
  const body=document.getElementById("fwdModalBody");
  document.getElementById("fwdModalTitle").textContent="Forward Test";
  document.getElementById("fwdModalSub").textContent="Out-of-sample equity since tracking start";
  body.innerHTML=`<div class="loading">Loading forward test for ${asset}…</div>`;
  modal.classList.remove("hidden");
  let d;
  try{ d=await (await fetch(`/api/forward_series?strategy=${encodeURIComponent(strat)}&instrument=${encodeURIComponent(asset)}`)).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  document.getElementById("fwdModalTitle").textContent=`${d.strategy} · ${d.asset}`;
  document.getElementById("fwdModalSub").textContent=`Out-of-sample since ${d.start} · ${d.days} trading days · net of costs`;
  const col=v=>v>=0?"var(--pos)":"var(--neg)";
  body.innerHTML=`
    <div class="mrow" style="display:flex;gap:26px;flex-wrap:wrap;margin:4px 0 14px">
      <div class="metric"><div class="ml">Forward Return</div><div class="mv" style="color:${col(d.return)}">${d.return}%</div></div>
      <div class="metric"><div class="ml">Forward Sharpe</div><div class="mv" style="color:${col(d.sharpe)}">${d.sharpe}</div></div>
      <div class="metric"><div class="ml">Forward Sortino</div><div class="mv" style="color:${col(d.sortino)}">${d.sortino}</div></div>
      <div class="metric"><div class="ml">Max Drawdown</div><div class="mv red">${d.max_dd}%</div></div>
    </div>
    <div id="fwdChart" style="height:400px"></div>
    <p class="muted" style="font-size:12px;margin-top:10px">Gold is the strategy; the faint dashed line is buy &amp; hold on the same asset over the same window. This is the honest out-of-sample record since ${d.start}, a small sample so far, not the backtest.</p>`;
  Plotly.newPlot("fwdChart",[
    {x:d.dates,y:d.benchmark_pct,type:"scatter",mode:"lines",name:"Buy & Hold",
      line:{color:"#5a6677",width:1.2,dash:"dash"}},
    {x:d.dates,y:d.equity_pct,type:"scatter",mode:"lines",name:d.strategy,
      line:{color:"#cf9f45",width:2}},
  ],baseLayout({yaxis:{...axis,ticksuffix:"%"},showlegend:true,
    legend:{orientation:"h",y:1.08,x:0,font:{size:11}}}),PLOT_CFG);
}

/* ---------- analytics (monte carlo + surfaces) ---------- */
async function loadAnalytics(){
  const lib=await (await fetch("/api/strategy_library")).json();
  const sp=document.getElementById("anStrat");
  sp.innerHTML=lib.strategies.map(s=>`<option value="${s.id}">${s.name}</option>`).join("");
  if([...sp.options].some(o=>o.value==="reversal_7")) sp.value="reversal_7";
  const ap=document.getElementById("anAsset");
  let opts="";
  for(const [g,syms] of Object.entries(lib.instrument_groups)) opts+=`<optgroup label="${g}">`+syms.map(s=>`<option value="${s}">${s}</option>`).join("")+`</optgroup>`;
  ap.innerHTML=opts; ap.value="AUDUSD";
  sp.onchange=renderAnalytics; ap.onchange=renderAnalytics;
  renderAnalytics();
}
async function renderAnalytics(){
  const strat=document.getElementById("anStrat").value, asset=document.getElementById("anAsset").value;
  const body=document.getElementById("analyticsBody");
  body.innerHTML=`<div class="loading">Running 2,000 Monte Carlo paths and computing surfaces for ${strat} on ${asset}…</div>`;
  let a,S;
  try{ [a,S]=await Promise.all([
    fetch(`/api/analytics?strategy=${encodeURIComponent(strat)}&instrument=${encodeURIComponent(asset)}`).then(r=>r.json()),
    fetch(`/api/surfaces?instrument=${encodeURIComponent(asset)}`).then(r=>r.json())
  ]); }catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(a.error){ body.innerHTML=`<div class="loading">${a.error}</div>`; return; }
  const mc=a.mc, col=v=>v>=0?"var(--pos)":"var(--neg)";
  body.innerHTML=`
    <div class="decision-banner">
      <div><div class="ml">Median 1y return</div><div class="mv" style="font-size:24px;color:${col(mc.median_return_pct)}">${mc.median_return_pct>=0?"+":""}${mc.median_return_pct}%</div></div>
      <div style="border-left:1px solid var(--line);padding-left:20px"><div class="ml">5th / 95th pct</div><div class="mv" style="font-size:18px">${mc.p5_return_pct}% / +${mc.p95_return_pct}%</div></div>
      <div style="border-left:1px solid var(--line);padding-left:20px"><div class="ml">Chance of loss (1y)</div><div class="mv" style="font-size:18px;color:var(--warn)">${mc.prob_loss_pct}%</div></div>
      <div style="border-left:1px solid var(--line);padding-left:20px"><div class="ml">Median / worst max DD</div><div class="mv" style="font-size:18px;color:var(--neg)">${mc.median_max_dd_pct}% / ${mc.worst_max_dd_pct}%</div></div>
    </div>
    <div class="card"><h3>Monte Carlo — range of 1-year outcomes</h3><div class="sub">2,000 block-bootstrap paths from the strategy's own daily returns. The shaded cone is the 5th to 95th percentile, the line is the median. A single backtest is just one of these paths.</div>
      <div id="mcFan" style="height:380px"></div></div>
    <div class="card-row">
      <div class="card"><h3>Return Distribution</h3><div class="sub">Daily returns · skew ${a.dist.skew} · excess kurtosis ${(a.dist.kurt-3).toFixed(1)}</div><div id="anDist" style="height:260px"></div></div>
      <div class="card"><h3>Rolling Sharpe</h3><div class="sub">126-day window</div><div id="anRS" style="height:260px"></div></div>
    </div>
    <div class="sec-title">3D Quant Surfaces · ${asset}</div>
    <div class="surf-grid">
      ${surfDiv("sTail","Tail-Exponent Surface","Hill index over window × order statistic — fat-tail risk")}
      ${surfDiv("sVol","Volatility Surface","Implied vol over strike × expiry (SPY options)")}
      ${surfDiv("sGamma","Gamma Surface","Option gamma over spot × maturity")}
      ${surfDiv("sCharm","Charm Surface","Delta decay over spot × maturity")}
    </div>`;
  const days=[...Array(mc.days).keys()];
  const band=(lo,hi,c)=>[
    {x:days,y:mc.bands[hi],type:"scatter",mode:"lines",line:{width:0},showlegend:false,hoverinfo:"skip"},
    {x:days,y:mc.bands[lo],type:"scatter",mode:"lines",line:{width:0},fill:"tonexty",fillcolor:c,showlegend:false,hoverinfo:"skip"}];
  const traces=[...band("5","95","rgba(109,151,207,.12)"),...band("25","75","rgba(109,151,207,.22)"),
    {x:days,y:mc.bands["50"],type:"scatter",mode:"lines",line:{color:"#6d97cf",width:2.4},name:"median"}];
  (mc.sample_paths||[]).slice(0,18).forEach(p=>traces.push({x:days,y:p,type:"scatter",mode:"lines",line:{color:"#c6a15b",width:0.6},opacity:.22,showlegend:false,hoverinfo:"skip"}));
  Plotly.newPlot("mcFan",traces,baseLayout({yaxis:{...axis,ticksuffix:"%"},xaxis:{...axis,title:"trading days forward"}}),PLOT_CFG);
  const e=a.dist.edges, centers=e.slice(0,-1).map((x,i)=>(x+e[i+1])/2);
  Plotly.newPlot("anDist",[{x:centers,y:a.dist.counts,type:"bar",marker:{color:"#6d97cf"}}],baseLayout({xaxis:{...axis,title:"daily return %"},bargap:0.02}),PLOT_CFG);
  Plotly.newPlot("anRS",[{x:a.rolling_sharpe.dates,y:a.rolling_sharpe.values,type:"scatter",mode:"lines",line:{color:"#cf9f45",width:1.3}}],baseLayout({}),PLOT_CFG);
  if(!S.error){
    plotSurface("sTail",S.tail); plotSurface("sVol",S.vol,"Viridis");
    plotSurface("sGamma",S.gamma); plotSurface("sCharm",S.charm,[[0,"#0b2b4a"],[.5,"#2a7de1"],[1,"#f9e07f"]]);
  }
}
const SURF_SCALE=[[0,"#1a1140"],[.3,"#7a2a8f"],[.55,"#c73e6b"],[.78,"#f5844a"],[1,"#f9e07f"]];
function surfDiv(id,title,sub){return `<div class="card"><h3>${title}</h3><div class="sub">${sub}</div><div id="${id}" style="height:340px"></div></div>`;}
function plotSurface(id,Sf,scale){
  const el=document.getElementById(id); if(!el) return;
  if(!Sf){el.innerHTML=`<div class="loading">No data feed available — abstained.</div>`;return;}
  Plotly.newPlot(id,[{type:"surface",x:Sf.x,y:Sf.y,z:Sf.z,colorscale:scale||SURF_SCALE,showscale:false,contours:{z:{show:true,usecolormap:true}}}],
    {paper_bgcolor:"transparent",font:{color:"#7c8698",size:10},margin:{l:0,r:0,t:0,b:0},
     scene:{xaxis:{title:Sf.xlabel||"",gridcolor:"#2a3341",backgroundcolor:"transparent",showbackground:false},
       yaxis:{title:Sf.ylabel||"",gridcolor:"#2a3341",backgroundcolor:"transparent",showbackground:false},
       zaxis:{title:Sf.zlabel||"",gridcolor:"#2a3341",backgroundcolor:"transparent",showbackground:false},
       camera:{eye:{x:1.6,y:-1.5,z:.9}}}},PLOT_CFG);
}

/* ---------- pairs trading (stat-arb) ---------- */
async function loadPairs(){
  const body=document.getElementById("pairsBody");
  let d;
  try{ d=await (await fetch("/api/pairs")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  const vcol=v=>v==="robust"?"var(--pos)":v==="inconclusive"?"var(--warn)":"var(--neg)";
  const ko=(d.pairs||[]).find(r=>r.a==="KO");
  const koVerd=ko?(ko.cagr<0?`<b style="color:var(--neg)">it loses money</b>`:`<b style="color:var(--warn)">it makes essentially nothing</b>`):"";
  const koTxt=ko?`The famous KO/PEP pair itself comes in at Sharpe ${ko.sharpe}, CAGR ${ko.cagr}%/yr — ${koVerd} net of costs.`:"";
  let h=`<div class="card" style="padding:16px 18px;margin-bottom:16px;border-left:3px solid var(--neg)">
    <div class="ml" style="margin-bottom:6px">The honest verdict</div>
    <div style="font-size:13.5px;line-height:1.6">The viral "46,000% since 1972" figure is survivorship + cherry-picking, and it ignores shorting costs. Tested honestly across <b>${d.n}</b> pairs, net of ${d.cost_bps}bp/side + ${Math.round(d.borrow_annual*100)}% borrow and deflated by the number of pairs:
      <b style="color:${d.n_robust>0?'var(--pos)':'var(--neg)'}">${d.n_robust} of ${d.n} are robust (DSR&gt;95%)</b>, ${d.n_inconclusive} inconclusive, median Sharpe <b>${d.median_sharpe}</b>. ${koTxt}
      This edge was real decades ago but has been largely arbitraged away. <b>Not something to trade mechanically.</b></div></div>`;
  const rows=(d.pairs||[]).map(r=>{
    const divergent=r.z_now!=null&&Math.abs(r.z_now)>=(d.z_entry||2);
    return `<tr>
      <td><b>${r.a} / ${r.b}</b></td>
      <td class="num muted">${r.years}y</td>
      <td class="num">${r.corr}</td>
      <td class="num muted">${r.half_life!=null?r.half_life+"d":"–"}</td>
      <td class="num" style="color:${r.cagr>=0?'var(--pos)':'var(--neg)'}">${r.cagr}%</td>
      <td class="num">${r.sharpe!=null?r.sharpe:"–"}</td>
      <td class="num" style="color:var(--neg)">${r.max_dd}%</td>
      <td class="num" style="color:${vcol(r.verdict)};font-weight:600">${r.dsr!=null?(r.dsr*100).toFixed(0)+"%":"–"}</td>
      <td class="num" style="color:${divergent?'var(--gold)':'var(--mut)'}">${r.z_now!=null?r.z_now:"–"}</td>
      <td class="muted" style="font-size:11px">${divergent?r.signal:"—"}</td></tr>`;
  }).join("");
  h+=`<div class="card"><h3>All Pairs · net of costs · DSR-deflated</h3>
    <div class="sub">Sorted by Sharpe. z-now is today's divergence (|z|&ge;${d.z_entry} = stretched); the signal names the laggard to buy / leader to short IF you believed in reversion. DSR colour: red overfit / amber inconclusive / green robust.</div>
    <div style="overflow-x:auto"><table class="labtable"><thead><tr>
      <th>Pair</th><th>Window</th><th>Corr</th><th>Half-life</th><th>CAGR</th><th>Sharpe</th><th>Max&nbsp;DD</th><th>DSR</th><th>z&nbsp;now</th><th>Signal</th></tr></thead>
      <tbody>${rows}</tbody></table></div></div>`;
  body.innerHTML=h;
}

/* ---------- congress trades ---------- */
let CONGRESS=null;
async function loadCongress(){
  const body=document.getElementById("congressBody");
  try{ CONGRESS=await (await fetch("/api/congress")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(CONGRESS.error){ body.innerHTML=`<div class="loading">${CONGRESS.error}</div>`; return; }
  if(!CONGRESS.configured){ body.innerHTML=`<div class="loading">No FMP key configured, congressional data needs the FMP_API_KEY (already in your env for the deployed app).</div>`; return; }
  document.getElementById("congChamber").onchange=renderCongress;
  document.getElementById("congType").onchange=renderCongress;
  renderCongress();
}
function renderCongress(){
  const ch=document.getElementById("congChamber").value;
  const ty=document.getElementById("congType").value;
  let rows=(CONGRESS.trades||[]).filter(t=>(!ch||t.chamber===ch)&&(!ty||(t.type||"").toLowerCase().startsWith(ty[0])));
  const tcol=t=>{const s=(t||"").toLowerCase();return s.startsWith("p")||s.startsWith("buy")?"var(--pos)":s.startsWith("s")?"var(--neg)":"var(--mut)";};
  const top=(CONGRESS.top_tickers||[]).filter(a=>a.ticker);
  const chips=top.slice(0,12).map(a=>{
    const net=a.buys-a.sells, c=net>0?"var(--pos)":net<0?"var(--neg)":"var(--mut)";
    return `<div class="dir-chip" style="background:${c}22;color:${c};font-size:12px">${a.ticker} · ${a.buys}B/${a.sells}S</div>`;
  }).join("");
  const body=rows.slice(0,200).map(t=>`<tr>
      <td style="white-space:nowrap">${t.name}<div class="muted" style="font-size:10px">${t.chamber}${t.district?" · "+t.district:""}</div></td>
      <td><b>${t.ticker||"—"}</b><div class="muted" style="font-size:10px">${(t.asset||"").slice(0,32)}</div></td>
      <td style="color:${tcol(t.type)};font-weight:700;white-space:nowrap">${t.type||""}</td>
      <td class="num" style="white-space:nowrap">${t.amount||""}</td>
      <td class="muted" style="white-space:nowrap">${t.transactionDate||""}</td>
      <td class="muted" style="white-space:nowrap">${t.disclosureDate||""}${t.link?` · <a href="${t.link}" target="_blank" rel="noopener" style="color:var(--blue)">src</a>`:""}</td></tr>`).join("");
  const net=CONGRESS.net||{};
  const chip2=(a,sign)=>`<div class="dir-chip" style="background:${sign>0?'var(--pos)':'var(--neg)'}22;color:${sign>0?'var(--pos)':'var(--neg)'};font-size:12px">${a.ticker} ${a.net>0?'+':''}${a.net}</div>`;
  const netStrip=`<div class="card" style="padding:14px 18px;margin-bottom:16px">
      <div style="display:flex;gap:30px;flex-wrap:wrap;align-items:center;margin-bottom:10px">
        <div><div class="ml">Disclosed buys</div><div class="mv" style="color:var(--pos)">${net.buys||0}</div></div>
        <div><div class="ml">Disclosed sells</div><div class="mv" style="color:var(--neg)">${net.sells||0}</div></div>
        <div><div class="ml">Net tilt</div><div class="mv" style="color:${(net.buys||0)>=(net.sells||0)?'var(--pos)':'var(--neg)'}">${(net.buys||0)-(net.sells||0)>=0?'+':''}${(net.buys||0)-(net.sells||0)}</div></div>
        <div class="muted" style="font-size:11px;max-width:300px">Net buy/sell tilt across the recent disclosure feed. Lagged up to 45 days, directional colour, not a signal.</div>
      </div>
      <div style="display:flex;gap:26px;flex-wrap:wrap">
        <div><div class="ml" style="margin-bottom:5px">Most net-bought</div><div style="display:flex;gap:6px;flex-wrap:wrap">${(net.net_bought||[]).map(a=>chip2(a,1)).join("")||'<span class="muted">—</span>'}</div></div>
        <div><div class="ml" style="margin-bottom:5px">Most net-sold</div><div style="display:flex;gap:6px;flex-wrap:wrap">${(net.net_sold||[]).map(a=>chip2(a,-1)).join("")||'<span class="muted">—</span>'}</div></div>
      </div></div>`;
  const ins=(CONGRESS.insider||[]);
  const insRows=ins.map(i=>`<tr>
      <td><b>${i.ticker||"—"}</b></td>
      <td style="font-size:12px">${i.name||""}<div class="muted" style="font-size:10px">${i.role||""}</div></td>
      <td style="color:${(i.side||'').toLowerCase().startsWith('b')?'var(--pos)':'var(--neg)'};font-weight:700">${i.side||""}</td>
      <td class="num">${(i.shares||0).toLocaleString()}</td>
      <td class="num">${i.value?('$'+Number(i.value).toLocaleString()):(i.formType||'')}</td>
      <td class="muted" style="font-size:11px">${i.filed||""}</td></tr>`).join("");
  const insCard=`<div class="card" style="margin-top:16px"><h3>Corporate Insider Trades <span class="badge-insample" style="vertical-align:middle">PUBLIC RECORD</span></h3>
      <div class="sub">Recent exec/director Form-4 filings (FMP). Price $0 = a grant/award, not an open-market buy. Separate dataset from Congress.</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Ticker</th><th>Insider</th><th>Side</th><th>Shares</th><th>Value / Form</th><th>Filed</th></tr></thead>
      <tbody>${insRows||`<tr><td colspan=6 class="muted">No insider filings.</td></tr>`}</tbody></table></div></div>`;
  document.getElementById("congressBody").innerHTML=`
    ${netStrip}
    <div class="card" style="padding:14px 18px;margin-bottom:16px">
      <div class="ml" style="margin-bottom:8px">Most-active tickers in this feed (B = disclosed buys, S = sells)</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">${chips||'<span class="muted">—</span>'}</div>
      <div class="muted" style="font-size:11px;margin-top:10px">${rows.length} of ${CONGRESS.n} recent disclosures · as of ${CONGRESS.as_of}</div></div>
    <div class="card"><h3>Recent Disclosures</h3><div class="sub">Newest first · amounts are disclosed ranges · click "src" for the official filing</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Member</th><th>Ticker / Asset</th><th>Type</th><th>Amount</th><th>Traded</th><th>Disclosed</th></tr></thead>
      <tbody>${body||`<tr><td colspan=6 class="muted">No matching disclosures.</td></tr>`}</tbody></table></div></div>
    ${insCard}`;
}

/* ---------- news analyst (experimental LLM research) ---------- */
async function initNews(){
  const sel=document.getElementById("newsPicker");
  try{
    const lib=await (await fetch("/api/strategy_library")).json();
    const g=lib.instrument_groups||{};
    const want=["Stocks","ETFs","Crypto","Commodities","Indices"];
    let html="";
    want.forEach(k=>{ if(g[k]) html+=`<optgroup label="${k}">`+g[k].map(s=>`<option value="${s}">${s}</option>`).join("")+`</optgroup>`; });
    sel.innerHTML=html||`<option value="NVDA">NVDA</option>`;
  }catch(e){ sel.innerHTML=["NVDA","AAPL","MSFT","TSLA","BTCUSD"].map(s=>`<option>${s}</option>`).join(""); }
  if([...sel.options].some(o=>o.value==="NVDA")) sel.value="NVDA";
  sel.onchange=()=>loadNews(sel.value);
  loadNews(sel.value);
}
async function loadNews(ticker){
  const body=document.getElementById("newsBody");
  body.innerHTML=`<div class="loading">Fetching headlines for ${ticker} and asking the analyst…</div>`;
  let d;
  try{ d=await (await fetch(`/api/news?ticker=${encodeURIComponent(ticker)}`)).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  const v=d.view||{};
  const scol=s=>s==="bullish"?"var(--pos)":s==="bearish"?"var(--neg)":"var(--mut)";
  let viewHTML;
  if(v.configured===false){
    viewHTML=`<div class="card"><h3>LLM View</h3><div class="sub" style="padding-bottom:14px">The headlines below are live. To enable the LLM sentiment read, set an <code>ANTHROPIC_API_KEY</code> in the environment (and, optionally, <code>ANTHROPIC_MODEL</code>, default <code>claude-haiku-5-5</code>). The analyst then summarises these headlines, as research only, never a trade trigger.</div></div>`;
  } else if(v.error){
    viewHTML=`<div class="card"><h3>LLM View</h3><div class="sub" style="padding-bottom:14px">LLM unavailable: ${v.error}</div></div>`;
  } else {
    viewHTML=`<div class="card"><h3>LLM View <span class="muted" style="font-weight:400;font-size:11px">${v.model||""}</span></h3>
      <div style="padding:12px 18px 18px">
        <div style="display:flex;gap:14px;align-items:center;margin-bottom:10px">
          <div class="dir-chip" style="background:${scol(v.stance)}22;color:${scol(v.stance)};font-size:15px">${(v.stance||"—").toUpperCase()}</div>
          <div class="muted" style="font-size:12px">confidence: ${v.confidence||"—"}</div>
        </div>
        <div style="font-size:14px;line-height:1.5;margin-bottom:12px">${v.summary||""}</div>
        ${Array.isArray(v.drivers)&&v.drivers.length?`<div class="ml" style="margin-bottom:6px">Key drivers</div><ul style="margin:0 0 12px 18px;font-size:13px;line-height:1.6">${v.drivers.map(x=>`<li>${x}</li>`).join("")}</ul>`:""}
        ${v.what_would_change_view?`<div class="ml">What would change the view</div><div style="font-size:13px;margin-top:4px">${v.what_would_change_view}</div>`:""}
        <div class="muted" style="font-size:11px;margin-top:14px;border-top:1px solid var(--line-2);padding-top:10px">LLM-generated from the headlines below. Research commentary, not investment advice and not a trade signal.</div>
      </div></div>`;
  }
  const heads=(d.headlines||[]).map(h=>`<tr><td style="font-size:13px">${h.title}</td><td class="muted" style="font-size:11px;white-space:nowrap">${h.source||""}</td><td class="muted" style="font-size:11px;white-space:nowrap">${h.date||""}</td></tr>`).join("");
  body.innerHTML=`${viewHTML}
    <div class="card" style="margin-top:16px"><h3>Recent Headlines · ${d.ticker}</h3>
      <div class="sub">Live from Google News (search: "${d.query}") · ${d.as_of}</div>
      <div style="overflow-x:auto"><table class="labtable"><tbody>${heads||`<tr><td class="muted">No headlines found.</td></tr>`}</tbody></table></div></div>`;
}

/* ---------- macro & energy monitor ---------- */
async function loadMacro(){
  const body=document.getElementById("macroBody");
  let d;
  try{ d=await (await fetch("/api/macro")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">Macro data unavailable: ${d.error}</div>`; return; }
  const fmt=(c)=> c.value==null?"–":(c.value.toLocaleString(undefined,{maximumFractionDigits:2})+(c.unit==="%"?"%":""));
  const tone=t=>t==="pos"?"var(--pos)":t==="neg"?"var(--neg)":t==="warn"?"var(--warn)":"var(--mut)";
  const stat=(c)=>`<div class="metric"><div class="ml">${c.label}${c.unit&&c.unit!=="%"?` <span style="opacity:.6">${c.unit}</span>`:""}</div>
      <div class="mv">${fmt(c)}</div>${c.date?`<div class="muted" style="font-size:10px">${c.date}</div>`:""}</div>`;
  const r=d.risk, e=d.energy;
  let h=`<div class="card" style="padding:14px 18px;margin-bottom:16px">
      <div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center">
        ${d.flags.map(f=>`<div class="dir-chip" style="background:${tone(f.tone)}22;color:${tone(f.tone)};font-size:12px">${f.k}: ${f.v}</div>`).join("")}
        <div class="muted" style="font-size:11px;margin-left:auto">as of ${d.as_of}</div>
      </div></div>
    <div class="card-row">
      <div class="card"><h3>Rates &amp; Curve</h3><div class="sub">US Treasury yields · Fed funds</div>
        <div class="mgrid" style="grid-template-columns:repeat(3,1fr);padding:4px 2px">
          ${d.rates.map(stat).join("")}${stat(d.curve)}</div>
        <div class="muted" style="font-size:11px;padding:0 2px">Yield-curve slope: 10Y minus 2Y Treasury yield (%), weekly. Below 0 = inverted, a classic recession lead indicator.</div>
        <div id="mcCurve" style="height:160px"></div></div>
      <div class="card"><h3>Inflation &amp; Labor</h3><div class="sub">Breakevens · CPI · unemployment</div>
        <div class="mgrid" style="grid-template-columns:repeat(3,1fr);padding:4px 2px">
          ${stat(r.breakeven)}${stat(r.cpi_yoy)}${stat(r.unemployment)}${stat(r.dollar)}</div>
        <div class="muted" style="font-size:11px;padding:0 2px">10-year US Treasury yield (%), weekly. The benchmark long rate: up = tighter money / cheaper bonds.</div>
        <div id="mcUST" style="height:160px"></div></div>
    </div>
    <div class="card-row">
      <div class="card"><h3>Risk &amp; Credit</h3><div class="sub">Credit spreads · vol · financial conditions</div>
        <div class="mgrid" style="grid-template-columns:repeat(3,1fr);padding:4px 2px">
          ${stat(r.hy_oas)}${stat(r.vix)}${stat(r.nfci)}</div>
        <div class="muted" style="font-size:11px;padding:0 2px">High-yield credit spread (OAS, %), weekly. Extra yield junk bonds pay over Treasuries; higher = more credit stress / risk-off.</div>
        <div id="mcHY" style="height:140px"></div>
        <div class="muted" style="font-size:11px;padding:6px 2px 0">VIX, weekly. Equity's implied volatility ("fear gauge"); spikes mark market stress.</div>
        <div id="mcVIX" style="height:140px"></div></div>
      <div class="card"><h3>Energy (EIA)</h3><div class="sub">Crude &amp; natural gas, spot &amp; inventories</div>
        <div class="mgrid" style="grid-template-columns:repeat(2,1fr);padding:4px 2px">
          ${stat(e.wti)}${stat(e.brent)}${stat(e.natgas)}${stat(e.crude_stocks)}</div>
        <div class="muted" style="font-size:11px;padding:0 2px">WTI crude oil spot price ($/barrel), weekly.</div>
        <div id="mcWTI" style="height:140px"></div>
        <div class="muted" style="font-size:11px;padding:6px 2px 0">Henry Hub natural gas spot price ($/MMBtu), weekly.</div>
        <div id="mcNG" style="height:140px"></div></div>
    </div>
    <div id="macroSignals"><div class="loading">Backtesting macro overlays on equity…</div></div>`;
  body.innerHTML=h;
  loadMacroSignals();
  const line=(id,s,rgb,suffix="")=>{
    const el=document.getElementById(id); if(!el) return;
    if(!s||!s.values||!s.values.length){el.innerHTML=`<div class="loading" style="font-size:11px">no series</div>`;return;}
    Plotly.newPlot(id,[{x:s.dates,y:s.values,type:"scatter",mode:"lines",
      line:{color:`rgb(${rgb})`,width:1.6},fill:"tozeroy",fillcolor:`rgba(${rgb},.08)`}],
      baseLayout({yaxis:{...axis,ticksuffix:suffix},margin:{l:44,r:10,t:8,b:24}}),PLOT_CFG);
  };
  const C=d.charts;
  line("mcCurve",C.curve,"207,159,69","%");
  line("mcUST",C.ust10y,"109,151,207","%");
  line("mcHY",C.hy_oas,"215,107,99","%");
  line("mcVIX",C.vix,"154,127,209");
  line("mcWTI",C.wti,"79,174,130");
  line("mcNG",C.natgas,"91,182,199");
}

async function loadMacroSignals(){
  const box=document.getElementById("macroSignals");
  if(!box) return;
  let d;
  try{ d=await (await fetch("/api/macro_signals")).json(); }
  catch(e){ box.innerHTML=""; return; }
  if(d.error||!d.signals){ box.innerHTML=""; return; }
  const vcol=v=>v==="robust"?"var(--pos)":v==="inconclusive"?"var(--warn)":v==="baseline"?"var(--mut)":"var(--neg)";
  const rows=d.signals.map(s=>{
    if(s.error) return `<tr><td>${s.name}</td><td colspan=7 class="muted">${s.error}</td></tr>`;
    const bh=s.bh_cagr!=null?`<span class="muted">${s.bh_cagr}%</span>`:"–";
    return `<tr><td><b>${s.name}</b><div class="muted" style="font-size:11px">${s.desc}</div></td>
      <td class="num">${s.years}y</td>
      <td class="num" style="color:${s.cagr>=0?'var(--pos)':'var(--neg)'}">${s.cagr}%</td>
      <td class="num">${bh}</td>
      <td class="num" style="color:var(--neg)">${s.max_dd}%</td>
      <td class="num">${s.sharpe??'–'}</td>
      <td class="num">${s.pct_invested}%</td>
      <td class="num" style="color:${vcol(s.verdict)};font-weight:600">${s.dsr!=null?(s.dsr*100).toFixed(0)+'%':'–'} ${s.verdict!=='baseline'?s.verdict:''}</td></tr>`;
  }).join("");
  box.innerHTML=`<div class="card" style="margin-top:16px"><h3>Macro Overlays on Equity (SPY)</h3>
    <div class="sub">Each overlay holds SPY only while a macro "risk-on" condition holds, else sits in cash at the live T-bill rate. Backtested over the window where the signal exists, deflated for the 3 overlays tried.</div>
    <div style="overflow-x:auto;padding:4px 2px"><table class="labtable"><thead><tr>
      <th>Overlay</th><th>Window</th><th>CAGR</th><th>vs&nbsp;B&amp;H</th><th>Max&nbsp;DD</th><th>Sharpe</th><th>%&nbsp;Inv</th><th>DSR</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <p class="muted" style="font-size:12px;margin-top:8px">${d.note} These are drawdown-control tools, not return boosters: the honest read is whether the DSR clears <i>and</i> the smaller drawdown is worth the lost upside. Short FRED history here keeps samples small, treat as suggestive.</p></div>`;
}

/* ---------- data quality / anomaly ---------- */
async function loadAnomaly(){
  const body=document.getElementById("anomalyBody");
  let d;
  try{ d=await (await fetch("/api/anomaly")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">${d.error}</div>`; return; }
  const m=d.market||{};
  const col=v=>v>=0?"var(--pos)":"var(--neg)";
  const scorePct=m.ok?Math.round((m.score||0)*100):null;
  const stateCol=m.is_anomalous?"var(--neg)":(scorePct>=90?"var(--warn)":"var(--pos)");
  const stateTxt=m.ok?(m.is_anomalous?"ANOMALOUS":"NORMAL"):"—";
  // header banner
  let h=`<div class="card" style="padding:16px 18px;margin-bottom:16px">
    <div style="display:flex;gap:30px;align-items:center;flex-wrap:wrap">
      <div><div class="ml">Market regime (today)</div>
        <div class="dir-chip" style="background:${stateCol}22;color:${stateCol};display:inline-block;font-size:15px;margin-top:4px">${stateTxt}</div></div>
      <div><div class="ml">Cross-sectional anomaly score</div><div class="mv" style="font-size:20px;color:${stateCol}">${scorePct!=null?scorePct+"%":"—"}</div></div>
      <div><div class="ml">Robust Mahalanobis (today)</div><div class="mv" style="font-size:20px">${m.latest_dist??"—"}<span class="muted" style="font-size:12px"> / thr ${m.threshold??"—"}</span></div></div>
      <div><div class="ml">Bad ticks cleaned</div><div class="mv" style="font-size:20px">${d.total_bad_ticks}</div></div>
      <div><div class="ml">LOF outlier days</div><div class="mv" style="font-size:20px">${d.lof_outlier_days??"—"}</div></div>
      <div class="muted" style="font-size:12px;max-width:360px">Score is the chi-square CDF of today's robust squared distance across ${m.p||"the"} assets, how extreme the joint move is versus the last year. High = de-risk, a complement to the jump-model regime, not a trade signal.</div>
    </div></div>`;
  // anomaly distance time series
  h+=`<div class="card"><h3>Market Anomaly Distance</h3><div class="sub">Robust (MCD) Mahalanobis distance of each day's joint return vector · dashed line is the 97.5% χ² outlier threshold</div>
      <div id="anomSeries" style="height:300px"></div></div>`;
  // per-asset table
  const rows=(d.assets||[]).map(a=>`<tr>
      <td>${a.symbol}</td>
      <td class="num">${a.cond_vol_annual!=null?a.cond_vol_annual+"%":"–"}</td>
      <td class="num" style="color:${a.sigma_outliers>0?'var(--warn)':'var(--mut)'}">${a.sigma_outliers}</td>
      <td class="num" style="color:${a.bad_ticks_cleaned>0?'var(--neg)':'var(--mut)'}">${a.bad_ticks_cleaned}</td>
      <td class="muted" style="font-size:11px">${(a.recent_flags||[]).join(", ")||"—"}</td></tr>`).join("");
  h+=`<div class="card" style="margin-top:16px"><h3>Per-Asset Scan</h3><div class="sub">GARCH(1,1) conditional vol · returns beyond ${d.kappa}σ flagged · bad ticks winsorized at ${d.clean_kappa}σ on load</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Symbol</th><th>Cond. Vol (ann)</th><th>${d.kappa}σ Outliers</th><th>Bad Ticks Cleaned</th><th>Recent Flagged Dates</th></tr></thead>
      <tbody>${rows||`<tr><td colspan=5 class="muted">No data.</td></tr>`}</tbody></table></div></div>`;
  body.innerHTML=h;
  if(m.ok && m.series && m.series.length){
    const xs=m.series.map(p=>p.date), ys=m.series.map(p=>p.dist);
    Plotly.newPlot("anomSeries",[
      {x:xs,y:ys,type:"scatter",mode:"lines",line:{color:"#6d97cf",width:1.6},
        fill:"tozeroy",fillcolor:"rgba(109,151,207,.08)",name:"MCD distance"},
      {x:xs,y:xs.map(()=>m.threshold),type:"scatter",mode:"lines",
        line:{color:"#cf9f45",width:1.2,dash:"dash"},name:"χ² threshold"},
    ],baseLayout({showlegend:true,legend:{orientation:"h",y:1.1,x:0,font:{size:11}}}),PLOT_CFG);
  } else { const el=document.getElementById("anomSeries"); if(el) el.innerHTML=`<div class="loading">${m.reason||"insufficient data"}</div>`; }
}

/* ---------- live paper ---------- */
document.getElementById("liveRefresh").onclick=()=>loadLive();
const usd = v => (v==null||isNaN(v)) ? "–" : (v<0?"-$":"$")+Math.abs(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});

/* ---------- system health (watchdog report from alpaca/monitor.py) ---------- */
async function loadMonitor(){
  const box=document.getElementById("monitorCard"); if(!box) return;
  let d; try{ d=await (await fetch("/api/monitor")).json(); }catch(e){ return; }
  const ok=d.status==="OK";
  const col=ok?"var(--pos)":"var(--neg)";
  const rows=(d.accounts||[]).map(a=>`<tr>
     <td class="rowhead">${a.account}</td>
     <td class="cell num">${a.equity!=null?"$"+Math.round(a.equity).toLocaleString():"–"}</td>
     <td class="cell num" style="color:${(a.drawdown||0)<-0.05?"var(--neg)":"inherit"}">${a.drawdown!=null?(a.drawdown*100).toFixed(1)+"%":"–"}</td>
     <td class="cell num" style="color:${(a.drift||0)>0.25?"var(--neg)":"inherit"}">${a.drift!=null?Math.round(a.drift*100)+"%":"–"}</td>
     <td class="cell muted" style="font-size:11.5px">${a.heartbeat||"–"}</td></tr>`).join("");
  const alerts=(d.alerts||[]).map(x=>`<li>${x}</li>`).join("");
  box.innerHTML=`<div class="card" style="margin-bottom:16px;border:1px solid ${col}">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap">
      <h3 style="margin:0">System Health · <span style="color:${col}">${d.status}</span></h3>
      <span class="muted" style="font-size:12px">Watchdog run ${d.as_of||"never"}${d.paused?" · rebalancer paused (expected)":""}</span></div>
    ${d.kill_switch?`<div style="color:var(--neg);font-weight:600;margin:8px 0">KILL SWITCH ON: ${d.kill_switch}. Rebalancers will not trade until it is cleared.</div>`:""}
    <div class="matrix-wrap"><table class="mtx" style="font-size:12.5px;margin-top:8px"><thead><tr>
      <th class="rowhead corner">Account</th><th>Equity</th><th>From peak</th><th>Out of sync</th><th>Last rebalancer run</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    ${alerts?`<ul style="margin:10px 0 0 18px;font-size:12.5px;color:var(--neg)">${alerts}</ul>`:""}
    ${d.execution&&d.execution.n?`<div class="muted" style="font-size:12px;margin-top:10px">
      Execution: last ${d.execution.n} fills cost <b style="color:${d.execution.avg_cost_vs_close_bps>d.execution.assumed_bps?"var(--neg)":"var(--pos)"}">${d.execution.avg_cost_vs_close_bps} bps</b>
      vs the closing price, against ${d.execution.assumed_bps} bps assumed in backtests
      ($${(d.execution.notional||0).toLocaleString()} traded). Routes: ${Object.entries(d.execution.by_route||{}).map(([k,v])=>`${k} ${v.n} fills, ${v.avg_cost_bps} bps`).join(" · ")}.</div>`:""}
  </div>`;
}

async function loadLive(){
  loadMonitor();
  const body=document.getElementById("liveBody");
  body.innerHTML=`<div class="loading">Reading the live Alpaca paper account…</div>`;
  let d;
  try{ d=await (await fetch("/api/live")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Error: ${e}</div>`; return; }
  if(d.error){ body.innerHTML=`<div class="loading">Snapshot unavailable: ${d.error}<br><span class="muted" style="font-size:12px">Alpaca paper API — check the keys and market status.</span></div>`; return; }
  const pos=d.positions||[];
  const acct=d.account||{};
  const unreal=acct.unrealizedPnl!=null?acct.unrealizedPnl:pos.reduce((s,p)=>s+(p.pl||0),0);
  const real=acct.realizedPnl||0;
  const totalPnl=real+unreal;
  const equity=acct.equity!=null?acct.equity:(d.equityEst!=null?d.equityEst:d.start_equity+totalPnl);
  const ret=(equity/d.start_equity-1)*100;
  const col=v=>v>=0?"var(--green)":"var(--red)";
  const fwd=d.forward||{}; const pr=d.portfolio_risk||{};

  const rows=pos.map(p=>{
    const c=col(p.pl||0), sc=p.side==="long"?"var(--green)":"var(--red)";
    return `<tr><td>${p.symbol}</td><td style="color:${sc};font-weight:700">${p.side.toUpperCase()}</td>
      <td class="num">${p.qty.toLocaleString()}</td><td class="num">${(p.avgPrice||0).toFixed(5)}</td>
      <td class="num">${(p.lastPrice||0).toFixed(5)}</td>
      <td class="num" style="color:${c}">${usd(p.pl)}</td>
      <td class="num" style="color:${c}">${((p.plPercent||0)>=0?"+":"")}${(p.plPercent||0).toFixed(2)}%</td></tr>`;
  }).join("");
  const trades=(d.trades||[]).slice(-12).reverse().map(t=>{
    const sc=t.side==="buy"?"var(--green)":"var(--red)";
    return `<tr><td>${t.symbol}</td><td style="color:${sc};font-weight:700">${t.side.toUpperCase()}</td>
      <td class="num">${(t.qty||0).toLocaleString()}</td><td class="num">${t.price!=null?Number(t.price).toFixed(5):"–"}</td></tr>`;
  }).join("");
  const prRows=(pr.contributions||[]).slice(0,6).map(c=>`<tr><td>${c.symbol}</td>
      <td class="num">${c.weight}</td><td class="num">${(c.vol*100).toFixed(1)}%</td>
      <td class="num" style="color:${col(c.risk_contribution_pct)}">${c.risk_contribution_pct}%</td></tr>`).join("");

  const bk=d.book||{};
  const bookHTML = bk.error ? `<div class="card"><h3>Book Construction</h3><div class="sub" style="padding-bottom:14px">${bk.error}</div></div>` : (()=>{
    const reg=bk.regime||{};
    const rc = reg.state==="turbulent"?"var(--warn)":reg.state==="calm"?"var(--pos)":"var(--mut)";
    const w=bk.weights||{};
    const bar=(label,val,c)=>`<div style="margin-bottom:9px">
      <div style="display:flex;justify-content:space-between;font-size:12px"><span>${label}</span><span class="num" style="color:${c}">${((val||0)*100).toFixed(1)}%</span></div>
      <div style="height:7px;background:var(--line-2);border-radius:3px;margin-top:4px;overflow:hidden"><div style="height:100%;width:${((val||0)*100).toFixed(0)}%;background:${c}"></div></div></div>`;
    return `<div class="card-row">
      <div class="card"><h3>Risk Regime</h3><div class="sub">Jump-model on equities · scales the whole book</div>
        <div style="padding:14px 18px 18px">
          <div class="dir-chip" style="background:${rc}22;color:${rc};display:inline-block;font-size:15px">${(reg.state||"—").toUpperCase()}</div>
          <div class="mgrid" style="grid-template-columns:1fr 1fr;margin-top:14px">
            <div class="metric"><div class="ml">Exposure scale</div><div class="mv">×${reg.exposure_scale??"—"}</div></div>
            <div class="metric"><div class="ml">Switches / yr</div><div class="mv">${reg.switches_per_year??"—"}</div></div>
            <div class="metric"><div class="ml">Book vol (ann)</div><div class="mv">${bk.book_vol!=null?(bk.book_vol*100).toFixed(1)+"%":"—"}</div></div>
            <div class="metric"><div class="ml">Net invested</div><div class="mv">${bk.invested!=null?(bk.invested*100).toFixed(0)+"%":"—"}</div></div>
            <div class="metric"><div class="ml">Anomaly score</div><div class="mv" style="color:${bk.anomaly_flag?'var(--red)':(bk.anomaly_score!=null&&bk.anomaly_score>=(bk.anomaly_threshold||0.95)?'var(--amber)':'var(--green)')}">${bk.anomaly_score!=null?(bk.anomaly_score*100).toFixed(0)+"%":"—"}</div></div>
            <div class="metric"><div class="ml">Anomaly de-risk</div><div class="mv">${bk.anomaly_scale!=null?"×"+bk.anomaly_scale:"×1"}</div></div>
            <div class="metric"><div class="ml">Fin. conditions (NFCI)</div><div class="mv" style="color:${bk.nfci!=null?(bk.nfci>0?'var(--amber)':'var(--green)'):'var(--mut)'}">${bk.nfci!=null?(bk.nfci>0?"+":"")+bk.nfci:"—"}</div></div>
            <div class="metric"><div class="ml">NFCI de-risk</div><div class="mv">${bk.nfci_scale!=null?"×"+bk.nfci_scale:"×1"}</div></div>
          </div></div></div>
      <div class="card"><h3>Sleeve Weights</h3><div class="sub">Equal risk contribution across uncorrelated sleeves</div>
        <div style="padding:14px 18px 18px">
          ${bar("Cross-asset trend · "+(bk.trend_regime||""),w.trend,"var(--pos)")}
          ${bar("Crypto trend · "+(bk.crypto_regime||""),w.crypto,"var(--pos)")}
          ${bar("Leverage rotation · "+(bk.lev_regime||""),w.leverage,"var(--gold)")}
          ${bar("FX reversal (overfit — capped)",w.fx,"var(--neg)")}
          <div class="muted" style="font-size:11px;margin-top:8px">Leaned toward trend (DSR-robust); reversal capped at ${bk.reversal_cap!=null?Math.round(bk.reversal_cap*100)+"%":"—"} of the book, excess redeployed to the trend sleeves. Trend basket: ${(bk.trend_basket||[]).join(", ")||"—"}. Vol target ${bk.target_vol!=null?(bk.target_vol*100).toFixed(0)+"%":"—"} · exposure cap ×${bk.vol_scale??"—"}</div>
        </div></div>
    </div>`;
  })();

  body.innerHTML=`
    <div class="decision-banner">
      <div><div class="muted" style="font-size:11px;text-transform:uppercase;letter-spacing:.6px">Total P&L</div>
        <div style="font-size:30px;font-weight:800;color:${col(totalPnl)}">${usd(totalPnl)}</div></div>
      <div style="border-left:1px solid var(--border);padding-left:20px">
        <div class="muted" style="font-size:11px;text-transform:uppercase;letter-spacing:.6px">Realized</div>
        <div style="font-size:20px;font-weight:750;color:${col(real)}">${usd(real)}</div></div>
      <div style="border-left:1px solid var(--border);padding-left:20px">
        <div class="muted" style="font-size:11px;text-transform:uppercase;letter-spacing:.6px">Unrealized</div>
        <div style="font-size:20px;font-weight:750;color:${col(unreal)}">${usd(unreal)}</div></div>
      <div style="border-left:1px solid var(--border);padding-left:20px">
        <div class="muted" style="font-size:11px;text-transform:uppercase;letter-spacing:.6px">Equity</div>
        <div style="font-size:20px;font-weight:750">${usd(equity)}</div></div>
      <div style="border-left:1px solid var(--border);padding-left:20px">
        <div class="muted" style="font-size:11px;text-transform:uppercase;letter-spacing:.6px">Return</div>
        <div style="font-size:20px;font-weight:750;color:${col(ret)}">${ret>=0?"+":""}${ret.toFixed(3)}%</div></div>
    </div>
    ${bookHTML}
    <div class="card"><h3>Equity Curve</h3><div class="sub">Paper equity, recorded daily — real forward out-of-sample performance</div>
      <div id="liveEq" style="height:280px"></div></div>
    <div class="card-row">
      <div class="card"><h3>Forward Validation</h3><div class="sub">The live proof, accruing daily</div>
        <div class="mgrid" style="grid-template-columns:1fr 1fr">
          <div class="metric"><div class="ml">Days Live</div><div class="mv">${fwd.days_live||0}</div></div>
          <div class="metric"><div class="ml">Inception Return</div><div class="mv ${(fwd.inception_return_pct||0)>=0?'green':'red'}">${(fwd.inception_return_pct||0).toFixed(3)}%</div></div>
          <div class="metric"><div class="ml">Forward Sharpe</div><div class="mv">${fwd.forward_sharpe!=null?fwd.forward_sharpe:"—<span style='font-size:11px'> (need 20d)</span>"}</div></div>
          <div class="metric"><div class="ml">Forward Max DD</div><div class="mv red">${fwd.forward_max_dd!=null?fwd.forward_max_dd+"%":"—"}</div></div>
        </div></div>
      <div class="card"><h3>Portfolio Risk</h3><div class="sub">Correlation-adjusted, whole book</div>
        ${pr.error?`<div class="muted">${pr.error}</div>`:`<div class="mgrid" style="grid-template-columns:1fr 1fr">
          <div class="metric"><div class="ml">Portfolio Vol</div><div class="mv">${pr.portfolio_vol_annual}%</div></div>
          <div class="metric"><div class="ml">VaR 99% (daily)</div><div class="mv red">${pr.var_99_daily}%</div></div>
          <div class="metric"><div class="ml">CVaR 99%</div><div class="mv red">${pr.cvar_99_daily}%</div></div>
          <div class="metric"><div class="ml">Diversification</div><div class="mv blue">${pr.diversification_ratio}×</div></div>
        </div>`}</div>
    </div>
    <div class="card"><h3>Open Positions</h3><div class="sub">Live from Alpaca paper · updated on refresh</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Avg</th><th>Last</th><th>P&L</th><th>P&L&nbsp;%</th></tr></thead>
      <tbody>${rows||`<tr><td colspan=7 class="muted">No open positions.</td></tr>`}</tbody></table></div></div>
    <div class="card-row">
      <div class="card"><h3>Risk Contributions</h3><div class="sub">Who drives the book's risk</div>
        <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Symbol</th><th>Weight</th><th>Vol</th><th>Risk&nbsp;%</th></tr></thead>
        <tbody>${prRows||`<tr><td colspan=4 class="muted">—</td></tr>`}</tbody></table></div></div>
      <div class="card"><h3>Trade Log</h3><div class="sub">Recent executions</div>
        <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Symbol</th><th>Side</th><th>Qty</th><th>Price</th></tr></thead>
        <tbody>${trades||`<tr><td colspan=4 class="muted">No trades yet.</td></tr>`}</tbody></table></div></div>
    </div>
    <div id="desksPanel" style="margin-top:8px"><div class="loading">Loading the other paper desks…</div></div>`;

  const h=d.history||[];
  if(h.length){
    const start=d.start_equity;
    Plotly.newPlot("liveEq",[{x:h.map(x=>x.date),y:h.map(x=>(x.equity/start-1)*100),
      type:"scatter",mode:"lines+markers",line:{color:"#6d97cf",width:2.4},
      fill:"tozeroy",fillcolor:"rgba(109,151,207,.08)"}],
      baseLayout({yaxis:{...axis,ticksuffix:"%"}}),PLOT_CFG);
  } else { document.getElementById("liveEq").innerHTML=`<div class="loading">Equity history builds daily — check back after the next scheduled run.</div>`; }

  loadDesks();
}

/* ---------- other paper desks (accounts 2 & 3) ---------- */
async function loadDesks(){
  const panel=document.getElementById("desksPanel");
  if(!panel) return;
  let d;
  try{ d=await (await fetch("/api/desks")).json(); }
  catch(e){ panel.innerHTML=`<div class="card"><div class="muted">Other desks unavailable: ${e}</div></div>`; return; }
  const desks=(d&&d.desks)||[];
  if(!desks.length){ panel.innerHTML=""; return; }
  const col=v=>v>=0?"var(--green)":"var(--red)";
  let html=`<div style="margin:22px 2px 10px"><h2 style="margin:0">Other Paper Desks</h2>
    <p class="muted" style="margin:3px 0 0;font-size:12.5px">Two more Alpaca paper accounts, each a separate book running one strategy. Same honest forward test, different mandate.</p></div>
    <div class="card-row">`;
  desks.forEach((k,i)=>{
    if(!k.ok){
      html+=`<div class="card"><h3>${k.label||k.name}</h3>
        <div class="sub" style="padding-bottom:14px">Snapshot unavailable: ${k.error||"account read failed"}</div></div>`;
      return;
    }
    const ret=k.return_pct, rc=col(ret||0);
    const posRows=(k.positions||[]).map(p=>{
      const c=col(p.pl||0), sc=p.side==="long"?"var(--green)":"var(--red)";
      return `<tr><td>${p.symbol}</td><td style="color:${sc};font-weight:700">${p.side.toUpperCase()}</td>
        <td class="num">${(p.qty||0).toLocaleString(undefined,{maximumFractionDigits:4})}</td>
        <td class="num" style="color:${c}">${usd(p.pl)}</td>
        <td class="num" style="color:${c}">${((p.plPercent||0)>=0?"+":"")}${(p.plPercent||0).toFixed(2)}%</td></tr>`;
    }).join("");
    html+=`<div class="card"><h3>${k.label}</h3>
      <div class="sub">${(k.assets||[]).join(" · ")}${k.note?` &nbsp;·&nbsp; <span style="color:var(--gold)">${k.note}</span>`:""}</div>
      <div style="padding:12px 18px 6px">
        <div class="mgrid" style="grid-template-columns:1fr 1fr 1fr">
          <div class="metric"><div class="ml">Equity</div><div class="mv">${usd(k.equity)}</div></div>
          <div class="metric"><div class="ml">Return</div><div class="mv" style="color:${rc}">${ret!=null?(ret>=0?"+":"")+ret.toFixed(2)+"%":"—"}</div></div>
          <div class="metric"><div class="ml">Unrealized</div><div class="mv" style="color:${col(k.unrealizedPnl||0)}">${usd(k.unrealizedPnl)}</div></div>
        </div>
        <div id="deskEq${i}" style="height:150px;margin-top:6px"></div>
        <div style="overflow-x:auto;margin-top:6px"><table class="labtable"><thead><tr><th>Symbol</th><th>Side</th><th>Qty</th><th>P&L</th><th>P&L&nbsp;%</th></tr></thead>
        <tbody>${posRows||`<tr><td colspan=5 class="muted">No open positions.</td></tr>`}</tbody></table></div>
      </div></div>`;
  });
  html+=`</div>`;
  panel.innerHTML=html;
  desks.forEach((k,i)=>{
    if(!k.ok) return;
    const h=k.history||[], el=document.getElementById("deskEq"+i);
    if(!el) return;
    const base=k.start_equity||(h[0]&&h[0].equity)||k.equity;
    if(h.length>1){
      Plotly.newPlot("deskEq"+i,[{x:h.map(x=>x.date),y:h.map(x=>(x.equity/base-1)*100),
        type:"scatter",mode:"lines",line:{color:"#6d97cf",width:2},
        fill:"tozeroy",fillcolor:"rgba(109,151,207,.08)"}],
        baseLayout({yaxis:{...axis,ticksuffix:"%"},margin:{l:40,r:10,t:8,b:24}}),PLOT_CFG);
    } else { el.innerHTML=`<div class="loading" style="font-size:12px">Equity history builds daily.</div>`; }
  });
}

/* ---------- strategy lab ---------- */
function vchip(v){
  const c = v==="robust"?"var(--green)":v==="inconclusive"?"var(--amber)":"var(--red)";
  return `<span style="color:${c};font-weight:700">${v}</span>`;
}
async function loadLab(){
  const body=document.getElementById("labBody");
  body.innerHTML=`<div class="loading">Running DSR-gated search &amp; scanning Kalshi (first load computes backtests)…</div>`;
  let lab, kal;
  try { lab=await (await fetch("/api/strategy_lab")).json(); }
  catch(e){ body.innerHTML=`<div class="loading">Search error: ${e}</div>`; return; }
  const combo=lab.combo, single=lab.single;
  const cw=combo.winner, sw=single.winner;

  const banner = cw
    ? `<div class="decision-banner"><div class="dir-chip dir-bull">ROBUST BLEND</div>
        <div><div style="font-weight:700">${cw.blend}</div>
        <div class="muted" style="font-size:12px">Sharpe ${cw.sharpe} · DSR ${(cw.dsr*100).toFixed(0)}% · avg corr ${cw.avg_corr}</div></div></div>`
    : `<div class="decision-banner"><div class="dir-chip dir-neutral">NO ROBUST BLEND</div>
        <div><div style="font-weight:700">Best so far: ${combo.leaderboard[0].blend}</div>
        <div class="muted" style="font-size:12px">Sharpe ${combo.leaderboard[0].sharpe}, DSR ${(combo.leaderboard[0].dsr*100).toFixed(0)}% (${combo.leaderboard[0].verdict}) — searched ${combo.n_trials} blends. Need more uncorrelated edge.</div></div></div>`;

  const comboRows = combo.leaderboard.slice(0,10).map(r=>`<tr>
    <td>${r.blend}</td><td class="num">${r.sharpe.toFixed(2)}</td>
    <td class="num">${r.avg_corr.toFixed(2)}</td><td class="num">${(r.dsr*100).toFixed(0)}%</td>
    <td>${vchip(r.verdict)}</td><td class="num">${r.max_dd.toFixed(1)}%</td></tr>`).join("");
  const singleRows = single.leaderboard.slice(0,8).map(r=>`<tr>
    <td>${r.strategy}</td><td class="num">${r.sharpe.toFixed(2)}</td>
    <td class="num">${(r.dsr*100).toFixed(0)}%</td><td>${vchip(r.verdict)}</td>
    <td class="num">${r.sharpe_is}→${r.sharpe_oos}</td></tr>`).join("");

  body.innerHTML=`${banner}
    <div class="card"><h3>Combination Search — signal blends</h3>
      <div class="sub">Sharpe deflated for ${combo.n_trials} trials. Low avg-corr = genuinely uncorrelated blend.</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Blend</th><th>Sharpe</th><th>Avg&nbsp;Corr</th><th>DSR</th><th>Verdict</th><th>Max&nbsp;DD</th></tr></thead><tbody>${comboRows}</tbody></table></div></div>
    <div class="card"><h3>Single-Signal Search</h3>
      <div class="sub">${single.n_trials} candidates. IS→OOS shows out-of-sample decay.</div>
      <div style="overflow-x:auto"><table class="labtable"><thead><tr><th>Strategy</th><th>Sharpe</th><th>DSR</th><th>Verdict</th><th>IS→OOS</th></tr></thead><tbody>${singleRows}</tbody></table></div></div>
    ${combo.alt_status ? `<div class="card"><h3>Alternative Streams (news / Kalshi)</h3>
      <div class="sub">Wired into the pool, gated by history — they join the blend once they reach ${combo.alt_status.min_history} days (no look-ahead). Free data gives only weeks today.</div>
      <table class="labtable"><thead><tr><th>Stream</th><th>History</th><th>Status</th></tr></thead><tbody>${
        combo.alt_status.streams.map(r=>`<tr><td>${r.stream}</td><td class="num">${r.days} days</td>
        <td>${r.eligible?'<span style="color:var(--green);font-weight:700">eligible</span>':'<span style="color:var(--amber)">'+r.status+'</span>'}</td></tr>`).join("")
      }</tbody></table></div>` : ""}
    <div class="card" id="kalshiCard"><h3>Kalshi Arbitrage Scanner</h3>
      <div class="sub">Near-riskless prediction-market locks (yes_ask + no_ask &lt; $1), net of fees. Uncorrelated with price signals.</div>
      <div id="kalshiBody"><div class="loading">Scanning live Kalshi markets…</div></div></div>`;

  try { kal=await (await fetch("/api/kalshi")).json(); } catch(e){ kal={error:String(e)}; }
  const kb=document.getElementById("kalshiBody");
  if(kal.error){ kb.innerHTML=`<div class="muted">Scanner unavailable: ${kal.error}</div>`; return; }
  if(!kal.available){ kb.innerHTML=`<div class="muted">Market data unavailable right now.</div>`; return; }
  if(kal.n_buy_both>0){
    kb.innerHTML=`<table class="labtable"><thead><tr><th>Market</th><th>Yes+No</th><th>Net&nbsp;¢</th><th>Vol</th></tr></thead><tbody>`+
      kal.buy_both.map(x=>`<tr><td>${x.ticker}</td><td class="num">${x.yes_ask}+${x.no_ask}=${x.cost_cents}¢</td>
      <td class="num" style="color:var(--green)">+${x.net_profit_cents}¢</td><td class="num">${x.volume}</td></tr>`).join("")+
      `</tbody></table><div class="muted" style="margin-top:8px;font-size:12px">${kal.note}</div>`;
  } else {
    kb.innerHTML=`<div style="padding:8px 0"><span style="color:var(--green);font-weight:700">✓ No arbitrage right now</span>
      <span class="muted"> — scanned ${kal.priced} liquid markets across ${kal.events_seen} events; all efficiently priced (the normal, honest case). The scanner will flag a lock the moment one appears.</span></div>`;
  }
}

loadStrategies();
