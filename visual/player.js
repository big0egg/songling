"use strict";
(() => {
  const $ = id => document.getElementById(id);
  function readJSON(id) {
    const el = $(id);
    const result = JSON.parse(el.textContent);
    el.remove();
    return result;
  }
  const archive = readJSON("archive"), embedded = readJSON("meta");
  let frames = [], meta, lo, hi, last, source, duration;
  const labels = {recording:"遥操作录制", inference:"真机推理", dataset:"LeRobot 数据集"};
  const outcomes = {success:"成功", failure:"失败", aborted:"中止", fault:"故障"};
  const stages = {
    recording:["遥操作","#52c9c2"], running:["推理","#55caba"], preparing:["准备","#879cbd"],
    paused:["暂停","#ffc06a"], stopping:["停止","#ff8d72"], ending:["正常结束","#9f95ff"],
    gap:["缺帧","#ed6473"], unknown:["未知","#7c91ad"]
  };
  const phaseOf = f => f.error ? "gap" : f.phase || "recording";
  const stage = name => stages[name] || stages.unknown;
  const time = ms => {
    const cs = Math.floor(ms / 10), pad = n => String(n).padStart(2, "0");
    return pad(Math.floor(cs / 6000)) + ":" + pad(Math.floor(cs / 100) % 60) + "." + pad(cs % 100);
  };
  const stops = ["#9973ff", "#5197ff", "#25d0d4", "#a8ed73", "#ffcf54"];
  $("vectorScale").style.background = "linear-gradient(90deg," + stops.join(",") + ")";
  function palette(stops) {
    const rgb = stops.map(s => s.match(/[0-9a-f]{2}/gi).map(n => parseInt(n, 16)));
    return Array.from({length:256}, (_, i) => {
      const u = i * (rgb.length - 1) / 255;
      const k = Math.min(Math.floor(u), rgb.length - 2);
      const v = rgb[k].map((c, j) => Math.round(c + (rgb[k+1][j] - c) * (u-k)));
      return "rgb(" + v.join(",") + ")";
    });
  }
  const lengths = palette(stops), heights = palette(["#4698f7","#43daca","#f2ffff"]);
  const level = x => Math.max(0, Math.min(255, Math.round(255*x)));
  const panels = [$("cloud"), $("vectors")];
  let azimuth, elevation, zoom, data;
  function reset() {
    azimuth = 0.48;
    elevation = 0.62;
    zoom = 1;
    redraw();
  }
  function drawCloud(canvas, vectors) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = canvas.getContext("2d");
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr);
      canvas.height = Math.round(h*dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!data) return;
    // One orthographic projection and one metric scale for both plots.
    const c = Math.cos(azimuth), s = Math.sin(azimuth);
    const ce = Math.cos(elevation), se = Math.sin(elevation);
    const [dx, dy, dz] = hi.map((a,i) => a-lo[i]);
    const scale = zoom * Math.min((w-26)/(Math.abs(c)*dx + Math.abs(s)*dy),
        (h-20)/(Math.abs(se)*(Math.abs(s)*dx + Math.abs(c)*dy) + ce*dz));
    const project = (x,y,z) => {
      x -= lo[0] + dx/2; y -= lo[1] + dy/2; z -= lo[2] + dz/2;
      return [w/2 - (x*c+y*s)*scale, h/2 + ((y*c-x*s)*se-z*ce)*scale];
    };
    function line(a,b,stroke,width) {
      ctx.beginPath();
      ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]);
      ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke();
    }
    for (let x = lo[0]; x <= hi[0]+1e-8; x += 0.1) {
      line(project(x,lo[1],lo[2]), project(x,hi[1],lo[2]), "#2a4157", 0.7);
    }
    for (let y = lo[1]; y <= hi[1]+1e-8; y += 0.1) {
      line(project(lo[0],y,lo[2]), project(hi[0],y,lo[2]), "#2a4157", 0.7);
    }
    const o = data.origin, start = project(...o);
    const points = data.points;
    const radius = Math.max(1.15, Math.min(3.5, h / (meta.n>512 ? 225 : 153))) * Math.sqrt(zoom);
    const projected = [];
    ctx.globalAlpha = meta.n > 512 ? 0.33 : 0.63;
    for (let k = 0; k < points.length; k += 7) {
      const pos = vectors
        ? project(o[0]+points[k+3], o[1]+points[k+4], o[2]+points[k+5])
        : project(points[k], points[k+1], points[k+2]);
      const color = vectors ? lengths[level(points[k+6] / meta.maxDistance)]
                            : heights[level((points[k+2]-lo[2])/dz)];
      projected.push([pos, color, (points[k+1]*c - points[k]*s)*ce + points[k+2]*se]);
      if (vectors) line(start, pos, color, meta.n > 512 ? 0.6 : 0.84);
    }
    ctx.globalAlpha = 1;
    projected.sort((a,b) => a[2]-b[2]);
    for (const [pos, color] of projected) {
      ctx.beginPath(); ctx.arc(...pos, vectors ? radius*0.76 : radius, 0, Math.PI*2);
      ctx.fillStyle = color; ctx.fill();
    }
    ctx.font = "12px system-ui,sans-serif";
    if (vectors) {
      ctx.beginPath(); ctx.arc(...start, 5, 0, Math.PI*2);
      ctx.fillStyle = "#ff755a"; ctx.fill();
      ctx.lineWidth=1.5; ctx.strokeStyle="white"; ctx.stroke();
      const tag = meta.reference === "reference" ? "O" : meta.reference;
      ctx.font = "bold 13px system-ui";
      ctx.lineWidth = 3; ctx.strokeStyle="#101a24";
      ctx.strokeText(tag, start[0]+8, start[1]-6);
      ctx.fillStyle="white"; ctx.fillText(tag, start[0]+8, start[1]-6);
    }
    const base = [41, h-38];
    ctx.font = "11px system-ui"; ctx.textAlign = "center";
    for (const [name, vx, vy, color] of [
      ["X",-c,-s*se,"#ff927d"],["Y",-s,c*se,"#82dfb3"],["Z",0,-ce,"#80baff"]
    ]) {
      line(base, [base[0]+23*vx,base[1]+23*vy], color, 1.7);
      ctx.fillStyle=color; ctx.fillText(name,base[0]+32*vx,base[1]+32*vy+3);
    }
    const bar = scale*0.1;
    line([w-16-bar,h-15],[w-16,h-15],"#90a9bd",1.5);
    ctx.fillStyle="#b5c9db"; ctx.fillText("10 cm",w-16-bar/2,h-21);
  }
  function redraw() {
    panels.forEach((canvas, idx) => drawCloud(canvas, idx === 1));
  }
  for (const canvas of panels) {
    let drag;
    canvas.onpointerdown = e => {
      drag = [e.clientX, e.clientY, azimuth, elevation];
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove = e => {
      if (!drag) return;
      azimuth = drag[2] + (e.clientX-drag[0])*0.009;
      elevation = Math.max(-1.48, Math.min(1.48, drag[3] + (e.clientY-drag[1])*0.009));
      redraw();
    };
    canvas.onlostpointercapture = () => { drag = null; };
    canvas.addEventListener("wheel", e => {
      e.preventDefault();
      zoom = Math.min(4,Math.max(0.5,zoom*Math.exp(-e.deltaY*0.0015)));
      redraw();
    }, {passive:false});
    canvas.ondblclick = reset;
  }
  $("reset").onclick = reset;
  reset();
  new ResizeObserver(redraw).observe($("cloud").parentElement);

  const axes = ["J1", "J2", "J3", "J4", "J5", "J6", "夹爪"];
  const scaled = (v, j) => v * (j === 6 ? 1000 : 180 / Math.PI);
  const unit = j => j === 6 ? " mm" : "°";
  const formatted = (values, j) => values ? scaled(values[j], j).toFixed(2) + unit(j) : "—";
  let axis = 0;
  const rows = axes.map((name, j) => {
    const tr = $("joints").insertRow();
    const button = document.createElement("button");
    button.textContent = name;
    button.title = "查看 " + name + " 全段曲线";
    tr.insertCell().append(button);
    tr.insertCell(); tr.insertCell();
    tr.onclick = () => { axis = j; drawTrace(); };
    return tr;
  });
  function drawTrace() {
    rows.forEach((row, j) => row.classList.toggle("selected", axis === j));
    $("axis").textContent = axes[axis] + " 轨迹";
    let min = Infinity, max = -Infinity;
    for (const f of frames) for (const values of [f.state, f.action]) {
      if (!values) continue;
      const v = scaled(values[axis], axis);
      min = Math.min(min, v); max = Math.max(max, v);
    }
    $("span").textContent = Number.isFinite(min)
      ? min.toFixed(2) + " ～ " + max.toFixed(2) + unit(axis) + " · 点击曲线定位" : "暂无数据";
    for (const key of ["action", "state"]) {
      let path = "", move = true;
      for (const f of frames) {
        if (!f[key]) {move = true; continue;}
        const x = 260 * f.t / duration;
        const y = max === min ? 42 : 79 - 74*(scaled(f[key][axis], axis)-min)/(max-min);
        path += (move ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2);
        move = false;
      }
      $(key+"Line").setAttribute("d", path);
    }
  }
  function telemetry(f) {
    for (const [j,row] of rows.entries()) {
      row.cells[1].textContent = formatted(f.state, j);
      row.cells[2].textContent = formatted(f.action, j);
    }
    const [label,color] = stage(f.phase || "recording");
    $("phase").textContent = label;
    $("phase").style.color = color;
    const provenance = {sent:"已下发目标", observed:"主臂实测目标", repaired:"离线修复目标"};
    $("actionSource").textContent = f.warning || (f.action ? provenance[f.source] || f.source || "存档动作"
      : meta.kind === "inference" ? "本帧无有效下发记录" : "本帧无有效动作");
    const x = 260*f.t / duration;
    $("cursor").setAttribute("x1", x); $("cursor").setAttribute("x2", x);
  }
  function timeline() {
    $("stages").replaceChildren();
    $("segments").replaceChildren();
    const seen = new Set();
    for (let i = 0; i <= last;) {
      const name = phaseOf(frames[i]), [label,color] = stage(name);
      let j = i + 1;
      while (j <= last && phaseOf(frames[j]) === name) j++;
      const segment = document.createElement("span");
      const start = 100*frames[i].t/duration;
      segment.style.left = Math.min(start,99.8) + "%";
      segment.style.width = (j > last ? 100-start : 100*frames[j].t/duration-start) + "%";
      segment.style.background = color;
      $("segments").append(segment);
      if (!seen.has(name)) {
        seen.add(name);
        const legend = document.createElement("span");
        legend.textContent = label;
        legend.style.setProperty("--stage",color);
        $("stages").append(legend);
      }
      i = j;
    }
    $("seek").max = duration;
    $("duration").textContent = time(frames[last].t);
  }

  async function get(url, signal) {
    const response = await fetch(url, {signal});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || "读取轨迹失败");
    return result;
  }
  const cache = new Map();
  let generation = 0, request, pending;
  function evict(keep) {
    for (const [i,entry] of cache) if (!keep(i)) {
      entry.controller.abort();
      cache.delete(i);
    }
  }
  function preload(i) {
    if (cache.has(i)) return cache.get(i).decoded;
    const controller = new AbortController();
    const decoded = (async () => {
      const f = frames[i];
      if (f.error) return {error:f.error};
      const p = embedded ? f : await get("/api/frame/"+source+"/"+i, controller.signal);
      const img = new Image();
      img.src = "data:image/jpeg;base64," + p.pair;
      await img.decode();
      if (p.cloudError) return {img,cloudError:p.cloudError};
      const bytes = Uint8Array.from(atob(p.points), x => x.charCodeAt(0));
      return {img, points:new Float32Array(bytes.buffer), origin:p.o};
    })().catch(e => ({error:e.message || "画面解码失败"}));
    cache.set(i, {controller, decoded});
    return decoded;
  }
  let wanted = -1, shown = -1, running = false, repeat = false, anchor = 0, anchorTime = 0;
  function display(i,result) {
    const f = frames[i];
    shown = i;
    data = result.points ? result : null;
    $("notice").hidden = !result.error;
    $("notice").textContent = result.error ? "第 " + f.i + " 帧 · " + result.error : "";
    $("cloudNotice").hidden = !result.cloudError;
    $("cloudNotice").textContent = result.cloudError ? "点云不可用 · " + result.cloudError : "";
    [$("rgb"),$("rgbd")].forEach((canvas,n) => {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0,0,canvas.width,canvas.height);
      if (!result.img) return;
      const w = result.img.width/2, h = result.img.height;
      if (canvas.width !== w || canvas.height !== h) {canvas.width=w; canvas.height=h;}
      ctx.drawImage(result.img,n*w,0,w,h,0,0,w,h);
      $("size").textContent = w + " × " + h;
    });
    redraw();
    telemetry(f);
    $("clock").textContent = time(f.t);
    $("seek").value = f.t;
    $("number").textContent = "帧 " + f.i + " / " + frames[last].i +
      (f.raw != null && f.raw !== f.i ? " · 原始 " + f.raw : "");
  }
  function seek(i) {
    if (!frames.length) return;
    i = Math.max(0, Math.min(last, i));
    if (i === wanted) return;
    wanted = i;
    evict(key => key >= i-1 && key <= i+4);
    const task = pending = preload(i);
    task.then(result => {
      if (pending !== task || i !== wanted) return;
      display(i,result);
      for (let j=i+1; j<=Math.min(last,i+4); j++) preload(j);
    });
  }
  let raf;
  function pause() {
    running = false;
    cancelAnimationFrame(raf);
    $("play").setAttribute("aria-label","播放");
    $("icon").setAttribute("d","M6 3L21 12 6 21Z");
  }
  function tick(now) {
    if (!running) return;
    const target = anchorTime + (now-anchor)*Number($("speed").value);
    // Never supersede a pending decode on every tick when rendering is slower than playback.
    if (shown === wanted) {
      let i = wanted;
      while (i < last && frames[i+1].t <= target) i++;
      if (i !== wanted) seek(i);
      if (shown === last && target >= frames[last].t + 100) {
        if (!repeat) return pause();
        seek(0);
        anchor = now; anchorTime = 0;
      }
    }
    raf = requestAnimationFrame(tick);
  }
  function toggle() {
    if (!frames.length) return;
    if (running) return pause();
    if (wanted === last) seek(0);
    running = true;
    anchor = performance.now(); anchorTime = frames[wanted].t;
    $("play").setAttribute("aria-label","暂停");
    $("icon").setAttribute("d","M5 4h5v16H5zm9 0h5v16h-5z");
    raf = requestAnimationFrame(tick);
  }
  function jump(i) { pause(); seek(i); }
  $("prev").onclick = () => jump(wanted-1);
  $("next").onclick = () => jump(wanted+1);
  $("play").onclick = toggle;
  $("loop").onclick = () => {
    repeat = !repeat;
    $("loop").setAttribute("aria-pressed",String(repeat));
  };
  $("speed").onchange = () => {
    if (wanted >= 0) {anchor = performance.now(); anchorTime = frames[wanted].t;}
    $("speed").blur();
  };
  function locate(ms) {
    if (!frames.length) return;
    let i = 0;
    while (i < last && frames[i+1].t <= ms) i++;
    jump(i);
    $("seek").value = frames[i].t;
  }
  $("seek").oninput = e => locate(Number(e.target.value));
  $("trace").onclick = e => {
    const rect = $("trace").getBoundingClientRect();
    locate(duration * (e.clientX - rect.left) / rect.width);
  };
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "SELECT" || e.altKey || e.ctrlKey || e.metaKey) return;
    const cmd = {Space:toggle, ArrowLeft:() => jump(wanted-1), ArrowRight:() => jump(wanted+1),
                 Home:() => jump(0), End:() => jump(last), KeyR:reset}[e.code];
    if (cmd) { e.preventDefault(); if (!e.repeat || e.code !== "Space") cmd(); }
  });
  document.addEventListener("visibilitychange", () => {if (document.hidden) pause();});

  function setup(info, index) {
    meta = info;
    frames = index;
    last = frames.length - 1;
    duration = frames[last].t || 1;
    ({lo,hi} = meta);
    const originName = {E:"控制器末端 E", G:"抓取中心 G", reference:"存档参考点"}[meta.reference];
    $("reference").textContent = (meta.status === "diagnostic" ? "诊断 · " : "") + originName;
    $("source").hidden = !embedded;
    $("source").textContent = labels[meta.kind] + " / " + meta.episode +
      (meta.dataset == null ? "" : " / episode " + meta.dataset);
    $("result").textContent = outcomes[meta.outcome] || "未标记";
    $("result").dataset.outcome = meta.outcome || "";
    $("points").textContent = (meta.kind === "inference" ? "重建" : "存档") + " · " + meta.n + " 点";
    $("summary").textContent = meta.count + " 帧 · " + meta.gaps + " 帧缺图" +
      (meta.kind === "inference" ? " · " + meta.pauses + " 次暂停" : "") +
      (meta.missing ? " · 缺 " + meta.missing + " 时隙" : "");
    $("actionLabel").textContent = meta.kind === "inference" ? "已下发" : "目标";
    $("reason").hidden = !meta.reason;
    $("reason").textContent = meta.reason || "";
    $("near").textContent = meta.near + " m";
    $("far").textContent = meta.far + " m";
    $("limit").textContent = meta.maxDistance + " m";
    $("depthScale").style.background = "linear-gradient(90deg," + meta.palette.join(",") + ")";
    timeline();
    drawTrace();
    const requested = Number(location.hash.slice(1));
    const initial = frames.findIndex(f => f.i === requested);
    seek(initial < 0 ? 0 : initial);
  }
  function error(e) {
    $("notice").hidden = false;
    $("notice").textContent = "无法读取 · " + e.message;
  }
  async function load() {
    pause();
    const version = ++generation;
    if (request) request.abort();
    request = new AbortController();
    pending = null;
    evict(() => false);
    frames = [];
    shown = wanted = -1;
    source = $("episode").value;
    $("notice").hidden = false;
    $("notice").textContent = "正在读取轨迹…";
    $("cloudNotice").hidden = $("reason").hidden = true;
    for (const id of ["result","clock","duration","number","phase","actionSource","summary","reference"]) {
      $(id).textContent = "";
    }
    $("seek").value = 0;
    $("segments").replaceChildren();
    $("stages").replaceChildren();
    for (const row of rows) row.cells[1].textContent = row.cells[2].textContent = "—";
    drawTrace();
    try {
      const record = await get("/api/episode/" + source, request.signal);
      if (version === generation) setup(record.meta, record.frames);
    } catch(e) { if (version === generation) error(e); }
  }
  async function library() {
    const items = await get("/api/catalog");
    function options(id, pairs) {
      $(id).replaceChildren(...pairs.map(([value,text]) => new Option(text, value)));
    }
    const byKind = () => items.filter(x => x.kind === $("kind").value);
    function episodes() {
      options("episode",byKind().filter(x => x.task === $("task").value)
        .map(x => [x.id, x.episode + " · " + (outcomes[x.outcome] || "未标记")]));
      load();
    }
    function tasks() {
      options("task", [...new Set(byKind().map(x => x.task))].map(t => [t,t]));
      episodes();
    }
    options("kind", [...new Set(items.map(x => x.kind))].map(k => [k,labels[k]]));
    $("library").hidden = false;
    $("kind").onchange = () => { $("kind").blur(); tasks(); };
    $("task").onchange = () => { $("task").blur(); episodes(); };
    $("episode").onchange = () => { $("episode").blur(); load(); };
    tasks();
  }
  if (embedded) setup(embedded, archive);
  else library().catch(error);
})();
