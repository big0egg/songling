"use strict";
(() => {
  const $ = id => document.getElementById(id);
  function readJSON(id) {
    const el = $(id);
    const result = JSON.parse(el.textContent);
    el.remove();
    return result;
  }
  const frames = readJSON("archive"), meta = readJSON("meta");
  const last = frames.length - 1;
  const time = ms => {
    const cs = Math.floor(ms / 10), pad = n => String(n).padStart(2, "0");
    return pad(Math.floor(cs / 6000)) + ":" + pad(Math.floor(cs / 100) % 60) + "." + pad(cs % 100);
  };
  const originName = {E:"控制器末端 E", G:"抓取中心 G", reference:"存档参考点"}[meta.reference];
  $("reference").textContent = (meta.status === "diagnostic" ? "诊断录制 · " : "") + originName;
  $("source").textContent = meta.episode + (meta.dataset === null ? "" : " / episode " + meta.dataset);
  $("points").textContent = "P02  ·  " + meta.n + " 点";
  $("near").textContent = meta.near + " m";
  $("far").textContent = meta.far + " m";
  $("limit").textContent = meta.maxDistance + " m";
  $("duration").textContent = time(frames[last].t);
  $("seek").max = last;
  const stops = ["#9973ff", "#5197ff", "#25d0d4", "#a8ed73", "#ffcf54"];
  $("vectorScale").style.background = "linear-gradient(90deg," + stops.join(",") + ")";
  $("depthScale").style.background = "linear-gradient(90deg," + meta.palette.join(",") + ")";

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
  const {lo, hi} = meta;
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

  // Decode a short lookahead window. Paint the two images and both clouds together.
  const cache = new Map();
  function preload(i) {
    if (cache.has(i)) return cache.get(i);
    const f = frames[i];
    const decoded = (async () => {
      if (f.error) return {error:f.error};
      const img = new Image();
      img.src = "data:image/jpeg;base64," + f.pair;
      await img.decode();
      const bytes = Uint8Array.from(atob(f.points), x => x.charCodeAt(0));
      return {img, points:new Float32Array(bytes.buffer), origin:f.o};
    })().catch(() => ({error:"画面解码失败"}));
    cache.set(i, decoded);
    return decoded;
  }
  let wanted = -1, shown = -1, running = false, repeat = false, anchor = 0, anchorTime = 0;
  function seek(i) {
    i = Math.max(0, Math.min(last, i));
    if (i === wanted) return;
    wanted = i;
    for (const key of cache.keys()) if (key<i-1 || key>i+4) cache.delete(key);
    preload(i).then(result => {
      if (i !== wanted) return;
      const f = frames[i];
      shown = i;
      data = result.error ? null : result;
      $("notice").hidden = !!data;
      $("notice").textContent = data ? "" : "第 " + f.i + " 帧 · " + result.error;
      [$("rgb"),$("rgbd")].forEach((canvas,n) => {
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0,0,canvas.width,canvas.height);
        if (!data) return;
        const w = data.img.width/2, h = data.img.height;
        if (canvas.width !== w || canvas.height !== h) {canvas.width=w; canvas.height=h;}
        ctx.drawImage(data.img,n*w,0,w,h,0,0,w,h);
        $("size").textContent = w + " × " + h;
      });
      redraw();
      $("clock").textContent = time(f.t);
      $("seek").value = i;
      $("seek").style.setProperty("--at", 100*i/(last || 1)+"%");
      $("number").textContent = "帧 " + f.i + " / " + frames[last].i +
        (f.raw != null && f.raw !== f.i ? " · 原始 " + f.raw : "");
      for (let j=i+1; j<=Math.min(last,i+3); j++) preload(j);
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
    let i = wanted;
    while (i < last && frames[i+1].t <= target) i++;
    if (i !== wanted) seek(i);
    if (shown === last && target >= frames[last].t + 100) {
      if (!repeat) return pause();
      seek(0);
      anchor = now; anchorTime = 0;
    }
    raf = requestAnimationFrame(tick);
  }
  function toggle() {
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
  $("speed").onchange = () => {anchor = performance.now(); anchorTime = frames[wanted].t;};
  $("seek").oninput = e => jump(Number(e.target.value));
  document.addEventListener("keydown", e => {
    if (e.target.tagName === "SELECT" || e.altKey || e.ctrlKey || e.metaKey) return;
    const cmd = {Space:toggle, ArrowLeft:() => jump(wanted-1), ArrowRight:() => jump(wanted+1),
                 Home:() => jump(0), End:() => jump(last), KeyR:reset}[e.code];
    if (cmd) { e.preventDefault(); cmd(); }
  });
  document.addEventListener("visibilitychange", () => {if (document.hidden) pause();});
  const requested = Number(location.hash.slice(1));
  const initial = frames.findIndex(f => f.i === requested);
  seek(initial < 0 ? 0 : initial);
})();
