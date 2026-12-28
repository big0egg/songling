"use strict";
const el = id => document.getElementById(id);
const archive = JSON.parse(el("archive").textContent);
const photo = new Image();
const selector = el("selector");
const blue = el("blue");
const overlay = el("overlay");
const number = n => n.toLocaleString("en-US");
const theme = getComputedStyle(document.documentElement);
const plots = [];
let box = archive.regions[0][1];

function addPlot(canvas, label, stream, stage) {
  // Each triplet is (pixel x, pixel y, blue mask). The mask never enters sampling.
  const points = stream && new Float32Array(Uint8Array.from(atob(stream.data), c => c.charCodeAt(0)).buffer);
  plots.push({canvas, label, points, stage});
}

function prepare(canvas) {
  const scale = Math.max(2, window.devicePixelRatio);
  canvas.width = Math.round(canvas.clientWidth * scale);
  canvas.height = Math.round(canvas.clientHeight * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  return ctx;
}

function drawSelection([x0, y0, x1, y1]) {
  const ctx = prepare(selector);
  const w = selector.clientWidth, h = selector.clientHeight;
  ctx.drawImage(photo, 0, 0, w, h);
  if (x1 - x0 === photo.width && y1 - y0 === photo.height) return;
  const sx = w / photo.width, sy = h / photo.height;
  const rect = [x0*sx, y0*sy, (x1-x0)*sx, (y1-y0)*sy];
  ctx.fillStyle = "rgba(0,10,18,0.38)";
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.rect(...rect);
  ctx.fill("evenodd");
  ctx.strokeStyle = theme.getPropertyValue("--cyan");
  ctx.lineWidth = 2;
  ctx.strokeRect(...rect);
}

function render() {
  const [x0, y0, x1, y1] = box;
  const width = x1-x0, height = y1-y0;
  el("box").textContent = width + " × " + height + " px";
  el("note").textContent = blue.checked
    ? "图中点数按选框内的蓝色像素估算，孔洞和阴影会影响计数。"
    : "图中点数包含选框内的所有投影点，含背景。";
  archive.regions.forEach(([, bounds], i) => {
    el("regions").children[i].setAttribute("aria-pressed", bounds === box);
  });
  drawSelection(box);
  for (const {canvas, label, points, stage} of plots) {
    const ctx = prepare(canvas);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!points) {
      label.textContent = "候选点不足";
      continue;
    }
    const k = Math.min(w / width, h / height);
    const dx = (w - width*k)/2, dy = (h - height*k)/2;
    if (overlay.checked) {
      ctx.globalAlpha = 0.5;
      ctx.drawImage(photo, x0, y0, width, height, dx, dy, width*k, height*k);
      ctx.globalAlpha = 1;
    }
    // Use one marker radius across all three sizes and the two sampling stages.
    const radius = stage === "crop" ? Math.min(1.8, Math.max(0.6, k*0.5))
                                    : Math.min(4.5, Math.max(1.15, k*1.15));
    ctx.fillStyle = theme.getPropertyValue(stage === "fps" ? "--gold" : "--cyan");
    let count = 0;
    ctx.beginPath();
    for (let i=0; i<points.length; i+=3) {
      const u = points[i], v = points[i+1];
      if (u < x0 || u >= x1 || v < y0 || v >= y1 || (blue.checked && !points[i+2])) continue;
      const x = dx+(u-x0)*k, y = dy+(v-y0)*k;
      ctx.moveTo(x+radius, y);
      ctx.arc(x, y, radius, 0, Math.PI*2);
      count++;
    }
    ctx.fill();
    label.textContent = number(count) + " 点";
  }
}

function pixel(event) {
  const r = selector.getBoundingClientRect();
  const position = (v, length) => Math.round(Math.max(0, Math.min(1, v)) * length);
  return [position((event.clientX-r.left)/r.width, photo.width),
          position((event.clientY-r.top)/r.height, photo.height)];
}

let start;
function selection(event) {
  const [x, y] = pixel(event);
  const [a, b] = start;
  return [Math.min(x,a), Math.min(y,b), Math.max(x,a), Math.max(y,b)];
}

photo.onload = () => {
  el("source").textContent = [archive.kind, archive.episode, "帧 " + String(archive.frame).padStart(6, "0")].join("   /   ");
  el("global").textContent = "工作区裁剪后 " + number(archive.crop.total) + " 点   ·   全局 FPS " + number(archive.target) + " 点";
  blue.checked = archive.blue;
  for (const [name, bounds] of archive.regions) {
    const button = document.createElement("button");
    button.textContent = name;
    button.onclick = () => { box = bounds; render(); };
    el("regions").append(button);
  }
  selector.style.aspectRatio = photo.width + " / " + photo.height;
  addPlot(el("crop"), el("before"), archive.crop, "crop");
  for (const item of archive.sizes) {
    const col = el("column").content.firstElementChild.cloneNode(true);
    const title = item.mm + " mm";
    col.querySelector("b").textContent = title;
    col.querySelector("span").textContent = "全局 " + number(item.voxel.total) + " 点";
    for (const figure of col.querySelectorAll("figure")) {
      const stage = figure.classList.contains("fps") ? "fps" : "voxel";
      const canvas = figure.querySelector("canvas");
      canvas.setAttribute("aria-label", title + (stage === "fps" ? " 最远点采样后" : " 体素过滤后"));
      addPlot(canvas, figure.querySelector("output"), item[stage], stage);
    }
    el("matrix").append(col);
  }
  selector.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    selector.setPointerCapture(event.pointerId);
    start = pixel(event);
  };
  selector.onpointermove = event => {
    if (start && event.isPrimary) drawSelection(selection(event));
  };
  selector.onpointerup = event => {
    if (!start || !event.isPrimary) return;
    const next = selection(event);
    if (next[2]-next[0] >= 3 && next[3]-next[1] >= 3) box = next;
    start = null;
    render();
  };
  selector.onpointercancel = () => { start = null; drawSelection(box); };
  blue.onchange = overlay.onchange = render;
  new ResizeObserver(render).observe(el("matrix"));
  render();
};
photo.src = "data:image/png;base64," + archive.image;
