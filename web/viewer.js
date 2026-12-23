// splatcore web viewer: WebGL2 Gaussian splat renderer + training timeline.
//
// The projection math mirrors include/splat/rasterizer.hpp (EWA splatting,
// OpenCV camera convention, +0.3 px low-pass, 0.99 alpha clamp, 1/255 cutoff),
// so what you see here is the same model the C++ trainer evaluated.
// Compositing is back-to-front "over" (equivalent to the C++ front-to-back
// sum, minus early termination).

const $ = (s) => document.querySelector(s);
const TARGET = [0, 0.1, 0];
const UP = [0, -1, 0];
const FOV_Y = (50 * Math.PI) / 180; // same as the training cameras
const TEX_W = 1024;                 // data texture width in texels (4 texels per Gaussian)

// ---------------------------------------------------------------- math
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const crossv = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; };
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

// Same construction as Camera::look_at in scene.hpp: rows of R = right, down, forward.
function lookAt(eye, target) {
  const f = norm(sub(target, eye));
  const r = norm(crossv(f, UP));
  const d = crossv(f, r);
  const R = [r[0], r[1], r[2], d[0], d[1], d[2], f[0], f[1], f[2]]; // row-major
  const t = [-(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]),
             -(R[3] * eye[0] + R[4] * eye[1] + R[5] * eye[2]),
             -(R[6] * eye[0] + R[7] * eye[1] + R[8] * eye[2])];
  return { R, t };
}
function orbitEye(o) {
  const ce = Math.cos(o.elev);
  return [TARGET[0] + o.radius * ce * Math.cos(o.az), TARGET[1] - o.radius * Math.sin(o.elev),
          TARGET[2] + o.radius * ce * Math.sin(o.az)];
}
function cameraToOrbit(cam) {
  const R = cam.R, t = cam.t;
  const eye = [-(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]),
               -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]),
               -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])];
  const d = sub(eye, TARGET);
  const radius = Math.hypot(d[0], d[1], d[2]);
  return { az: Math.atan2(d[2], d[0]), elev: Math.asin(-d[1] / radius), radius };
}

// ---------------------------------------------------------------- data
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get('content-length') || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer()).buffer;
  const reader = res.body.getReader();
  const out = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got);
    got += value.length;
    onProgress(got / total);
  }
  return out.buffer;
}

// Decodes 20-byte records (see append_snapshot in io.hpp) into float arrays.
function decodeSnapshots(buf, n, fmt) {
  const recs = buf.byteLength / fmt.record_bytes;
  const count = Math.round(recs / n);
  const i16 = new Int16Array(buf);
  const i8 = new Int8Array(buf);
  const u8 = new Uint8Array(buf);
  const snaps = [];
  for (let s = 0; s < count; s++) {
    const pos = new Float32Array(3 * n), ls = new Float32Array(3 * n), q = new Float32Array(4 * n), rgba = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) {
      const rec = s * n + i, b = rec * fmt.record_bytes, h = b >> 1;
      for (let k = 0; k < 3; k++) {
        pos[3 * i + k] = (i16[h + k] / 32767) * fmt.pos_range;
        ls[3 * i + k] = (i16[h + 3 + k] / 32767) * fmt.log_scale_range;
      }
      let qw = i8[b + 12], qx = i8[b + 13], qy = i8[b + 14], qz = i8[b + 15];
      const ql = Math.hypot(qw, qx, qy, qz) || 1;
      q[4 * i] = qw / ql; q[4 * i + 1] = qx / ql; q[4 * i + 2] = qy / ql; q[4 * i + 3] = qz / ql;
      for (let k = 0; k < 4; k++) rgba[4 * i + k] = u8[b + 16 + k] / 255;
    }
    snaps.push({ pos, ls, q, rgba });
  }
  return snaps;
}

// Writes the GPU layout: 4 RGBA32F texels per Gaussian:
//   [mean.xyz, _] [cov xx, xy, xz, yy] [cov yz, zz, _, _] [r, g, b, opacity]
function packState(out, n, pos, ls, q, rgba) {
  for (let i = 0; i < n; i++) {
    const w = q[4 * i], x = q[4 * i + 1], y = q[4 * i + 2], z = q[4 * i + 3];
    const s0 = Math.exp(ls[3 * i]), s1 = Math.exp(ls[3 * i + 1]), s2 = Math.exp(ls[3 * i + 2]);
    // M = R(q) * diag(s)
    const m00 = (1 - 2 * (y * y + z * z)) * s0, m01 = 2 * (x * y - w * z) * s1, m02 = 2 * (x * z + w * y) * s2;
    const m10 = 2 * (x * y + w * z) * s0, m11 = (1 - 2 * (x * x + z * z)) * s1, m12 = 2 * (y * z - w * x) * s2;
    const m20 = 2 * (x * z - w * y) * s0, m21 = 2 * (y * z + w * x) * s1, m22 = (1 - 2 * (x * x + y * y)) * s2;
    const o = 16 * i;
    out[o] = pos[3 * i]; out[o + 1] = pos[3 * i + 1]; out[o + 2] = pos[3 * i + 2]; out[o + 3] = 0;
    out[o + 4] = m00 * m00 + m01 * m01 + m02 * m02;
    out[o + 5] = m00 * m10 + m01 * m11 + m02 * m12;
    out[o + 6] = m00 * m20 + m01 * m21 + m02 * m22;
    out[o + 7] = m10 * m10 + m11 * m11 + m12 * m12;
    out[o + 8] = m10 * m20 + m11 * m21 + m12 * m22;
    out[o + 9] = m20 * m20 + m21 * m21 + m22 * m22;
    out[o + 10] = 0; out[o + 11] = 0;
    out[o + 12] = rgba[4 * i]; out[o + 13] = rgba[4 * i + 1]; out[o + 14] = rgba[4 * i + 2]; out[o + 15] = rgba[4 * i + 3];
  }
}

// ---------------------------------------------------------------- GL
const SPLAT_VS = `#version 300 es
precision highp float; precision highp int;
uniform highp sampler2D uData;
uniform mat3 uR; uniform vec3 uT; uniform vec4 uIntr; uniform vec2 uView;
uniform float uLowPass; uniform int uDepthMode; uniform vec2 uDepthRange;
in vec2 aCorner; in uint aIndex;
out vec4 vColor; out vec3 vConic; out vec2 vOff;
vec4 fetch(uint i, uint k) { uint p = i * 4u + k; return texelFetch(uData, ivec2(int(p % ${TEX_W}u), int(p / ${TEX_W}u)), 0); }
// Polynomial fit of the Turbo colormap (Google, Apache-2.0).
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x); vec2 v2 = v4.zw * v4.z;
  return vec3(dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
              dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
              dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973)));
}
void main() {
  vec4 c0 = fetch(aIndex, 0u), c1 = fetch(aIndex, 1u), c2 = fetch(aIndex, 2u), col = fetch(aIndex, 3u);
  vec3 tc = uR * c0.xyz + uT;
  if (tc.z < 0.2 || col.a < 1.0 / 255.0) { gl_Position = vec4(0, 0, 2, 1); return; }
  mat3 S = mat3(c1.x, c1.y, c1.z, c1.y, c1.w, c2.x, c1.z, c2.x, c2.y);
  float iz = 1.0 / tc.z;
  vec3 j0 = vec3(uIntr.x * iz, 0.0, -uIntr.x * tc.x * iz * iz);
  vec3 j1 = vec3(0.0, uIntr.y * iz, -uIntr.y * tc.y * iz * iz);
  vec3 t0 = j0 * uR, t1 = j1 * uR;               // rows of J * R_cam
  float a = dot(t0, S * t0) + uLowPass, b = dot(t0, S * t1), c = dot(t1, S * t1) + uLowPass;
  float det = a * c - b * b;
  if (det <= 0.0) { gl_Position = vec4(0, 0, 2, 1); return; }
  float mid = 0.5 * (a + c);
  float lam = mid + sqrt(max(0.1, mid * mid - det));
  // Quad just large enough that alpha falls below 1/255 at its edge.
  float k = min(3.0, sqrt(2.0 * log(max(1.0001, 255.0 * col.a))));
  float r = min(ceil(k * sqrt(lam)), 2048.0);
  vec2 uv = vec2(uIntr.x * tc.x * iz + uIntr.z, uIntr.y * tc.y * iz + uIntr.w);
  vec2 off = aCorner * r;
  vec2 px = uv + off;
  gl_Position = vec4(px.x / uView.x * 2.0 - 1.0, 1.0 - px.y / uView.y * 2.0, 0.0, 1.0);
  vOff = off;
  vConic = vec3(c, -b, a) / det;
  vec3 rgb = col.rgb;
  if (uDepthMode == 1) rgb = turbo(1.0 - (tc.z - uDepthRange.x) / (uDepthRange.y - uDepthRange.x));
  vColor = vec4(rgb, col.a);
}`;
const SPLAT_FS = `#version 300 es
precision highp float;
in vec4 vColor; in vec3 vConic; in vec2 vOff; out vec4 o;
void main() {
  float power = -0.5 * (vConic.x * vOff.x * vOff.x + vConic.z * vOff.y * vOff.y) - vConic.y * vOff.x * vOff.y;
  if (power > 0.0) discard;
  float a = min(0.99, vColor.a * exp(power));
  if (a < 1.0 / 255.0) discard;
  o = vec4(vColor.rgb * a, a);
}`;
const LINE_VS = `#version 300 es
precision highp float;
uniform mat3 uR; uniform vec3 uT; uniform vec4 uIntr; uniform vec2 uView;
in vec3 aPos; in vec4 aColor; out vec4 vColor;
void main() {
  vec3 p = uR * aPos + uT;
  float n = 0.05, f = 100.0;
  gl_Position = vec4(2.0 * (uIntr.x * p.x + uIntr.z * p.z) / uView.x - p.z,
                     p.z - 2.0 * (uIntr.y * p.y + uIntr.w * p.z) / uView.y,
                     p.z * (f + n) / (f - n) - 2.0 * f * n / (f - n), p.z);
  vColor = aColor;
}`;
const LINE_FS = `#version 300 es
precision highp float; in vec4 vColor; out vec4 o; void main() { o = vec4(vColor.rgb * vColor.a, vColor.a); }`;

function compile(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  const nu = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < nu; i++) { const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
  return { p, u };
}

// One drawable set of Gaussians: a data texture plus a sorted index buffer.
class SplatSet {
  constructor(gl, prog, quad, n) {
    this.gl = gl; this.n = n;
    this.rows = Math.ceil((4 * n) / TEX_W);
    this.packed = new Float32Array(this.rows * TEX_W * 4);
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, TEX_W, this.rows);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    this.order = new Uint32Array(n);
    this.depthKeys = new Uint16Array(n);
    this.counts = new Uint32Array(65536);
    this.z = new Float32Array(n);
    this.idxBuf = gl.createBuffer();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    const ac = gl.getAttribLocation(prog.p, 'aCorner');
    gl.enableVertexAttribArray(ac);
    gl.vertexAttribPointer(ac, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.order.byteLength, gl.DYNAMIC_DRAW);
    const ai = gl.getAttribLocation(prog.p, 'aIndex');
    gl.enableVertexAttribArray(ai);
    gl.vertexAttribIPointer(ai, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(ai, 1);
    gl.bindVertexArray(null);
  }
  upload() {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEX_W, this.rows, gl.RGBA, gl.FLOAT, this.packed);
  }
  // Back-to-front 16-bit counting sort on camera-space depth.
  sort(R, t, version) {
    const key = R.join(',') + '|' + t.join(',') + '|' + version;
    if (key === this.sortKey) return;
    this.sortKey = key;
    const n = this.n, P = this.packed, keys = this.depthKeys, counts = this.counts;
    let zmin = Infinity, zmax = -Infinity;
    const z = this.z;
    for (let i = 0; i < n; i++) {
      const o = 16 * i;
      const d = R[6] * P[o] + R[7] * P[o + 1] + R[8] * P[o + 2] + t[2];
      z[i] = d;
      if (d < zmin) zmin = d;
      if (d > zmax) zmax = d;
    }
    const scale = 65535 / Math.max(1e-6, zmax - zmin);
    counts.fill(0);
    for (let i = 0; i < n; i++) { const k = 65535 - ((z[i] - zmin) * scale) | 0; keys[i] = k; counts[k]++; }
    for (let k = 1; k < 65536; k++) counts[k] += counts[k - 1];
    for (let i = n - 1; i >= 0; i--) this.order[--counts[keys[i]]] = i;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.idxBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.order);
  }
  draw(prog) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(prog.u.uData, 0);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.n);
    gl.bindVertexArray(null);
  }
}

// ---------------------------------------------------------------- app
async function main() {
  const canvas = $('#gl');
  const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true, alpha: false });
  if (!gl) { $('#load-msg').textContent = 'THIS DEMO NEEDS WEBGL2'; return; }

  const setLoad = (f, msg) => { $('#load-bar').style.width = `${Math.round(f * 100)}%`; if (msg) $('#load-msg').textContent = msg; };
  const manifest = await (await fetch('data/manifest.json')).json();
  const n = manifest.num_gaussians;
  setLoad(0.05, `LOADING ${n.toLocaleString()} GAUSSIANS × ${manifest.snapshots.length} TRAINING SNAPSHOTS`);
  const tlBuf = await fetchWithProgress('data/timeline.bin', (f) => setLoad(0.05 + 0.8 * f));
  const gtBuf = await fetchWithProgress('data/ground_truth.bin', (f) => setLoad(0.85 + 0.1 * f));
  const snaps = decodeSnapshots(tlBuf, n, manifest.format);
  const gtSnap = decodeSnapshots(gtBuf, manifest.num_gt_gaussians, manifest.format)[0];
  setLoad(1);

  const splatProg = compile(gl, SPLAT_VS, SPLAT_FS);
  const lineProg = compile(gl, LINE_VS, LINE_FS);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

  const pred = new SplatSet(gl, splatProg, quad, n);
  const gt = new SplatSet(gl, splatProg, quad, manifest.num_gt_gaussians);
  packState(gt.packed, gt.n, gtSnap.pos, gtSnap.ls, gtSnap.q, gtSnap.rgba);
  gt.upload();

  // Interpolated training state at fractional snapshot index s.
  const tmp = { pos: new Float32Array(3 * n), ls: new Float32Array(3 * n), q: new Float32Array(4 * n), rgba: new Float32Array(4 * n) };
  let packedAt = -1;
  function setTimeline(s) {
    if (s === packedAt) return;
    packedAt = s;
    const i0 = Math.floor(s), i1 = Math.min(snaps.length - 1, i0 + 1), f = s - i0;
    const A = snaps[i0], B = snaps[i1];
    for (let i = 0; i < 3 * n; i++) { tmp.pos[i] = lerp(A.pos[i], B.pos[i], f); tmp.ls[i] = lerp(A.ls[i], B.ls[i], f); }
    for (let i = 0; i < n; i++) {
      const o = 4 * i;
      const sgn = A.q[o] * B.q[o] + A.q[o + 1] * B.q[o + 1] + A.q[o + 2] * B.q[o + 2] + A.q[o + 3] * B.q[o + 3] < 0 ? -1 : 1;
      let l = 0;
      for (let k = 0; k < 4; k++) { const v = lerp(A.q[o + k], sgn * B.q[o + k], f); tmp.q[o + k] = v; l += v * v; }
      l = Math.sqrt(l) || 1;
      for (let k = 0; k < 4; k++) { tmp.q[o + k] /= l; tmp.rgba[o + k] = lerp(A.rgba[o + k], B.rgba[o + k], f); }
    }
    packState(pred.packed, n, tmp.pos, tmp.ls, tmp.q, tmp.rgba);
    pred.upload();
  }

  // Camera frustums: training rig (cyan) and held-out cameras (magenta).
  const lineBuf = gl.createBuffer();
  const lineVao = gl.createVertexArray();
  function buildFrustums(selected) {
    const verts = [];
    const add = (cam, color, size) => {
      const R = cam.R, t = cam.t;
      const C = [-(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]), -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]), -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2])];
      const w = (px, py) => {
        const d = [((px - cam.cx) / cam.fx) * size, ((py - cam.cy) / cam.fy) * size, size];
        return [C[0] + R[0] * d[0] + R[3] * d[1] + R[6] * d[2], C[1] + R[1] * d[0] + R[4] * d[1] + R[7] * d[2], C[2] + R[2] * d[0] + R[5] * d[1] + R[8] * d[2]];
      };
      const k = [w(0, 0), w(cam.w, 0), w(cam.w, cam.h), w(0, cam.h)];
      const seg = (a, b) => verts.push(...a, ...color, ...b, ...color);
      for (let i = 0; i < 4; i++) { seg(C, k[i]); seg(k[i], k[(i + 1) % 4]); }
    };
    manifest.train_cameras.forEach((c) => add(c, [0.37, 0.95, 1.0, 0.28], 0.22));
    manifest.test_cameras.forEach((c, i) => { if (i !== selected) add(c, [1.0, 0.31, 0.85, 0.95], 0.3); });
    gl.bindVertexArray(lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
    const ap = gl.getAttribLocation(lineProg.p, 'aPos'), ac = gl.getAttribLocation(lineProg.p, 'aColor');
    gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(ac); gl.vertexAttribPointer(ac, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return verts.length / 7;
  }
  let lineCount = buildFrustums(-1);

  // ---------------------------------------------------------- state
  const state = {
    view: 'pred', shade: 'color', showCams: true, spin: true,
    orbit: { az: 0.6, elev: 0.42, radius: 7.5 },
    flight: null,
    selected: -1,
    split: 0.5,
    t: 0, playing: false, playStart: 0, playFrom: 0,
  };
  const maxT = snaps.length - 1;
  const PLAY_SECONDS = 11;

  // ---------------------------------------------------------- UI wiring
  const camsEl = $('#cams');
  manifest.test_cameras.forEach((c, i) => {
    const b = document.createElement('button');
    b.className = 'cam';
    b.innerHTML = `<b>${c.psnr.toFixed(1)} dB</b><span>view ${i + 1} · depth ${(100 * c.depth_delta105).toFixed(1)}%</span>`;
    b.onclick = () => flyTo(i);
    camsEl.appendChild(b);
  });
  function setView(v) {
    state.view = v;
    document.querySelectorAll('#seg-view .btn').forEach((b) => b.classList.toggle('on', b.dataset.view === v));
    $('#split').style.display = v === 'split' ? 'block' : 'none';
  }
  function setShade(s) {
    state.shade = s;
    document.querySelectorAll('#seg-shade .btn').forEach((b) => b.classList.toggle('on', b.dataset.shade === s));
  }
  document.querySelectorAll('#seg-view .btn').forEach((b) => (b.onclick = () => setView(b.dataset.view)));
  document.querySelectorAll('#seg-shade .btn').forEach((b) => (b.onclick = () => setShade(b.dataset.shade)));
  const toggle = (id, key) => { state[key] = !state[key]; $(id).classList.toggle('on', state[key]); };
  $('#btn-cams').onclick = () => toggle('#btn-cams', 'showCams');
  $('#btn-spin').onclick = () => toggle('#btn-spin', 'spin');

  function banner(html, ms = 2600) {
    const el = $('#banner');
    el.innerHTML = html;
    el.classList.add('show');
    clearTimeout(banner.h);
    banner.h = setTimeout(() => el.classList.remove('show'), ms);
  }

  function flyTo(i) {
    const cam = manifest.test_cameras[i];
    const to = cameraToOrbit(cam);
    const from = { ...state.orbit };
    let daz = to.az - from.az;
    daz = Math.atan2(Math.sin(daz), Math.cos(daz));
    state.flight = { from, to: { ...to, az: from.az + daz }, start: performance.now(), dur: 1400 };
    state.selected = i;
    state.spin = false; $('#btn-spin').classList.remove('on');
    lineCount = buildFrustums(i);
    document.querySelectorAll('.cam').forEach((b, k) => b.classList.toggle('on', k === i));
    state.t = maxT;
    pause();
    setView('split');
    banner(`Held-out view ${i + 1}: never seen in training. Prediction <b>${cam.psnr.toFixed(2)} dB</b> PSNR, depth AbsRel <b>${(100 * cam.depth_absrel).toFixed(2)}%</b>`, 4200);
  }
  function clearSelection() {
    if (state.selected < 0) return;
    state.selected = -1;
    lineCount = buildFrustums(-1);
    document.querySelectorAll('.cam').forEach((b) => b.classList.remove('on'));
  }

  // Timeline + chart
  const playIcon = $('#play-icon');
  const setPlayIcon = () => (playIcon.innerHTML = state.playing ? '<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>' : '<path d="M7 4l13 8-13 8z"/>');
  function play() {
    if (state.t >= maxT) state.t = 0;
    state.playing = true; state.playStart = performance.now(); state.playFrom = state.t;
    setPlayIcon();
  }
  function pause() { state.playing = false; setPlayIcon(); }
  $('#play').onclick = () => (state.playing ? pause() : play());
  const scrub = $('#scrub');
  const scrubTo = (e) => {
    const r = scrub.getBoundingClientRect();
    state.t = clamp((e.clientX - r.left) / r.width, 0, 1) * maxT;
    pause();
  };
  scrub.addEventListener('pointerdown', (e) => { scrub.setPointerCapture(e.pointerId); scrubTo(e); scrub.onpointermove = scrubTo; });
  scrub.addEventListener('pointerup', () => (scrub.onpointermove = null));
  $('#tl-end').textContent = `iteration ${manifest.snapshots[maxT].iter.toLocaleString()}`;

  const chart = $('#chart');
  const cctx = chart.getContext('2d');
  function drawChart() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const W = chart.clientWidth * dpr, H = chart.clientHeight * dpr;
    if (chart.width !== W || chart.height !== H) { chart.width = W; chart.height = H; }
    cctx.clearRect(0, 0, W, H);
    const ps = manifest.snapshots.map((s) => s.psnr), ds = manifest.snapshots.map((s) => s.depth_delta105);
    const pmin = Math.floor(Math.min(...ps)) - 1, pmax = Math.ceil(Math.max(...ps)) + 1;
    const X = (i) => (i / maxT) * W;
    const series = (vals, lo, hi, color, fill) => {
      const Y = (v) => H - 4 * dpr - ((v - lo) / (hi - lo)) * (H - 10 * dpr);
      cctx.beginPath();
      vals.forEach((v, i) => (i ? cctx.lineTo(X(i), Y(v)) : cctx.moveTo(X(i), Y(v))));
      cctx.strokeStyle = color; cctx.lineWidth = 1.6 * dpr; cctx.shadowColor = color; cctx.shadowBlur = 10 * dpr; cctx.stroke();
      cctx.shadowBlur = 0;
      if (fill) {
        cctx.lineTo(W, H); cctx.lineTo(0, H); cctx.closePath();
        const g = cctx.createLinearGradient(0, 0, 0, H); g.addColorStop(0, fill); g.addColorStop(1, 'transparent');
        cctx.fillStyle = g; cctx.fill();
      }
    };
    series(ds, 0, 1, 'rgba(255,79,216,0.85)', null);
    series(ps, pmin, pmax, 'rgba(94,242,255,1)', 'rgba(94,242,255,0.18)');
    const x = X(state.t);
    cctx.fillStyle = 'rgba(255,255,255,0.9)';
    cctx.fillRect(x - 0.75 * dpr, 0, 1.5 * dpr, H);
    cctx.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
    cctx.fillStyle = 'rgba(94,242,255,0.9)'; cctx.fillText('PSNR on unseen views', 6 * dpr, 12 * dpr);
    cctx.fillStyle = 'rgba(255,79,216,0.9)'; cctx.fillText('depth within 5%', 6 * dpr, 24 * dpr);
  }

  // Interpolated metrics at timeline position.
  function metricsAt(t) {
    const i0 = Math.floor(t), i1 = Math.min(maxT, i0 + 1), f = t - i0;
    const A = manifest.snapshots[i0], B = manifest.snapshots[i1];
    return { iter: lerp(A.iter, B.iter, f), psnr: lerp(A.psnr, B.psnr, f), absrel: lerp(A.depth_absrel, B.depth_absrel, f), delta: lerp(A.depth_delta105, B.depth_delta105, f) };
  }

  // Orbit controls (pointer + wheel + pinch-free single-finger orbit).
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
    state.flight = null;
    if (state.selected >= 0) clearSelection();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag = { x: e.clientX, y: e.clientY };
    state.orbit.az += dx * 0.006;
    state.orbit.elev = clamp(state.orbit.elev + dy * 0.005, -0.2, 1.45);
  });
  canvas.addEventListener('pointerup', () => (drag = null));
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.orbit.radius = clamp(state.orbit.radius * Math.exp(e.deltaY * 0.001), 2.2, 14);
    if (state.selected >= 0) clearSelection();
  }, { passive: false });

  // Split handle
  const splitEl = $('#split');
  splitEl.querySelector('.handle').addEventListener('pointerdown', (e) => {
    e.target.setPointerCapture(e.pointerId);
    e.target.onpointermove = (ev) => (state.split = clamp(ev.clientX / innerWidth, 0.02, 0.98));
    e.target.onpointerup = () => (e.target.onpointermove = null);
  });

  addEventListener('keydown', (e) => {
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); state.playing ? pause() : play(); }
    else if (k === '1') setView('pred');
    else if (k === '2') setView('gt');
    else if (k === 's') setView(state.view === 'split' ? 'pred' : 'split');
    else if (k === 'c') setShade('color');
    else if (k === 'd') setShade(state.shade === 'depth' ? 'color' : 'depth');
    else if (k === 'r') toggle('#btn-cams', 'showCams');
    else if (k === 'o') toggle('#btn-spin', 'spin');
    else if (k >= '3' && k <= '9' && +k - 2 <= manifest.test_cameras.length) flyTo(+k - 3);
  });

  $('#s-n').textContent = n.toLocaleString();

  // ---------------------------------------------------------- frame loop
  let last = performance.now(), fpsAcc = 0, fpsN = 0;
  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    fpsAcc += dt; fpsN++;
    if (fpsAcc > 0.5) { $('#s-fps').textContent = `${Math.round(fpsN / fpsAcc)} fps`; fpsAcc = 0; fpsN = 0; }

    if (state.playing) {
      state.t = Math.min(maxT, state.playFrom + ((now - state.playStart) / 1000) * (maxT / PLAY_SECONDS));
      if (state.t >= maxT) pause();
    }
    if (state.flight) {
      const f = ease(clamp((now - state.flight.start) / state.flight.dur, 0, 1));
      for (const k of ['az', 'elev', 'radius']) state.orbit[k] = lerp(state.flight.from[k], state.flight.to[k], f);
      if (f >= 1) state.flight = null;
    } else if (state.spin && !drag) {
      state.orbit.az += dt * 0.12;
    }
    setTimeline(state.t);

    // UI
    const m = metricsAt(state.t);
    $('#s-iter').textContent = Math.round(m.iter).toLocaleString();
    $('#s-psnr').innerHTML = `${m.psnr.toFixed(2)}<small>dB</small>`;
    $('#s-delta').textContent = `${(100 * m.delta).toFixed(1)}%`;
    $('#s-absrel').textContent = `${(100 * m.absrel).toFixed(2)}%`;
    $('#tl-now').textContent = `iteration ${Math.round(m.iter).toLocaleString()}`;
    $('#fill').style.width = `${(100 * state.t) / maxT}%`;
    $('#knob').style.left = `${(100 * state.t) / maxT}%`;
    splitEl.style.left = `${state.split * 100}%`;
    drawChart();

    // Camera
    const dpr = Math.min(1.5, devicePixelRatio || 1);
    const W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const eye = orbitEye(state.orbit);
    const { R, t } = lookAt(eye, TARGET);
    const fy = (0.5 * H) / Math.tan(FOV_Y / 2);
    const Rcol = [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]; // column-major for GLSL

    gl.viewport(0, 0, W, H);
    const bg = manifest.background;
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(splatProg.p);
    const u = splatProg.u;
    gl.uniformMatrix3fv(u.uR, false, Rcol);
    gl.uniform3fv(u.uT, t);
    gl.uniform4f(u.uIntr, fy, fy, W / 2, H / 2);
    gl.uniform2f(u.uView, W, H);
    gl.uniform1f(u.uLowPass, manifest.low_pass);
    gl.uniform1i(u.uDepthMode, state.shade === 'depth' ? 1 : 0);
    gl.uniform2f(u.uDepthRange, state.orbit.radius - 1.9, state.orbit.radius + 1.5);

    const drawSet = (set, x0, x1) => {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(x0, 0, x1 - x0, H);
      set.sort(R, t, set === pred ? packedAt : 0);
      set.draw(splatProg);
      gl.disable(gl.SCISSOR_TEST);
    };
    if (state.view === 'pred') drawSet(pred, 0, W);
    else if (state.view === 'gt') drawSet(gt, 0, W);
    else {
      const sx = Math.round(state.split * W);
      drawSet(gt, 0, sx);
      drawSet(pred, sx, W);
    }

    if (state.showCams) {
      gl.useProgram(lineProg.p);
      gl.uniformMatrix3fv(lineProg.u.uR, false, Rcol);
      gl.uniform3fv(lineProg.u.uT, t);
      gl.uniform4f(lineProg.u.uIntr, fy, fy, W / 2, H / 2);
      gl.uniform2f(lineProg.u.uView, W, H);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.bindVertexArray(lineVao);
      gl.drawArrays(gl.LINES, 0, lineCount);
      gl.bindVertexArray(null);
    }
    requestAnimationFrame(frame);
  }

  $('#loading').style.opacity = '0';
  setTimeout(() => $('#loading').remove(), 700);
  requestAnimationFrame(frame);
  setTimeout(() => { play(); banner('Training replay: random noise → 3D scene. Drag to orbit · <b>D</b> depth vision · click a held-out camera'); }, 700);
}

main().catch((e) => {
  console.error(e);
  const el = document.querySelector('#load-msg');
  if (el) el.textContent = `ERROR: ${e.message}`;
});
