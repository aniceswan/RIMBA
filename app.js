// RIMBA web: kamera/unggah -> prapemrosesan seperti saat pelatihan -> ONNX di browser -> TTA orient.
(() => {
  "use strict";

  const MODEL_URL = "model/rimba-v8-fold0.onnx";
  const CACHE = 352;     // foto diperkecil utuh ke 352 x 352 (bikubik), seperti cache pelatihan
  const SIZE = 320;      // lalu 320 x 320 (bilinear antialias), resolusi evaluasi
  const CLASSES = 30;
  const SPECIES = window.RIMBA_SPECIES;

  const $ = (s) => document.querySelector(s);
  const screens = { home: $("#home"), camera: $("#camera"), result: $("#result") };
  const video = $("#video");
  const state = { session: null, loading: null, progress: 0, stream: null, facing: "environment", photoUrl: null, busy: false, runs: 0 };
  window.__rimba = { ready: false, last: null, runs: 0, error: null };

  // ------------------------------------------------------------------ util
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (p) => `${Math.round(p * 100)}%`;
  const fmtNum = (x, d = 1) => x.toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });

  function sciHTML(sp) {
    if (sp.group.startsWith("Tingkat suku")) return esc(sp.name);
    const t = sp.name.split(" ");
    let out = `<i>${esc(t[0])}</i>`, k = 1;
    if (t[1] && /^[a-z][a-z-]+$/.test(t[1])) { out += ` <i>${esc(t[1])}</i>`; k = 2; }
    if (k < t.length) out += " " + esc(t.slice(k).join(" "));
    return out;
  }
  const metaText = (sp) => (sp.local ? `${sp.local} · ${sp.group}` : sp.group);

  function show(name) {
    for (const [key, el] of Object.entries(screens)) el.hidden = key !== name;
    window.scrollTo(0, 0);
  }

  let toastTimer = 0;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg; el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
  }

  // ------------------------------------------------------------------ model
  function setStatus(kind, text) {
    const el = $("#model-status");
    el.classList.toggle("ready", kind === "ready");
    el.classList.toggle("error", kind === "error");
    el.querySelector(".txt").textContent = text;
  }

  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) { const buf = new Uint8Array(await res.arrayBuffer()); onProgress(1); return buf; }
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      onProgress(Math.min(got / total, 1));
    }
    const out = new Uint8Array(got); let offset = 0;
    for (const c of chunks) { out.set(c, offset); offset += c.length; }
    return out;
  }

  function loadModel() {
    if (state.loading) return state.loading;
    ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;
    state.loading = (async () => {
      setStatus("loading", "Mengunduh model… 0%");
      const bytes = await fetchWithProgress(MODEL_URL, (p) => {
        state.progress = p;
        setStatus("loading", `Mengunduh model… ${Math.round(p * 100)}%`);
      });
      setStatus("loading", "Menyiapkan model…");
      state.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      setStatus("ready", "Model siap · berjalan di perangkatmu");
      window.__rimba.ready = true;
      return state.session;
    })().catch((err) => {
      state.loading = null;
      window.__rimba.error = String(err);
      setStatus("error", "Model gagal dimuat. Periksa koneksi lalu muat ulang halaman.");
      throw err;
    });
    return state.loading;
  }

  // ------------------------------------------------------------------ prapemrosesan
  // 1) Foto utuh diperkecil ke 352 x 352 (rasio tidak dipertahankan, sama seperti cache pelatihan).
  //    Penurunan bertahap (setengah per langkah) meniru resampling ber-antialias pada PIL.
  function squareRGBA(source, sw, sh) {
    let canvas = source, w = sw, h = sh;
    while (w > CACHE * 2 || h > CACHE * 2) {
      const nw = Math.max(CACHE, Math.round(w / 2)), nh = Math.max(CACHE, Math.round(h / 2));
      const c = document.createElement("canvas"); c.width = nw; c.height = nh;
      const g = c.getContext("2d");
      g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
      g.drawImage(canvas, 0, 0, w, h, 0, 0, nw, nh);
      canvas = c; w = nw; h = nh;
    }
    const out = document.createElement("canvas"); out.width = CACHE; out.height = CACHE;
    const g = out.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(canvas, 0, 0, w, h, 0, 0, CACHE, CACHE);
    return g.getImageData(0, 0, CACHE, CACHE).data;
  }

  // 2) 352 -> 320 dengan bobot yang sama seperti torch F.interpolate(bilinear, antialias=True).
  function aaWeights(inSize, outSize) {
    const scale = inSize / outSize, support = scale >= 1 ? scale : 1, inv = scale >= 1 ? 1 / scale : 1;
    const start = new Int32Array(outSize), weights = [];
    for (let i = 0; i < outSize; i++) {
      const center = scale * (i + 0.5);
      const lo = Math.max(Math.trunc(center - support + 0.5), 0);
      const hi = Math.min(Math.trunc(center + support + 0.5), inSize);
      const w = []; let total = 0;
      for (let x = lo; x < hi; x++) { const v = Math.max(0, 1 - Math.abs((x - center + 0.5) * inv)); w.push(v); total += v; }
      start[i] = lo; weights.push(Float32Array.from(w, (v) => (total ? v / total : 0)));
    }
    return { start, weights };
  }
  const AA = aaWeights(CACHE, SIZE);

  function toTensorCHW(rgba) {
    const tmp = new Float32Array(3 * CACHE * SIZE); // lintasan horizontal: [c][y(352)][x(320)]
    for (let y = 0; y < CACHE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const s = AA.start[x], w = AA.weights[x];
        let r = 0, g = 0, b = 0;
        for (let k = 0; k < w.length; k++) {
          const p = (y * CACHE + s + k) * 4;
          r += w[k] * rgba[p]; g += w[k] * rgba[p + 1]; b += w[k] * rgba[p + 2];
        }
        const o = y * SIZE + x;
        tmp[o] = r / 255; tmp[CACHE * SIZE + o] = g / 255; tmp[2 * CACHE * SIZE + o] = b / 255;
      }
    }
    const out = new Float32Array(3 * SIZE * SIZE); // lintasan vertikal
    for (let c = 0; c < 3; c++) {
      const src = c * CACHE * SIZE, dst = c * SIZE * SIZE;
      for (let y = 0; y < SIZE; y++) {
        const s = AA.start[y], w = AA.weights[y];
        for (let x = 0; x < SIZE; x++) {
          let v = 0;
          for (let k = 0; k < w.length; k++) v += w[k] * tmp[src + (s + k) * SIZE + x];
          out[dst + y * SIZE + x] = v;
        }
      }
    }
    return out;
  }

  // 3) Delapan tampilan dihedral, urutan sama dengan campaign_v11.dihedral_views:
  //    v_j = rot90(x, j), w_j = rot90(hflip(x), j), j = 0..3 (torch.rot90 pada dims H, W).
  function dihedralViews(x) {
    const N = SIZE, P = N * N, out = new Float32Array(8 * 3 * P);
    for (let v = 0; v < 8; v++) {
      const k = v % 4, flip = v >= 4, base = v * 3 * P;
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          let a, b;
          if (k === 0) { a = i; b = j; }
          else if (k === 1) { a = j; b = N - 1 - i; }
          else if (k === 2) { a = N - 1 - i; b = N - 1 - j; }
          else { a = N - 1 - j; b = i; }
          if (flip) b = N - 1 - b;
          const s = a * N + b, d = i * N + j;
          out[base + d] = x[s]; out[base + P + d] = x[P + s]; out[base + 2 * P + d] = x[2 * P + s];
        }
      }
    }
    return out;
  }

  // 4) TTA orient (port dari dq_final.tta): posterior orientasi dari kepala rotasi.
  function softmax(arr) {
    const m = Math.max(...arr), e = arr.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }
  const mod4 = (n) => ((n % 4) + 4) % 4;
  function orientTTA(logits, rot) {
    const prob = [], lp = [];
    for (let v = 0; v < 8; v++) {
      prob.push(softmax(Array.from(logits.subarray(v * CLASSES, (v + 1) * CLASSES))));
      lp.push(softmax(Array.from(rot.subarray(v * 4, v * 4 + 4))).map(Math.log));
    }
    const score = [0, 1, 2, 3].map((r) => {
      let s = 0;
      for (let j = 0; j < 4; j++) s += lp[j][mod4(r + j)] + lp[4 + j][mod4(j - r)];
      return s;
    });
    const post = softmax(score);
    const probs = new Array(CLASSES).fill(0);
    for (let r = 0; r < 4; r++) {
      const a = prob[mod4(-r)], b = prob[4 + r];
      for (let c = 0; c < CLASSES; c++) probs[c] += post[r] * 0.5 * (a[c] + b[c]);
    }
    return { probs, orientation: post };
  }

  // ------------------------------------------------------------------ analisis
  async function analyze(source, sw, sh) {
    if (state.busy) return;
    state.busy = true;
    $("#answer").hidden = true; $("#fine").hidden = true;
    $("#analyzing").hidden = false; $("#scan").hidden = false;
    $("#analyzing-sub").textContent = "Foto diputar dan dicerminkan; kepala rotasi model menimbang setiap tampilan.";
    show("result");
    const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 30)));
    try {
      await paint();
      const rgba = squareRGBA(source, sw, sh);
      if (!state.session) {
        $("#analyzing-sub").textContent = "Menunggu model selesai diunduh…";
        await loadModel();
        await paint();
      }
      const t0 = performance.now();
      const input = new ort.Tensor("float32", dihedralViews(toTensorCHW(rgba)), [8, 3, SIZE, SIZE]);
      const out = await state.session.run({ image: input });
      const result = orientTTA(out.logits.data, out.rot.data);
      const ms = performance.now() - t0;
      state.runs += 1;
      window.__rimba.last = { ...result, ms, run: state.runs };
      window.__rimba.runs = state.runs;
      render(result, ms);
    } catch (err) {
      console.error(err);
      window.__rimba.error = String(err);
      $("#analyzing-sub").textContent = "Terjadi kesalahan saat menganalisis foto. Coba foto lain atau muat ulang halaman.";
      $("#scan").hidden = true;
    } finally {
      state.busy = false;
    }
  }

  const ORIENT_LABEL = ["tegak", "diputar 90°", "terbalik 180°", "diputar 270°"];

  function render({ probs, orientation }, ms) {
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const [topP, topI] = order[0];
    const sp = SPECIES[topI];
    $("#top-name").innerHTML = sciHTML(sp);
    $("#top-meta").innerHTML = sp.local ? `<b>${esc(sp.local)}</b> · ${esc(sp.group)}` : esc(sp.group);
    $("#top-pct").textContent = pct(topP);
    $("#top-bar").style.width = "0";
    requestAnimationFrame(() => requestAnimationFrame(() => { $("#top-bar").style.width = `${Math.max(2, topP * 100)}%`; }));

    const advice = $("#advice");
    advice.classList.toggle("low", topP < 0.4);
    advice.textContent = topP >= 0.7
      ? "Skor tinggi. Tetap cocokkan dengan label koleksi bila tersedia."
      : topP >= 0.4
        ? "Skor sedang. Bandingkan dengan kandidat lain, atau foto lebih dekat pada daun, bunga, atau buah."
        : "Skor rendah. Foto ulang dari sudut lain, atau teruskan ke ahli botani untuk verifikasi.";

    $("#alts").innerHTML = order.slice(1, 3).map(([p, i]) => `
      <li><span class="name">${sciHTML(SPECIES[i])}<small>${esc(metaText(SPECIES[i]))}</small></span>
      <span class="p">${pct(p)}</span><span class="bar"><span style="width:${Math.max(1, p * 100)}%"></span></span></li>`).join("");

    const r = orientation.indexOf(Math.max(...orientation));
    const orientText = orientation[r] < 0.6
      ? "Orientasi foto kurang jelas, jadi kedelapan tampilan digabung dengan bobot yang mirip."
      : r === 0
        ? `Orientasi foto: tegak (keyakinan ${pct(orientation[0])}).`
        : `Foto terdeteksi ${ORIENT_LABEL[r]} (keyakinan ${pct(orientation[r])}); prediksi dibaca pada posisi tegak.`;
    $("#orient").textContent = `${orientText} Selesai dalam ${fmtNum(ms / 1000)} detik, 8 tampilan.`;

    $("#analyzing").hidden = true; $("#scan").hidden = true;
    $("#answer").hidden = false; $("#fine").hidden = false;
  }

  function setPhoto(url) {
    if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
    state.photoUrl = url;
    $("#photo").src = url;
  }

  // ------------------------------------------------------------------ kamera
  function stopCamera() {
    if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; }
    video.srcObject = null;
  }

  function cameraError(message) {
    $("#cam-error-msg").textContent = message;
    $("#cam-error").hidden = false;
    $("#btn-shutter").disabled = true;
  }

  async function startCamera() {
    stopCamera();
    $("#cam-error").hidden = true;
    $("#btn-shutter").disabled = true;
    screens.camera.classList.toggle("mirror", state.facing === "user");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      cameraError("Browser ini tidak memberi akses kamera langsung. Gunakan kamera bawaan atau unggah foto.");
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: state.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
      video.srcObject = state.stream;
      await video.play();
      $("#btn-shutter").disabled = false;
    } catch (err) {
      const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
      cameraError(denied
        ? "Izin kamera ditolak. Izinkan kamera di pengaturan browser, atau gunakan kamera bawaan."
        : "Kamera tidak ditemukan atau sedang dipakai aplikasi lain.");
    }
  }

  function capture() {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) { toast("Kamera belum siap. Tunggu sebentar lalu coba lagi."); return; }
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const g = c.getContext("2d");
    if (state.facing === "user") { g.translate(w, 0); g.scale(-1, 1); }
    g.drawImage(video, 0, 0, w, h);
    stopCamera();
    c.toBlob((blob) => { if (blob) setPhoto(URL.createObjectURL(blob)); }, "image/jpeg", 0.9);
    analyze(c, w, h);
  }

  // ------------------------------------------------------------------ unggah
  async function fromFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) { toast("Berkas ini bukan gambar."); return; }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = "async";
    img.src = url;
    try {
      await img.decode();
    } catch {
      URL.revokeObjectURL(url);
      toast("Gambar tidak bisa dibaca. Coba format JPG atau PNG.");
      return;
    }
    stopCamera();
    setPhoto(url);
    analyze(img, img.naturalWidth, img.naturalHeight);
  }

  function pickFile(capture) {
    const input = capture ? $("#file-capture") : $("#file");
    input.value = "";
    input.click();
  }

  // ------------------------------------------------------------------ rangkaian UI
  function renderSpeciesList() {
    $("#species-list").innerHTML = SPECIES.map((sp) => `<li><span>${sciHTML(sp)}</span><small>${esc(metaText(sp))}</small></li>`).join("");
  }

  $("#btn-start").addEventListener("click", () => { show("camera"); startCamera(); });
  $("#btn-upload-home").addEventListener("click", () => pickFile(false));
  $("#btn-cam-back").addEventListener("click", () => { stopCamera(); show("home"); });
  $("#btn-cam-switch").addEventListener("click", () => { state.facing = state.facing === "environment" ? "user" : "environment"; startCamera(); });
  $("#btn-cam-upload").addEventListener("click", () => pickFile(false));
  $("#btn-cam-native").addEventListener("click", () => pickFile(true));
  $("#btn-cam-retry").addEventListener("click", startCamera);
  $("#btn-shutter").addEventListener("click", capture);
  $("#btn-res-home").addEventListener("click", () => show("home"));
  $("#btn-again").addEventListener("click", () => { show("camera"); startCamera(); });
  $("#btn-upload-res").addEventListener("click", () => pickFile(false));
  $("#file").addEventListener("change", (e) => fromFile(e.target.files[0]));
  $("#file-capture").addEventListener("change", (e) => fromFile(e.target.files[0]));
  document.addEventListener("visibilitychange", () => { if (document.hidden && !screens.camera.hidden) stopCamera(); else if (!document.hidden && !screens.camera.hidden && !state.stream) startCamera(); });

  renderSpeciesList();
  loadModel().catch(() => {});
})();
