// RIMBA web: kamera/unggah/foto contoh -> prapemrosesan seperti saat pelatihan -> ONNX di browser -> TTA flip.
(() => {
  "use strict";

  // Ensemble 6 model L1000 (fold 0-5, checkpoint akhir), masing-masing membaca foto asli + cermin.
  const MODEL_URLS = [0, 1, 2, 3, 4, 5].map((f) => `model/rimba-l1000-f${f}.onnx`);
  const CACHE = 352;     // foto diperkecil utuh ke 352 x 352 (bikubik), seperti cache pelatihan
  const SIZE = 320;      // lalu 320 x 320 (bilinear antialias), resolusi evaluasi
  const CLASSES = 30;
  const SPECIES = window.RIMBA_SPECIES;
  // Foto contoh: foto acak dari data uji resmi (tidak pernah dilihat model saat pelatihan).
  const SAMPLES = window.RIMBA_SAMPLES || [];

  const $ = (s) => document.querySelector(s);
  const screens = { home: $("#home"), start: $("#start") };
  const frame = $("#photo-frame");
  const video = $("#video");
  const photo = $("#photo");
  const cameraButton = $("#choose-camera");
  const uploadButton = $("#choose-upload");
  const sampleButton = $("#choose-sample");
  const resultPanel = $("#result");
  const state = {
    session: null, loading: null, stream: null, cameraRequest: 0, cameraMode: "idle",
    facing: "environment", photoUrl: null, busy: false, runs: 0, revision: 0,
  };
  window.__rimba = { ready: false, last: null, runs: 0, error: null };

  // ------------------------------------------------------------------ util
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (p) => `${Math.round(p * 100)}%`;

  function sciHTML(sp) {
    if (sp.group.startsWith("Tingkat suku")) return esc(sp.name);
    const t = sp.name.split(" ");
    let out = `<i>${esc(t[0])}</i>`, k = 1;
    if (t[1] && /^[a-z][a-z-]+$/.test(t[1])) { out += ` <i>${esc(t[1])}</i>`; k = 2; }
    if (k < t.length) out += " " + esc(t.slice(k).join(" "));
    return out;
  }
  const metaText = (sp) => (sp.local ? `${sp.local} · ${sp.group}` : sp.group);
  const sampleName = (sample) => sample.id.replace(/\.[a-z]+$/i, "");

  function show(name) {
    for (const [key, el] of Object.entries(screens)) el.hidden = key !== name;
    document.body.dataset.screen = name;
    window.scrollTo(0, 0);
    screens[name].querySelector("[data-screen-heading]")?.focus({ preventScroll: true });
  }

  let toastTimer = 0;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg; el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
  }

  // ------------------------------------------------------------------ model
  function loadModel() {
    if (state.loading) return state.loading;
    state.loading = (async () => {
      ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;
      const sessions = [];
      for (const [i, url] of MODEL_URLS.entries()) {
        state.loadedModels = i;
        const response = await fetch(url);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        sessions.push(await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
      }
      state.loadedModels = MODEL_URLS.length;
      state.session = sessions;
      window.__rimba.error = null;
      window.__rimba.ready = true;
      return sessions;
    })().catch((err) => {
      state.loading = null;
      window.__rimba.error = String(err);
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

  // 3) TTA flip: tampilan asli + cermin horizontal (2 tampilan per model).
  function flipViews(x) {
    const N = SIZE, P = N * N, out = new Float32Array(2 * 3 * P);
    out.set(x, 0);
    for (let c = 0; c < 3; c++)
      for (let i = 0; i < N; i++)
        for (let j = 0; j < N; j++) out[3 * P + c * P + i * N + j] = x[c * P + i * N + (N - 1 - j)];
    return out;
  }

  function softmax(arr) {
    const m = Math.max(...arr), e = arr.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  // ------------------------------------------------------------------ analisis
  async function analyze(source, width, height, revision) {
    const analyzing = $("#analyzing");
    const title = $("#analyzing-title");
    const detail = $("#analyzing-sub");

    $("#answer").hidden = true;
    $("#scan").hidden = false;
    analyzing.hidden = false;
    analyzing.classList.remove("is-error");
    title.textContent = state.session ? "Menganalisis foto…" : "Menyiapkan model…";
    detail.hidden = true;

    try {
      const progress = setInterval(() => {
        if (!state.session) title.textContent = `Menyiapkan model (${state.loadedModels || 0}/${MODEL_URLS.length})…`;
      }, 250);
      let sessions;
      try { sessions = await loadModel(); } finally { clearInterval(progress); }
      if (revision !== state.revision) return;
      title.textContent = "Menganalisis foto…";
      await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 30)));
      if (revision !== state.revision) return;

      const rgba = squareRGBA(source, width, height);
      const startedAt = performance.now();
      const input = new ort.Tensor("float32", flipViews(toTensorCHW(rgba)), [2, 3, SIZE, SIZE]);
      const probs = new Array(CLASSES).fill(0);
      for (const session of sessions) {
        const out = await session.run({ image: input });
        if (revision !== state.revision) return;
        for (let v = 0; v < 2; v++) {
          const p = softmax(Array.from(out.logits.data.subarray(v * CLASSES, (v + 1) * CLASSES)));
          for (let c = 0; c < CLASSES; c++) probs[c] += p[c] / (2 * sessions.length);
        }
      }
      const result = { probs, top: probs.indexOf(Math.max(...probs)) };
      state.runs += 1;
      window.__rimba.last = { ...result, ms: performance.now() - startedAt, run: state.runs };
      window.__rimba.runs = state.runs;
      render(result.probs);
      analyzing.hidden = true;
    } catch (err) {
      console.error(err);
      window.__rimba.error = String(err);
      if (revision !== state.revision) return;
      analyzing.classList.add("is-error");
      title.textContent = "Foto belum dapat dianalisis";
      detail.textContent = "Coba pilih foto lain.";
      detail.hidden = false;
    } finally {
      if (revision === state.revision) $("#scan").hidden = true;
    }
  }

  function render(probs) {
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const [topP, topI] = order[0];
    const species = SPECIES[topI];
    $("#top-name").innerHTML = sciHTML(species);
    $("#top-meta").textContent = metaText(species);
    $("#top-pct").textContent = pct(topP);
    $("#top-bar").style.width = topP * 100 + "%";

    $("#alts").innerHTML = order.slice(1, 3).map(([p, i]) => {
      const candidate = SPECIES[i];
      return `<li>
        <span class="name">${sciHTML(candidate)}<small>${esc(metaText(candidate))}</small></span>
        <span class="p">${pct(p)}</span>
        <span class="bar" aria-hidden="true"><span style="width:${p * 100}%"></span></span>
      </li>`;
    }).join("");
    $("#answer").hidden = false;
  }

  // ------------------------------------------------------------------ bingkai kamera dan foto
  function updateFrame() {
    const live = state.cameraMode === "live";
    const opening = state.cameraMode === "opening";
    const hasPhoto = Boolean(state.photoUrl);

    video.hidden = !live;
    photo.hidden = live || !hasPhoto;
    $("#photo-placeholder").hidden = live || hasPhoto;
    frame.classList.toggle("is-live", live);
    $("#camera-tools").hidden = state.cameraMode === "idle";
    $("#btn-cam-switch").disabled = !live;
    $("#camera-label").textContent = live ? "Ambil foto" : opening ? "Membuka kamera…" : "Buka kamera";
    cameraButton.disabled = state.busy || opening;
    uploadButton.disabled = state.busy;
    sampleButton.disabled = state.busy || !SAMPLES.length;
    resultPanel.hidden = state.cameraMode !== "idle" || !hasPhoto;
  }

  function setPhoto(url) {
    if (state.photoUrl) URL.revokeObjectURL(state.photoUrl);
    state.photoUrl = url;
    if (url) photo.src = url;
    else photo.removeAttribute("src");
    updateFrame();
  }

  function stopCamera() {
    state.cameraRequest += 1;
    state.stream?.getTracks().forEach((track) => track.stop());
    state.stream = null;
    state.cameraMode = "idle";
    video.srcObject = null;
    updateFrame();
  }

  function cameraError(message) {
    stopCamera();
    $("#cam-error-msg").textContent = message;
    $("#cam-error").hidden = false;
  }

  async function startCamera() {
    if (state.busy || screens.start.hidden) return;
    stopCamera();
    $("#cam-error").hidden = true;
    if (!navigator.mediaDevices?.getUserMedia) {
      cameraError("Browser ini belum dapat mengakses kamera langsung.");
      return;
    }

    const request = state.cameraRequest;
    state.cameraMode = "opening";
    updateFrame();
    video.classList.toggle("mirror", state.facing === "user");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: state.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
      if (request !== state.cameraRequest) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.stream = stream;
      video.srcObject = stream;
      video.hidden = false;
      await video.play();
      if (request !== state.cameraRequest) return;
      state.cameraMode = "live";
      updateFrame();
    } catch (err) {
      if (request !== state.cameraRequest) return;
      const denied = err?.name === "NotAllowedError" || err?.name === "SecurityError";
      cameraError(denied ? "Izin kamera belum diberikan." : "Kamera tidak dapat dibuka.");
    }
  }

  async function processPhoto(prepare) {
    if (state.busy || screens.start.hidden) return;
    const revision = state.revision;
    state.busy = true;
    $("#cam-error").hidden = true;
    stopCamera();

    try {
      const { source, width, height, url, alt } = await prepare();
      if (revision !== state.revision) {
        URL.revokeObjectURL(url);
        return;
      }
      photo.alt = alt || "Foto tanaman yang dipilih";
      setPhoto(url);
      await analyze(source, width, height, revision);
    } catch {
      if (revision === state.revision) toast("Gambar tidak bisa dibaca. Coba ambil atau pilih foto lain.");
    } finally {
      state.busy = false;
      updateFrame();
    }
  }

  function capture() {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) {
      toast("Tunggu kamera siap, lalu ambil foto.");
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (state.facing === "user") {
      context.translate(width, 0);
      context.scale(-1, 1);
    }
    context.drawImage(video, 0, 0, width, height);
    return processPhoto(async () => {
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
      if (!blob) throw new Error("Kamera tidak menghasilkan gambar.");
      return { source: canvas, width, height, url: URL.createObjectURL(blob) };
    });
  }

  function fromFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) {
      toast("Pilih file gambar.");
      return;
    }
    return processPhoto(async () => {
      const url = URL.createObjectURL(file);
      const image = new Image();
      image.src = url;
      try {
        await image.decode();
      } catch (err) {
        URL.revokeObjectURL(url);
        throw err;
      }
      return { source: image, width: image.naturalWidth, height: image.naturalHeight, url };
    });
  }

  function fromSample(sample) {
    return processPhoto(async () => {
      const response = await fetch(`samples/${sample.key}.jpg`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const url = URL.createObjectURL(await response.blob());
      const image = new Image();
      image.src = url;
      try {
        await image.decode();
      } catch (err) {
        URL.revokeObjectURL(url);
        throw err;
      }
      return { source: image, width: image.naturalWidth, height: image.naturalHeight, url,
               alt: `Foto contoh dari data uji, ${sampleName(sample)}` };
    });
  }

  function pickFile(capture = false) {
    const input = capture ? $("#file-capture") : $("#file");
    input.value = "";
    input.click();
  }

  // ------------------------------------------------------------------ navigasi
  $("#btn-start").addEventListener("click", () => show("start"));
  $("#brand").addEventListener("click", () => {
    if (screens.start.hidden) return;
    state.revision += 1;
    stopCamera();
    setPhoto(null);
    $("#scan").hidden = true;
    $("#cam-error").hidden = true;
    $("#toast").hidden = true;
    show("home");
  });
  cameraButton.addEventListener("click", () => {
    if (state.cameraMode === "live") capture();
    else startCamera();
  });
  uploadButton.addEventListener("click", () => pickFile());
  $("#btn-cam-switch").addEventListener("click", () => {
    state.facing = state.facing === "environment" ? "user" : "environment";
    startCamera();
  });
  $("#btn-cam-close").addEventListener("click", () => {
    stopCamera();
    cameraButton.focus();
  });
  $("#btn-cam-native").addEventListener("click", () => pickFile(true));
  $("#file").addEventListener("change", (e) => fromFile(e.target.files[0]));
  $("#file-capture").addEventListener("change", (e) => fromFile(e.target.files[0]));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && state.cameraMode !== "idle") stopCamera();
  });

  const modal = $("#species-modal");
  $("#open-species").addEventListener("click", () => modal.showModal());
  $("#close-species").addEventListener("click", () => modal.close());
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.close(); });
  // 5 contoh foto per kelas dari data latih (species/NN-K.jpg, dibuat oleh tools/make_species_photos.py).
  const PHOTOS_PER_SPECIES = 5;
  $("#species-list").innerHTML = SPECIES.map((species, i) => {
    const photos = Array.from({ length: PHOTOS_PER_SPECIES }, (_, k) => (
      `<img src="species/${String(i).padStart(2, "0")}-${k + 1}.jpg" alt="" width="192" height="192" loading="lazy" decoding="async">`
    )).join("");
    return `<li><span>${sciHTML(species)}</span><small>${esc(metaText(species))}</small>
      <div class="sp-photos" aria-hidden="true">${photos}</div></li>`;
  }).join("");

  // ------------------------------------------------------------------ foto contoh
  const sampleModal = $("#sample-modal");
  const sampleGrid = $("#sample-grid");
  sampleButton.addEventListener("click", () => {
    if (!sampleGrid.childElementCount) {
      sampleGrid.innerHTML = SAMPLES.map((sample, n) => (
        `<li><button class="sample" type="button" data-n="${n}" aria-label="Foto contoh ${esc(sampleName(sample))}">
          <img src="samples/t/${sample.key}.jpg" alt="" width="200" height="200" loading="lazy" decoding="async">
          <span>${esc(sampleName(sample))}</span>
        </button></li>`
      )).join("");
    }
    sampleModal.showModal();
    // Kepala galeri menempel di atas; beri ruang agar foto yang di-scroll/difokus tidak tertutup.
    sampleModal.style.scrollPaddingTop = `${sampleModal.querySelector(".modal-head").offsetHeight + 12}px`;
  });
  $("#close-samples").addEventListener("click", () => sampleModal.close());
  sampleModal.addEventListener("click", (e) => { if (e.target === sampleModal) sampleModal.close(); });
  sampleGrid.addEventListener("click", (e) => {
    const button = e.target.closest(".sample");
    if (!button) return;
    sampleModal.close();
    fromSample(SAMPLES[Number(button.dataset.n)]);
  });

  loadModel().catch(() => {});
})();
