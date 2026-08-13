const $ = (sel) => document.querySelector(sel);
const modeButtons = [...document.querySelectorAll("#modes button")];
let mode = "t2v";
let pollTimer = null;

function setMode(next) {
  mode = next;
  modeButtons.forEach((b) => b.classList.toggle("active", b.dataset.mode === next));
  $("#last-drop").classList.toggle("hidden", next !== "fl2v");
  $("#ref-drop").classList.toggle("hidden", next !== "ref2v");
  const needImage = next === "i2v" || next === "fl2v" || next === "ref2v";
  document.querySelector('[data-for="image"]').style.opacity = needImage ? "1" : "0.72";
}

modeButtons.forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode)));

function bindPreview(inputId) {
  const input = document.getElementById(inputId);
  if (!input) return;
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    const img = document.getElementById(`${inputId}-preview`);
    const wrap = input.closest(".drop");
    if (img && file && file.type.startsWith("image/")) {
      img.src = URL.createObjectURL(file);
      wrap.classList.add("has-file");
    }
    const name = document.getElementById(`${inputId}-name`);
    if (name && file) name.textContent = file.name;
  });
}
["image", "last_image", "reference"].forEach(bindPreview);

async function loadSystem() {
  try {
    const sys = await (await fetch("/api/system")).json();
    const engine = sys.h3_loaded ? "MiniMax H3" : (sys.recommended_engine === "minimax_h3" ? "MiniMax H3" : "CPU スタジオ");
    const gpu = sys.cuda_available ? `${sys.cuda_name} ${sys.vram_gb}GB` : "GPU 未検出";
    const dl = sys.h3_status?.message ? ` · ${sys.h3_status.message}` : "";
    $("#sys-pill").textContent = `${engine} · ${gpu} · RAM ${sys.ram_gb}GB${dl}`;
    $("#engine-note").textContent = (sys.notes || []).join(" ");
    if (sys.h3_loaded) $("#load-h3").textContent = "H3 本体はロード済み";
  } catch {
    $("#sys-pill").textContent = "システム情報を取得できません";
  }
}

async function pollH3() {
  const st = await (await fetch("/api/h3/status")).json();
  $("#progress").classList.remove("hidden");
  const gb = (st.bytes || 0) / (1024 ** 3);
  if (st.download === "running") {
    $("#bar").style.width = `${Math.min(99, Math.round((gb / 134) * 100))}%`;
    $("#progress-msg").textContent = st.message || `ダウンロード ${gb.toFixed(1)} GB`;
    setTimeout(pollH3, 2000);
    return;
  }
  if (st.download === "failed" || st.load === "failed") {
    $("#progress-msg").textContent = st.error || st.message || "失敗しました";
    $("#load-h3").disabled = false;
    return;
  }
  if (st.loaded) {
    $("#bar").style.width = "100%";
    $("#progress-msg").textContent = "MiniMax H3 本体をロードしました";
    $("#load-h3").disabled = false;
    $("#load-h3").textContent = "H3 本体はロード済み";
    await loadSystem();
    return;
  }
  if (st.complete && !st.loaded) {
    $("#progress-msg").textContent = "重みは揃いました。GPU 上でロードしています…";
    const load = await fetch("/api/h3/load", { method: "POST" });
    const body = await load.json();
    if (!load.ok) {
      $("#progress-msg").textContent = body.detail || JSON.stringify(body);
      $("#load-h3").disabled = false;
      return;
    }
    await pollH3();
    return;
  }
  if (st.download === "succeeded") {
    setTimeout(pollH3, 1500);
  }
}

$("#load-h3").addEventListener("click", async () => {
  $("#load-h3").disabled = true;
  $("#progress").classList.remove("hidden");
  $("#progress-msg").textContent = "H3 本体のダウンロード / ロードを開始します…";
  await fetch("/api/h3/download", { method: "POST" });
  await pollH3();
});

async function loadGallery() {
  const data = await (await fetch("/api/gallery")).json();
  const el = $("#gallery");
  el.innerHTML = data.items.slice(0, 24).map((item) => `
    <a href="${item.url}" target="_blank" rel="noopener">
      <strong>${item.kind === "video" ? "動画" : "画像"}</strong><br />${item.filename}
    </a>
  `).join("") || "<p class='placeholder'>まだ作品がありません</p>";
}

function showResult(result) {
  $("#placeholder").classList.add("hidden");
  const img = $("#result-image");
  const vid = $("#result-video");
  img.classList.add("hidden");
  vid.classList.add("hidden");
  if (result.kind === "video") {
    vid.src = result.url;
    vid.classList.remove("hidden");
  } else {
    img.src = result.preview_url || result.url;
    img.classList.remove("hidden");
  }
  const bits = [
    result.engine === "minimax_h3" ? "MiniMax H3" : "CPU スタジオ",
    result.width && result.height ? `${result.width}×${result.height}` : "",
    result.duration ? `${result.duration.toFixed(1)}秒` : "",
    result.seed != null ? `seed ${result.seed}` : "",
  ].filter(Boolean);
  $("#result-meta").textContent = bits.join(" · ");
  if (result.note) $("#engine-note").textContent = result.note;
}

async function poll(jobId) {
  const job = await (await fetch(`/api/jobs/${jobId}`)).json();
  $("#progress").classList.remove("hidden");
  $("#bar").style.width = `${Math.round((job.progress || 0) * 100)}%`;
  $("#progress-msg").textContent = job.message || job.status;
  if (job.status === "succeeded") {
    showResult(job.result);
    $("#go").disabled = false;
    await loadGallery();
    return;
  }
  if (job.status === "failed") {
    $("#progress-msg").textContent = job.error?.split("\n")[0] || "失敗しました";
    $("#go").disabled = false;
    return;
  }
  pollTimer = setTimeout(() => poll(jobId), 900);
}

$("#go").addEventListener("click", async () => {
  const prompt = $("#prompt").value.trim();
  if (!prompt) {
    $("#prompt").focus();
    return;
  }
  const fd = new FormData();
  fd.set("prompt", prompt);
  fd.set("mode", mode);
  fd.set("aspect_ratio", $("#aspect").value);
  fd.set("duration", $("#duration").value || "5");
  if ($("#seed").value) fd.set("seed", $("#seed").value);
  if ($("#steps").value) fd.set("steps", $("#steps").value);
  const image = $("#image").files?.[0];
  const last = $("#last_image").files?.[0];
  const ref = $("#reference").files?.[0];
  if (image) fd.set("image", image);
  if (last) fd.set("last_image", last);
  if (ref) fd.set("reference", ref);

  $("#go").disabled = true;
  $("#progress").classList.remove("hidden");
  $("#progress-msg").textContent = "ジョブを投入しました…";
  $("#bar").style.width = "4%";
  try {
    const job = await (await fetch("/api/generate", { method: "POST", body: fd })).json();
    if (job.detail) throw new Error(typeof job.detail === "string" ? job.detail : JSON.stringify(job.detail));
    await poll(job.id);
  } catch (err) {
    $("#progress-msg").textContent = String(err.message || err);
    $("#go").disabled = false;
  }
});

loadSystem();
loadGallery();
setMode("t2v");
