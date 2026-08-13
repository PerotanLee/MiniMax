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
    const engine = sys.recommended_engine === "minimax_h3" ? "MiniMax H3" : "CPU スタジオ";
    const gpu = sys.cuda_available ? `${sys.cuda_name} ${sys.vram_gb}GB` : "GPU なし";
    $("#sys-pill").textContent = `${engine} · ${gpu} · RAM ${sys.ram_gb}GB · CPU ${sys.cpu_count}コア`;
    $("#engine-note").textContent = (sys.notes || []).join(" ");
  } catch {
    $("#sys-pill").textContent = "システム情報を取得できません";
  }
}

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
