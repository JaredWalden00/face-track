(() => {
  // sections
  const uploadSection = document.getElementById("upload-section");
  const previewSection = document.getElementById("preview-section");
  const exportSection = document.getElementById("export-section");
  const resultSection = document.getElementById("result-section");
  const errorEl = document.getElementById("error");

  // upload
  const form = document.getElementById("form");
  const videoInput = document.getElementById("video");
  const overlayInput = document.getElementById("overlay");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadProgressBox = document.getElementById("upload-progress");
  const uploadBar = document.getElementById("upload-bar");
  const uploadStatus = document.getElementById("upload-status");

  // preview
  const preview = document.getElementById("preview");
  const previewWrap = document.querySelector(".preview-wrap");
  const playBtn = document.getElementById("play-btn");
  const frameSlider = document.getElementById("frame-slider");
  const frameLabel = document.getElementById("frame-label");
  const scaleEl = document.getElementById("scale");
  const oxEl = document.getElementById("offset_x_mm");
  const oyEl = document.getElementById("offset_y_mm");
  const ozEl = document.getElementById("offset_z_mm");
  const resetTrackingBtn = document.getElementById("reset-tracking-btn");
  const newBtn = document.getElementById("new-btn");
  const exportBtn = document.getElementById("export-btn");

  // export
  const exportBar = document.getElementById("export-bar");
  const exportStatus = document.getElementById("export-status");
  const cancelBtn = document.getElementById("cancel-btn");

  // result
  const downloadEl = document.getElementById("download");
  const backBtn = document.getElementById("back-btn");

  let session = null;          // { id, frames, fps, width, height }
  let isPlaying = false;
  let currentFrame = 0;
  let pendingFrameRequest = false;
  let lastRenderedAt = 0;
  let currentJobId = null;
  let pollHandle = null;

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.hidden = false;
  }
  function clearError() {
    errorEl.hidden = true;
    errorEl.textContent = "";
  }

  function show(section) {
    [uploadSection, previewSection, exportSection, resultSection].forEach((s) => {
      s.hidden = s !== section;
    });
  }

  function num(input, fallback) {
    const v = parseFloat(input.value);
    return Number.isFinite(v) ? v : fallback;
  }

  function currentParams() {
    return {
      scale: num(scaleEl, 1.0),
      offset_x_mm: num(oxEl, 0.0),
      offset_y_mm: num(oyEl, 0.0),
      offset_z_mm: num(ozEl, 0.0),
    };
  }

  function frameUrl(idx, reset) {
    const p = currentParams();
    const q = new URLSearchParams({
      index: String(idx),
      scale: String(p.scale),
      offset_x_mm: String(p.offset_x_mm),
      offset_y_mm: String(p.offset_y_mm),
      offset_z_mm: String(p.offset_z_mm),
      reset: reset ? "1" : "0",
      _: String(Date.now()),
    });
    return `/api/sessions/${session.id}/frame?${q.toString()}`;
  }

  function updateFrameLabel() {
    frameLabel.textContent = `${currentFrame} / ${Math.max(0, session.frames - 1)}`;
  }

  // --- preview frame loading ---

  function requestFrame(idx, reset) {
    if (!session || pendingFrameRequest) return;
    pendingFrameRequest = true;
    const url = frameUrl(idx, reset);
    const img = new Image();
    img.onload = () => {
      preview.src = img.src;
      pendingFrameRequest = false;
      lastRenderedAt = performance.now();
      if (isPlaying) advancePlayback();
    };
    img.onerror = () => {
      pendingFrameRequest = false;
      if (isPlaying) {
        // Stop playback on a frame error so we don't spin.
        isPlaying = false;
        playBtn.textContent = "Play";
        showError("Lost the connection to the server.");
      }
    };
    img.src = url;
  }

  function advancePlayback() {
    if (!isPlaying) return;
    if (currentFrame >= session.frames - 1) {
      stopPlayback();
      return;
    }
    currentFrame += 1;
    frameSlider.value = String(currentFrame);
    updateFrameLabel();
    // Pace by source FPS, but don't sleep if frame already took longer.
    const targetMs = 1000 / Math.max(1, session.fps);
    const elapsed = performance.now() - lastRenderedAt;
    const wait = Math.max(0, targetMs - elapsed);
    setTimeout(() => requestFrame(currentFrame, false), wait);
  }

  function startPlayback() {
    if (!session) return;
    isPlaying = true;
    playBtn.textContent = "Pause";
    if (currentFrame >= session.frames - 1) currentFrame = 0;
    requestFrame(currentFrame, false);
  }

  function stopPlayback() {
    isPlaying = false;
    playBtn.textContent = "Play";
  }

  // --- handlers ---

  playBtn.addEventListener("click", () => {
    if (isPlaying) stopPlayback();
    else startPlayback();
  });

  frameSlider.addEventListener("input", () => {
    const idx = parseInt(frameSlider.value, 10) || 0;
    currentFrame = idx;
    updateFrameLabel();
    if (isPlaying) stopPlayback();
    requestFrame(idx, true);  // scrub: reset tracker so smoothing starts fresh
  });

  let settingsTimer = null;
  function settingsChanged() {
    if (settingsTimer) clearTimeout(settingsTimer);
    settingsTimer = setTimeout(() => {
      if (!isPlaying) requestFrame(currentFrame, false);
    }, 120);
  }
  [scaleEl, oxEl, oyEl, ozEl].forEach((el) => {
    el.addEventListener("input", settingsChanged);
    el.addEventListener("change", settingsChanged);
  });

  resetTrackingBtn.addEventListener("click", async () => {
    if (!session) return;
    try {
      await fetch(`/api/sessions/${session.id}/reset`, { method: "POST" });
      requestFrame(currentFrame, true);
    } catch (e) {
      showError("Reset failed: " + e.message);
    }
  });

  newBtn.addEventListener("click", async () => {
    if (session) {
      try { await fetch(`/api/sessions/${session.id}`, { method: "DELETE" }); } catch (_) {}
    }
    session = null;
    currentFrame = 0;
    isPlaying = false;
    show(uploadSection);
    uploadProgressBox.hidden = true;
    uploadBar.value = 0;
    clearError();
  });

  // --- upload ---

  function uploadWithProgress(formData) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/sessions");
      xhr.upload.addEventListener("progress", (e) => {
        if (!e.lengthComputable) return;
        const pct = (e.loaded / e.total) * 100;
        uploadBar.value = pct;
        uploadStatus.textContent = `Uploading ${Math.round(pct)}%…`;
      });
      xhr.addEventListener("load", () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try { resolve(JSON.parse(xhr.responseText)); }
          catch (e) { reject(new Error("Bad server response")); }
        } else {
          reject(new Error(`Server returned ${xhr.status}: ${xhr.responseText}`));
        }
      });
      xhr.addEventListener("error", () => reject(new Error("Network error")));
      xhr.addEventListener("abort", () => reject(new Error("Upload aborted")));
      xhr.send(formData);
    });
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    if (!videoInput.files[0] || !overlayInput.files[0]) {
      showError("Pick a video and an overlay PNG.");
      return;
    }

    const fd = new FormData();
    fd.append("video", videoInput.files[0]);
    fd.append("overlay", overlayInput.files[0]);

    uploadBtn.disabled = true;
    uploadProgressBox.hidden = false;
    uploadBar.value = 0;
    uploadStatus.textContent = "Uploading 0%…";

    let info;
    try {
      info = await uploadWithProgress(fd);
    } catch (err) {
      showError("Upload failed: " + err.message);
      uploadBtn.disabled = false;
      return;
    }

    uploadStatus.textContent = "Decoding…";
    session = {
      id: info.session_id,
      frames: info.frames || 1,
      fps: info.fps || 30.0,
      width: info.width,
      height: info.height,
    };
    currentFrame = 0;
    frameSlider.min = "0";
    frameSlider.max = String(Math.max(0, session.frames - 1));
    frameSlider.value = "0";
    updateFrameLabel();
    if (session.width > 0 && session.height > 0) {
      previewWrap.style.aspectRatio = `${session.width} / ${session.height}`;
    }

    show(previewSection);
    uploadBtn.disabled = false;
    uploadProgressBox.hidden = true;
    requestFrame(0, true);
  });

  // --- export ---

  exportBtn.addEventListener("click", async () => {
    if (!session) return;
    if (isPlaying) stopPlayback();
    clearError();

    let res;
    try {
      res = await fetch(`/api/sessions/${session.id}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentParams()),
      });
    } catch (err) {
      showError("Export request failed: " + err.message);
      return;
    }
    if (!res.ok) {
      showError(`Export rejected (${res.status})`);
      return;
    }
    const { job_id } = await res.json();
    currentJobId = job_id;
    exportBar.value = 0;
    exportStatus.textContent = "Queued…";
    show(exportSection);
    pollJob(job_id);
  });

  async function pollJob(jobId) {
    let res;
    try {
      res = await fetch(`/api/jobs/${jobId}`);
    } catch (e) {
      pollHandle = setTimeout(() => pollJob(jobId), 2000);
      return;
    }
    if (!res.ok) {
      showError(`Server returned ${res.status}`);
      show(previewSection);
      return;
    }
    const data = await res.json();
    exportBar.value = data.progress || 0;
    exportStatus.textContent = data.message || data.status;

    if (data.status === "done") {
      downloadEl.href = `/api/jobs/${jobId}/result`;
      show(resultSection);
      return;
    }
    if (data.status === "error" || data.status === "cancelled") {
      showError(data.error || `Export ${data.status}`);
      show(previewSection);
      return;
    }
    pollHandle = setTimeout(() => pollJob(jobId), 1000);
  }

  cancelBtn.addEventListener("click", async () => {
    if (!currentJobId) return;
    cancelBtn.disabled = true;
    try {
      await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
      exportStatus.textContent = "Cancelling…";
    } finally {
      cancelBtn.disabled = false;
    }
  });

  backBtn.addEventListener("click", () => {
    if (pollHandle) { clearTimeout(pollHandle); pollHandle = null; }
    currentJobId = null;
    show(previewSection);
  });
})();
