const state = {
  scannerStream: null,
  enrollStream: null,
  autoScanTimer: null,
  isScanning: false,
  enrollSamples: [],
  isAdmin: false,
  adminUsername: null,
  pendingTab: null,
};

const TAB_META = {
  scanner: ["Live Attendance Scanner", "Kiosk mode: real-time facial recognition, quality gating, and automatic check-in"],
  enroll: ["Student Enrollment (Admin)", "Register faces from webcam or photos and manage enrolled profiles"],
  records: ["Attendance Logs (Admin)", "Filter daily attendance records, check-ins, and export CSV reports"],
  analytics: ["Analytics & ML Insights (Admin)", "Attendance trends, threshold tuning, and classifier benchmarking"],
};

function showToast(message, isError = false) {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${isError ? "error" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, { credentials: "same-origin", ...options });
  if (res.status === 401) {
    setAdminState(false, null);
    switchTab("scanner");
    openLoginModal();
    throw new Error("Admin login required.");
  }
  return res;
}

function setAdminState(isAdmin, username) {
  state.isAdmin = isAdmin;
  state.adminUsername = username;

  document.querySelectorAll(".lock-icon").forEach((el) => {
    el.classList.toggle("hidden", isAdmin);
  });
  document.getElementById("btn-open-login").classList.toggle("hidden", isAdmin);
  document.getElementById("admin-logged-in").classList.toggle("hidden", !isAdmin);
  document.getElementById("admin-kpis").classList.toggle("hidden", !isAdmin);
  if (username) {
    document.getElementById("admin-username-label").textContent = username;
  }
}

function openLoginModal(targetTab = null) {
  state.pendingTab = targetTab;
  document.getElementById("login-modal").classList.remove("hidden");
  document.getElementById("login-password").focus();
}

function closeLoginModal() {
  document.getElementById("login-modal").classList.add("hidden");
  document.getElementById("login-password").value = "";
}

function switchTab(tab) {
  const btn = document.querySelector(`.nav-btn[data-tab="${tab}"]`);
  if (!btn) return;
  if (btn.classList.contains("admin-only") && !state.isAdmin) {
    openLoginModal(tab);
    return;
  }

  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById(`tab-${tab}`).classList.add("active");
  const [title, sub] = TAB_META[tab];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;

  if (tab === "enroll") loadStudents();
  if (tab === "records") loadAttendance();
  if (tab === "analytics") {
    loadAnalytics();
    loadSettings();
  }
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Auth Modal & Session
document.getElementById("btn-open-login").addEventListener("click", () => openLoginModal());
document.getElementById("btn-close-login").addEventListener("click", closeLoginModal);

document.getElementById("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value;

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Invalid credentials");

    setAdminState(true, data.username);
    closeLoginModal();
    showToast(`Signed in as ${data.username}`);
    await loadTopKPIs();

    if (state.pendingTab) {
      const target = state.pendingTab;
      state.pendingTab = null;
      switchTab(target);
    }
  } catch (err) {
    showToast(err.message, true);
  }
});

document.getElementById("btn-logout").addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
  if (state.enrollStream) {
    state.enrollStream.getTracks().forEach((t) => t.stop());
    state.enrollStream = null;
  }
  setAdminState(false, null);
  switchTab("scanner");
  showToast("Signed out of Admin Dashboard.");
});

async function checkAdminSession() {
  const res = await fetch("/api/auth/me", { credentials: "same-origin" });
  const data = await res.json();
  setAdminState(Boolean(data.authenticated), data.username || null);
  if (data.authenticated) {
    loadTopKPIs();
  }
}

// Scanner Webcam (Public Kiosk)
const video = document.getElementById("scanner-video");
const overlay = document.getElementById("scanner-overlay");
const placeholder = document.getElementById("camera-placeholder");

document.getElementById("btn-start-cam").addEventListener("click", async () => {
  try {
    state.scannerStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    video.srcObject = state.scannerStream;
    video.classList.remove("hidden");
    placeholder.classList.add("hidden");
    document.getElementById("btn-start-cam").disabled = true;
    document.getElementById("btn-stop-cam").disabled = false;
    document.getElementById("btn-scan-now").disabled = false;
    clearOverlay();
  } catch (err) {
    showToast(`Camera access failed: ${err.message}.`, true);
  }
});

document.getElementById("btn-stop-cam").addEventListener("click", () => {
  stopScannerCam();
});

function stopScannerCam() {
  if (state.scannerStream) {
    state.scannerStream.getTracks().forEach((t) => t.stop());
    state.scannerStream = null;
  }
  if (state.autoScanTimer) {
    clearInterval(state.autoScanTimer);
    state.autoScanTimer = null;
  }
  document.getElementById("chk-auto-scan").checked = false;
  video.srcObject = null;
  document.getElementById("btn-start-cam").disabled = false;
  document.getElementById("btn-stop-cam").disabled = true;
  document.getElementById("btn-scan-now").disabled = true;
  placeholder.classList.remove("hidden");
  clearOverlay();
}

document.getElementById("chk-auto-scan").addEventListener("change", (e) => {
  if (e.target.checked) {
    if (!state.scannerStream) {
      e.target.checked = false;
      showToast("Start the webcam before enabling auto-scan.", true);
      return;
    }
    state.autoScanTimer = setInterval(() => {
      if (!state.isScanning && state.scannerStream) captureAndRecognize();
    }, 2000);
  } else if (state.autoScanTimer) {
    clearInterval(state.autoScanTimer);
    state.autoScanTimer = null;
  }
});

document.getElementById("btn-scan-now").addEventListener("click", captureAndRecognize);

function grabVideoFrameBlob() {
  return new Promise((resolve) => {
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = video.videoWidth;
    tempCanvas.height = video.videoHeight;
    tempCanvas.getContext("2d").drawImage(video, 0, 0);
    tempCanvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.9);
  });
}

async function captureAndRecognize() {
  if (!state.scannerStream || state.isScanning || video.videoWidth === 0) return;
  state.isScanning = true;
  const badge = document.getElementById("scan-status-badge");
  badge.textContent = "Checking Liveness...";
  badge.className = "badge badge-amber";

  try {
    const f1 = await grabVideoFrameBlob();
    await new Promise((r) => setTimeout(r, 250));
    const f2 = state.scannerStream ? await grabVideoFrameBlob() : null;
    await new Promise((r) => setTimeout(r, 250));
    const f3 = state.scannerStream ? await grabVideoFrameBlob() : null;

    if (f1) {
      const extras = [f2, f3].filter(Boolean);
      await sendRecognitionFrame(f1, "webcam", extras);
    }
  } finally {
    state.isScanning = false;
  }
}

async function sendRecognitionFrame(blobOrFile, source, extraFrames = []) {
  state.isScanning = true;
  const badge = document.getElementById("scan-status-badge");
  badge.textContent = "Scanning...";
  badge.className = "badge badge-amber";

  try {
    const formData = new FormData();
    formData.append("file", blobOrFile, "frame.jpg");
    extraFrames.forEach((frame, idx) => formData.append("liveness_frames", frame, `live_${idx}.jpg`));
    formData.append("source", source);
    formData.append("mark_attendance", "true");

    const res = await fetch("/api/attendance/recognize", {
      method: "POST",
      credentials: "same-origin",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Recognition failed");

    document.getElementById("scan-latency").textContent = `Latency: ${data.processing_ms} ms | Threshold: ${data.threshold}`;
    badge.textContent = `${data.faces_recognized}/${data.faces_detected} Matched`;
    badge.className = data.faces_recognized > 0 ? "badge badge-green" : "badge badge-neutral";

    drawBoxes(data);
    renderRecognitionResults(data);

    data.results.forEach((r) => {
      if (r.attendance_action === "marked_present" || r.attendance_action === "marked_late") {
        showToast(`${r.full_name} marked ${r.status} (${r.confidence_pct}%)`);
      } else if (r.attendance_action === "checked_out") {
        showToast(`${r.full_name} checked out (${r.confidence_pct}%)`);
      } else if (r.attendance_action === "spoof_suspected") {
        showToast("Liveness check failed: static photo or spoof suspected.", true);
      }
    });
    if (state.isAdmin) loadTopKPIs();
  } catch (err) {
    badge.textContent = "Error";
    badge.className = "badge badge-rose";
    showToast(err.message, true);
  } finally {
    state.isScanning = false;
  }
}

function clearOverlay() {
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function drawBoxes(data) {
  const rect = overlay.getBoundingClientRect();
  overlay.width = rect.width;
  overlay.height = rect.height;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  if (!data.frame_width || !data.frame_height) return;
  const scale = Math.min(overlay.width / data.frame_width, overlay.height / data.frame_height);
  const offsetX = (overlay.width - data.frame_width * scale) / 2;
  const offsetY = (overlay.height - data.frame_height * scale) / 2;

  data.results.forEach((r) => {
    const x = offsetX + r.box.left * scale;
    const y = offsetY + r.box.top * scale;
    const w = (r.box.right - r.box.left) * scale;
    const h = (r.box.bottom - r.box.top) * scale;

    const color = r.matched
      ? "#10b981"
      : r.attendance_action === "skipped_low_quality" || r.attendance_action === "spoof_suspected"
        ? "#f59e0b"
        : "#f43f5e";
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);

    const label = r.matched ? `${r.full_name} (${r.confidence_pct}%)` : r.full_name;
    ctx.font = "600 13px Segoe UI, sans-serif";
    const textW = ctx.measureText(label).width + 12;
    ctx.fillStyle = color;
    ctx.fillRect(x, Math.max(0, y - 24), textW, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, x + 6, Math.max(15, y - 8));
  });
}

function renderRecognitionResults(data) {
  const list = document.getElementById("recognition-results");
  if (!data.results.length) {
    list.innerHTML = `<p class="empty-state">No faces detected in frame. Ensure good lighting and frontal pose.</p>`;
    return;
  }

  const actionText = {
    marked_present: ["Marked Present", "badge-green"],
    marked_late: ["Marked Late", "badge-amber"],
    already_checked_in: ["Already Checked In", "badge-neutral"],
    checked_out: ["Checked Out", "badge-green"],
    unknown: ["Unknown Face", "badge-rose"],
    skipped_low_quality: ["Low Quality", "badge-amber"],
    spoof_suspected: ["Spoof Suspected", "badge-rose"],
  };

  list.innerHTML = data.results
    .map((r) => {
      const [label, badgeCls] = actionText[r.attendance_action] || ["Detected", "badge-neutral"];
      const itemCls = r.matched ? "matched" : r.attendance_action === "skipped_low_quality" ? "warn" : "unknown";
      const allWarnings = [...(r.quality.warnings || []), ...((r.liveness && r.liveness.warnings) || [])];
      const warnings = allWarnings.length ? `<small class="text-amber">⚠ ${allWarnings.join(" • ")}</small>` : "";
      const liveText = r.liveness ? ` • Liveness: ${Math.round(r.liveness.liveness_score * 100)}%` : "";
      return `
        <div class="result-item ${itemCls}">
          <div class="result-top">
            <strong>${r.full_name}${r.student_code ? ` (${r.student_code})` : ""}</strong>
            <span class="badge ${badgeCls}">${label}</span>
          </div>
          <small class="muted">
            Confidence: <strong>${r.confidence_pct}%</strong> (sim: ${r.similarity}) •
            Quality: ${Math.round(r.quality.quality_score * 100)}%${liveText} •
            Size: ${r.quality.face_width}x${r.quality.face_height}px
          </small>
          ${warnings}
        </div>
      `;
    })
    .join("");
}

// Enrollment (Admin Only)
const enrollVideo = document.getElementById("enroll-video");
document.getElementById("btn-enroll-cam").addEventListener("click", async () => {
  if (state.enrollStream) {
    state.enrollStream.getTracks().forEach((t) => t.stop());
    state.enrollStream = null;
    enrollVideo.classList.add("hidden");
    document.getElementById("btn-enroll-cam").textContent = "Open Camera";
    document.getElementById("btn-enroll-snap").disabled = true;
    return;
  }
  try {
    state.enrollStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    enrollVideo.srcObject = state.enrollStream;
    enrollVideo.classList.remove("hidden");
    document.getElementById("btn-enroll-cam").textContent = "Close Camera";
    document.getElementById("btn-enroll-snap").disabled = false;
  } catch (err) {
    showToast(`Camera failed: ${err.message}`, true);
  }
});

document.getElementById("btn-enroll-snap").addEventListener("click", () => {
  if (!state.enrollStream || enrollVideo.videoWidth === 0) return;
  const c = document.createElement("canvas");
  c.width = enrollVideo.videoWidth;
  c.height = enrollVideo.videoHeight;
  c.getContext("2d").drawImage(enrollVideo, 0, 0);
  c.toBlob((blob) => {
    if (!blob) return;
    state.enrollSamples.push({ blob, url: URL.createObjectURL(blob), name: `snap_${Date.now()}.jpg` });
    renderSampleStrip();
  }, "image/jpeg", 0.92);
});

document.getElementById("enroll-file-input").addEventListener("change", (e) => {
  Array.from(e.target.files).forEach((file) => {
    state.enrollSamples.push({ blob: file, url: URL.createObjectURL(file), name: file.name });
  });
  renderSampleStrip();
  e.target.value = "";
});

function renderSampleStrip() {
  const strip = document.getElementById("sample-strip");
  if (!state.enrollSamples.length) {
    strip.innerHTML = `<p class="empty-state">No face samples added yet.</p>`;
    return;
  }
  strip.innerHTML = state.enrollSamples
    .map(
      (s, idx) => `
      <div class="sample-thumb">
        <img src="${s.url}" alt="Sample ${idx + 1}" />
        <button type="button" onclick="removeEnrollSample(${idx})">×</button>
      </div>
    `
    )
    .join("");
}

window.removeEnrollSample = (idx) => {
  state.enrollSamples.splice(idx, 1);
  renderSampleStrip();
};

document.getElementById("enroll-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.enrollSamples.length) {
    showToast("Please add at least one face photo or webcam snap.", true);
    return;
  }
  const fd = new FormData();
  fd.append("student_code", document.getElementById("enroll-code").value);
  fd.append("full_name", document.getElementById("enroll-name").value);
  fd.append("department", document.getElementById("enroll-dept").value);
  fd.append("email", document.getElementById("enroll-email").value);
  state.enrollSamples.forEach((s) => fd.append("files", s.blob, s.name));

  try {
    const res = await apiFetch("/api/students", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Enrollment failed");
    showToast(`Enrolled ${data.student.full_name} (${data.student.sample_count} total samples)`);
    state.enrollSamples = [];
    renderSampleStrip();
    document.getElementById("enroll-form").reset();
    document.getElementById("enroll-dept").value = "Computer Science";
    loadStudents();
    loadTopKPIs();
  } catch (err) {
    showToast(err.message, true);
  }
});

async function loadStudents() {
  try {
    const res = await apiFetch("/api/students");
    const students = await res.json();
    const tbody = document.getElementById("students-tbody");
    if (!students.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-state">No students enrolled yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = students
      .map(
        (s) => `
        <tr>
          <td><strong>${s.student_code}</strong></td>
          <td>${s.full_name}</td>
          <td>${s.department}</td>
          <td>${s.sample_count}</td>
          <td>${Math.round(s.avg_quality * 100)}%</td>
          <td>
            <button class="btn btn-secondary btn-sm" onclick="markManual(${s.id}, 'Present')">Present</button>
            <button class="btn btn-danger btn-sm" onclick="deleteStudent(${s.id})">Delete</button>
          </td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

document.getElementById("btn-refresh-students").addEventListener("click", loadStudents);

window.deleteStudent = async (id) => {
  try {
    const res = await apiFetch(`/api/students/${id}`, { method: "DELETE" });
    if (res.ok) {
      showToast("Student deleted.");
      loadStudents();
      loadTopKPIs();
    }
  } catch (err) {
    showToast(err.message, true);
  }
};

window.markManual = async (studentId, status) => {
  try {
    const res = await apiFetch("/api/attendance/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ student_id: studentId, status, notes: "Manual override" }),
    });
    if (res.ok) {
      showToast(`Marked ${status} manually.`);
      loadTopKPIs();
    }
  } catch (err) {
    showToast(err.message, true);
  }
};

// Attendance Records (Admin Only)
async function loadAttendance() {
  try {
    const params = new URLSearchParams();
    const d = document.getElementById("filter-date").value;
    const dept = document.getElementById("filter-dept").value;
    const st = document.getElementById("filter-status").value;
    const q = document.getElementById("filter-search").value.trim();
    if (d) params.set("target_date", d);
    if (dept && dept !== "All") params.set("department", dept);
    if (st && st !== "All") params.set("status", st);
    if (q) params.set("search", q);

    const res = await apiFetch(`/api/attendance?${params.toString()}`);
    const rows = await res.json();
    const tbody = document.getElementById("attendance-tbody");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="empty-state">No attendance records match the current filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const checkIn = new Date(r.check_in_time).toLocaleTimeString();
        const checkOut = r.check_out_time ? new Date(r.check_out_time).toLocaleTimeString() : "—";
        const badge = r.status === "Present" ? "badge-green" : r.status === "Late" ? "badge-amber" : "badge-rose";
        return `
          <tr>
            <td>${r.attendance_date}</td>
            <td><strong>${r.student_code}</strong></td>
            <td>${r.full_name}</td>
            <td>${r.department}</td>
            <td>${checkIn}</td>
            <td>${checkOut}</td>
            <td><span class="badge ${badge}">${r.status}</span></td>
            <td>${r.confidence}%</td>
            <td>${r.source}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

document.getElementById("btn-filter-records").addEventListener("click", loadAttendance);
document.getElementById("btn-export-csv").addEventListener("click", () => {
  const d = document.getElementById("filter-date").value;
  window.location.href = d ? `/api/attendance/export?target_date=${d}` : "/api/attendance/export";
});

// Analytics & Settings (Admin Only)
async function loadTopKPIs() {
  if (!state.isAdmin) return null;
  const res = await apiFetch("/api/analytics/summary");
  const data = await res.json();
  document.getElementById("top-rate").textContent = `${data.attendance_rate}%`;
  document.getElementById("top-enrolled").textContent = data.total_students;
  return data;
}

async function loadAnalytics() {
  try {
    const data = await loadTopKPIs();
    if (!data) return;
    document.getElementById("kpi-total").textContent = data.total_students;
    document.getElementById("kpi-present").textContent = data.present_count;
    document.getElementById("kpi-late").textContent = data.late_count;
    document.getElementById("kpi-absent").textContent = data.absent_count;
    document.getElementById("kpi-conf").textContent = `${data.avg_confidence}%`;

    const deptSelect = document.getElementById("filter-dept");
    const current = deptSelect.value;
    deptSelect.innerHTML = `<option value="All">All Departments</option>` + data.departments.map((d) => `<option value="${d.department}">${d.department}</option>`).join("");
    if (current) deptSelect.value = current;

    const deptBars = document.getElementById("dept-bars");
    deptBars.innerHTML = data.departments.length
      ? data.departments
          .map(
            (d) => `
          <div class="bar-row">
            <div class="bar-label">
              <span>${d.department}</span>
              <span>${d.present}/${d.total} (${d.rate}%)</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${d.rate}%"></div></div>
          </div>
        `
          )
          .join("")
      : `<p class="empty-state">No department data available yet.</p>`;

    renderTrendChart(data.trend);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderTrendChart(trend) {
  const box = document.getElementById("trend-chart");
  if (!trend || !trend.length) {
    box.innerHTML = `<p class="empty-state">No trend data available.</p>`;
    return;
  }
  const w = 460;
  const h = 175;
  const maxVal = Math.max(1, ...trend.map((t) => t.count));
  const barW = 38;
  const gap = (w - 40) / trend.length;

  const bars = trend
    .map((t, i) => {
      const barH = Math.round((t.count / maxVal) * 110);
      const x = 25 + i * gap;
      const y = 135 - barH;
      return `
        <rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="6" fill="#6366f1"></rect>
        <text x="${x + barW / 2}" y="${y - 6}" text-anchor="middle" fill="#cbd5e1" font-size="11">${t.count}</text>
        <text x="${x + barW / 2}" y="158" text-anchor="middle" fill="#94a3b8" font-size="11">${t.date}</text>
      `;
    })
    .join("");

  box.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="175">${bars}</svg>`;
}

const thresholdSlider = document.getElementById("set-threshold");
thresholdSlider.addEventListener("input", () => {
  document.getElementById("threshold-val").textContent = Number(thresholdSlider.value).toFixed(2);
});

async function loadSettings() {
  try {
    const res = await apiFetch("/api/settings");
    const s = await res.json();
    thresholdSlider.value = s.recognition_threshold;
    document.getElementById("threshold-val").textContent = Number(s.recognition_threshold).toFixed(2);
    document.getElementById("set-late-time").value = s.late_after_time;
    document.getElementById("set-cooldown").value = s.cooldown_minutes;
    document.getElementById("set-mode").value = s.mode;
  } catch (err) {
    showToast(err.message, true);
  }
}

document.getElementById("settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    recognition_threshold: Number(thresholdSlider.value),
    late_after_time: document.getElementById("set-late-time").value,
    cooldown_minutes: Number(document.getElementById("set-cooldown").value),
    mode: document.getElementById("set-mode").value,
  };
  try {
    const res = await apiFetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) showToast("ML & attendance settings saved.");
    else showToast("Failed to save settings.", true);
  } catch (err) {
    showToast(err.message, true);
  }
});

document.getElementById("btn-run-eval").addEventListener("click", async () => {
  try {
    const res = await apiFetch("/api/ml/evaluate", { method: "POST" });
    const data = await res.json();
    document.getElementById("eval-message").textContent = `${data.message} (${data.num_students} students, ${data.num_samples} samples, backend: ${data.backend})`;
    const tbody = document.getElementById("eval-tbody");
    const entries = Object.entries(data.classifiers || {});
    if (!entries.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="empty-state">Not enough multi-sample students yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = entries
      .map(
        ([name, m]) => `
        <tr>
          <td><strong>${name}</strong></td>
          <td>${m.accuracy}%</td>
          <td>${m.precision_macro}%</td>
          <td>${m.recall_macro}%</td>
          <td>${m.f1_macro}%</td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    showToast(err.message, true);
  }
});

// Initialize on load
checkAdminSession();
