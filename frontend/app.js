
const $ = (sel) => document.querySelector(sel);

async function api(path, options = {}) {
  const { admin = false, ...fetchOptions } = options;

  const headers = new Headers(fetchOptions.headers || {});

  // Ask for admin key only when a protected action is requested
  if (admin) {
    let key = sessionStorage.getItem("rag_api_key");

    if (!key) {
      key = window.prompt("Enter your Admin API Key:");

      if (!key || !key.trim()) {
        throw new Error("Admin API Key is required.");
      }

      key = key.trim();
      sessionStorage.setItem("rag_api_key", key);
    }

    headers.set("X-API-Key", key);
  }

  const res = await fetch(path, {
    ...fetchOptions,
    headers
  });

  const data = await res.json().catch(() => ({}));

  if (res.status === 401 && admin) {
    sessionStorage.removeItem("rag_api_key");
    throw new Error("Invalid Admin API Key. Please try again.");
  }

  if (!res.ok) {
    const msg = data.detail || data.message || res.statusText;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }

  return data;
}


// Health
async function checkHealth() {
  const el = $("#health");
  try {
    const h = await api("/health");
    el.textContent = `DB: ${h.database} · embeddings: ${h.embedding_provider} · LLM: ${h.llm_configured ? "yes" : "no"}`;
    el.className = "health " + (h.status === "ok" ? "ok" : "bad");
  } catch (e) {
    el.textContent = "API unreachable";
    el.className = "health bad";
  }
}

// Documents
async function loadDocs() {
  const list = $("#doc-list");
  const empty = $("#doc-empty");
  list.innerHTML = "";
  try {
    const data = await api("/documents");
    if (!data.documents.length) {
      empty.style.display = "block";
      return;
    }
    empty.style.display = "none";
    data.documents.forEach((d) => {
      const li = document.createElement("li");
      li.innerHTML = `
        <div>
          <strong>${escapeHtml(d.filename)}</strong>
          <div class="doc-meta">${d.file_type} · ${d.num_chunks} chunks · ${new Date(d.uploaded_at).toLocaleString()}</div>
        </div>
        <button class="btn-del" data-id="${d.id}">Delete</button>
      `;
      list.appendChild(li);
    });
    list.querySelectorAll(".btn-del").forEach((btn) => {
      btn.addEventListener("click", () => deleteDoc(btn.dataset.id));
    });
  } catch (e) {
    empty.textContent = "Failed to load documents: " + e.message;
    empty.style.display = "block";
  }
}

async function deleteDoc(id) {
  if (!confirm("Delete this document and all its chunks?")) return;
  try {
    await api(`/documents/${id}`, {
      method: "DELETE",
      admin: true
    });
    await loadDocs();
  } catch (e) {
    alert(e.message);
  }
}

// Upload
$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = $("#file-input");
  const status = $("#upload-status");
  const btn = $("#upload-btn");
  if (!input.files.length) return;

  const fd = new FormData();
  fd.append("file", input.files[0]);
  btn.disabled = true;
  status.textContent = "Uploading & embedding…";
  status.className = "status";

  try {
    const res = await api("/documents/upload", {
      method: "POST",
      body: fd,
      admin: true
    });
    status.textContent = res.already_existed
      ? `Duplicate: already ingested (${res.num_chunks} chunks)`
      : `Ingested: ${res.filename} → ${res.num_chunks} chunks`;
    status.className = "status ok";
    input.value = "";
    await loadDocs();
  } catch (err) {
    status.textContent = err.message;
    status.className = "status err";
  } finally {
    btn.disabled = false;
  }
});

// Query
$("#query-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  const topK = parseInt($("#top-k").value, 10) || 5;
  const status = $("#query-status");
  const box = $("#answer-box");
  const btn = $("#ask-btn");

  btn.disabled = true;
  status.textContent = "Retrieving & generating…";
  status.className = "status";
  box.classList.add("hidden");

  try {
    const res = await api("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, top_k: topK }),
    });

    $("#answer-meta").textContent =
      `${res.retrieved_count} chunks · ${res.latency_ms ?? "?"} ms` +
      (res.refused ? " · REFUSED" : "");

    const textEl = $("#answer-text");
    textEl.textContent = res.answer;
    textEl.className = "answer-text" + (res.refused ? " refused" : "");

    const cit = $("#citations");
    cit.innerHTML = "";
    (res.citations || []).forEach((c, i) => {
      const div = document.createElement("div");
      div.className = "citation";
      div.innerHTML = `
        <span class="score">${(c.score * 100).toFixed(1)}%</span>
        <span class="src">${escapeHtml(c.filename)}${c.page != null ? " · p." + c.page : ""}</span>
        <div class="body">${escapeHtml(c.text)}</div>
      `;
      cit.appendChild(div);
    });

    box.classList.remove("hidden");
    status.textContent = "";
  } catch (err) {
    status.textContent = err.message;
    status.className = "status err";
  } finally {
    btn.disabled = false;
  }
});

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

$("#refresh-docs").addEventListener("click", loadDocs);

checkHealth();
loadDocs();
setInterval(checkHealth, 30000);
