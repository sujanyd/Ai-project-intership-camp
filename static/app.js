const state = {
  topicId: null,
  isBusy: false,
};

const healthBadge = document.getElementById("health-badge");
const uploadForm = document.getElementById("upload-form");
const pdfInput = document.getElementById("pdf-input");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const topicCard = document.getElementById("topic-card");
const topicIdVal = document.getElementById("topic-id-val");
const topicPagesVal = document.getElementById("topic-pages-val");
const topicChunksVal = document.getElementById("topic-chunks-val");
const chatMessages = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.status === "ok") {
      healthBadge.textContent = data.fake_mode ? "Fake Mode (Tests)" : "Models Ready";
      healthBadge.className = "badge badge-ok";
    } else {
      healthBadge.textContent = "Ollama Unavailable";
      healthBadge.className = "badge badge-warn";
    }
  } catch {
    healthBadge.textContent = "Backend Unreachable";
    healthBadge.className = "badge badge-warn";
  }
}

function appendMessage(role, text, image = null, sources = []) {
  const empty = chatMessages.querySelector(".empty-state");
  if (empty) empty.remove();

  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role === "student" ? "msg-student" : "msg-tutor"}`;

  const p = document.createElement("div");
  p.textContent = text; // XSS-safe: never use innerHTML for model/user text
  wrapper.appendChild(p);

  if (image && image.url) {
    const box = document.createElement("div");
    box.className = "diagram-box";
    const img = document.createElement("img");
    img.src = image.url;
    img.alt = image.title || "Educational diagram";
    const cap = document.createElement("div");
    cap.className = "diagram-caption";
    cap.textContent = `${image.title} (score: ${image.score})`;
    box.appendChild(img);
    box.appendChild(cap);
    wrapper.appendChild(box);
  }

  if (Array.isArray(sources) && sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";
    const summary = document.createElement("summary");
    summary.textContent = `Sources (${sources.length})`;
    details.appendChild(summary);

    for (const src of sources) {
      const item = document.createElement("div");
      item.className = "source-item";
      const pages = Array.isArray(src.pages) ? src.pages.join(", ") : "";
      item.textContent = `[Pages ${pages} | ${src.section} | sim=${src.score}] ${src.excerpt}`;
      details.appendChild(item);
    }
    wrapper.appendChild(details);
  }

  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return wrapper;
}

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.isBusy || !pdfInput.files.length) return;

  state.isBusy = true;
  uploadBtn.disabled = true;
  uploadStatus.className = "status-text";
  uploadStatus.textContent = "Extracting, chunking, and embedding PDF...";

  const formData = new FormData();
  formData.append("file", pdfInput.files[0]);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    state.topicId = data.topicId;
    topicIdVal.textContent = data.topicId;
    topicPagesVal.textContent = String(data.pages);
    topicChunksVal.textContent = String(data.chunks);
    topicCard.hidden = false;

    questionInput.disabled = false;
    sendBtn.disabled = false;
    uploadStatus.textContent = "Chapter indexed successfully.";
    chatMessages.innerHTML = "";
    appendMessage("tutor", `Chapter indexed (${data.pages} pages, ${data.chunks} chunks). Ask me anything about it!`);
  } catch (err) {
    uploadStatus.className = "status-text status-error";
    uploadStatus.textContent = err.message;
  } finally {
    state.isBusy = false;
    uploadBtn.disabled = false;
  }
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (state.isBusy || !state.topicId || !question) return;

  state.isBusy = true;
  sendBtn.disabled = true;
  questionInput.value = "";
  appendMessage("student", question);
  const loadingEl = appendMessage("tutor", "Thinking...");

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topicId: state.topicId, question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Chat request failed");

    loadingEl.remove();
    appendMessage("tutor", data.answer, data.image, data.sources);
  } catch (err) {
    loadingEl.remove();
    appendMessage("tutor", `Error: ${err.message}`);
  } finally {
    state.isBusy = false;
    sendBtn.disabled = false;
    questionInput.focus();
  }
});

checkHealth();
