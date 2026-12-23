const textarea = document.getElementById("text");
const goButton = document.getElementById("go");
const statusLine = document.getElementById("status");
const result = document.getElementById("result");
const answerName = document.getElementById("answer-name");
const answerConfidence = document.getElementById("answer-confidence");
const bars = document.getElementById("bars");
const cueWords = document.getElementById("cue-words");

const NAMES = { EG: "مصري", LY: "ليبي", LB: "لبناني", SD: "سوداني", MA: "مغربي" };

document.querySelectorAll(".chip[data-text]").forEach((chip) => {
  chip.addEventListener("click", () => {
    textarea.value = chip.dataset.text;
    analyze();
  });
});

goButton.addEventListener("click", analyze);

// A shared link can carry the sentence: /?text=...  (handy for demos)
const fromUrl = new URLSearchParams(window.location.search).get("text");
if (fromUrl) {
  textarea.value = fromUrl;
  analyze();
}
textarea.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyze();
});

async function analyze() {
  const text = textarea.value.trim();
  if (!text) {
    statusLine.textContent = "اكتب جملة الأول";
    return;
  }

  statusLine.textContent = "بيحلّل...";
  goButton.disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();

    if (!response.ok) {
      statusLine.textContent = data.message || "حصلت مشكلة";
      result.classList.add("hidden");
      return;
    }

    render(data);
    statusLine.textContent = "";
  } catch (error) {
    statusLine.textContent = "مش قادر أوصل للسيرفر";
  } finally {
    goButton.disabled = false;
  }
}

function render(data) {
  result.classList.remove("hidden");
  answerName.textContent = data.dialect_ar || "-";
  answerConfidence.textContent = `${Math.round(data.confidence * 100)}%`;

  bars.innerHTML = "";
  const entries = Object.entries(data.scores).sort((a, b) => b[1] - a[1]);
  for (const [label, score] of entries) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-name">${NAMES[label] || label}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${Math.max(2, score * 100)}%"></span></span>
      <span class="bar-value">${Math.round(score * 100)}%</span>`;
    bars.appendChild(row);
  }

  cueWords.innerHTML = "";
  if (!data.cue_words.length) {
    cueWords.innerHTML = '<span class="muted">مفيش كلمة واحدة واضحة</span>';
  }
  for (const cue of data.cue_words) {
    const span = document.createElement("span");
    span.className = "chip static";
    span.textContent = cue.word;
    cueWords.appendChild(span);
  }
}
