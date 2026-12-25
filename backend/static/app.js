const form = document.querySelector("#analysisForm");
const emailInput = document.querySelector("#emailText");
const analyzeButton = document.querySelector("#analyzeButton");
const formError = document.querySelector("#formError");
const charCount = document.querySelector("#charCount");

const metricColumns = [
  ["Accuracy", "Accuracy"],
  ["Precision", "Precision"],
  ["Recall", "Recall"],
  ["F1 Score", "F1 Score"],
  ["ROC-AUC", "ROC-AUC"],
];

function renderIcons() {
  if (window.lucide) window.lucide.createIcons();
}

async function loadHealth() {
  const badge = document.querySelector("#healthStatus");
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (data.status === "ready") {
      badge.className = "health-pill ready";
      badge.lastElementChild.textContent = "Models ready";
    } else {
      badge.className = "health-pill error";
      badge.lastElementChild.textContent = "Model files missing";
    }
  } catch {
    badge.className = "health-pill error";
    badge.lastElementChild.textContent = "API unavailable";
  }
}

function renderMetrics(models) {
  const body = document.querySelector("#metricsBody");
  if (!models.length) {
    body.innerHTML = '<tr><td class="loading-cell" colspan="6">No evaluation CSV files found.</td></tr>';
    return;
  }

  const best = Object.fromEntries(metricColumns.map(([key]) => [
    key,
    Math.max(...models.map((model) => Number(model[key] ?? 0))),
  ]));

  body.innerHTML = models.map((model) => `
    <tr>
      <td>${escapeHtml(model.model)}</td>
      ${metricColumns.map(([key]) => {
        const value = Number(model[key]);
        const isBest = value === best[key];
        return `<td class="${isBest ? "best-value" : ""}">${(value * 100).toFixed(2)}%</td>`;
      }).join("")}
    </tr>
  `).join("");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function renderVerdict(data) {
  document.querySelector("#verdictEmpty").hidden = true;
  const content = document.querySelector("#verdictContent");
  content.hidden = false;
  const word = document.querySelector("#verdictWord");
  word.textContent = data.verdict;
  const isRiskFlagged = data.risk_assessment?.level === "high";
  const isSpam = data.verdict.toLowerCase().includes("spam");
  word.className = `verdict-word ${isSpam ? "spam" : data.verdict === "Ham" ? "ham" : "split"}`;

  const lead = Math.max(data.spam_votes, data.ham_votes);
  document.querySelector("#verdictCaption").textContent = isRiskFlagged
    ? `All ${data.model_count} trained models voted ${data.model_verdict.toLowerCase()}. A separate risk check changed the overall result.`
    : data.verdict === "Split decision"
      ? "The models are evenly divided. Review this message carefully."
      : `${lead} of ${data.model_count} models classify this message as ${data.verdict.toLowerCase()}.`;
  const riskCallout = document.querySelector("#riskCallout");
  riskCallout.hidden = !isRiskFlagged;
  riskCallout.textContent = isRiskFlagged
    ? `High-risk signs: ${data.risk_assessment.signals.join("; ")}.`
    : "";
  document.querySelector("#spamVoteBar").style.width = `${(data.spam_votes / data.model_count) * 100}%`;
  document.querySelector("#spamVoteLabel").textContent = `Spam ${data.spam_votes}`;
  document.querySelector("#hamVoteLabel").textContent = `Ham ${data.ham_votes}`;
}

function renderPredictions(data) {
  const grid = document.querySelector("#modelResults");
  grid.innerHTML = data.predictions.map((item, index) => {
    const score = item.score_kind === "probability"
      ? `Spam probability ${(item.spam_probability * 100).toFixed(1)}%`
      : `Decision margin ${item.decision_score >= 0 ? "+" : ""}${item.decision_score.toFixed(3)} · not a probability`;
    const spamTerms = item.evidence.spam.length
      ? item.evidence.spam.map((term) => `<span class="term">${escapeHtml(term)}</span>`).join("")
      : '<span class="evidence-none">No clear terms</span>';
    const hamTerms = item.evidence.ham.length
      ? item.evidence.ham.map((term) => `<span class="term ham">${escapeHtml(term)}</span>`).join("")
      : '<span class="evidence-none">No clear terms</span>';
    return `
      <article class="model-card">
        <div class="model-card-top"><span class="model-name">${escapeHtml(item.name)}</span><span class="model-number">0${index + 1}</span></div>
        <span class="prediction-badge ${item.prediction === "Spam" ? "spam" : ""}">${item.prediction}</span>
        <p class="model-score">${score}</p>
        <div class="evidence-block"><p class="evidence-label">PUSHES TOWARD SPAM</p><div class="evidence-terms">${spamTerms}</div></div>
        <div class="evidence-block"><p class="evidence-label">PUSHES TOWARD HAM</p><div class="evidence-terms">${hamTerms}</div></div>
      </article>
    `;
  }).join("");
  document.querySelector("#resultCount").textContent = `${data.model_count} MODELS RUN`;
  document.querySelector("#explanationNote").textContent = data.explanation_note;
  renderIcons();
}

emailInput.addEventListener("input", () => {
  charCount.textContent = `${emailInput.value.length.toLocaleString()} / 20,000`;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formError.hidden = true;
  const email = emailInput.value.trim();
  if (!email) {
    formError.textContent = "Paste an email before running the analysis.";
    formError.hidden = false;
    emailInput.focus();
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.querySelector("span").textContent = "Analyzing…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Unable to analyze this email.");
    renderVerdict(data);
    renderPredictions(data);
  } catch (error) {
    formError.textContent = error.message || "The analysis request failed. Check that the backend is running.";
    formError.hidden = false;
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector("span").textContent = "Analyze email";
  }
});

async function init() {
  renderIcons();
  loadHealth();
  try {
    const response = await fetch("/api/metrics");
    const data = await response.json();
    renderMetrics(data.models || []);
  } catch {
    document.querySelector("#metricsBody").innerHTML = '<tr><td class="loading-cell" colspan="6">Could not load evaluation results.</td></tr>';
  }
}

init();