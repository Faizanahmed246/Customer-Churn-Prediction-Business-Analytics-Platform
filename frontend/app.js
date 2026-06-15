const state = {
  schema: null,
  customer: {},
  lastPrediction: null,
  batchPredictions: [],
};

const profiles = {
  atRisk: {
    tenure_months: 5,
    monthly_charges: 98,
    support_tickets: 5,
    late_payments: 3,
    satisfaction_score: 4,
    usage_gb: 520,
    contract: "Month-to-month",
    internet_service: "Fiber optic",
    payment_method: "Electronic check",
    online_security: "No",
    tech_support: "No",
    senior_citizen: 1,
    partner: 0,
    dependents: 0,
    paperless_billing: 1,
    auto_pay: 0,
  },
  loyal: {
    tenure_months: 54,
    monthly_charges: 63,
    support_tickets: 0,
    late_payments: 0,
    satisfaction_score: 9,
    usage_gb: 160,
    contract: "Two year",
    internet_service: "DSL",
    payment_method: "Credit card",
    online_security: "Yes",
    tech_support: "Yes",
    senior_citizen: 0,
    partner: 1,
    dependents: 1,
    paperless_billing: 0,
    auto_pay: 1,
  },
  newFiber: {
    tenure_months: 2,
    monthly_charges: 84,
    support_tickets: 1,
    late_payments: 0,
    satisfaction_score: 7,
    usage_gb: 360,
    contract: "Month-to-month",
    internet_service: "Fiber optic",
    payment_method: "Bank transfer",
    online_security: "Yes",
    tech_support: "No",
    senior_citizen: 0,
    partner: 0,
    dependents: 0,
    paperless_billing: 1,
    auto_pay: 1,
  },
};

const el = (selector) => document.querySelector(selector);
const money = (value) => `$${Number(value).toFixed(0)}`;
const percent = (value) => `${Math.round(Number(value) * 100)}%`;

function createElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function defaultFromSchema(schema) {
  const customer = {};
  Object.entries(schema.numeric).forEach(([field, config]) => {
    customer[field] = config.default;
  });
  Object.entries(schema.categorical).forEach(([field, config]) => {
    customer[field] = config.default;
  });
  Object.entries(schema.binary).forEach(([field, config]) => {
    customer[field] = config.default;
  });
  return customer;
}

function renderControls() {
  const numericRoot = el("#numeric-controls");
  const categoryRoot = el("#category-controls");
  const binaryRoot = el("#binary-controls");
  numericRoot.replaceChildren();
  categoryRoot.replaceChildren();
  binaryRoot.replaceChildren();

  Object.entries(state.schema.numeric).forEach(([field, config]) => {
    const wrapper = createElement("div", "numeric-field");
    const label = createElement("label", "numeric-label");
    label.setAttribute("for", field);
    const labelText = createElement("span", null, config.label);
    const valueText = createElement("span", null, formatValue(field, state.customer[field], config.unit));
    valueText.id = `${field}-value`;
    label.append(labelText, valueText);

    const rangeRow = createElement("div", "range-row");
    const range = document.createElement("input");
    range.type = "range";
    range.id = field;
    range.name = field;
    range.min = config.min;
    range.max = config.max;
    range.step = field === "monthly_charges" || field === "satisfaction_score" || field === "usage_gb" ? "1" : "1";
    range.value = state.customer[field];

    const number = document.createElement("input");
    number.type = "number";
    number.min = config.min;
    number.max = config.max;
    number.step = range.step;
    number.value = state.customer[field];
    number.setAttribute("aria-label", config.label);

    const sync = (value) => {
      const nextValue = Math.max(Number(config.min), Math.min(Number(config.max), Number(value)));
      state.customer[field] = Number.isFinite(nextValue) ? nextValue : config.default;
      range.value = state.customer[field];
      number.value = state.customer[field];
      valueText.textContent = formatValue(field, state.customer[field], config.unit);
      schedulePrediction();
    };

    range.addEventListener("input", () => sync(range.value));
    number.addEventListener("input", () => sync(number.value));
    rangeRow.append(range, number);
    wrapper.append(label, rangeRow);
    numericRoot.append(wrapper);
  });

  Object.entries(state.schema.categorical).forEach(([field, config]) => {
    const wrapper = createElement("div", "select-field");
    const label = createElement("label", null, config.label);
    label.setAttribute("for", field);
    const select = document.createElement("select");
    select.id = field;
    select.name = field;
    config.options.forEach((option) => {
      const item = document.createElement("option");
      item.value = option;
      item.textContent = option;
      select.append(item);
    });
    select.value = state.customer[field];
    select.addEventListener("change", () => {
      state.customer[field] = select.value;
      if (field === "internet_service" && select.value === "None") {
        state.customer.online_security = "No internet service";
        state.customer.tech_support = "No internet service";
        setCustomer(state.customer, false);
      }
      schedulePrediction();
    });
    wrapper.append(label, select);
    categoryRoot.append(wrapper);
  });

  Object.entries(state.schema.binary).forEach(([field, config]) => {
    const label = createElement("label", "toggle");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.id = field;
    input.name = field;
    input.checked = Boolean(state.customer[field]);
    const switchEl = createElement("span", "toggle-switch");
    const text = createElement("span", null, config.label);
    input.addEventListener("change", () => {
      state.customer[field] = input.checked ? 1 : 0;
      schedulePrediction();
    });
    label.append(input, switchEl, text);
    binaryRoot.append(label);
  });
}

function formatValue(field, value, unit) {
  if (field === "monthly_charges") return money(value);
  if (field === "satisfaction_score") return `${Number(value).toFixed(0)}/10`;
  if (field === "usage_gb") return `${Number(value).toFixed(0)} GB`;
  return `${Number(value).toFixed(0)} ${unit}`;
}

function setCustomer(customer, rerender = true) {
  state.customer = { ...state.customer, ...customer };
  if (rerender) renderControls();
  Object.entries(state.customer).forEach(([field, value]) => {
    const input = document.getElementById(field);
    if (!input) return;
    if (input.type === "checkbox") input.checked = Boolean(value);
    else input.value = value;
    const valueLabel = document.getElementById(`${field}-value`);
    if (valueLabel && state.schema.numeric[field]) {
      valueLabel.textContent = formatValue(field, value, state.schema.numeric[field].unit);
    }
  });
}

let predictionTimer;
function schedulePrediction() {
  clearTimeout(predictionTimer);
  predictionTimer = setTimeout(() => predict(), 220);
}

async function api(path, payload) {
  const options = payload
    ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    : undefined;
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function predict() {
  try {
    const data = await api("/api/predict", { customer: state.customer });
    state.lastPrediction = data;
    state.customer = data.customer;
    renderPrediction(data);
  } catch (error) {
    el("#risk-caption").textContent = error.message;
  }
}

function renderPrediction(prediction) {
  const probability = prediction.churn_probability;
  const level = prediction.risk_level;
  const degrees = Math.round(probability * 360);
  const color = level === "High" ? "var(--coral)" : level === "Medium" ? "var(--amber)" : "var(--forest)";
  el("#risk-dial").style.background = `conic-gradient(${color} ${degrees}deg, var(--line) ${degrees}deg)`;
  el("#risk-percent").textContent = percent(probability);
  el("#risk-level").textContent = level;
  el("#risk-caption").textContent = `${level} risk based on current account signals`;

  const driversRoot = el("#drivers-list");
  driversRoot.replaceChildren();
  prediction.drivers.slice(0, 6).forEach((driver) => {
    const card = createElement("article", `driver-card ${driver.direction}`);
    const top = createElement("div", "driver-top");
    const label = createElement("strong", null, driver.label);
    const value = createElement("span", "driver-value", `${driver.contribution > 0 ? "+" : ""}${driver.contribution.toFixed(2)}`);
    const helper = createElement("small", null, driver.direction === "risk" ? "Raises churn risk" : "Reduces churn risk");
    const track = createElement("div", "impact-track");
    const bar = createElement("span", "impact-bar");
    bar.style.width = `${Math.min(100, Math.max(12, Math.abs(driver.contribution) * 90))}%`;
    top.append(label, value);
    track.append(bar);
    card.append(top, helper, track);
    driversRoot.append(card);
  });

  const actionsRoot = el("#recommendations-list");
  actionsRoot.replaceChildren();
  prediction.recommendations.forEach((action, index) => {
    const card = createElement("article", "action-card");
    const rank = createElement("small", null, `Action ${index + 1}`);
    const title = createElement("strong", null, action.title);
    const detail = createElement("p", null, action.detail);
    card.append(rank, title, detail);
    actionsRoot.append(card);
  });
}

function renderModelInfo(model) {
  const { metrics } = model;
  el("#model-accuracy").textContent = `Accuracy ${percent(metrics.accuracy)}`;
  el("#model-auc").textContent = `ROC AUC ${percent(metrics.roc_auc)}`;
  el("#metric-accuracy").textContent = percent(metrics.accuracy);
  el("#metric-f1").textContent = percent(metrics.f1);
  el("#metric-auc").textContent = percent(metrics.roc_auc);
}

function addMessage(role, message) {
  const item = createElement("div", `message ${role}`);
  item.textContent = message;
  el("#chat-log").append(item);
  el("#chat-log").scrollTop = el("#chat-log").scrollHeight;
}

async function askAssistant(message) {
  const trimmed = message.trim();
  if (!trimmed) return;
  addMessage("user", trimmed);
  const response = await api("/api/assistant", {
    message: trimmed,
    customer: state.customer,
    prediction: state.lastPrediction,
  });
  addMessage("assistant", response.reply);
}

function applyScenario(name) {
  const next = { ...state.customer };
  if (name === "autopay") {
    next.auto_pay = 1;
    next.payment_method = "Credit card";
    next.late_payments = 0;
  }
  if (name === "contract") {
    next.contract = "One year";
  }
  if (name === "support") {
    next.tech_support = next.internet_service === "None" ? "No internet service" : "Yes";
    next.support_tickets = Math.max(0, Number(next.support_tickets) - 2);
    next.satisfaction_score = Math.min(10, Number(next.satisfaction_score) + 2);
  }
  if (name === "bundle") {
    next.online_security = next.internet_service === "None" ? "No internet service" : "Yes";
    next.monthly_charges = Math.max(20, Number(next.monthly_charges) - 6);
  }
  setCustomer(next);
  predict();
}

async function scoreBatch() {
  const response = await api("/api/sample-customers");
  const customers = response.customers.length ? response.customers : Object.values(profiles);
  const scored = await api("/api/batch", { customers });
  state.batchPredictions = scored.predictions;
  renderBatch(scored.predictions);
}

function renderBatch(predictions) {
  const table = el("#batch-table");
  table.replaceChildren();
  predictions.slice(0, 12).forEach((prediction, index) => {
    const row = document.createElement("tr");
    const id = prediction.customer.customer_id || `Row ${index + 1}`;
    const action = prediction.recommendations[0]?.title || "Monitor";
    row.append(
      tableCell(id),
      riskCell(prediction.risk_level),
      tableCell(percent(prediction.churn_probability)),
      tableCell(action)
    );
    table.append(row);
  });
  drawSegmentChart(predictions);
}

function tableCell(text) {
  const td = document.createElement("td");
  td.textContent = text;
  return td;
}

function riskCell(level) {
  const td = document.createElement("td");
  const pill = createElement("span", `risk-pill ${level.toLowerCase()}`, level);
  td.append(pill);
  return td;
}

function drawSegmentChart(predictions) {
  const canvas = el("#segment-chart");
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#f8faf9";
  ctx.fillRect(0, 0, width, height);

  const counts = {
    Low: predictions.filter((item) => item.risk_level === "Low").length,
    Medium: predictions.filter((item) => item.risk_level === "Medium").length,
    High: predictions.filter((item) => item.risk_level === "High").length,
  };
  const max = Math.max(1, ...Object.values(counts));
  const bars = [
    ["Low", counts.Low, "#1d6a54"],
    ["Medium", counts.Medium, "#e8aa34"],
    ["High", counts.High, "#df674c"],
  ];

  ctx.font = "700 14px Arial";
  ctx.fillStyle = "#14191f";
  ctx.fillText("Risk distribution", 20, 26);
  bars.forEach(([label, count, color], index) => {
    const x = 30 + index * 125;
    const barHeight = Math.max(8, (count / max) * 100);
    const y = 140 - barHeight;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, 70, barHeight);
    ctx.fillStyle = "#14191f";
    ctx.font = "800 20px Arial";
    ctx.fillText(String(count), x + 24, y - 8);
    ctx.font = "700 12px Arial";
    ctx.fillStyle = "#66717d";
    ctx.fillText(label, x + 16, 164);
  });
}

function downloadBatchCsv() {
  if (!state.batchPredictions.length) return;
  const headers = ["customer_id", "risk_level", "churn_probability", "top_action"];
  const rows = state.batchPredictions.map((prediction, index) => [
    prediction.customer.customer_id || `Row ${index + 1}`,
    prediction.risk_level,
    prediction.churn_probability,
    prediction.recommendations[0]?.title || "Monitor",
  ]);
  const csv = [headers, ...rows]
    .map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(","))
    .join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "churn_batch_scores.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  el("#customer-form").addEventListener("submit", (event) => {
    event.preventDefault();
    predict();
  });

  document.querySelectorAll("[data-profile]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-profile]").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      setCustomer(profiles[button.dataset.profile]);
      predict();
    });
  });

  document.querySelectorAll("[data-scenario]").forEach((button) => {
    button.addEventListener("click", () => applyScenario(button.dataset.scenario));
  });

  el("#reset-profile").addEventListener("click", () => {
    setCustomer(defaultFromSchema(state.schema));
    predict();
  });

  el("#score-batch").addEventListener("click", scoreBatch);
  el("#download-batch").addEventListener("click", downloadBatchCsv);

  el("#assistant-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = el("#assistant-input");
    const message = input.value;
    input.value = "";
    await askAssistant(message);
  });

  document.querySelectorAll("[data-prompt]").forEach((button) => {
    button.addEventListener("click", () => askAssistant(button.dataset.prompt));
  });

  el("#clear-chat").addEventListener("click", () => {
    el("#chat-log").replaceChildren();
    addMessage("assistant", "I am zannAI. I will use the current score, drivers, and account details in my answers.");
  });
}

async function init() {
  const model = await api("/api/model");
  state.schema = model.schema;
  state.customer = { ...defaultFromSchema(state.schema), ...profiles.atRisk };
  renderModelInfo(model);
  renderControls();
  bindEvents();
  addMessage("assistant", "I am zannAI. I will use the current score, drivers, and account details in my answers.");
  await predict();
  await scoreBatch();
}

init().catch((error) => {
  el("#risk-caption").textContent = error.message;
  addMessage("assistant", `Startup error: ${error.message}`);
});
