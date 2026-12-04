// UI logic for the stroke pre-screening frontend. Talks to the backend only through Api (api.js).
(() => {
  const $ = id => document.getElementById(id);
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const pretty = s => s.replace(/_/g, " ");
  const pct = v => `${(v * 100).toFixed(1)}%`;

  let online = false;
  const loaded = new Set();      // tabs whose data has already been fetched
  let riskSeq = 0, whatifSeq = 0;

  // ------------------------------------------------------------ connection
  async function checkApi() {
    const pill = $("status"), banner = $("offline");
    try {
      const h = await Api.health();
      online = true;
      if (!h.model_loaded) {
        pill.textContent = "No model loaded";
        pill.className = "pill pill-off";
        showBanner(`The API is running but no trained model was found. Run <code>stroke_prediction.ipynb</code> first, then restart the backend.`);
        online = false;
      } else {
        pill.textContent = "API connected";
        pill.className = "pill pill-on";
        banner.hidden = true;
      }
    } catch (e) {
      online = false;
      pill.textContent = "API offline";
      pill.className = "pill pill-off";
      showBanner(`${Charts.esc(e.message)} Start it from the project folder with
        <code>uvicorn backend.main:app --port 8000</code>, or change the address in Settings.`);
    }
    return online;
  }

  function showBanner(html) { const b = $("offline"); b.innerHTML = html; b.hidden = false; }

  // ------------------------------------------------------------------ tabs
  function openTab(name) {
    document.querySelectorAll(".tab").forEach(t => {
      const on = t.dataset.tab === name;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on);
    });
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
    if (online && !loaded.has(name)) loadTab(name);
  }

  function loadTab(name) {
    loaded.add(name);
    if (name === "model") loadModelTab();
    if (name === "factors") loadFactorsTab();
    if (name === "data") loadDataTab();
  }

  // ------------------------------------------------------------ risk check
  function readPatient() {
    const bmiUnknown = $("bmi-unknown").checked;
    return {
      gender: $("gender").value,
      age: Number($("age").value),
      hypertension: Number($("hypertension").value),
      heart_disease: Number($("heart_disease").value),
      ever_married: $("ever_married").value,
      work_type: $("work_type").value,
      Residence_type: $("Residence_type").value,
      avg_glucose_level: Number($("avg_glucose_level").value),
      bmi: bmiUnknown ? null : Number($("bmi").value),
      smoking_status: $("smoking_status").value,
    };
  }

  async function refreshRisk() {
    if (!online) return;
    const seq = ++riskSeq;
    const patient = readPatient();
    try {
      const res = await Api.explain(patient);
      if (seq !== riskSeq) return;                 // a newer request is already on its way
      $("result-error").hidden = true;
      $("result-body").hidden = false;
      $("m-prob").textContent = pct(res.probability);
      const chip = $("m-band");
      chip.textContent = res.risk_band;
      chip.className = `chip chip-${res.risk_band}`;
      $("m-thr").textContent = `${Math.round(res.threshold * 100)}%`;
      $("meter-fill").style.width = `${Math.min(res.probability, 1) * 100}%`;
      $("meter-thr").style.left = `${res.threshold * 100}%`;
      $("result-note").textContent = `Model: ${res.model}.`;
      $("high-warning").hidden = res.risk_band !== "HIGH";

      if (res.explanation_available) {
        $("explain-msg").textContent = "Red bars push the score up, green bars pull it down.";
        Charts.hbars($("explain-chart"),
          res.contributions.map(c => ({ label: pretty(c.feature), value: c.value })),
          { diverging: true, format: v => (v > 0 ? "+" : "") + v.toFixed(2), caption: "effect on the score (SHAP)" });
      } else {
        $("explain-chart").innerHTML = "";
        $("explain-msg").textContent = res.message || "Explanation not available.";
      }
    } catch (e) {
      if (seq !== riskSeq) return;
      $("result-error").textContent = e.message;
      $("result-error").hidden = false;
      $("result-body").hidden = true;
    }
    refreshWhatIf();
  }

  async function refreshWhatIf() {
    if (!online) return;
    const seq = ++whatifSeq;
    const variable = $("whatif-var").value;
    const patient = readPatient();
    try {
      const w = await Api.whatif(patient, variable);
      if (seq !== whatifSeq) return;
      const labels = { age: "age (years)", avg_glucose_level: "average glucose (mg/dL)", bmi: "BMI" };
      Charts.curve($("whatif-chart"), w.points, {
        threshold: w.threshold, xLabel: labels[variable],
        current: patient[variable] ?? undefined,
      });
    } catch (e) {
      if (seq === whatifSeq) $("whatif-chart").innerHTML = `<p class="error">${Charts.esc(e.message)}</p>`;
    }
  }

  function bindForm() {
    const update = debounce(refreshRisk, 250);
    const outputs = { age: "age-out", avg_glucose_level: "glucose-out", bmi: "bmi-out" };
    document.querySelectorAll("#patient-form input, #patient-form select").forEach(el => {
      el.addEventListener("input", () => {
        if (outputs[el.id]) $(outputs[el.id]).textContent = el.id === "bmi" ? Number(el.value).toFixed(1) : el.value;
        if (el.id === "bmi-unknown") $("bmi").disabled = el.checked;
        update();
      });
    });
    $("patient-form").addEventListener("submit", e => e.preventDefault());
    $("whatif-var").addEventListener("change", refreshWhatIf);
  }

  // ----------------------------------------------------------------- batch
  const REQUIRED = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
                    "Residence_type", "avg_glucose_level", "bmi", "smoking_status"];
  let batchRows = [], batchResult = null;

  function parseCsv(text) {
    const rows = []; let row = [], cell = "", inQ = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (inQ) {
        if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (c === '"') inQ = false;
        else cell += c;
      } else if (c === '"') inQ = true;
      else if (c === ",") { row.push(cell); cell = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(cell); cell = "";
        if (row.some(v => v.trim() !== "")) rows.push(row);
        row = [];
      } else cell += c;
    }
    row.push(cell);
    if (row.some(v => v.trim() !== "")) rows.push(row);
    return rows;
  }

  function toRecords(rows) {
    const head = rows[0].map(h => h.trim());
    const missing = REQUIRED.filter(c => !head.includes(c));
    if (missing.length) throw new Error(`Missing column(s): ${missing.join(", ")}`);
    const idx = Object.fromEntries(REQUIRED.map(c => [c, head.indexOf(c)]));
    const num = v => (v === undefined || v.trim() === "" || v.trim().toUpperCase() === "N/A" ? null : Number(v));
    return rows.slice(1).map(r => ({
      gender: r[idx.gender].trim(), age: num(r[idx.age]),
      hypertension: num(r[idx.hypertension]), heart_disease: num(r[idx.heart_disease]),
      ever_married: r[idx.ever_married].trim(), work_type: r[idx.work_type].trim(),
      Residence_type: r[idx.Residence_type].trim(), avg_glucose_level: num(r[idx.avg_glucose_level]),
      bmi: num(r[idx.bmi]), smoking_status: r[idx.smoking_status].trim(),
    }));
  }

  function toCsv(records) {
    const cols = Object.keys(records[0]);
    const q = v => { const s = v === null || v === undefined ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
    return [cols.join(","), ...records.map(r => cols.map(c => q(r[c])).join(","))].join("\n");
  }

  function download(name, text) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    a.download = name;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function bindBatch() {
    $("csv-file").addEventListener("change", async e => {
      const f = e.target.files[0];
      $("btn-download").hidden = true;
      $("batch-table").hidden = true;
      $("btn-score").disabled = true;
      if (!f) return;
      try {
        const rows = parseCsv(await f.text());
        if (rows.length < 2) throw new Error("The file has no data rows.");
        batchRows = toRecords(rows);
        if (batchRows.length > 500) throw new Error(`${batchRows.length} rows found, the limit is 500.`);
        $("batch-msg").textContent = `${batchRows.length} rows ready.`;
        $("btn-score").disabled = false;
      } catch (err) {
        $("batch-msg").textContent = err.message;
      }
    });

    $("btn-score").addEventListener("click", async () => {
      $("batch-msg").textContent = "Scoring...";
      try {
        const out = await Api.batch(batchRows);
        batchResult = batchRows.map((r, i) => ({ ...r, probability: out.results[i].probability, risk_band: out.results[i].risk_band }))
          .sort((a, b) => b.probability - a.probability);
        renderBatch();
        $("batch-msg").textContent = `${out.count} patients scored, highest risk first.`;
        $("btn-download").hidden = false;
      } catch (err) {
        $("batch-msg").textContent = err.message;
      }
    });

    $("btn-download").addEventListener("click", () => download("stroke_scores.csv", toCsv(batchResult)));
    $("btn-sample").addEventListener("click", () => download("sample_patients.csv", [
      REQUIRED.join(","),
      "Male,67,1,0,Yes,Private,Urban,228.69,36.6,formerly smoked",
      "Female,49,0,0,Yes,Private,Urban,171.23,34.4,smokes",
      "Female,34,0,0,No,Govt_job,Rural,83.4,,never smoked",
    ].join("\n")));
  }

  function renderBatch() {
    const t = $("batch-table");
    const cols = [...REQUIRED, "probability", "risk_band"];
    const cell = (c, v) => (c === "probability" ? pct(v) : v === null ? "" : Charts.esc(v));
    t.innerHTML = `<thead><tr>${cols.map(c => `<th>${Charts.esc(pretty(c))}</th>`).join("")}</tr></thead>
      <tbody>${batchResult.map(r => `<tr class="row-${r.risk_band}">${cols.map(c => `<td>${cell(c, r[c])}</td>`).join("")}</tr>`).join("")}</tbody>`;
    t.hidden = false;
  }

  // ----------------------------------------------------------- model tab
  async function loadFigures(root) {
    await Promise.all([...root.querySelectorAll("img[data-fig]")].map(async img => {
      try { img.src = await Api.figureUrl(img.dataset.fig); }
      catch (_) {
        img.removeAttribute("src");
        img.alt = "";
        img.insertAdjacentHTML("afterend", `<p class="muted small">Not available yet. Run the notebook first.</p>`);
        img.remove();
      }
    }));
  }

  const fmt = v => (typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(3)) : v ?? "");

  async function loadModelTab() {
    try {
      const info = await Api.modelInfo();
      $("model-line").textContent = `${info.model}, decision threshold ${info.threshold.toFixed(2)}`;
      $("model-metrics").innerHTML = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"].map(k =>
        `<div class="metric"><span class="metric-label">${k}</span><span class="metric-value">${info.test_metrics[k].toFixed(3)}</span></div>`).join("");
    } catch (e) { $("model-line").textContent = e.message; }

    try {
      const rows = await Api.comparison();
      const cols = ["CV ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "TN", "FP", "FN", "TP"];
      $("cmp-table").innerHTML = `<thead><tr><th>Model</th>${cols.map(c => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>${rows.map(r => `<tr><td>${Charts.esc(r.model)}</td>${cols.map(c => `<td>${fmt(r[c])}</td>`).join("")}</tr>`).join("")}</tbody>`;
    } catch (e) { $("cmp-msg").textContent = e.message; }
    loadFigures($("tab-model"));
  }

  // --------------------------------------------------------- factors tab
  async function loadFactorsTab() {
    loadFigures($("tab-factors"));
    try { $("rules").textContent = await Api.rules(); }
    catch (_) { $("rules").textContent = "Not available yet. Run the notebook first."; }
  }

  // ------------------------------------------------------------ data tab
  function niceGroup(label, feature) {
    if (feature === "hypertension" || feature === "heart_disease") return label === "1" ? "Yes" : "No";
    if (!/^[\(\[]/.test(label)) return label;
    const digits = feature === "bmi" ? 1 : 0;
    return label.replace(/-?\d+\.?\d*/g, n => String(Math.max(0, Number(Number(n).toFixed(digits)))));
  }

  async function loadDataTab() {
    const feature = $("data-feature").value;
    const numeric = ["age", "avg_glucose_level", "bmi"].includes(feature);
    $("bins-wrap").hidden = !numeric;
    try {
      const rows = await Api.strokeRate(feature, numeric ? $("data-bins").value : 8);
      Charts.hbars($("data-chart"), rows.map(r => ({ label: niceGroup(r.group, feature), value: r.stroke_rate_pct })),
        { format: v => `${v.toFixed(1)}%`, caption: "% of patients with a stroke" });
      $("data-table").innerHTML = `<thead><tr><th>Group</th><th>Stroke rate</th><th>Stroke cases</th><th>Patients</th></tr></thead>
        <tbody>${rows.map(r => `<tr><td>${Charts.esc(niceGroup(r.group, feature))}</td><td>${r.stroke_rate_pct.toFixed(1)}%</td><td>${r.stroke_cases}</td><td>${r.patients}</td></tr>`).join("")}</tbody>`;
    } catch (e) {
      $("data-chart").innerHTML = `<p class="error">${Charts.esc(e.message)}</p>`;
    }
  }

  // ------------------------------------------------------------- settings
  function bindSettings() {
    const dlg = $("settings-dialog");
    $("btn-settings").addEventListener("click", () => {
      const s = Api.settings();
      $("set-base").value = s.base;
      $("set-key").value = s.key;
      dlg.showModal();
    });
    $("settings-form").addEventListener("submit", async e => {
      if (e.submitter && e.submitter.value === "save") {
        Api.saveSettings($("set-base").value || APP_CONFIG.API_BASE, $("set-key").value);
        Api.clearFigureCache();
        loaded.clear();
        await start();
      }
    });
  }

  // ----------------------------------------------------------------- start
  async function start() {
    if (await checkApi()) {
      refreshRisk();
      const active = document.querySelector(".tab.active").dataset.tab;
      if (active !== "risk") loadTab(active);
    }
  }

  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => openTab(t.dataset.tab)));
  $("data-feature").addEventListener("change", loadDataTab);
  $("data-bins").addEventListener("input", debounce(loadDataTab, 200));
  bindForm();
  bindBatch();
  bindSettings();
  start();
  setInterval(() => { if (!online) start(); }, 5000);   // reconnect automatically when the backend comes up
})();
