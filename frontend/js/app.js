// UI logic for the stroke pre-screening frontend. Talks to the backend only through Api (api.js).
(() => {
  const $ = id => document.getElementById(id);
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const pretty = s => String(s).replace(/_/g, " ");
  const pct = v => `${(v * 100).toFixed(1)}%`;
  const fmtAge = v => (Number.isInteger(Number(v)) ? String(Number(v)) : Number(v).toFixed(1));

  let online = false;
  const loaded = new Set();      // tabs whose static/baseline backend data has already been fetched
  let riskSeq = 0, whatifSeq = 0;

  let rawCsvText = null;
  let rawCsvFilename = null;
  let csvAnalysis = null;
  let activePatientIdx = null;
  let patientDirty = false;
  let batchFilter = "ALL";
  let batchQuery = "";
  let baselineMetrics = null;

  const DEMO_TEST_CSV = [
    "id,gender,age,hypertension,heart_disease,ever_married,work_type,Residence_type,avg_glucose_level,bmi,smoking_status,stroke",
    "9046,Male,67,0,1,Yes,Private,Urban,228.69,36.6,formerly smoked,1",
    "51676,Female,61,0,0,Yes,Self-employed,Rural,202.21,N/A,never smoked,1",
    "31112,Male,80,0,1,Yes,Private,Rural,105.92,32.5,never smoked,1",
    "60182,Female,49,0,0,Yes,Private,Urban,171.23,34.4,smokes,1",
    "1665,Female,79,1,0,Yes,Self-employed,Rural,174.12,24,never smoked,1",
    "56669,Male,81,0,0,Yes,Private,Urban,186.21,29,formerly smoked,1",
    "53882,Male,74,1,1,Yes,Private,Rural,70.09,27.4,never smoked,0",
    "10434,Female,69,0,0,No,Private,Urban,94.39,22.8,never smoked,0",
    "30468,Male,59,1,0,Yes,Private,Urban,76.15,28.4,Unknown,0",
    "16523,Female,32,0,0,Yes,Private,Rural,78.5,24.1,never smoked,0",
    "44212,Female,21,0,0,No,Private,Urban,88.2,21.5,never smoked,0",
    "51011,Male,44,0,0,Yes,Govt_job,Rural,95.4,26.8,formerly smoked,0",
  ].join("\n");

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
  function setSliderValue(id, val, outId, formatter) {
    const el = $(id);
    const num = Number(val);
    if (num < Number(el.min)) el.min = String(num);
    if (num > Number(el.max)) el.max = String(num);
    el.value = String(num);
    if (outId) $(outId).textContent = formatter ? formatter(num) : String(num);
  }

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

  function updateActualOutcomeBadge() {
    const badge = $("actual-outcome");
    if (!csvAnalysis || activePatientIdx === null || patientDirty) {
      badge.hidden = true;
      return;
    }
    const r = csvAnalysis.results[activePatientIdx];
    if (!r || r.actual_stroke === null || r.actual_stroke === undefined) {
      badge.hidden = true;
      return;
    }
    const hadStroke = r.actual_stroke === 1;
    badge.textContent = hadStroke ? "Actual CSV label: Stroke (1)" : "Actual CSV label: No stroke (0)";
    badge.className = `pill ${r.correct ? "pill-on" : "pill-off"}`;
    badge.hidden = false;
  }

  async function refreshRisk() {
    if (!online) return;
    const seq = ++riskSeq;
    const patient = readPatient();
    updateActualOutcomeBadge();
    try {
      const res = await Api.explain(patient);
      if (seq !== riskSeq) return;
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

  function loadPatientIntoRiskTab(r, idx = null, switchTab = true) {
    activePatientIdx = idx;
    patientDirty = false;
    if (idx !== null && $("csv-patient-select").options[idx]) {
      $("csv-patient-select").value = String(idx);
    }

    $("gender").value = r.gender;
    setSliderValue("age", r.age, "age-out", fmtAge);
    $("hypertension").value = String(r.hypertension);
    $("heart_disease").value = String(r.heart_disease);
    $("ever_married").value = r.ever_married;
    $("Residence_type").value = r.Residence_type;
    $("work_type").value = r.work_type;
    setSliderValue("avg_glucose_level", r.avg_glucose_level, "glucose-out", v => Number(v).toFixed(1));

    const bmiMissing = r.bmi === null || r.bmi === undefined;
    $("bmi-unknown").checked = bmiMissing;
    $("bmi").disabled = bmiMissing;
    if (!bmiMissing) {
      setSliderValue("bmi", r.bmi, "bmi-out", v => Number(v).toFixed(1));
    }

    $("smoking_status").value = r.smoking_status;
    if (switchTab) openTab("risk");
    refreshRisk();
  }

  function bindForm() {
    const update = debounce(refreshRisk, 250);
    const outputs = {
      age: v => fmtAge(v),
      avg_glucose_level: v => Number(v).toFixed(1),
      bmi: v => Number(v).toFixed(1),
    };
    const outIds = { age: "age-out", avg_glucose_level: "glucose-out", bmi: "bmi-out" };

    document.querySelectorAll("#patient-form input, #patient-form select").forEach(el => {
      if (el.id === "csv-patient-select") return;
      el.addEventListener("input", () => {
        patientDirty = true;
        if (outIds[el.id]) $(outIds[el.id]).textContent = outputs[el.id](el.value);
        if (el.id === "bmi-unknown") $("bmi").disabled = el.checked;
        update();
      });
    });
    $("patient-form").addEventListener("submit", e => e.preventDefault());
    $("whatif-var").addEventListener("change", refreshWhatIf);

    $("csv-patient-select").addEventListener("change", e => {
      if (!csvAnalysis) return;
      const idx = Number(e.target.value);
      if (csvAnalysis.results[idx]) loadPatientIntoRiskTab(csvAnalysis.results[idx], idx, false);
    });
    $("btn-prev-patient").addEventListener("click", () => {
      if (!csvAnalysis || !csvAnalysis.results.length) return;
      const next = activePatientIdx > 0 ? activePatientIdx - 1 : 0;
      loadPatientIntoRiskTab(csvAnalysis.results[next], next, false);
    });
    $("btn-next-patient").addEventListener("click", () => {
      if (!csvAnalysis || !csvAnalysis.results.length) return;
      const next = activePatientIdx < csvAnalysis.results.length - 1 ? activePatientIdx + 1 : csvAnalysis.results.length - 1;
      loadPatientIntoRiskTab(csvAnalysis.results[next], next, false);
    });
  }

  // ----------------------------------------------------------------- batch / full CSV pipeline
  const REQUIRED = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type",
                    "Residence_type", "avg_glucose_level", "bmi", "smoking_status"];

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

  async function runCsvAnalysis() {
    if (!rawCsvText) return;
    if (!online) {
      $("batch-msg").textContent = "Backend is offline. Start uvicorn backend.main:app --port 8000 first.";
      return;
    }
    $("batch-msg").textContent = `Running full ML pipeline on ${rawCsvFilename || "uploaded CSV"} (large files may take a few seconds)...`;
    $("btn-score").disabled = true;
    try {
      csvAnalysis = await Api.analyzeCsv(rawCsvText, rawCsvFilename);
      batchFilter = "ALL";
      batchQuery = "";
      $("batch-search").value = "";
      document.querySelectorAll("#batch-filters .filter-pill").forEach(b => {
        b.classList.toggle("active", b.dataset.filter === "ALL");
      });

      syncWholeAppToCsv();

      const s = csvAnalysis.summary;
      const skipNote = s.skipped_rows ? ` (${s.skipped_rows} invalid row(s) skipped)` : "";
      $("batch-msg").textContent = `${s.valid_rows} patients analyzed across all tabs${skipNote}, highest risk first.`;
      $("btn-download").hidden = false;
      $("btn-score").disabled = false;
    } catch (err) {
      $("batch-msg").textContent = err.message;
      $("btn-score").disabled = false;
    }
  }

  async function handleCsvFile(file) {
    if (!file) return;
    rawCsvFilename = file.name;
    rawCsvText = await file.text();
    $("btn-score").disabled = false;
    await runCsvAnalysis();
  }

  function syncWholeAppToCsv() {
    if (!csvAnalysis) return;
    const { summary, results, evaluation } = csvAnalysis;

    // 1. Global context banner
    const parts = [
      `<strong>${Charts.esc(summary.filename || "uploaded.csv")}</strong>`,
      `${summary.valid_rows} patients`,
    ];
    if (summary.has_ground_truth) {
      parts.push(`${summary.actual_stroke_cases} actual strokes`);
      parts.push(`Accuracy ${pct(evaluation.metrics.Accuracy)}`);
      parts.push(`Recall ${pct(evaluation.metrics.Recall)}`);
    } else {
      parts.push(`${summary.risk_counts.HIGH} high risk`);
      parts.push(`Avg score ${pct(summary.avg_probability)}`);
    }
    $("csv-context-text").innerHTML = parts.join(" &middot; ");
    $("csv-context").hidden = false;

    // 2. Batch tab
    renderBatch();

    // 3. Model tab (live test evaluation)
    renderModelCsvSection();

    // 4. Risk factors tab (live cohort SHAP)
    renderFactorsCsvSection();

    // 5. Data explorer tab (auto-switch to uploaded CSV)
    const uploadedOpt = $("data-source").querySelector('option[value="uploaded"]');
    uploadedOpt.disabled = false;
    uploadedOpt.textContent = `Uploaded CSV (${summary.filename || "test.csv"})`;
    $("data-source").value = "uploaded";
    loadDataTab();

    // 6. Risk check tab (populate patient selector with top 500 + load highest-risk patient)
    const sel = $("csv-patient-select");
    sel.innerHTML = results.slice(0, 500).map((r, i) => {
      const idTag = r.id ? `ID ${r.id}` : `Row ${r.row_index}`;
      const gtTag = r.actual_stroke !== null && r.actual_stroke !== undefined ? ` · actual:${r.actual_stroke}` : "";
      return `<option value="${i}">#${i + 1} (${idTag}) · age ${fmtAge(r.age)} · ${pct(r.probability)} ${r.risk_band}${gtTag}</option>`;
    }).join("");
    $("csv-patient-bar").hidden = false;
    if (results.length) {
      loadPatientIntoRiskTab(results[0], 0, false);
    }
  }

  function clearCsvAnalysis() {
    rawCsvText = null;
    rawCsvFilename = null;
    csvAnalysis = null;
    activePatientIdx = null;
    patientDirty = false;

    $("csv-file").value = "";
    $("csv-context").hidden = true;
    $("csv-patient-bar").hidden = true;
    $("actual-outcome").hidden = true;
    $("btn-score").disabled = true;
    $("btn-download").hidden = true;
    $("batch-summary").hidden = true;
    $("batch-table").hidden = true;
    $("batch-msg").textContent = "";
    $("model-csv-section").hidden = true;
    $("factors-csv-section").hidden = true;

    const uploadedOpt = $("data-source").querySelector('option[value="uploaded"]');
    uploadedOpt.disabled = true;
    uploadedOpt.textContent = "Uploaded test CSV (none)";
    $("data-source").value = "training";
    if (loaded.has("data")) loadDataTab();
  }

  function bindBatch() {
    const fileInput = $("csv-file");
    const dropzone = $("csv-dropzone");

    fileInput.addEventListener("change", e => handleCsvFile(e.target.files[0]));

    ["dragenter", "dragover"].forEach(ev => dropzone.addEventListener(ev, e => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    }));
    ["dragleave", "drop"].forEach(ev => dropzone.addEventListener(ev, e => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    }));
    dropzone.addEventListener("drop", e => {
      const file = e.dataTransfer && e.dataTransfer.files[0];
      if (file) handleCsvFile(file);
    });

    $("btn-quick-upload").addEventListener("click", () => {
      openTab("batch");
      fileInput.click();
    });

    $("btn-score").addEventListener("click", runCsvAnalysis);

    $("btn-demo-csv").addEventListener("click", async () => {
      rawCsvFilename = "demo_test_cohort.csv";
      rawCsvText = DEMO_TEST_CSV;
      $("btn-score").disabled = false;
      await runCsvAnalysis();
    });

    $("btn-download").addEventListener("click", () => {
      if (csvAnalysis && csvAnalysis.results.length) {
        download("stroke_scores.csv", toCsv(csvAnalysis.results));
      }
    });

    $("btn-sample").addEventListener("click", () => download("sample_patients.csv", DEMO_TEST_CSV));

    $("batch-filters").addEventListener("click", e => {
      const btn = e.target.closest(".filter-pill");
      if (!btn) return;
      batchFilter = btn.dataset.filter;
      document.querySelectorAll("#batch-filters .filter-pill").forEach(b => b.classList.toggle("active", b === btn));
      renderBatchTable();
    });
    $("batch-search").addEventListener("input", debounce(e => {
      batchQuery = e.target.value.trim().toLowerCase();
      renderBatchTable();
    }, 150));

    $("btn-ctx-risk").addEventListener("click", () => openTab("risk"));
    $("btn-ctx-model").addEventListener("click", () => openTab("model"));
    $("btn-ctx-clear").addEventListener("click", clearCsvAnalysis);
  }

  function renderBatchSummary() {
    const { summary, evaluation } = csvAnalysis;
    const total = summary.valid_rows || 1;
    const counts = summary.risk_counts;

    let metricsHtml = `
      <div class="metric"><span class="metric-label">Scored</span><span class="metric-value">${summary.valid_rows}</span></div>
      <div class="metric"><span class="metric-label">High risk</span><span class="metric-value" style="color:var(--high)">${counts.HIGH}</span></div>
      <div class="metric"><span class="metric-label">Medium risk</span><span class="metric-value" style="color:var(--mid)">${counts.MEDIUM}</span></div>
      <div class="metric"><span class="metric-label">Low risk</span><span class="metric-value" style="color:var(--low)">${counts.LOW}</span></div>
      <div class="metric"><span class="metric-label">Avg score</span><span class="metric-value">${pct(summary.avg_probability)}</span></div>
    `;
    if (summary.has_ground_truth && evaluation) {
      metricsHtml += `
        <div class="metric"><span class="metric-label">Actual strokes</span><span class="metric-value">${summary.actual_stroke_cases}</span></div>
        <div class="metric"><span class="metric-label">Test accuracy</span><span class="metric-value">${pct(evaluation.metrics.Accuracy)}</span></div>
        <div class="metric"><span class="metric-label">Test recall</span><span class="metric-value">${pct(evaluation.metrics.Recall)}</span></div>
      `;
    }
    $("batch-metrics").innerHTML = metricsHtml;

    Charts.hbars($("batch-chart"), [
      { label: "HIGH risk", value: (counts.HIGH / total) * 100 },
      { label: "MEDIUM risk", value: (counts.MEDIUM / total) * 100 },
      { label: "LOW risk", value: (counts.LOW / total) * 100 },
    ], { format: v => `${v.toFixed(1)}%`, caption: "% of uploaded patients by risk band" });

    $("filter-mismatch").hidden = !summary.has_ground_truth;
    $("batch-summary").hidden = false;
  }

  function renderBatchTable() {
    if (!csvAnalysis) return;
    const { summary, results } = csvAnalysis;
    const hasGt = summary.has_ground_truth;
    const hasId = results.some(r => r.id !== null && r.id !== undefined);

    const indexed = results.map((r, i) => ({ r, i })).filter(({ r }) => {
      if (batchFilter === "MISMATCH") {
        if (r.correct !== false) return false;
      } else if (batchFilter !== "ALL" && r.risk_band !== batchFilter) {
        return false;
      }
      if (batchQuery) {
        const hay = `${r.id ?? ""} ${r.row_index} ${r.gender} ${r.work_type} ${r.smoking_status} ${r.risk_band}`.toLowerCase();
        if (!hay.includes(batchQuery)) return false;
      }
      return true;
    });

    const cols = [
      ...(hasId ? ["id"] : ["row_index"]),
      ...REQUIRED,
      ...(hasGt ? ["actual_stroke"] : []),
      "probability",
      "risk_band",
    ];
    const cell = (c, v) => {
      if (c === "probability") return pct(v);
      if (c === "actual_stroke") return v === 1 ? "Stroke (1)" : v === 0 ? "No (0)" : "";
      return v === null || v === undefined ? "" : Charts.esc(v);
    };

    const t = $("batch-table");
    t.innerHTML = `<thead><tr>${cols.map(c => `<th>${Charts.esc(pretty(c === "row_index" ? "row" : c))}</th>`).join("")}</tr></thead>
      <tbody>${indexed.slice(0, 500).map(({ r, i }) =>
        `<tr class="row-${r.risk_band}" data-idx="${i}" style="cursor:pointer" title="Click to inspect in Risk check">${cols.map(c => `<td>${cell(c, r[c])}</td>`).join("")}</tr>`
      ).join("")}</tbody>`;

    t.querySelectorAll("tbody tr").forEach(tr => {
      tr.addEventListener("click", () => {
        const idx = Number(tr.dataset.idx);
        loadPatientIntoRiskTab(csvAnalysis.results[idx], idx, true);
      });
    });
    t.hidden = false;
  }

  function renderBatch() {
    renderBatchSummary();
    renderBatchTable();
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

  function renderModelCsvSection() {
    const sec = $("model-csv-section");
    if (!csvAnalysis) { sec.hidden = true; return; }
    const { summary, evaluation, results } = csvAnalysis;
    sec.hidden = false;

    if (summary.has_ground_truth && evaluation) {
      $("model-csv-subtitle").textContent = `${summary.filename || "Uploaded CSV"} · ${summary.valid_rows} rows · ${summary.actual_stroke_cases} actual strokes`;
      const keys = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"];
      $("model-csv-metrics").innerHTML = keys.map(k => {
        const v = evaluation.metrics[k];
        const base = baselineMetrics ? baselineMetrics[k] : null;
        let deltaHtml = "";
        if (v !== null && v !== undefined && typeof base === "number") {
          const d = v - base;
          const sign = d >= 0 ? "+" : "";
          deltaHtml = `<span class="delta ${d >= 0 ? "delta-pos" : "delta-neg"}">${sign}${d.toFixed(3)} vs benchmark</span>`;
        }
        return `<div class="metric"><span class="metric-label">${k}</span><span class="metric-value">${v === null || v === undefined ? "N/A" : v.toFixed(3)}</span>${deltaHtml}</div>`;
      }).join("") + `<div class="metric"><span class="metric-label">Threshold</span><span class="metric-value">${summary.threshold.toFixed(2)}</span></div>`;

      $("model-csv-eval-grid").hidden = false;
      $("model-csv-dist-wrap").hidden = true;
      Charts.confusionMatrix($("csv-cm"), evaluation.confusion_matrix);
      Charts.rocCurve($("csv-roc-chart"), evaluation.roc_curve, { auc: evaluation.metrics["ROC-AUC"] });
      Charts.thresholdCurve($("csv-thr-chart"), evaluation.threshold_sweep, { threshold: summary.threshold });
    } else {
      $("model-csv-subtitle").textContent = `${summary.filename || "Uploaded CSV"} · ${summary.valid_rows} rows (no ground-truth stroke column)`;
      $("model-csv-metrics").innerHTML = `
        <div class="metric"><span class="metric-label">Scored</span><span class="metric-value">${summary.valid_rows}</span></div>
        <div class="metric"><span class="metric-label">Flagged HIGH</span><span class="metric-value" style="color:var(--high)">${summary.risk_counts.HIGH}</span></div>
        <div class="metric"><span class="metric-label">Avg score</span><span class="metric-value">${pct(summary.avg_probability)}</span></div>
        <div class="metric"><span class="metric-label">Median score</span><span class="metric-value">${pct(summary.median_probability)}</span></div>
        <div class="metric"><span class="metric-label">Max score</span><span class="metric-value">${pct(summary.max_probability)}</span></div>
      `;
      $("model-csv-eval-grid").hidden = true;
      $("model-csv-dist-wrap").hidden = false;

      const bins = [
        { label: "0–20%", lo: 0, hi: 0.2 },
        { label: "20–40%", lo: 0.2, hi: 0.4 },
        { label: "40–60%", lo: 0.4, hi: 0.6 },
        { label: "60–80%", lo: 0.6, hi: 0.8 },
        { label: "80–100%", lo: 0.8, hi: 1.01 },
      ];
      const dist = bins.map(b => ({
        label: b.label,
        value: results.filter(r => r.probability >= b.lo && r.probability < b.hi).length,
      }));
      Charts.hbars($("csv-dist-chart"), dist, { format: v => `${Math.round(v)}`, caption: "patients per score bucket" });
    }
  }

  async function loadModelTab() {
    try {
      const info = await Api.modelInfo();
      baselineMetrics = info.test_metrics;
      $("model-line").textContent = `${info.model}, decision threshold ${info.threshold.toFixed(2)}`;
      $("model-metrics").innerHTML = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"].map(k =>
        `<div class="metric"><span class="metric-label">${k}</span><span class="metric-value">${info.test_metrics[k].toFixed(3)}</span></div>`).join("");
      if (csvAnalysis) renderModelCsvSection();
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
  function renderFactorsCsvSection() {
    const sec = $("factors-csv-section");
    if (!csvAnalysis) { sec.hidden = true; return; }
    sec.hidden = false;
    const { summary, global_shap, shap_available } = csvAnalysis;
    $("factors-csv-subtitle").textContent = `${summary.filename || "Uploaded CSV"} · ${summary.valid_rows} patients`;

    if (!shap_available || !global_shap.length) {
      $("csv-shap-abs-chart").innerHTML = '<p class="muted small">Cohort SHAP is not available on this server.</p>';
      $("csv-shap-dir-chart").innerHTML = "";
      return;
    }

    Charts.hbars($("csv-shap-abs-chart"),
      global_shap.slice(0, 10).map(item => ({ label: pretty(item.feature), value: item.mean_abs_shap })),
      { format: v => v.toFixed(3), caption: "mean |SHAP| across uploaded patients" });

    const dirItems = [...global_shap]
      .sort((a, b) => Math.abs(b.mean_shap) - Math.abs(a.mean_shap))
      .slice(0, 10)
      .map(item => ({ label: pretty(item.feature), value: item.mean_shap }));

    Charts.hbars($("csv-shap-dir-chart"), dirItems,
      { diverging: true, format: v => (v > 0 ? "+" : "") + v.toFixed(3), caption: "mean signed SHAP effect" });
  }

  async function loadFactorsTab() {
    if (csvAnalysis) renderFactorsCsvSection();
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

  function computeUploadedFeatureStats(results, feature, bins, hasGroundTruth) {
    const numeric = ["age", "avg_glucose_level", "bmi"].includes(feature);
    const groups = new Map();

    if (numeric) {
      let min = Infinity;
      let max = -Infinity;
      let count = 0;
      for (let i = 0; i < results.length; i++) {
        const v = results[i][feature];
        if (v !== null && v !== undefined && !Number.isNaN(v)) {
          if (v < min) min = v;
          if (v > max) max = v;
          count += 1;
        }
      }
      if (!count) return [];
      const span = max - min || 1;
      const step = span / bins;
      const digits = feature === "bmi" ? 1 : 0;
      const bucketNames = [];
      for (let i = 0; i < bins; i++) {
        const lo = min + i * step;
        const hi = i === bins - 1 ? max : min + (i + 1) * step;
        const label = `${lo.toFixed(digits)} – ${hi.toFixed(digits)}`;
        bucketNames.push(label);
        groups.set(label, { patients: 0, cases: 0, sumProb: 0 });
      }
      results.forEach(r => {
        const v = r[feature];
        if (v === null || v === undefined || Number.isNaN(v)) return;
        let bi = Math.floor((v - min) / step);
        if (bi >= bins) bi = bins - 1;
        if (bi < 0) bi = 0;
        const g = groups.get(bucketNames[bi]);
        g.patients += 1;
        g.sumProb += r.probability;
        g.cases += hasGroundTruth ? (r.actual_stroke || 0) : (r.risk_band === "HIGH" ? 1 : 0);
      });
      return bucketNames
        .map(label => ({ label, ...groups.get(label) }))
        .filter(g => g.patients > 0)
        .map(g => ({
          group: g.label,
          rate_pct: (g.cases / g.patients) * 100,
          cases: g.cases,
          patients: g.patients,
          avg_prob_pct: (g.sumProb / g.patients) * 100,
        }));
    }

    results.forEach(r => {
      const key = String(r[feature]);
      if (!groups.has(key)) groups.set(key, { patients: 0, cases: 0, sumProb: 0 });
      const g = groups.get(key);
      g.patients += 1;
      g.sumProb += r.probability;
      g.cases += hasGroundTruth ? (r.actual_stroke || 0) : (r.risk_band === "HIGH" ? 1 : 0);
    });
    return [...groups.keys()].sort().map(key => {
      const g = groups.get(key);
      return {
        group: key,
        rate_pct: (g.cases / g.patients) * 100,
        cases: g.cases,
        patients: g.patients,
        avg_prob_pct: (g.sumProb / g.patients) * 100,
      };
    });
  }

  async function loadDataTab() {
    const feature = $("data-feature").value;
    const numeric = ["age", "avg_glucose_level", "bmi"].includes(feature);
    const bins = Number($("data-bins").value);
    $("bins-wrap").hidden = !numeric;

    const useUploaded = $("data-source").value === "uploaded" && csvAnalysis;
    if (useUploaded) {
      const hasGt = csvAnalysis.summary.has_ground_truth;
      $("data-title").textContent = hasGt ? "Stroke rate by feature (uploaded CSV)" : "Predicted high-risk rate by feature (uploaded CSV)";
      $("data-subtitle").textContent = `${csvAnalysis.summary.filename || "Uploaded CSV"} · ${csvAnalysis.summary.valid_rows} patients`;
      const rows = computeUploadedFeatureStats(csvAnalysis.results, feature, bins, hasGt);
      const caption = hasGt ? "% of uploaded patients with stroke" : "% of uploaded patients flagged HIGH risk";
      Charts.hbars($("data-chart"),
        rows.map(r => ({ label: niceGroup(r.group, feature), value: r.rate_pct })),
        { format: v => `${v.toFixed(1)}%`, caption });
      const caseCol = hasGt ? "Stroke cases" : "High-risk cases";
      const rateCol = hasGt ? "Stroke rate" : "High-risk rate";
      $("data-table").innerHTML = `<thead><tr><th>Group</th><th>${rateCol}</th><th>Avg model score</th><th>${caseCol}</th><th>Patients</th></tr></thead>
        <tbody>${rows.map(r => `<tr><td>${Charts.esc(niceGroup(r.group, feature))}</td><td>${r.rate_pct.toFixed(1)}%</td><td>${r.avg_prob_pct.toFixed(1)}%</td><td>${r.cases}</td><td>${r.patients}</td></tr>`).join("")}</tbody>`;
      return;
    }

    $("data-title").textContent = "Stroke rate by feature";
    $("data-subtitle").textContent = "Original Kaggle training dataset";
    try {
      const rows = await Api.strokeRate(feature, numeric ? bins : 8);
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
      if (!baselineMetrics) {
        Api.modelInfo().then(info => {
          baselineMetrics = info.test_metrics;
          if (csvAnalysis) renderModelCsvSection();
        }).catch(() => {});
      }
      refreshRisk();
      const active = document.querySelector(".tab.active").dataset.tab;
      if (active !== "risk") loadTab(active);
    }
  }

  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => openTab(t.dataset.tab)));
  $("data-source").addEventListener("change", loadDataTab);
  $("data-feature").addEventListener("change", loadDataTab);
  $("data-bins").addEventListener("input", debounce(loadDataTab, 200));
  bindForm();
  bindBatch();
  bindSettings();
  start();
  setInterval(() => { if (!online) start(); }, 5000);
})();
