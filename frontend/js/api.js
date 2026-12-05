// Thin wrapper around fetch for the stroke API.
const Api = (() => {
  class ApiError extends Error {}

  const settings = () => ({
    base: (localStorage.getItem("apiBase") || APP_CONFIG.API_BASE).replace(/\/+$/, ""),
    key: localStorage.getItem("apiKey") ?? APP_CONFIG.API_KEY,
  });

  function saveSettings(base, key) {
    localStorage.setItem("apiBase", base.trim());
    localStorage.setItem("apiKey", key.trim());
  }

  async function request(method, path, { json, params, as = "json" } = {}) {
    const { base, key } = settings();
    const url = new URL(base + path);
    if (params) Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
    const headers = {};
    if (json !== undefined) headers["Content-Type"] = "application/json";
    if (key) headers["X-API-Key"] = key;

    let res;
    try {
      res = await fetch(url, { method, headers, body: json !== undefined ? JSON.stringify(json) : undefined });
    } catch (e) {
      throw new ApiError(`Cannot reach the API at ${base}. Is the backend running?`);
    }
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        detail = body.detail ?? detail;
        if (Array.isArray(detail)) {
          detail = detail.map(d => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
        }
      } catch (_) { /* body was not JSON */ }
      throw new ApiError(`${res.status}: ${detail}`);
    }
    if (as === "text") return res.text();
    if (as === "blob") return res.blob();
    return res.json();
  }

  const figureCache = new Map();

  return {
    ApiError,
    settings,
    saveSettings,
    health: () => request("GET", "/health"),
    modelInfo: () => request("GET", "/api/v1/model/info"),
    comparison: () => request("GET", "/api/v1/model/comparison"),
    predict: p => request("POST", "/api/v1/predict", { json: p }),
    explain: p => request("POST", "/api/v1/explain", { json: p }),
    batch: patients => request("POST", "/api/v1/predict/batch", { json: { patients } }),
    analyzeCsv: (csv_text, filename) => request("POST", "/api/v1/analyze/csv", { json: { csv_text, filename } }),
    whatif: (patient, variable) => request("POST", "/api/v1/whatif", { json: { patient, variable } }),
    strokeRate: (feature, bins) => request("GET", "/api/v1/data/stroke-rate", { params: { feature, bins } }),
    rules: () => request("GET", "/api/v1/rules", { as: "text" }),
    // figures are fetched as blobs so the API key header can be sent
    async figureUrl(name) {
      if (figureCache.has(name)) return figureCache.get(name);
      const blob = await request("GET", `/api/v1/figures/${name}`, { as: "blob" });
      const url = URL.createObjectURL(blob);
      figureCache.set(name, url);
      return url;
    },
    clearFigureCache() { figureCache.clear(); },
  };
})();
