// Default backend address. Auto-uses same origin when served by FastAPI on port 8000,
// and falls back to http://localhost:8000 when opened from a separate static server.
const _sameOrigin = window.location.protocol.startsWith("http") && window.location.port === "8000";
window.APP_CONFIG = {
  API_BASE: _sameOrigin ? window.location.origin : "http://localhost:8000",
  API_KEY: "",          // only needed if the backend was started with STROKE_API_KEY
};
