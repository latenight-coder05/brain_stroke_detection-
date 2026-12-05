// Default backend address. Auto-uses same origin when served by FastAPI (locally on 8000 or deployed on Vercel),
// and falls back to http://localhost:8000 when opened from a separate local static server.
const _isSeparateDevServer =
  window.location.protocol === "file:" ||
  ["3000", "5500", "8080"].includes(window.location.port);
window.APP_CONFIG = {
  API_BASE: _isSeparateDevServer ? "http://localhost:8000" : window.location.origin,
  API_KEY: "",          // only needed if the backend was started with STROKE_API_KEY
};
