// Default backend address:
// - On Vercel (*.vercel.app), route API calls to the Render backend (which also hosts the dataset & figures).
// - From a separate local static server (file://, 3000, 5500, 8080), use http://localhost:8000.
// - Otherwise (local FastAPI on 8000 or Render itself), use window.location.origin.
const _isSeparateDevServer =
  window.location.protocol === "file:" ||
  ["3000", "5500", "8080"].includes(window.location.port);
const _isVercelHost = /\.vercel\.app$/i.test(window.location.hostname);
window.APP_CONFIG = {
  API_BASE: _isVercelHost
    ? "https://brain-stroke-backend-68og.onrender.com"
    : _isSeparateDevServer
      ? "http://localhost:8000"
      : window.location.origin,
  API_KEY: "",          // only needed if the backend was started with STROKE_API_KEY
};
