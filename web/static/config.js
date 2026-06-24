// Runtime configuration for the SOAP demo front-end.
//
// SOAP_API_BASE points the UI at a live inference backend.
//   ""                          -> sample mode (no model; uses bundled draft notes)
//   "https://your-backend.app"  -> real mode (calls <base>/api/generate and /api/status)
//
// Leave empty for the Vercel sample deploy. To wire up the real model later
// (Modal, a tunnel, etc.), set the base URL here and redeploy. No other changes.
window.SOAP_API_BASE = "";
