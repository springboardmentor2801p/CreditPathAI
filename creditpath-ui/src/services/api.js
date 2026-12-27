import axios from "axios";

// Same origin in production; the Vite dev server proxies to the API (vite.config.js).
const API = axios.create({
  baseURL: import.meta.env.VITE_API_URL || ""
});

export const getRiskScore = (data) => {
  return API.post("/risk-score", data);
};