# creditpath-ui

React 19 + Vite 8, plain JSX and CSS. Needs Node 22.

- `npm run dev`, `npm run lint`, `npm run build`. No frontend tests.
- `src/services/api.js`: all HTTP. Requests are same-origin; `vite.config.js` proxies
  `/risk-score` in development, so add new API routes to that proxy. `VITE_API_URL` overrides.
- `src/components/BorrowerForm.jsx`: the 23 model inputs. Field `name`s are the API field names.
  `<select>` values must be exact training categories (see `../app.py`), and each select's
  initial state must match the option it shows.
- `src/components/RiskMeter.jsx`: gauge and decision plan from the API response.
- `src/index.css` is mostly leftover Vite template styling; `App.css` styles the dashboard.
- Production: the root `Dockerfile` builds `dist/` and FastAPI serves it.
