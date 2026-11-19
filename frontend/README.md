# Aegis console

React 19, TypeScript, Vite, Tailwind v4 and shadcn/ui. It talks to the Aegis API (FastAPI) and shows only what the API returns.

## Run

```bash
npm install
npm run dev
```

The dev server proxies `/api` to `http://127.0.0.1:8000`. Start the backend first (`python -m uvicorn app.main:app --port 8000` in `backend/`).

## Checks

```bash
npx tsc -b --noEmit
npm run build
npm run lint
```

## Layout

- `src/pages` — one file per route: scan, result, history, detector, attack demo, evaluation, policy.
- `src/components` — shared pieces (risk badges, score meter, detector evidence, upload dropzone). `components/ui` is shadcn.
- `src/index.css` — all design tokens. Neutral grey ramp in both themes; the only colour is risk (safe, flag, block).
- `src/api` — typed client and TanStack Query hooks.

## Theme

Light, dark or system. The choice is stored in `localStorage` under `aegis-theme` and applied as `data-theme` on `<html>` before first paint. Dark is a charcoal, never pure black.

## Evaluation page

It renders `backend/models/eval_report.json`. Regenerate it with `python scripts/run_experiments.py` in `backend/`.
