# Clinical Decision Support System: Deployment & User Guide

This guide details the deployable architecture, how to run the system, and how the Angular frontend interacts with the Flask machine learning backend.

---

## 1. Quick Start (Single-Command Launch)

The entire application (Flask API backend + compiled production Angular frontend) runs as a single unified service:

```powershell
python api/app.py
```

Once started:
- Open your browser at: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**
- The Flask service immediately serves the compiled Angular application and all prediction endpoints.

This mode does not use the PHP API: the page calls Flask directly. Use the setup below to run the full stack.

---

## 2. Run Everything With Docker

Needs only Docker Desktop. From the project root:

```powershell
docker compose up --build -d
```

Open **[http://localhost:8000](http://localhost:8000)**. The first build takes several minutes; later starts are quick.

| Service | Contains | Reachable from outside |
| :--- | :--- | :--- |
| `frontend` | Built Angular page, served by Nginx, which also passes `/api` to `backend` | Yes, port 8000 |
| `backend` | PHP API | No |
| `ml` | Flask model service | No |

```powershell
docker compose ps        # are all three healthy?
docker compose logs -f   # messages from the services (Ctrl+C to leave)
docker compose down      # stop everything
```

To change the port, copy `.env.example` to `.env` and edit `APP_PORT`.

---

## 3. Full Stack Without Docker (Angular + PHP + Flask)

The browser calls the PHP API, which validates each request and forwards it to the Flask model service. PHP 8.3 or newer is required; no Composer packages or extra extensions are needed. Run each command from the project root in its own terminal:

1. **Model service (Flask, port 5000):**
   ```powershell
   pip install -r requirements.txt
   python api/app.py
   ```
2. **PHP API (port 8080):**
   ```powershell
   php -S 127.0.0.1:8080 -t backend/public backend/public/index.php
   ```
   Check it at **[http://127.0.0.1:8080/api/health](http://127.0.0.1:8080/api/health)**. The response names both servers.
3. **Angular development server (port 4200):**
   ```powershell
   cd frontend
   npm start
   ```
   Open **[http://localhost:4200](http://localhost:4200)**.

Settings are read from environment variables:

| Variable | Used by | Default |
| :--- | :--- | :--- |
| `ML_SERVICE_URL` | PHP | `http://127.0.0.1:5000` |
| `ML_TIMEOUT_SECONDS` | PHP | `30` |
| `CORS_ALLOWED_ORIGINS` | PHP | `http://localhost:4200,http://127.0.0.1:4200` |
| `FLASK_HOST` | Flask | `127.0.0.1` |
| `FLASK_PORT` | Flask | `5000` |

**PHP API tests:**
```powershell
php backend/tests/run.php
```

**Recompiling the production bundle:**
```powershell
cd frontend
npm run build
```

---

## 4. System Architecture & Interactivity

```
PatientReadmissionDataset/
├── api/
│   └── app.py                  # Flask model service (also serves the Angular static bundle)
├── backend/
│   ├── public/index.php        # PHP API entry point
│   ├── src/                    # Routing, CORS, validation, model service client
│   └── tests/run.php           # PHP tests
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── app.ts          # Angular Signals state management & API client
│   │   │   ├── app.html        # Institutional clinical template (zero emojis)
│   │   │   └── app.scss        # Medical neutral theme & fill-slide button animation
│   │   └── styles.scss         # Global clinical design tokens
│   └── dist/frontend/browser/  # Pre-compiled deployable Angular production bundle
```

### Key Interactive Features:
1. **Risk score and meter:** Changing any field recalculates the 30-day readmission score. A meter shows the two cutoffs for the patient's age group and whether the result is low risk, uncertain or high risk.
2. **Example patients:** Three buttons fill the form with made-up patients, one for each result.
3. **Clear failures:** If the model cannot be reached or a value is out of range, the page shows a message and no score.
4. **What moved the score:** SHAP values for the current patient, summed for each form field.
5. **Audited Benchmark View:** Complete tabulated comparison against the published Cureus 2025 paper metrics across LightGBM, CatBoost, XGBoost, Random Forest, and Logistic Regression.
6. **Cohort Batch Screening:** Scores several patients at once. It uses the earlier cost-sensitive model and risk tiers, so its percentages differ from the patient page.

---

## 5. Design Compliance Summary

- **Zero Emojis:** Completely eliminated emoji and non-clinical decorative characters.
- **No Hover Animations:** Removed all bouncing, floating, scaling, and pulsing animations.
- **No Vibrant Gradients:** Applied a restrained, high-contrast institutional medical aesthetic using slate and muted clinical indicators.
- **Fill Slide Button Animation:** All buttons feature a slide-in background curtain effect on hover/focus.
- **Streamlined Workflow:** All clinical parameters and model outputs are accessible within a unified view without extraneous screens.
