# Fish Freshness Project

Monorepo structure for training, inference API, and frontend deployment.

## Structure

- `frontend/fish_ui`: React (CRA) frontend for users
- `backend`: FastAPI inference API
- `training`: model training scripts
- `model`: trained artifacts (for example `fish_model_best.pth`)
- `.github/workflows`: CI/CD workflows (GitHub Pages deploy included)

## Deployment split

- Deploy `frontend/fish_ui` to GitHub Pages
- Deploy `backend` to Render/Railway/Hugging Face Spaces
- Set `REACT_APP_API_URL` in frontend to your backend URL

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend/fish_ui
npm install
npm start
```
