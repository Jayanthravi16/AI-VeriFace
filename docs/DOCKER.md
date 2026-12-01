# Docker & CI Guide (CPU-Only)

Run **SnapClass** reproducibly on any machine with CPU-only `dlib`, `PyTorch`, `Resemblyzer`, and `Streamlit` in one command—without creating local virtualenvs or installing CUDA toolkits.

---

## 1. Prerequisites

- [Docker](https://docs.docker.com/get-docker/) installed and running (`docker --version`)
- A `.streamlit/secrets.toml` file in the repo root with your Supabase credentials:
  ```toml
  SUPABASE_URL = "https://your-project-id.supabase.co"
  SUPABASE_KEY = "your-supabase-anon-or-service-key"
  ```
  *(Note: `.dockerignore` explicitly excludes `.streamlit/secrets.toml` so credentials are never baked into the image.)*

---

## 2. Step-by-Step: Build, Run & Verify

### Option A — Single-Command Docker Compose
```bash
docker compose up --build
```
Then open `http://localhost:8501` in your browser. Press `Ctrl+C` (or run `docker compose down`) to stop.

### Option B — Standard `docker build` + `docker run`
1. **Build the multi-stage CPU image:**
   ```bash
   docker build -t snapclass:cpu .
   ```
   - Stage 1 (`builder`) installs `git`, `gcc`, `libc6-dev`, and Python dependencies from `requirements.txt` into `/opt/venv` using the CPU-only PyTorch wheel index.
   - Stage 2 (`runtime`) copies `/opt/venv` onto a clean `python:3.12-slim` base with only minimal runtime libs (`libsndfile1`, `libgomp1`, `curl`) and runs as a non-root user (`appuser`).

2. **Run the container with secrets mounted read-only:**
   ```bash
   docker run --rm -p 8501:8501 \
     -v "$(pwd)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
     snapclass:cpu
   ```

3. **Verify the container health endpoint:**
   ```bash
   curl -fsS http://127.0.0.1:8501/_stcore/health
   # Expected output: ok
   ```

4. **Run the offline test suite inside the container:**
   ```bash
   docker run --rm snapclass:cpu python -m unittest discover -s tests -v
   ```

5. **Run the LFW benchmark inside the container (optional):**
   ```bash
   docker run --rm snapclass:cpu \
     python scripts/benchmark_pipelines.py --lfw --max-lfw-people 25 --batch-size 5
   ```

---

## 3. Running Tests Locally (Without Docker)

```bash
./lenv/bin/python -m unittest discover -s tests -v
```
*(Or `pytest -v tests/` if `pytest` is installed.)*

What the test suite covers:
- [`tests/test_app_ui.py`](../tests/test_app_ui.py): Headless Streamlit `AppTest` checks for the Supabase connectivity checkpoint, retry button, portal navigation, mid-session `ConnectError` fallback, and dashboard contrast rules.
- [`tests/test_pipelines.py`](../tests/test_pipelines.py): Unit tests for biometric metrics (`ROC-AUC`, `EER`, `FAR`, `FRR`), `face_pipeline.predict_attendance` (`L2 ≤ 0.60` gate), and `voice_pipeline` speaker matching + bulk segmentation.

---

## 4. GitHub Actions CI & GitHub Packages (`ghcr.io`)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs only on `push` / merges into `main` (ignoring `*.md` / `docs/**` edits) and supports manual `workflow_dispatch`:
1. **`unit-and-ui-tests`:** Runs on every non-doc push or merge into `main`; installs dependencies (with `pip` caching) and executes `pytest -v tests/`.
2. **`docker-build-and-verify`:** Runs on manual `workflow_dispatch` or `main` pushes/merges that modify `app.py`, `src/`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements.txt`, or `.github/workflows/ci.yml`. Builds the image with Buildx GHA caching, runs import + `unittest` + `/_stcore/health` checks inside the container, and **publishes the verified image to GitHub Packages (`ghcr.io/jayanthravi16/ai-veriface:latest` and `:sha-...`)**.

### Pull & Run the Published Image
```bash
docker pull ghcr.io/jayanthravi16/ai-veriface:latest
docker run --rm -p 8501:8501 \
  -v "$(pwd)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
  ghcr.io/jayanthravi16/ai-veriface:latest
```
