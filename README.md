<div align="center">

<img src="https://i.ibb.co/YTYGn5qV/logo.png" alt="SnapClass Logo" width="110" />

# 📸 SnapClass 🎙️

### *Next-Gen Biometric Attendance System Powered by Face ID & Voice Recognition*

[![Made with Streamlit](https://img.shields.io/badge/Made%20with-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-Supabase-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU--Only-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-CPU--Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](docs/DOCKER.md)
[![CI](https://img.shields.io/github/actions/workflow/status/Jayanthravi16/AI-VeriFace/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/Jayanthravi16/AI-VeriFace/actions/workflows/ci.yml)

*Eliminate proxy attendance and manual roll calls — verify students in seconds using facial embeddings, voice d-vectors, and instant QR onboarding.*

</div>

---

## 📖 Overview

**SnapClass** is a smart, web-based biometric attendance platform built with **Streamlit** and **Supabase**. Instead of wasting 5–15 minutes every lecture on manual roll calls or paper sign-in sheets, teachers can manage subjects, share instant QR join links, and verify student identity using **Face ID** and **Voice Recognition** — all running smoothly on a **standard CPU** with zero dedicated GPU required.

---

## ✨ Key Features

| Portal | Capabilities |
| :--- | :--- |
| 🧑‍🎓 **Student Portal** | • **Passwordless Face ID Login** via live webcam capture (`st.camera_input`)<br>• **Guided Profile Registration** capturing a 128D facial embedding + optional **256D voice enrollment** (`st.audio_input`)<br>• **QR Auto-Enrollment** (`?join-code=...` deep links) & manual subject-code joining<br>• **Attendance Dashboard** showing enrolled subjects, total classes, attended sessions, and course unenrollment |
| 👨‍🏫 **Teacher Portal** | • **Secure Authentication** with salted `bcrypt` password hashing & normalized usernames<br>• **Subject Management** to create courses (`subject_code`, `name`, `section`) and track live enrollment & session counts<br>• **Instant QR & Link Sharing** generated on-the-fly with `segno` for classroom projection or chat sharing<br>• **AI Attendance & Records Workspace** *(photo capture dialog & records view actively integrated)* |

---

## 🧠 AI & Biometric Techniques

SnapClass combines classical computer vision, deep metric learning, linear classification, and neural speaker verification:

### 👁️ Facial Recognition Pipeline (`src/pipelines/face_pipeline.py`)
1. **🔍 HOG + SVM Face Detection** — Uses `dlib.get_frontal_face_detector()` to locate one or more faces in single or classroom frames.
2. **📐 68-Point Landmark Alignment** — Extracts facial geometry via `dlib.shape_predictor` (`shape_predictor_68_face_landmarks.dat` from `face_recognition_models`).
3. **🧬 128D ResNet Face Embeddings** — Computes a 128-dimensional facial descriptor using `dlib.face_recognition_model_v1` (`dlib_face_recognition_resnet_model_v1.dat`).
4. **⚖️ Linear SVM Classification + Euclidean Verification** — Trains a balanced `Linear SVC` (`sklearn.svm.SVC(kernel='linear', probability=True, class_weight='balanced')`) over enrolled student embeddings, then verifies the predicted identity using **L2 Euclidean distance** (`np.linalg.norm`) against a strict `0.6` resemblance threshold to reject unrecognized faces.
5. **⚡ Resource Caching** — Dlib models and the fitted classifier are cached with `@st.cache_resource` and retrained automatically on new student registrations.

### 🎙️ Voice Recognition Pipeline (`src/pipelines/voice_pipeline.py`)
1. **🎛️ 16 kHz Audio Resampling & VAD** — Loads raw audio bytes at `16,000 Hz` via `librosa.load` and applies silence trimming/normalization through `resemblyzer.preprocess_wav` (backed by `webrtcvad`).
2. **🗣️ 256D Speaker Embeddings (GE2E d-vectors)** — Runs `resemblyzer.VoiceEncoder` (a PyTorch LSTM speaker encoder executing on **CPU**) to produce L2-normalized **256-dimensional** voice embeddings.
3. **📊 Cosine Similarity Matching** — Scores incoming voice embeddings against stored student profiles using dot-product similarity (`np.dot`) with a `0.71` acceptance threshold (calibrated from Mini-LibriSpeech EER analysis).
4. **✂️ Silence-Based Multi-Speaker Segmentation** — Splits bulk classroom recordings using `librosa.effects.split(..., top_db=30)` (filtering clips shorter than `0.5s`) to identify multiple speakers in a single audio capture.

---

## 📊 Biometric Benchmarks (Face & Voice)

### 👁️ Face Recognition (LFW — 100 Identities / 1,405 Images / 129,700 Pairs)
Evaluated on the **scikit-learn Labeled Faces in the Wild (`lfw_funneled`)** dataset using **1-shot enrollment** (1 reference photo per person) via `scripts/benchmark_pipelines.py`:

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Face Detection Rate** | **`99.43%`** (`1,397/1,405`) | `dlib` HOG detector (`upsample=1`) on `250×250` LFW images |
| **1-Shot Linear SVC Top-1 Accuracy** | **`97.76%`** | Balanced Linear SVC across 100 identities (`0.9578` Macro-F1) |
| **Hybrid (SVC + `L2 ≤ 0.60`) Accuracy** | **`97.30%`** | Matches production logic in `src/pipelines/face_pipeline.py` |
| **Verification ROC-AUC** | **`0.9962`** | Across `1,297` genuine and `128,403` impostor pairs |
| **Equal Error Rate (EER)** | **`1.38%`** | Crossover point (`FAR == FRR`) at threshold `0.6299` |
| **False Accept Rate (FAR @ `L2 ≤ 0.60`)** | **`0.40%`** | Impostors wrongly accepted at production threshold `0.60` |
| **False Reject Rate (FRR @ `L2 ≤ 0.60`)** | **`1.77%`** | Enrolled users wrongly rejected (`98.23%` True Accept Rate) |
| **TAR @ 1% FAR / 0.1% FAR** | **`98.38%` / `96.76%`** | True Accept Rate at strict `1%` and `0.1%` False Accept caps |
| **CPU Face Inference Latency** | **`134.94 ms` p50 (`169.51 ms` p95)** | `250×250` frame (`29.84 ms` HOG + `104.95 ms` ResNet + `0.41 ms` SVC) |

### 🎙️ Voice Verification & Noise Sweep (Mini-LibriSpeech — 26 Speakers / 356 Queries)
Evaluated on **Mini-LibriSpeech (`dev-clean-2`)** (`9,256` pairs/condition, 1-shot enrollment) across clean speech and white-noise SNR stress levels:

| Condition | Top-1 ID Acc | ROC-AUC | EER (Optimal Thresh) | TAR @ 1% FAR | Calibrated Clean Operating Point (`≥ 0.71`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Clean speech** | **`95.22%`** | **`0.9962`** | **`3.35%`** (`0.7109`) | **`90.73%`** | **`3.42%` FAR / `3.09%` FRR** (`96.91%` TAR) |
| **SNR `20 dB`** *(light noise)* | `86.52%` | `0.9805` | `7.24%` (`0.6442`) | `75.56%` | — *(at `0.65`: `6.27%` FAR / `7.58%` FRR)* |
| **SNR `10 dB`** *(classroom chatter)* | `45.79%` | `0.9220` | `14.39%` (`0.5714`) | `28.37%` | — *(at `0.65`: `2.47%` FAR / `58.43%` FRR)* |
| **SNR `5 dB`** *(loud noise)* | `28.93%` | `0.8601` | `21.07%` (`0.5435`) | `16.01%` | — *(at `0.65`: `1.47%` FAR / `80.06%` FRR)* |

- **CPU Voice Inference Latency (`2.0 s` clip):** **`131.45 ms` p50 (`135.66 ms` p95)** (`2.27 ms` VAD + `129.19 ms` 256-D LSTM encode).

> 📄 See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full 25-ID vs. 100-ID face comparison, voice threshold calibration (`0.65` → `0.71`), resolution/distance limits, and failure-mode analysis.

---

## ⚖️ How SnapClass Compares to Commercial Office Biometric Systems

Commercial biometric attendance systems typically follow one of two architectures:
- **Dedicated Hardware Terminals (e.g., ZKTeco, Hikvision MinMoe, Suprema, eSSL):** Run **on-device inference** on an embedded NPU using RGB + IR/3D depth cameras, caching templates locally and syncing logs later.
- **Cloud / Mobile HR Selfie Apps (e.g., Keka, Darwinbox, AWS Rekognition / Azure Face):** Capture a single employee selfie on a phone and run **on-server inference** in the cloud.

**SnapClass** captures media in the browser (`st.camera_input` / `st.audio_input`) and runs **server-side CPU-only inference** (`dlib` + `Linear SVC` + `Resemblyzer` LSTM), storing only numerical embeddings in Supabase.

| Dimension | Wall-Mounted Office Biometrics | Cloud HR Selfie Apps | **SnapClass** |
| :--- | :--- | :--- | :--- |
| **Inference Location** | On-device (embedded NPU) | Cloud GPU / paid API | **Server-side CPU-only** (`~135 ms` p50/face) |
| **Hardware / API Cost** | **$150–$1,000+ per door** + wiring | Per-call / per-seat SaaS fees | **$0 hardware & $0 GPU** (runs on any laptop/CPU) |
| **Throughput Pattern** | **1-by-1 physical queue** at turnstile | 1-by-1 per employee phone | **Batch group-photo** (all faces in 1 frame) |
| **Modalities** | Face / Fingerprint / RFID | Face + GPS geofence | **Multimodal: Face (128-D) + Voice (256-D)** |
| **Onboarding Friction** | Admin registers users at device | App self-onboarding | **QR deep-link (`?join-code=`) + 1-shot enrollment** |
| **Anti-Spoofing (Liveness)** | Strong (IR / 3D depth) | Medium (blink / active challenge) | Static capture *(planned: landmark blink check)* |
| **Offline Resilience** | High (local flash cache) | Weak / queued | Requires Supabase online *(guarded by startup check)* |

### 🏆 Where SnapClass Takes the Lead
1. **Batch Multi-Person Throughput (No Morning Queue):** Wall-mounted scanners force 40–60 people through a 1-by-1 choke point. SnapClass's `predict_attendance` pipeline extracts and matches **all detected faces in a single classroom photo** (`~105 ms`/face after HOG detection), turning a multi-minute roll call or queue into one snapshot.
2. **Zero CapEx & Zero GPU Overhead:** Replaces proprietary door hardware and metered cloud vision APIs with a **pure-CPU stack** delivering **`0.9962` ROC-AUC**, **`1.38%` EER**, and **`0.40%` FAR** across 100 LFW identities.
3. **True Face + Voice Multimodality:** Standard office terminals rarely pair facial recognition with **256-D GE2E speaker embeddings** and silence-based multi-speaker segmentation (`librosa.effects.split`), giving SnapClass a built-in fallback when lighting is poor or cameras aren't used.
4. **1-Shot QR Self-Onboarding:** Students enroll themselves in seconds via `?join-code=` QR links and a single photo (`97.30%` hybrid Top-1 accuracy), eliminating manual IT admin registration.
5. **Privacy-by-Design Template Storage:** Only 128-D facial descriptors and 256-D voice d-vectors—not raw photos or audio files—are persisted in Supabase.

### 🔧 Trade-Offs & Enterprise Roadmap
Wall-mounted hardware still leads on **physical access control** where dedicated IR/3D depth sensors block photo spoofing and local flash storage works offline. To reach full enterprise-door parity, SnapClass can be extended with:
- **Eye-blink / head-pose liveness** computed directly from the 68 facial landmarks already extracted per frame.
- **Local SQLite / FAISS template caching** with async Supabase sync for offline resilience.
- **Optional client-side ONNX / MediaPipe inference** to shift detection on-device.

---

## 🛠️ Tech Stack & Dependencies

All dependencies are tuned for **CPU-only execution** (no CUDA or NVIDIA GPU packages required):

| Category | Package | Role in SnapClass |
| :--- | :--- | :--- |
| 🎨 **Frontend & UI** | `streamlit` | Interactive web app, webcam/mic widgets, modals (`@st.dialog`), caching & custom CSS theming |
| 👁️ **Face Recognition** | `dlib-bin` | Prebuilt C++ dlib binaries for HOG face detection, 68-point landmarks & ResNet face descriptors |
| 🧩 **Face Weights** | `face_recognition_models` | Pretrained dlib landmark & ResNet face recognition model files |
| 🤖 **Classification** | `scikit-learn` | Balanced linear Support Vector Classifier (`SVC`) for multi-student face identification |
| 🎙️ **Voice Embeddings** | `resemblyzer` | Deep LSTM `VoiceEncoder` for 256D speaker d-vectors and `webrtcvad`-based audio preprocessing |
| 🔊 **Audio Processing** | `librosa` | 16 kHz audio decoding and silence-threshold segmentation (`librosa.effects.split`) |
| 🔥 **ML Runtime** | `torch` *(CPU)* | PyTorch CPU backend powering `resemblyzer` without heavyweight CUDA/Triton packages |
| 🧮 **Math & Imaging** | `numpy`, `pillow` | Vector norms/dot products and webcam `PIL.Image` array conversion |
| 📱 **QR Generation** | `segno` | Lightweight PNG QR code generation for instant `?join-code=` classroom enrollment |
| 🗄️ **Database** | `supabase` | Hosted PostgreSQL backend (`teachers`, `students`, `subjects`, `subject_students`, `attendance_logs`) |
| 🔐 **Security** | `bcrypt` | Salted password hashing (`bcrypt.hashpw` / `bcrypt.checkpw`) for teacher accounts |
| ⚙️ **Packaging** | `setuptools<82.0.0` | Provides `pkg_resources` required by `face_recognition_models` while remaining compatible with PyTorch |

---

## 🗂️ Project Structure

```text
AI_VeriFace/
├── app.py                              # Application entry point, role routing & DB connection check
├── Dockerfile                          # Multi-stage CPU-only container build (non-root + healthcheck)
├── .dockerignore                       # Excludes secrets, local venvs & caches from Docker context
├── docker-compose.yml                  # One-command container startup with read-only secrets mount
├── requirements.txt                    # Minimal CPU-only dependency specification
├── README.md                           # Project documentation
├── .github/
│   └── workflows/
│       └── ci.yml                      # GitHub Actions CI (tests + conditional Docker verification)
├── docs/
│   ├── BENCHMARKS.md                   # Detailed LFW & Mini-LibriSpeech accuracy, latency & scaling
│   ├── DOCKER.md                       # Step-by-step Docker build, run & verification guide
│   ├── GIT_BRANCHING_GUIDE.md          # Obsidian-ready Git branching & CI workflow guide
│   └── METRICS_GUIDE.md                # Formulas & worked examples for all biometric/ML metrics
├── scripts/
│   └── benchmark_pipelines.py          # Streaming LFW/custom biometric & CPU latency benchmark
├── tests/
│   ├── test_app_ui.py                  # Headless Streamlit AppTest UI & DB checkpoint tests
│   └── test_pipelines.py               # Unit tests for biometric metrics, Face & Voice pipelines
└── src/
    ├── components/
    │   ├── dialog_add_photo.py         # Classroom photo capture / upload modal
    │   ├── dialog_auto_enroll.py       # One-click QR deep-link subject enrollment modal
    │   ├── dialog_create_subject.py    # Teacher subject creation modal
    │   ├── dialog_enroll.py            # Manual subject-code enrollment modal
    │   ├── dialog_share_subject.py     # QR code & shareable join-link generator modal
    │   ├── footer.py                   # Home & dashboard footer components
    │   ├── header.py                   # Branded SnapClass header components
    │   └── subject_card.py             # Styled subject card with stats & action slot
    ├── database/
    │   ├── config.py                   # Supabase client initialization via st.secrets
    │   └── db.py                       # Teacher auth, student CRUD, enrollments & attendance queries
    ├── pipelines/
    │   ├── face_pipeline.py            # Dlib 128D face embeddings + Linear SVC & L2 verification
    │   └── voice_pipeline.py           # Resemblyzer 256D voice embeddings + Librosa bulk splitter
    ├── screens/
    │   ├── home_screen.py              # Student / Teacher portal landing page
    │   ├── student_screen.py           # Face ID login, biometric registration & student dashboard
    │   └── teacher_screen.py           # Teacher auth, take attendance, manage subjects & records
    └── ui/
        └── base_layout.py              # Custom CSS styling, typography & button/card themes
```

---

## 🚀 Getting Started (Local CPU Setup)

### 1️⃣ Clone & Create Virtual Environment
```bash
git clone https://github.com/Jayanthravi16/AI-SnapClass.git
cd AI-SnapClass

python -m venv lenv
source lenv/bin/activate        # Linux / macOS
# lenv\Scripts\activate         # Windows
```

### 2️⃣ Install CPU-Only Dependencies
```bash
pip install -r requirements.txt
```
> 💡 **`requirements.txt` automatically uses PyTorch's CPU wheel index** (`https://download.pytorch.org/whl/cpu`), keeping the environment lightweight without multi-gigabyte CUDA/NVIDIA toolkits.

### 3️⃣ Configure Supabase Secrets
Create `.streamlit/secrets.toml` in the project root:
```toml
SUPABASE_URL = "https://your-project-id.supabase.co"
SUPABASE_KEY = "your-supabase-anon-or-service-key"
```

### 4️⃣ Run the Application
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 🐳 Docker Setup (One-Command CPU Container)

Run SnapClass reproducibly on any machine without setting up a local Python environment—either pull the prebuilt image from GitHub Packages or build locally:

```bash
# Pull prebuilt CPU image from GitHub Packages
docker pull ghcr.io/jayanthravi16/ai-veriface:latest
docker run --rm -p 8501:8501 \
  -v "$(pwd)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
  ghcr.io/jayanthravi16/ai-veriface:latest

# Or build & run locally with Docker Compose
docker compose up --build
```

Or build and run manually (mounting `.streamlit/secrets.toml` read-only at runtime):
```bash
docker build -t snapclass:cpu .
docker run --rm -p 8501:8501 \
  -v "$(pwd)/.streamlit/secrets.toml:/app/.streamlit/secrets.toml:ro" \
  snapclass:cpu
```

> 📄 See [docs/DOCKER.md](docs/DOCKER.md) for step-by-step instructions, healthcheck verification (`/_stcore/health`), and running benchmarks inside Docker.

---

## 🧪 Testing & CI

### Running Tests Locally or in Docker
All application and pipeline tests run **offline** (Supabase and media decoders are mocked, so no live DB credentials or webcam are required):

```bash
# Local virtual environment (stdlib unittest — zero extra test packages required)
./lenv/bin/python -m unittest discover -s tests -v

# Or with pytest (used in CI)
pytest -v tests/

# Inside the built Docker image
docker run --rm snapclass:cpu python -m unittest discover -s tests -v
```

### What Is Tested
| Suite | Scope | What It Verifies |
| :--- | :--- | :--- |
| **[`tests/test_app_ui.py`](tests/test_app_ui.py)** | Streamlit UI (`AppTest`) | • Unreachable/paused Supabase checkpoint renders `Database server unreachable` + `Retry connection` cleanly<br>• Portal navigation (`Student Portal` / `Teacher Portal`)<br>• Mid-session `httpx.ConnectError` fallback recovery<br>• `student_dashboard` welcome heading & `subject_card` high-contrast styling |
| **[`tests/test_pipelines.py`](tests/test_pipelines.py)** | ML & Biometric Logic | • `compute_biometric_metrics` (`ROC-AUC`, `EER`, `FAR`, `FRR`, `TAR`)<br>• `face_pipeline.predict_attendance` empty-DB guard, 2-class Linear SVC match, and `L2 ≤ 0.60` impostor rejection<br>• `voice_pipeline.identify_speaker` threshold scoring & `processed_bulk_audio` multi-speaker aggregation |
| **[`scripts/benchmark_pipelines.py`](scripts/benchmark_pipelines.py)** | Model Evaluation | • Streaming LFW face accuracy/EER/FAR/FRR evaluation & CPU `p50`/`p95` latency profiling (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) |

### GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml))

#### When Automated Tests Run
| Event / Commit Type | `unit-and-ui-tests` (`pytest -v tests/`) | `docker-build-and-verify` (Build, Healthcheck & Push to `ghcr.io`) |
| :--- | :---: | :---: |
| **Push to feature branch** (e.g. `feature/*`) | Skipped | Skipped |
| **Doc-only push/merge to `main`** (`*.md` or `docs/**`) | Skipped | Skipped |
| **`tests/`-only push/merge to `main`** | **Runs** | Skipped |
| **App/Docker/dependency push or merge to `main`** (`app.py`, `src/`, `Dockerfile`, `requirements.txt`, etc.) | **Runs** | **Runs & publishes `:latest` + `:sha-...`** |
| **Manual trigger (`Actions → Run workflow`)** | **Runs** | **Runs & publishes `:latest` + `:sha-...`** |

- **`unit-and-ui-tests`:** Installs dependencies with `pip` caching and executes `pytest -v tests/`.
- **`docker-build-and-verify`:** Builds the CPU image with Docker Buildx GHA cache (skipping heavy `torch`/`dlib` rebuilds on code-only pushes), verifies core ML imports + `unittest` inside the container, polls `http://127.0.0.1:8501/_stcore/health` for `ok`, and pushes the verified image to **GitHub Packages (`ghcr.io`)**.

---

<div align="center">

Made with ❤️ by **Jayanth**

</div>
