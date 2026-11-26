<div align="center">

<img src="https://i.ibb.co/YTYGn5qV/logo.png" alt="SnapClass Logo" width="110" />

# 📸 SnapClass 🎙️

### *Next-Gen Biometric Attendance System Powered by Face ID & Voice Recognition*

[![Made with Streamlit](https://img.shields.io/badge/Made%20with-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-Supabase-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU--Only-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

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
3. **📊 Cosine Similarity Matching** — Scores incoming voice embeddings against stored student profiles using dot-product similarity (`np.dot`) with a `0.65` acceptance threshold.
4. **✂️ Silence-Based Multi-Speaker Segmentation** — Splits bulk classroom recordings using `librosa.effects.split(..., top_db=30)` (filtering clips shorter than `0.5s`) to identify multiple speakers in a single audio capture.

---

## 📊 Face Recognition Benchmarks

Evaluated on the **scikit-learn Labeled Faces in the Wild (`lfw_funneled`)** dataset using **1-shot enrollment** (1 reference photo per person) across **100 identities / 1,405 images (129,700 verification pairs)** via `scripts/benchmark_pipelines.py`:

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

> 📄 See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full 25-ID vs. 100-ID comparison, voice CPU latency (`131.45 ms` p50), resolution/distance limits, and failure-mode analysis.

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
├── requirements.txt                    # Minimal CPU-only dependency specification
├── README.md                           # Project documentation
├── docs/
│   └── BENCHMARKS.md                   # Detailed LFW accuracy, CPU latency & scaling analysis
├── scripts/
│   └── benchmark_pipelines.py          # Streaming LFW/custom biometric & CPU latency benchmark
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

<div align="center">

Made with ❤️ by **Jayanth**

</div>
