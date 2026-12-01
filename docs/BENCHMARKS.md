# SnapClass Biometric Benchmarks & Pipeline Analysis

Comprehensive evaluation of the **SnapClass (`AI_VeriFace`)** Face Recognition & CPU Latency pipelines using [`scripts/benchmark_pipelines.py`](../scripts/benchmark_pipelines.py) against the **scikit-learn Labeled Faces in the Wild (`lfw_funneled`)** dataset and local CPU profiling.

---

## 1. Test Methodology & Environment

- **Face Pipeline Under Test** ([`src/pipelines/face_pipeline.py`](../src/pipelines/face_pipeline.py)):
  - **Detector:** `dlib.get_frontal_face_detector()` (HOG + Linear SVM, `upsample=1`)
  - **Alignment:** `dlib.shape_predictor` (68-point facial landmarks)
  - **Embedding:** `dlib.face_recognition_model_v1` (128-D ResNet descriptor)
  - **Classifier + Gate:** `sklearn.svm.SVC(kernel='linear', probability=True, class_weight='balanced')` paired with an **L2 Euclidean distance gate (`<= 0.60`)**
- **Enrollment Protocol:** **1-shot enrollment** — 1 reference image enrolled per identity (`person_embs[0]`), remaining images used as queries (`person_embs[1:]`).
- **Dataset:** `fetch_lfw_people` / `lfw_funneled` (`250×250` RGB images, identities with `>= 5` images). Streamed per-identity from disk (`--batch-size 5` / `10`) to keep peak RAM minimal.
- **Execution Hardware:** CPU-only (Lenovo X1 Yoga Gen 5, Linux, `./lenv/bin/python`, `scikit-learn 1.9.1`).

### Reproducing the Runs
```bash
# 25 identities + 20-run warm CPU latency breakdown
./lenv/bin/python -u scripts/benchmark_pipelines.py \
  --lfw --max-lfw-people 25 --batch-size 5 \
  --json-out /tmp/lfw_bench_25.json

# 100 identities (1,405 images, 129,700 pairs)
./lenv/bin/python -u scripts/benchmark_pipelines.py \
  --lfw --max-lfw-people 100 --batch-size 10 --skip-latency \
  --json-out /tmp/lfw_bench_100.json
```

---

## 2. LFW Face Verification & Identification Results

| Metric | 25 Identities (`312` images) | 100 Identities (`1,405` images) | Definition / Significance |
| :--- | :---: | :---: | :--- |
| **Face Detection Rate** | `99.36%` (`310/312`) | **`99.43%`** (`1,397/1,405`) | HOG detector recall on `250×250` LFW images |
| **Queries Evaluated** | `285` | `1,297` | Non-enrollment test images |
| **1-Shot Linear SVC Top-1 Accuracy** | `97.19%` | **`97.76%`** | Closed-set accuracy with 1 enrollment photo/person |
| **Linear SVC Macro-F1** | `0.9669` | **`0.9578`** | Unweighted mean F1 across imbalanced LFW classes |
| **Hybrid (SVC + `L2 ≤ 0.60`) Accuracy** | `95.79%` | **`97.30%`** | End-to-end production rule (`SVC` match + L2 gate) |
| **Genuine / Impostor Pairs** | `285` / `6,840` | `1,297` / `128,403` | Total `129,700` verification pairs in 100-ID run |
| **Verification ROC-AUC** | `0.9946` | **`0.9962`** | Overall genuine vs. impostor separability |
| **Equal Error Rate (EER)** | `2.42%` *(thresh `0.6431`)* | **`1.38%`** *(thresh `0.6299`)* | Operating point where `FAR == FRR` |
| **TAR @ 1% FAR** | `96.14%` | **`98.38%`** | True Accept Rate at `1%` False Accept Rate |
| **TAR @ 0.1% FAR** | `90.53%` | **`96.76%`** | True Accept Rate at `0.1%` False Accept Rate |
| **False Accept Rate (FAR @ `L2 ≤ 0.60`)** | `0.67%` | **`0.40%`** | Impostor pairs wrongly accepted at production threshold `0.60` |
| **False Reject Rate (FRR @ `L2 ≤ 0.60`)** | `3.86%` | **`1.77%`** | Genuine pairs wrongly rejected at production threshold `0.60` |
| **True Accept Rate (TAR @ `L2 ≤ 0.60`)** | `96.14%` | **`98.23%`** | Genuine pairs accepted at production threshold `0.60` |

### Key Takeaway on Threshold Tuning (`0.60` vs. EER `0.6299`)
The production threshold **`0.60`** in [`face_pipeline.py`](../src/pipelines/face_pipeline.py#L96) sits slightly below the EER-optimal threshold (`0.6299`), intentionally trading a small FRR (`1.77%`) for low impostor acceptance (**`0.40%` FAR**, i.e., ~1 false accept per 250 impostor pairs)—appropriate for proxy-resistant classroom attendance.

---

## 3. Mini-LibriSpeech Voice Verification & Noise Sweep (`Resemblyzer` 256-D)

Evaluated on **Mini-LibriSpeech (`dev-clean-2`)** across **26 speakers / 356 query utterances (`9,256` pairs per condition: `356` genuine + `8,900` impostor)** using **1-shot enrollment** (1 clean reference clip per speaker) and Gaussian white-noise SNR stress testing:

```bash
./lenv/bin/python -u scripts/benchmark_pipelines.py \
  --voice-dir /tmp/LibriSpeech/dev-clean-2 \
  --max-voice-clips-per-speaker 15 --batch-size 5 \
  --noise-snrs 20 10 5 --skip-latency
```

| Condition | Top-1 ID Acc | ROC-AUC | EER (Optimal Thresh) | TAR @ 1% FAR | FAR @ `0.65` | FRR @ `0.65` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean speech** | **`95.22%`** | **`0.9962`** | **`3.35%`** (`0.7109`) | **`90.73%`** | `11.69%` | `0.56%` |
| **SNR `20 dB`** *(light room noise)* | `86.52%` | `0.9805` | `7.24%` (`0.6442`) | `75.56%` | `6.27%` | `7.58%` |
| **SNR `10 dB`** *(classroom chatter)* | `45.79%` | `0.9220` | `14.39%` (`0.5714`) | `28.37%` | `2.47%` | `58.43%` |
| **SNR `5 dB`** *(loud noise)* | `28.93%` | `0.8601` | `21.07%` (`0.5435`) | `16.01%` | `1.47%` | `80.06%` |

### Voice Threshold Calibration (`0.65` → `0.71`)
- The earlier `0.65` cosine threshold yielded **`11.69%` False Accept Rate (FAR)** on clean speech because the EER crossover is **`0.7109`**.
- Raising the default in [`voice_pipeline.py`](../src/pipelines/voice_pipeline.py#L22) to **`0.71`** cuts clean **FAR from `11.69%` down to `3.42%`** while retaining **`3.09%` FRR (`96.91%` True Accept Rate)**.
- Under heavy background noise (`≤ 10 dB` SNR), noisy query embeddings drift downward relative to clean enrollment vectors; multi-utterance centroid enrollment or pairing Voice with Face verification is recommended in loud classrooms.

---

## 4. CPU Latency Breakdown (20 Warm Runs)

Measured on CPU using a `250×250×3` LFW face frame, a fitted 30-class Linear SVC, and a synthetic `2.0 s` (`32,000`-sample) speech-like waveform for voice profiling:

| Pipeline Stage | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start — dlib models load** | — | `1300.86` *(run 1)* / `1094.47` *(run 2)* | — | — |
| **Cold Start — Resemblyzer load (CPU)** | — | `45.73` | — | — |
| **Face HOG Detect (`250×250`, `upsample=1`)** | `26.60` | `34.35` | `29.84` | `46.43` |
| **Face 68-Landmark + ResNet 128-D** | `101.31` | `109.68` | `104.95` | `125.37` |
| **Face Linear SVC (30 classes)** | `0.40` | `0.42` | `0.41` | `0.44` |
| **Face End-to-End (`250×250` frame)** | `128.39` | `144.44` | **`134.94`** | **`169.51`** |
| **Voice VAD Preprocess (`2.0 s` clip)** | `2.16` | `2.33` | `2.27` | `2.56` |
| **Voice LSTM 256-D Encode (`2.0 s` clip)** | `31.62` | `93.34` | `129.19` | `133.10` |
| **Voice End-to-End (`2.0 s` clip)** | `33.97` | `95.66` | **`131.45`** | **`135.66`** |

### Resolution-Dependent HOG Detection Scaling (Measured)
Time for `dlib.get_frontal_face_detector()(frame, 1)` scales roughly with pixel area:
- `640×480` (480p): **`138.7 ms`**
- `1280×720` (720p): **`376.6 ms`**
- `1920×1080` (1080p): **`932.9 ms`**

Plus **`~105 ms` (p50) per detected face** for landmark alignment + 128-D embedding extraction (e.g., 30 detected faces in a 1080p group photo takes `~0.93 s + 30 × 0.105 s ≈ 4.1 s` on CPU).

---

## 5. Group Photo Capacity, Pixel Thresholds & Distance Limits

### Empirical Minimum Face Size Test (`dlib` HOG, `upsample=1`)
Measured by progressively downscaling an LFW identity image and computing L2 distance against a separate enrollment image of the same person:

| Input Image Size | Detected Face Box (px) | L2 Distance to Enrollment | Status |
| :---: | :---: | :---: | :--- |
| `250×250` | `109×108` | `0.3668` | Clean match |
| `160×160` | `76×75` | `0.3684` | Clean match |
| `120×120` | `53×53` | `0.3704` | Clean match |
| `100×100` | `44×44` | `0.3811` | Slight L2 drift |
| `80×80` | `37×37` | `0.4053` | Near detection floor (`+0.039` L2 drift) |
| `72×72` | `37×37` | `0.4046` | Near detection floor |
| `64×64` | `37×37` | `0.3989` | Minimum detected size (`upsample=1`) |
| `56×56` / `48×48` / `40×40` | — | — | **Not detected (0 faces)** |

- **Hard detection floor (`upsample=1`):** **`~37×37` px** (`~40×40` px practical cutoff). Without upsampling (`upsample=0`), detection already fails below **`~80×80` px**.
- **Reliable recognition floor:** **`~60–80` px** per face to avoid embedding drift pushing borderline matches past `L2 ≤ 0.60`.

### Practical Headcount & Camera Distance Limits *(Geometry-Derived)*
Assuming `~65°–70°` horizontal FOV (`2·tan(HFOV/2) ≈ 1.3`), `~15 cm` face width, and staggered rows (`~3.5×` face width spacing per person):

| Resolution | Reliable Headcount (`≥ 65–75 px`/face) | Absolute Headcount Limit (`~40 px`/face) | Reliable Distance → Hard Cutoff |
| :--- | :---: | :---: | :---: |
| **480p (`640×480`)** | ~4–6 people | ~8–10 people | `~1.1 m` (~3.5 ft) → `~1.8 m` (~6 ft) |
| **720p (`1280×720`)** | ~15–20 people | ~25–30 people | `~2.1 m` (~7 ft) → `~3.7 m` (~12 ft) |
| **1080p (`1920×1080`)** | ~30–40 people | ~50–60 people | `~3.0 m` (~10 ft) → `~5.5 m` (~18 ft) |
| **12 MP (`4000×3000`)** | ~80–100+ people | ~150+ people | `~6–7 m` (~20–23 ft) → `~11.5 m` (~38 ft) |

---

## 6. Known Failure Modes & Scaling Roadmap

### Current Failure Modes
1. **Small Faces (`< 40×40` px):** Missed completely by HOG (`upsample=1`).
2. **Non-Frontal Pose (`> 25°–30°` yaw/pitch):** `get_frontal_face_detector()` is frontal-biased and drops side profiles.
3. **Occlusion & Backlighting:** Back-row heads obscured by front rows or harsh classroom backlighting degrade HOG edge gradients and landmark alignment.
4. **Single-Reference Enrollment Lookup:** [`predict_attendance`](../src/pipelines/face_pipeline.py#L92-L94) compares the predicted class against `x_train[y_train.index(predicted_id)]` (first stored embedding only), making accuracy sensitive to enrollment photo quality.
5. **Voice Noise Sensitivity (`≤ 10 dB` SNR):** Resemblyzer 256-D cosine similarity drops under heavy white noise (`FRR` jumps to `58.43%` at `10 dB` when enrolled on clean audio), so quiet-room check-ins, multi-phrase centroid enrollment, or Face+Voice fusion are recommended.

### Scaling Upgrades for Large Lecture Halls (100+ Students)
- Replace dlib HOG with **RetinaFace / SCRFD / YuNet** for `< 20 px` and angled-profile detection.
- Capture **multiple overlapping classroom photos** or run **tiled sub-crops** rather than relying on one wide-angle frame.
- Move from single-embedding lookup to **multi-shot enrollment centroids** (or **ArcFace + FAISS** cosine gallery search).

---

## 7. Resume Bullet Examples & Interview Framing (FAANG / MANGO Ready)

- *"Engineered a CPU-only 1-shot face recognition pipeline (dlib 68-landmark alignment, 128-D ResNet embeddings, balanced Linear SVC + L2 distance gate), achieving **0.9962 ROC-AUC**, **1.38% EER**, and **97.3% hybrid Top-1 accuracy** across 100 LFW identities (129.7k verification pairs) with **0.40% FAR** at the production `0.60` threshold."*
- *"Evaluated 256-D GE2E speaker verification across 26 Mini-LibriSpeech speakers (`9,256` pairs/condition) with `20/10/5 dB` SNR noise stress sweeps, achieving **0.9962 ROC-AUC** and **95.22% Top-1 accuracy** on clean speech and calibrating the cosine gate from `0.65` to `0.71` to cut clean **FAR from `11.69%` to `3.42%`**."*
- *"Profiled end-to-end multimodal biometric inference on CPU, achieving **135 ms p50 (170 ms p95)** latency for face recognition (`250×250` frames) and **131 ms p50** for 256-D LSTM speaker embedding extraction with **0.41 ms p50** 30-class SVM classification."*

> [!note] **What to Leave Off the Resume (Save for Interviews)**
> Skip the individual `10 dB` / `5 dB` degradation numbers and the earlier miscalibrated `0.65` threshold on the resume itself. Keep the calibrated `0.71` default (or add a quiet/noisy toggle) in [`voice_pipeline.py`](../src/pipelines/voice_pipeline.py), and save that discovery as a strong talking point when an interviewer asks: ***"Tell me about a bug, limitation, or threshold trade-off you found through benchmarking."***

> 📄 For exact definitions, formulas, and explanations of every metric above (`FAR`, `FRR`, `TAR`, `EER`, `ROC-AUC`, `Macro-F1`, `SNR`, `p50`/`p95`, `DET`, `d'`, `EAR`), see [`docs/METRICS_GUIDE.md`](METRICS_GUIDE.md).
