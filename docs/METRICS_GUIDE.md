---
title: Biometric & ML Evaluation Metrics Reference
tags:
  - biometrics
  - metrics
  - machine-learning
  - interview-prep
  - snapclass
created: 2026-12-01
---

# Biometric & ML Evaluation Metrics Guide

A complete, worked reference to every metric tested in [`scripts/benchmark_pipelines.py`](../scripts/benchmark_pipelines.py) and [`docs/BENCHMARKS.md`](BENCHMARKS.md)—including **what the `0.71` voice threshold (and `0.60` face threshold) actually do at runtime**, exact formulas, step-by-step numerical examples, and companion metrics asked in FAANG/MANGO interviews.

> [!tip] Quick Naming Clarification (`EER` vs. `EAR` vs. `WER`)
> - **EER** = **Equal Error Rate** (biometric verification crossover where `FAR == FRR` — often pronounced like *"ear"*).
> - **EAR** = **Eye Aspect Ratio** (geometric landmark ratio used for blink-based liveness / anti-spoofing).
> - **WER** = **Word Error Rate** (speech-to-text transcription error rate, not speaker verification).

---

## 1. What Does the `0.71` Threshold Actually Do? (And Why We Changed It from `0.65`)

### The Problem Without a Threshold (`argmax` Always Picks *Someone*)
When a student tries to mark attendance:
- **Face pipeline ([`face_pipeline.py`](../src/pipelines/face_pipeline.py#L88-L99)):** The Linear SVC **always** outputs one of the $K$ enrolled student IDs—even if a total stranger walks in front of the camera.
- **Voice pipeline ([`voice_pipeline.py`](../src/pipelines/voice_pipeline.py#L22-L39)):** `identify_speaker()` computes cosine similarity against every enrolled student and picks the highest score (`best_score`, `best_sid`)—even if an unregistered person speaks.

### The Threshold's Job: The "Bouncer / Gatekeeper"
The threshold is the **minimum confidence bar** required to accept that top candidate instead of rejecting the person as `"Unknown"`:

```mermaid
flowchart LR
    Q["Incoming Face / Voice Embedding"] --> M["Step 1: Find closest enrolled student (SVC / argmax)"]
    M --> G{"Step 2: Does score pass threshold?"}
    G -->|"Face: L2 <= 0.60 / Voice: Cos >= 0.71"| A["Accept & mark student present"]
    G -->|"Face: L2 > 0.60 / Voice: Cos < 0.71"| R["Reject as Unknown / Impostor"]
```

- **For Voice (`threshold = 0.71`, higher = stricter):**
  - Score $\ge 0.71$ → **Accepted** as `best_sid`.
  - Score $< 0.71$ → **Rejected** (`return None, best_score`), preventing an unregistered speaker from impersonating the closest-sounding enrolled student.
- **For Face (`threshold = 0.60`, lower = stricter because it's a distance):**
  - $L_2$ distance $\le 0.60$ → **Accepted** as `predicted_id`.
  - $L_2$ distance $> 0.60$ → **Rejected** as unknown.

### Why We Changed Voice Threshold from `0.65` → `0.71`
When we benchmarked `Resemblyzer` on **Mini-LibriSpeech (`dev-clean-2`, 26 speakers / 356 queries / 9,256 pairs)**, both `0.65` and `0.71` had the **exact same `ROC-AUC = 0.9962` and `Top-1 = 95.22%`**—yet `0.65` behaved badly as a gatekeeper:

| Voice Threshold | What Changed? | FAR (Impostors Accepted) | FRR (Real Users Rejected) | TAR (Real Users Accepted) | Verdict |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`0.65`** *(old)* | Too lenient on clean speech | **`11.69%`** *(~1 in 9 strangers accepted!)* | `0.56%` | `99.44%` | Too risky for proxy attendance |
| **`0.71`** *(new default)* | Calibrated to clean EER (`0.7109`) | **`3.42%`** *(cut false accepts by >3.4×)* | **`3.09%`** | **`96.91%`** | Balanced security & convenience |
| **`~0.76`** *(1% FAR point)* | Very strict | `1.00%` | `9.27%` | `90.73%` | Almost 1 in 10 real students rejected |

> [!important] Key Interview Lesson: Ranking Metrics (`ROC-AUC`) vs. Operating Thresholds (`FAR`/`FRR`)
> Notice that `ROC-AUC` stayed **`0.9962`** the entire time! `ROC-AUC` measures whether the *model* separates speakers across all thresholds, whereas **`FAR` and `FRR` measure whether your *chosen threshold* (`0.71`) works in production.** A great model with a bad threshold (`0.65`) still fails in production.

### Why Noise Affects the `0.71` Threshold
When a student enrolls in a **quiet room** and marks attendance in a **noisy classroom**, background noise distorts the query audio and pushes cosine similarity scores downward for *everyone*. In our SNR sweep, the EER-optimal threshold shifted down as noise grew:
- Clean speech: **`0.7109`** (`3.35%` EER)
- `20 dB` SNR (light room noise): **`0.6442`** (`7.24%` EER)
- `10 dB` SNR (moderate chatter): **`0.5714`** (`14.39%` EER — at `0.65`, FRR already jumped to `58.43%`)
- `5 dB` SNR (loud room): **`0.5435`** (`21.07%` EER)

That is why `0.71` is ideal for **quiet check-ins**, whereas noisy classrooms should either expose a **Quiet (`0.71`) / Noisy (`~0.64`) mode toggle** or use **Face (`0.40%` FAR)** as the primary modality.

---

## 2. Score Functions (How Two Embeddings Are Compared)

### 2.1 Euclidean Distance ($L_2$) — Face Verification
- **What it measures:** Straight-line geometric distance between two 128-D ResNet face vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^{128}$. **Smaller = closer match** ($0.0$ = identical).
- **Formula:**
  $$d_{L_2}(\mathbf{u}, \mathbf{v}) = \|\mathbf{u} - \mathbf{v}\|_2 = \sqrt{\sum_{i=1}^{128} (u_i - v_i)^2}$$
- **Code:** `np.linalg.norm(student_embedding - encoding)` in [`face_pipeline.py`](../src/pipelines/face_pipeline.py#L94).
- **Example:** In our size-degradation test, the same person at `250×250` had $d_{L_2} = 0.3668$ (passes `<= 0.60`), rising to $0.4053$ at `37×37` px face size. Different people typically score `> 0.65–1.0+`.

### 2.2 Cosine Similarity — Voice Verification
- **What it measures:** The cosine of the angle $\theta$ between two 256-D speaker d-vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^{256}$. **Larger = closer match** ($1.0$ = identical direction, $0.0$ = orthogonal/unrelated, $-1.0$ = opposite).
- **Formula:**
  $$s_{\cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \sum_{i=1}^{256} u_i v_i \quad \text{(when vectors are L2-normalized)}$$
- **Code:** `np.dot(new_embedding, stored_embedding)` in [`voice_pipeline.py`](../src/pipelines/voice_pipeline.py#L31) (since `Resemblyzer` returns unit-length vectors, dot product equals cosine similarity).

---

## 3. Verification Pair Construction (1:1 & Open-Set Evaluation)

Suppose you have $K$ enrolled people (1 enrollment sample each) and $Q$ query samples:
- **Genuine pairs ($Q$ total):** Each query compared against its *own* enrolled identity.
- **Impostor pairs ($Q \times (K - 1)$ total):** Each query compared against every *other* person's enrolled identity.

**Worked Example (Our 100-ID LFW Run):**
- `1,297` query images across `100` people → `1,297` genuine comparisons + `1,297 × 99 = 128,403` impostor comparisons (`129,700` total pairs).
- **Why raw pair accuracy is a trap:** Because `99%` of pairs are impostors, a broken classifier that rejects *everyone* would still score `99.0%` pair accuracy! Biometrics avoids this trap by separating errors on impostors (**FAR**) from errors on genuine users (**FRR**).

---

## 4. Core Biometric Verification Metrics

At any decision threshold $T$, every pair falls into one of four outcomes:

| Actual Pair Type | Model Accepts (passes $T$) | Model Rejects (fails $T$) |
| :--- | :--- | :--- |
| **Genuine** *(same person)* | **TP** (True Positive) | **FN** (False Negative) |
| **Impostor** *(different people)* | **FP** (False Positive) | **TN** (True Negative) |

### 4.1 False Accept Rate (FAR / FPR)
- **What it tells you:** How often an **impostor** gets wrongly accepted. Measures **security / anti-proxy protection**. Lower is safer.
- **Formula:**
  $$\text{FAR}(T) = \frac{\text{FP}}{\text{FP} + \text{TN}} = \frac{\text{Impostor pairs accepted at } T}{\text{Total impostor pairs}}$$
- **How `benchmark_pipelines.py` computes it:**
  - $L_2$ distance (`higher_is_match=False`): `np.mean(imp <= T)`
  - Cosine similarity (`higher_is_match=True`): `np.mean(imp >= T)`
- **Example from our run:** Out of `128,403` impostor face pairs at `L2 <= 0.60`, `~514` slipped through → `514 / 128,403 = 0.40%` FAR.

### 4.2 False Reject Rate (FRR / FNR)
- **What it tells you:** How often a **legitimate enrolled user** gets wrongly rejected. Measures **user friction**. Lower is smoother.
- **Formula:**
  $$\text{FRR}(T) = \frac{\text{FN}}{\text{FN} + \text{TP}} = \frac{\text{Genuine pairs rejected at } T}{\text{Total genuine pairs}}$$
- **How `benchmark_pipelines.py` computes it:**
  - $L_2$ distance: `np.mean(gen > T)`
  - Cosine similarity: `np.mean(gen < T)`
- **Example from our run:** Out of `1,297` genuine face pairs at `L2 <= 0.60`, `23` were rejected → `23 / 1,297 = 1.77%` FRR.

### 4.3 True Accept Rate (TAR / TPR / Recall)
- **What it tells you:** Percentage of genuine attempts that succeed at threshold $T$. Higher is better.
- **Formula:**
  $$\text{TAR}(T) = 1 - \text{FRR}(T) = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
- **Our numbers:** Face `98.23%` at `L2 <= 0.60`; Voice `96.91%` at `cos >= 0.71`.

### 4.4 Equal Error Rate (EER) & EER Threshold
- **What it tells you:** A **single, threshold-free error summary** of the model. As you tighten threshold $T$, `FAR` goes down while `FRR` goes up; **EER** is the exact crossing point where both error rates are equal. **Lower EER = stronger biometric model.**
- **Formula:** Find $T^*$ such that $\text{FAR}(T^*) = \text{FRR}(T^*)$:
  $$\text{EER} = \text{FAR}(T^*) = \text{FRR}(T^*)$$
- **How `benchmark_pipelines.py` computes it:**
  1. Negate $L_2$ scores (`roc_scores = -raw_scores`) so higher always means stronger match.
  2. Call `fpr, tpr, roc_thresholds = roc_curve(y_true, roc_scores)` and `fnr = 1.0 - tpr`.
  3. Pick `eer_idx = np.nanargmin(np.abs(fpr - fnr))`.
  4. `eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0`, and `eer_threshold` is the corresponding score at `eer_idx`.
- **Our numbers:** Face **`1.38%`** (`T* = 0.6299` L2); Voice **`3.35%`** (`T* = 0.7109` cosine on clean speech).

### 4.5 ROC Curve & ROC-AUC
- **What it tells you:** **ROC** plots `TAR (TPR)` vs. `FAR (FPR)` across all possible thresholds. **ROC-AUC** summarizes the curve into one number in $[0, 1]$ (`0.5` = random coin flip, `1.0` = zero overlap between genuine & impostor scores).
- **Probabilistic meaning:** If you pick 1 random genuine pair and 1 random impostor pair, `ROC-AUC` is the probability the model ranks the genuine pair higher.
- **Formula:**
  $$\text{ROC-AUC} = \int_0^1 \text{TPR}(\text{FPR})\, d(\text{FPR})$$
- **Our numbers:** Face **`0.9962`** (100 LFW IDs); Voice **`0.9962`** (26 Mini-LibriSpeech speakers).

### 4.6 TAR @ 1% FAR and TAR @ 0.1% FAR
- **What it tells you:** High-security operating points. Instead of looking at the whole ROC curve, you fix the maximum tolerable false accept rate at `1%` (`10⁻²`) or `0.1%` (`10⁻³`) and measure how many genuine users still pass.
- **Formula:**
  $$\text{TAR@}\alpha\text{FAR} = \max\big\{\text{TPR}(T) \;\big|\; \text{FPR}(T) \le \alpha\big\}, \quad \alpha \in \{0.01, 0.001\}$$
- **How `benchmark_pipelines.py` computes it:** `valid = np.where(fpr <= alpha)[0]; tar = tpr[valid[-1]]`.
- **Our numbers:**
  - Face: **`98.38%`** @ `1%` FAR, **`96.76%`** @ `0.1%` FAR.
  - Voice (clean): **`90.73%`** @ `1%` FAR, **`81.18%`** @ `0.1%` FAR.

---

## 5. Detection & Closed-Set Identification Metrics

### 5.1 Face Detection Rate (Detector Recall)
- **What it tells you:** Fraction of images where `dlib.get_frontal_face_detector()(img, 1)` finds a face box. Detection failures happen *before* embedding extraction—usually due to tiny faces (`< 40×40` px), side profiles (`> 25–30°` yaw), or backlighting.
- **Formula:**
  $$\text{Detection Rate} = \frac{\text{Images with } \ge 1 \text{ detected face}}{\text{Total images}} \times 100\%$$
- **Our number:** **`99.43%`** (`1,397 / 1,405` on 100 LFW IDs).

### 5.2 Closed-Set Top-1 Identification Accuracy
- **What it tells you:** Given a query that **definitely belongs** to one of the $K$ enrolled students, how often the #1 predicted identity is right (using **1-shot enrollment** = only 1 reference sample per student).
- **Formula:**
  $$\text{Top-1 Accuracy} = \frac{1}{Q} \sum_{j=1}^{Q} \mathbb{1}\!\left[\hat{y}_j = y_j\right] \times 100\%$$
- **Our numbers:** Face Linear SVC **`97.76%`** (100 classes); Voice cosine 1-NN **`95.22%`** (26 speakers).

### 5.3 Macro-F1 Score (`svc_macro_f1`)
- **What it tells you:** Average $F_1$ across all $K$ classes with **equal weight per person**, preventing high-count classes (like celebrities with 50+ photos in LFW) from masking poor accuracy on rare classes (5 photos).
- **Formula:** For each student class $c \in \{1, \dots, K\}$:
  $$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}, \quad \text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \quad F_{1,c} = \frac{2\,\text{Precision}_c\,\text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$
  $$\text{Macro-F1} = \frac{1}{K} \sum_{c=1}^{K} F_{1,c}$$
- **Worked mini-example:** If Class A (50 images) has $F_1 = 0.99$ and Class B (5 images) has $F_1 = 0.70$, weighted accuracy looks like `~0.96`, whereas **Macro-F1** reports `(0.99 + 0.70) / 2 = 0.845`—immediately exposing weakness on Class B.
- **Our number:** **`0.9578`** across 100 LFW classes.

### 5.4 Hybrid SVC + L2 Gate Accuracy (`hybrid_svc_l2_accuracy_percent`)
- **What it tells you:** Accuracy of the full production decision rule in [`face_pipeline.py`](../src/pipelines/face_pipeline.py#L88-L99): the Linear SVC must choose the right class **AND** the embedding's $L_2$ distance must satisfy `<= 0.60`.
- **Formula:**
  $$\text{Hybrid Acc} = \frac{1}{Q} \sum_{j=1}^{Q} \mathbb{1}\!\left[\hat{y}_j = y_j \;\land\; d_{L_2}(\mathbf{e}_{\text{enroll},\hat{y}_j}, \mathbf{e}_{j}) \le 0.60\right] \times 100\%$$
- **Our number:** **`97.30%`** (vs. `97.76%` raw SVC — only `0.46%` lost to the strict `0.60` security gate).

---

## 6. Audio Robustness & CPU Latency Metrics

### 6.1 Signal-to-Noise Ratio (SNR in dB)
- **What it tells you:** Ratio of speech signal power to noise power on a logarithmic decibel scale.
- **Formula:**
  $$\text{SNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{P_{\text{signal}}}{P_{\text{noise}}}\right), \qquad P_{\text{noise}} = \frac{P_{\text{signal}}}{10^{\text{SNR}_{\text{dB}} / 10}}$$
- **How `benchmark_pipelines.py` simulates it:** `sig_power = mean(audio**2)`, then draws Gaussian noise $\mathcal{N}(0, \sqrt{P_{\text{noise}}})$ and clips to `[-1.0, 1.0]`.
  - `20 dB` = signal is **$100\times$** stronger than noise (light room hum).
  - `10 dB` = signal is **$10\times$** stronger than noise (busy classroom).
  - `5 dB` = signal is **$\sim 3.16\times$** stronger than noise (loud background chatter).

### 6.2 Cold-Start Load vs. Warm Percentile Latency (`min`, `mean`, `p50`, `p95`)
- **Cold-start load (`cold_start_load_ms`):** One-time disk-to-RAM model initialization (`dlib` ~`1.09–1.30 s`, `Resemblyzer` ~`30–49 ms`). Cached once via `@st.cache_resource` so normal requests never pay it again.
- **Why `p50` and `p95` beat `mean`:** If 19 runs take `130 ms` and 1 GC spike takes `400 ms`, `mean` shifts upward while **`p50` (median)** shows the typical frame latency and **`p95`** guarantees that 95% of runs finish under that ceiling.
- **Our numbers:** Face **`134.94 ms` p50 / `169.51 ms` p95** (`250×250` frame); Voice **`131.45 ms` p50 / `135.66 ms` p95** (`2.0 s` clip).

---

## 7. Other Important Biometric & ML Metrics (For Interviews)

| Metric | Formula / Meaning | Why Interviewers Ask About It |
| :--- | :--- | :--- |
| **DET Curve** *(Detection Error Tradeoff)* | Plots `FRR` vs. `FAR` on normal-deviate (probit) axes | Expands the `0.01%–5%` low-error region where ROC curves look nearly flat near `y = 1.0` |
| **Decidability Index ($d'$)** | $d' = \dfrac{\|\mu_{\text{gen}} - \mu_{\text{imp}}\|}{\sqrt{\tfrac{1}{2}(\sigma_{\text{gen}}^2 + \sigma_{\text{imp}}^2)}}$ | Quantifies how many standard deviations separate genuine and impostor score means |
| **Precision-Recall AUC (PR-AUC)** | Area under Precision ($\frac{\text{TP}}{\text{TP}+\text{FP}}$) vs. Recall ($\text{TAR}$) | More informative than ROC-AUC under extreme class imbalance (`1000:1` impostors) because Precision directly penalizes false accepts |
| **Open-Set FPIR & FNIR** | **FPIR:** unknown visitor matches *some* enrolled ID above threshold<br>**FNIR:** enrolled user is rejected or misidentified | Standard NIST FRVT open-set evaluation—tests both classification *and* unknown rejection in one sweep |
| **True Reject Rate (TRR / Specificity)** | $\text{TRR} = 1 - \text{FAR} = \dfrac{\text{TN}}{\text{TN} + \text{FP}}$ | Fraction of impostors correctly blocked (`99.60%` for SnapClass Face at `L2 ≤ 0.60`) |
| **Throughput (FPS / QPS)** | $\text{FPS} = \dfrac{1000}{\text{latency\_ms}}$ | At `134.94 ms` p50 (`250×250`), single-face CPU throughput is `~7.4 FPS` |
| **Eye Aspect Ratio (EAR)** *(Liveness)* | $\text{EAR} = \dfrac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2\|p_1 - p_4\|}$ | Uses 68-point eye landmarks to detect natural blinks vs. printed photo spoofing |
