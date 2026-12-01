"""Standalone benchmark suite for SnapClass Face & Voice pipelines.

Computes biometric verification metrics (FAR, FRR, EER, ROC-AUC, TAR@1%FAR),
closed-set identification metrics (Top-1 accuracy, Macro-F1), optional noisy-audio
SNR robustness sweeps, and CPU p50/p95 latency breakdowns.

Examples:
    # Run CPU cold-load and warm p50/p95 latency benchmark only:
    ./lenv/bin/python scripts/benchmark_pipelines.py

    # Evaluate face pipeline on LFW (requires internet on first download):
    ./lenv/bin/python scripts/benchmark_pipelines.py --lfw --max-lfw-people 25

    # Evaluate on custom local folders (<root>/<person_name>/*):
    ./lenv/bin/python scripts/benchmark_pipelines.py \
        --face-dir ./eval_data/faces \
        --voice-dir ./eval_data/voices \
        --noise-snrs 20 10 5 \
        --json-out benchmark_results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import dlib
import face_recognition_models
import librosa
import numpy as np
from PIL import Image
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.svm import SVC


FACE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    """Return min, mean, p50, and p95 latencies in milliseconds."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def compute_biometric_metrics(
    genuine_scores: list[float],
    impostor_scores: list[float],
    higher_is_match: bool,
    operating_threshold: float,
) -> dict[str, Any]:
    """Compute ROC-AUC, EER, TAR@FAR=1%, and FAR/FRR at the operating threshold."""
    if not genuine_scores or not impostor_scores:
        raise ValueError("Need both genuine and impostor scores to compute biometric metrics.")

    gen = np.asarray(genuine_scores, dtype=np.float64)
    imp = np.asarray(impostor_scores, dtype=np.float64)

    y_true = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    raw_scores = np.concatenate([gen, imp])
    # Orient scores so larger values always indicate stronger match confidence for ROC.
    roc_scores = raw_scores if higher_is_match else -raw_scores

    fpr, tpr, roc_thresholds = roc_curve(y_true, roc_scores)
    fnr = 1.0 - tpr
    auc = float(roc_auc_score(y_true, roc_scores))

    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(roc_thresholds[eer_idx] if higher_is_match else -roc_thresholds[eer_idx])

    valid_1pct = np.where(fpr <= 0.01)[0]
    tar_at_1pct_far = float(tpr[valid_1pct[-1]]) if len(valid_1pct) else 0.0

    valid_01pct = np.where(fpr <= 0.001)[0]
    tar_at_01pct_far = float(tpr[valid_01pct[-1]]) if len(valid_01pct) else 0.0

    if higher_is_match:
        far_op = float(np.mean(imp >= operating_threshold))
        frr_op = float(np.mean(gen < operating_threshold))
    else:
        far_op = float(np.mean(imp <= operating_threshold))
        frr_op = float(np.mean(gen > operating_threshold))

    return {
        "genuine_pairs": int(len(gen)),
        "impostor_pairs": int(len(imp)),
        "roc_auc": round(auc, 4),
        "eer_percent": round(eer * 100.0, 2),
        "eer_threshold": round(eer_thresh, 4),
        "tar_at_1pct_far_percent": round(tar_at_1pct_far * 100.0, 2),
        "tar_at_01pct_far_percent": round(tar_at_01pct_far * 100.0, 2),
        "operating_threshold": operating_threshold,
        "far_at_operating_percent": round(far_op * 100.0, 2),
        "frr_at_operating_percent": round(frr_op * 100.0, 2),
        "tar_at_operating_percent": round((1.0 - frr_op) * 100.0, 2),
    }


def load_dlib_models_timed() -> tuple[Any, Any, Any, float]:
    """Load dlib detector, 68-landmark predictor, and ResNet face encoder."""
    t0 = time.perf_counter()
    detector = dlib.get_frontal_face_detector()
    sp = dlib.shape_predictor(face_recognition_models.pose_predictor_model_location())
    facerec = dlib.face_recognition_model_v1(face_recognition_models.face_recognition_model_location())
    load_ms = (time.perf_counter() - t0) * 1000.0
    return detector, sp, facerec, load_ms


def load_voice_encoder_timed() -> tuple[VoiceEncoder, float]:
    """Load Resemblyzer VoiceEncoder on CPU."""
    t0 = time.perf_counter()
    encoder = VoiceEncoder(device="cpu", verbose=False)
    load_ms = (time.perf_counter() - t0) * 1000.0
    return encoder, load_ms


def extract_first_face_embedding(
    image_np: np.ndarray,
    detector: Any,
    sp: Any,
    facerec: Any,
    upsample: int = 1,
) -> np.ndarray | None:
    """Detect faces and return the 128-D embedding of the first detected face."""
    faces = detector(image_np, upsample)
    if not faces:
        return None
    shape = sp(image_np, faces[0])
    descriptor = facerec.compute_face_descriptor(image_np, shape, 1)
    return np.asarray(descriptor, dtype=np.float64)


def collect_face_paths_from_dir(
    face_dir: Path,
    min_images: int = 2,
    max_people: int | None = None,
) -> dict[str, list[Path]]:
    """Index image paths grouped by subfolder identity without loading pixels into RAM."""
    dataset: dict[str, list[Path]] = {}
    for person_dir in sorted(p for p in face_dir.iterdir() if p.is_dir()):
        img_paths = [
            file_path
            for file_path in sorted(person_dir.iterdir())
            if file_path.is_file() and file_path.suffix.lower() in FACE_EXTS
        ]
        if len(img_paths) >= min_images:
            dataset[person_dir.name] = img_paths
            if max_people is not None and max_people > 0 and len(dataset) >= max_people:
                break
    return dataset


def ensure_lfw_funneled_dir(cache_dir: Path) -> Path:
    """Return the extracted LFW funneled directory, downloading via scikit-learn if missing."""
    lfw_funneled = cache_dir / "lfw_home" / "lfw_funneled"
    if not lfw_funneled.is_dir():
        from sklearn.datasets import fetch_lfw_people

        cache_dir.mkdir(parents=True, exist_ok=True)
        # Use strict filter + small resize only to trigger scikit-learn download/extract safely.
        _ = fetch_lfw_people(
            min_faces_per_person=100,
            color=False,
            resize=0.4,
            data_home=str(cache_dir),
        )
        gc.collect()
    return lfw_funneled


def collect_lfw_subset(
    max_people: int,
    cache_dir: Path,
    min_faces: int = 5,
) -> dict[str, list[Path]]:
    """Index LFW people image paths with >=min_faces images per identity (streaming-safe)."""
    lfw_funneled = ensure_lfw_funneled_dir(cache_dir)
    return collect_face_paths_from_dir(
        lfw_funneled,
        min_images=min_faces,
        max_people=max_people if max_people > 0 else None,
    )


def _load_rgb_image(item: Path | np.ndarray) -> np.ndarray:
    """Load an RGB uint8 numpy array from a Path or return an existing ndarray."""
    if isinstance(item, np.ndarray):
        return item
    with Image.open(item) as im:
        return np.asarray(im.convert("RGB"))


def evaluate_face_dataset(
    dataset: dict[str, Sequence[Path | np.ndarray]],
    detector: Any,
    sp: Any,
    facerec: Any,
    threshold: float,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Evaluate face detection rate, verification ROC/EER, and Linear SVC classification.

    Streams images one at a time and runs gc.collect() every `batch_size` identities
    to keep peak RAM low on memory-constrained machines.
    """
    total_images = 0
    detected_images = 0
    enrolled: dict[str, np.ndarray] = {}
    queries: list[tuple[str, np.ndarray]] = []

    items = list(dataset.items())
    for person_idx, (person, images) in enumerate(items, start=1):
        person_embs: list[np.ndarray] = []
        for item in images:
            total_images += 1
            img = _load_rgb_image(item)
            emb = extract_first_face_embedding(img, detector, sp, facerec)
            if emb is not None:
                detected_images += 1
                person_embs.append(emb)
        if len(person_embs) >= 2:
            enrolled[person] = person_embs[0]
            for q_emb in person_embs[1:]:
                queries.append((person, q_emb))
        if batch_size > 0 and person_idx % batch_size == 0:
            gc.collect()
            print(
                f"[face-eval] processed {person_idx}/{len(items)} identities "
                f"({detected_images}/{total_images} faces detected)",
                file=sys.stderr,
                flush=True,
            )

    if len(enrolled) < 2 or not queries:
        raise ValueError("Need at least 2 identities with >=2 detected faces each.")

    labels = sorted(enrolled.keys())
    x_train = np.vstack([enrolled[lbl] for lbl in labels])
    y_train = np.arange(len(labels))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    clf = SVC(kernel="linear", probability=True, class_weight="balanced")
    clf.fit(x_train, y_train)

    genuine_dists: list[float] = []
    impostor_dists: list[float] = []
    y_true_cls: list[int] = []
    y_pred_cls: list[int] = []
    hybrid_correct = 0

    for true_label, q_emb in queries:
        true_idx = label_to_idx[true_label]
        dists = np.linalg.norm(x_train - q_emb, axis=1)
        genuine_dists.append(float(dists[true_idx]))
        for idx, d in enumerate(dists):
            if idx != true_idx:
                impostor_dists.append(float(d))

        pred_idx = int(clf.predict([q_emb])[0])
        y_true_cls.append(true_idx)
        y_pred_cls.append(pred_idx)
        if pred_idx == true_idx and dists[pred_idx] <= threshold:
            hybrid_correct += 1

    bio_metrics = compute_biometric_metrics(
        genuine_scores=genuine_dists,
        impostor_scores=impostor_dists,
        higher_is_match=False,
        operating_threshold=threshold,
    )
    top1_acc = float(np.mean(np.asarray(y_true_cls) == np.asarray(y_pred_cls)))
    macro_f1 = float(f1_score(y_true_cls, y_pred_cls, average="macro"))

    return {
        "identities_evaluated": len(labels),
        "total_images": total_images,
        "detected_faces": detected_images,
        "detection_rate_percent": round((detected_images / total_images) * 100.0, 2),
        "queries_evaluated": len(queries),
        "svc_top1_accuracy_percent": round(top1_acc * 100.0, 2),
        "svc_macro_f1": round(macro_f1, 4),
        "hybrid_svc_l2_accuracy_percent": round((hybrid_correct / len(queries)) * 100.0, 2),
        "verification": bio_metrics,
    }


def add_white_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add zero-mean Gaussian noise at a target Signal-to-Noise Ratio (dB)."""
    sig_power = float(np.mean(audio**2))
    if sig_power <= 1e-12:
        return audio
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(audio.dtype)
    return np.clip(audio + noise, -1.0, 1.0)


def collect_audio_from_dir(
    voice_dir: Path,
    max_speakers: int = 0,
    max_clips_per_speaker: int = 0,
) -> dict[str, list[Path]]:
    """Index audio clip paths recursively under each speaker subfolder (streaming-safe)."""
    dataset: dict[str, list[Path]] = {}
    for speaker_dir in sorted(p for p in voice_dir.iterdir() if p.is_dir()):
        clip_paths = [
            file_path
            for file_path in sorted(speaker_dir.rglob("*"))
            if file_path.is_file() and file_path.suffix.lower() in AUDIO_EXTS
        ]
        if max_clips_per_speaker > 0:
            clip_paths = clip_paths[:max_clips_per_speaker]
        if len(clip_paths) >= 2:
            dataset[speaker_dir.name] = clip_paths
            if max_speakers > 0 and len(dataset) >= max_speakers:
                break
    return dataset


def _load_audio_clip(item: Path | np.ndarray) -> np.ndarray:
    """Load a 16 kHz mono float32 waveform from a Path or return an existing ndarray."""
    if isinstance(item, np.ndarray):
        return item.astype(np.float32, copy=False)
    audio, _ = librosa.load(item, sr=16000)
    return audio.astype(np.float32)


def evaluate_voice_dataset(
    dataset: dict[str, Sequence[Path | np.ndarray]],
    encoder: VoiceEncoder,
    threshold: float,
    snr_db: float | None = None,
    batch_size: int = 10,
) -> dict[str, Any]:
    """Evaluate speaker verification ROC/EER and Top-1 identification on clean or noisy audio."""
    rng = np.random.default_rng(42)
    enrolled: dict[str, np.ndarray] = {}
    queries: list[tuple[str, np.ndarray]] = []

    items = list(dataset.items())
    for speaker_idx, (speaker, clips) in enumerate(items, start=1):
        enroll_audio = _load_audio_clip(clips[0])
        if len(enroll_audio) == 0:
            continue
        enrolled[speaker] = encoder.embed_utterance(preprocess_wav(enroll_audio))
        for item in clips[1:]:
            clip = _load_audio_clip(item)
            if len(clip) == 0:
                continue
            q_audio = add_white_noise(clip, snr_db, rng) if snr_db is not None else clip
            q_wav = preprocess_wav(q_audio)
            if len(q_wav) == 0:
                continue
            queries.append((speaker, encoder.embed_utterance(q_wav)))
        if batch_size > 0 and speaker_idx % batch_size == 0:
            gc.collect()
            cond = "clean" if snr_db is None else f"SNR_{snr_db}dB"
            print(
                f"[voice-eval:{cond}] processed {speaker_idx}/{len(items)} speakers "
                f"({len(queries)} queries)",
                file=sys.stderr,
                flush=True,
            )

    if len(enrolled) < 2 or not queries:
        raise ValueError("Need at least 2 speakers with >=2 valid audio clips each.")

    labels = sorted(enrolled.keys())
    enroll_mat = np.vstack([enrolled[lbl] for lbl in labels])
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    genuine_sims: list[float] = []
    impostor_sims: list[float] = []
    top1_hits = 0

    for true_speaker, q_emb in queries:
        true_idx = label_to_idx[true_speaker]
        sims = enroll_mat @ q_emb
        genuine_sims.append(float(sims[true_idx]))
        for idx, sim in enumerate(sims):
            if idx != true_idx:
                impostor_sims.append(float(sim))
        if int(np.argmax(sims)) == true_idx:
            top1_hits += 1

    bio_metrics = compute_biometric_metrics(
        genuine_scores=genuine_sims,
        impostor_scores=impostor_sims,
        higher_is_match=True,
        operating_threshold=threshold,
    )

    return {
        "condition": "clean" if snr_db is None else f"SNR_{snr_db}dB",
        "speakers_evaluated": len(labels),
        "queries_evaluated": len(queries),
        "top1_identification_accuracy_percent": round((top1_hits / len(queries)) * 100.0, 2),
        "verification": bio_metrics,
    }


def benchmark_cpu_latency(
    detector: Any,
    sp: Any,
    facerec: Any,
    encoder: VoiceEncoder,
    runs: int,
    sample_face_img: np.ndarray | None = None,
) -> dict[str, Any]:
    """Profile CPU inference latencies across Face and Voice pipeline stages."""
    rng = np.random.default_rng(7)
    frame = (
        sample_face_img
        if sample_face_img is not None
        else rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
    )

    # Create synthetic 2.0s speech-like signal (harmonic + noise) so VAD retains frames.
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    speech_sim = (0.3 * np.sin(2 * np.pi * 180.0 * t) + 0.05 * rng.normal(size=t.shape)).astype(np.float32)

    # Fit a representative 30-student SVC to benchmark classification overhead.
    x_dummy = rng.normal(size=(30, 128))
    y_dummy = np.arange(30)
    clf = SVC(kernel="linear", probability=True, class_weight="balanced")
    clf.fit(x_dummy, y_dummy)
    dummy_face_rect = dlib.rectangle(160, 120, 320, 280)
    dummy_emb = rng.normal(size=(1, 128))

    # Warmup
    _ = detector(frame, 1)
    _ = sp(frame, dummy_face_rect)
    _ = encoder.embed_utterance(preprocess_wav(speech_sim))

    detect_ms: list[float] = []
    embed_ms: list[float] = []
    svc_ms: list[float] = []
    voice_pre_ms: list[float] = []
    voice_enc_ms: list[float] = []

    for _ in range(runs):
        t0 = time.perf_counter()
        faces = detector(frame, 1)
        t1 = time.perf_counter()
        rect = faces[0] if faces else dummy_face_rect
        shape = sp(frame, rect)
        _ = facerec.compute_face_descriptor(frame, shape, 1)
        t2 = time.perf_counter()
        _ = clf.predict(dummy_emb)
        t3 = time.perf_counter()

        detect_ms.append((t1 - t0) * 1000.0)
        embed_ms.append((t2 - t1) * 1000.0)
        svc_ms.append((t3 - t2) * 1000.0)

        v0 = time.perf_counter()
        wav = preprocess_wav(speech_sim)
        v1 = time.perf_counter()
        _ = encoder.embed_utterance(wav)
        v2 = time.perf_counter()

        voice_pre_ms.append((v1 - v0) * 1000.0)
        voice_enc_ms.append((v2 - v1) * 1000.0)

    face_total = [d + e + s for d, e, s in zip(detect_ms, embed_ms, svc_ms)]
    voice_total = [p + e for p, e in zip(voice_pre_ms, voice_enc_ms)]

    return {
        "runs": runs,
        "face_frame_shape": list(frame.shape),
        "face_hog_detect": summarize_latencies(detect_ms),
        "face_landmark_resnet_128d": summarize_latencies(embed_ms),
        "face_svc_30class_predict": summarize_latencies(svc_ms),
        "face_end_to_end": summarize_latencies(face_total),
        "voice_duration_sec": 2.0,
        "voice_preprocess_vad": summarize_latencies(voice_pre_ms),
        "voice_lstm_256d_encode": summarize_latencies(voice_enc_ms),
        "voice_end_to_end": summarize_latencies(voice_total),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark SnapClass Face & Voice pipelines.")
    parser.add_argument("--face-dir", type=Path, help="Folder of <person_name>/*.jpg|png images.")
    parser.add_argument("--lfw", action="store_true", help="Evaluate Face pipeline on LFW subset.")
    parser.add_argument(
        "--max-lfw-people",
        type=int,
        default=25,
        help="Max identities from LFW (default: 25; pass 0 for all >=5-image identities).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Run GC and log progress every N identities during face evaluation (default: 10).",
    )
    parser.add_argument(
        "--lfw-cache-dir",
        type=Path,
        default=Path("/tmp/scikit_learn_data"),
        help="Cache directory for scikit-learn LFW download (default: /tmp/scikit_learn_data).",
    )
    parser.add_argument("--voice-dir", type=Path, help="Folder of <speaker_name>/*.wav|mp3|flac clips.")
    parser.add_argument(
        "--max-voice-speakers",
        type=int,
        default=0,
        help="Max speaker folders to evaluate (default: 0 for all).",
    )
    parser.add_argument(
        "--max-voice-clips-per-speaker",
        type=int,
        default=0,
        help="Max audio clips per speaker (default: 0 for all).",
    )
    parser.add_argument("--face-threshold", type=float, default=0.60, help="Face L2 threshold (default: 0.60).")
    parser.add_argument("--voice-threshold", type=float, default=0.71, help="Voice cosine threshold (default: 0.71).")
    parser.add_argument("--noise-snrs", type=float, nargs="*", default=[], help="SNR dB levels for voice stress test.")
    parser.add_argument("--latency-runs", type=int, default=20, help="Warm runs for CPU p50/p95 timing (default: 20).")
    parser.add_argument("--skip-latency", action="store_true", help="Skip CPU latency profiling.")
    parser.add_argument("--json-out", type=Path, help="Optional JSON output file path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {}

    need_face = bool(args.face_dir or args.lfw or not args.skip_latency)
    need_voice = bool(args.voice_dir or not args.skip_latency)

    detector = sp = facerec = None
    dlib_load_ms: float | None = None
    if need_face:
        detector, sp, facerec, dlib_load_ms = load_dlib_models_timed()

    encoder: VoiceEncoder | None = None
    voice_load_ms: float | None = None
    if need_voice:
        encoder, voice_load_ms = load_voice_encoder_timed()

    report["cold_start_load_ms"] = {
        **({"dlib_models_ms": round(dlib_load_ms, 2)} if dlib_load_ms is not None else {}),
        **({"resemblyzer_cpu_ms": round(voice_load_ms, 2)} if voice_load_ms is not None else {}),
    }

    sample_face_img: np.ndarray | None = None

    if (args.face_dir or args.lfw) and detector is not None:
        face_dataset = (
            collect_face_paths_from_dir(args.face_dir)
            if args.face_dir
            else collect_lfw_subset(args.max_lfw_people, args.lfw_cache_dir)
        )
        first_group = next(iter(face_dataset.values()), [])
        if first_group and not args.skip_latency:
            sample_face_img = _load_rgb_image(first_group[0])
        report["face_evaluation"] = evaluate_face_dataset(
            face_dataset,
            detector,
            sp,
            facerec,
            args.face_threshold,
            batch_size=args.batch_size,
        )

    if args.voice_dir and encoder is not None:
        voice_dataset = collect_audio_from_dir(
            args.voice_dir,
            max_speakers=args.max_voice_speakers,
            max_clips_per_speaker=args.max_voice_clips_per_speaker,
        )
        voice_results = [
            evaluate_voice_dataset(
                voice_dataset,
                encoder,
                args.voice_threshold,
                snr_db=None,
                batch_size=args.batch_size,
            )
        ]
        for snr in args.noise_snrs:
            voice_results.append(
                evaluate_voice_dataset(
                    voice_dataset,
                    encoder,
                    args.voice_threshold,
                    snr_db=snr,
                    batch_size=args.batch_size,
                )
            )
        report["voice_evaluation"] = voice_results

    if not args.skip_latency and encoder is not None and detector is not None:
        report["cpu_latency"] = benchmark_cpu_latency(
            detector, sp, facerec, encoder, args.latency_runs, sample_face_img=sample_face_img
        )

    output_json = json.dumps(report, indent=2)
    print(output_json)

    if args.json_out:
        args.json_out.write_text(output_json + "\n", encoding="utf-8")
        print(f"\nSaved benchmark report to {args.json_out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
