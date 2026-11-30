"""Unit tests for SnapClass biometric pipelines and benchmark metric math."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.benchmark_pipelines import compute_biometric_metrics
from src.pipelines import face_pipeline, voice_pipeline


class TestBiometricMetrics(unittest.TestCase):
    def test_perfect_separation_distance_scores(self) -> None:
        metrics = compute_biometric_metrics(
            genuine_scores=[0.15, 0.25, 0.35],
            impostor_scores=[0.85, 0.95, 1.05],
            higher_is_match=False,
            operating_threshold=0.60,
        )
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["eer_percent"], 0.0)
        self.assertEqual(metrics["far_at_operating_percent"], 0.0)
        self.assertEqual(metrics["frr_at_operating_percent"], 0.0)
        self.assertEqual(metrics["tar_at_operating_percent"], 100.0)

    def test_similarity_scores_threshold(self) -> None:
        metrics = compute_biometric_metrics(
            genuine_scores=[0.80, 0.70, 0.50],
            impostor_scores=[0.20, 0.40, 0.75],
            higher_is_match=True,
            operating_threshold=0.65,
        )
        self.assertEqual(metrics["genuine_pairs"], 3)
        self.assertEqual(metrics["impostor_pairs"], 3)
        self.assertAlmostEqual(metrics["far_at_operating_percent"], 33.33, places=2)
        self.assertAlmostEqual(metrics["frr_at_operating_percent"], 33.33, places=2)

    def test_requires_non_empty_scores(self) -> None:
        with self.assertRaises(ValueError):
            compute_biometric_metrics([], [0.9], higher_is_match=False, operating_threshold=0.6)


class TestFacePipeline(unittest.TestCase):
    def test_predict_attendance_no_enrolled_students(self) -> None:
        face_pipeline.get_trained_model.clear()
        with (
            patch("src.pipelines.face_pipeline.get_face_embeddings", return_value=[np.zeros(128)]),
            patch("src.pipelines.face_pipeline.get_all_students", return_value=[]),
        ):
            detected, all_students, num_faces = face_pipeline.predict_attendance(
                np.zeros((64, 64, 3), dtype=np.uint8)
            )
        self.assertEqual(detected, {})
        self.assertEqual(all_students, [])
        self.assertEqual(num_faces, 1)

    def test_predict_attendance_accepts_match_and_rejects_impostor(self) -> None:
        face_pipeline.get_trained_model.clear()
        emb_s1 = np.zeros(128, dtype=np.float64)
        emb_s1[0] = 1.0
        emb_s2 = np.zeros(128, dtype=np.float64)
        emb_s2[1] = 1.0

        fake_students = [
            {"student_id": 101, "face_embedding": emb_s1.tolist()},
            {"student_id": 102, "face_embedding": emb_s2.tolist()},
        ]
        # Query 1 is close to student 101 (L2 = 0.05 <= 0.60); Query 2 is an unknown impostor (L2 > 0.60).
        query_match = emb_s1.copy()
        query_match[2] = 0.05
        query_impostor = np.zeros(128, dtype=np.float64)
        query_impostor[0] = 0.1
        query_impostor[10] = 0.9

        with (
            patch("src.pipelines.face_pipeline.get_all_students", return_value=fake_students),
            patch(
                "src.pipelines.face_pipeline.get_face_embeddings",
                return_value=[query_match, query_impostor],
            ),
        ):
            detected, all_students, num_faces = face_pipeline.predict_attendance(
                np.zeros((64, 64, 3), dtype=np.uint8)
            )

        self.assertEqual(all_students, [101, 102])
        self.assertEqual(num_faces, 2)
        self.assertEqual(detected, {101: True})


class TestVoicePipeline(unittest.TestCase):
    def test_identify_speaker_threshold(self) -> None:
        candidates = {
            1: np.array([1.0, 0.0, 0.0]),
            2: np.array([0.0, 1.0, 0.0]),
        }
        sid, score = voice_pipeline.identify_speaker(
            np.array([0.9, 0.1, 0.0]), candidates, threshold=0.65
        )
        self.assertEqual(sid, 1)
        self.assertAlmostEqual(score, 0.9)

        unknown_sid, low_score = voice_pipeline.identify_speaker(
            np.array([0.3, 0.3, 0.9]), candidates, threshold=0.65
        )
        self.assertIsNone(unknown_sid)
        self.assertAlmostEqual(low_score, 0.3)

    def test_processed_bulk_audio_tracks_best_score_per_speaker(self) -> None:
        sr = 16000
        audio = np.ones(sr * 3, dtype=np.float32)
        segments = np.array([[0, sr], [sr, sr * 2], [sr * 2, sr * 3]])

        fake_encoder = MagicMock()
        fake_encoder.embed_utterance.side_effect = [
            np.array([0.75, 0.0]),  # speaker 1 first hit
            np.array([0.92, 0.0]),  # speaker 1 stronger hit (should overwrite 0.75)
            np.array([0.0, 0.85]),  # speaker 2 hit
        ]
        candidates = {
            1: np.array([1.0, 0.0]),
            2: np.array([0.0, 1.0]),
        }

        with (
            patch("src.pipelines.voice_pipeline.load_voice_encoder", return_value=fake_encoder),
            patch("src.pipelines.voice_pipeline.librosa.load", return_value=(audio, sr)),
            patch("src.pipelines.voice_pipeline.librosa.effects.split", return_value=segments),
            patch("src.pipelines.voice_pipeline.preprocess_wav", side_effect=lambda x: x),
        ):
            results = voice_pipeline.processed_bulk_audio(b"fake-wav", candidates, threshold=0.65)

        self.assertEqual(set(results.keys()), {1, 2})
        self.assertAlmostEqual(results[1], 0.92)
        self.assertAlmostEqual(results[2], 0.85)


if __name__ == "__main__":
    unittest.main()
