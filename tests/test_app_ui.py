"""Headless Streamlit UI and connection-checkpoint tests using AppTest."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from src.database.config import clear_supabase_connection_cache

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class TestAppUI(unittest.TestCase):
    def setUp(self) -> None:
        clear_supabase_connection_cache()

    def test_database_checkpoint_blocks_when_unreachable(self) -> None:
        with patch(
            "src.database.config._probe_supabase_connection",
            side_effect=httpx.ConnectError("Name or service not known"),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 1)
            self.assertIn("Cannot reach the Supabase server", at.error[0].value)
            retry_btn = at.button(key="retry_supabase_connection")
            self.assertIsNotNone(retry_btn)

            retry_btn.click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 1)

    def test_connected_home_screen_and_portal_routing(self) -> None:
        with patch("src.database.config._probe_supabase_connection", return_value=True):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 0)
            self.assertEqual(at.session_state["login_type"], None)

            student_btn = next(b for b in at.button if "Student Portal" in b.label)
            student_btn.click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["login_type"], "student")

    def test_mid_session_connect_error_shows_checkpoint(self) -> None:
        with (
            patch("src.database.config._probe_supabase_connection", return_value=True),
            patch(
                "src.screens.home_screen.st.header",
                side_effect=httpx.ConnectError("Connection dropped"),
            ),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 1)
            self.assertIn("Cannot reach the Supabase server", at.error[0].value)

    def test_student_dashboard_welcome_and_subject_card_contrast(self) -> None:
        def script() -> None:
            import streamlit as st

            st.session_state.student_data = {"student_id": 1, "name": "Ada"}
            from src.components.subject_card import subject_card
            from src.screens.student_screen import student_screen

            student_screen()
            subject_card(
                name="Computer Vision",
                code="CS402",
                section="B",
                stats=[("📅", "Total", 10), ("✅", "Attended", 9)],
            )

        with (
            patch("src.screens.student_screen.get_student_subjects", return_value=[]),
            patch(
                "src.screens.student_screen.get_student_attendance",
                return_value=[
                    {
                        "subject_id": 10,
                        "timestamp": "2026-12-01T10:00:00",
                        "is_present": True,
                        "subjects": {"name": "Deep Learning", "subject_code": "CS501"},
                    },
                    {
                        "subject_id": 10,
                        "timestamp": "2026-11-30T10:00:00",
                        "is_present": False,
                        "subjects": {"name": "Deep Learning", "subject_code": "CS501"},
                    },
                ],
            ),
        ):
            at = AppTest.from_function(script, default_timeout=15).run()

            self.assertFalse(at.exception)
            self.assertTrue(any("Welcome, Ada" in s.value for s in at.subheader))
            self.assertTrue(
                any("color: #0f172a !important;" in m.value for m in at.markdown)
            )
            self.assertTrue(
                any('<b style="color:#0f172a;">10</b> Total' in m.value for m in at.markdown)
            )
            self.assertEqual(len(at.dataframe), 1)
            hist_df = at.dataframe[0].value
            self.assertEqual(len(hist_df), 2)
            self.assertEqual(list(hist_df["Status"]), ["✅ Present", "❌ Absent"])

            at.segmented_control(key="student_session_status_filter").set_value("Present").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.dataframe[0].value), 1)
            self.assertEqual(at.dataframe[0].value.iloc[0]["Status"], "✅ Present")

    def test_teacher_attendance_records_tab(self) -> None:
        def script() -> None:
            import streamlit as st

            st.session_state.teacher_data = {"teacher_id": 7, "name": "Prof. Ada"}
            st.session_state.current_teacher_tab = "attendance_records"
            from src.screens.teacher_screen import teacher_screen

            teacher_screen()

        fake_records = [
            {
                "student_id": 101,
                "timestamp": "2026-12-01T10:00:00",
                "is_present": True,
                "students": {"name": "Alice"},
                "subjects": {"name": "Deep Learning", "subject_code": "CS501"},
            },
            {
                "student_id": 102,
                "timestamp": "2026-12-01T10:00:00",
                "is_present": False,
                "students": {"name": "Bob"},
                "subjects": {"name": "Deep Learning", "subject_code": "CS501"},
            },
        ]
        with patch(
            "src.screens.teacher_screen.get_attendance_for_teacher",
            return_value=fake_records,
        ):
            at = AppTest.from_function(script, default_timeout=15).run()

            self.assertFalse(at.exception)
            self.assertEqual(len(at.dataframe), 1)
            df = at.dataframe[0].value
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["Subject"], "Deep Learning")
            self.assertEqual(df.iloc[0]["Attendance Stats"], "✅1/2 Students")

            at.button(key="teacher_view_session_details_btn").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.dataframe), 3)
            present_df = at.dataframe[1].value
            absent_df = at.dataframe[2].value
            self.assertEqual(list(present_df["Student Name"]), ["Alice"])
            self.assertEqual(list(absent_df["Student Name"]), ["Bob"])


if __name__ == "__main__":
    unittest.main()
