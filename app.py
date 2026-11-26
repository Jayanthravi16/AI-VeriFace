import httpx
import streamlit as st
from postgrest.exceptions import APIError

from src.components.dialog_auto_enroll import auto_enroll_dialog
from src.database.config import (
    check_supabase_connection,
    clear_supabase_connection_cache,
    format_supabase_error,
)
from src.screens.home_screen import home_screen
from src.screens.student_screen import student_screen
from src.screens.teacher_screen import teacher_screen


def _render_connection_checkpoint_error(message: str) -> None:
    """Display a friendly database connectivity alert with a retry button and halt."""
    st.error(
        message,
        title="Database server unreachable",
        icon=":material/cloud_off:",
    )
    st.info(
        "If you are on a Supabase free plan, open your Supabase dashboard to unpause "
        "the project, or check your internet connection, then click **Retry connection**.",
        icon=":material/info:",
    )
    if st.button(
        "Retry connection",
        type="primary",
        icon=":material/refresh:",
        key="retry_supabase_connection",
    ):
        clear_supabase_connection_cache()
        st.rerun()
    st.stop()


def main():
    st.set_page_config(
        page_title="SnapClass - Making Attendance faster using AI",
        page_icon="https://i.ibb.co/YTYGn5qV/logo.png",
    )

    is_connected, error_message = check_supabase_connection()
    if not is_connected:
        _render_connection_checkpoint_error(
            error_message or "Unable to connect to the Supabase server."
        )

    if "login_type" not in st.session_state:
        st.session_state["login_type"] = None

    try:
        match st.session_state["login_type"]:
            case "teacher":
                teacher_screen()

            case "student":
                student_screen()

            case None:
                home_screen()

        join_code = st.query_params.get("join-code")
        if join_code:
            if st.session_state.login_type != "student":
                st.session_state.login_type = "student"
                st.rerun()
            if st.session_state.get("is_logged_in") and st.session_state.get("user_role") == "student":
                auto_enroll_dialog(join_code)
    except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPError, APIError) as exc:
        clear_supabase_connection_cache()
        _render_connection_checkpoint_error(format_supabase_error(exc))


main()