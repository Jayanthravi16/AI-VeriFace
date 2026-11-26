import httpx
import streamlit as st
from postgrest.exceptions import APIError
from supabase import Client, ClientOptions, create_client


def _get_supabase_credentials() -> tuple[str, str]:
    """Read required Supabase URL and key from Streamlit secrets."""
    return st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"]


def _build_supabase_client() -> Client | None:
    """Create the shared Supabase client, returning None if secrets are unavailable."""
    try:
        url, key = _get_supabase_credentials()
    except Exception:
        return None
    return create_client(url, key, options=ClientOptions(postgrest_client_timeout=10))


supabase: Client | None = _build_supabase_client()


def format_supabase_error(exc: Exception) -> str:
    """Translate a Supabase or network exception into an actionable message."""
    if isinstance(exc, (KeyError, FileNotFoundError)):
        return "Missing `SUPABASE_URL` or `SUPABASE_KEY` in `.streamlit/secrets.toml`."
    if isinstance(exc, httpx.TimeoutException):
        return (
            "Timed out connecting to the Supabase server. The project may still be "
            "waking up or your network connection is slow."
        )
    if isinstance(exc, (httpx.ConnectError, httpx.HTTPError)):
        return (
            "Cannot reach the Supabase server (DNS or connection error). Your free-tier "
            "Supabase project may be paused due to inactivity, or you may be offline."
        )
    if isinstance(exc, APIError):
        return f"Supabase returned an API error ({exc.message}). Verify the project is active."
    return f"Unexpected database connection error: {exc}"


@st.cache_data(ttl=30, show_spinner=False)
def _probe_supabase_connection() -> bool:
    """Ping Supabase with a fast, non-retrying 1-row query to verify the server is awake."""
    url, key = _get_supabase_credentials()
    probe_client = create_client(
        url,
        key,
        options=ClientOptions(
            postgrest_client_timeout=4,
            postgrest_client_retry=False,
        ),
    )
    probe_client.table("students").select("student_id").limit(1).execute()
    return True


def check_supabase_connection() -> tuple[bool, str | None]:
    """Return `(True, None)` when Supabase is reachable, else `(False, reason)`."""
    try:
        _probe_supabase_connection()
        return True, None
    except Exception as exc:
        return False, format_supabase_error(exc)


def clear_supabase_connection_cache() -> None:
    """Clear the cached Supabase health check so the next run probes immediately."""
    _probe_supabase_connection.clear()
