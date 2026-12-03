"""
Streamlit dashboard for the Multimodal Attendance & Engagement Agent.

Integrates:
- `vision_module.py`: Face detection, student attendance matching, 3D head pose,
  and visual engagement scoring (0–100).
- `audio_module.py`: Classroom audio / video-track RMS energy and speech activity
  analysis into `audio_participation_score` (0–100).
- `agent_logic.py`: Rule-based AI agent generating session status, insight, and
  2–3 actionable recommendations.
"""

from __future__ import annotations

import html
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import altair as alt
import pandas as pd
import streamlit as st

from agent_logic import EngagementAgent, SessionAssessment

SUPPORTED_VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm", "m4v"]
SUPPORTED_AUDIO_TYPES = ["wav", "mp3", "flac", "ogg", "m4a", "aac"]
SUPPORTED_IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

# Executive corporate/academic palette
PALETTE = {
    "navy": "#16213E",
    "indigo": "#3730A3",
    "royal": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "emerald": "#059669",
    "slate_dark": "#0F172A",
    "slate_muted": "#475569",
    "border": "#E2E8F0",
    "bg_light": "#F5F7FB",
}


def _inject_theme() -> None:
    """Inject a clean, vibrant-yet-formal light theme across the dashboard."""
    st.markdown(
        """
        <style>
        /* App background and typography */
        .stApp {
            background-color: #F5F7FB;
            color: #0F172A;
        }
        [data-testid="stAppViewContainer"] {
            background-color: #F5F7FB;
        }
        [data-testid="stHeader"] {
            background-color: rgba(245, 247, 251, 0.85);
            backdrop-filter: blur(6px);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: #EEF2F8;
            border-right: 1px solid #D8E0EE;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #16213E;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.6rem 1rem;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1E40AF 0%, #1D4ED8 100%);
        }

        /* Executive header banner */
        .exec-header {
            background: linear-gradient(135deg, #16213E 0%, #1E3264 58%, #1D4ED8 100%);
            border-radius: 14px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 10px 26px rgba(22, 33, 62, 0.14);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .exec-header-kicker {
            color: #93C5FD;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }
        .exec-header-title {
            color: #FFFFFF;
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0;
        }
        .exec-header-subtitle {
            color: #E2E8F0;
            font-size: 0.94rem;
            margin-top: 0.4rem;
            margin-bottom: 0;
            max-width: 760px;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.45rem 0.95rem;
            border-radius: 999px;
            font-size: 0.84rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.15);
        }

        /* KPI cards */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid var(--accent, #2563EB);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            color: #475569;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }
        .kpi-value {
            color: #0F172A;
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 0.55rem;
        }
        .kpi-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }

        /* Panel cards */
        .panel-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }
        .panel-title {
            color: #16213E;
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }
        .panel-body {
            color: #334155;
            font-size: 0.94rem;
            line-height: 1.55;
            margin: 0;
        }

        /* Actionable suggestion cards */
        .suggestion-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid var(--sug-accent, #0D9488);
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.65rem;
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03);
        }
        .suggestion-num {
            min-width: 28px;
            height: 28px;
            border-radius: 999px;
            background-color: var(--sug-bg, #CCFBF1);
            color: var(--sug-accent, #0F766E);
            font-weight: 800;
            font-size: 0.85rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-top: 1px;
        }
        .suggestion-text {
            color: #1E293B;
            font-size: 0.94rem;
            line-height: 1.5;
        }

        /* Tabs polish */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background-color: #FFFFFF;
            padding: 0.4rem 0.6rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_colors(level_or_score: Any) -> tuple[str, str]:
    """Return `(background_hex, text_hex)` for a level label or numeric score."""
    if isinstance(level_or_score, str):
        norm = level_or_score.strip().lower()
        if norm in {"high", "highly engaged", "present", "ok"}:
            return "#CCFBF1", "#0F766E"
        if norm in {"moderate", "attentive & moderately interactive"}:
            return "#DBEAFE", "#1D4ED8"
        if norm in {"low", "silent", "partial"}:
            return "#FEF3C7", "#B45309"
        if norm in {"n/a", "no roster", "ready for analysis"}:
            return "#E2E8F0", "#334155"
        return "#FFE4E6", "#BE123C"

    score = float(level_or_score)
    if score >= 70.0:
        return "#CCFBF1", "#0F766E"
    if score >= 40.0:
        return "#DBEAFE", "#1D4ED8"
    if score > 0.0:
        return "#FEF3C7", "#B45309"
    return "#FFE4E6", "#BE123C"


def _render_header_banner(results: Optional[dict[str, Any]]) -> None:
    """Render the formal executive header banner with live session status badge."""
    if results is None:
        badge_text = "Ready for Analysis"
        badge_bg, badge_fg = "#E0E7FF", "#1E3A8A"
        dot_color = "#2563EB"
    else:
        assessment: SessionAssessment = results["assessment"]
        badge_text = assessment.status
        badge_bg, badge_fg = _badge_colors(assessment.combined_score)
        dot_color = badge_fg

    st.markdown(
        f"""
        <div class="exec-header">
            <div>
                <div class="exec-header-kicker">Classroom Intelligence Suite</div>
                <h1 class="exec-header-title">Multimodal Attendance &amp; Engagement Agent</h1>
                <p class="exec-header-subtitle">
                    Unified computer-vision attendance tracking, 3D head-orientation scoring,
                    acoustic participation analytics, and rule-based pedagogical guidance.
                </p>
            </div>
            <div>
                <span class="status-pill" style="background-color: {badge_bg}; color: {badge_fg};">
                    <span style="width: 9px; height: 9px; border-radius: 50%; background-color: {dot_color}; display: inline-block;"></span>
                    {html.escape(badge_text)}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(
    label: str,
    value: str,
    badge_text: str,
    accent_color: str,
    badge_key: Any,
) -> None:
    """Render a styled white KPI card with top accent bar and status pill."""
    badge_bg, badge_fg = _badge_colors(badge_key)
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent_color};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <span class="kpi-badge" style="background-color: {badge_bg}; color: {badge_fg};">
                {html.escape(badge_text)}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_panel_card(title: str, body: str, border_accent: Optional[str] = None) -> None:
    """Render a crisp white executive content card."""
    style = f"border-left: 4px solid {border_accent};" if border_accent else ""
    st.markdown(
        f"""
        <div class="panel-card" style="{style}">
            <div class="panel-title">{html.escape(title)}</div>
            <p class="panel-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _list_enrolled_students(students_dir: Path) -> list[tuple[str, list[Path]]]:
    """Discover student reference photos in `data/students` (flat files or subfolders)."""
    if not students_dir.exists():
        return []

    ext_set = {f".{ext}" for ext in SUPPORTED_IMAGE_TYPES}
    students: list[tuple[str, list[Path]]] = []
    for entry in sorted(students_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in ext_set:
            students.append((entry.stem, [entry]))
        elif entry.is_dir():
            imgs = [
                p
                for p in sorted(entry.rglob("*"))
                if p.is_file() and p.suffix.lower() in ext_set
            ]
            if imgs:
                students.append((entry.name, imgs))
    return students


def _save_uploaded_temp_file(uploaded_file: Any) -> Path:
    """Persist a Streamlit `UploadedFile` to a temporary file and return its path."""
    suffix = Path(uploaded_file.name).suffix or ".tmp"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return Path(tmp.name)


def _save_student_photos(uploaded_photos: list[Any], students_dir: Path) -> int:
    """Save uploaded student reference images into `students_dir`."""
    students_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for photo in uploaded_photos:
        target_path = students_dir / Path(photo.name).name
        target_path.write_bytes(photo.getbuffer())
        saved += 1
    return saved


def _run_multimodal_pipeline(
    vision_source: Optional[Any],
    audio_source: Optional[Any],
    students_dir: Path,
    attendance_csv: Path,
    frame_stride: int,
    max_frames: Optional[int],
    duration_seconds: Optional[float],
    max_preview_frames: int,
    match_threshold: float,
    run_vision: bool,
    run_audio: bool,
) -> dict[str, Any]:
    """Execute vision, audio, and rule-based agent pipelines with full fault tolerance."""
    errors: list[str] = []
    warnings_list: list[str] = []

    attendance_df = pd.DataFrame()
    visual_score: Optional[float] = None
    per_frame_scores: list[float] = []
    preview_frames: list[Any] = []

    # 1. Vision Pipeline
    if run_vision and vision_source is not None:
        try:
            from vision_module import run_vision_pipeline

            vision_result = run_vision_pipeline(
                source=vision_source,
                students_dir=students_dir,
                attendance_csv=attendance_csv,
                frame_stride=frame_stride,
                max_frames=max_frames,
                duration_seconds=duration_seconds,
                max_preview_frames=max_preview_frames,
                preview_color_space="RGB",
                match_threshold=match_threshold,
                show_window=False,
            )
            attendance_df = vision_result.attendance_df
            visual_score = float(vision_result.overall_engagement_score)
            per_frame_scores = list(vision_result.per_frame_scores)
            preview_frames = list(vision_result.preview_frames)
        except ImportError as exc:
            errors.append(
                f"Vision dependencies could not be imported ({exc}). "
                "Install `opencv-python`, `mediapipe`, `numpy`, and `pandas` to enable visual analysis."
            )
        except Exception as exc:
            errors.append(f"Vision analysis failed: {exc}")
    elif run_vision:
        warnings_list.append("No video or webcam source provided; visual analysis was skipped.")

    # 2. Audio Pipeline
    audio_score: Optional[float] = None
    audio_summary = "Audio analysis was not run."
    audio_metrics = None

    if run_audio:
        try:
            from audio_module import AudioAnalyzer

            audio_analysis = AudioAnalyzer().analyze_detailed(audio_source)
            audio_score = float(audio_analysis.audio_participation_score)
            audio_summary = audio_analysis.summary
            audio_metrics = audio_analysis.metrics
        except ImportError as exc:
            errors.append(
                f"Audio dependencies could not be imported ({exc}). "
                "Install `librosa` and `numpy` to enable audio analysis."
            )
            audio_summary = "Audio analysis unavailable due to missing dependencies."
        except Exception as exc:
            warnings_list.append(f"Audio analysis encountered an issue: {exc}")
            audio_score = 0.0
            audio_summary = "Audio could not be processed; participation score defaulted to 0.0."

    # 3. Rule-Based AI Agent
    agent = EngagementAgent()
    assessment = agent.assess_detailed(
        visual_engagement_score=visual_score,
        audio_participation_score=audio_score,
    )

    return {
        "attendance_df": attendance_df,
        "attendance_csv_path": str(attendance_csv),
        "visual_score": visual_score,
        "per_frame_scores": per_frame_scores,
        "preview_frames": preview_frames,
        "audio_score": audio_score,
        "audio_summary": audio_summary,
        "audio_metrics": audio_metrics,
        "assessment": assessment,
        "errors": errors,
        "warnings": warnings_list,
    }


def _render_sidebar() -> dict[str, Any]:
    """Render sidebar controls for inputs, student gallery, and pipeline settings."""
    with st.sidebar:
        st.markdown("### Session Controls")
        st.caption("Configure classroom inputs, reference roster, and scoring options.")

        source_mode = st.radio(
            "Input Source Mode",
            options=[
                "Upload Video / Audio File",
                "Local File Path",
                "Webcam Capture",
            ],
            index=0,
        )

        uploaded_video = None
        uploaded_audio = None
        local_video_path = ""
        local_audio_path = ""
        webcam_index = 0
        webcam_duration = 10.0

        if source_mode == "Upload Video / Audio File":
            uploaded_video = st.file_uploader(
                "Classroom Video (optional)",
                type=SUPPORTED_VIDEO_TYPES,
                help="Used for visual attendance/engagement and audio extraction if no separate audio file is uploaded.",
            )
            uploaded_audio = st.file_uploader(
                "Separate Audio Clip (optional)",
                type=SUPPORTED_AUDIO_TYPES,
                help="Overrides the video audio track if provided, or runs audio-only analysis when no video is uploaded.",
            )
        elif source_mode == "Local File Path":
            local_video_path = st.text_input(
                "Video File Path (optional)",
                value="",
                placeholder="e.g. data/classroom_session.mp4",
            )
            local_audio_path = st.text_input(
                "Audio File Path (optional)",
                value="",
                placeholder="e.g. data/classroom_audio.wav",
            )
        else:
            webcam_index = int(
                st.number_input("Webcam Device Index", min_value=0, max_value=10, value=0, step=1)
            )
            webcam_duration = float(
                st.slider("Capture Duration (seconds)", min_value=3, max_value=60, value=10, step=1)
            )
            uploaded_audio = st.file_uploader(
                "Optional Classroom Audio Recording",
                type=SUPPORTED_AUDIO_TYPES,
                help="OpenCV webcam capture records video frames only; attach an audio clip if you also want audio scoring.",
            )

        st.divider()
        st.markdown("### Student Reference Gallery")
        students_dir_str = st.text_input("Reference Directory", value="data/students")
        students_dir = Path(students_dir_str)

        enrolled = _list_enrolled_students(students_dir)
        st.caption(f"Enrolled students detected: **{len(enrolled)}**")
        if enrolled:
            with st.expander("View Enrolled Roster", expanded=False):
                for student_id, photos in enrolled:
                    st.write(f"- `{student_id}` ({len(photos)} photo(s))")
        else:
            st.info("Add student photos (e.g. `alice_smith.jpg`) to `data/students` for attendance marking.")

        new_photos = st.file_uploader(
            "Enroll Student Photos",
            type=SUPPORTED_IMAGE_TYPES,
            accept_multiple_files=True,
            help="Filenames (without extension) are used as student identifiers.",
        )
        if new_photos and st.button("Save Photos to Gallery", width="stretch"):
            saved_count = _save_student_photos(new_photos, students_dir)
            st.success(f"Saved {saved_count} photo(s) to `{students_dir}`.")
            st.rerun()

        st.divider()
        with st.expander("Advanced Pipeline Settings", expanded=False):
            attendance_csv_str = st.text_input("Attendance CSV Output", value="attendance.csv")
            frame_stride = int(st.slider("Frame Stride (every Nth frame)", 1, 15, 5))
            max_frames_val = int(
                st.number_input("Max Processed Frames (0 = unlimited)", min_value=0, max_value=2000, value=60, step=10)
            )
            max_preview_frames = int(st.slider("Max Preview Frames", 1, 30, 12))
            match_threshold = float(st.slider("Face Match Threshold", 0.30, 0.85, 0.48, 0.02))

        st.markdown("")
        run_clicked = st.button("Run Multimodal Analysis", type="primary", width="stretch")

    return {
        "source_mode": source_mode,
        "uploaded_video": uploaded_video,
        "uploaded_audio": uploaded_audio,
        "local_video_path": local_video_path.strip(),
        "local_audio_path": local_audio_path.strip(),
        "webcam_index": webcam_index,
        "webcam_duration": webcam_duration,
        "students_dir": students_dir,
        "attendance_csv": Path(attendance_csv_str),
        "frame_stride": frame_stride,
        "max_frames": None if max_frames_val == 0 else max_frames_val,
        "max_preview_frames": max_preview_frames,
        "match_threshold": match_threshold,
        "run_clicked": run_clicked,
    }


def _build_score_comparison_chart(
    visual_score: Optional[float],
    audio_score: Optional[float],
    combined_score: float,
) -> alt.Chart:
    """Create a vibrant corporate bar chart comparing modality scores."""
    score_df = pd.DataFrame(
        [
            {
                "Metric": "Visual Engagement",
                "Score": visual_score if visual_score is not None else 0.0,
                "Status": f"{visual_score:.1f}" if visual_score is not None else "N/A",
                "Color": PALETTE["teal"],
            },
            {
                "Metric": "Audio Participation",
                "Score": audio_score if audio_score is not None else 0.0,
                "Status": f"{audio_score:.1f}" if audio_score is not None else "N/A",
                "Color": PALETTE["amber"],
            },
            {
                "Metric": "Combined Engagement",
                "Score": combined_score,
                "Status": f"{combined_score:.1f}",
                "Color": PALETTE["royal"],
            },
        ]
    )

    bars = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=30)
        .encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Score (0–100)"),
            y=alt.Y(
                "Metric:N",
                sort=["Visual Engagement", "Audio Participation", "Combined Engagement"],
                title=None,
            ),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Metric:N", "Status:N"],
        )
    )
    labels = bars.mark_text(align="left", dx=6, fontWeight="bold", color="#0F172A").encode(
        text="Status:N"
    )
    return (
        (bars + labels)
        .properties(height=220, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#334155", titleColor="#475569", gridColor="#E2E8F0")
    )


def _build_attendance_donut(attendance_df: pd.DataFrame) -> Optional[alt.Chart]:
    """Create an executive Present vs. Absent donut chart if attendance rows exist."""
    if attendance_df.empty or "status" not in attendance_df.columns:
        return None

    present_cnt = int((attendance_df["status"] == "Present").sum())
    absent_cnt = int((attendance_df["status"] != "Present").sum())
    if present_cnt + absent_cnt == 0:
        return None

    summary_df = pd.DataFrame(
        [
            {"Status": "Present", "Count": present_cnt, "Color": PALETTE["teal"]},
            {"Status": "Absent", "Count": absent_cnt, "Color": PALETTE["coral"]},
        ]
    )
    return (
        alt.Chart(summary_df)
        .mark_arc(innerRadius=54, outerRadius=88, padAngle=0.03)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Present", "Absent"],
                    range=[PALETTE["teal"], PALETTE["coral"]],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Status:N", "Count:Q"],
        )
        .properties(height=220, background="transparent")
        .configure_view(strokeWidth=0)
    )


def _build_timeline_chart(per_frame_scores: list[float]) -> alt.Chart:
    """Create a per-frame engagement area/line chart with target threshold line."""
    timeline_df = pd.DataFrame(
        {
            "Frame": list(range(1, len(per_frame_scores) + 1)),
            "Engagement": per_frame_scores,
        }
    )
    area = (
        alt.Chart(timeline_df)
        .mark_area(
            line={"color": PALETTE["royal"], "strokeWidth": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(37, 99, 235, 0.28)", offset=0),
                    alt.GradientStop(color="rgba(37, 99, 235, 0.02)", offset=1),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
        )
        .encode(
            x=alt.X("Frame:Q", title="Processed Frame #"),
            y=alt.Y("Engagement:Q", scale=alt.Scale(domain=[0, 100]), title="Engagement (0–100)"),
            tooltip=["Frame:Q", alt.Tooltip("Engagement:Q", format=".1f")],
        )
    )
    target_rule = (
        alt.Chart(pd.DataFrame({"Threshold": [70]}))
        .mark_rule(strokeDash=[5, 4], color=PALETTE["teal"], strokeWidth=1.5)
        .encode(y="Threshold:Q")
    )
    return (
        (area + target_rule)
        .properties(height=250, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#334155", titleColor="#475569", gridColor="#E2E8F0")
    )


def _build_student_engagement_chart(attendance_df: pd.DataFrame) -> Optional[alt.Chart]:
    """Create a per-student engagement bar chart for detected students."""
    if attendance_df.empty or "frames_detected" not in attendance_df.columns:
        return None
    detected = attendance_df[attendance_df["frames_detected"] > 0]
    if detected.empty or "avg_engagement_score" not in detected.columns:
        return None

    return (
        alt.Chart(detected)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=PALETTE["indigo"])
        .encode(
            x=alt.X("student_name:N", title="Student", sort="-y"),
            y=alt.Y("avg_engagement_score:Q", scale=alt.Scale(domain=[0, 100]), title="Avg Visual Score"),
            tooltip=["student_name:N", "frames_detected:Q", "avg_engagement_score:Q"],
        )
        .properties(height=250, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#334155", titleColor="#475569", gridColor="#E2E8F0")
    )


def _build_audio_split_chart(duration_sec: float, active_speech_sec: float) -> Optional[alt.Chart]:
    """Create a horizontal proportion bar showing active speech vs. quiet/background time."""
    if duration_sec <= 0.0:
        return None
    quiet_sec = max(0.0, duration_sec - active_speech_sec)
    split_df = pd.DataFrame(
        [
            {"Segment": "Active Speech", "Seconds": round(active_speech_sec, 2)},
            {"Segment": "Silence / Background", "Seconds": round(quiet_sec, 2)},
        ]
    )
    return (
        alt.Chart(split_df)
        .mark_bar(size=34, cornerRadius=6)
        .encode(
            x=alt.X("Seconds:Q", title="Duration (seconds)"),
            color=alt.Color(
                "Segment:N",
                scale=alt.Scale(
                    domain=["Active Speech", "Silence / Background"],
                    range=[PALETTE["teal"], "#CBD5E1"],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Segment:N", "Seconds:Q"],
        )
        .properties(height=120, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(labelColor="#334155", titleColor="#475569", gridColor="#E2E8F0")
    )


def _render_kpi_row(results: dict[str, Any]) -> None:
    """Render the 4 primary executive KPI cards."""
    assessment: SessionAssessment = results["assessment"]
    attendance_df: pd.DataFrame = results["attendance_df"]
    visual_score: Optional[float] = results["visual_score"]
    audio_score: Optional[float] = results["audio_score"]

    if not attendance_df.empty and "status" in attendance_df.columns:
        total_students = len(attendance_df)
        present_count = int((attendance_df["status"] == "Present").sum())
        att_pct = (present_count / total_students) * 100.0 if total_students > 0 else 0.0
        att_value = f"{present_count} / {total_students}"
        att_badge = f"{att_pct:.0f}% Present"
        att_key: Any = att_pct
    else:
        att_value = "N/A"
        att_badge = "No Roster"
        att_key = "No Roster"

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _render_kpi_card(
            label="Combined Engagement",
            value=f"{assessment.combined_score:.1f} / 100",
            badge_text=assessment.status,
            accent_color=PALETTE["royal"],
            badge_key=assessment.combined_score,
        )
    with col2:
        _render_kpi_card(
            label="Visual Engagement",
            value=f"{visual_score:.1f} / 100" if visual_score is not None else "N/A",
            badge_text=assessment.visual_level if visual_score is not None else "N/A",
            accent_color=PALETTE["teal"],
            badge_key=assessment.visual_level if visual_score is not None else "N/A",
        )
    with col3:
        _render_kpi_card(
            label="Audio Participation",
            value=f"{audio_score:.1f} / 100" if audio_score is not None else "N/A",
            badge_text=assessment.audio_level if audio_score is not None else "N/A",
            accent_color=PALETTE["amber"],
            badge_key=assessment.audio_level if audio_score is not None else "N/A",
        )
    with col4:
        _render_kpi_card(
            label="Class Attendance",
            value=att_value,
            badge_text=att_badge,
            accent_color=PALETTE["coral"],
            badge_key=att_key,
        )


def _render_overview_tab(results: dict[str, Any]) -> None:
    """Render high-level KPI breakdown, charts, and executive snapshot."""
    assessment: SessionAssessment = results["assessment"]
    attendance_df: pd.DataFrame = results["attendance_df"]
    visual_score: Optional[float] = results["visual_score"]
    audio_score: Optional[float] = results["audio_score"]

    chart_left, chart_right = st.columns([3, 2])
    with chart_left:
        st.markdown("#### Modality Score Breakdown")
        score_chart = _build_score_comparison_chart(
            visual_score=visual_score,
            audio_score=audio_score,
            combined_score=assessment.combined_score,
        )
        st.altair_chart(score_chart, width="stretch")

    with chart_right:
        st.markdown("#### Attendance Distribution")
        donut_chart = _build_attendance_donut(attendance_df)
        if donut_chart is not None:
            st.altair_chart(donut_chart, width="stretch")
        else:
            _render_panel_card(
                title="Roster Summary Unavailable",
                body=(
                    "No attendance records were generated for this run. "
                    "Add student reference photos in `data/students` and select a video or webcam source."
                ),
                border_accent=PALETTE["amber"],
            )

    st.markdown("")
    snap_left, snap_right = st.columns(2)
    with snap_left:
        _render_panel_card(
            title=f"AI Agent Insight — {assessment.status}",
            body=assessment.insight,
            border_accent=PALETTE["royal"],
        )
    with snap_right:
        _render_panel_card(
            title="Acoustic Activity Summary",
            body=results["audio_summary"],
            border_accent=PALETTE["teal"],
        )


def _render_attendance_vision_tab(results: dict[str, Any]) -> None:
    """Render attendance table, CSV export, visual timeline, and annotated previews."""
    attendance_df: pd.DataFrame = results["attendance_df"]
    per_frame_scores: list[float] = results["per_frame_scores"]
    preview_frames: list[Any] = results["preview_frames"]

    st.markdown("#### Student Attendance Register")
    if not attendance_df.empty:
        present_count = int((attendance_df["status"] == "Present").sum()) if "status" in attendance_df.columns else 0
        absent_count = len(attendance_df) - present_count
        st.caption(
            f"Enrolled: **{len(attendance_df)}** | Present: **{present_count}** | "
            f"Absent: **{absent_count}** | Saved to `{results['attendance_csv_path']}`"
        )
        st.dataframe(attendance_df, width="stretch", hide_index=True)

        csv_bytes = attendance_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download attendance.csv",
            data=csv_bytes,
            file_name=Path(results["attendance_csv_path"]).name or "attendance.csv",
            mime="text/csv",
        )
    else:
        _render_panel_card(
            title="No Attendance Records Generated",
            body=(
                "No enrolled student photos were matched or no video/webcam source was processed. "
                "Add student images to `data/students` and run a visual source."
            ),
            border_accent=PALETTE["amber"],
        )

    st.divider()
    st.markdown("#### Visual Engagement Analytics")
    vis_col1, vis_col2 = st.columns(2)
    with vis_col1:
        st.caption("Per-Frame Visual Engagement Timeline (dashed line = 70 target)")
        if per_frame_scores:
            st.altair_chart(_build_timeline_chart(per_frame_scores), width="stretch")
        else:
            st.info("No per-frame visual scores available for this session.")

    with vis_col2:
        st.caption("Average Visual Engagement by Student")
        student_chart = _build_student_engagement_chart(attendance_df)
        if student_chart is not None:
            st.altair_chart(student_chart, width="stretch")
        else:
            st.info("Per-student engagement chart appears once enrolled students are detected.")

    st.divider()
    st.markdown("#### Annotated Frame Previews")
    if preview_frames:
        st.caption(f"Showing {len(preview_frames)} processed frame(s) with bounding boxes and head-pose scores.")
        if len(preview_frames) > 1:
            selected_idx = st.slider(
                "Inspect Processed Frame",
                min_value=1,
                max_value=len(preview_frames),
                value=1,
            )
        else:
            selected_idx = 1

        st.image(
            preview_frames[selected_idx - 1],
            caption=f"Annotated Frame {selected_idx} of {len(preview_frames)}",
            width="stretch",
        )

        if len(preview_frames) > 1:
            st.markdown("**Sampled Frame Strip**")
            strip_frames = preview_frames[:6]
            cols = st.columns(len(strip_frames))
            for idx, (col, frame) in enumerate(zip(cols, strip_frames), start=1):
                col.image(frame, caption=f"Frame {idx}", width="stretch")
    else:
        st.info("No annotated preview frames available. Run a video file or webcam capture to view previews.")


def _render_audio_tab(results: dict[str, Any]) -> None:
    """Render classroom audio participation metrics, proportion chart, and summary."""
    audio_score: Optional[float] = results["audio_score"]
    audio_summary: str = results["audio_summary"]
    audio_metrics = results.get("audio_metrics")

    st.markdown("#### Acoustic Participation Overview")
    _render_panel_card(
        title="Audio Activity Summary",
        body=audio_summary,
        border_accent=PALETTE["teal"],
    )

    if audio_metrics is not None:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _render_kpi_card(
                label="Audio Score",
                value=f"{audio_score:.1f} / 100" if audio_score is not None else "N/A",
                badge_text=audio_metrics.status.upper(),
                accent_color=PALETTE["amber"],
                badge_key=audio_metrics.status,
            )
        with m2:
            _render_kpi_card(
                label="Clip Duration",
                value=f"{audio_metrics.duration_sec:.1f} s",
                badge_text=f"{audio_metrics.sample_rate} Hz",
                accent_color=PALETTE["royal"],
                badge_key="N/A",
            )
        with m3:
            _render_kpi_card(
                label="Speech Activity",
                value=f"{audio_metrics.speech_activity_pct:.1f}%",
                badge_text=f"{audio_metrics.active_speech_sec:.1f}s active",
                accent_color=PALETTE["teal"],
                badge_key=audio_metrics.speech_activity_pct,
            )
        with m4:
            _render_kpi_card(
                label="Speech Segments",
                value=str(audio_metrics.speech_segments),
                badge_text=f"{audio_metrics.mean_rms_db:.1f} dBFS",
                accent_color=PALETTE["indigo"],
                badge_key="Moderate" if audio_metrics.speech_segments > 0 else "Low",
            )

        st.markdown("")
        split_chart = _build_audio_split_chart(
            duration_sec=audio_metrics.duration_sec,
            active_speech_sec=audio_metrics.active_speech_sec,
        )
        if split_chart is not None:
            st.markdown("#### Active Speech vs. Silence / Background Breakdown")
            st.altair_chart(split_chart, width="stretch")
        st.caption(
            f"Mean RMS: `{audio_metrics.mean_rms:.4f}` | Peak RMS: `{audio_metrics.max_rms:.4f}` | "
            f"Active RMS: `{audio_metrics.active_rms:.4f}` | RMS Variation: `{audio_metrics.rms_variation:.3f}`"
        )
    else:
        st.info("Detailed acoustic metrics are unavailable for this session.")


def _render_agent_tab(results: dict[str, Any]) -> None:
    """Render rule-based AI agent status, multimodal insight, and recommendations."""
    assessment: SessionAssessment = results["assessment"]

    st.markdown("#### Rule-Based AI Agent Evaluation")
    _render_panel_card(
        title=f"Session Status: {assessment.status} ({assessment.combined_score:.1f} / 100)",
        body=assessment.insight,
        border_accent=PALETTE["royal"],
    )

    lvl_col1, lvl_col2, lvl_col3 = st.columns(3)
    with lvl_col1:
        _render_kpi_card(
            label="Visual Attention Tier",
            value=f"{assessment.visual_engagement_score:.1f} / 100",
            badge_text=assessment.visual_level,
            accent_color=PALETTE["teal"],
            badge_key=assessment.visual_level,
        )
    with lvl_col2:
        _render_kpi_card(
            label="Audio Participation Tier",
            value=f"{assessment.audio_participation_score:.1f} / 100",
            badge_text=assessment.audio_level,
            accent_color=PALETTE["amber"],
            badge_key=assessment.audio_level,
        )
    with lvl_col3:
        _render_kpi_card(
            label="Weighted Session Score",
            value=f"{assessment.combined_score:.1f} / 100",
            badge_text=assessment.status,
            accent_color=PALETTE["indigo"],
            badge_key=assessment.combined_score,
        )

    st.markdown("")
    st.markdown("#### Practical Recommendations for Improving Class Interaction")
    accent_cycle = [
        (PALETTE["teal"], "#CCFBF1"),
        (PALETTE["royal"], "#DBEAFE"),
        (PALETTE["amber"], "#FEF3C7"),
    ]
    for idx, suggestion in enumerate(assessment.suggestions, start=1):
        accent_fg, accent_bg = accent_cycle[(idx - 1) % len(accent_cycle)]
        st.markdown(
            f"""
            <div class="suggestion-card" style="--sug-accent: {accent_fg}; --sug-bg: {accent_bg};">
                <span class="suggestion-num">{idx}</span>
                <div class="suggestion-text">{html.escape(suggestion)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_results(results: dict[str, Any]) -> None:
    """Render top KPI cards and organized 4-tab executive workspace."""
    for err in results.get("errors", []):
        st.error(err)
    for warn in results.get("warnings", []):
        st.warning(warn)

    _render_kpi_row(results)
    st.markdown("")

    tab_overview, tab_attendance, tab_audio, tab_agent = st.tabs(
        [
            "Overview",
            "Attendance & Vision",
            "Audio Analysis",
            "Agent Recommendations",
        ]
    )

    with tab_overview:
        _render_overview_tab(results)
    with tab_attendance:
        _render_attendance_vision_tab(results)
    with tab_audio:
        _render_audio_tab(results)
    with tab_agent:
        _render_agent_tab(results)


def _render_welcome_state(attendance_csv: Path) -> None:
    """Render clean onboarding cards before the first analysis run."""
    c1, c2, c3 = st.columns(3)
    with c1:
        _render_panel_card(
            title="1. Select Classroom Input",
            body="Upload a video or audio recording, specify a local file path, or capture live frames from a webcam in the sidebar.",
            border_accent=PALETTE["royal"],
        )
    with c2:
        _render_panel_card(
            title="2. Manage Student Roster",
            body="Place student reference photos inside `data/students` (or upload them from the sidebar) for automatic attendance marking.",
            border_accent=PALETTE["teal"],
        )
    with c3:
        _render_panel_card(
            title="3. Review Multimodal Insights",
            body="Click Run Multimodal Analysis to compute attendance, visual head-pose scores, audio participation, and AI recommendations.",
            border_accent=PALETTE["amber"],
        )

    if attendance_csv.is_file() and attendance_csv.stat().st_size > 0:
        try:
            prev_df = pd.read_csv(attendance_csv)
            with st.expander(f"Last Saved Attendance ({attendance_csv})", expanded=False):
                st.dataframe(prev_df, width="stretch", hide_index=True)
        except Exception:
            pass


def main() -> None:
    st.set_page_config(
        page_title="Multimodal Attendance & Engagement Agent",
        page_icon="🎓",
        layout="wide",
    )
    _inject_theme()

    cfg = _render_sidebar()

    if cfg["run_clicked"]:
        temp_paths: list[Path] = []
        vision_source: Optional[Any] = None
        audio_source: Optional[Any] = None
        duration_seconds: Optional[float] = None
        run_vision = False
        run_audio = False

        try:
            mode = cfg["source_mode"]
            if mode == "Upload Video / Audio File":
                if cfg["uploaded_video"] is not None:
                    vid_path = _save_uploaded_temp_file(cfg["uploaded_video"])
                    temp_paths.append(vid_path)
                    vision_source = vid_path
                    run_vision = True
                if cfg["uploaded_audio"] is not None:
                    aud_path = _save_uploaded_temp_file(cfg["uploaded_audio"])
                    temp_paths.append(aud_path)
                    audio_source = aud_path
                    run_audio = True
                elif vision_source is not None:
                    # Extract audio from the uploaded video when no separate audio file is supplied.
                    audio_source = vision_source
                    run_audio = True

            elif mode == "Local File Path":
                if cfg["local_video_path"]:
                    vision_source = Path(cfg["local_video_path"])
                    run_vision = True
                if cfg["local_audio_path"]:
                    audio_source = Path(cfg["local_audio_path"])
                    run_audio = True
                elif vision_source is not None:
                    audio_source = vision_source
                    run_audio = True

            else:  # Webcam Capture
                vision_source = cfg["webcam_index"]
                duration_seconds = cfg["webcam_duration"]
                run_vision = True
                if cfg["uploaded_audio"] is not None:
                    aud_path = _save_uploaded_temp_file(cfg["uploaded_audio"])
                    temp_paths.append(aud_path)
                    audio_source = aud_path
                    run_audio = True
                else:
                    # Run audio analyzer with None so missing audio is handled gracefully.
                    audio_source = None
                    run_audio = True

            if not run_vision and not run_audio:
                st.warning("Please upload a video/audio file, enter a local file path, or select Webcam Capture.")
            else:
                with st.spinner("Running multimodal attendance and engagement analysis..."):
                    st.session_state["analysis_results"] = _run_multimodal_pipeline(
                        vision_source=vision_source,
                        audio_source=audio_source,
                        students_dir=cfg["students_dir"],
                        attendance_csv=cfg["attendance_csv"],
                        frame_stride=cfg["frame_stride"],
                        max_frames=cfg["max_frames"],
                        duration_seconds=duration_seconds,
                        max_preview_frames=cfg["max_preview_frames"],
                        match_threshold=cfg["match_threshold"],
                        run_vision=run_vision,
                        run_audio=run_audio,
                    )
        finally:
            for tmp in temp_paths:
                if tmp.exists():
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass

    results = st.session_state.get("analysis_results")
    _render_header_banner(results)

    if results is not None:
        _render_results(results)
    else:
        _render_welcome_state(Path(cfg["attendance_csv"]))


if __name__ == "__main__":
    main()
