from datetime import datetime
import time

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.pipelines.face_pipeline import predict_attendance, get_face_embeddings, train_classifier
from src.pipelines.voice_pipeline import get_voice_embedding
from src.database.db import get_all_students, create_student, get_student_subjects, get_student_attendance, unenroll_student_to_subject

from src.ui.base_layout import style_background_dashboard, style_base_layout
from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.components.dialog_enroll import enroll_dialog
from src.components.subject_card import subject_card


def student_dashboard():
    student_data = st.session_state.student_data
    student_id = student_data['student_id']
    c1, c2 = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with c1:
        header_dashboard()
    with c2:
        st.subheader(f"""Welcome, {student_data['name']}""")
        # FIX 1: Changed key to 'logout_btn' to prevent DuplicateWidgetID error
        if st.button("Logout", type='secondary', key='logout_btn', shortcut="control+backspace"):
            st.session_state['is_logged_in'] = False
            del st.session_state.student_data
            st.rerun()
    
    st.space()
    st.space()
    st.space()

    c1, c2 = st.columns(2)
    with c1:
        st.header('Your Enrolled Subjects')
    with c2:
        if st.button('Enroll in Subject', type='primary', width='stretch'):
            enroll_dialog()

    st.divider()

    with st.spinner('Loading your enrolled subjects..'):
        subjects = get_student_subjects(student_id)
        logs = get_student_attendance(student_id)

    stats_map = {}

    for log in logs:
        sid = log['subject_id']
        if sid not in stats_map:
            stats_map[sid]={"total":0, "attended":0}
        stats_map[sid]['total']+=1

        if log.get('is_present'):
            stats_map[sid]['attended']+=1
    
    cols = st.columns(2)
    for i, sub_node in enumerate(subjects):
        sub = sub_node['subjects']
        sid = sub['subject_id'] 

        stats = stats_map.get(sid,{"total":0, "attended":0})
        def unenroll_button():
            if st.button("Unenroll from this course", type='tertiary', width='stretch', icon=':material/delete_forever:'):
                unenroll_student_to_subject(student_id, sid)
                st.toast(f"Unenrolled from {sub['name']} successfully!")
                st.rerun()
        
        with cols[i%2]:
            subject_card(
                name=sub['name'],
                code=sub['subject_code'],
                section=sub['section'],
                stats=[
                    ('📅', 'Total', stats['total']),
                    ('✅', 'Attended', stats['attended']),
                ],
                footer_callback=unenroll_button
            )

    _render_student_session_history(logs)
    footer_dashboard()


def _render_student_session_history(logs: list[dict]) -> None:
    """Render detailed per-session attendance history with subject and status filters."""
    st.divider()
    st.header('Session Attendance History')

    if not logs:
        st.info('No attendance sessions recorded yet.')
        return

    rows = []
    for log in logs:
        ts = log.get('timestamp')
        sub_info = log.get('subjects') or {}
        is_present = bool(log.get('is_present', False))
        rows.append({
            "ts_sort": ts or "",
            "Time": datetime.fromisoformat(ts).strftime("%Y-%m-%d %I:%M %p") if ts else "N/A",
            "Subject": sub_info.get('name', 'Unknown'),
            "Subject Code": sub_info.get('subject_code', 'N/A'),
            "Status": "✅ Present" if is_present else "❌ Absent",
            "is_present": is_present,
        })

    df = pd.DataFrame(rows).sort_values(by='ts_sort', ascending=False).reset_index(drop=True)

    subject_choices = ["All subjects"] + sorted(df["Subject"].unique().tolist())
    filter_col, status_col = st.columns([2, 1], vertical_alignment='bottom')
    with filter_col:
        selected_subject = st.selectbox(
            'Filter by subject',
            options=subject_choices,
            key='student_session_subject_filter',
        )
    with status_col:
        selected_status = st.segmented_control(
            'Status',
            options=['All', 'Present', 'Absent'],
            default='All',
            required=True,
            key='student_session_status_filter',
        )

    filtered = df
    if selected_subject != "All subjects":
        filtered = filtered[filtered["Subject"] == selected_subject]
    if selected_status == "Present":
        filtered = filtered[filtered["is_present"]]
    elif selected_status == "Absent":
        filtered = filtered[~filtered["is_present"]]

    total_sessions = len(filtered)
    attended_sessions = int(filtered["is_present"].sum()) if total_sessions else 0
    missed_sessions = total_sessions - attended_sessions
    m1, m2, m3 = st.columns(3)
    m1.metric("Sessions", total_sessions, border=True)
    m2.metric("Attended", attended_sessions, border=True)
    m3.metric("Missed", missed_sessions, border=True)

    if filtered.empty:
        st.info('No sessions match the selected filters.')
        return

    st.dataframe(
        filtered[["Time", "Subject", "Subject Code", "Status"]],
        width='stretch',
        hide_index=True,
        alt='Student session attendance history',
    )


def student_screen():

    style_background_dashboard()
    style_base_layout()

    if "student_data" in st.session_state:
        student_dashboard()
        return 

    c1,c2=st.columns(2, vertical_alignment='center', gap='xxlarge')
    with c1:
        header_dashboard()
    with c2:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn', shortcut="control+backspace"):
            st.session_state['login_type']=None
            st.rerun()

    st.header('Login using FaceID', text_alignment='center') 
    st.space()
    st.space()
    st.space()

    show_registration = False
    photo_source = st.camera_input("Position your face in Center ")
    if photo_source:
        img = np.array(Image.open(photo_source))

        with st.spinner('AI is Scanning..'):
            detected, all_ids, num_faces = predict_attendance(img)
            if num_faces==0:
                st.warning('Face not found!')
            elif num_faces>1:
                st.warning('Multiple faces found')
            else:
                if detected:
                    student_id = list(detected.keys())[0]
                    all_students = get_all_students()
                    student = next((s for s in all_students if s['student_id']==student_id), None)
                    if student:
                        st.session_state.is_logged_in = True
                        st.session_state.user_role = 'student'
                        st.session_state.student_data = student
                        st.toast(f'Welcome Back {student['name']}!')
                        time.sleep(1)
                        st.rerun()
                else:
                    st.info('Face not recognized! You might be a new student!')
                    show_registration = True
    if show_registration: 
        with st.container(border=True):
            st.header('Register new Profile')
            new_name = st.text_input("Enter yout name", placeholder='E.g Hamzq Ali')

            st.subheader('Optional : Voice Enrollment')
            st.info("Enroll for voice only attendance")

            audio_data=None

            try:
                audio_data = st.audio_input('Record a short phrase like I am Present, My name is Hamza Ali Mazari')
            except Exception:
                st.error('Audio Data failed!')
            if st.button('Create Account', type='primary'):
                if new_name:
                    with st.spinner('Creating Profile..'):
                        img = np.array(Image.open(photo_source))
                        encodings = get_face_embeddings(img)
                        if encodings:
                            face_emb = encodings[0].tolist()

                            voice_emb = None
                            if audio_data:
                                voice_emb=get_voice_embedding(audio_data.read())

                            response_data = create_student(new_name, face_embedding=face_emb, voice_embedding=voice_emb)
                            if response_data:
                                train_classifier()
                                st.session_state.is_logged_in = True
                                st.session_state.user_role = 'student'
                                st.session_state.student_data = response_data[0]
                                st.toast(f"Profile Created! Hi {new_name}!")
                                time.sleep(1)
                                st.rerun()
                        else:
                            st.error('Couldnt capture your facial features for registration')

                else:
                    st.warning('Please enter your name!')


    footer_dashboard()