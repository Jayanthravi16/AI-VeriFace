import streamlit as st
from src.ui.base_layout import style_background_dashboard, style_base_layout
from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.components.subject_card import subject_card
from src.components.dialog_share_subject import share_subject_dialog
import pandas as pd

from src.pipelines.face_pipeline import predict_attendance
import numpy as np
from src.database.config import supabase
from datetime import datetime
from src.components.dialog_attendance_results import attendance_result_dialog

from src.database.db import check_teacher_exists, create_teacher, teacher_login, get_teacher_subjects, get_attendance_for_teacher
from src.components.dialog_create_subject import create_subject_dialog
from src.components.dialog_add_photo import add_photos_dialog
from src.components.dialog_voice_attendance import voice_attendance_dialog

def teacher_screen():
    style_background_dashboard()
    style_base_layout()

    if "teacher_data" in st.session_state:
        teacher_dashboard()
    elif 'teacher_login_type' not in st.session_state or st.session_state.teacher_login_type=="login":
        teacher_screen_login()
    elif st.session_state.teacher_login_type == "register":
        teacher_screen_register()

def teacher_dashboard():
    teacher_data = st.session_state.teacher_data
    c1, c2 = st.columns(2, vertical_alignment='center', gap='xxlarge')
    with c1:
        header_dashboard()
    with c2:
        st.subheader(f"""Welcome, {teacher_data['name']}""")
        # FIX 1: Changed key to 'logout_btn' to prevent DuplicateWidgetID error
        if st.button("Logout", type='secondary', key='logout_btn', shortcut="control+backspace"):
            st.session_state['is_logged_in'] = False
            del st.session_state.teacher_data
            st.rerun()
    
    st.space()
    st.space()
    st.space()

    if "current_teacher_tab" not in st.session_state:
        st.session_state.current_teacher_tab = 'take_attendance'
        
    tab1, tab2, tab3 = st.columns(3)
    
    with tab1:
        type1 = "primary" if st.session_state.current_teacher_tab == 'take_attendance' else "tertiary"
        # FIX 2: Changed type=type3 to type=type1
        if st.button('Take Attendance', type=type1, width='stretch', icon=':material/ar_on_you:'):
            st.session_state.current_teacher_tab = 'take_attendance'
            st.rerun()
            
    with tab2:
        type2 = "primary" if st.session_state.current_teacher_tab == 'manage_subjects' else "tertiary"
        if st.button('Manage Subjects', type=type2, width='stretch', icon=':material/book_ribbon:'):
            st.session_state.current_teacher_tab = 'manage_subjects'
            st.rerun()
            
    with tab3:
        type3 = "primary" if st.session_state.current_teacher_tab == 'attendance_records' else "tertiary"
        if st.button('Attendance Records', type=type3, width='stretch', icon=':material/cards_stack:'):
            st.session_state.current_teacher_tab = 'attendance_records'
            st.rerun()

    st.divider()

    if st.session_state.current_teacher_tab=="take_attendance":
        teacher_tab_take_attendance()     
    if st.session_state.current_teacher_tab=="manage_subjects":
        teacher_tab_manage_subjects() 
    if st.session_state.current_teacher_tab=="attendance_records":
        teacher_tab_attendance_records()   

    footer_dashboard()

def teacher_tab_take_attendance():
    teacher_id = st.session_state.teacher_data['teacher_id']
    st.header('Take AI Attendance')

    if 'attendance_images' not in st.session_state:
        st.session_state.attendance_images=[]
    
    subjects = get_teacher_subjects(teacher_id)

    if not subjects:
        st.warning('You havent created any subjects yet! Please Create one to begin')
        return
    
    subject_options = {f"{s['name']}-{s['subject_code']}": s['subject_id'] for s in subjects}

    col1, col2 = st.columns([3,1], vertical_alignment='bottom')

    with col1:
        selected_subject_label=st.selectbox('Select Subject', options=list(subject_options.keys()))
    with col2:
        if st.button('Add Photos', type='primary', icon=':material/photo_prints:', width='stretch'):
            add_photos_dialog()
    
    selected_subject_id = subject_options[selected_subject_label]
    
    st.divider()

    if st.session_state.attendance_images:
        st.header('Added Photos')
        gallery_cols = st.columns(4)

        for idx,img in enumerate(st.session_state.attendance_images):
            with gallery_cols[idx%4]:
                st.image(img, width='stretch', caption=f'Photo {idx+1}')

    has_photos = bool(st.session_state.attendance_images)
    c1, c2, c3 = st.columns(3)

    with c1 : 
        if st.button('Clear all photos', type='tertiary', width='stretch', icon=':material/delete:', disabled=not has_photos ):
            st.session_state.attendance_images = []
            st.rerun()

    with c2 :
        if st.button('Run Face Analysis', type='secondary', width='stretch', icon=':material/analytics:', disabled=not has_photos):
            with st.spinner('Deep scanning classroom photos...'):
                all_detected_ids = {}

                for idx, img in enumerate(st.session_state.attendance_images):
                    img_np=np.array(img.convert('RGB'))

                    detected, _, _ = predict_attendance(img_np)

                    if detected:
                        for sid in detected.keys():
                            student_id = int(sid)

                            all_detected_ids.setdefault(student_id, []).append(f"Photo {idx+1}")

                enrolled_res = supabase.table('subject_students').select("*, students(*)").eq('subject_id', selected_subject_id).execute()
                enrolled_students = enrolled_res.data

                if not enrolled_students:
                    st.warning('No students enrolled in this course')
                else :
                    results, attendance_to_log = [],[]
                    current_timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

                    for node in enrolled_students:
                        student = node['students']
                        sources = all_detected_ids.get(int(student['student_id']), [])
                        is_present = len(sources)>0

                        results.append({
                            "Name" : student['name'],
                            "ID" : student['student_id'],
                            "Source" : ",".join(sources) if is_present else "-",
                            "Status" : "✅Present" if is_present else "❌Absent",
                        })

                        attendance_to_log.append({
                            'student_id' : student['student_id'],
                            'subject_id' : selected_subject_id,
                            'timestamp' : current_timestamp,
                            'is_present' : bool(is_present)
                        })

                attendance_result_dialog(pd.DataFrame(results), attendance_to_log)

    with c3 :
        if st.button('Use Voice Attendance', type='primary', width='stretch', icon=':material/mic:'):  
            voice_attendance_dialog(selected_subject_id)
            


def teacher_tab_manage_subjects():
    teacher_id = st.session_state.teacher_data['teacher_id']
    col1, col2 = st.columns(2)
    with col1:
        st.header('Manage Subjects')
    with col2:
        if st.button('Create New Subject', width='stretch'):
            create_subject_dialog(teacher_id)

    # list of all subjects
    subjects = get_teacher_subjects(teacher_id)
    if subjects:
        for sub in subjects:
            stats = [
                ("👥", "Students", sub['total_students']),
                ("⏰", "Classes", sub['total_classes']),
             ]
            
            # FIX: Indented this callback to be INSIDE the for loop
            def share_btn():
                if st.button(f"Share Code: {sub['name']}", key=f"share_{sub['subject_code']}", icon=":material/share:"):
                    share_subject_dialog(sub['name'], sub['subject_code']) # Ensure this is imported!
                    st.space()

            # FIX: Indented the component call to be INSIDE the for loop
            subject_card(
                name = sub['name'],
                code = sub['subject_code'],
                section = sub['section'],
                stats = stats,
                footer_callback = share_btn
            )
    else:
        st.info("NO SUBJECTS FOUND, CREATE ONE ABOVE")

@st.dialog("Session attendance details")
def _session_attendance_details_dialog(session_meta: dict, session_rows: list[dict]):
    """Show detailed Present and Absent student lists for a single attendance session."""
    st.subheader(f"{session_meta['Subject']} ({session_meta['Subject Code']})")
    st.caption(f"Session time: {session_meta['Time']}")

    present_rows = [
        {"Student Name": row["Student Name"], "Student ID": row["Student ID"]}
        for row in session_rows
        if row["is_present"]
    ]
    absent_rows = [
        {"Student Name": row["Student Name"], "Student ID": row["Student ID"]}
        for row in session_rows
        if not row["is_present"]
    ]

    m1, m2 = st.columns(2)
    m1.metric("Present", len(present_rows), border=True)
    m2.metric("Absent", len(absent_rows), border=True)

    col_present, col_absent = st.columns(2)
    with col_present:
        st.markdown(f"**✅ Present ({len(present_rows)})**")
        if present_rows:
            st.dataframe(
                pd.DataFrame(present_rows),
                width="stretch",
                hide_index=True,
                alt="Present students in selected session",
            )
        else:
            st.info("No students marked present.")

    with col_absent:
        st.markdown(f"**❌ Absent ({len(absent_rows)})**")
        if absent_rows:
            st.dataframe(
                pd.DataFrame(absent_rows),
                width="stretch",
                hide_index=True,
                alt="Absent students in selected session",
            )
        else:
            st.info("No students marked absent.")


def teacher_tab_attendance_records():
    st.header('Attendance Records')

    teacher_id = st.session_state.teacher_data['teacher_id']

    records = get_attendance_for_teacher(teacher_id)

    if not records:
        st.info('No attendance records found yet.')
        return
    data = []

    for r in records:
        ts = r.get('timestamp')
        ts_group = ts.split(".")[0] if ts else ""
        student_info = r.get('students') or {}
        student_id = r.get('student_id')
        student_name = student_info.get('name') or f"Student #{student_id if student_id is not None else 'N/A'}"
        subject_info = r.get('subjects') or {}
        data.append({
            "ts_group": ts_group,
            "Time": datetime.fromisoformat(ts).strftime("%Y-%m-%d %I:%M %p") if ts else "N/A",
            "Subject": subject_info.get('name', 'Unknown'),
            "Subject Code": subject_info.get('subject_code', 'N/A'),
            "Student Name": student_name,
            "Student ID": student_id if student_id is not None else "-",
            "is_present": bool(r.get('is_present', False)),
        })

    df = pd.DataFrame(data)

    summary = (
        df.groupby(['ts_group', 'Time', 'Subject', 'Subject Code'], dropna=False)
        .agg(
            Present_Count=('is_present', 'sum'),
            Total_Count=('is_present', 'count'),
        )
        .reset_index()
    )

    summary['Attendance Stats'] = (
        "✅" + summary['Present_Count'].astype(str) + "/"
        + summary['Total_Count'].astype(str) + ' Students'
    )

    summary_sorted = summary.sort_values(by='ts_group', ascending=False, na_position='last').reset_index(drop=True)
    display_df = summary_sorted[['Time', 'Subject', 'Subject Code', 'Attendance Stats']]
    st.dataframe(
        display_df,
        width='stretch',
        hide_index=True,
        alt='Attendance records summary',
    )

    session_options = {
        idx: f"{row['Time']} — {row['Subject']} ({row['Subject Code']}) • {row['Attendance Stats']}"
        for idx, row in summary_sorted.iterrows()
    }
    sel_col, btn_col = st.columns([3, 1], vertical_alignment='bottom')
    with sel_col:
        selected_idx = st.selectbox(
            'Select session to view details',
            options=list(session_options.keys()),
            format_func=lambda idx: session_options[idx],
            key='teacher_record_session_select',
        )
    with btn_col:
        if st.button(
            'View details',
            type='primary',
            icon=':material/visibility:',
            width='stretch',
            key='teacher_view_session_details_btn',
        ):
            selected_row = summary_sorted.loc[selected_idx]
            matched_rows = df[
                (df['ts_group'] == selected_row['ts_group'])
                & (df['Subject Code'] == selected_row['Subject Code'])
            ].to_dict(orient='records')
            _session_attendance_details_dialog(selected_row.to_dict(), matched_rows)


def login_teacher(username, password):
    if not username or not password:
        return False
    teacher = teacher_login(username, password)
    if teacher:
        st.session_state.user_role='teacher'
        st.session_state.teacher_data= teacher
        st.session_state.is_logged_in=True
        return True
    return False

def teacher_screen_login():
    c1,c2=st.columns(2, vertical_alignment='center', gap='xxlarge')
    with c1:
        header_dashboard()
    with c2:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn', shortcut="control+backspace"):
            st.session_state['login_type']=None
            st.rerun()

    st.header('Login using password', text_alignment='center')
    st.space()
    st.space()
    st.space()

    # teacher_username = st.text_input("Enter username", placeholder='jayanthravi16')
    # teacher_pass = st.text_input("Enter password", type='password', placeholder='Enter your   password')
    teacher_username = st.text_input("Enter username", placeholder='jayanthravi16', key='login_user')
    teacher_pass = st.text_input("Enter password", type='password', placeholder='Enter your password', key='login_pass')
    st.divider()

    btnc1, btnc2 = st.columns(2)
    with btnc1:
        if st.button('Login', icon=':material/passkey:', shortcut='control+enter', width='stretch'):
            if login_teacher(teacher_username, teacher_pass):
                st.toast("Welcome back!", icon="👋🏻")
                import time
                time.sleep(1)
                st.rerun()
            else:
                st.error("Invalid username and password")

    with btnc2:
       if st.button('Register Instead', type='primary',  icon=':material/passkey:', width='stretch'):
           st.session_state.teacher_login_type='register'
           st.rerun()
  
    footer_dashboard()

def register_teacher(teacher_username, teacher_name, teacher_pass, teacher_pass_confirm):
    if not teacher_username or not teacher_name or not teacher_pass:
        return False, "All Fields are required!"
    if check_teacher_exists(teacher_username):
        return False, "Username already taken"
    if teacher_pass != teacher_pass_confirm:
        return False, "Password doesn't match"
    try:
        create_teacher(teacher_username, teacher_pass, teacher_name)
        return True, "Successfully Created! Login Now"
    except Exception as e:
        return False, "Unexpected Error"

def teacher_screen_register():
    c1,c2=st.columns(2, vertical_alignment='center', gap='xxlarge')
    with c1:
        header_dashboard() 
    with c2:
        if st.button("Go back to Home", type='secondary', key='loginbackbtn', shortcut="control+backspace"):
            st.session_state['login_type']=None
            st.rerun()

    st.header('Register your teacher profile')
    st.space()
    st.space()
    st.space()

    # teacher_username = st.text_input("Enter username", placeholder='jayanthravi16')
    # teacher_name = st.text_input("Enter name", placeholder='Jayanth Ravi')
    # teacher_pass = st.text_input("Enter password", type='password', placeholder='Enter your   password')
    # teacher_pass_confirm = st.text_input("Confirm your password", type='password', placeholder='Enter your password')
    teacher_username = st.text_input("Enter username", placeholder='jayanthravi16', key='reg_user')
    teacher_name = st.text_input("Enter name", placeholder='Jayanth Ravi', key='reg_name')
    teacher_pass = st.text_input("Enter password", type='password', placeholder='Enter your password', key='reg_pass')
    teacher_pass_confirm = st.text_input("Confirm your password", type='password', placeholder='Enter your password', key='reg_pass_conf')


    st.divider()

    btnc1, btnc2 = st.columns(2)
    with btnc1:
        if st.button('Register Now', icon=':material/passkey:', shortcut='control+enter', width='stretch'):
            success, message = register_teacher(teacher_username, teacher_name, teacher_pass, teacher_pass_confirm)
            if success:
                st.success(message)
                import time
                time.sleep(2)
                st.session_state.teacher_login_type="login"
                st.rerun()
            else:
                st.error(message)

    with btnc2:
        if st.button('Login Instead', type='primary',  icon=':material/passkey:', width='stretch'):
            st.session_state.teacher_login_type='login'
            st.rerun()

    footer_dashboard()
