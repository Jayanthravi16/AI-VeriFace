# import streamlit as st

# def subject_card(name, code, section, stats=None, footer_callback=None):
#     html=f"""
#         <div style="background:white; border-left:8px solid #EB459E; padding:25px; border-radius:20px; border:1px solid black; margin-bottom:20px;">
#             <h3 style="margin:0; color:#1e293b; font-size:1.5rem">{name}</h3>
#             <p style="color:#64748b; margin:10px 0; ">Code : <span style="background:#E0E3FF; padding:2px 8px; border-radius:5px">{code}</span>| Section : {section}</p>
#             """
#     if stats: 
#         html+="""
#             <div style="display:flex; gap:8px; flex-wrap:wrap;">
#         """
#         for icon, label, value in stats:
#             html+=f'<div style="background:#EB459E10; padding:5px 12px; border-radius:12px; font-size:0.9rem">{icon}<b>{value}</b>{label}</div>'
#         html+= "</div>"
    
#     st.markdown(html, unsafe_allow_html=True)

#     if footer_callback:
#         footer_callback()

import streamlit as st

def subject_card(name, code, section, stats=None, footer_callback=None):
    html = f"""
        <div style="background:white; color:#1e293b; border-left:8px solid #EB459E; padding:25px; border-radius:20px; border:1px solid black; margin-bottom:20px;">
            <h3 style="margin:0; color:#1e293b; font-size:1.5rem">{name}</h3>
            <p style="color:#475569; margin:10px 0;">Code : <span style="background:#E0E3FF; color:#1e293b; font-weight:600; padding:2px 8px; border-radius:5px">{code}</span> | Section : {section}</p>
    """
    
    if stats: 
        html += """<div style="display:flex; gap:8px; flex-wrap:wrap;">"""
        for icon, label, value in stats:
            html += (
                f'<div style="background:#EB459E18; color:#1e293b; border:1px solid #EB459E33; '
                f'padding:5px 12px; border-radius:12px; font-size:0.9rem; font-weight:500;">'
                f'{icon} <b style="color:#0f172a;">{value}</b> {label}</div>'
            )
        html += "</div>"
    
    # FIX: Close the main outer div container!
    html += "</div>"
    
    st.markdown(html, unsafe_allow_html=True)

    if footer_callback:
        footer_callback()