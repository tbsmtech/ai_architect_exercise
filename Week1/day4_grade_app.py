import streamlit as st

def get_grade(mark):
    if mark >= 90:
        return "A"
    elif mark >= 80:
        return "B"
    elif mark >= 70:
        return "C"
    elif mark >= 60:
        return "D"
    else:
        return "E"

st.title("Student grade")

if "students" not in st.session_state:
    st.session_state.students = []

with st.form("add_student_form"):
    name = st.text_input("Student name")
    mark = st.number_input("Mark (0-100)", min_value=0, max_value=100, step=1)
    submitted = st.form_submit_button("Add student")

if submitted:
    if not name.strip():
        st.error("Student name cannot be empty.")
    else:
        student = {"name": name.strip(), "mark": mark}
        st.session_state.students.append(student)
        st.success(
            f"Added {student['name']} (Mark: {mark}, Grade: {get_grade(mark)})."
        )

students = st.session_state.students

if not students:
    st.info("No students added yet. Add a student to see results.")
else:
    student_rows = [
        {
            "Name": student["name"],
            "Mark": student["mark"],
            "Grade": get_grade(student["mark"]),
        }
        for student in students
    ]
    st.dataframe(student_rows, hide_index=True)

    marks = [student["mark"] for student in students]
    average = sum(marks) / len(marks)

    average_column, highest_column, lowest_column = st.columns(3)
    average_column.metric("Class average", f"{average:.1f}")
    highest_column.metric("Highest mark", max(marks))
    lowest_column.metric("Lowest mark", min(marks))
