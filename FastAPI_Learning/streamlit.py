import streamlit as st

st.title("Title will look like this")
#st.bottom("Printed using bottom function")
st.header("Header function used")
st.subheader("Subheader function used to print this")
st.caption("Caption function")
st.write("Write function will behave like this")

st.markdown("Markdown streamlit used bvelow this sentense")

# Headings and text formatting
st.markdown("# Main Title")
st.markdown("## Subheading")
st.markdown("You can make text **bold**, *italic*, or ~~strikethrough~~.")

# Lists and links
st.markdown("""
* Bullet item 1
* Bullet item 2
* [Visit Streamlit Docs](https://docs.streamlit.io)
""")

height=st.number_input("Enter height",min_value=1.0)
weight=st.number_input("Enter weight",min_value=0.1)
if st.button("Display height and weight"):
    st.write("Entered height is :",height)
    st.write("Entered weight is :",weight)

Length=st.number_input("Enter Length",min_value=1.0)
Width=st.number_input("Enter Width",min_value=0.1)
if st.button("Calculate area"):
    st.write("Area is  :",Length*Width)

