import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
from  src.preprocess import preprocess_image
from src.predict import predict

st.title("Handwritten Digit Recognition")
st.write("Draw a digit (0-9) below and let the CNN predict it!")

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key=0

if st.button("Clear"):
    st.session_state.canvas_key +=1

canvas_result=st_canvas(
    fill_color="rgba(0,0,0,0)",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key=f"canvas_{st.session_state.canvas_key}"
)

if st.button("Predict"):
    if canvas_result.image_data is not None:
        img=Image.fromarray(canvas_result.image_data.astype("uint8"),mode="RGBA")

        digit,confidence=predict(img)

        st.success(f"Predicted Digit: {digit}")
        st.write(f"Confidence: {confidence:.2f}%")
