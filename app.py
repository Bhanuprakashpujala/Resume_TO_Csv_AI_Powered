import streamlit as st
from dotenv import load_dotenv
import os
import pymupdf
import zipfile
import pandas as pd
import shutil
import time
from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI

# ------------------ ENV SETUP ------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

class Output(TypedDict):
    name: Annotated[str, "Extract full name"]
    Experience: Annotated[int, "Extract experience"]
    Qualification: Annotated[str, "Extract qualification"]
    Skills: Annotated[list[str], "Extract skills"]
    Summary: Annotated[str, "Create short summary"]
    Projects: Annotated[list[str], "Summarize projects"]
    Links: Annotated[list[str], "Extract links"]

model_with_structured = model.with_structured_output(Output)

# ------------------ UI ------------------
st.set_page_config(
    page_title="Resume ZIP Processor",
    page_icon="📄",
    layout="centered"
)

st.markdown("""
<style>
.main-title {font-size:40px;font-weight:700;text-align:center;}
.sub-title {font-size:18px;text-align:center;color:#b0b0b0;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📄 Resume ZIP Processor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a ZIP file containing resumes</div>', unsafe_allow_html=True)

uploaded_zip = st.file_uploader(
    "📤 Upload ZIP file containing resumes",
    type=["zip"]
)

process = st.button("🚀 Process Resumes", use_container_width=True)

# ------------------ PROCESSING ------------------
if process:
    if uploaded_zip is None:
        st.warning("Please upload a ZIP file.")
    else:
        with st.spinner("Processing resumes..."):
            data = []
            extract_folder = "Extracted_resumes"

            os.makedirs(extract_folder, exist_ok=True)

            try:
                # Extract ZIP
                with zipfile.ZipFile(uploaded_zip, "r") as zip_ref:
                    zip_ref.extractall(extract_folder)

                # Process PDFs
                for file in os.listdir(extract_folder):
                    if file.lower().endswith(".pdf"):
                        file_path = os.path.join(extract_folder, file)

                        doc = pymupdf.open(file_path)
                        text = ""
                        for page in doc:
                            text += page.get_text()
                        doc.close()  # 🔴 IMPORTANT FOR WINDOWS

                        data.append(model_with_structured.invoke(text))
                        time.sleep(5)

                # Create CSV (in-memory)
                df = pd.DataFrame(data)
                csv_data = df.to_csv(index=False)

                st.success("✅ Resumes processed successfully!")

                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv_data,
                    file_name="resume_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            finally:
                # Safe cleanup
                time.sleep(1)
                shutil.rmtree(extract_folder, ignore_errors=True)
