import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

load_dotenv()

st.set_page_config(page_title="Information Extractor", page_icon="📄", layout="wide")

model = ChatMistralAI(model_name="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert Information Extraction Assistant.

Your task is to carefully read the given text and extract all useful information.

Instructions:
- Extract only information explicitly mentioned in the text.
- Do NOT make assumptions or invent missing details.
- If any information is not available, write "Not Mentioned".
- Organize the output using clear headings.
- Keep the summary concise (3–5 sentences).
- Return only the extracted information.

Extract the following details:

Title:
Release Year:
Genre:
Director:
Writers:
Screenplay:
Story By:
Producer(s):
Executive Producer(s):
Cast:
Main Characters (if mentioned):
Plot Summary:
Setting:
Runtime:
Language:
Country:
Production Company:
Distributor:
Cinematographer:
Editor:
Music Composer:
Visual Effects Company:
Scientific Consultant:
Filming Locations:
Filming Dates:
Release Dates:
Budget:
Box Office:
Awards:
Nominations:
Themes:
Keywords:
Interesting Facts:
"""
    ),
    (
        "human",
        """
Extract information from the following paragraph:

{paragraph}
"""
    )
])

st.title("📄 Information Extraction")

paragraph = st.text_area(
    "Enter Paragraph",
    height=300,
    placeholder="Paste your paragraph here..."
)

if st.button("Extract Information", use_container_width=True):
    if paragraph.strip():
        with st.spinner("Extracting information..."):
            final_prompt = prompt.invoke({"paragraph": paragraph})
            response = model.invoke(final_prompt)

        st.subheader("Extracted Information")
        st.markdown(response.content)
    else:
        st.warning("Please enter a paragraph first.")