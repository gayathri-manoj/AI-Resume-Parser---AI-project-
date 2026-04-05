import streamlit as st
import pandas as pd
import nltk
import re
import numpy as np
import streamlit.components.v1 as components
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Resume Parser", layout="wide")

@st.cache_resource
def load_resources():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    try:
        resume_embeddings = np.load("resume_embeddings.npy")
    except:
        resume_embeddings = None
    return model, resume_embeddings

model, stored_embeddings = load_resources()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

@st.cache_data
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(w) for w in tokens if w not in stop_words])

@st.cache_data
def get_data():
    df = pd.read_csv("Resume/Resume.csv")
    df['Clean_Resume'] = df['Resume_str'].apply(preprocess)
    return df

df_main = get_data()

#extracting each sec
def extract_sections(text):
    sections = {
        "Education": [],
        "Experience": [],
        "Skills": [],
        "Projects": [],
        "Others": []
    }

    lines = [
        l.strip()
        for l in text.split('\n')
        if l.strip() and not re.match(r'^[_\-\s]+$', l.strip())
    ]

    for line in lines:
        lower = line.lower()

        if re.search(r'\b(university|college|degree|bachelor|master|education|btech|mtech)\b', lower):
            sections["Education"].append(line)

        elif re.search(r'\b(company|worked|engineer|developer|intern|experience|role|manager|supervisor)\b', lower):
            sections["Experience"].append(line)

        elif re.search(r'\b(python|java|html|css|javascript|sql|react|node|aws|docker|php|xml|bash|linux|c\+\+|c#|\.net|pl/sql)\b', lower):
            sections["Skills"].append(line)

        elif re.search(r'\b(project|developed|built|designed|application|system)\b', lower):
            sections["Projects"].append(line)

        else:
            sections["Others"].append(line)

    return sections

#summary part
def format_summary(lines, max_points=6):
    cleaned = []
    for line in lines:
        words = line.split()
        if len(words) < 4:
            continue
        if len(words) > 25:
            line = " ".join(words[:20]) + "..."
        cleaned.append(line)
    return cleaned[:max_points]

#highlighting skills
def highlight_skills(text):

    special_skills = ["c++", "c#", ".net", "pl/sql"]
    normal_skills = [
        "python","java","javascript","html","css","sql","mysql","postgresql",
        "oracle","mongodb","react","node","aws","docker",
        "php","xml","bash","linux","selenium","drupal","tomcat","ajax","jquery"
    ]

    # handle special first
    for skill in special_skills:
        pattern = re.escape(skill)
        text = re.sub(
            pattern,
            f"<span style='color:#d63384;font-weight:600;'>{skill.upper()}</span>",
            text,
            flags=re.IGNORECASE
        )

    # then normal
    for skill in normal_skills:
        pattern = r'(?<![a-zA-Z])' + re.escape(skill) + r'(?![a-zA-Z])'
        text = re.sub(
            pattern,
            f"<span style='color:#d63384;font-weight:600;'>{skill.upper()}</span>",
            text,
            flags=re.IGNORECASE
        )

    return text

#html part
def to_html(lines):
    if not lines:
        return "<i style='color:#999;'>Information not detected.</i>"

    html = ""
    for line in lines:
        line = highlight_skills(line)
        html += f"<div style='margin-bottom:6px;'>&bull; {line}</div>"
    return html

#session
if "page" not in st.session_state:
    st.session_state.page = "home"

#home page
if st.session_state.page == "home":

    st.title("AI Resume Parser & Matcher")

    job_desc = st.text_area("Enter Job Description", height=200)

    if st.button("Analyze Resumes") and stored_embeddings is not None:

        df = df_main.copy()

        vec = TfidfVectorizer(max_features=3000)
        tfidf = vec.fit_transform(df['Clean_Resume'])
        job_vec = vec.transform([preprocess(job_desc)])
        tfidf_score = cosine_similarity(job_vec, tfidf).flatten()

        job_emb = model.encode([job_desc])
        sem_score = cosine_similarity(job_emb, stored_embeddings).flatten()

        df['Raw'] = 0.3 * tfidf_score + 0.7 * sem_score

        df['Score'] = ((df['Raw'] - df['Raw'].min()) /
                       (df['Raw'].max() - df['Raw'].min())) * 7 + 2.8

        df['Score'] = df['Score'].clip(1, 10)
        df['Candidate_ID'] = df.index

        st.session_state.top = df.sort_values("Score", ascending=False).head(10)
        st.session_state.page = "dashboard"
        st.rerun()

#dashboard
else:

    df = st.session_state.top

    st.title("Top Candidate Rankings")

    if st.button("New Search"):
        st.session_state.page = "home"
        st.rerun()

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(df[['Candidate_ID', 'Category', 'Score']])

    with col2:
        fig, ax = plt.subplots()
        ax.bar(df['Candidate_ID'].astype(str), df['Score'])
        st.pyplot(fig)

    st.divider()

    options = {
        f"Candidate #{r['Candidate_ID']} ({r['Category']})": r['Candidate_ID']
        for _, r in df.iterrows()
    }

    selected = st.selectbox("Select Candidate", list(options.keys()))
    cid = options[selected]
    row = df[df['Candidate_ID'] == cid].iloc[0]

    sections = extract_sections(row['Resume_str'])
    summary = format_summary(sections["Others"])

    html = f"""
    <div style="background:#ffffff;padding:30px;border-radius:12px;">

        <h2 style="color:#1a1a1a;">Candidate #{cid}</h2>

        <h3 style="color:#0b7285;border-bottom:2px solid #0b7285;">Experience</h3>
        {to_html(sections['Experience'])}

        <h3 style="color:#0b7285;border-bottom:2px solid #0b7285;">Projects</h3>
        {to_html(sections['Projects'])}

        <h3 style="color:#0b7285;border-bottom:2px solid #0b7285;">Skills</h3>
        {to_html(sections['Skills'])}

        <h3 style="color:#0b7285;border-bottom:2px solid #0b7285;">Education</h3>
        {to_html(sections['Education'])}

        <h3 style="color:#0b7285;border-bottom:2px solid #0b7285;">Summary</h3>
        {to_html(summary)}

    </div>
    """

    components.html(html, height=700, scrolling=True)