import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# Change this line to match your app.py limit
df = pd.read_csv("Resume/Resume.csv").head(500) 

print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Encoding 500 resumes...")
resume_embeddings = model.encode(df['Resume_str'].tolist(), show_progress_bar=True)

# This overwrites the old 2484-row file with a new 500-row file
np.save("resume_embeddings.npy", resume_embeddings)
print("Done! Now run your streamlit app.")