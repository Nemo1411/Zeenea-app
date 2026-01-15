import os
import pandas as pd
from sklearn.metrics import pairwise
from sklearn.feature_extraction.text import CountVectorizer
import re
import chardet
import streamlit as st
from sentence_transformers import SentenceTransformer, util

keys = iter(range(10_000))

st.set_page_config('mapping', layout='wide')

# Configuration pour travailler avec le modèle local
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# Charger le modèle local
model_path = r"mixedbread"
model = SentenceTransformer(model_path, local_files_only=True, use_auth_token=True)

# Normalisation des commentaires
def normalize_comment(comment):
    comment = comment.lower()  # Mettre tout en minuscules
    comment = re.sub(r'\W+', ' ', comment)  # Supprimer la ponctuation
    return comment

def load_data():
    file = st.file_uploader('chargez votre fichier ici', key=next(keys))
    if file:
        if file.name.endswith(".xlsx"):
            # Load the Excel file
            xls = pd.ExcelFile(file)
            # Use Streamlit to select the sheet
            sheet_name = st.selectbox('Select table', xls.sheet_names, key=next(keys))
            df = pd.read_excel(xls, sheet_name)
        elif file.name.endswith(".csv"):
            # Read the CSV file into a DataFrame
            file_content = file.getvalue()
            result = chardet.detect(file_content)
            encoding = result['encoding']
            df = pd.read_csv(file, encoding=encoding, engine="python", sep=None)
        else:
            st.error("Unsupported file type. Please upload a .xlsx or .csv file.")
        return df
    else:
        return None

col1, col2 = st.columns(2)

with col1:
    with st.container():
        df1 = load_data()
        try:
            st.dataframe(df1)
            column1 = st.selectbox('selectionnez la colonne en question', df1.columns, key=next(keys))
            if column1:
                df1[column1] = df1[column1].str.replace(r'^(en:|fr:)\s*', '', case=False, regex=True)
                df1[column1] = df1[column1].apply(normalize_comment)
                with st.expander('voir les elements'):
                    st.dataframe(df1[column1], key=next(keys))
        except:
            st.markdown('no loaded dataframe')

with col2:
    with st.container():
        df2 = load_data()
        try:
            st.dataframe(df2)
            column2 = st.selectbox('selectionnez la colonne en question', df2.columns, next(keys))
            if column2:
                df2[column2] = df2[column2].str.replace(r'^(en:|fr:)\s*', '', case=False, regex=True)
                df2[column2] = df2[column2].apply(normalize_comment)
                with st.expander('voir les elements'):
                    st.dataframe(df2[column2], key=next(keys))
        except:
            st.markdown('no loaded dataframe')

try:
    # Calcul des embeddings pour df1 et df2
    sent_emb1 = model.encode(df1[column1].tolist(), convert_to_tensor=True)
    sent_emb2 = model.encode(df2[column2].tolist(), convert_to_tensor=True)

    # Calcul de la similarité sémantique
    hits = util.semantic_search(sent_emb1, sent_emb2, top_k=1)

    results = []
    threshold = 0.7  # seuil de similarité

    # Itération sur les matches pour construire le dataframe des résultats
    for i, hit_list in enumerate(hits):
        if hit_list:  # Vérifier si des hits ont été trouvés
            best_hit = hit_list[0]
            best_index = best_hit['corpus_id']
            best_score = best_hit['score']
            if best_score > threshold:
                results.append({
                    'phrase df1': df1[column1].iloc[i],
                    'phrase df2': df2[column2].iloc[best_index],
                    'similarity': best_score
                })

    # Création du DataFrame avec les résultats
    result_df = pd.DataFrame(results)

    with st.expander('voir le résultat de comparaison'):
        st.dataframe(result_df, key=next(keys))

except Exception as e:
    st.error(f'no data found for now: {e}')