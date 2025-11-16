import streamlit as st
import requests
from sentence_transformers import SentenceTransformer, util

API_KEY = "90ee9f8de9de4b5d92945390c0adaf36"  # replace with your actual key
SEARCH_URL = "https://api.spoonacular.com/recipes/complexSearch"

st.title("🥗 Nutrition & Recipe Semantic Search (Spoonacular)")

query = st.text_input("Enter a phrase (e.g., 'apple', 'healthy breakfast'):")

if query:
    params = {
        "query": query,
        "number": 10,  # fetch up to 10 recipes
        "apiKey": API_KEY
    }
    response = requests.get(SEARCH_URL, params=params)

    if response.status_code == 200:
        data = response.json()
        docs = [recipe["title"] for recipe in data.get("results", [])]

        if not docs:
            st.warning("No recipes found for your query.")
        else:
            # Load embedding model
            model = SentenceTransformer("all-MiniLM-L6-v2")
            doc_embs = model.encode(docs, convert_to_tensor=True)

            # Semantic search
            query_emb = model.encode(query, convert_to_tensor=True)
            scores = util.pytorch_cos_sim(query_emb, doc_embs)[0]
            top_results = scores.argsort(descending=True)[:3]

            st.write(f"### Query: {query}")
            st.write("Top recipe matches:")

            for idx in top_results:
                recipe = data["results"][idx]
                st.write(f"- {recipe['title']} (score: {scores[idx]:.4f})")
                st.image(recipe["image"], width=200)
    else:
        st.error("Error fetching data from Spoonacular API. Check your API key.")





