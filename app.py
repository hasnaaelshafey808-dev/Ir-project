import streamlit as st
from search_engine import SearchEngine
import os

st.set_page_config(
    page_title="Academic Paper Search",
    page_icon="📚",
    layout="wide"
)

@st.cache_resource
def load_engine():
    path = os.path.join("data", "papers.json")
    return SearchEngine.from_json(path)

engine = load_engine()

st.title("📚 Academic Paper Search System")
st.caption("Search, discover and evaluate academic research papers.")

st.divider()

query = st.text_input(
    "Search Query",
    placeholder="Enter keywords or a search query..."
)

col1, col2, col3 = st.columns(3)

with col1:
    model = st.selectbox(
        "Retrieval Model",
        ["BM25", "TF-IDF", "Boolean"]
    )

with col2:
    field = st.selectbox(
        "Search In",
        ["all", "title", "author", "abstract", "keywords"]
    )

with col3:
    top_k = st.selectbox(
        "Number of Results",
        [5, 10, 15, 20, 25]
    )

if st.button("Search", type="primary"):
    if not query.strip():
        st.warning("Please enter a search query.")
    else:
        try:
            results = engine.search(
                query,
                model=model.lower(),
                field=field,
                top_k=top_k
            )

            st.subheader("Search Results")
            st.write(f"Found {len(results)} matching papers.")

            if results:
                for paper, score in results:
                    with st.container(border=True):
                        st.markdown(f"### {paper['title']}")
                        st.write(f"**Author:** {paper['author']}")
                        st.write(f"**Year:** {paper['year']}")
                        st.write(f"**Keywords:** {', '.join(paper['keywords'])}")

                        if score is not None:
                            st.write(f"**Relevance Score:** {score:.4f}")

                        with st.expander("Read Abstract"):
                            st.write(paper['abstract'])
            else:
                st.info("No matching papers found.")

        except Exception as e:
            st.error(f"Search error: {e}")

st.divider()
st.caption("Academic Information Retrieval Project")