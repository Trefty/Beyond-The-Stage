import streamlit as st
from src.model import run
st.set_page_config(page_title='Beyond the Stage',layout='wide')
st.title('Beyond the Stage | 2022 research baseline')
st.caption('Retrospective reconstruction, not the original 2025 model.')
folder=st.text_input('Local data directory','data')
if st.button('Run evaluation'):
    try:
        predictions, metrics=run(folder)
        st.dataframe(predictions)
        st.json(metrics)
    except (OSError,ValueError,KeyError) as exc:
        st.error(str(exc))
