# Local RAG Pipeline

## Run the Streamlit chat interface

With the project's virtual environment activated, start the app from the
repository root:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The interface indexes TXT and PDF files in `data/sample` and `data/processed`,
along with the selected smaller CSV tables in `data/raw`. It stores the local
embedding model and reusable document index under the Git-ignored `models/`
directory. The first index build can take a while; later launches reuse the
cached index when the source files and settings are unchanged.

LM Studio must be running locally with the configured chat model available.