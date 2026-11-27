# Deployment

The dashboard is a Streamlit app (`app.py`).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create a new app pointing at this repository, branch `main`, main file `app.py`.
4. Streamlit installs `requirements.txt` and serves the app at a public URL.

Use `requirements.txt` for the app. `requirements-full.txt` lists the heavier training and notebook dependencies and is not needed to serve the dashboard.
