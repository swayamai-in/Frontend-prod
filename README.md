# SwayamAI

This repository contains multiple modelling scripts (classification, clustering, regression) and helper modules.

Added a minimal Flask UI for running these scripts interactively:

- `app.py` - Flask application that lets you choose a use case, upload data, select fields, and run the appropriate processing function.
- `templates/` - HTML templates used by the Flask app.

How to run the UI (Windows PowerShell):

```powershell
python -m pip install flask pandas
python app.py
```

Open http://127.0.0.1:5000 in your browser.

Notes:
- The UI invokes functions in `Classification_Modelling.py`, `Cluster_Modelling.py`, `non_nlp_clustering.py`, and `Regression.py`.
- Those scripts expect several ML and NLP dependencies (scikit-learn, transformers, torch, gensim, nltk, etc.). Install them as needed for your workflows.
- Uploaded files are stored under `uploads/<job_id>/`. Processing outputs are under `outputs/<job_id>/`.

If you want further improvements (field validation, background processing, progress UI, nicer templates), tell me which feature to prioritize.