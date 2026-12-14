# Running the project on a MacBook (VS Code)

Works on Apple Silicon (M-series) and Intel Macs. Requires Python 3.11 or newer (3.12 also works).

## 0. Check Python
Open Terminal (or the VS Code terminal) and run:
```bash
python3 --version
```
If it is missing or older than 3.9, install Python 3.11+ from https://www.python.org/downloads/macos/ (or `brew install python@3.11` if you use Homebrew).

## 1. Open the project in VS Code
Unzip the project, then in VS Code choose **File → Open Folder…** and select `loan_approval_prediction`. Open the integrated terminal with **Terminal → New Terminal** (shortcut `` Ctrl + ` ``). Make sure the terminal path ends with `loan_approval_prediction`.

## 2. Create a virtual environment
```bash
python3 -m venv .venv
```

## 3. Activate it
```bash
source .venv/bin/activate
```
Your prompt should now start with `(.venv)`. Repeat this command whenever you open a new terminal.

## 4. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train the models
```bash
python train_model.py
```
This takes about a minute. It trains all six models, prints a comparison table, saves `models/best_model.joblib` and writes `reports/model_comparison.csv` and `reports/evaluation_metrics.json`.

> Always run this once on your own Mac. The bundled model file was created with a different scikit-learn version, and retraining guarantees it matches the version you installed.

## 6. Launch the app
```bash
streamlit run app.py
```
Open http://localhost:8501 in Safari or Chrome (Streamlit usually opens it automatically). Stop the app with `Ctrl + C` in the terminal.

## Select the Python interpreter in VS Code
1. Press `Shift + Command + P` and type **Python: Select Interpreter**.
2. Choose the entry showing `.venv` (for example `./.venv/bin/python`).
3. If it is not listed, pick **Enter interpreter path…** → **Find…** and select `.venv/bin/python`.
4. Install the **Python** and **Jupyter** extensions from the Extensions panel if VS Code asks.

## Run the notebook
Open `notebooks/exploratory_data_analysis.ipynb`, click **Select Kernel** (top right) → **Python Environments** → choose the `.venv` interpreter, then **Run All**.

## Troubleshooting
| Problem | Fix |
|---|---|
| `command not found: python3` | Install Python (step 0). |
| `ModuleNotFoundError: No module named 'streamlit'` (or pandas, sklearn…) | The environment is not active or packages are missing. Run `source .venv/bin/activate`, then `pip install -r requirements.txt`. Check VS Code is using the `.venv` interpreter. |
| `pip install` fails or is very slow | Run `python -m pip install --upgrade pip` first, then retry. Check your internet connection. |
| Error mentioning `externally-managed-environment` | You are outside the virtual environment. Activate `.venv` (step 3). |
| `Trained model not found` in the app | Run `python train_model.py` first, then refresh the browser. |
| `InconsistentVersionWarning` or unpickling errors for the model | Re-run `python train_model.py` so the model is rebuilt with your library versions. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Notebook says `No module named 'config'` | Open the project **folder** in VS Code (not a single file) and select the `.venv` kernel. |
| Want a clean start | `deactivate`, delete the `.venv` folder, and repeat steps 2–5. |
