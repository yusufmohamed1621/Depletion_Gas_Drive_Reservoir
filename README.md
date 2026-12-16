# Gas depletion-drive calculator (Streamlit)

Gas properties (Z-factor, LHV/HHV), P/Z material balance with IGIP P90/base/P10, well-by-well forecast,
economic limit, reserves, contingent resources, EUR, recovery factor and end of life.

## Files
- `app.py` - user interface (Streamlit)
- `gas_engine.py` - calculations (numpy/pandas only, no UI code)
- `requirements.txt` - dependencies
- `.streamlit/config.toml` - server settings

## Requirements
Python 3.10 or newer.

## Run locally
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

The app opens at http://localhost:8501.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and push the contents of this folder to its root:
       git init
       git add .
       git commit -m "Gas depletion calculator"
       git branch -M main
       git remote add origin https://github.com/<your-user>/gas-depletion-calculator.git
       git push -u origin main
2. At share.streamlit.io, sign in with GitHub, click **Create app**, choose the repository, branch `main`, main file `app.py`, then **Deploy**.
3. Each `git push` redeploys automatically.

## Notes
- Volumes are in standard m3 (0 degC, 1 atm); pressures in bara.
- Editing one input recalculates only the steps that depend on it. The material balance and each forecast are cached.
