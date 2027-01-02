"""stdin: {"input": {...}, "models": [...]}  stdout: {model: {"nilai": ...} atau {"error": ...}}"""
import json, sys
from pathlib import Path

def main():
    req = json.load(sys.stdin)
    hasil = {}
    for nama in req["models"]:
        try:
            import joblib, pandas as pd
            model = joblib.load(Path(__file__).parent / "models" / f"{nama}.joblib")
            nilai = model.predict(pd.DataFrame([req["input"]])[list(model.feature_names_in_)])[0]
            hasil[nama] = {"nilai": str(nilai) if isinstance(nilai, str) else round(max(0.0, float(nilai)), 2)}
        except FileNotFoundError:
            hasil[nama] = {"error": "Model belum dilatih (npm run train)"}
        except Exception as e:
            hasil[nama] = {"error": str(e)}
    print(json.dumps(hasil))

main()
