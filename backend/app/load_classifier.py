from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent
MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "combined_classifier.joblib"


def load_combined_classifier():
    return joblib.load(MODEL_PATH)