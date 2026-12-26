import os
FS = 60.0
CACHE_DIR = os.environ.get("VS_CACHE_DIR", "cache")
MODEL_DIR = "models"
def seed_suffix(seed):
    return "" if int(seed) == 0 else f"_seed{int(seed)}"
