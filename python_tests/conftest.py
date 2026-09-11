import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "adapters"))
# Import before any original test can prepend the original source checkout.
import totalsegmentator
assert totalsegmentator.NATIVE_BACKEND is True
