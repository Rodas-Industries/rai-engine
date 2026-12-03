import sys
from pathlib import Path

# Make `import rai_engine` work without installing the package (CI, scripts/test.sh).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
