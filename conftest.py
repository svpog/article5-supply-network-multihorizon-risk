# Make the package's top-level modules importable when pytest is invoked
# from the project root. This lets `pytest` work without PYTHONPATH=. .
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
