import sys
import os

# ensure project root is on path so imports like `from explain import ...` work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
