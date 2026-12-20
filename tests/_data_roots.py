"""Where the real-data tests look for the databases tree: $SPECTRAMR_DATABASES, else nowhere."""

import os

# A path that does not exist, so `is_dir()` skips and `glob` is empty when the variable is unset.
DB = os.environ.get("SPECTRAMR_DATABASES", "/nonexistent/spectramr_databases")
