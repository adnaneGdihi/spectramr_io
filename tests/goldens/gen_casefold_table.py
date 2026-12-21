"""Write ``splits/casefold.txt``: every code point CPython's ``str.casefold`` changes, as the crate reads it.

Line 1 names the Unicode version of the interpreter that wrote the table; every other line is
``<hex code point> <hex folded code point>...``. ``test_split_guard_golden.py`` compares the
crate against the live interpreter over every code point, so a table older than the interpreter fails there.
"""

import sys
import unicodedata
from pathlib import Path

out = Path(sys.argv[1])
rows = [f"# unidata {unicodedata.unidata_version}"]
for cp in range(0x110000):
    if 0xD800 <= cp < 0xE000:
        continue
    c = chr(cp)
    if (f := c.casefold()) != c:
        rows.append(" ".join(f"{ord(x):x}" for x in (c, *f)))
out.write_text("\n".join(rows) + "\n")
print(len(rows) - 1, "entries")
