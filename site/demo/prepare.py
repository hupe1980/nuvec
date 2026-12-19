"""Repack UCI Optical Recognition of Handwritten Digits without changing its splits."""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
url = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
with urllib.request.urlopen(url, timeout=30) as response:
    archive = response.read(2_000_000)
if hashlib.sha256(archive).hexdigest() != "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0":
    raise ValueError("Unexpected UCI archive")

with zipfile.ZipFile(io.BytesIO(archive)) as files:
    for split, dest, count in [
        ("tra", root / "train.bin", 3823),
        ("tes", root.parent / "static/adapter/test.bin", 1797),
    ]:
        rows = [bytes(map(int, line.split(b","))) for line in files.read("optdigits." + split).splitlines()]
        assert len(rows) == count
        assert all(len(row) == 65 and max(row[:-1]) <= 16 and row[-1] <= 9 for row in rows)
        dest.write_bytes(b"".join(rows))
