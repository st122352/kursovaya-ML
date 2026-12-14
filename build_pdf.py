"""Build the PDF from main.tex with Tectonic and the CTAN Tempora fonts."""
from pathlib import Path
import hashlib
import io
import os
import shutil
import subprocess
import urllib.request
import zipfile

root = Path(__file__).resolve().parent
os.chdir(root)
fonts = root / "fonts"
fonts.mkdir(exist_ok=True)
names = ["Tempora-"+style+".otf" for style in ["Regular","Bold","Italic","BoldItalic"]]
if any(not (fonts/name).exists() for name in names):
    url = "https://mirrors.ctan.org/fonts/tempora.zip"
    with urllib.request.urlopen(url,timeout=90) as r:
        content = r.read()
    if hashlib.sha256(content).hexdigest() != "31446fa04d44d01711c5a3937a75cd47b660d2e394bf129f4fa491cf6b4ce5b7":
        raise RuntimeError("CTAN archive changed. Check the source and install Tempora OTF manually.")
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for name in names:
            (fonts/name).write_bytes(z.read("tempora/opentype/"+name))
subprocess.run(["tectonic","main.tex"],check=True)
shutil.copyfile("main.pdf","coursework.pdf")
