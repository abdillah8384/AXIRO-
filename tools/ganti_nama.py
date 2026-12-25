#!/usr/bin/env python3
"""Ganti nama bahasa di seluruh folder: isi berkas, nama berkas, dan akhiran.
   python tools/ganti_nama.py FOLDER axion axiro ax axr"""
import os, re, sys
root, a, b, ea, eb = sys.argv[1:6]
TEXT = {".rs", ".toml", ".lock", ".md", ".txt", ".js", ".html", ".css", ".json", ".ps1", ".bat", ".py", ".yml", ".m", ".jl", ".gms", ".csv", "." + ea, "." + eb}
SKIP = {".git", "target", "node_modules", "dist-windows", "__pycache__"}
pair = [(a.upper(), b.upper()), (a.capitalize(), b.capitalize()), (a, b)]
ext_txt = re.compile(r'\.%s(?![\w(])' % ea)                                   # di teks biasa
q_ext = re.compile(r'"%s"' % ea)
def fix_rs(line):
    out = []          # ganti hanya di dalam "..." atau sesudah //
    for m in re.finditer(r'"(?:\\.|[^"\\])*"?|//.*|[^"/]+|/', line):
        t = m.group()
        out.append(ext_txt.sub("." + eb, t) if t[0] == '"' or t.startswith("//") else t)
    return "".join(out)
def text(s):
    for x, y in pair: s = s.replace(x, y)
    return s
n = 0
for d, ds, fs in os.walk(root, topdown=True):
    ds[:] = [x for x in ds if x not in SKIP]
    for f in fs:
        p = os.path.join(d, f)
        if os.path.splitext(f)[1].lower() in TEXT and os.path.abspath(p) != os.path.abspath(__file__):
            raw = open(p, "rb").read()
            try: s = raw.decode("utf-8")
            except UnicodeDecodeError: continue
            t = text(s)
            t = q_ext.sub('"%s"' % eb, t)
            t = "\n".join(map(fix_rs, t.split("\n"))) if p.endswith(".rs") else ext_txt.sub("." + eb, t)
            if t != s:
                q = p + ".tmp"; open(q, "wb").write(t.encode("utf-8")); os.remove(p); os.rename(q, p); n += 1
for d, ds, fs in os.walk(root, topdown=False):
    if any(x in SKIP for x in os.path.relpath(d, root).split(os.sep)): continue
    for f in fs + [x for x in ds if x not in SKIP]:
        g = text(f)
        if g.endswith("." + ea): g = g[:-len(ea)] + eb
        if g != f: os.rename(os.path.join(d, f), os.path.join(d, g)); n += 1
print(n, "perubahan")
