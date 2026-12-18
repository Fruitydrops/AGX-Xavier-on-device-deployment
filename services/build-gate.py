"""Build a private b8500 server with a cooperative decode gate, reusing existing objects."""
from pathlib import Path
import shlex, subprocess, tempfile
here = Path(__file__).resolve().parent
root = Path.home() / 'runtimes/llama.cpp-b8500'
build = root / 'build/tools/server'
output = here.parent / '.tools/ff-server'
output.mkdir(exist_ok=True)
source = (root / 'tools/server/server-context.cpp').read_text()
key = 'const int ret = llama_decode(ctx, batch_view);'
if source.count(key) != 1:
    raise SystemExit('Unsupported llama.cpp revision')
flags = (build/'CMakeFiles/server-context.dir/flags.make').read_text().splitlines()
args = [arg for line in flags if line.startswith('CXX_') for arg in shlex.split(line.split(' = ',1)[1])]
link = shlex.split((build/'CMakeFiles/llama-server.dir/link.txt').read_text())
with tempfile.TemporaryDirectory(dir=output) as tmp:
    d = Path(tmp)
    src = d/'server-context.cpp'
    src.write_text(source.replace(key, 'ff_before_decode();\n            '+key))
    obj = d/'context.o'
    subprocess.run([link[0],*args,'-include',str(here/'decode_gate.h'),'-c',str(src),'-o',str(obj)],cwd=build,check=True)
    link.insert(link.index('libserver-context.a'),str(obj))
    link[link.index('-o')+1] = str(d/'llama-server')
    subprocess.run(link,cwd=build,check=True)
    (d/'llama-server').replace(output/'llama-server')
