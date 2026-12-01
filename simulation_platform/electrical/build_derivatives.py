"""Generate and compile the exact local Jacobian and directional curvature kernel."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from impedance_kernel import ROOT, ca, make_functions
from study_paths import derivative_library


def build():
    target = derivative_library().parent
    target.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    try:
        os.chdir(target)
        started = time.perf_counter()
        functions = make_functions()
        gen = ca.CodeGenerator("port_physics.c", {"with_header": True})
        for f in functions:
            gen.add(f)
        gen.generate()
        path = target / "port_physics.c"
        generation = time.perf_counter() - started
        system_cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc") or shutil.which("zig")
        if system_cc is None:
            raise RuntimeError("Set CC to an installed C compiler.")
        compiler = [system_cc, "cc"] if Path(system_cc).stem.lower() == "zig" else [system_cc]
        # AD already shares common subexpressions. Additional optimizer passes make
        # compile time prohibitive on this straight-line Hessian on Windows.
        completed = subprocess.run(compiler + ["-shared", "-O0", *([] if os.name == "nt" else ["-fPIC"]), "port_physics.c", "-o", derivative_library().name],
                                   cwd=target, check=True)
        generated = path.read_text(encoding="utf8")
        info = {"functions": {f.name(): f.n_instructions() for f in functions},
                "n_nonzeros": {f.name(): f.sparsity_out(0).nnz() for f in functions},
                "codegen_s": generation, "compile_s": time.perf_counter() - started - generation,
                "generated_assignments": len(re.findall(r"^\s*a\d+\s*=", generated, re.MULTILINE)),
                "counted_as_authored_source": False, "casadi_version": ca.__version__,
                "hash_c": hashlib.sha256(path.read_bytes()).hexdigest()}
        (ROOT / "results" / "physical_derivatives.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        print(info)
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    build()
