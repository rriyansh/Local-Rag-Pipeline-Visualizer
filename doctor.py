import importlib
import py_compile
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

MODULES = ("streamlit", "chromadb", "ollama", "numpy", "pandas", "dotenv")
FILES = (
    "config.py",
    "i18n.py",
    "security.py",
    "text_processing.py",
    "llm.py",
    "vector_store.py",
    "rag.py",
    "ingest.py",
    "ui_components.py",
    "app.py",
)


def report(ok, label, detail="", warn=False):
    suffix = f"  ({detail})" if detail else ""
    mark = "OK  " if ok else ("WARN" if warn else "FAIL")
    print(f"{mark}  {label}{suffix}")
    return ok or warn


def check_python():
    version = ".".join(str(part) for part in sys.version_info[:3])
    return [report(sys.version_info >= (3, 10), "Python 3.10 or newer", version)]


def check_modules():
    results = []
    for name in MODULES:
        try:
            importlib.import_module(name)
            results.append(report(True, f"package {name}"))
        except Exception as exc:
            results.append(report(False, f"package {name}", str(exc)[:120]))
    return results


def check_files():
    results = []
    for name in FILES:
        path = BASE / name
        if not path.exists() or path.stat().st_size == 0:
            results.append(report(False, name, "missing or empty, write this file again"))
            continue
        try:
            py_compile.compile(str(path), doraise=True)
            lines = len(path.read_text(encoding="utf-8").splitlines())
            results.append(report(True, name, f"{lines} lines"))
        except Exception as exc:
            last = str(exc).strip().splitlines()[-1][:140]
            results.append(report(False, name, f"broken, write this file again: {last}"))
    if not all(results):
        return results
    try:
        import config
        from ingest import MAX_FILE_BYTES, parse_chunks, prepare

        corpus = config.DATA_FILE
        with corpus.open("rb") as source:
            raw = source.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"File is larger than {MAX_FILE_BYTES} bytes.")
        chunks = prepare(parse_chunks(raw.decode("utf-8-sig")))
        if not chunks:
            raise ValueError("No usable text after cleaning.")
    except (OSError, ValueError) as exc:
        results.append(report(False, "Configured FAQ corpus", str(exc)[:160]))
    else:
        results.append(report(True, "Configured FAQ corpus", f"{len(chunks)} usable blocks in {corpus}"))
    if not (BASE / ".env").exists():
        results.append(report(False, ".env", "optional; using environment and defaults", warn=True))
    return results


def check_runtime():
    results = []
    try:
        import llm

        status = llm.health_check()
        detail = "" if status.ok else f"{status.code}: {status.detail}"
        results.append(report(status.ok, "Ollama running with both models", detail))
    except Exception as exc:
        results.append(report(False, "Ollama check", str(exc)[:160]))
    try:
        import vector_store

        problem = vector_store.index_problem()
        if problem is None:
            results.append(report(True, "FAQ index", f"{vector_store.count()} chunks"))
        else:
            hint = f"{problem}: open Knowledge base and click Build index, or run python ingest.py"
            results.append(report(False, "FAQ index", hint, warn=True))
    except Exception as exc:
        results.append(report(False, "FAQ index", str(exc)[:160]))
    try:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(BASE / "app.py"), default_timeout=90).run()
        errors = [str(item.value) for item in app.exception]
        titles = [item.value for item in app.title]
        ok = not errors and bool(titles)
        detail = titles[0] if ok else (errors[0][:200] if errors else "page drew nothing")
        results.append(report(ok, "App draws its interface", detail))
    except Exception as exc:
        results.append(report(False, "App draws its interface", str(exc)[:200]))
    return results


def main():
    print(f"Project folder: {BASE}\n")
    results = check_python() + check_modules()
    if all(results):
        results += check_files()
    if all(results):
        print()
        results += check_runtime()
    else:
        print("\nSkipping the runtime checks until the FAIL lines above are fixed.")
    print()
    if all(results):
        print("All checks passed. Start the app with: streamlit run app.py")
        sys.exit(0)
    print("Fix the FAIL lines above, then run: python doctor.py")
    sys.exit(1)


if __name__ == "__main__":
    main()
