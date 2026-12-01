"""Run the benchmark verifier in a fresh, capability-free WASI guest."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path


@lru_cache(maxsize=1)
def runtime():
    import wasmtime as wt

    path = Path(os.environ["CODING_BUDGET_WASM"])
    wasm = path.read_bytes()
    if hashlib.sha256(wasm).hexdigest() != "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763":
        raise ValueError("Unexpected CPython WASI module checksum")
    config = wt.Config()
    config.consume_fuel = True
    engine = wt.Engine(config)
    linker = wt.Linker(engine)
    linker.define_wasi()
    return engine, linker, wt.Module(engine, wasm)


def run_script(script):
    import wasmtime as wt

    engine, linker, module = runtime()
    wasi = wt.WasiConfig()
    wasi.argv = ["python", "-B", "-c", script]
    # Default streams are disconnected. Grant no host directories or environment.
    with wt.Store(engine) as store:
        store.set_limits(memory_size=128 << 20)
        store.set_fuel(1_000_000_000)
        store.set_wasi(wasi)
        instance = linker.instantiate(store, module)
        try:
            instance.exports(store)["_start"](store)
        except wt.ExitTrap as exc:
            return exc.code
        except wt.Trap:
            return 25
    return 0
