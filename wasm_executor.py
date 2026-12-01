"""Run the benchmark verifier in a fresh, capability-free WASI guest."""
import atexit
from functools import lru_cache
import hashlib
import multiprocessing
import os
from pathlib import Path
from threading import Lock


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


def _execute(script):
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


def _worker(channel):
    try:
        runtime()  # Compile once. Each request still receives a fresh guest store.
        channel.send(("ready", None))
        while True:
            channel.send(("result", _execute(channel.recv())))
    except EOFError:
        pass
    except Exception as exc:
        channel.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        channel.close()


class Supervisor:
    def __init__(self, worker=_worker, timeout=30):
        self.worker = worker
        self.timeout = timeout
        self.process = None
        self.channel = None
        self.lock = Lock()

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.process.close()
            self.process = None

    def start(self):
        context = multiprocessing.get_context("spawn")
        self.channel, child = context.Pipe()
        self.process = context.Process(target=self.worker, args=(child,), daemon=True)
        self.process.start()
        child.close()
        if not self.channel.poll(120):
            raise RuntimeError("WASI worker timed out during initialization")
        kind, message = self.channel.recv()
        if kind != "ready":
            raise RuntimeError(f"WASI initialization failed: {message}")

    def run(self, script):
        with self.lock:
            try:
                if self.process is None:
                    self.start()
                self.channel.send(script)
                if not self.channel.poll(self.timeout):
                    self.close()
                    return 25
                kind, value = self.channel.recv()
                if kind != "result":
                    raise RuntimeError(f"WASI worker failed: {value}")
                return value
            except Exception:
                self.close()
                raise


_supervisor = Supervisor()
atexit.register(_supervisor.close)


def run_script(script):
    return _supervisor.run(script)
