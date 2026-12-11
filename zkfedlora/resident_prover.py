"""Client for a local decoder prover over private stdin/stdout pipes."""

import json
import os
import selectors
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic


class DecoderProverRejected(RuntimeError):
    """The current request failed and the prover can accept another request."""


class ResidentDecoderProver:
    def __init__(self, process: subprocess.Popen, log, timeout: float):
        self.process = process
        self.log = log
        self.timeout = timeout
        self.pid = process.pid

    def _response(self) -> dict:
        deadline = monotonic() + self.timeout
        line = bytearray()
        with selectors.DefaultSelector() as poll:
            poll.register(self.process.stdout, selectors.EVENT_READ)
            while not line.endswith(b"\n"):
                if not poll.select(max(0, deadline - monotonic())):
                    self.process.kill()
                    raise TimeoutError("decoder prover did not respond in time")
                chunk = os.read(self.process.stdout.fileno(), 4096)
                if not chunk:
                    self.process.wait(timeout=5)
                    self.log.seek(max(0, os.fstat(self.log.fileno()).st_size - 4096))
                    raise RuntimeError(f"decoder prover closed its pipe: {self.log.read().decode(errors='replace')}")
                line.extend(chunk)
                if len(line) > 128 * 1024:
                    self.process.kill()
                    raise RuntimeError("decoder prover response exceeded the protocol limit")
        return json.loads(line)

    def prove(self, statement: Path, witness: Path, membership: Path | None, bundle: Path, *, variant: str | None = None) -> None:
        """Submit one proof request. Calls on the same worker must be sequential."""
        paths = dict(statement=statement, witness=witness, bundle=bundle)
        if membership is not None:
            paths["membership"] = membership
        request = {name: str(path.absolute()) for name, path in paths.items()}
        if variant is not None:
            request["variant"] = variant
        message = (json.dumps(request) + "\n").encode("utf-8")
        if len(message) >= 64 * 1024:
            raise ValueError("decoder prover request exceeds the protocol limit")
        self.process.stdin.write(message)
        self.process.stdin.flush()
        response = self._response()
        if "error" in response:
            raise DecoderProverRejected(response["error"])
        if response != {"ok": True}:
            raise RuntimeError("unexpected decoder prover response")


@contextmanager
def resident_decoder_prover(executable: Path, keys: Path, *, env: dict | None = None, timeout: float = 180,
                            baseline: bool = False, projection: bool = False):
    """Start one worker, wait for the key to load, and close it on exit."""
    if baseline and projection:
        raise ValueError("choose only one prover mode")
    command = "serve-projection-prover" if projection else ("serve-decoder-baseline" if baseline else "serve-decoder-prover")
    with TemporaryFile() as log, subprocess.Popen(
        [str(executable.resolve()), command, str(keys.resolve())],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
    ) as process:
        prover = ResidentDecoderProver(process, log, timeout)
        try:
            if prover._response() != {"ready": True}:
                raise RuntimeError("decoder prover did not acknowledge startup")
            yield prover
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
