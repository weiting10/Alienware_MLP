#!/usr/bin/env python3
"""
PMD2X power recorder for the sweep scripts (used with --sensor pmd2x).

Drop-in replacement for sweep.py's PowerSampler: same methods (start, window, info,
static_info, stop), so the sweep loop does not change. Differences:

  * Power is the PMD2X's HPWR channel (the whole 12VHPWR cable, i.e. the sum of the six
    wires), not NVML. NVML is still used, but only for metadata: GPU name, driver,
    power limit, temperature and SM clock (so a stuck clock still shows in the manifest).
  * The PMD2X is polled in a separate process (this file, run with --serve), not a thread.
    Python runs one thread at a time, so a polling thread would slow down exactly while
    PyTorch's Python code is launching passes. A separate process polls at full speed
    regardless. It streams its samples back as text lines over a pipe.
  * Only samples where the HPWR value changes are kept. The device measures about every
    3.2 ms but is polled about every 0.35 ms, so about 9 in 10 polls repeat a value.
    Dropping the repeats loses nothing for sample-and-hold resampling (sweep.to_grid):
    a value holds until the next change. Each kept sample is timestamped with time.time()
    when the host first saw it (up to one poll, ~0.35 ms, after the device measured it),
    the same clock the sweep uses to mark inference start.

The PMD2X driver (pmd_pycore) is imported from --pmd-path, by default
../PMD2X/pmd-pycore-main relative to this file. Needs pyserial and nvidia-ml-py.
"""

import bisect
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_PMD_PATH = Path(__file__).resolve().parent.parent / "PMD2X" / "pmd-pycore-main"
HPWR_CHANNEL = 4            # PMD2X channel index of HPWR (see PMD2X_CHANNELS in pmd2.py)
FLUSH_S = 0.02              # how often the poller sends its new samples to the sweep
MAX_CONSECUTIVE_FAILS = 50


# =========================================================================== poller process

def _poll_pmd(port, pmd_path):
    """Runs in its own process (--serve): polls HPWR as fast as the USB link allows and
    writes lines to stdout:  R <port> <fw> | E <message> | D <t_seen> <polls> <fails> t,w;t,w;..."""
    out = sys.stdout

    def emit(line):
        out.write(line + "\n")
        out.flush()

    stop = []
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C is handled by the sweep, which stops us
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    try:
        sys.path.insert(0, str(pmd_path))
        import gc
        import serial
        from pmd_pycore.core import pmd2
        for h in pmd2.logger.handlers:                 # driver warnings go to stderr, not into our pipe
            if hasattr(h, "setStream"):
                h.setStream(sys.stderr)
    except Exception as e:
        emit(f"E could not import the PMD2X driver from {pmd_path}: {type(e).__name__}: {e}")
        return

    try:
        if port is None:
            ports = pmd2.get_pmd2_ports()
            if not ports:
                emit("E no PMD2/PMD2X serial port found (is the USB cable plugged in?)")
                return
            if len(ports) > 1:
                emit(f"E several PMD2/PMD2X ports found ({', '.join(p['port'] for p in ports)}); "
                     f"choose one with --pmd-port")
                return
            port = ports[0]["port"]
        ser = serial.Serial(port, 115200, timeout=0.05, write_timeout=1, rtscts=False, dsrdtr=False)
        ser.dtr = True
        time.sleep(0.1)                                # let the device's welcome push land
        ser.reset_input_buffer()
        info = pmd2.read_pmd2_device(ser)
        if info is None:
            emit(f"E {port} did not answer as a PMD2/PMD2X")
            return
        if info["ProductId"] != pmd2.PMD2X_PRODUCT_ID:
            emit(f"E {port} is a PMD2, not a PMD2X (ProductId {info['ProductId']})")
            return
    except Exception as e:
        emit(f"E could not open the PMD2X on {port}: {type(e).__name__}: {e}")
        return

    # Byte offset of HPWR's power (int32, milliwatts) inside one sensor frame.
    S, P = pmd2.PMD2XSensorStruct, pmd2.PMD2PowerSensor
    size = pmd2.sizeof(S)
    off = S.PowerReadings.offset + HPWR_CHANNEL * pmd2.sizeof(P) + P.Power.offset
    cmd = pmd2.PMD2_CMD.CMD_READ_SENSOR_VALUES.toByte()
    emit(f"R {port} {info['FwVersion']}")

    write, read, now = ser.write, ser.read, time.time
    batch, last_mw = [], None
    polls = fails = consecutive = 0
    next_flush = now() + FLUSH_S
    gc.disable()                                       # fewer pauses in the loop
    try:
        ser.reset_input_buffer()
        write(cmd)
        while not stop:
            buf = read(size)
            if len(buf) == size:
                t = now()
                write(cmd)                             # ask for the next frame right away
                mw = int.from_bytes(buf[off:off + 4], "little", signed=True)
                polls += 1
                consecutive = 0
                if mw != last_mw:
                    batch.append(f"{t:.6f},{mw / 1000:.3f}")
                    last_mw = mw
            else:
                fails += 1
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILS:
                    emit(f"E {consecutive} failed reads in a row from {port}; is another program using the PMD2X?")
                    return
                ser.reset_input_buffer()
                write(cmd)
                t = now()
            if t >= next_flush:
                emit(f"D {t:.6f} {polls} {fails} {';'.join(batch)}")
                batch = []
                next_flush = t + FLUSH_S
        emit(f"D {now():.6f} {polls} {fails} {';'.join(batch)}")
    except (BrokenPipeError, OSError):
        pass                                           # the sweep has gone away
    except Exception as e:
        emit(f"E PMD2X polling stopped: {type(e).__name__}: {e}")
    finally:
        gc.enable()
        try:
            ser.close()
        except Exception:
            pass


# =========================================================================== sampler (sweep side)

class PMDSampler(threading.Thread):
    """Collects the poller's samples; same interface as sweep.PowerSampler."""

    def __init__(self, gpu_index=0, port=None, pmd_path=DEFAULT_PMD_PATH, keep_s=180):
        super().__init__(daemon=True)
        try:
            import pynvml
        except ImportError:
            raise SystemExit("GPU metadata needs NVML. Install it with: pip install nvidia-ml-py")
        self.N = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

        self.keep_s = keep_s
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.times, self.watts = [], []                # change points: seconds since 1970, watts
        self.seen_until = 0.0                          # every poll up to this time has been received
        self.polls = self.fails = 0
        self.error = None

        # The poller is this same file run with --serve, in a fresh Python process.
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--serve", "--pmd-path", str(pmd_path)]
            + (["--pmd-port", port] if port else []),
            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, bufsize=1,
            start_new_session=True)                    # Ctrl+C in the terminal goes to the sweep only
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        first, deadline = "", time.time() + 20
        while first is not None and not first.startswith(("R ", "E ")):   # skip anything else it prints
            try:
                first = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                self.proc.kill()
                raise SystemExit("The PMD2X poller did not start within 20 s.")
        if first is None or first.startswith("E "):
            self.proc.wait(timeout=2)
            raise SystemExit("PMD2X: " + (first[2:] if first else "the poller exited without a message"))
        _, self.port, self.fw = first.split(" ", 2)

    def _pump(self):
        """Reads the poller's stdout lines into a queue (None = the poller has exited)."""
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def run(self):
        while not self.stop_event.is_set():
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                if self.error is None and not self.stop_event.is_set():
                    self.error = "the PMD2X poller process exited unexpectedly"
                break
            if line.startswith("E "):
                self.error = line[2:]
                continue
            if not line.startswith("D "):
                continue
            parts = line.split(" ", 4)
            t_seen, polls, fails = float(parts[1]), int(parts[2]), int(parts[3])
            pts = parts[4].split(";") if len(parts) > 4 and parts[4] else []
            with self.lock:
                for p in pts:
                    t, w = p.split(",")
                    self.times.append(float(t))
                    self.watts.append(float(w))
                self.seen_until = t_seen
                self.polls, self.fails = polls, fails
                drop = bisect.bisect_left(self.times, time.time() - self.keep_s)
                if drop > 1:                           # keep one sample before the cut (its value still holds)
                    del self.times[:drop - 1], self.watts[:drop - 1]

    def window(self, start, end):
        """Change points with start <= t <= end, plus the last one before start (its value holds at start)."""
        deadline = time.time() + 2.0
        while True:                                    # wait until the poller has reported past `end`
            with self.lock:
                caught_up = self.seen_until >= end
            if caught_up or self.error or time.time() > deadline:
                break
            time.sleep(0.01)
        if self.error:
            raise RuntimeError(f"PMD2X: {self.error}")
        if not caught_up:
            raise RuntimeError("PMD2X: no data received for 2 s; check the USB connection")
        with self.lock:
            i = max(bisect.bisect_left(self.times, start) - 1, 0)
            j = bisect.bisect_right(self.times, end)
            return self.times[i:j], self.watts[i:j]

    def stats(self):
        with self.lock:
            return dict(polls=self.polls, fails=self.fails, changes=len(self.times))

    def info(self):
        N, out = self.N, {}
        for key, fn in (("gpu_temp_c", lambda: N.nvmlDeviceGetTemperature(self.h, N.NVML_TEMPERATURE_GPU)),
                        ("sm_clock_mhz", lambda: N.nvmlDeviceGetClockInfo(self.h, N.NVML_CLOCK_SM))):
            try:
                out[key] = fn()
            except N.NVMLError:
                out[key] = ""
        return out

    def static_info(self):
        N, out = self.N, {}
        for key, fn in (("gpu", lambda: N.nvmlDeviceGetName(self.h)),
                        ("driver", N.nvmlSystemGetDriverVersion),
                        ("power_limit_w", lambda: N.nvmlDeviceGetPowerManagementLimit(self.h) / 1000)):
            try:
                v = fn()
                out[key] = v.decode() if isinstance(v, bytes) else v
            except N.NVMLError:
                out[key] = ""
        return out

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()                      # SIGTERM: the poller finishes its loop and closes the port
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=2)
        self.N.nvmlShutdown()


def check(seconds=3.0, port=None, pmd_path=DEFAULT_PMD_PATH):
    """Quick self-test: python pmd_sampler.py prints the poll rate and HPWR update rate."""
    s = PMDSampler(0, port, pmd_path)
    s.start()
    t0 = time.time()
    time.sleep(seconds + 0.1)
    t, w = s.window(t0, t0 + seconds)
    st = s.stats()
    s.stop()
    held = sorted(b - a for a, b in zip(t[1:], t[2:]))
    print(f"PMD2X on {s.port} (firmware {s.fw})")
    print(f"polls: {st['polls']} in total, failed reads: {st['fails']}")
    print(f"HPWR changes in {seconds:g} s: {len(t) - 1}  (~{(len(t) - 1) / seconds:.0f} Hz)")
    if held:
        print(f"value held: median {held[len(held) // 2] * 1000:.2f} ms, "
              f"shortest 1% {held[len(held) // 100] * 1000:.2f} ms")
    if w:
        print(f"HPWR now: {w[-1]:.1f} W")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Check that the PMD2X recorder works")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--pmd-port", default=None)
    p.add_argument("--pmd-path", default=str(DEFAULT_PMD_PATH))
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)   # internal: run as the poller
    a = p.parse_args()
    if a.serve:
        _poll_pmd(a.pmd_port, a.pmd_path)
    else:
        check(a.seconds, a.pmd_port, a.pmd_path)
