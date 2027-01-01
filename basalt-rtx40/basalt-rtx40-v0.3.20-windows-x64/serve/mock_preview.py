"""Mock preview of the web panel: the real static files plus SSE state/log streams and API stubs.

    python serve/mock_preview.py        ->        http://127.0.0.1:8788/

The frames mirror what service_status.metrics(), util.telemetry and the router put on the wire, so the panel
renders as it does against the real engine; the values are invented but shaped and animated plausibly. Nothing
here is authorized, so the lock screen (shown only on HTTP 401) never appears.
"""
import json
import os
import random
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
PORT = 8788  # 8787 belongs to the watchdog's admin panel; we stay off its port
MODEL = "Qwen4-35B-A3B-Uncensored"
ALT_MODEL = "Qwen4-35B-A3B-Uncensored-STQ-8GB"
T0 = time.time()
STARTED = int(T0) - 26 * 3600          # the engine "started" 26 hours ago
KEEP = 120                             # history points kept per series
MAP_CELLS = 576                        # the engine's expert map: 576 hexagon cells over the model's experts
CELL_HEAT = {0: 1.0, 1: 0.55, 2: 0.2}  # a cell's lookups a second scale by its tier: VRAM hot, RAM mid, CPU cold


def push(series, value):
    series.append(value)
    if len(series) > KEEP:
        del series[0]


class Sim:
    """The invented engine: one 4090, two slots, a generating request and a growing log."""

    def __init__(self):
        self.lock = threading.Lock()
        self.tick = 0
        self.gen = 312
        self.elapsed = 41.0
        self.kv_used = 9216
        self.logs = []
        self.next_log_id = 1
        h = self.hist = {
            "tok_s": [round(random.uniform(38.0, 55.0), 1) for _ in range(90)],
            "prefill_tok_s_mean": [round(random.uniform(430.0, 640.0), 1) for _ in range(90)],
            "slot_tok_s": [[round(random.uniform(38.0, 55.0), 1) if i % 3 else None for i in range(90)],
                           [None] * 90],
            "disk_hist": [round(random.uniform(0.0, 30.0), 1) for _ in range(90)],
            "gpus": {"util": [random.randint(62, 92) for _ in range(90)],
                     "power": [random.randint(360, 445) for _ in range(90)],
                     "temp": [random.randint(64, 75) for _ in range(90)],
                     "mem_used": [random.randint(15600, 16400) for _ in range(90)],
                     "pcie_rx_mb": [random.randint(90, 420) for _ in range(90)],
                     "pcie_tx_mb": [random.randint(60, 310) for _ in range(90)]},
        }
        self._seed_logs()
        # the expert map's stable home per cell (rows are bands of layers): mostly VRAM, a tail of RAM and a few
        # CPU cells toward the bottom, so the stone shows the split the way the real XMAP does
        rng = random.Random(7)
        self.map_tier = []
        for i in range(MAP_CELLS):
            row = i // 36
            r = rng.random()
            if row >= 13 and r < 0.10:
                self.map_tier.append(2)          # cpu
            elif row >= 9 and r < 0.30:
                self.map_tier.append(1)          # peer/RAM
            else:
                self.map_tier.append(0)          # vram

    # ------------------------------------------------------------------ logs
    LOG_POOL = [
        ("engine", "info", "STATS slot 0: {n} tokens, draft acceptance {a:.2f}"),
        ("engine", "info", "CONV parked {m} MiB of experts for {k} slots"),
        ("engine", "warn", "KV pool at {p}% capacity"),
        ("router", "info", "queue depth {q}, granted {g}"),
        ("http", "info", "POST /v1/chat/completions 200 {ms}ms"),
        ("telemetry", "debug", "gpu0 util {u}% power {w}W temp {t}C"),
        ("engine", "info", "expert hit rate {h:.3f} over the last window"),
    ]

    def _seed_logs(self):
        for i in range(28):
            self._add_log(T0 - (28 - i) * 7.0)

    def _add_log(self, when=None):
        src, lvl, msg = random.choice(self.LOG_POOL)
        line = {"id": self.next_log_id, "t": when or time.time(), "src": src, "lvl": lvl,
                "msg": msg.format(n=random.randint(200, 2000), a=random.uniform(0.6, 0.95),
                                  m=random.randint(512, 4096), k=random.randint(1, 4),
                                  p=random.randint(62, 91), q=random.randint(0, 2), g=random.randint(1, 3),
                                  ms=random.randint(800, 4200), u=random.randint(60, 95),
                                  w=random.randint(350, 450), t=random.randint(60, 78),
                                  h=random.uniform(0.7, 0.99))}
        self.next_log_id += 1
        self.logs.append(line)
        if len(self.logs) > 400:
            del self.logs[0]
        return line

    def logs_since(self, after):
        with self.lock:
            return [l for l in self.logs if l["id"] > after]

    # ---------------------------------------------------------------- state
    def frame(self):
        with self.lock:
            self.tick += 1
            self.gen += random.randint(28, 52)
            self.elapsed += 1.0
            self.kv_used = max(4096, min(32768, self.kv_used + random.randint(-60, 180)))
            rate = round(random.uniform(40.0, 52.0), 1)
            push(self.hist["tok_s"], rate)
            push(self.hist["prefill_tok_s_mean"], round(random.uniform(460.0, 620.0), 1))
            push(self.hist["slot_tok_s"][0], rate)
            for k, v in (("util", random.randint(64, 92)), ("power", random.randint(365, 445)),
                         ("temp", random.randint(65, 75)), ("mem_used", random.randint(15650, 16350)),
                         ("pcie_rx_mb", random.randint(100, 400)), ("pcie_tx_mb", random.randint(70, 300))):
                push(self.hist["gpus"][k], v)
            push(self.hist["disk_hist"], round(random.uniform(0.0, 30.0), 1))
            if self.tick % 2 == 0:
                self._add_log()

            return {
                "engine": {"model": MODEL, "gpus": "0", "state": "generating",
                           "expert_slots": 48, "expert_total": 48, "spill": False},
                "live": {"state": "generating", "prompt_tokens": 1284, "generated": self.gen,
                         "elapsed_s": round(self.elapsed, 1), "tok_s": rate, "phase": "decode",
                         "prefill_tok_s_mean": round(random.uniform(480.0, 600.0), 1),
                         "load": round(random.uniform(0.5, 0.75), 2), "queued": 0,
                         "slots": {"total": 2, "active": 1, "queue_depth": 0}, "queue": [],
                         "kv": {"used_tokens": self.kv_used, "capacity_tokens": 32768}, "preempted": 0},
                "requests": self.history(),
                "best": {"decode": {"tok_s": 51.7, "id": "a1b2c3d4e5f6", "time": T0 - 3600, "output_tokens": 812},
                         "prefill": {"tok_s": 623.4, "id": "f6e5d4c3b2a1", "time": T0 - 7200, "read_tokens": 2048}},
                "experts_map": {"kind": "experts", "total": 184320, "window_s": 1,
                                "tier": self.map_tier,
                                "routed": [round(random.uniform(0.0, 42.0) * CELL_HEAT[t], 2) for t in self.map_tier],
                                "recent": [round(random.uniform(0.0, 60.0) * CELL_HEAT[t], 2) for t in self.map_tier]},
                "gaps": None,
                "started": STARTED,
                "totals": {"requests": 148, "prompt": 512340, "written": 98412, "reused": 210450,
                           "prompt_ms": 1240000, "decode_ms": 2310000, "since": STARTED,
                           "cost_output_per_million": 0.60, "cost_cache_write_per_million": 0.30,
                           "cost_cache_hit_per_million": 0.15},
                "conversation": {"parked": 2, "bytes": 536870912, "tier": "resident"},
                "hardware": {
                    "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "bus": "00000000:01:00.0",
                              "util": self.hist["gpus"]["util"][-1], "mem_used": self.hist["gpus"]["mem_used"][-1],
                              "mem_total": 24576, "temp": self.hist["gpus"]["temp"][-1],
                              "power": self.hist["gpus"]["power"][-1], "power_limit": 450,
                              "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 16,
                              "mem_used_peak": max(self.hist["gpus"]["mem_used"]),
                              "expert_slots": 48, "h2d_gbps": round(random.uniform(10.5, 12.4), 1),
                              "vram_parts": {"experts": 14336, "kv": 1024, "other": 860}}],
                    "cpu": round(random.uniform(18.0, 42.0), 1),
                    "ram_used": random.randint(20800, 22400), "ram_total": 65536,
                    "disk_read_mb": self.hist["disk_hist"][-1], "disk_hist": list(self.hist["disk_hist"]),
                    "cpu_ccd": None,
                    "ram_parts": {"experts": 15032320, "page_cache": 8200, "other": 3100}},
                "hardware_static": {"gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090",
                                              "bus": "00000000:01:00.0"}],
                                    "cpu_name": "AMD Ryzen 9 7950X 16-Core Processor",
                                    "cores": 16, "threads": 32, "driver": "561.09", "cuda": "12.6"},
                "history": {"tok_s": list(self.hist["tok_s"]),
                            "prefill_tok_s_mean": list(self.hist["prefill_tok_s_mean"]),
                            "slot_tok_s": [list(s) for s in self.hist["slot_tok_s"]],
                            "gpus": [{"index": 0, **{k: list(v) for k, v in self.hist["gpus"].items()}}]},
                "slots": self.slot_rows(),
                "models": self.models(),
                "swap": None,
                "build": {"version": "v0.3.20", "commit": "9f2c1ab"},
            }

    def slot_rows(self):
        accept_hist = [round(random.uniform(0.4, 0.95), 2) if i % 4 else None for i in range(60)]
        return [
            {"id": 0, "n_ctx": 32768, "is_processing": True, "state": "decoding",
             "api": "/v1/chat/completions", "model": MODEL, "tok_s": round(random.uniform(41.0, 49.0), 1),
             "generated": self.gen, "max_tokens": 2048, "prompt_tokens": 1284, "prefill_done": 1284,
             "reused": 512, "ttft_s": 2.31, "draft_len": 3.8, "ctx_used": 1284 + self.gen,
             "drafts_offered": 1204, "drafts_accepted": 861, "started": T0 - 41, "path": "/v1/chat/completions",
             "prompt_ms": 2140, "accept_pos": [0.91, 0.78, 0.55, 0.32], "accept_hist": accept_hist,
             "hit": {"vram": 0.93, "peer": 0.04, "bus": 0.0, "cpu": 0.03,
                     "lookups_s": random.randint(600, 900), "peer_s": random.randint(20, 45),
                     "bus_s": 0, "ram_s": random.randint(15, 35)}},
            {"id": 1, "n_ctx": 32768, "is_processing": False, "state": "idle", "api": None, "model": None,
             "tok_s": 0.0, "generated": 0, "max_tokens": None, "prompt_tokens": 0, "prefill_done": 0,
             "reused": None, "ttft_s": None, "draft_len": None, "ctx_used": 0, "drafts_offered": None,
             "drafts_accepted": None, "started": None, "path": None, "prompt_ms": None,
             "accept_pos": None, "accept_hist": None, "hit": None},
        ]

    def models(self):
        return [
            {"id": MODEL, "object": "model", "created": STARTED, "owned_by": "basalt", "source": "preset",
             "status": {"value": "loaded"}, "asleep": False, "meta": {"n_ctx": 32768},
             "architecture": "qwen4_moe", "reasoning": True, "basalt": {"gpu_ids": [0]},
             "context_length": 32768, "parked_mib": None, "running": 1, "queued": 0},
            {"id": ALT_MODEL, "object": "model", "created": STARTED, "owned_by": "basalt", "source": "preset",
             "status": {"value": "unloaded"}, "asleep": False, "meta": {"n_ctx": 8192},
             "architecture": "qwen4_moe", "reasoning": True, "basalt": {"gpu_ids": [0]},
             "context_length": 8192, "parked_mib": None, "running": 0, "queued": 0},
        ]

    # ------------------------------------------------------------- requests
    # two shapes go out: /api/monitor serves the router's record (started_at/state/wallclock_s), while the
    # state frame carries the service's history (service_finish.py: time/duration_s/finish/prompt_tokens/
    # reused/output_tokens/prompt_ms/decode_tok_s/hit_rate/drafts_*/ttft_s/draft_len), newest first
    def history(self):
        return [
            {"id": "r_0148", "path": "/v1/chat/completions", "slot": 0,
             "time": T0 - 96, "duration_s": 118.4, "finish": "stop",
             "prompt_tokens": 2140, "reused": 640, "output_tokens": 906,
             "prompt_ms": 2410.0, "decode_tok_s": 46.3, "hit_rate": 0.91,
             "pcie_share": 0.05, "ssd_share": 0.0,
             "drafts_offered": 1104, "drafts_accepted": 823,
             "ttft_s": 2.41, "draft_len": 3.71},
            {"id": "r_0147", "path": "/v1/chat/completions", "slot": 1,
             "time": T0 - 5400, "duration_s": 96.4, "finish": "stop",
             "prompt_tokens": 860, "reused": None, "output_tokens": 412,
             "prompt_ms": 1870.0, "decode_tok_s": 44.8, "hit_rate": 0.87,
             "pcie_share": 0.06, "ssd_share": 0.0,
             "drafts_offered": 512, "drafts_accepted": 388,
             "ttft_s": 1.92, "draft_len": 3.42},
            {"id": "r_0146", "path": "/v1/completions", "slot": 0,
             "time": T0 - 8100, "duration_s": 204.7, "finish": "length",
             "prompt_tokens": 3260, "reused": 2560, "output_tokens": 2048,
             "prompt_ms": 3120.0, "decode_tok_s": 47.2, "hit_rate": 0.83,
             "pcie_share": 0.09, "ssd_share": 0.01,
             "drafts_offered": None, "drafts_accepted": None,
             "ttft_s": 3.05, "draft_len": None},
        ]

    def records(self):
        done = [self._record("c9d2e8f10a4b", "completed", 5400, 860, 412,
                             "Summarize the expert offload tiers in one paragraph.",
                             "The engine keeps expert weights in four tiers: resident in VRAM, on a peer card, "
                             "across the bus, or in system RAM. Lookups are routed tier by tier, and the hit "
                             "rate shows how much of the MoE stayed on the card."),
                self._record("b7a1c4d90e2f", "completed", 2100, 1240, 780,
                             "Write a bash snippet that tails the log stream.",
                             "```bash\nwhile :; do curl -N 'http://127.0.0.1:8081/api/logs/stream' "
                             "| grep --line-buffered '^data:'; sleep 2; done\n```"),
                self._record("a1b2c3d4e5f6", "generating", 41, 1284, self.gen - 312 + 1,
                             "How do the expert tiers split the MoE weights?", "", stream=True)]
        return done

    def _record(self, rid, state, ago, prompt, completion, text, output, stream=False):
        st = T0 - ago
        return {"id": rid, "path": "/v1/chat/completions", "model": MODEL, "started_at": st,
                "finished_at": st + 90 if state == "completed" else None, "state": state, "stream": stream,
                "response_format": None, "input": text, "input_truncated": False,
                "output": output, "output_truncated": False, "reasoning": "", "reasoning_truncated": False,
                "response": "", "response_truncated": False, "tools": [], "tool_calls": [],
                "tool_calls_truncated": False, "error": None, "http_status": 200,
                "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                          "total_tokens": prompt + completion},
                "timings": {"predicted_per_second": round(random.uniform(40.0, 50.0), 1),
                            "prompt_ms": random.randint(1500, 3200)},
                "wallclock_s": round(time.time() - st, 1), "first_token_s": round(random.uniform(1.2, 3.0), 2),
                "cpu": False, "build": None}


SIM = Sim()

REASONING = ("The user wants a short primer on how the expert tiers split the MoE weights. "
             "I'll cover vram, peer, bus and cpu tiers, then give the rule of thumb for sizing the pool.")
ANSWER = """**The expert tiers**, from fastest to slowest:

1. **vram** — experts that fit entirely on the card; lookups never leave the GPU.
2. **peer** — a second card over the interconnect; the weights live there, not on this GPU.
3. **bus** — streamed across PCIe when a tier does not fit anywhere resident.
4. **cpu** — the last resort: weights paged from system RAM.

```text
# rule of thumb
expert_slots x slot_mib + kv_mib <= vram  ->  everything resident
```

The hit rate under *Experts* shows the share of lookups each tier served for the last request."""


def chunks_of(text):
    words = text.split(" ")
    out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= 3:
            out.append(" ".join(cur) + " ")
            cur = []
    if cur:
        out[-1] += " ".join(cur)
    return out


class Preview(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def log_message(self, fmt, *args):          # keep the console quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    # ------------------------------------------------------------- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

    def _sse(self, event, data):
        self.wfile.write(b"event: %s\ndata: %s\n\n" % (event.encode(), json.dumps(data).encode()))
        self.wfile.flush()

    # --------------------------------------------------------------- routes
    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/":
            self.path = "/web/index.html"
        elif p.startswith("/fonts/"):                       # the real server maps /fonts/ into web/
            self.path = "/web" + p
        elif p == "/api/state/stream":
            return self._state_stream()
        elif p == "/api/logs/stream":
            return self._log_stream(parse_qs(u.query))
        elif p == "/api/monitor":
            return self._json({"requests": SIM.records(), "capacity": 200, "in_flight": 1})
        elif p == "/api/docs/search":
            return self._json({"results": []})
        elif p == "/api/docs/read":
            return self._json({"content": ""})
        elif p == "/api/salty/config":
            return self._json({})
        elif p == "/v1/models":
            return self._json({"object": "list", "data": SIM.models()})
        elif p == "/health":
            return self._json({"status": "ok"})
        elif p.startswith("/api/"):
            return self._json({})
        return super().do_GET()

    def do_POST(self):
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if p == "/v1/chat/completions":
            return self._chat(body)
        if p == "/api/salty/save":
            return self._json({"backup": "salty.yaml.bak"})
        return self._json({"ok": True})

    # ----------------------------------------------------------- SSE streams
    def _state_stream(self):
        self._sse_open()
        try:
            while True:
                self._sse("state", SIM.frame())
                time.sleep(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _log_stream(self, q):
        self._sse_open()
        after = int((q.get("after") or ["-1"])[0])
        inst = (q.get("instance") or ["mock"])[0]
        try:
            seed = SIM.logs_since(after)[-40:]
            last = seed[-1]["id"] if seed else after
            beat = time.time()
            self._sse("logs", {"lines": seed, "last": last, "next": last + 1,
                               "instance_id": inst, "reset": False, "dropped": 0})
            while True:
                new = SIM.logs_since(last)
                if new:
                    for line in new:
                        self._sse("logs", {"lines": [line], "last": line["id"], "next": line["id"] + 1,
                                           "instance_id": inst, "reset": False, "dropped": 0})
                    last = new[-1]["id"]
                elif time.time() - beat > 10:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    beat = time.time()
                time.sleep(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # ----------------------------------------------------------------- chat
    def _chat(self, body):
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            req = {}
        if not req.get("stream", True):
            return self._json({"id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()),
                               "model": MODEL,
                               "choices": [{"index": 0, "message": {"role": "assistant", "content": ANSWER},
                                            "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 1284, "completion_tokens": 160, "total_tokens": 1444}})
        self._sse_open()
        cid = "chatcmpl-mock%04x" % random.randrange(0x10000)

        def chunk(delta, finish=None, **extra):
            c = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            c.update(extra)
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.flush()

        try:
            chunk({"role": "assistant", "content": ""})
            for word in chunks_of(REASONING):
                chunk({"reasoning_content": word})
                time.sleep(0.03)
            for word in chunks_of(ANSWER):
                chunk({"content": word})
                time.sleep(0.03)
            chunk({}, "stop", usage={"prompt_tokens": 1284, "completion_tokens": 160, "total_tokens": 1444},
                  timings={"predicted_per_second": round(random.uniform(42.0, 48.0), 1),
                           "prompt_ms": random.randint(1800, 2600)})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def main():
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Preview)
    print("mock preview on http://127.0.0.1:%d/" % PORT)
    srv.serve_forever()


if __name__ == "__main__":
    main()