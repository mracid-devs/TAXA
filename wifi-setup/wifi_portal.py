#!/usr/bin/env python3
"""First-boot Wi-Fi setup portal for the Tax Advisor device (NetworkManager / Raspberry Pi OS).

Boot logic:
  1. Wait up to WAIT_SECONDS for wlan0 to connect to a saved network. If it does: exit.
  2. Otherwise scan for networks, start an open hotspot (AP_SSID) and a captive portal on :80.
     Phones/laptops that join the hotspot pop up the portal automatically.
  3. User picks an SSID + password -> hotspot stops -> we try to connect.
     Success: save the profile (autoconnect) and exit. Failure: hotspot comes back with the error.

Must run as root (port 80, nmcli AP control).  --dry-run serves the page on :8080 with fake data.
"""
import html, json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

AP_SSID = os.getenv("AP_SSID", "TaxAdvisor-Setup")
AP_CON = "TaxAdvisor-Setup-AP"
AP_IP = "10.42.0.1"
IFACE = os.getenv("WIFI_IFACE", "wlan0")
WAIT_SECONDS = int(os.getenv("WIFI_WAIT_SECONDS", "40"))
DNSMASQ_CONF = "/etc/NetworkManager/dnsmasq-shared.d/taxadvisor-captive.conf"
DRY = "--dry-run" in sys.argv

state = {"networks": [], "message": "", "busy": False}
lock = threading.Lock()


def run(*args, timeout=60):
    if DRY:
        print("[dry-run]", " ".join(args)); return 0, ""
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def is_connected():
    rc, out = run("nmcli", "-t", "-f", "DEVICE,STATE", "dev")
    return any(l == f"{IFACE}:connected" for l in out.splitlines())


def scan():
    if DRY:
        return [("HomeWiFi", 80, True), ("Cafe_Guest", 55, False), ("Note11pro", 40, True)]
    run("nmcli", "dev", "wifi", "rescan", "ifname", IFACE)
    time.sleep(4)
    rc, out = run("nmcli", "-t", "-e", "yes", "-f", "SSID,SIGNAL,SECURITY", "dev", "wifi", "list", "ifname", IFACE)
    best = {}
    for line in out.splitlines():
        parts = line.replace("\\:", "\0").split(":")
        if len(parts) < 3: continue
        ssid, sig, sec = (p.replace("\0", ":") for p in parts[:3])
        if not ssid or ssid == AP_SSID: continue
        try: sig = int(sig)
        except ValueError: sig = 0
        if ssid not in best or sig > best[ssid][0]:
            best[ssid] = (sig, bool(sec.strip()) and sec.strip() != "--")
    return sorted(((s, v[0], v[1]) for s, v in best.items()), key=lambda x: -x[1])


def start_ap():
    os.makedirs(os.path.dirname(DNSMASQ_CONF), exist_ok=True) if not DRY else None
    if not DRY:
        with open(DNSMASQ_CONF, "w") as f:
            f.write(f"address=/#/{AP_IP}\n")          # every hostname -> us (captive portal)
    run("nmcli", "con", "delete", AP_CON)
    run("nmcli", "con", "add", "type", "wifi", "ifname", IFACE, "con-name", AP_CON, "autoconnect", "no",
        "ssid", AP_SSID, "mode", "ap", "ipv4.method", "shared", "ipv4.addresses", f"{AP_IP}/24",
        "802-11-wireless.band", "bg")
    rc, out = run("nmcli", "con", "up", AP_CON)
    if rc != 0: print("AP failed:", out)
    return rc == 0


def stop_ap():
    run("nmcli", "con", "down", AP_CON)
    run("nmcli", "con", "delete", AP_CON)
    if not DRY and os.path.exists(DNSMASQ_CONF): os.remove(DNSMASQ_CONF)


def apply_wifi(ssid, password):
    """Runs in a thread after the HTTP response is sent."""
    time.sleep(2)                       # let the browser receive the 'connecting' page
    stop_ap()
    time.sleep(2)
    args = ["nmcli", "dev", "wifi", "connect", ssid, "ifname", IFACE]
    if password: args += ["password", password]
    rc, out = run(*args, timeout=90)
    if rc == 0 and (DRY or is_connected()):
        print("Connected to", ssid)
        with lock: state["done"] = True
        return
    print("Connect failed:", out)
    run("nmcli", "con", "delete", ssid)          # drop the bad profile
    with lock:
        state["message"] = f"Could not connect to “{ssid}”. Check the password and try again."
        state["busy"] = False
    state["networks"] = scan()
    start_ap()


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Tax Advisor Wi-Fi setup</title>
<style>body{{font-family:system-ui,sans-serif;max-width:420px;margin:0 auto;padding:20px;background:#f5f6f8;color:#1a1d23}}
h1{{font-size:1.3rem}}form{{background:#fff;padding:16px;border-radius:12px;box-shadow:0 1px 3px #0002}}
label{{display:block;margin:12px 0 4px;font-weight:600;font-size:.9rem}}
select,input{{width:100%;padding:11px;font-size:1rem;border:1px solid #bbb;border-radius:8px;box-sizing:border-box}}
button{{width:100%;margin-top:18px;padding:13px;font-size:1rem;border:0;border-radius:8px;background:#0a6cff;color:#fff}}
.msg{{background:#ffe3e3;color:#900;padding:10px;border-radius:8px;margin-bottom:12px}}small{{color:#666}}</style></head><body>
<h1>Tax Advisor – Wi-Fi setup</h1>{msg}
<form method="post" action="/connect">
<label>Network</label><select name="ssid" id="s" onchange="m.style.display=this.value==='__other'?'block':'none'">{opts}<option value="__other">Other (type name)…</option></select>
<input name="manual" id="m" placeholder="Network name" style="display:none;margin-top:8px">
<label>Password</label><input name="password" type="password" placeholder="Leave empty for open networks" autocomplete="off">
<button type="submit">Connect</button></form>
<p><small>The device will leave this setup network, join your Wi-Fi, and start working.</small></p>
<script>var m=document.getElementById('m');</script></body></html>"""

WAIT = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Connecting</title></head><body style="font-family:system-ui;max-width:420px;margin:30px auto;padding:20px">
<h2>Connecting…</h2><p>The device is joining <b>{ssid}</b>. This setup network will disappear.</p>
<p>If it works, you are done — you can reconnect your phone to your normal Wi-Fi.<br>
If the password was wrong, the <b>{ap}</b> network will reappear in about 30 seconds; reconnect to it and try again.</p></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, body, code=200, ctype="text/html; charset=utf-8", headers=()):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers: self.send_header(k, v)
        self.end_headers(); self.wfile.write(b)

    def _redirect(self):
        self._send("", 302, headers=[("Location", f"http://{AP_IP}/")])

    def do_GET(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if self.path.split("?")[0] != "/" or host not in (AP_IP, "localhost", "127.0.0.1"):
            return self._redirect()              # captive-portal probes (generate_204, hotspot-detect…) land here
        with lock:
            msg, nets = state["message"], list(state["networks"])
        opts = "".join(f'<option value="{html.escape(s, quote=True)}">{html.escape(s)} ({sig}%{"" if sec else ", open"})</option>'
                       for s, sig, sec in nets)
        self._send(PAGE.format(msg=f'<div class="msg">{html.escape(msg)}</div>' if msg else "", opts=opts))

    def do_POST(self):
        if self.path != "/connect": return self._redirect()
        n = min(int(self.headers.get("Content-Length") or 0), 4096)
        f = parse_qs(self.rfile.read(n).decode(), keep_blank_values=True)
        ssid = f.get("ssid", [""])[0]
        if ssid == "__other": ssid = f.get("manual", [""])[0].strip()
        password = f.get("password", [""])[0]
        if not ssid or len(ssid) > 32 or (password and not 8 <= len(password) <= 63):
            with lock: state["message"] = "Enter a network name and a password of 8–63 characters."
            return self._redirect()
        with lock:
            if state["busy"]: return self._redirect()
            state["busy"], state["message"] = True, ""
        self._send(WAIT.format(ssid=html.escape(ssid), ap=html.escape(AP_SSID)))
        threading.Thread(target=apply_wifi, args=(ssid, password), daemon=True).start()


def main():
    if not DRY:
        deadline = time.time() + WAIT_SECONDS
        while time.time() < deadline:
            if is_connected(): print("Wi-Fi already connected; nothing to do."); return
            time.sleep(3)
        print("No Wi-Fi connection; starting setup portal.")
    state["networks"] = scan()
    if not DRY and not start_ap(): sys.exit(1)
    srv = ThreadingHTTPServer(("0.0.0.0", 8080 if DRY else 80), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        while not state.get("done"): time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        if not state.get("done"): stop_ap()


if __name__ == "__main__":
    main()
