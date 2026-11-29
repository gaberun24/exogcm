"""Start the ExoGCM GUI:  exogcm   (or: python -m exogcm.gui)

    exogcm                    start the server and open http://localhost:8050 in the browser
    exogcm --port 8060        another port
    exogcm --no-open          do not open the browser
    exogcm --runs DIR         where the runs are kept (default: <home>/runs, exogcm.paths)
"""
import argparse
import threading
import webbrowser


def main(argv=None) -> int:
    from exogcm import fetch, paths
    from exogcm.gui.server import serve

    p = argparse.ArgumentParser(prog="exogcm", description="ExoGCM: climate model for rocky "
                                "exoplanets, with a browser GUI")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 in Docker)")
    p.add_argument("--port", type=int, default=8050)
    p.add_argument("--runs", default=None, help="directory for run outputs")
    p.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = p.parse_args(argv)

    try:
        httpd, manager = serve(args.host, args.port, args.runs)
    except OSError as e:
        print(f"Cannot listen on port {args.port} ({e}). Is ExoGCM already running? "
              f"Try:  exogcm --port {args.port + 1}")
        return 1
    url = f"http://localhost:{args.port}"
    print(f"ExoGCM GUI: {url}  (runs in {manager.runs_dir})", flush=True)
    missing = [n for n in fetch.GROUPS["basic"] if not fetch.status()["sets"][n]["installed"]]
    print(f"data folder: {paths.data_dir()}" + (
        "  (optional data not downloaded yet: the Data card of the GUI, or  python -m exogcm.fetch basic)"
        if missing else ""), flush=True)
    try:
        import jax
        dev = jax.devices()[0]
        print(f"computing on: {dev.platform.upper()} ({dev})" + (
            "" if dev.platform == "gpu" else "  - no GPU found: fine for gray radiation at T21, slow for the rest"),
            flush=True)
    except Exception as e:  # noqa: BLE001 - the server still starts and says more in a run's log
        print(f"JAX did not start: {e}", flush=True)
    print("Stop with Ctrl+C.", flush=True)
    if not args.no_open and args.host in ("127.0.0.1", "localhost"):
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
