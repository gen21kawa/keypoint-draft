"""Start the local Keypoint Draft editor."""

import argparse
import webbrowser
from threading import Timer

from werkzeug.serving import make_server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Local port (default: select a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    from .server import create_app

    with make_server("127.0.0.1", args.port, create_app(), threaded=True) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Keypoint Draft is running at {url}\nPress Ctrl+C to close.", flush=True)
        if not args.no_browser:
            Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
