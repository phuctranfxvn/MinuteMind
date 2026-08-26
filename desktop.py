"""Desktop entry point: runs the existing FastAPI app, opens it in the user's
default browser, and shows a menu bar icon so the background server can be
stopped (or reopened) without a terminal.

Not using an embedded pywebview window: on macOS, pywebview's WKWebView never
implements the WKUIDelegate method macOS requires to grant getUserMedia
(microphone) access, so live recording could never work in that embedded
window, regardless of Info.plist/JS-side settings. The system browser has
full, correct getUserMedia/getDisplayMedia support, matching how this app
already works today via `uvicorn main:app` + a browser tab.
"""

import socket
import threading
import time
import webbrowser

import rumps
import uvicorn

from paths import resource_dir

MENU_BAR_ICON = str(resource_dir() / "assets" / "menubar_icon.png")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("Server did not start in time")


def run_server(port: int) -> None:
    # Imported here, not at module level: main.py sets up JOBS_DIR/
    # RECORDINGS_DIR (via paths.data_dir()) as a side effect of being
    # imported, which is fine to happen right as the server starts.
    import main as app_module

    config = uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="info")
    uvicorn.Server(config).run()


class MinuteMindMenuBarApp(rumps.App):
    def __init__(self, port: int):
        super().__init__("MinuteMind", icon=MENU_BAR_ICON, quit_button="Quit MinuteMind")
        self.port = port
        self.menu = ["Open MinuteMind"]

    @rumps.clicked("Open MinuteMind")
    def open_browser(self, _sender) -> None:
        webbrowser.open(f"http://localhost:{self.port}/")


def main() -> None:
    port = find_free_port()
    threading.Thread(target=run_server, args=(port,), daemon=True).start()
    wait_for_server(port)
    # "localhost", not the 127.0.0.1 IP literal - matches what a browser
    # treats as a secure context for getUserMedia.
    webbrowser.open(f"http://localhost:{port}/")

    MinuteMindMenuBarApp(port).run()  # blocks on the main thread; "Quit
    # MinuteMind" in the menu terminates the whole process, taking the
    # background server thread down with it.


if __name__ == "__main__":
    # Required for a frozen PyInstaller build: some dependency (numpy/torch/
    # huggingface_hub) spawns a multiprocessing worker at runtime, which
    # re-executes this same frozen binary. Without freeze_support(), that
    # re-exec runs main() again instead of dispatching to the multiprocessing
    # bootstrap, launching a second server.
    import multiprocessing

    multiprocessing.freeze_support()
    main()
