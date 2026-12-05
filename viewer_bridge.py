"""The JS-execution queue between the native shell and the WebGL viewport.

Extracted from app_window.py (P2#14 migration step 3): web/app.js is a
type=module script, so its window.* API surface only exists after
loadFinished — calling setters (or reader callbacks) earlier silently drops
the requested value. ViewerBridge owns that gate: everything queued until
the page is ready, then flushed in order.

MainWindow keeps thin delegating methods (`_run_js`) so its ~90 call sites
are unchanged; new code should prefer the bridge directly.
"""


class ViewerBridge:
    def __init__(self, web_view):
        self.web_view = web_view
        self.page_ready = False
        self.queue: list = []

    def run_js(self, script: str, callback=None):
        """Run JS now, or queue it until the page reports ready."""
        if self.page_ready:
            if callback is None:
                self.web_view.page().runJavaScript(script)
            else:
                self.web_view.page().runJavaScript(script, callback)
        else:
            self.queue.append((script, callback))

    def mark_ready(self, ok: bool):
        """loadFinished handler: flip the gate and flush the queue in order."""
        self.page_ready = bool(ok)
        if ok and self.queue:
            pending, self.queue = self.queue, []
            for script, callback in pending:
                self.run_js(script, callback)
