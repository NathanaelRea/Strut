"""Chromium DevTools transport over its inherited debugging pipe."""

import json
import os
import select
import subprocess
import sys
import time
from contextlib import suppress


class Chromium:
    def __init__(self, executable, profile, log, gpu, env):
        self.request = 0
        self.buffer = bytearray()
        self.session = None
        browser_read, self.send = os.pipe()
        self.receive, browser_write = os.pipe()
        flags = (
            [
                "--enable-gpu",
                "--use-angle=vulkan",
                "--enable-features=Vulkan",
                "--ignore-gpu-blocklist",
            ]
            if gpu
            else ["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
        )
        # Duplicate both descriptors before touching Chromium's reserved fd 3 and 4.
        launch = """
import os, sys
reader, writer = (os.dup(int(arg)) for arg in sys.argv[1:3])
os.dup2(reader, 3)
os.dup2(writer, 4)
os.set_inheritable(3, True)
os.set_inheritable(4, True)
os.execv(sys.argv[3], sys.argv[3:])
"""
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    launch,
                    str(browser_read),
                    str(browser_write),
                    executable,
                    "--headless",
                    "--remote-debugging-pipe",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-crash-reporter",
                    "--disable-breakpad",
                    "--disable-background-networking",
                    "--disable-dev-shm-usage",
                    f"--user-data-dir={profile}",
                    *flags,
                    "about:blank",
                ],
                pass_fds=(browser_read, browser_write),
                start_new_session=True,
                env=env,
                stdout=log,
                stderr=log,
            )
        except BaseException:
            self.close()
            raise
        finally:
            os.close(browser_read)
            os.close(browser_write)

    def close(self):
        os.close(self.send)
        os.close(self.receive)

    def quit(self):
        # Closing the browser over CDP lets Chromium shut down its detached
        # crash reporting helpers. The process-group cleanup still runs after it.
        with suppress(OSError, RuntimeError, subprocess.TimeoutExpired):
            self.call("Browser.close", browser=True, timeout=2)
            self.process.wait(timeout=2)

    def call(self, method, *, browser=False, timeout=45, **params):
        self.request += 1
        request = {"id": self.request, "method": method, "params": params}
        if self.session and not browser:
            request["sessionId"] = self.session
        payload = memoryview(json.dumps(request).encode() + b"\0")
        while payload:
            payload = payload[os.write(self.send, payload) :]
        deadline = time.monotonic() + timeout
        while True:
            end = self.buffer.find(0)
            if end >= 0:
                message = json.loads(self.buffer[:end])
                del self.buffer[: end + 1]
                if message.get("id") != self.request:
                    continue
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})
            remaining = max(0, deadline - time.monotonic())
            if not select.select([self.receive], [], [], remaining)[0]:
                raise TimeoutError(
                    f"Chromium did not answer {method} within {timeout}s"
                )
            chunk = os.read(self.receive, 65536)
            if not chunk:
                raise RuntimeError(f"Chromium closed its pipe during {method}")
            self.buffer.extend(chunk)

    def evaluate(self, expression, timeout=45):
        response = self.call(
            "Runtime.evaluate",
            expression=expression,
            awaitPromise=True,
            returnByValue=True,
            timeout=timeout,
        )
        if "exceptionDetails" in response:
            detail = response["exceptionDetails"]
            raise RuntimeError(
                detail.get("exception", {}).get("description", detail["text"])
            )
        return response["result"].get("value")

    def new_page(self, url, size):
        context = self.call("Target.createBrowserContext", browser=True)[
            "browserContextId"
        ]
        target = self.call(
            "Target.createTarget",
            browser=True,
            url="about:blank",
            browserContextId=context,
        )["targetId"]
        self.session = self.call(
            "Target.attachToTarget", browser=True, targetId=target, flatten=True
        )["sessionId"]
        width, height, scale = size
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=scale,
            mobile=False,
        )
        self.call("Page.enable")
        self.call(
            "Page.addScriptToEvaluateOnNewDocument",
            source="""
            window.shotRequests = 0;
            const fetchForShot = window.fetch;
            window.fetch = async (...args) => {
              window.shotRequests++;
              try { return await fetchForShot(...args); }
              finally { window.shotRequests--; }
            };
        """,
        )
        result = self.call("Page.navigate", url=url)
        if result.get("errorText"):
            raise RuntimeError(result["errorText"])
        return context
