import json
import logging
import os
import re
import signal
import sys
from functools import cache
from hashlib import sha256
from pathlib import Path

import starlette
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse, Response

from modules.timer import startup_timer


def gradio_server_name():
    from modules.shared_cmd_options import cmd_opts

    if cmd_opts.server_name:
        return cmd_opts.server_name
    else:
        return "0.0.0.0" if cmd_opts.listen else None


def fix_torch_version():
    import torch

    # truncate version number of nightly/local build of PyTorch
    if ".dev" in torch.__version__ or "+git" in torch.__version__:
        torch.__long_version__ = torch.__version__
        torch.__version__ = re.search(r"[\d.]+[\d]", torch.__version__).group(0)


def fix_asyncio_event_loop_policy():
    """
    The default `asyncio` event loop policy only automatically creates
    event loops in the main threads. Other threads must create event
    loops explicitly or `asyncio.get_event_loop` and `.IOLoop.current`
    will fail. Installing this policy allows event loops to be created
    automatically on any thread, matching the behavior of Tornado prior to 5.0
    """

    import asyncio

    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        # "Any thread" and "selector" should be orthogonal, but there's not a clean
        # interface for composing policies so pick the right base.
        _BasePolicy = asyncio.WindowsSelectorEventLoopPolicy  # type: ignore
    else:
        _BasePolicy = asyncio.DefaultEventLoopPolicy

    class AnyThreadEventLoopPolicy(_BasePolicy):  # type: ignore
        """Event loop policy that allows loop creation on any thread.
        Usage::

            asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())
        """

        def get_event_loop(self) -> asyncio.AbstractEventLoop:
            try:
                return super().get_event_loop()
            except (RuntimeError, AssertionError):
                # This was an AssertionError in python 3.4.2 (which ships with debian jessie)
                # and changed to a RuntimeError in 3.4.3.
                # "There is no current event loop in thread %r"
                loop = self.new_event_loop()
                self.set_event_loop(loop)
                return loop

    asyncio.set_event_loop_policy(AnyThreadEventLoopPolicy())


def restore_config_state_file():
    from modules import config_states, shared

    config_state_file = shared.opts.restore_config_state_file
    if config_state_file == "":
        return

    shared.opts.restore_config_state_file = ""
    shared.opts.save(shared.config_filename)

    if os.path.isfile(config_state_file):
        print(f"*** About to restore extension state from file: {config_state_file}")
        with open(config_state_file, "r", encoding="utf-8") as f:
            config_state = json.load(f)
            config_states.restore_extension_config(config_state)
        startup_timer.record("restore extension config")
    elif config_state_file:
        print(f"!!! Config state backup not found: {config_state_file}")


def validate_tls_options():
    from modules.shared_cmd_options import cmd_opts

    if not (cmd_opts.tls_keyfile and cmd_opts.tls_certfile):
        return

    try:
        if not os.path.exists(cmd_opts.tls_keyfile):
            print("Invalid path to TLS keyfile given")
        if not os.path.exists(cmd_opts.tls_certfile):
            print(f"Invalid path to TLS certfile: '{cmd_opts.tls_certfile}'")
    except TypeError:
        cmd_opts.tls_keyfile = cmd_opts.tls_certfile = None
        print("TLS setup invalid, running webui without TLS")
    else:
        print("Running with TLS")
    startup_timer.record("TLS")


def get_gradio_auth_creds():
    """
    Convert the gradio_auth and gradio_auth_path commandline arguments into
    an iterable of (username, password) tuples.
    """
    from modules.shared_cmd_options import cmd_opts

    def process_credential_line(s):
        s = s.strip()
        if not s:
            return None
        return tuple(s.split(":", 1))

    if cmd_opts.gradio_auth:
        for cred in cmd_opts.gradio_auth.split(","):
            cred = process_credential_line(cred)
            if cred:
                yield cred

    if cmd_opts.gradio_auth_path:
        with open(cmd_opts.gradio_auth_path, "r", encoding="utf8") as file:
            for line in file.readlines():
                for cred in line.strip().split(","):
                    cred = process_credential_line(cred)
                    if cred:
                        yield cred


def dumpstacks():
    import threading
    import traceback

    id2name = {th.ident: th.name for th in threading.enumerate()}
    code = []
    for threadId, stack in sys._current_frames().items():
        code.append(f"\n# Thread: {id2name.get(threadId, '')}({threadId})")
        for filename, lineno, name, line in traceback.extract_stack(stack):
            code.append(f"""File: "{filename}", line {lineno}, in {name}""")
            if line:
                code.append("  " + line.strip())

    print("\n".join(code))


def configure_sigint_handler():
    # make the program just exit at Ctrl + C without waiting for anything

    from modules import shared

    def sigint_handler(sig, frame):
        print(f"Interrupted with signal {sig} in {frame}")

        if shared.opts.dump_stacks_on_signal:
            dumpstacks()

        os._exit(0)

    if not os.environ.get("COVERAGE_RUN"):
        # Don't install the immediate-quit handler when running under coverage,
        # as then the coverage report won't be generated.
        signal.signal(signal.SIGINT, sigint_handler)


def reserve_memory():
    from backend.memory_management import set_reserved_memory
    from modules.shared import opts

    set_reserved_memory(opts.setting_allocated_vram)


def clear_references():
    from backend.args import dynamic_args

    dynamic_args.ref_latents.clear()


def configure_opts_onchange():
    from modules import shared, ui_tempdir

    shared.opts.onchange("temp_dir", ui_tempdir.on_tmpdir_changed)
    shared.opts.onchange("gradio_theme", shared.reload_gradio_theme)
    shared.opts.onchange("setting_allocated_vram", reserve_memory)
    shared.opts.onchange("klein_do_reference", clear_references)
    shared.opts.onchange("anima_do_reference", clear_references)
    shared.opts.onchange("krea2_do_reference", clear_references)
    shared.opts.onchange("moss_do_reference", clear_references)
    startup_timer.record("opts onchange")


class GradioUIRevisionMiddleware:
    """Keep events from a previous Blocks instance out of the current UI."""

    def __init__(self, app, revision: str):
        self.app = app
        self.revision = revision

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"].rstrip("/")
            root = scope.get("root_path", "").rstrip("/")
            if root and path.startswith(root + "/"):
                path = path[len(root):]

            if scope["method"] == "GET" and path == "/config":
                async def send_config(message):
                    if message["type"] == "http.response.start":
                        MutableHeaders(scope=message)["Cache-Control"] = "no-store"
                    await send(message)

                await self.app(scope, receive, send_config)
                return

            if scope["method"] == "POST" and (
                path in {"/gradio_api/queue/join", "/gradio_api/cancel", "/gradio_api/component_server"}
                or path.startswith(("/gradio_api/run/", "/gradio_api/api/"))
            ):
                headers = Headers(scope=scope)
                page_revision = headers.get("x-forge-ui-revision")
                # Browser pages rendered before this guard had no revision header.
                # Leave non-browser Gradio clients and named /call APIs unchanged.
                expect_revision = page_revision is not None or headers.get("sec-fetch-site") == "same-origin"
                if expect_revision and page_revision != self.revision:
                    response = JSONResponse(
                        {"error": "Forge UI has changed. Reload this page and try again."},
                        status_code=409,
                        headers={"X-Forge-UI-Stale": "1", "Cache-Control": "no-store"},
                    )
                    await response(scope, receive, send)
                    return

        await self.app(scope, receive, send)


class GradioLayoutIndexMiddleware:
    """Index component nodes and their attached events in Gradio 6.34."""

    _BUNDLE = "core-D7Z7AU2Y.js"
    _ASSET_PATH = f"/assets/{_BUNDLE}"

    _PATCHES = (
        (
            "postprocess(e){this.root=this.traverse(e,[e=>je(e,this.#r.api_url),e=>Me(e,this.components_to_register),e=>Pe(e,this.initial_tabs),e=>this.find_attached_events(e,this.#n),e=>Ne(e,this.components_to_register,this.#d)])}",
            """postprocess(root) {
    const eventsByComponent = new Map();
    for (const dependency of this.#n) {
        const seen = new Set();
        for (const [id, event] of dependency.targets) {
            // Upstream takes the first matching target of each dependency.
            if (seen.has(id)) continue;
            seen.add(id);
            if (!event) continue;
            let events = eventsByComponent.get(id);
            if (!events) {
                events = [];
                eventsByComponent.set(id, events);
            }
            events.push(event);
        }
    }
    this.root = this.traverse(root, [
        node => je(node, this.#r.api_url),
        node => Me(node, this.components_to_register),
        node => Pe(node, this.initial_tabs),
        node => this.find_attached_events(node, eventsByComponent),
        node => Ne(node, this.components_to_register, this.#d),
    ]);
    layoutNodeIndexes.delete(this.root);
}""",
        ),
        (
            "find_attached_events(e,t){let n=t.filter(t=>t.targets.find(([t])=>t===e.id)).map(t=>{let n=t.targets.find(([t])=>t===e.id);return n?n[1]:null}).filter(Boolean);return e.props.shared_props.attached_events=n,e}",
            """find_attached_events(node, eventsByComponent) {
    node.props.shared_props.attached_events = eventsByComponent.get(node.id) ?? [];
    return node;
}""",
        ),
        (
            "function Z(e,t){if(e.id===t)return e;if(e.children)for(let n of e.children){let e=Z(n,t);if(e)return e}return null}",
            """const layoutNodeIndexes = new WeakMap();
function Z(root, id) {
    let nodes = layoutNodeIndexes.get(root);
    if (!nodes) {
        nodes = new Map();
        function index(node) {
            // Match the first result of the original depth-first lookup.
            if (!nodes.has(node.id)) nodes.set(node.id, node);
            for (const child of node.children ?? []) index(child);
        }
        index(root);
        layoutNodeIndexes.set(root, nodes);
    }
    return nodes.get(id) ?? null;
}""",
        ),
        (
            "a.children=i.children,this.#f(i)",
            "a.children=i.children,layoutNodeIndexes.delete(this.root),this.#f(i)",
        ),
    )

    def __init__(self, app):
        self.app = app

    @classmethod
    @cache
    def _load_patched_bundle(cls) -> tuple[bytes, str] | None:
        import gradio

        path = Path(gradio.__file__).parent / "templates" / "frontend" / "assets" / cls._BUNDLE
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None

        if not all(content.count(old) == 1 for old, _ in cls._PATCHES):
            logging.warning("Gradio layout optimization was not applied: unexpected %s", cls._BUNDLE)
            return None

        for old, new in cls._PATCHES:
            content = content.replace(old, new, 1)

        payload = content.encode("utf-8")
        etag = f'"{sha256(payload).hexdigest()[:32]}"'
        logging.debug("[Forge] Applied Gradio layout index patch to %s", cls._BUNDLE)
        return payload, etag

    @property
    def _patched(self):
        return self._load_patched_bundle()

    @classmethod
    def add_versioned_import(cls, html: bytes) -> bytes:
        entry = b'<script type="module" crossorigin src="./assets/index-'
        if entry not in html or (patched := cls._load_patched_bundle()) is None:
            return html

        # The installed bundle name hasn't changed, so an old browser cache may
        # still contain the much slower, unpatched module. Map every import of it.
        asset = f".{cls._ASSET_PATH}"
        revision = patched[1].strip('"')
        mapping = json.dumps({"imports": {asset: f"{asset}?forge={revision}"}})
        tag = f'<script type="importmap">{mapping}</script>'.encode("ascii")
        return html.replace(entry, tag + entry, 1)

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        root_path = scope.get("root_path", "").rstrip("/")
        if scope["type"] != "http" or scope.get("method") != "GET" or path not in (self._ASSET_PATH, root_path + self._ASSET_PATH) or self._patched is None:
            await self.app(scope, receive, send)
            return

        payload, etag = self._patched
        headers = {"ETag": etag, "Cache-Control": "no-cache", "X-Forge-Gradio-Patch": "layout-index"}
        if Headers(scope=scope).get("if-none-match") == etag:
            response = Response(status_code=304, headers=headers)
        else:
            response = Response(payload, media_type="application/javascript", headers=headers)
        await response(scope, receive, send)


def setup_middleware(app):
    from starlette.middleware.gzip import GZipMiddleware

    app.user_middleware.insert(0, starlette.middleware.Middleware(GZipMiddleware, minimum_size=1000, compresslevel=4))
    configure_cors_middleware(app)
    if app.middleware_stack is not None:
        app.middleware_stack = app.build_middleware_stack()


def configure_cors_middleware(app):
    from starlette.middleware.cors import CORSMiddleware

    from modules.shared_cmd_options import cmd_opts

    cors_options = {
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "allow_credentials": True,
    }
    if cmd_opts.cors_allow_origins:
        cors_options["allow_origins"] = cmd_opts.cors_allow_origins.split(",")
    if cmd_opts.cors_allow_origins_regex:
        cors_options["allow_origin_regex"] = cmd_opts.cors_allow_origins_regex

    app.user_middleware.insert(0, starlette.middleware.Middleware(CORSMiddleware, **cors_options))
