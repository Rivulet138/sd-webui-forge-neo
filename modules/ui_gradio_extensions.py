import os
import urllib.parse

import gradio as gr

from modules import localization, scripts, shared, util
from modules.initialize_util import GradioLayoutIndexMiddleware
from modules.paths import data_path, script_path

GRADIO_PAGE_TEMPLATES = {"frontend/index.html", "frontend/share.html"}


def webpath(fn):
    path = util.truncate_path(fn).replace("\\", "/")
    return f"./gradio_api/file={urllib.parse.quote(path, safe='/:')}?{os.path.getmtime(fn)}"


def javascript_html():
    # Ensure localization is in `window` before scripts
    head = f'<script type="text/javascript">{localization.localization_js(shared.opts.localization)}</script>\n'

    script_js = os.path.join(script_path, "script.js")
    head += f'<script type="text/javascript" src="{webpath(script_js)}"></script>\n'

    for script in scripts.list_scripts("javascript", ".js"):
        head += f'<script type="text/javascript" src="{webpath(script.path)}"></script>\n'

    for script in scripts.list_scripts("javascript", ".mjs"):
        head += f'<script type="module" src="{webpath(script.path)}"></script>\n'

    if shared.cmd_opts.theme:
        head += f'<script type="text/javascript">set_theme("{shared.cmd_opts.theme}", false);</script>\n'

    return head


def css_html():
    head = ""

    def stylesheet(fn):
        return f'<link rel="stylesheet" property="stylesheet" href="{webpath(fn)}">'

    for cssfile in scripts.list_files_with_name("style.css"):
        head += stylesheet(cssfile)

    user_css = os.path.join(data_path, "user.css")
    if os.path.exists(user_css):
        head += stylesheet(user_css)

    from modules.shared_gradio_themes import resolve_var

    force_dark = shared.cmd_opts.theme == "dark"
    light = resolve_var("body_background_fill")
    dark = resolve_var("body_background_fill_dark")
    page_background = dark if force_dark else light
    color_scheme = " color-scheme: dark;" if force_dark else ""
    head += (
        f"<style>html, body, gradio-app {{ background-color: {page_background} !important;{color_scheme} }} "
        f"@media (prefers-color-scheme: dark) {{ html, body, gradio-app {{ background-color: {dark} !important; }} }}</style>"
    )

    return head


def browser_template_context(name, context):
    if name not in GRADIO_PAGE_TEMPLATES or not context:
        return context

    config = context.get("config") or {}
    if config.get("version") != "6.34.0":
        return context

    result = context.copy()
    if config.get("components"):
        # These are used by the server and Python client, not this browser build.
        # Keep the original config (including /config) and component props intact.
        server_fields = {"api_info", "api_info_as_input", "api_info_as_output", "example_inputs"}
        result["config"] = {
            **config,
            "components": [
                {key: value for key, value in component.items() if key not in server_fields}
                for component in config["components"]
            ],
        }

    info = context.get("gradio_api_info")
    if info and info.get("named_endpoints"):
        # Keep parameter metadata for events and uploads. The API docs fetch the
        # generated snippets separately from /info.
        endpoints = {
            path: {key: value for key, value in endpoint.items() if key != "code_snippets"}
            for path, endpoint in info["named_endpoints"].items()
        }
        result["gradio_api_info"] = {**info, "named_endpoints": endpoints}

    return result


def reload_javascript():
    js = javascript_html()
    css = css_html()

    def template_response(*args, **kwargs):
        is_gradio_page = kwargs.get("name") in GRADIO_PAGE_TEMPLATES
        revision_script = ""
        if "context" in kwargs:
            kwargs["context"] = browser_template_context(kwargs.get("name"), kwargs["context"])
            if is_gradio_page:
                config = (kwargs["context"] or {}).get("config") or {}
                if isinstance(revision := config.get("app_id"), int):
                    # Keep the 64-bit id exact; JSON numbers lose precision in JavaScript.
                    revision_script = f'<script>window.forgeUIRevision = "{revision}";</script>'
        res = shared.GradioTemplateResponseOriginal(*args, **kwargs)
        res.body = GradioLayoutIndexMiddleware.add_versioned_import(res.body)
        res.body = res.body.replace(b"</head>", f'{revision_script}{js}<meta name="referrer" content="no-referrer"/></head>'.encode("utf8"), 1)
        res.body = res.body.replace(b"</body>", f"{css}</body>".encode("utf8"), 1)
        res.headers["content-length"] = str(len(res.body))
        if is_gradio_page:
            res.headers["Cache-Control"] = "no-store"
        return res

    gr.routes.templates.TemplateResponse = template_response


if not hasattr(shared, "GradioTemplateResponseOriginal"):
    shared.GradioTemplateResponseOriginal = gr.routes.templates.TemplateResponse
