import json
import os
from dataclasses import asdict

import gradio as gr

from modules.paths_internal import presets_dir
from modules.script_callbacks import on_ui_settings
from modules.shared import OptionInfo, cmd_opts, config_filename, opts
from modules.shared_items import list_samplers, list_schedulers
from modules.ui import _STEP, refresh_symbol
from modules.ui_common import ToolButton
from modules_forge.presets import Preset, PresetArch, load_presets


def editor_ui(*args, **kwargs):
    SAMPLING = (("txt2img", "t2i"), ("txt2img Hires. Fix", "hr"), ("img2img", "i2i"))

    ALL_SAMPLERS: list[str] = [x.name for x in list_samplers()]
    ALL_SCHEDULERS: list[str] = list_schedulers()
    ARCHITECTURES: list[str] = sorted(PresetArch.choices()) if cmd_opts.sort_preset else PresetArch.choices()
    BUILTIN_ARCHITECTURES: list[str] = sorted(PresetArch.builtin_choices()) if cmd_opts.sort_preset else PresetArch.builtin_choices()

    def registry():
        defaults, presets = load_presets(set(cmd_opts.disable_preset), log=False)
        if not presets:
            raise gr.Error("No presets are available.")
        names = sorted(presets) if cmd_opts.sort_preset else list(presets)
        builtins = {p.name for p in defaults.values()}
        builtin_defaults = {p.name for p in defaults.values() if p.arch in BUILTIN_ARCHITECTURES}
        return presets, names, builtins, builtin_defaults

    ALL_PRESETS, choices, BUILTINS, BUILTIN_DEFAULTS = registry()

    def sampling_values(preset: Preset, field: str):
        group = getattr(preset, field)
        key = "dcfg" if preset.arch == "flux" else "shift"
        return group.sampler, group.scheduler, group.step, group.cfg, getattr(group, key), group.width, group.height

    def shift_control(preset: Preset):
        if preset.arch == "flux":
            return dict(value=preset.distill, label="Show Distilled CFG Slider")
        return dict(value=preset.shift, label="Display Shift Slider")

    def on_preset(name: str):
        preset = ALL_PRESETS[name]
        return [
            gr.update(value=preset.arch),
            gr.update(**shift_control(preset)),
            *(gr.update(value=value) for _, field in SAMPLING for value in sampling_values(preset, field)),
            gr.update(interactive=name not in BUILTINS),
        ]

    def _refresh():
        nonlocal ALL_PRESETS, BUILTINS, BUILTIN_DEFAULTS
        ALL_PRESETS, names, BUILTINS, BUILTIN_DEFAULTS = registry()
        return [gr.update(value=names[0], choices=names), *on_preset(names[0])]

    # Seed choices and editor fields together, without a page-load event.
    initial = ALL_PRESETS[choices[0]]

    with gr.Group(elem_id="_internal_preset_editor"):
        with gr.Row(elem_id="_internal_preset_editor_main_row"):
            choice = gr.Dropdown(label="Preset", scale=3, choices=choices, value=initial.name)
            refresh_button = ToolButton(value=refresh_symbol, elem_id="preset_editor_refresh", scale=1)
            arch = gr.Dropdown(label="Architecture", choices=ARCHITECTURES, value=initial.arch, interactive=False, scale=3)
            show_shift = gr.Checkbox(scale=2, **shift_control(initial))

        with gr.Accordion(label="Actions", open=False):
            gr.Markdown('Rename: change the name of the currently selected Preset to "Preset Name" ; New: add a new Preset with "Preset Name" name and "Architecture" values')
            with gr.Row(variant="compact", elem_id="_internal_preset_editor_actions"):
                name = gr.Textbox(label="Preset Name", lines=1, max_lines=1)
                ren_button = gr.Button("Rename Preset", variant="secondary")
                new_button = gr.Button("New Preset", variant="primary")
                new_arch = gr.Dropdown(label="Architecture", value=BUILTIN_ARCHITECTURES[-1], choices=BUILTIN_ARCHITECTURES)

        params = []

        for group, field in SAMPLING:
            gr.Markdown(f"## {group}")
            _params = []
            sampler, scheduler, steps, cfg, shift, width, height = sampling_values(initial, field)

            with gr.Row():
                _params.append(gr.Dropdown(label="Sampler", choices=ALL_SAMPLERS, value=sampler, allow_custom_value=True))
                _params.append(gr.Dropdown(label="Scheduler", choices=ALL_SCHEDULERS, value=scheduler, allow_custom_value=True))
            with gr.Row():
                _params.append(gr.Slider(label="Steps", value=steps, minimum=0, maximum=150, step=1))
                _params.append(gr.Slider(label="CFG", value=cfg, minimum=0, maximum=24, step=0.5))
                _params.append(gr.Slider(label="Shift", value=shift, minimum=0, maximum=24, step=0.5))
            with gr.Row():
                _params.append(gr.Slider(label="Width", value=width, minimum=0, maximum=4096, step=_STEP))
                _params.append(gr.Slider(label="Height", value=height, minimum=0, maximum=4096, step=_STEP))

            params.append(_params)

        gr.Markdown('Use "Reload UI" to refresh the main Preset dropdown')

        with gr.Row(elem_id="_internal_preset_editor_main_buttons"):
            save_button = gr.Button("Save Preset", variant="primary")
            del_button = gr.Button("Delete Preset", variant="stop", interactive=initial.name not in BUILTINS)

    editor_outputs = [arch, show_shift, *(item for param in params for item in param), del_button]
    refresh_outputs = [choice, *editor_outputs]
    refresh_button.click(fn=_refresh, outputs=refresh_outputs)

    def _save(selected: str, arch: str, show_shift: bool, *values):
        name: str = selected.strip()
        current: Preset = ALL_PRESETS[name]
        key: str = "dcfg" if arch in ["flux"] else "shift"
        flag: str = "distill" if arch in ["flux"] else "shift"

        fields = ("sampler", "scheduler", "step", "cfg", key, "width", "height")
        types = [str, str, int, float, float, int, int] * 3
        values = [t(v) for t, v in zip(types, values)]

        groups = []
        for i, (_, field) in enumerate(SAMPLING):
            group = asdict(getattr(current, field))
            group.update(zip(fields, values[i * 7 : i * 7 + 7]))
            groups.append(group)

        preset = asdict(current)
        preset.update({"name": name, "arch": arch, flag: show_shift, "t2i": groups[0], "hr": groups[1], "i2i": groups[2]})

        if selected in BUILTIN_DEFAULTS:
            path = os.path.join(presets_dir, "overrides.json")
            overrides: dict[str, dict] = {}

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    overrides = json.load(f)

            overrides[arch] = preset
            data = overrides
        else:
            path = os.path.join(presets_dir, "user.json")
            user: list[dict] = []

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    user = json.load(f)
                if isinstance(user, dict):
                    user = [user]

            if (i := next((i for i, p in enumerate(user) if p["name"] == name), None)) is not None:
                user[i] = preset
            else:
                user.append(preset)

            data = user

        with open(path, "w", encoding="utf8") as f:
            json.dump(data, f)

    def _new(name: str, arch: str):
        if not (name := name.strip()):
            raise gr.Error("A name is required...")
        if name in ALL_PRESETS:
            raise gr.Error(f'Name "{name}" already exists...')

        overrides: dict[str, dict] = {}
        path = os.path.join(presets_dir, "overrides.json")

        if os.path.isfile(path):
            with open(path, "r", encoding="utf8") as f:
                overrides = json.load(f)

        preset: dict = overrides.get(arch, None)

        if preset is None:
            with open(os.path.join(presets_dir, "builtin.json"), "r", encoding="utf8") as f:
                builtin: list[dict] = json.load(f)
            for p in builtin:
                if p["arch"] == arch:
                    preset = p
                    break

        preset["name"] = name

        user: list[dict] = []
        path = os.path.join(presets_dir, "user.json")

        if os.path.isfile(path):
            with open(path, "r", encoding="utf8") as f:
                user = json.load(f)
            if isinstance(user, dict):
                user = [user]

        user.append(preset)

        with open(path, "w", encoding="utf8") as f:
            json.dump(user, f)

    def _ren(selected: str, name: str):
        if not (name := name.strip()) or name == selected:
            raise gr.Error("A new name is required...")
        if name in ALL_PRESETS:
            raise gr.Error(f'Name "{name}" already exists...')

        if selected not in BUILTIN_DEFAULTS:
            path = os.path.join(presets_dir, "user.json")
            user: list[dict] = []

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    user = json.load(f)
                if isinstance(user, dict):
                    user = [user]

            if (i := next((i for i, p in enumerate(user) if p["name"] == selected), None)) is not None:
                user[i]["name"] = name
            else:
                preset = asdict(ALL_PRESETS[selected])
                preset["name"] = name
                user.append(preset)

            with open(path, "w", encoding="utf8") as f:
                json.dump(user, f)

        else:
            overrides: dict[str, dict] = {}
            path = os.path.join(presets_dir, "overrides.json")

            if os.path.isfile(path):
                with open(path, "r", encoding="utf8") as f:
                    overrides = json.load(f)

            preset = next((p for p in overrides.values() if p["name"] == selected), None)

            if preset is None:
                with open(os.path.join(presets_dir, "builtin.json"), "r", encoding="utf8") as f:
                    builtin: list[dict] = json.load(f)
                preset = next(p for p in builtin if p["name"] == selected)

            preset["name"] = name
            overrides[preset["arch"]] = preset

            with open(path, "w", encoding="utf8") as f:
                json.dump(overrides, f)

        if opts.forge_preset == selected:
            opts.set("forge_preset", name)

        models: dict = opts.data.get("forge_preset_models", {})
        if selected in models:
            models[name] = models.pop(selected)
            opts.set("forge_preset_models", models)

        opts.save(config_filename)

    def _del(selected: str):
        path = os.path.join(presets_dir, "user.json")

        with open(path, "r", encoding="utf8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]

        data = [p for p in data if p["name"] != selected]

        with open(path, "w", encoding="utf8") as f:
            json.dump(data, f)

        if opts.forge_preset == selected:
            opts.set("forge_preset", next(iter(BUILTINS)))
            opts.save(config_filename)

    new_button.click(
        fn=_new,
        inputs=[name, new_arch],
    ).success(fn=_refresh, outputs=refresh_outputs)

    ren_button.click(
        fn=_ren,
        inputs=[choice, name],
    ).success(fn=_refresh, outputs=refresh_outputs)

    del_button.click(
        fn=_del,
        inputs=[choice],
    ).success(fn=_refresh, outputs=refresh_outputs)

    save_button.click(
        fn=_save,
        inputs=[choice, arch, show_shift, *(item for param in params for item in param)],
    )

    choice.input(
        fn=on_preset,
        inputs=[choice],
        outputs=editor_outputs,
        show_progress=False,
    )

    for comp in (
        choice,
        refresh_button,
        arch,
        show_shift,
        name,
        ren_button,
        new_button,
        new_arch,
        save_button,
        del_button,
        *(item for param in params for item in param),
    ):
        comp.do_not_save_to_config = True

    return gr.State(None)


def create_editor():
    opt = OptionInfo(component=editor_ui, section=("forge_preset_editor", "Preset Editor"), category_id="system")
    opt.do_not_save = True
    opts.add_option("_internal_preset_editor", opt)


on_ui_settings(create_editor)
