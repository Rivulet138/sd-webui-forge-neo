import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]


def _build_checkpoint_ui(refresh_models):
    source = ROOT / "modules_forge/main_entry.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "make_checkpoint_manager_ui"
    )

    class Component:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.choices = kwargs.get("choices")

        def click(self, **kwargs):
            return object()

        def input(self, *args, **kwargs):
            return object()

    class RootBlock:
        def load(self, **kwargs):
            return object()

    fake_gr = SimpleNamespace(
        Dropdown=Component,
        update=lambda **kwargs: kwargs,
    )
    shared = SimpleNamespace(
        opts=SimpleNamespace(
            sd_model_checkpoint="example.safetensors",
            forge_preset="Krea-2-Turbo",
            sd_checkpoint_dropdown_use_short=True,
            sd_modules_dropdown_use_short=True,
        ),
        cmd_opts=SimpleNamespace(disable_preset=[], sort_preset=False, vae_dirs=[], text_encoder_dirs=[]),
    )
    checkpoint_info = SimpleNamespace(name="example.safetensors", short_title="example.safetensors")
    namespace = {
        "gr": fake_gr,
        "Context": SimpleNamespace(root_block=RootBlock()),
        "shared": shared,
        "sd_models": SimpleNamespace(
            checkpoints_list={},
            get_closet_checkpoint_match=lambda name: checkpoint_info if name == "example.safetensors" else None,
        ),
        "load_presets": lambda *args, **kwargs: ({}, {"Krea-2-Turbo": object()}),
        "refresh_models": refresh_models,
        "checkpoint_change": lambda *args, **kwargs: False,
        "modules_change": lambda *args, **kwargs: False,
        "dtype_change": lambda *args, **kwargs: False,
        "ui_common": SimpleNamespace(ToolButton=lambda **kwargs: Component(**kwargs), refresh_symbol="refresh"),
        "forge_unet_storage_dtype_options": {"Automatic": (None, False)},
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102 - Execute one isolated UI constructor.
    namespace["make_checkpoint_manager_ui"]()
    return namespace["ui_checkpoint"], namespace["ui_vae"]


def test_checkpoint_and_module_dropdowns_have_choices_on_first_render():
    checkpoints = ["example.safetensors"]
    modules = ["qwen3vl.safetensors"]
    refresh_models = Mock(return_value=(checkpoints, modules))

    checkpoint, module = _build_checkpoint_ui(refresh_models)

    assert checkpoints[0] in [choice[0] if isinstance(choice, tuple) else choice for choice in checkpoint.choices]
    assert checkpoint.value == checkpoints[0]
    assert modules[0] in [choice[0] if isinstance(choice, tuple) else choice for choice in module.choices]
    refresh_models.assert_called_once_with()
