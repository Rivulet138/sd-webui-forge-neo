import inspect
import warnings
from functools import wraps

import gradio as gr
import gradio.blocks
import gradio.component_meta
import gradio.events
from gradio.context import get_blocks_context

from modules import patches, scripts, ui_tempdir


class GradioDeprecationWarning(DeprecationWarning):
    pass


def add_classes_to_gradio_component(comp: gr.components.Component):
    """
    this adds gradio-* to the component for css styling (ie gradio-button to gr.Button), as well as some others
    """

    comp.elem_classes = [f"gradio-{comp.get_block_name()}", *(getattr(comp, "elem_classes", None) or [])]

    if getattr(comp, "multiselect", False):
        comp.elem_classes.append("multiselect")


def IOComponent_init(self, *args, **kwargs):
    self.webui_tooltip = kwargs.pop("tooltip", None)

    # Gradio constructs temporary components outside Blocks to apply updates
    if in_blocks := get_blocks_context() is not None:
        if scripts.scripts_current is not None:
            scripts.scripts_current.before_component(self, **kwargs)
        scripts.script_callbacks.before_component_callback(self, **kwargs)

    res = original_IOComponent_init(self, *args, **kwargs)

    add_classes_to_gradio_component(self)

    if in_blocks:
        scripts.script_callbacks.after_component_callback(self, **kwargs)
        if scripts.scripts_current is not None:
            scripts.scripts_current.after_component(self, **kwargs)

    return res


def Block_get_config(self, *args, **kwargs):
    config = original_Block_get_config(self, *args, **kwargs)

    webui_tooltip = getattr(self, "webui_tooltip", None)
    if webui_tooltip:
        config["webui_tooltip"] = webui_tooltip

    config.pop("example_inputs", None)

    return config


def BlockContext_init(self, *args, **kwargs):
    if in_blocks := get_blocks_context() is not None:
        if scripts.scripts_current is not None:
            scripts.scripts_current.before_component(self, **kwargs)
        scripts.script_callbacks.before_component_callback(self, **kwargs)

    res = original_BlockContext_init(self, *args, **kwargs)

    add_classes_to_gradio_component(self)

    if in_blocks:
        scripts.script_callbacks.after_component_callback(self, **kwargs)
        if scripts.scripts_current is not None:
            scripts.scripts_current.after_component(self, **kwargs)

    return res


def prune_unknown_layout_blocks(config):
    """
    remove layout nodes that have no matching component

    a block can end up in the layout tree without being registered in the same Blocks, for example
    when an extension builds UI inside a throwaway `with gr.Blocks()` context. the gradio frontend
    looks up every layout id in `components` and throws when one is missing, which leaves the whole
    web UI stuck on the loading screen, so drop those ids instead of letting one bad component break
    the entire interface. the root node is kept because the frontend synthesizes it itself.
    """
    known_ids = {comp_config.get("id") for comp_config in config.get("components", [])}
    dropped_ids = []

    def prune(layout_node):
        children = layout_node.get("children")
        if not children:
            return

        kept = []
        for child in children:
            if child.get("id") in known_ids:
                kept.append(child)
                prune(child)
            else:
                dropped_ids.append(child.get("id"))
        layout_node["children"] = kept

    layout_root = config.get("layout")
    event_target_ids = known_ids | {-1, None}
    if isinstance(layout_root, dict):
        # Blocks roots own load events but are omitted from components.
        event_target_ids.add(layout_root.get("id"))
        prune(layout_root)

    dependencies = config.get("dependencies")
    dropped_events = []
    if isinstance(dependencies, list):
        candidates = []
        for dependency in dependencies:
            targets = dependency.get("targets")
            if isinstance(targets, list):
                dependency["targets"] = [
                    target for target in targets
                    if isinstance(target, (list, tuple)) and target and target[0] in event_target_ids
                ]
                if targets and not dependency["targets"]:
                    dropped_events.append(dependency.get("id", "<unknown>"))
                    continue

            component_ids = [value for field in ("inputs", "outputs") for value in (dependency.get(field) or [])]
            if any(value not in known_ids for value in component_ids):
                dropped_events.append(dependency.get("id", "<unknown>"))
                continue
            candidates.append(dependency)

        dropped_set = set(dropped_events)
        changed = True
        while changed:
            changed = False
            valid_ids = {dependency.get("id") for dependency in candidates if dependency.get("id") not in dropped_set}
            for dependency in candidates:
                event_id = dependency.get("id")
                trigger_after = dependency.get("trigger_after")
                if event_id not in dropped_set and trigger_after not in (None, *valid_ids):
                    dropped_set.add(event_id)
                    dropped_events.append(event_id)
                    changed = True

        valid_ids = {dependency.get("id") for dependency in candidates if dependency.get("id") not in dropped_set}
        for dependency in candidates:
            if dependency.get("id") in dropped_set:
                continue
            cancels = dependency.get("cancels")
            if isinstance(cancels, list):
                dependency["cancels"] = [event_id for event_id in cancels if event_id in valid_ids]
        config["dependencies"] = [dependency for dependency in candidates if dependency.get("id") not in dropped_set]

    if dropped_events:
        warnings.warn(
            f"removed {len(dropped_events)} events with missing components or dependencies: {dropped_events[:10]}"
        )

    if dropped_ids:
        warnings.warn(
            f"removed {len(dropped_ids)} layout entries with no matching component: {dropped_ids[:10]}"
        )

    return config


def Blocks_get_config_file(self, *args, **kwargs):
    config = original_Blocks_get_config_file(self, *args, **kwargs)

    for comp_config in config["components"]:
        if "example_inputs" in comp_config:
            comp_config["example_inputs"] = {"serialized": []}

    return prune_unknown_layout_blocks(config)


original_IOComponent_init = patches.patch(__name__, obj=gr.components.Component, field="__init__", replacement=IOComponent_init)
original_Block_get_config = patches.patch(__name__, obj=gradio.blocks.Block, field="get_config", replacement=Block_get_config)
original_BlockContext_init = patches.patch(__name__, obj=gradio.blocks.BlockContext, field="__init__", replacement=BlockContext_init)
original_Blocks_get_config_file = patches.patch(__name__, obj=gradio.blocks.Blocks, field="get_config_file", replacement=Blocks_get_config_file)


ui_tempdir.install_ui_tempdir_override()


def gradio_component_meta_create_or_modify_pyi(component_class, class_name, events):
    if hasattr(component_class, "webui_do_not_create_gradio_pyi_thank_you"):
        return

    gradio_component_meta_create_or_modify_pyi_original(component_class, class_name, events)


# this prevents creation of .pyi files in webui dir
gradio_component_meta_create_or_modify_pyi_original = patches.patch(__file__, gradio.component_meta, "create_or_modify_pyi", gradio_component_meta_create_or_modify_pyi)

# this function is broken and does not seem to do anything useful
gradio.component_meta.updateable = lambda x: x


class EventWrapper:
    def __init__(self, replaced_event):
        self.replaced_event = replaced_event
        self.has_trigger = getattr(replaced_event, "has_trigger", None)
        self.event_name = getattr(replaced_event, "event_name", None)
        self.callback = getattr(replaced_event, "callback", None)
        self.real_self = getattr(replaced_event, "__self__", None)

    def __call__(self, *args, **kwargs):
        if "_js" in kwargs:
            kwargs["js"] = kwargs.pop("_js")
        return self.replaced_event(*args, **kwargs)

    def __getattr__(self, name):
        # Delegate newer event metadata to the wrapped Gradio event.
        return getattr(self.replaced_event, name)

    @property
    def __self__(self):
        return self.real_self


def repair(grclass):
    if not getattr(grclass, "EVENTS", None):
        return

    @wraps(grclass.__init__)
    def __repaired_init__(self, *args, tooltip=None, source=None, original=grclass.__init__, **kwargs):
        if source:
            kwargs["sources"] = [source]

        allowed_kwargs = inspect.signature(original).parameters
        fixed_kwargs = {}
        for k, v in kwargs.items():
            if k in allowed_kwargs:
                fixed_kwargs[k] = v
            else:
                warnings.warn(f"unexpected argument for {grclass.__name__}: {k}", GradioDeprecationWarning, stacklevel=2)

        original(self, *args, **fixed_kwargs)

        self.webui_tooltip = tooltip

        for event in self.EVENTS:
            replaced_event = getattr(self, str(event))
            fun = EventWrapper(replaced_event)
            setattr(self, str(event), fun)

    grclass.__init__ = __repaired_init__
    grclass.update = gr.update


for component in set(gr.components.__all__ + gr.layouts.__all__):
    repair(getattr(gr, component, None))


class Dependency(gradio.events.Dependency):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        original_then = self.then

        @wraps(original_then)
        def then(*xargs, _js=None, **xkwargs):
            if _js:
                xkwargs["js"] = _js
            return original_then(*xargs, **xkwargs)

        self.then = then


gradio.events.Dependency = Dependency
gr.Box = gr.Group
