"""Offline production editor contracts. No server, browser, GPU or user files.

AST loading omits startup imports/registration only. Real Gradio Blocks retain
production callbacks, real preset dataclasses/loader read temporary JSON files.
Node executes production JS with explicit DOM/event boundary adapters. These
checks are callback/component contracts, not browser or generation E2E tests.
"""

import ast
import asyncio
import copy
import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = ROOT / "extensions-builtin"
EDITOR = "extensions-builtin/forge_presets_editor/scripts/editor.py"
EXTRA = "extensions-builtin/extra-options-section/scripts/extra_options_section.py"


def definitions(path, names, **dependencies):
    source = ROOT / path
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    namespace = {"__name__": __name__, **dependencies}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)  # noqa: S102 - trusted repository AST
    return SimpleNamespace(**namespace)


@pytest.fixture
def gr():
    return pytest.importorskip("gradio")


@pytest.fixture
def editor(tmp_path, gr):
    presets = definitions(
        "modules_forge/presets.py", ["PresetArch", "Sampling", "Preset", "load_presets"],
        dataclass=dataclass, Optional=Optional, Enum=Enum, os=os, json=json,
        presets_dir=str(tmp_path), _registered_presets={}, logger=logging.getLogger(__name__),
    )
    sampling = dict(sampler="Euler", scheduler="Simple", step=20, cfg=7.0, width=512, height=512,
                    batch_size=3, dcfg=2.5, shift=4.0)
    builtin = dict(name="SD", arch="sd", t2i=sampling.copy(), hr=sampling.copy(), i2i=sampling.copy(),
                   distill=True, shift=True, fps=24)
    flux = {**copy.deepcopy(builtin), "name": "Flux", "arch": "flux"}
    user = {**copy.deepcopy(builtin), "name": "Custom"}
    (tmp_path / "builtin.json").write_text(json.dumps([builtin, flux]), encoding="utf-8")
    (tmp_path / "user.json").write_text(json.dumps([user]), encoding="utf-8")
    opts = SimpleNamespace(forge_preset="Custom", data={"forge_preset_models": {"Custom": "model.safetensors"}})
    opts.set = lambda key, value: (setattr(opts, key, value), opts.data.__setitem__(key, value))
    opts.save = lambda filename: Path(filename).write_text(json.dumps(opts.data), encoding="utf-8")
    from gradio.context import Context
    api = definitions(
        EDITOR, ["editor_ui"], json=json, os=os, asdict=asdict, gr=gr, Context=Context,
        presets_dir=str(tmp_path), Preset=presets.Preset, PresetArch=presets.PresetArch,
        load_presets=presets.load_presets, cmd_opts=SimpleNamespace(sort_preset=False, disable_preset=[]),
        opts=opts, config_filename=str(tmp_path / "config.json"),
        list_samplers=lambda: [SimpleNamespace(name="Euler")], list_schedulers=lambda: ["Simple"],
        _STEP=8, refresh_symbol="refresh", ToolButton=gr.Button,
    )
    with gr.Blocks(analytics_enabled=False) as demo:
        api.editor_ui()
    callbacks = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn is not None}
    callbacks["_refresh"]()
    yield SimpleNamespace(callbacks=callbacks, path=tmp_path, opts=opts, builtin=builtin,
                          demo=demo, presets=presets)
    demo.close()


def test_preset_save_preserves_hidden_fields(editor):
    for name, arch, key in [("Custom", "sd", "shift"), ("Flux", "flux", "dcfg")]:
        updates = editor.callbacks["on_preset"](name)
        values = [update["value"] for update in updates[2:]]
        values[2] = 31
        editor.callbacks["_save"](name, arch, False, *values)
        _, loaded = editor.presets.load_presets(set(), log=False)
        saved = asdict(loaded[name])
        assert saved["t2i"]["step"] == 31
        assert saved["hr"]["batch_size"] == 3
        other = "dcfg" if key == "shift" else "shift"
        assert saved["t2i"][other] == editor.builtin["t2i"][other]
        assert saved["shift" if arch == "flux" else "distill"] is True
        assert saved["distill" if arch == "flux" else "shift"] is False
        assert saved["fps"] == 24


@pytest.mark.parametrize("operation", ["new", "save", "rename", "delete"])
def test_preset_legacy_single_object_user_file(editor, operation):
    path = editor.path / "user.json"
    path.write_text(json.dumps({**editor.builtin, "name": "Custom"}), encoding="utf-8")
    editor.callbacks["_refresh"]()
    if operation == "new":
        editor.callbacks["_new"]("Another", "sd")
    elif operation == "save":
        values = [update["value"] for update in editor.callbacks["on_preset"]("Custom")[2:]]
        editor.callbacks["_save"]("Custom", "sd", False, *values)
    elif operation == "rename":
        editor.callbacks["_ren"]("Custom", "Renamed")
    else:
        editor.callbacks["_del"]("Custom")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(saved, list)
    assert [p["name"] for p in saved] == {
        "new": ["Custom", "Another"], "save": ["Custom"], "rename": ["Renamed"], "delete": [],
    }[operation]


def test_preset_crud_and_option_migration(editor, gr):
    editor.callbacks["_new"]("  Another  ", "sd")
    editor.callbacks["_refresh"]()
    assert editor.callbacks["on_preset"]("Another")[0]["value"] == "sd"
    with pytest.raises(gr.Error, match="already exists"):
        editor.callbacks["_new"]("Another", "sd")
    with pytest.raises(gr.Error, match="required"):
        editor.callbacks["_new"]("  ", "sd")
    editor.callbacks["_ren"]("Custom", "Renamed")
    assert editor.opts.forge_preset == "Renamed"
    assert editor.opts.data["forge_preset_models"] == {"Renamed": "model.safetensors"}
    editor.callbacks["_refresh"]()
    editor.callbacks["_del"]("Renamed")
    _, loaded = editor.presets.load_presets(set(), log=False)
    assert "Renamed" not in loaded and "Another" in loaded
    assert editor.opts.forge_preset in {"SD", "Flux"}
    assert json.loads((editor.path / "builtin.json").read_text(encoding="utf-8"))[0] == editor.builtin


def test_preset_builtin_rename_creates_override(editor):
    editor.callbacks["_ren"]("SD", "Renamed SD")
    _, loaded = editor.presets.load_presets(set(), log=False)
    assert "SD" not in loaded and loaded["Renamed SD"].arch == "sd"
    assert "SD" in (editor.path / "builtin.json").read_text(encoding="utf-8")


def make_extra(gr, names, *, img2img=False, accordion=False):
    settings = {"alpha": 0.5, "beta": 2}
    opts = SimpleNamespace(extra_options_txt2img=names if not img2img else [],
                           extra_options_img2img=names if img2img else [],
                           extra_options_accordion=accordion, extra_options_cols=2)
    reports = []

    def component(key):
        return gr.Number(value=settings[key], label=key)

    from gradio.context import Context
    cls = definitions(
        EXTRA, ["ExtraOptionsSection"], math=math, gr=gr, FormColumn=gr.Column, Context=Context,
        shared=SimpleNamespace(opts=opts), scripts=SimpleNamespace(Script=object, AlwaysVisible=True),
        errors=SimpleNamespace(report=reports.append),
        infotext_utils=SimpleNamespace(INFOTEXT_TO_SETTING=[("Alpha", "alpha")]),
        ui_settings=SimpleNamespace(create_setting_component=component,
                                    get_value_for_setting=lambda key: gr.update(value=settings[key])),
    ).ExtraOptionsSection
    script = cls()
    with gr.Blocks(analytics_enabled=False) as demo:
        result = script.ui(img2img)
    return script, demo, result, reports


@pytest.mark.parametrize("img2img,accordion", [(False, False), (True, True)])
def test_extra_options_filter_without_mutation_and_load(gr, img2img, accordion):
    names = ["sd_model_checkpoint", "alpha", "sd_vae", "beta", "forge_additional_modules", "CLIP_stop_at_last_layers"]
    original = names.copy()
    script, demo, result, reports = make_extra(gr, names, img2img=img2img, accordion=accordion)
    try:
        assert names == original
        assert script.setting_names == ["alpha", "beta"]
        assert result == script.comps and len(result) == 2
        assert script.infotext_fields == [(result[0], "Alpha")]
        assert reports == []
        loads = [fn for fn in demo.fns.values() if fn.fn and fn.fn.__name__ == "get_settings_values"]
        assert len(loads) == 1
        assert [update["value"] for update in loads[0].fn()] == [0.5, 2]
        config = demo.get_config_file()
        targets = {config["layout"]["id"], *(comp["id"] for comp in config["components"])}
        assert all(target in targets for dep in config["dependencies"] for target, event in dep["targets"] if event == "load")
        p = SimpleNamespace(override_settings={"alpha": 9})
        script.before_process(p, 0.7, 3)
        assert p.override_settings == {"alpha": 9, "beta": 3}
    finally:
        demo.close()


@pytest.mark.parametrize("names,expected", [([], []), (["sd_vae"], []), (["missing", "alpha"], ["alpha"])])
def test_extra_options_empty_unknown_and_single_output(gr, names, expected):
    script, demo, result, reports = make_extra(gr, names.copy())
    try:
        assert script.setting_names == expected
        assert bool(reports) == ("missing" in names)
        if expected:
            load = next(fn.fn for fn in demo.fns.values() if fn.fn and fn.fn.__name__ == "get_settings_values")
            assert load()["value"] == 0.5
            assert len(result) == 1
        else:
            assert result is None
    finally:
        demo.close()


def run_js(source):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute production JavaScript")
    completed = subprocess.run([node, "-"], input=source, text=True, encoding="utf-8", capture_output=True, cwd=ROOT, timeout=25)
    assert completed.returncode == 0, completed.stdout + completed.stderr


JS_START = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const base = 'extensions-builtin/sd_forge_json_builder/javascript/';
for (const name of ['compile.js', 'decompile.js']) vm.runInThisContext(fs.readFileSync(base + name, 'utf8'), {filename: name});
function draft() {
    return {width: 512, height: 256, bbox_coord_space: 'abs', bbox_format: 'xyxy',
        summary: {caption: 'a cat (wide)', meta: ['studio'], canvas: 'single'},
        items: [{label: 'text', caption: 'a sign', text: 'Hello "世界"', bbox: [0, 0, 128, 64]}]};
}
"""


def test_json_compile_decompile_roundtrip_and_coordinates():
    run_js(JS_START + r"""
const input = draft();
const compiled = compilePrompt(JSON.stringify(input));
const output = decompilePrompt(compiled, 512, 256);
assert.deepEqual(output.items[0].bbox, [0, 0, 128, 64]);
assert.equal(output.items[0].text, input.items[0].text);
const parseCompiled = value => JSON.parse(value.replaceAll('\\(', '(').replaceAll('\\)', ')'));
assert.deepEqual(parseCompiled(compilePrompt({...output, bbox_coord_space:'abs', bbox_format:'xyxy'})), parseCompiled(compiled));
const box = JSON.parse(compiled.replaceAll('\\(', '(').replaceAll('\\)', ')')).items[0].bbox;
assert.deepEqual(box, [-128, -256, -64, -128]);
assert.equal(compilePrompt({caption:'a (cat)'}), 'a \\(cat\\)');
""")


@pytest.mark.parametrize("mutation,error", [
    ("value.width = 513", "multiple of 16"),
    ("value.items[0].bbox = [-1,0,10,10]", "exceeds"),
    ("value.items[0].bbox = [5,0,5,10]", "positive width"),
    ("delete value.items[0].text", "literal text"),
    ("value.summary.unknown = true", "unknown fields"),
    ("value.items = []", "nonempty flat array"),
])
def test_json_compile_rejects_invalid_layout(mutation, error):
    run_js(JS_START + f"const value = draft(); {mutation}; assert.throws(() => compilePrompt(value), /{error}/);")


def test_json_duplicate_keys_rejected():
    run_js(JS_START + r"""
assert.throws(() => compilePrompt('{"caption":"one","caption":"two"}'), /Duplicate JSON key/);
assert.throws(() => compilePrompt('{"caption":"one","capti\\u006fn":"two"}'), /Duplicate JSON key/);
""")


def main_callback(name):
    source = (BUILTINS / "sd_forge_json_builder/javascript/main.js").read_text(encoding="utf-8")
    match = re.search(rf"^        (?:async )?function {name}\([^\n]*\).*?^        }}", source, re.M | re.S)
    assert match, name
    return match.group()


def test_json_send_load_with_extra_prompt_roundtrip():
    # Actual submit/load callbacks run unchanged, with DOM and rendering boundaries supplied.
    run_js(JS_START + r"""
const state = {width:512, height:256, summary:{...draft().summary, meta:'studio', extra:'<lora:example:1>'}, items:draft().items};
const promptEl = {value:'', scrollIntoView() {}};
const widthEl = {value:'512'}, heightEl = {value:'256'};
const document = {getElementById(id) {return {querySelector() {return id.endsWith('_prompt') ? promptEl : id.endsWith('_width') ? widthEl : heightEl;}};}};
const currentTab = 'txt2img';
const activePromptLink = null;
function stopPromptLink() {}
function updateInput() {}
function validate() {return true;}
let loaded;
function loadDraft(draft) {loaded = draft;}
let invalid = false;
const loadPromptBtn = {classList:{remove() {invalid=false;}, add() {invalid=true;}}};
function alert(e) {throw e;}
""" + main_callback("buildJson") + main_callback("submit") + main_callback("loadPrompt") + r"""
(async () => {
    await submit();
    assert.ok(promptEl.value.endsWith('\n<lora:example:1>'));
    loadPrompt();
    assert.equal(invalid, false);
    assert.equal(loaded.summary.extra, '<lora:example:1>');
    assert.deepEqual(loaded.items[0].bbox, [0,0,128,64]);
})().catch(e => {console.error(e); process.exitCode=1;});
""")


def test_json_styles_api_real_registered_callback():
    from fastapi import FastAPI
    styles = {"style": SimpleNamespace(prompt="studio, {prompt}"), "negative-only": SimpleNamespace(prompt="")}
    api = definitions("extensions-builtin/sd_forge_json_builder/scripts/builder.py", ["json_builder_api"],
                      shared=SimpleNamespace(prompt_styles=SimpleNamespace(styles=styles)))
    app = FastAPI()
    api.json_builder_api(None, app)
    route = next(route for route in app.routes if route.path == "/internal/json_builder_prompt_styles")
    assert asyncio.run(route.endpoint()) == [{"name": name, "prompt": style.prompt} for name, style in styles.items()]


BRACKET_START = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const fields = new Map(), counters = new Map(), edits = new Map(), updates = [];
let bindings = 0;
for (const [prompt, counter] of [
    ['txt2img_prompt','txt2img_token_counter'], ['txt2img_neg_prompt','txt2img_negative_token_counter'],
    ['img2img_prompt','img2img_token_counter'], ['img2img_neg_prompt','img2img_negative_token_counter']]) {
    fields.set(prompt, {value:''});
    const classes = new Set();
    counters.set(counter, {title:'', classList:{toggle(key, enabled) {if (enabled) classes.add(key); else classes.delete(key);}, contains(key) {return classes.has(key);}}});
}
const app = {querySelector(selector) {return fields.get(selector.match(/^#([^ ]+)/)[1]);}, getElementById(id) {return counters.get(id);}};
let loaded;
const context = {gradioApp:() => app, onUiLoaded:fn => {loaded=fn;}, onAfterUiUpdate:fn => updates.push(fn), onEdit:(id, el, delay, fn) => {assert.equal(delay,1000); bindings++; edits.set(id,fn);}};
vm.runInNewContext(fs.readFileSync('extensions-builtin/prompt-bracket-checker/javascript/prompt-bracket-checker.js','utf8'), context);
"""


@pytest.mark.parametrize("text,error", [
    ("(cat [dog] {bird})", False), ("(cat", True), (")cat(", True),
    (r"\(cat\)", False), (r"\\(cat", True), (r"\\\(cat", False), ("plain\\", False),
])
def test_bracket_edit_callbacks_and_escape_parity(text, error):
    run_js(BRACKET_START + f"""
loaded();
assert.equal(edits.size,4);
for (const [id, field] of fields) {{
    field.value = {json.dumps(text)};
    edits.get(id+'_BracketChecking')();
}}
for (const counter of counters.values()) assert.equal(counter.classList.contains('error'), {json.dumps(error)});
for (const [id, field] of fields) {{field.value='balanced'; edits.get(id+'_BracketChecking')();}}
for (const counter of counters.values()) {{assert.equal(counter.title,''); assert.equal(counter.classList.contains('error'),false);}}
""")


def test_bracket_initial_text_and_missing_elements():
    run_js(BRACKET_START + r"""
fields.get('txt2img_prompt').value = '(unclosed';
fields.delete('img2img_neg_prompt');
loaded();
assert.equal(edits.size,3);
assert.equal(counters.get('txt2img_token_counter').classList.contains('error'),true);
assert.match(counters.get('txt2img_token_counter').title,/1 more opening/);
""")


def test_extra_options_load_targets_rendered_root(gr):
    script, demo, _, _ = make_extra(gr, ["alpha", "beta"])
    try:
        config = demo.get_config_file()
        valid = {config["layout"]["id"], *(comp["id"] for comp in config["components"])}
        loads = [dep for dep in config["dependencies"] if any(event == "load" for _, event in dep["targets"])]
        assert loads
        assert all(target in valid for dep in loads for target, _ in dep["targets"])
        assert script.setting_names == ["alpha", "beta"]
    finally:
        demo.close()


def test_token_counter_components_render_for_bracket_checker(gr):
    # Execute the exact production HTML constructor assignments without importing
    # the top-row startup dependencies. Gradio supplies real config serialization.
    source = ROOT / "modules/ui_toprow.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Toprow")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "create_tools_row")
    wanted = {"token_counter", "negative_token_counter"}
    nodes = [node for node in ast.walk(method) if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Attribute) and target.attr in wanted for target in node.targets)]
    assert len(nodes) == 2
    for tab in ("txt2img", "img2img"):
        row = SimpleNamespace(id_part=tab)
        with gr.Blocks(analytics_enabled=False) as demo:
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), {"self": row, "gr": gr})  # noqa: S102 - trusted repository AST
        try:
            counters = [comp for comp in demo.get_config_file()["components"] if comp["props"].get("elem_id", "").endswith("token_counter")]
            assert len(counters) == 2
            assert all(comp["props"]["visible"] is True for comp in counters)
        finally:
            demo.close()


def test_bracket_setup_with_gradio6_descendant_textarea():
    run_js(BRACKET_START + r"""
// Gradio 6 does not promise the old direct-child label layout.
app.querySelector = selector => /^#[^ ]+ textarea$/.test(selector) ? fields.get(selector.split(' ')[0].slice(1)) : null;
fields.get('txt2img_prompt').value = '(unclosed';
loaded();
assert.equal(edits.size,4);
assert.equal(counters.get('txt2img_token_counter').classList.contains('error'),true);
""")


def test_json_mount_after_lazy_tab_render_and_empty_container():
    # Execute production mount/observer registration with explicit DOM boundaries.
    source = (BUILTINS / "sd_forge_json_builder/javascript/main.js").read_text(encoding="utf-8")
    prefix = source[:source.index("    onUiLoaded(() => {\n        const PASTEL_COLORS")]
    run_js(r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const panels = new Map();
const afterUpdate = [], tabChange = [], loaded = [], observers = [];
const tabs = {id:'tabs'};
const context = {
    document:{getElementById:id => id === 'tabs' ? tabs : panels.get(id)},
    get_uiCurrentTab:() => ({getAttribute:() => null}),
    onAfterUiUpdate:fn => afterUpdate.push(fn), onUiTabChange:fn => tabChange.push(fn),
    onUiLoaded:fn => loaded.push(fn),
    MutationObserver:class {
        constructor(callback) {this.callback=callback; observers.push(this);}
        observe(target, options) {this.target=target; this.options=options;}
    },
};
""" + "vm.runInNewContext(" + json.dumps(prefix + "\nglobalThis.mount=mountBuilder; globalThis.setInstance=value=>{instance=value;};})();") + r""", context);
assert.equal(afterUpdate.length,1);
const instance = {parentElement:null};
context.setInstance(instance);
for (const callback of loaded) callback();
context.mount();
function panel(id) {
    return {id, visible:true, children:[], childNodes:[],
        getClientRects() {return this.visible ? [{width:800,height:600}] : [];},
        appendChild(child) {
            if (child.parentElement) child.parentElement.children.splice(child.parentElement.children.indexOf(child),1);
            this.children.push(child); child.parentElement=this;
        }};
}
function attributeChanged(target, name) {
    for (const observer of observers) {
        const options = observer.options;
        if (options.attributes && (observer.target === target || observer.target === tabs && options.subtree)
            && (!options.attributeFilter || options.attributeFilter.includes(name))) {
            observer.callback([{type:'attributes', target, attributeName:name}]);
        }
    }
}
const txt = panel('txt2img_json_builder');
panels.set(txt.id, txt);
afterUpdate[0]();
assert.equal(instance.parentElement,txt);
afterUpdate[0]();
assert.equal(txt.children.length,1);
const img = panel('img2img_json_builder');
img.visible=false;
panels.set(img.id,img);
// Core callbacks run before the display change. The existing script.js observer
// listens to childList only, so an attribute-only change supplies no later hook.
for (const callback of tabChange) callback();
for (const callback of afterUpdate) callback();
assert.equal(instance.parentElement,txt);
txt.visible=false;
img.visible=true;
attributeChanged(txt,'style');
attributeChanged(img,'style');
assert.equal(instance.parentElement,img);
assert.equal(img.children.length,1);
attributeChanged(img,'style');
assert.equal(img.children.length,1);
// Visibility can change on a parent top-level tab while both JSON panels exist.
img.visible=false;
txt.visible=true;
attributeChanged({id:'tab_txt2img'},'style');
assert.equal(instance.parentElement,txt);
assert.equal(txt.children.length,1);
""")


def test_json_load_draft_retains_extra_in_state_and_field():
    run_js(JS_START + r"""
const state = {summary:{}, items:[]};
let committedWidth, committedHeight, spawnCount, idCounter=0;
const widthInput={}, heightInput={}, sumCaption={}, sumMeta={}, sumExtra={};
const canvasRadioInputs = [{value:'single'}, {value:'collage'}];
let renders=0;
const root = {querySelectorAll:() => []};
function autoGrow() {}
function fitStage() {}
function renderAll() {renders++;}
""" + main_callback("loadDraft") + r"""
const loaded = decompilePrompt(compilePrompt(draft()) + '\n<lora:example:1>', 512, 256);
loadDraft(loaded);
assert.equal(state.summary.extra,'<lora:example:1>');
assert.equal(sumExtra.value,'<lora:example:1>');
assert.equal(widthInput.value,512);
assert.equal(heightInput.value,256);
assert.equal(renders,1);
assert.equal(canvasRadioInputs[0].checked,true);
assert.equal(canvasRadioInputs[1].checked,false);
assert.deepEqual(state.items[0].bbox,[0,0,128,64]);
""")


def test_json_extra_boundary_ignores_braces_and_escaped_quotes_in_strings():
    run_js(JS_START + r"""
const value = draft();
value.summary.caption = 'a "quoted" {scene} with a \\ path';
value.items[0].text = 'a } and { in a "sign"';
const output = decompilePrompt(compilePrompt(value) + '\nextra {literal} text',512,256);
assert.equal(output.summary.extra,'extra {literal} text');
assert.equal(output.summary.caption,value.summary.caption);
assert.equal(output.items[0].text,value.items[0].text);
assert.throws(() => decompilePrompt('{"summary":',512,256));
assert.throws(() => decompilePrompt('null',512,256),/JSON object/);
assert.throws(() => decompilePrompt('[]',512,256),/JSON object/);
""")


def test_bracket_binds_lazily_rendered_and_replaced_textareas_once():
    run_js(BRACKET_START + r"""
const imageField = fields.get('img2img_prompt');
fields.delete('img2img_prompt');
loaded();
assert.equal(edits.size,3);
assert.equal(updates.length,1);
fields.set('img2img_prompt',imageField);
imageField.value='[unclosed';
updates[0]();
assert.equal(edits.size,4);
assert.equal(bindings,4);
assert.equal(counters.get('img2img_token_counter').classList.contains('error'),true);
updates[0]();
assert.equal(bindings,4);
fields.set('img2img_prompt',{value:'balanced'});
updates[0]();
assert.equal(bindings,5);
assert.equal(counters.get('img2img_token_counter').classList.contains('error'),false);
""")


@pytest.mark.parametrize("separator", ["\n", ",\n", ", "])
def test_json_extra_accepts_prompt_separator(separator):
    run_js(JS_START + "const output = decompilePrompt(compilePrompt(draft()) + " + json.dumps(separator + "closure-extra-text") + ",512,256); assert.equal(output.summary.extra, 'closure-extra-text');")
