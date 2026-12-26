const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../extensions-builtin/mobile/javascript/mobile.js'), 'utf8');

function makeElement(id) {
    const classes = new Set();
    return {
        id,
        children: [],
        parentElement: null,
        firstElementChild: null,
        offsetParent: {},
        offsetLeft: 0,
        classList: {
            toggle(name, enabled) {
                if (enabled) classes.add(name);
                else classes.delete(name);
            },
            contains(name) { return classes.has(name); },
        },
        insertBefore(node, reference) {
            if (node === reference) return node;
            if (node.parentElement) {
                const oldIndex = node.parentElement.children.indexOf(node);
                if (oldIndex >= 0) node.parentElement.children.splice(oldIndex, 1);
                node.parentElement.firstElementChild = node.parentElement.children[0] || null;
            }
            const index = reference ? this.children.indexOf(reference) : -1;
            if (index < 0) this.children.push(node);
            else this.children.splice(index, 0, node);
            node.parentElement = this;
            this.firstElementChild = this.children[0] || null;
            return node;
        },
    };
}

function harness() {
    const elements = new Map();
    const loadCallbacks = [];
    const updateCallbacks = [];
    const resizeCallbacks = [];
    let compact = false;
    const app = {
        getElementById: id => elements.get(id) || null,
        querySelector: selector => selector === '.toprow-compact-tools' && compact ? {} : null,
    };
    const window = { addEventListener(type, callback) {
        if (type === 'resize') resizeCallbacks.push(callback);
    } };
    vm.runInNewContext(source, {
        window,
        gradioApp: () => app,
        onUiLoaded: callback => loadCallbacks.push(callback),
        onAfterUiUpdate: callback => updateCallbacks.push(callback),
    });

    function addTab(name, visible = true) {
        const button = makeElement(`${name}_generate_box`);
        const results = makeElement(`${name}_results`);
        const actions = makeElement(`${name}_actions_column`);
        results.offsetParent = visible ? {} : null;
        actions.insertBefore(button, null);
        elements.set(button.id, button);
        elements.set(results.id, results);
        elements.set(actions.id, actions);
        return { button, results, actions };
    }

    return {
        addTab,
        load() { loadCallbacks.forEach(callback => callback()); },
        update() { updateCallbacks.forEach(callback => callback()); },
        resize() { resizeCallbacks.forEach(callback => callback()); },
        setCompact(value) { compact = value; },
    };
}

test('mobile layout waits for lazy tab nodes and reflows them after Gradio mounts the tab', () => {
    const h = harness();
    const txt2img = h.addTab('txt2img', true);

    assert.doesNotThrow(() => h.load());
    assert.equal(txt2img.button.parentElement, txt2img.results);

    const img2img = h.addTab('img2img', false);
    assert.doesNotThrow(() => h.update());
    assert.equal(img2img.button.parentElement, img2img.results);
    assert.equal(img2img.results.classList.contains('mobile'), true);

    txt2img.results.offsetLeft = 20;
    assert.doesNotThrow(() => h.resize());
    assert.equal(txt2img.button.parentElement, txt2img.actions);
    assert.equal(img2img.button.parentElement, img2img.actions);
    assert.equal(img2img.results.classList.contains('mobile'), false);
});

test('compact prompt layout remains untouched', () => {
    const h = harness();
    const txt2img = h.addTab('txt2img', true);
    h.setCompact(true);
    h.load();
    assert.equal(txt2img.button.parentElement, txt2img.actions);
});
