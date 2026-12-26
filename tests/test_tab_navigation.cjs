const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function harness() {
    const clicks = [], listeners = new Map(), observers = [];
    const nodes = new Map();
    function tabContainer(id, ids) {
        const buttons = ids.map((buttonId, index) => ({
            id: buttonId, selected: index === 0,
            getAttribute(name) { return name === 'aria-selected' ? String(this.selected) : null; },
            classList: {contains: name => name === 'selected' && buttons[index].selected},
            click() { clicks.push(this.id); buttons.forEach(button => button.selected = button === this); }
        }));
        buttons.forEach(button => nodes.set(button.id, button));
        const clones = ids.map(name => ({classList:{contains:()=>false},click(){clicks.push('measurement:' + name);}}));
        const tablist = {
            querySelectorAll: () => buttons,
            querySelector: () => buttons.find(button => button.selected) ?? null,
        };
        const measurement = {querySelectorAll: () => clones};
        const container = {
            querySelector(selector) {return selector.includes('tablist') ? tablist : measurement;},
            querySelectorAll: () => [...clones, ...buttons],
        };
        nodes.set(id, container);
        return {buttons, container};
    }
    const main = tabContainer('tabs', ['tab_txt2img-button', 'tab_img2img-button', 'tab_extras-button']);
    const mode = tabContainer('mode_img2img', ['mode_plain', 'mode_sketch', 'mode_inpaint', 'mode_inpaint_sketch', 'mode_upload']);
    const document = {
        getElementsByTagName: () => [],
        getElementById: id => nodes.get(id) ?? null,
        querySelector(selector) {return selector === '#tabs' ? main.container : null;},
        addEventListener: (name, callback) => listeners.set(name, callback),
    };
    class MutationObserver {
        constructor(callback) {this.callback = callback; observers.push(this);}
        observe(target, options) {this.target = target; this.options = options;}
    }
    const context = vm.createContext({document,window:{addEventListener(){}},MutationObserver,setTimeout:()=>1,clearTimeout(){},console});
    for (const name of ['script.js', 'javascript/ui.js']) {
        vm.runInContext(fs.readFileSync(path.join(__dirname, '..', name), 'utf8'), context, {filename:name});
    }
    return {context, clicks, main, mode, listeners, observers};
}

for (const [fn, target] of [['switch_to_txt2img','tab_txt2img-button'],['switch_to_extras','tab_extras-button']]) {
    test(fn + ' clicks the bound tab and preserves callback arguments', () => {
        const h = harness();
        assert.deepEqual(Array.from(h.context[fn]('image', 42)), ['image', 42]);
        assert.deepEqual(h.clicks, [target]);
    });
}
for (const [fn,index] of [['switch_to_img2img',0],['switch_to_sketch',1],['switch_to_inpaint',2],['switch_to_inpaint_sketch',3]]) {
    test(fn + ' selects the actual mode without clicking measurement buttons', () => {
        const h = harness();
        assert.deepEqual(Array.from(h.context[fn]('payload')), ['payload']);
        assert.deepEqual(h.clicks, ['tab_img2img-button', h.mode.buttons[index].id]);
        assert.equal(h.context.get_tab_index('mode_img2img'), index);
    });
}
test('the selected tab and mode index use accessible tabs, ignoring clones', () => {
    const h = harness();
    h.main.buttons[1].click();h.mode.buttons[4].click();
    assert.equal(h.context.get_uiCurrentTab(), h.main.buttons[1]);
    assert.equal(h.context.get_tab_index('mode_img2img'), 4);
    assert.deepEqual(Array.from(h.context.create_tab_index_args('mode_img2img', [0,'keep'])), [4,'keep']);
});
test('retained panel tab changes notify plugins once on aria-selected mutations', () => {
    const h = harness();let notified=0;
    h.context.onUiTabChange(() => notified++);
    h.listeners.get('DOMContentLoaded')();
    const observer=h.observers[0];
    assert.equal(observer.options.attributes, true);
    assert.ok(Array.from(observer.options.attributeFilter).includes('aria-selected'));
    observer.callback([]);
    const initial=notified;
    h.main.buttons[1].click();
    observer.callback([{type:'attributes',attributeName:'aria-selected'}]);
    observer.callback([{type:'attributes',attributeName:'aria-selected'}]);
    assert.equal(notified-initial, 1);
});

// Gradio mounts its tab container after the first observed DOM mutations.
test('tab lookup tolerates the initial mount before tabs exist', () => {
    const h = harness();
    h.context.document.getElementById = () => null;
    assert.equal(h.context.get_uiCurrentTab(), null);
    h.listeners.get('DOMContentLoaded')();
    assert.doesNotThrow(() => h.observers[0].callback([]));
});
