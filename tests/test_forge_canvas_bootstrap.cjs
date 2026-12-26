const assert = require('node:assert/strict');
const {test} = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../modules_forge/forge_canvas/canvas.js'), 'utf8');
const start = source.indexOf('const pendingForgeCanvasContainers = new Set();');
assert.notEqual(start, -1, 'Canvas bootstrap must remain in the production file');
const bootstrap = source.slice(start);

function makeHarness() {
    const frames = [];
    const instances = [];
    const observerCallbacks = [];
    let fullDocumentScans = 0;
    const nodes = new Map();
    function node({uuid, config = {}, bridgeReady = false, children = []} = {}) {
        const value = {
            nodeType: 1,
            isConnected: true,
            dataset: {forgeCanvasConfig: JSON.stringify({uuid, ...config})},
            children,
            matches(selector) { return selector === '[data-forge-canvas-config]' && !!this.dataset.forgeCanvasConfig; },
            querySelectorAll(selector) {
                const found = [];
                function visit(parent) {
                    for (const child of parent.children ?? []) {
                        if (child.matches?.(selector)) found.push(child);
                        visit(child);
                    }
                }
                visit(this);
                return found;
            },
            contains(target) {
                let current = target;
                while (current) { if (current === this) return true; current = current.parentElement; }
                return false;
            },
        };
        if (uuid) nodes.set(uuid, {value, get bridgeReady() { return bridgeReady; }, set bridgeReady(v) { bridgeReady = v; }});
        return value;
    }
    const first = node({uuid: 'canvas-a'});
    const addedBridge = {nodeType: 1, children: [], matches: () => false, querySelectorAll: () => []};
    const document = {
        readyState: 'complete',
        documentElement: {contains: () => true},
        querySelectorAll(selector) { fullDocumentScans++; return selector === '[data-forge-canvas-config]' ? [first] : []; },
        querySelector(selector) {
            const match = selector.match(/^#([^. ]+)\.logical_image_(?:background|foreground) textarea$/);
            if (!match) return null;
            const record = nodes.get(match[1]);
            return record?.bridgeReady ? {} : null;
        },
        addEventListener() {},
    };
    class MutationObserver {
        constructor(callback) { this.callback = callback; observerCallbacks.push(this); }
        observe() {}
    }
    const contextInstances = new Map();
    const context = vm.createContext({
        document, MutationObserver, Map, Set, WeakSet, Node: {ELEMENT_NODE: 1}, console,
        installForgeCanvasDelegatedEvents() {},
        requestAnimationFrame: callback => frames.push(callback),
        setTimeout: callback => frames.push(callback),
        ForgeCanvas: class { constructor(uuid) { instances.push(uuid); contextInstances.set(uuid, this); } },
        forgeCanvasInstances: contextInstances,
        globalThis: {__forgeCanvasInstances: contextInstances, requestAnimationFrame: callback => frames.push(callback)},
    });
    vm.runInContext(bootstrap, context, {filename: 'canvas.js#bootstrap'});
    return {
        first, addedBridge, nodes, instances, createNode: node,
        get fullDocumentScans() { return fullDocumentScans; },
        get frameCount() { return frames.length; },
        flushFrame() { for (const callback of frames.splice(0)) callback(); },
        mutate(...addedNodes) { observerCallbacks[0].callback([{addedNodes, target: first}]); },
    };
}

test('Forge Canvas waits for lazy Gradio bridge nodes then initializes once', () => {
    const h = makeHarness();
    assert.deepEqual(h.instances, []);
    h.mutate(h.addedBridge);
    h.flushFrame();
    assert.deepEqual(h.instances, []);
    h.nodes.get('canvas-a').bridgeReady = true;
    h.mutate(h.addedBridge);
    h.flushFrame();
    assert.deepEqual(h.instances, ['canvas-a']);
    h.mutate(h.addedBridge);
    h.flushFrame();
    assert.deepEqual(h.instances, ['canvas-a']);
});

test('DOM mutations do not trigger repeated whole-document Canvas scans', () => {
    const h = makeHarness();
    for (let i = 0; i < 100; i++) {
        h.mutate(h.addedBridge);
        h.flushFrame();
    }
    assert.equal(h.fullDocumentScans, 1);
});

test('new canvases initialize after insertion while removed canvases are discarded', () => {
    const h = makeHarness();
    const connected = h.createNode({uuid: 'canvas-b', bridgeReady: true});
    const disconnected = h.createNode({uuid: 'canvas-c', bridgeReady: true});
    disconnected.isConnected = false;
    h.mutate(connected, disconnected);
    h.flushFrame();
    assert.deepEqual(h.instances, ['canvas-b']);
});

test('multiple canvas mutations in one frame schedule one initialization pass', () => {
    const h = makeHarness();
    const first = h.createNode({uuid: 'canvas-b', bridgeReady: true});
    const second = h.createNode({uuid: 'canvas-c', bridgeReady: true});
    h.mutate(first);
    h.mutate(second);
    assert.equal(h.frameCount, 1);
    h.flushFrame();
    assert.deepEqual(h.instances, ['canvas-b', 'canvas-c']);
});
