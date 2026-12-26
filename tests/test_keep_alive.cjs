const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../javascript/keepAlive.js'), 'utf8');
function harness(enabled = true) {
    const native = new Map(), messages = [], listeners = new Map(), ports = [], options = [];
    let nativeId = 0;
    const document = { hidden: false, addEventListener(type, cb) {
        const handlers = listeners.get(type) || []; handlers.push(cb); listeners.set(type, handlers);
    } };
    const window = {
        requestAnimationFrame(cb) { native.set(++nativeId, cb); return nativeId; },
        cancelAnimationFrame(id) { native.delete(id); },
    };
    class MessageChannel {
        constructor() {
            this.port1 = { onmessage: null, closed: false, close() { this.closed = true; } };
            this.port2 = { closed: false, close() { this.closed = true; }, postMessage: () => {
                const port = this.port1; messages.push(() => { if (!port.closed) port.onmessage?.(); });
            } };
            ports.push(this.port1, this.port2);
        }
    }
    vm.runInNewContext(source, { window, document, MessageChannel, performance: { now: () => 123 },
        opts: { keep_alive: enabled }, onOptionsAvailable: cb => options.push(cb) });
    options.forEach(cb => cb());
    return { window, native, messages, ports, options: () => options.forEach(cb => cb()),
        hide() { document.hidden = true; for (const cb of listeners.get('visibilitychange') || []) cb(); },
        show() { document.hidden = false; for (const cb of listeners.get('visibilitychange') || []) cb(); },
        flush() {
            const errors = [];
            for (const cb of messages.splice(0)) { try { cb(); } catch (error) { errors.push(error); } }
            return errors;
        },
        frame(timestamp = 42) { const batch = [...native.values()]; native.clear(); batch.forEach(cb => cb(timestamp)); },
    };
}
test('a frame queued before hiding runs without restoring the window', () => {
    const h = harness(), seen = []; h.window.requestAnimationFrame(t => seen.push(t)); h.hide(); h.flush();
    assert.deepEqual(seen, [123]); assert.equal(h.native.size, 0);
});
test('foreground timestamps and opt-out retain native behavior', () => {
    const h = harness(); let seen; h.window.requestAnimationFrame(function (t) { assert.equal(this, h.window); seen = t; });
    assert.equal(h.messages.length, 0); h.frame(72); assert.equal(seen, 72);
    const off = harness(false); off.window.requestAnimationFrame(() => {}); off.hide();
    assert.equal(off.native.size, 1); assert.equal(off.messages.length, 0);
    assert.equal(off.window.__forgeKeepAliveActive, undefined);
});
test('cancellation works before and after migration and closes ports', () => {
    const h = harness(); let called = 0;
    const a = h.window.requestAnimationFrame(() => called++); h.window.cancelAnimationFrame(a);
    const b = h.window.requestAnimationFrame(() => called++); h.hide(); h.window.cancelAnimationFrame(b);
    h.flush(); h.frame(); assert.equal(called, 0); assert.equal(h.native.size, 0);
    assert.ok(h.ports.every(p => p.closed));
});
test('stale native callbacks and repeated options cannot duplicate execution', () => {
    const h = harness(), raf = h.window.requestAnimationFrame; h.options();
    assert.equal(h.window.requestAnimationFrame, raf); assert.equal(h.window.__forgeKeepAliveActive, true);
    let called = 0; h.window.requestAnimationFrame(() => called++); const stale = [...h.native.values()][0];
    h.hide(); h.show(); h.hide(); h.flush(); stale(999); assert.equal(called, 1);
    assert.ok(h.ports.every(p => p.closed));
});
test('reentrant callbacks and failures release resources and allow subsequent frames', () => {
    const h = harness(); h.hide(); const seen = [];
    h.window.requestAnimationFrame(() => { seen.push('first'); h.window.requestAnimationFrame(() => seen.push('second')); });
    h.flush(); assert.deepEqual(seen, ['first']); h.flush(); assert.deepEqual(seen, ['first', 'second']);
    h.window.requestAnimationFrame(() => { throw new Error('expected callback failure'); });
    h.window.requestAnimationFrame(function () { assert.equal(this, h.window); seen.push('recovered'); });
    const errors = h.flush(); assert.equal(errors.length, 1); assert.match(errors[0].message, /expected callback failure/);
    assert.equal(seen.at(-1), 'recovered');
    assert.ok(h.ports.every(p => p.closed));
});
