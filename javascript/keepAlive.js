// Gradio uses animation frames to flush inputs and submit chained events.
// Move already queued frames as well as new frames when the page is hidden.
(function () {
    function keepAlive() {
        if (window.__forgeKeepAliveActive) return;
        const nativeRequest = window.requestAnimationFrame.bind(window);
        const nativeCancel = window.cancelAnimationFrame.bind(window);
        const pending = new Map();
        let nextId = 1 << 24;

        function closeChannel(frame) {
            if (!frame.channel) return;
            frame.channel.port1.onmessage = null;
            frame.channel.port1.close();
            frame.channel.port2.close();
            frame.channel = null;
        }

        function finish(id, frame, timestamp) {
            if (pending.get(id) !== frame) return;
            pending.delete(id);
            closeChannel(frame);
            frame.callback.call(window, timestamp);
        }

        function scheduleHidden(id, frame) {
            const channel = new MessageChannel();
            frame.channel = channel;
            channel.port1.onmessage = () => finish(id, frame, performance.now());
            channel.port2.postMessage(null);
        }

        window.requestAnimationFrame = function (callback) {
            if (typeof callback !== 'function') throw new TypeError('Animation frame callback must be a function');
            const id = nextId++;
            const frame = { callback, nativeId: null, channel: null };
            pending.set(id, frame);
            if (document.hidden) scheduleHidden(id, frame);
            else frame.nativeId = nativeRequest(timestamp => finish(id, frame, timestamp));
            return id;
        };

        window.cancelAnimationFrame = function (id) {
            const frame = pending.get(id);
            if (!frame) {
                nativeCancel(id);
                return;
            }
            pending.delete(id);
            if (frame.nativeId !== null) nativeCancel(frame.nativeId);
            closeChannel(frame);
        };

        document.addEventListener('visibilitychange', () => {
            if (!document.hidden) return;
            for (const [id, frame] of pending) {
                if (frame.nativeId === null) continue;
                nativeCancel(frame.nativeId);
                frame.nativeId = null;
                scheduleHidden(id, frame);
            }
        });
        window.__forgeKeepAliveActive = true;
    }

    onOptionsAvailable(() => { if (opts.keep_alive) keepAlive(); });
})();
