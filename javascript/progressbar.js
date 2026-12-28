// code related to showing and updating progressbar shown as the image is being made

function rememberGallerySelection() { }

function getGallerySelectedIndex() { }

function request(url, data, handler, errorHandler, timeout = 0) {
    let xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.timeout = timeout;
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.onreadystatechange = function () {
        if (xhr.readyState === 4) {
            if (xhr.status === 200) {
                try {
                    let js = JSON.parse(xhr.responseText);
                    handler(js);
                } catch (error) {
                    console.error(error);
                    errorHandler();
                }
            } else {
                errorHandler();
            }
        }
    };
    let js = JSON.stringify(data);
    xhr.send(js);
    return xhr;
}

function pad2(x) {
    return x < 10 ? "0" + x : x;
}

function formatTime(secs) {
    if (secs > 3600) {
        return (
            pad2(Math.floor(secs / 60 / 60)) + ":" + pad2(Math.floor(secs / 60) % 60) + ":" + pad2(Math.floor(secs) % 60)
        );
    } else if (secs > 60) {
        return pad2(Math.floor(secs / 60)) + ":" + pad2(Math.floor(secs) % 60);
    } else {
        return Math.floor(secs) + "s";
    }
}

let originalAppTitle = undefined;

onUiLoaded(function () {
    originalAppTitle = document.title;
});

function setTitle(progress) {
    let title = originalAppTitle;

    if (opts.show_progress_in_title && progress) {
        title = "[" + progress.trim() + "] " + title;
    }

    if (document.title != title) {
        document.title = title;
    }
}

function randomId() {
    return (
        "task(" +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        ")"
    );
}

function createProgressBar(container, label) {
    if (!container?.parentNode) return;

    const panel = container.closest?.('[id$="_results_panel"]');
    const parent = panel || container.parentNode;
    const bar = document.createElement("div");
    bar.className = panel ? "progressDiv progressDiv-output" : "progressDiv";
    bar.style.display = opts.show_progressbar ? "" : "none";
    const fill = document.createElement("div");
    fill.className = "progress";
    const status = document.createElement("span");
    status.className = "progress-status";
    bar.appendChild(fill);
    bar.appendChild(status);
    parent.insertBefore(bar, panel ? panel.firstElementChild : container);

    function update(text, progress = 0) {
        fill.style.width = progress * 100 + "%";
        status.textContent = text;
    }
    update(label);
    return {update, remove: () => bar.remove()};
}

// starts sending progress requests to "/internal/progress" uri, creating progressbar above progressbarContainer element and
// preview inside gallery element. Cleans up all created stuff when the task is over and calls atEnd.
// calls onProgress every time there is a progress update
function requestProgress(id_task, progressbarContainer, gallery, atEnd, onProgress, inactivityTimeout = 40) {
    const progressBar = createProgressBar(progressbarContainer, "Waiting...");

    let dateStart = new Date();
    let wasEverActive = false;
    let wakeLock = null;
    let requestingWakeLock = false;
    let stopped = false;
    let progressRequest, previewRequest, progressTimer, previewTimer;
    let progressFailures = 0;
    let previewFailures = 0;
    const requestTimeout = 10_000;
    const maxFailures = 4;
    const refreshPeriod = () => opts.live_preview_refresh_period || 500;
    const retryDelay = (failures) => Math.min(refreshPeriod() * 2 ** (failures - 1), 5000);

    if (gallery?.classList.contains("hidden")) gallery = gallery.parentElement.querySelector(".gradio-video");

    let requestWakeLock = async function () {
        if (!opts.prevent_screen_sleep_during_generation || wakeLock || requestingWakeLock) return;
        requestingWakeLock = true;
        try {
            wakeLock = await navigator.wakeLock.request("screen");
            if (stopped) releaseWakeLock();
        } catch (err) {
            console.error("Wake Lock is not supported.");
        } finally {
            requestingWakeLock = false;
        }
    };

    let releaseWakeLock = async function () {
        if (!wakeLock) return;
        try {
            await wakeLock.release();
            wakeLock = null;
        } catch (err) {
            console.error("Wake Lock release failed", err);
        }
    };

    let livePreview = null;
    let previewSequence = 0;
    let displayedPreview = 0;

    function stop() {
        if (stopped) return;
        stopped = true;
        clearTimeout(progressTimer);
        clearTimeout(previewTimer);
        progressRequest?.abort();
        previewRequest?.abort();
        releaseWakeLock();

        setTitle("");
        progressBar?.remove();
        livePreview?.remove();
    }

    function finish() {
        stop();
        atEnd();
    }

    let funProgress = function () {
        requestWakeLock();
        progressRequest = request(
            "./internal/progress",
            { id_task: id_task, live_preview: false },
            function (res) {
                if (stopped) return;
                progressFailures = 0;
                onProgress?.(res);
                if (res.completed) {
                    finish();
                    return;
                }

                let progressText = "";

                if (res.progress > 0) {
                    progressText = ((res.progress || 0) * 100.0).toFixed(0) + "%";
                }

                if (res.eta) {
                    progressText += " ETA: " + formatTime(res.eta);
                }

                setTitle(progressText);

                if (res.textinfo && res.textinfo.indexOf("\n") == -1) {
                    progressText = res.textinfo + " " + progressText;
                }

                progressBar?.update(progressText.trim() || (res.active ? "Generating..." : "Waiting..."), res.progress || 0);

                let elapsedFromStart = (new Date() - dateStart) / 1000;

                if (res.active) wasEverActive = true;

                if (!res.active && wasEverActive) {
                    finish();
                    return;
                }

                if (elapsedFromStart > inactivityTimeout && !res.queued && !res.active) {
                    finish();
                    return;
                }

                if (!stopped) progressTimer = setTimeout(funProgress, refreshPeriod());
            },
            function () {
                if (stopped) return;
                if (++progressFailures >= maxFailures) finish();
                else progressTimer = setTimeout(funProgress, retryDelay(progressFailures));
            },
            requestTimeout,
        );
    };

    let funLivePreview = function (id_live_preview) {
        previewRequest = request(
            "./internal/progress",
            { id_task: id_task, id_live_preview: id_live_preview },
            function (res) {
                if (stopped) return;
                previewFailures = 0;

                if (res.live_preview && gallery) {
                    const sequence = ++previewSequence;
                    let img = new Image();
                    img.onload = function () {
                        if (stopped || sequence <= displayedPreview) return;
                        displayedPreview = sequence;
                        if (!livePreview) {
                            livePreview = document.createElement("div");
                            livePreview.className = "livePreview";
                            gallery.classList.add("live-preview-anchor");
                            gallery.insertBefore(livePreview, gallery.firstElementChild);
                        }

                        livePreview.appendChild(img);
                        if (livePreview.childElementCount > 2) {
                            livePreview.removeChild(livePreview.firstElementChild);
                        }
                    };
                    img.src = res.live_preview;
                }

                previewTimer = setTimeout(() => funLivePreview(res.id_live_preview), refreshPeriod());
            },
            function () {
                if (stopped) return;
                if (++previewFailures < maxFailures) {
                    previewTimer = setTimeout(() => funLivePreview(id_live_preview), retryDelay(previewFailures));
                }
            },
            requestTimeout,
        );
    };

    funProgress();

    if (gallery) {
        funLivePreview(0);
    }

    return stop;
}
