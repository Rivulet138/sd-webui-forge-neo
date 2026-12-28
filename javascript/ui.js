// various functions for interaction with ui.py not large enough to warrant putting them in separate files

function set_theme(theme, reload = true) {
    const normalizedTheme = theme === "dark" ? "dark" : "light";
    const root = document.documentElement;
    const url = new URL(window.location.href);

    root.classList.toggle("dark", normalizedTheme === "dark");
    root.dataset.theme = normalizedTheme;

    if (url.searchParams.get("__theme") !== normalizedTheme) {
        url.searchParams.set("__theme", normalizedTheme);
        if (reload) {
            window.location.replace(url.toString());
        } else {
            // The Gradio entry module has not mounted yet. It can read the new
            // theme from this URL without downloading the whole page again.
            window.history.replaceState(window.history.state, "", url);
        }
    }
}

function all_gallery_buttons(gallery = get_uiCurrentTabContent()?.querySelector(".gradio-gallery[id$='_gallery']")) {
    if (!gallery) return [];
    // Preview and grid both render thumbnails; use only one copy of each item.
    const preview = gallery.querySelectorAll("button.thumbnail-item.thumbnail-small");
    return Array.from(preview.length ? preview : gallery.querySelectorAll("button.thumbnail-item.thumbnail-lg"));
}

function selected_gallery_button(gallery) {
    return all_gallery_buttons(gallery).find((elem) => elem.classList.contains("selected")) ?? null;
}

function selected_gallery_index(gallery) {
    return all_gallery_buttons(gallery).findIndex((elem) => elem.classList.contains("selected"));
}

function gallery_container_buttons(gallery_container) {
    const container = gradioApp().getElementById(gallery_container);
    return all_gallery_buttons(container?.matches(".gradio-gallery") ? container : container?.querySelector(".gradio-gallery") ?? null);
}

function selected_gallery_index_id(gallery_container) {
    return Array.from(gallery_container_buttons(gallery_container)).findIndex((elem) =>
        elem.classList.contains("selected"),
    );
}

function extract_image_from_gallery(gallery, galleryId = null) {
    if (!gallery?.length) {
        return [null];
    }

    let index = galleryId ? selected_gallery_index_id(galleryId) : selected_gallery_index();

    if (index < 0 || index >= gallery.length) {
        // Use the first image in the gallery as the default
        index = 0;
    }

    return [[gallery[index]]];
}

window.args_to_array = Array.from; // Compatibility with e.g. extensions that may expect this to be around

function switch_to_txt2img() {
    gradioApp().getElementById("tab_txt2img-button")?.click();

    return Array.from(arguments);
}

const img2imgModePanels = [
    "img2img_img2img_tab", "img2img_img2img_sketch_tab", "img2img_inpaint_tab",
    "img2img_inpaint_sketch_tab", "img2img_inpaint_upload_tab", "img2img_batch_tab",
];

function switch_to_nested_tab(tabId, modeId, panel) {
    const app = gradioApp();
    const main = app.getElementById(tabId);
    if (!main || !panel) return;
    if (get_uiCurrentTab() !== main) main.click();

    const selector = `[role="tablist"] button[role="tab"][aria-controls="${panel}"]`;
    const selectMode = () => {
        const button = app.getElementById(modeId)?.querySelector(selector);
        button?.click();
        return Boolean(button);
    };
    if (selectMode()) return;

    // Gradio mounts the nested tablist when the parent is first opened.
    const observer = new MutationObserver(() => {
        if (get_uiCurrentTab() === main && selectMode()) observer.disconnect();
    });
    observer.observe(app, {childList: true, subtree: true});
    setTimeout(() => observer.disconnect(), 2000);
}

function switch_to_img2img_tab(no) {
    switch_to_nested_tab("tab_img2img-button", "mode_img2img", img2imgModePanels[no]);
}

function switch_to_img2img() {
    switch_to_img2img_tab(0);
    return Array.from(arguments);
}

function switch_to_sketch() {
    switch_to_img2img_tab(1);
    return Array.from(arguments);
}

function switch_to_inpaint() {
    switch_to_img2img_tab(2);
    return Array.from(arguments);
}

function switch_to_inpaint_sketch() {
    switch_to_img2img_tab(3);
    return Array.from(arguments);
}

function switch_to_extras() {
    switch_to_nested_tab("tab_extras-button", "mode_extras", "extras_single_tab");

    return Array.from(arguments);
}

function get_tab_index(tabId) {
    const tabs = gradioApp().getElementById(tabId)?.querySelector('[role="tablist"]');
    const selected = tabs?.querySelector('button[role="tab"][aria-selected="true"]');
    if (!selected) return 0;
    if (tabId === "mode_img2img") {
        return Math.max(0, img2imgModePanels.indexOf(selected.getAttribute("aria-controls")));
    }
    return Math.max(0, Array.from(tabs.querySelectorAll('button[role="tab"]')).indexOf(selected));
}

function create_tab_index_args(tabId, args) {
    const res = Array.from(args);
    res[0] = get_tab_index(tabId);
    return res;
}

function get_img2img_tab_index() {
    const res = Array.from(arguments);
    res.splice(-2);
    res[0] = get_tab_index("mode_img2img");
    return res;
}

function create_submit_args(args, id) {
    // Gradio 6 passes only the declared inputs, including arrays from scripts.
    const res = Array.from(args);
    res[0] = id;
    return res;
}

function setGenerationState(tabname, state) {
    const row = gradioApp().getElementById(tabname + "_generate_box");
    if (row) row.dataset.generationState = state;
}

function showSubmitButtons(tabname, show) {
    setGenerationState(tabname, show ? "idle" : "running");
}

function showSubmitInterruptingPlaceholder(tabname) {
    setGenerationState(tabname, "interrupting");
}

function showRestoreProgressButton(tabname, show) {
    const button = gradioApp().getElementById(tabname + "_restore_progress");
    if (!button) return;
    button.style.setProperty("display", show ? "flex" : "none", "important");
}

const preparingGeneration = new Map();

function canSubmitGeneration(tabname) {
    const app = gradioApp();
    const state = app.getElementById(tabname + "_generate_box")?.dataset.generationState;
    const button = app.getElementById(tabname + "_generate");
    return (!state || state === "idle") && button && !button.disabled && !preparingGeneration.has(button.id);
}

function finishPreparingGeneration(buttonId) {
    const pending = preparingGeneration.get(buttonId);
    if (!pending) return;
    clearTimeout(pending.timeout);
    pending.button.removeAttribute("aria-busy");
    pending.progressBar?.remove();
    preparingGeneration.delete(buttonId);
}

window.addEventListener("click", (event) => {
    const button = event.composedPath().find((node) => node?.matches?.("button#txt2img_generate, button#img2img_generate"));
    if (!button || button.disabled || event.defaultPrevented) return;

    // Gradio runs extensions' click callbacks before submit(). Give immediate
    // feedback without disabling the button or bypassing those callbacks.
    const tabname = button.id.slice(0, -"_generate".length);
    if (!canSubmitGeneration(tabname)) {
        event.preventDefault();
        event.stopImmediatePropagation();
        return;
    }
    const buttonId = button.id;
    button.setAttribute("aria-busy", "true");
    const progressBar = createProgressBar(gradioApp().getElementById(tabname + "_gallery_container"), "Preparing generation...");
    const timeout = setTimeout(() => finishPreparingGeneration(buttonId), 30_000);
    preparingGeneration.set(buttonId, {button, timeout, progressBar});
}, true);

const generationProgress = new Map();
const generationDeliveryGrace = 5000;

function generationOutput(tabname) {
    const app = gradioApp();
    const gallery = app.getElementById(tabname + "_gallery");
    const player = app.getElementById(tabname + "_player");
    // Use the grid sources so selecting a thumbnail or showing a live preview
    // doesn't look like a new Gradio result.
    const images = Array.from(gallery?.querySelectorAll(".thumbnail-lg :is(img, video, source)") ?? [],
        (media) => media.getAttribute("src")).filter(Boolean);
    const video = player?.querySelector("video[src], video source[src]")?.getAttribute("src");
    const log = app.getElementById("html_log_" + tabname)?.innerHTML;
    return [images.length ? JSON.stringify(images) : "", video, log];
}

function clearGenerationProgress(tabname, task) {
    const key = tabname + "_task_id";
    task.stop();
    generationProgress.delete(tabname);
    if (localGet(key) === task.id) localRemove(key);
    showSubmitButtons(tabname, true);
    showRestoreProgressButton(tabname, localGet(key));
}

function finishGeneration(tabname, source, successful) {
    const task = generationProgress.get(tabname);
    if (!task || task.source !== source) return;
    // A server-side job may still be recoverable if Gradio could not deliver
    // its outputs. Leave polling/Restore available for an accepted task.
    if (!successful && task.accepted) return;
    clearGenerationProgress(tabname, task);
}

function watchGenerationProgress(tabname, id, restoring = false, source = null) {
    const key = tabname + "_task_id";
    const previous = generationProgress.get(tabname);
    if (restoring && previous?.id === id && !previous.offered) return;
    previous?.stop();

    const app = gradioApp();
    const output = app.getElementById(tabname + "_results_panel");
    const baseline = restoring && previous?.id === id ? previous.baseline : output && generationOutput(tabname);
    let observer, stopPolling, deliveryTimer;
    let pollingFinished = false;
    const task = {
        id, baseline, source, offered: false, accepted: false,
        stop() {
            observer?.disconnect();
            stopPolling?.();
            clearTimeout(deliveryTimer);
        },
    };
    generationProgress.set(tabname, task);
    showRestoreProgressButton(tabname, false);
    if (restoring) showSubmitInterruptingPlaceholder(tabname);
    else showSubmitButtons(tabname, false);

    function checkDelivery() {
        if (!baseline || generationProgress.get(tabname) !== task) return false;
        // Svelte, live previews, and extensions can mutate the output panel
        // while synthesis is active. Only task polling can end that state.
        if (!restoring && !pollingFinished) return false;
        const delivered = generationOutput(tabname).some((value, index) => value && value !== baseline[index]);
        if (!delivered) return false;

        clearGenerationProgress(tabname, task);
        return true;
    }

    if (output) {
        // Completion of /internal/progress precedes Gradio's output updates.
        observer = new MutationObserver(checkDelivery);
        observer.observe(output, {childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["src"]});
    }
    stopPolling = requestProgress(
        id,
        app.getElementById(tabname + "_gallery_container"),
        app.getElementById(tabname + "_gallery"),
        function () {
            pollingFinished = true;
            if (generationProgress.get(tabname) !== task || checkDelivery()) return;
            showSubmitButtons(tabname, true);
            deliveryTimer = setTimeout(() => {
                if (generationProgress.get(tabname) !== task || checkDelivery()) return;
                task.offered = true;
                showRestoreProgressButton(tabname, localGet(key) === id);
            }, generationDeliveryGrace);
        },
        (res) => { task.accepted ||= res.queued || res.active || res.completed; },
        restoring ? 0 : undefined,
    );
}

function submitGeneration(tabname, args, source = "submit") {
    finishPreparingGeneration(tabname + "_generate");
    const id = randomId();
    localSet(tabname + "_task_id", id);
    watchGenerationProgress(tabname, id, false, source);

    return create_submit_args(args, id);
}

function submit() {
    return submitGeneration("txt2img", arguments);
}

function submit_txt2img_prompt() {
    return submitGeneration("txt2img", arguments, "prompt");
}

function submit_txt2img_upscale() {
    const res = submitGeneration("txt2img", arguments, "upscale");
    res[2] = selected_gallery_index();
    return res;
}

function submit_img2img() {
    return submitGeneration("img2img", arguments);
}

function submit_img2img_prompt() {
    return submitGeneration("img2img", arguments, "prompt");
}

function submit_extras() {
    showSubmitButtons("extras", false);

    const id = randomId();

    requestProgress(
        id,
        gradioApp().getElementById("extras_gallery_container"),
        gradioApp().getElementById("extras_gallery"),
        function () {
            showSubmitButtons("extras", true);
        },
    );

    return create_submit_args(arguments, id);
}

function restoreGenerationProgress(tabname) {
    const id = localGet(tabname + "_task_id");
    if (id) watchGenerationProgress(tabname, id, true);
    else showRestoreProgressButton(tabname, false);
    return id;
}

function restoreProgressTxt2img() {
    return restoreGenerationProgress("txt2img");
}

function restoreProgressImg2img() {
    return restoreGenerationProgress("img2img");
}

/**
 * Configure the width and height elements on `tabname` to accept
 * pasting of resolutions in the form of "width x height".
 */
function setupResolutionPasting(tabname) {
    const width = gradioApp().querySelector(`#${tabname}_width input[type=number]`);
    const height = gradioApp().querySelector(`#${tabname}_height input[type=number]`);
    if (!width || !height) return;

    for (const el of [width, height]) {
        el.addEventListener("paste", function (event) {
            const pasteData = event.clipboardData.getData("text/plain");
            const parsed = pasteData.match(/^\s*(\d+)\D+(\d+)\s*$/);
            if (parsed) {
                width.value = parsed[1];
                height.value = parsed[2];
                updateInput(width);
                updateInput(height);
                event.preventDefault();
            }
        });
    }
}

/**
 * Allow the user to click on the Style name in order to deselect it just like Gradio 3
 */
function restoreStyleDeselection(tabname) {
    const dropdown = document.getElementById(`${tabname}_styles`);
    if (!dropdown) return;

    dropdown.addEventListener("click", (e) => {
        const remove = e.target.closest("div.token-remove");
        if (remove) return;
        const style = e.target.closest("div.token");
        if (style) {
            style.querySelector("div.token-remove").click();
            e.preventDefault();
            e.stopPropagation();
        }
    });
}

onUiLoaded(function () {
    function syncRestoreButtons() {
        for (const tabname of ["txt2img", "img2img"]) {
            const id = localGet(tabname + "_task_id");
            const task = generationProgress.get(tabname);
            showRestoreProgressButton(tabname, id && (!task || (task.id === id && task.offered)));
        }
    }
    syncRestoreButtons();
    onUiUpdate(syncRestoreButtons);
    setupResolutionPasting("txt2img");
    setupResolutionPasting("img2img");
    restoreStyleDeselection("txt2img");
    restoreStyleDeselection("img2img");
    load_webui_settings();
});

function modelmerger() {
    const id = randomId();
    requestProgress(id, gradioApp().getElementById("modelmerger_results_panel"), null, function () { });

    return create_submit_args(arguments, id);
}

function ask_for_style_name(_, prompt_text, negative_prompt_text) {
    const name = prompt("Style name:");
    return [name, prompt_text, negative_prompt_text];
}

function confirm_clear_prompt(prompt, negative_prompt) {
    if (confirm("Delete prompt?")) {
        prompt = "";
        negative_prompt = "";
    }

    return [prompt, negative_prompt];
}

function load_webui_settings() {
    const textarea = gradioApp().querySelector("#settings_json textarea");
    let settingsJson;
    function readSettings() {
        const value = textarea?.value;
        if (!value) return false;
        if (settingsJson === value) return true;
        try {
            const settings = JSON.parse(value);
            if (!settings || typeof settings !== "object" || Array.isArray(settings)) return false;
            opts = settings;
            settingsJson = value;
            return true;
        } catch {
            return false;
        }
    }

    if (!readSettings()) {
        setTimeout(load_webui_settings, 50);
        return;
    }

    const valueProp = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value");
    Object.defineProperty(textarea, "value", {
        set: function (newValue) {
            const previous = settingsJson;
            valueProp.set.call(textarea, newValue);
            if (readSettings() && settingsJson !== previous) {
                executeCallbacks(optionsChangedCallbacks);
            }
        },
        get: function () {
            return valueProp.get.call(textarea);
        },
    });

    executeCallbacks(optionsAvailableCallbacks);
    executeCallbacks(optionsChangedCallbacks);
}

onOptionsChanged(function () {
    const elem = gradioApp().getElementById("sd_checkpoint_hash");
    const sd_checkpoint_hash = opts.sd_checkpoint_hash || "";
    const shorthash = sd_checkpoint_hash.substring(0, 10);

    if (elem && elem.textContent != shorthash) {
        elem.textContent = shorthash;
        elem.title = sd_checkpoint_hash;
        elem.href = "https://civitai.com/search/models?query=" + sd_checkpoint_hash;
    }
});

let txt2img_textarea = undefined;
let img2img_textarea = undefined;

let isReloading = false;

function restart_reload() {
    document.body.style.backgroundColor = "var(--background-fill-primary)";
    document.body.innerHTML =
        '<h1 style="font-family:monospace;margin-top:20%;color:lightgray;text-align:center;">Reloading...</h1>';
    const requestPing = function () {
        requestGet(
            "./internal/ping",
            {},
            function (data) {
                location.reload();
            },
            function () {
                setTimeout(requestPing, 500);
            },
        );
    };

    setTimeout(requestPing, 2000);
    isReloading = true;
    return [];
}

window.addEventListener("beforeunload", (e) => {
    if (isReloading || !opts.confirm_leave) return;
    e.preventDefault();
    e.returnValue = "";
});

// Simulate an `input` DOM event for Gradio Textbox component. Needed after you edit its contents in javascript,
// otherwise your edits will only visible on web page and not sent to python.
function updateInput(target) {
    const e = new Event("input", { bubbles: true });
    Object.defineProperty(e, "target", { value: target });
    target.dispatchEvent(e);
}

function selectCheckpoint(name, vaeTE) {
    const input = gradioApp().getElementById("change_checkpoint_text").querySelector("textarea");
    input.value = name;
    updateInput(input);

    if (vaeTE) {
        const modules = gradioApp().getElementById("change_modules_text").querySelector("textarea");
        modules.value = JSON.stringify(vaeTE);
        updateInput(modules);
    }

    gradioApp().getElementById("change_checkpoint").click();
}

function currentImg2imgSourceResolution(w, h, ...rest) {
    const selectors = [
        '#img2img_image .forge-image-container img',
        '#img2img_sketch .forge-image-container img',
        '#img2maskimg .forge-image-container img',
        '#inpaint_sketch .forge-image-container img',
        '#img_inpaint_base [data-testid=image] img',
    ];
    const selector = selectors[get_tab_index("mode_img2img")];
    const image = selector ? gradioApp().querySelector(selector) : null;
    if (!image?.naturalWidth || !image.naturalHeight) return [0, 0, ...rest];

    const step = Number(opts.res_step) || 8;
    return [sRound(image.naturalWidth, step), sRound(image.naturalHeight, step), ...rest];
}

function updateImg2imgResizeToTextAfterChangingImage() {
    // At the time this is called from gradio, the image has no yet been replaced.
    // There may be a better solution, but this is simple and straightforward so I'm going with it.

    setTimeout(function () {
        gradioApp().getElementById("img2img_update_resize_to")?.click();
    }, 500);

    return [];
}

function setRandomSeed(elem_id) {
    const input = gradioApp().querySelector("#" + elem_id + " input");
    if (!input) return [];

    input.value = "-1";
    updateInput(input);
    return [];
}

function switchWidthHeight(tabname) {
    const width = gradioApp().querySelector("#" + tabname + "_width input[type=number]");
    const height = gradioApp().querySelector("#" + tabname + "_height input[type=number]");
    if (!width || !height) return [];

    const tmp = width.value;
    width.value = height.value;
    height.value = tmp;

    updateInput(width);
    updateInput(height);
    return [];
}

let onEditTimers = {};

// calls func after afterMs milliseconds has passed since the input elem has been edited by user
function onEdit(editId, elem, afterMs, func) {
    const edited = function () {
        const existingTimer = onEditTimers[editId];
        if (existingTimer) clearTimeout(existingTimer);
        onEditTimers[editId] = setTimeout(func, afterMs);
    };

    elem.addEventListener("input", edited);

    return edited;
}
