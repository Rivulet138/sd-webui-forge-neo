(function guardGradioUIRevision() {
    const revision = window.forgeUIRevision;
    const config = window.gradio_config;
    if (!revision || !config) return;

    const root = new URL(config.root || ".", document.baseURI);
    const prefix = root.pathname.replace(/\/$/, "") + config.api_prefix;
    const fetch = window.fetch.bind(window);
    let reloading = false;

    window.fetch = async (input, options) => {
        const request = input instanceof Request ? input : null;
        if ((options?.method ?? request?.method)?.toUpperCase() !== "POST") return fetch(input, options);

        const url = new URL(request?.url ?? input, document.baseURI);
        const path = url.pathname.replace(/\/$/, "");
        if (url.origin !== window.location.origin || !path.startsWith(prefix + "/")) return fetch(input, options);

        const endpoint = path.slice(prefix.length);
        if (endpoint !== "/queue/join" && endpoint !== "/cancel" && endpoint !== "/component_server" &&
            !endpoint.startsWith("/run/") && !endpoint.startsWith("/api/")) return fetch(input, options);

        const headers = new Headers(options?.headers ?? request?.headers);
        headers.set("X-Forge-UI-Revision", revision);
        const response = await fetch(input, {...options, headers});
        if (!reloading && response.status === 409 && response.headers.get("X-Forge-UI-Stale") === "1") {
            reloading = true;
            if (typeof isReloading !== "undefined") isReloading = true;
            window.location.reload();
        }
        return response;
    };
})();

function gradioApp() {
    const elems = document.getElementsByTagName("gradio-app");
    const elem = elems.length == 0 ? document : elems[0];

    if (elem !== document) {
        elem.getElementById = function (id) {
            return document.getElementById(id);
        };
    }
    return elem.shadowRoot ? elem.shadowRoot : elem;
}

/**
 * Get the currently selected top-level UI tab button (e.g. the button that says "Extras").
 */
function get_uiCurrentTab() {
    return gradioApp().getElementById("tabs")?.querySelector('[role="tablist"]')?.querySelector('button[role="tab"][aria-selected="true"]') ?? null;
}

/**
 * Get the first currently visible top-level UI tab content (e.g. the div hosting the "txt2img" UI).
 */
function get_uiCurrentTabContent() {
    const panel = get_uiCurrentTab()?.getAttribute("aria-controls");
    return panel ? gradioApp().getElementById(panel) : null;
}

/**
 * Get the tab list for a UI tab component by its element ID.
 */
function get_uiTabList(id) {
    return gradioApp().getElementById(id)?.querySelector('[role="tablist"]') ?? null;
}

/**
 * Get the accessible tab buttons for a UI tab component by its element ID.
 */
function get_uiTabButtons(id) {
    return get_uiTabList(id)?.querySelectorAll('button[role="tab"]') ?? [];
}

const uiUpdateCallbacks = [];
const uiAfterUpdateCallbacks = [];
const uiLoadedCallbacks = [];
const uiTabChangeCallbacks = [];
const optionsChangedCallbacks = [];
const optionsAvailableCallbacks = [];
let uiCurrentTab = null;

/**
 * Register callback to be called at each UI update.
 * The callback receives an array of MutationRecords as an argument.
 */
function onUiUpdate(callback) {
    uiUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called soon after UI updates.
 * The callback receives no arguments.
 *
 * This is preferred over `onUiUpdate` if you don't need
 * access to the MutationRecords, as your function will
 * not be called quite as often.
 */
function onAfterUiUpdate(callback) {
    uiAfterUpdateCallbacks.push(callback);
}

/**
 * Register callback to be called when the UI is loaded.
 * The callback receives no arguments.
 */
function onUiLoaded(callback) {
    uiLoadedCallbacks.push(callback);
}

/**
 * Register callback to be called when the UI tab is changed.
 * The callback receives no arguments.
 */
function onUiTabChange(callback) {
    uiTabChangeCallbacks.push(callback);
}

/**
 * Register callback to be called when the options are changed.
 * The callback receives no arguments.
 */
function onOptionsChanged(callback) {
    optionsChangedCallbacks.push(callback);
}

let opts = {};

/**
 * Register callback to be called when the options (in opts global variable) are available.
 * The callback receives no arguments.
 * If you register the callback after the options are available, it's just immediately called.
 */
function onOptionsAvailable(callback) {
    if (Object.keys(opts).length > 0) {
        callback();
        return;
    }

    optionsAvailableCallbacks.push(callback);
}

function executeCallbacks(queue, arg) {
    for (const callback of queue) {
        try {
            callback(arg);
        } catch (e) {
            console.error("error running callback", callback, ":", e);
        }
    }
}

let uiAfterUpdateTimeout = null;

/**
 * Schedule the execution of the callbacks registered with onAfterUiUpdate.
 * The callbacks are executed after a short while, unless another call to this function is made.
 * TL;DR: The callbacks are executed only once even when there are multiple mutations observed.
 */
function scheduleAfterUiUpdateCallbacks() {
    clearTimeout(uiAfterUpdateTimeout);
    uiAfterUpdateTimeout = setTimeout(function () {
        executeCallbacks(uiAfterUpdateCallbacks);
    }, 250);
}

let executedOnLoaded = false;

document.addEventListener("DOMContentLoaded", function () {
    const mutationObserver = new MutationObserver(function (m) {
        if (!executedOnLoaded && gradioApp().querySelector("#txt2img_prompt")) {
            executedOnLoaded = true;
            executeCallbacks(uiLoadedCallbacks);
        }

        executeCallbacks(uiUpdateCallbacks, m);
        scheduleAfterUiUpdateCallbacks();
        const newTab = get_uiCurrentTab();
        if (newTab && newTab !== uiCurrentTab) {
            uiCurrentTab = newTab;
            executeCallbacks(uiTabChangeCallbacks);
        }
    });
    mutationObserver.observe(gradioApp(), { childList: true, subtree: true, attributes: true, attributeFilter: ["aria-selected"] });
});

// Keyboard Shortcuts:
// - Ctrl + Enter to start/restart a generation
// - Alt / Option + Enter to skip a generation
// - Esc to interrupt a generation

document.addEventListener("keydown", function (e) {
    const isEnter = e.key === "Enter";
    const isCtrlKey = e.metaKey || e.ctrlKey;
    const isAltKey = e.altKey;
    const isEsc = e.key === "Escape";

    if (!((isCtrlKey && isEnter) || (isAltKey && isEnter) || isEsc)) return;
    if (e.defaultPrevented) return;
    if (document.getElementById("lightboxModal")?.style.display === "flex") return;

    const tabContent = get_uiCurrentTabContent();
    if (!tabContent) return;
    const generateButton = tabContent.querySelector("button[id$=_generate]");
    const interruptButton = tabContent.querySelector("button[id$=_interrupt]");
    const interruptingButton = tabContent.querySelector("button[id$=_interrupting]");
    const skipButton = tabContent.querySelector("button[id$=_skip]");
    const generationBox = generateButton?.closest(".generate-box");
    const state = generationBox?.dataset.generationState;
    const activeInterrupt = state === "running" ? interruptButton : state === "interrupting" ? interruptingButton : null;

    if (isCtrlKey && isEnter) {
        if (!generateButton) return;
        e.preventDefault();

        if (activeInterrupt) {
            if (!opts.ctrl_enter_interrupt) {
                window._interruptObserver?.disconnect();
                window._interruptObserver = new MutationObserver((_, observer) => {
                    if (generationBox.dataset.generationState !== "idle") return;
                    observer.disconnect();
                    window._interruptObserver = null;
                    generateButton.click();
                });
                window._interruptObserver.observe(generationBox, {attributes: true, attributeFilter: ["data-generation-state"]});
            }
            activeInterrupt.click();
        } else {
            generateButton.click();
        }

        return;
    }

    if (isAltKey && isEnter) {
        if (!skipButton || !activeInterrupt) return;
        e.preventDefault();
        skipButton.click();
        return;
    }

    if (isEsc) {
        const globalPopup = document.querySelector(".global-popup");
        const isPopupActive = globalPopup && globalPopup.style.display !== "none";

        if (!isPopupActive && activeInterrupt) {
            e.preventDefault();
            activeInterrupt.click();
        }
    }
});

/**
 * Check whether an UI element is not in another hidden element or tab content
 */
function uiElementIsVisible(el) {
    if (el === document) {
        return true;
    }

    const computedStyle = getComputedStyle(el);
    const isVisible = computedStyle.display !== "none";

    if (!isVisible) return false;
    return uiElementIsVisible(el.parentNode);
}

function uiElementInSight(el) {
    const clRect = el.getBoundingClientRect();
    const windowHeight = window.innerHeight;
    const isOnScreen = clRect.bottom > 0 && clRect.top < windowHeight;

    return isOnScreen;
}
