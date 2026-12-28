// A full size 'lightbox' preview modal shown when left clicking on gallery previews
let lightboxGallery = null;
let lightboxSource = null;
let lightboxFocus = null;
let lightboxIsLive = false;

function closeModal() {
    if (!lightboxGallery) return;
    const modal = document.getElementById("lightboxModal");
    const gallery = lightboxGallery.isConnected ? lightboxGallery : gradioApp().getElementById(lightboxGallery.id);
    const focusedResult = lightboxSource?.isConnected && lightboxSource !== document.body
        ? lightboxSource
        : gallery?.querySelector("button.media-button") ?? selected_gallery_button(gallery ?? null);
    lightboxSource = lightboxGallery = lightboxFocus = null;
    modal.style.display = "none";
    focusedResult?.focus();
}

function lightboxSaveButton() {
    if (lightboxIsLive || !lightboxGallery || !["txt2img_gallery", "img2img_gallery"].includes(lightboxGallery.id)) return null;
    return gradioApp().getElementById("save_" + lightboxGallery.id.slice(0, -"_gallery".length));
}

function showModal(source, gallery) {
    const modalImage = document.getElementById("modalImage");
    const modal = document.getElementById("lightboxModal");
    if (!modalImage || !modal) return false;
    lightboxGallery = gallery;
    lightboxSource = source.closest("button") ?? gradioApp().activeElement ?? document.activeElement;
    updateLivePreviewToggle();
    setLightboxImage(source, source.matches(".livePreview > img"));
    modalZoomSet(modalImage, opts.js_modal_lightbox_initially_zoomed);
    modal.style.display = "flex";
    modal.querySelector(".modalClose").focus();
    return true;
}

function setLightboxImage(source, isLive = lightboxIsLive) {
    const src = source?.currentSrc || source?.src;
    if (!src) return;
    lightboxIsLive = isLive;
    const modalImage = document.getElementById("modalImage");
    const modal = document.getElementById("lightboxModal");
    const save = document.getElementById("modal_save");
    const hideSave = !lightboxSaveButton();
    if (save.hidden !== hideSave) {
        if (hideSave && document.activeElement === save) modal.querySelector(".modalClose").focus();
        save.hidden = hideSave;
    }
    if (modalImage.src !== src) modalImage.src = src;
    if (modalImage.style.display === "none") {
        modal.style.setProperty("background-image", `url("${src}")`);
    }
}

function updateOnBackgroundChange() {
    if (!lightboxGallery?.isConnected) return;
    if (opts.js_live_preview_in_modal_lightbox) {
        const live = lightboxGallery.querySelector(".livePreview > img:last-child");
        if (live) {
            setLightboxImage(live, true);
            return;
        }
    } else if (lightboxIsLive) {
        return;
    }
    setLightboxImage(selected_gallery_button(lightboxGallery)?.querySelector("img"), false);
}

function modalImageSwitch(offset) {
    if (!lightboxGallery?.isConnected) return;
    const buttons = all_gallery_buttons(lightboxGallery).filter(button => button.querySelector("img"));
    if (buttons.length < 2) return;
    const current = buttons.indexOf(selected_gallery_button(lightboxGallery));
    const index = current < 0 ? (offset > 0 ? 0 : buttons.length - 1) : (current + offset + buttons.length) % buttons.length;
    const nextButton = buttons[index];
    nextButton.click();
    setLightboxImage(nextButton.querySelector("img"), false);
}

function saveImage() {
    lightboxSaveButton()?.click();
}

function modalSaveImage(event) {
    saveImage();
    event.stopPropagation();
}

function modalNextImage(event) {
    modalImageSwitch(1);
    event?.stopPropagation?.();
}

function modalPrevImage(event) {
    modalImageSwitch(-1);
    event?.stopPropagation?.();
}

function modalKeyHandler(event) {
    // Handle the key before Gradio's gallery, even while it is restoring
    // thumbnail focus after a selection.
    if (!lightboxGallery || event.altKey || event.ctrlKey || event.metaKey) return;
    switch (event.key) {
        case "Tab": {
            const modal = document.getElementById("lightboxModal");
            const buttons = Array.from(modal.querySelectorAll("button:not([hidden])"));
            const current = buttons.indexOf(document.activeElement);
            const next = event.shiftKey ? (current <= 0 ? buttons.length - 1 : current - 1) : (current + 1) % buttons.length;
            buttons[next].focus();
            break;
        }
        case "s":
            saveImage();
            break;
        case "ArrowLeft":
            modalPrevImage(event);
            break;
        case "ArrowRight":
            modalNextImage(event);
            break;
        case "Escape":
            closeModal();
            break;
        default:
            return;
    }
    event.preventDefault();
    event.stopPropagation();
}

document.addEventListener("keydown", modalKeyHandler, true);

document.addEventListener("focusin", event => {
    if (!lightboxGallery) return;
    const modal = document.getElementById("lightboxModal");
    if (modal.contains(event.target)) {
        lightboxFocus = event.target;
    } else {
        // Gradio can focus a thumbnail after navigation updates the gallery.
        (lightboxFocus ?? modal.querySelector(".modalClose")).focus();
    }
}, true);

function lightboxImageFromEvent(event) {
    const target = event.composedPath()[0];
    return target.closest?.('img[data-testid="detailed-image"], .livePreview > img')
        ?? target.closest?.("button.media-button")?.querySelector('img[data-testid="detailed-image"]');
}

// Gradio swaps the preview node during updates; a delegated click works for
// newly mounted results and prevents the native preview from changing index.
document.addEventListener("click", event => {
    if (!opts.js_modal_lightbox || event.button !== 0) return;
    const image = lightboxImageFromEvent(event);
    const gallery = image?.closest(".gradio-gallery");
    if (!gallery || !(image.currentSrc || image.src) || !showModal(image, gallery)) return;
    event.preventDefault();
    event.stopPropagation();
}, true);

document.addEventListener("auxclick", event => {
    if (event.button !== 1) return;
    const image = lightboxImageFromEvent(event);
    const src = image?.currentSrc || image?.src;
    if (!src || !image.closest(".gradio-gallery")) return;
    event.preventDefault();
    window.open(src, "_blank", "noopener");
}, true);

function modalZoomSet(modalImage, enable) {
    if (modalImage) modalImage.classList.toggle("modalImageFullscreen", !!enable);
}

function modalZoomToggle(event) {
    const modalImage = document.getElementById("modalImage");
    modalZoomSet(modalImage, !modalImage.classList.contains("modalImageFullscreen"));
    event.stopPropagation();
}

function updateLivePreviewToggle() {
    const toggle = document.getElementById("modal_toggle_live_preview");
    const follow = !!opts.js_live_preview_in_modal_lightbox;
    toggle.innerHTML = follow ? "&#x1F5C7;" : "&#x1F5C6;";
    toggle.setAttribute("aria-pressed", follow);
}

function modalLivePreviewToggle(event) {
    opts.js_live_preview_in_modal_lightbox = !opts.js_live_preview_in_modal_lightbox;
    updateLivePreviewToggle();
    updateOnBackgroundChange();
    event.stopPropagation();
}

function modalTileImageToggle(event) {
    const modalImage = document.getElementById("modalImage");
    const modal = document.getElementById("lightboxModal");
    const isTiling = modalImage.style.display === "none";
    if (isTiling) {
        modalImage.style.display = "block";
        modal.style.setProperty("background-image", "none");
    } else {
        modalImage.style.display = "none";
        setLightboxImage(modalImage);
    }

    event.stopPropagation();
}

onAfterUiUpdate(updateOnBackgroundChange);

function createLightboxButton(className, label, symbol, onClick) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.title = label;
    button.setAttribute("aria-label", label);
    button.innerHTML = symbol;
    button.addEventListener("click", onClick);
    return button;
}

document.addEventListener("DOMContentLoaded", function () {
    const modal = document.createElement("div");
    modal.onclick = closeModal;
    modal.id = "lightboxModal";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.setAttribute("aria-label", "Image viewer");

    const modalControls = document.createElement("div");
    modalControls.className = "modalControls gradio-container";
    modal.append(modalControls);

    modalControls.appendChild(createLightboxButton("modalZoom cursor", "Toggle zoomed view", "&#10529;", modalZoomToggle));
    modalControls.appendChild(createLightboxButton("modalTileImage cursor", "Preview tiling", "&#8862;", modalTileImageToggle));

    const modalSave = createLightboxButton("modalSave cursor", "Save Image(s)", "&#x1F5AB;", modalSaveImage);
    modalSave.id = "modal_save";
    modalControls.appendChild(modalSave);

    const modalToggleLivePreview = createLightboxButton("modalToggleLivePreview cursor", "Toggle live preview", "&#x1F5C6;", modalLivePreviewToggle);
    modalToggleLivePreview.id = "modal_toggle_live_preview";
    modalControls.appendChild(modalToggleLivePreview);

    modalControls.appendChild(createLightboxButton("modalClose cursor", "Close image viewer", "&times;", closeModal));

    const modalImage = document.createElement("img");
    modalImage.id = "modalImage";
    modalImage.alt = "Gallery image";
    modalImage.onclick = closeModal;
    modal.appendChild(modalImage);

    modal.appendChild(createLightboxButton("modalPrev", "Previous image", "&#10094;", modalPrevImage));
    modal.appendChild(createLightboxButton("modalNext", "Next image", "&#10095;", modalNextImage));

    document.body.appendChild(modal);
});
