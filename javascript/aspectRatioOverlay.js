(function () {
    const imageSelectors = [
        "#img2img_image .forge-image-container img",
        "#img2img_sketch .forge-image-container img",
        "#img2maskimg .forge-image-container img",
        "#inpaint_sketch .forge-image-container img",
        "#img_inpaint_base [data-testid=image] img",
    ];
    let preview;
    let previewImage;
    let hideTimeout;

    function hidePreview() {
        clearTimeout(hideTimeout);
        previewImage = null;
        if (preview) preview.style.display = "none";
    }

    function getVisibleTab() {
        const tab = gradioApp().querySelector("#tab_img2img");
        return tab?.getClientRects().length && getComputedStyle(tab).visibility === "visible" ? tab : null;
    }

    function getActiveImage(tab) {
        if (!tab) return null;
        const selector = imageSelectors[get_tab_index("mode_img2img")];
        return selector ? tab.querySelector(selector) : null;
    }

    function readDimension(tab, id, input, component) {
        if (component.id === id) return Number(input.value);
        const control = tab.querySelector("#" + id);
        const field = control?.querySelector('input[type="number"]') ?? control?.querySelector('input[type="range"]');
        return Number(field?.value);
    }

    function showPreview({ target }) {
        if (!target.matches?.('input[type="number"], input[type="range"]')) return;
        const component = target.closest("#img2img_width, #img2img_height");
        if (!component) return;

        const tab = getVisibleTab();
        const image = getActiveImage(tab);
        if (!tab?.contains(target) || !image?.naturalWidth || !image.naturalHeight) {
            hidePreview();
            return;
        }

        const width = readDimension(tab, "img2img_width", target, component);
        const height = readDimension(tab, "img2img_height", target, component);
        const rect = image.getBoundingClientRect();
        const { visibility, objectFit } = getComputedStyle(image);
        if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0 ||
            !rect.width || !rect.height || visibility !== "visible") {
            hidePreview();
            return;
        }

        let imageWidth = rect.width;
        let imageHeight = rect.height;
        // Gradio's upload preview centers the image inside a potentially letterboxed element.
        if (objectFit === "contain" || objectFit === "scale-down") {
            const containScale = Math.min(rect.width / image.naturalWidth, rect.height / image.naturalHeight);
            const scale = objectFit === "scale-down" ? Math.min(1, containScale) : containScale;
            imageWidth = image.naturalWidth * scale;
            imageHeight = image.naturalHeight * scale;
        }

        const scale = Math.min(imageWidth / width, imageHeight / height);
        const frameWidth = width * scale;
        const frameHeight = height * scale;
        if (!preview?.isConnected) {
            preview = document.createElement("div");
            preview.id = "imageARPreview";
            gradioApp().appendChild(preview);
        }
        preview.style.width = frameWidth + "px";
        preview.style.height = frameHeight + "px";
        preview.style.left = rect.left + window.scrollX + (rect.width - frameWidth) / 2 + "px";
        preview.style.top = rect.top + window.scrollY + (rect.height - frameHeight) / 2 + "px";
        preview.style.display = "block";
        previewImage = image;

        clearTimeout(hideTimeout);
        hideTimeout = setTimeout(hidePreview, 2000);
    }

    onUiLoaded(() => gradioApp().addEventListener("input", showPreview));
    onUiUpdate(() => {
        if (previewImage && getActiveImage(getVisibleTab()) !== previewImage) hidePreview();
    });
})();
