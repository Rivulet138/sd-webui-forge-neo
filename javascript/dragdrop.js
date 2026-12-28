// Gradio owns image uploads. Guard invalid drops before its image component
// clears the current value, and send clipboard images through the same path.
const uploadImageSelector = '[data-testid="image"]';
const promptDropSelector = "#txt2img_prompt, #img2img_prompt";
const promptDropTokens = new WeakMap();
const imageDropTokens = new WeakMap();
const validatedImageDrops = new WeakSet();

function isValidImageList(files) {
    return files?.length === 1 && files[0].type.startsWith("image/");
}

async function canDecodeImage(file) {
    // Leave server-decoded formats like HEIC and TIFF on Gradio's normal path.
    if (!/^image\/(?:apng|avif|bmp|gif|jpeg|png|svg\+xml|webp)$/.test(file.type)) return true;
    const url = URL.createObjectURL(file);
    try {
        const image = new Image();
        image.src = url;
        await image.decode();
        return true;
    } catch {
        return false;
    } finally {
        URL.revokeObjectURL(url);
    }
}

async function forwardImageDrop(field, file) {
    const preview = field.querySelector('img[src]');
    const source = preview?.src;
    const token = {};
    imageDropTokens.set(field, token);
    if (!await canDecodeImage(file) || imageDropTokens.get(field) !== token || field.isConnected === false) return;
    if (field.querySelector('img[src]') !== preview || preview?.src !== source) return;

    const transfer = new DataTransfer();
    transfer.items.add(file);
    const event = new DragEvent("drop", {dataTransfer: transfer, bubbles: true, composed: true, cancelable: true});
    validatedImageDrops.add(event);
    (preview ?? field.querySelector('input[type="file"]') ?? field).dispatchEvent(event);
}

function promptDropUrl(data) {
    const value = data.getData("text/uri-list") || data.getData("text/plain");
    try {
        const url = new URL(value.split(/\r?\n/).find(line => line && !line.startsWith("#")));
        return ["https:", "http:"].includes(url.protocol) ? url : null;
    } catch {
        return null;
    }
}

async function importPromptFile(prompt, file) {
    if (file.type === "text/plain" || /\.txt$/i.test(file.name)) {
        const text = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
        return text.length < 10000 ? text : null;
    }

    if ((file.type && !file.type.startsWith("image/")) || !await canDecodeImage(file)) return;

    // Do not depend on an upload widget being mounted in the current tab.
    const form = new FormData();
    form.append("files", file);
    const upload = await fetch("./gradio_api/upload", {method: "POST", body: form});
    if (!upload.ok) throw new Error("Upload HTTP " + upload.status);
    const [path] = await upload.json();
    if (!path) return;

    const response = await fetch(`./gradio_api/run/${prompt.id}_file`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({data: [{path, orig_name: file.name, meta: {_type: "gradio.FileData"}}]}),
    });
    if (!response.ok) throw new Error("Import HTTP " + response.status);
    return (await response.json()).data[0];
}

document.addEventListener("dragover", (event) => {
    const target = event.composedPath()[0];
    const data = event.dataTransfer;
    if (!data) return;
    if (target.closest?.(uploadImageSelector)) {
        const files = Array.from(data.items).filter(item => item.kind === "file");
        if (files.length !== 1 || (files[0].type && !files[0].type.startsWith("image/"))) {
            event.preventDefault();
            event.stopPropagation();
            data.dropEffect = "none";
        }
        return;
    }
    if (target.closest?.(promptDropSelector) && data.types.some(type => type === "Files" || type === "text/uri-list")) {
        event.preventDefault();
        data.dropEffect = "copy";
    }
}, true);

document.addEventListener("drop", async (event) => {
    const target = event.composedPath()[0];
    const data = event.dataTransfer;
    if (!data) return;

    const field = target.closest?.(uploadImageSelector);
    if (field) {
        if (validatedImageDrops.has(event)) return;
        event.preventDefault();
        event.stopPropagation();
        if (isValidImageList(data.files)) await forwardImageDrop(field, data.files[0]);
        return;
    }

    const prompt = target.closest?.(promptDropSelector);
    if (!prompt) return;
    const url = data.files.length ? null : promptDropUrl(data);
    if (!data.files.length && !url) return;
    event.preventDefault();
    event.stopPropagation();
    if (data.files.length > 1) return;

    const input = prompt.querySelector("textarea");
    if (!input) return;
    const originalText = input.value;
    const token = {};
    promptDropTokens.set(prompt, token);
    let file = data.files[0];
    if (url) {
        try {
            const response = await fetch(url);
            if (!response.ok) throw new Error("HTTP " + response.status);
            const blob = await response.blob();
            if (!blob.type.startsWith("image/")) return;
            file = new File([blob], "image", {type: blob.type});
        } catch (error) {
            console.warn("Could not import prompt image:", error);
            return;
        }
    }

    if (file.size > 32 * 1024 * 1024) return;
    try {
        const value = await importPromptFile(prompt, file);
        if (input.isConnected === false || input.value !== originalText || typeof value !== "string" || promptDropTokens.get(prompt) !== token) return;
        input.value = value;
        updateInput(input);
    } catch (error) {
        console.warn("Could not read prompt file:", error);
    }
}, true);

window.addEventListener("paste", async (event) => {
    const files = event.clipboardData?.files;
    if (event.defaultPrevented || !isValidImageList(files)) return;

    const target = event.composedPath()[0];
    const explicit = target.closest?.(uploadImageSelector);
    if (!explicit && target.closest?.('input, textarea, [contenteditable="true"]')) return;

    // A focused image field may be replaced explicitly; an unaddressed paste
    // only fills an empty field the user can see and never overwrites a mask.
    const onScreen = field => uiElementIsVisible(field) && uiElementInSight(field);
    const field = explicit
        ? (onScreen(explicit) ? explicit : null)
        : [...gradioApp().querySelectorAll(uploadImageSelector)].find(el => onScreen(el) && !el.querySelector("img"));
    if (!field) return;

    event.preventDefault();
    await forwardImageDrop(field, files[0]);
});
