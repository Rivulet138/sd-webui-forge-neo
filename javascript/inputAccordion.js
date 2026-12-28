function inputAccordionChecked(id, checked) {
    const accordion = gradioApp().getElementById(id);
    if (!accordion) return;
    setupAccordion(accordion);
    if (accordion.visibleCheckbox?.checked !== checked) {
        accordion.setEnabled?.(checked);
    }
}

function setupAccordion(accordion) {
    if (accordion.visibleCheckbox) return;
    const header = accordion.querySelector(":scope > button.label-wrap");
    const bridge = gradioApp().querySelector("#" + CSS.escape(accordion.id) + "-checkbox input");
    if (!header || !bridge) return;

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.id = accordion.id + "-visible-checkbox";
    checkbox.className = "input-accordion-checkbox";
    checkbox.disabled = bridge.disabled;
    checkbox.checked = bridge.checked;
    checkbox.setAttribute("aria-label", header.textContent.replace(/▼\s*$/, "").trim());
    // Keep the checkbox outside the Gradio button so the keyboard and pointer
    // can operate each control independently, even while the body is unmounted.
    header.before(checkbox);
    accordion.visibleCheckbox = checkbox;

    const isOpen = () => header.classList.contains("open");
    const updateLayout = () => accordion.classList.toggle("input-accordion-open", isOpen());
    new MutationObserver(updateLayout).observe(header, {attributes: true, attributeFilter: ["class"]});
    updateLayout();

    accordion.setEnabled = checked => {
        checkbox.checked = checked;
        if (checked && !isOpen()) header.click();
    };

    checkbox.addEventListener("change", () => {
        accordion.setEnabled(checkbox.checked);
        if (bridge.checked !== checkbox.checked) bridge.click();
    });
}

onUiLoaded(() => gradioApp().querySelectorAll(".input-accordion").forEach(setupAccordion));

onUiUpdate(records => {
    const candidates = new Set();
    const selector = '.input-accordion, .gradio-checkbox[id$="-checkbox"]';
    const remember = element => {
        const accordion = element?.matches(".input-accordion")
            ? element
            : element && gradioApp().getElementById(element.id.slice(0, -"-checkbox".length));
        if (accordion) candidates.add(accordion);
    };
    for (const {target, addedNodes} of records) {
        if (!addedNodes.length) continue;
        remember(target.closest?.(selector));
        for (const node of addedNodes) {
            if (node.nodeType !== 1) continue;
            if (node.matches(selector)) remember(node);
            node.querySelectorAll(selector).forEach(remember);
        }
    }
    candidates.forEach(setupAccordion);
});
