const settingsNavigation = new WeakMap();

function activateCurrentSettingsPanel() {
    const app = gradioApp();
    const settings = app.getElementById("settings");
    const tabs = get_uiTabList("settings_tabs");
    if (!settings || !tabs) return;

    const active = tabs.querySelector('button[role="tab"][aria-selected="true"]');
    const panelId = active?.id.replace(/-button$/, "").replace(/^settings_/, "column_settings_");
    const activeSection = panelId ? document.getElementById(panelId) : null;
    for (const section of settings.querySelectorAll(".settings-section")) {
        section.classList.toggle("settings-section-active", section === activeSection);
        section.style.display = section === activeSection ? "block" : "none";
    }
}

onAfterUiUpdate(function () {
    const app = gradioApp();
    const settings = app.getElementById("settings");
    const search = app.querySelector("#settings_search input, #settings_search textarea");
    const showAll = app.getElementById("settings_show_all_pages");
    const tabs = get_uiTabList("settings_tabs");
    if (!settings || !search || !showAll || !tabs) return;

    if (settingsNavigation.has(tabs)) {
        settingsNavigation.get(tabs)();
        return;
    }

    let sections = Array.from(settings.querySelectorAll(".settings-section"));
    const panelFor = tab => {
        if (!tab) return null;
        const panelId = tab.id.replace(/-button$/, "").replace(/^settings_/, "column_settings_");
        return document.getElementById(panelId) ?? app.getElementById(panelId);
    };
    let selected;

    function filterSettings(query, showAllPages) {
        for (const section of sections) {
            for (const field of section.children) {
                field.classList.toggle("settings-search-miss", !field.textContent.toLowerCase().includes(query));
            }
        }
        settings.classList.toggle("settings-show-all", showAllPages);
    }

    function resetSearch() {
        if (search.value !== "") {
            search.value = "";
            updateInput(search);
        }
        clearTimeout(onEditTimers.settingsSearch);
    }

    function selectTab(force = false) {
        const active = tabs.querySelector('button[role="tab"][aria-selected="true"]');
        const tabChanged = active !== selected;
        const currentSections = Array.from(settings.querySelectorAll(".settings-section"));
        const sectionsChanged = currentSections.length !== sections.length || currentSections.some((section, index) => section !== sections[index]);
        if (!force && !tabChanged && !sectionsChanged) return;

        if (tabChanged || force) {
            selected = active;
            resetSearch();
        }
        sections = currentSections;
        const query = search.value.trim().toLowerCase();
        const showAllPages = Boolean(query) || (!tabChanged && !force && settings.classList.contains("settings-show-all"));
        filterSettings(query, showAllPages);
        const activeSection = panelFor(active);
        for (const section of sections) {
            section.classList.toggle("settings-section-active", section === activeSection);
            section.style.display = showAllPages || section === activeSection ? "block" : "none";
        }
    }

    for (const tab of tabs.querySelectorAll('button[role="tab"]')) {
        const section = panelFor(tab);
        if (!section) continue;
        tab.setAttribute("aria-controls", section.id);
        section.setAttribute("role", "tabpanel");
        section.setAttribute("aria-labelledby", tab.id);
    }

    showAll.addEventListener("click", () => {
        resetSearch();
        filterSettings("", true);
        for (const section of sections) section.style.display = "block";
    });

    tabs.addEventListener("click", event => {
        if (event.target.closest('button[role="tab"]') === selected) selectTab(true);
    });

    settingsNavigation.set(tabs, selectTab);
    const settingsObserver = new MutationObserver(() => selectTab());
    settingsObserver.observe(settings, {childList: true, subtree: true});
    selectTab(true);
    activateCurrentSettingsPanel();
});

onUiTabChange(() => setTimeout(activateCurrentSettingsPanel, 0));

document.addEventListener("click", event => {
    if (event.target.closest("#tab_settings-button")) {
        setTimeout(activateCurrentSettingsPanel, 0);
    }
});

const settingsMountObserver = new MutationObserver(() => {
    if (get_uiCurrentTab()?.id === "tab_settings-button") activateCurrentSettingsPanel();
    bindSettingsSearchControls();
});
settingsMountObserver.observe(gradioApp(), {childList: true, subtree: true});

function bindSettingsSearchControls() {
    const app = gradioApp();
    const settings = app.getElementById("settings");
    const search = app.querySelector("#settings_search input, #settings_search textarea");
    const showAll = app.getElementById("settings_show_all_pages");
    if (!settings || !search || !showAll || search.dataset.settingsSearchBound) return;

    const render = (query, showAllPages) => {
        const sections = Array.from(settings.querySelectorAll(".settings-section"));
        for (const section of sections) {
            for (const field of section.children) {
                field.classList.toggle("settings-search-miss", !field.textContent.toLowerCase().includes(query));
            }
        }
        settings.classList.toggle("settings-show-all", showAllPages);
        const tabs = get_uiTabList("settings_tabs");
        const active = tabs?.querySelector('button[role="tab"][aria-selected="true"]');
        const panelId = active?.id.replace(/-button$/, "").replace(/^settings_/, "column_settings_");
        const activeSection = panelId ? document.getElementById(panelId) : null;
        for (const section of sections) {
            section.style.display = showAllPages || section === activeSection ? "block" : "none";
        }
    };

    search.dataset.settingsSearchBound = "1";
    search.addEventListener("input", () => {
        clearTimeout(onEditTimers.settingsSearch);
        onEditTimers.settingsSearch = setTimeout(() => render(search.value.trim().toLowerCase(), Boolean(search.value.trim())), 250);
    });
    showAll.addEventListener("click", () => {
        search.value = "";
        render("", true);
    });
}

onAfterUiUpdate(bindSettingsSearchControls);

document.addEventListener("input", event => {
    const search = event.target.closest?.("#settings_search input, #settings_search textarea");
    if (!search) return;

    const settings = gradioApp().getElementById("settings");
    if (!settings) return;

    const query = search.value.trim().toLowerCase();
    const sections = Array.from(settings.querySelectorAll(".settings-section"));
    for (const section of sections) {
        for (const field of section.children) {
            field.classList.toggle("settings-search-miss", !field.textContent.toLowerCase().includes(query));
        }
    }
    settings.classList.toggle("settings-show-all", Boolean(query));
    const active = get_uiTabList("settings_tabs")?.querySelector('button[role="tab"][aria-selected="true"]');
    const panelId = active?.id.replace(/-button$/, "").replace(/^settings_/, "column_settings_");
    const activeSection = panelId ? document.getElementById(panelId) : null;
    for (const section of sections) section.style.display = query || section === activeSection ? "block" : "none";
});

document.addEventListener("click", event => {
    const showAll = event.target.closest?.("#settings_show_all_pages button, #settings_show_all_pages");
    if (!showAll) return;

    const settings = gradioApp().getElementById("settings");
    const search = gradioApp().querySelector("#settings_search input, #settings_search textarea");
    if (!settings || !search) return;

    search.value = "";
    settings.classList.add("settings-show-all");
    for (const section of settings.querySelectorAll(".settings-section")) section.style.display = "block";
});

function addSettingsCategories() {
    const tablist = get_uiTabList("settings_tabs");
    if (!tablist || !opts._categories || tablist.querySelector(".settings-category")) return;

    const sectionMap = {};
    get_uiTabButtons("settings_tabs").forEach(button => {
        sectionMap[button.textContent.trim()] = button;
    });

    opts._categories.forEach(([sectionName, categoryName]) => {
        const section = localization[sectionName] ?? sectionName;
        const category = localization[categoryName] ?? categoryName;
        const sectionElement = sectionMap[section];
        if (!sectionElement) return;

        const heading = document.createElement("span");
        heading.textContent = category;
        heading.className = "settings-category";
        sectionElement.parentElement.insertBefore(heading, sectionElement);
    });
}

onOptionsChanged(addSettingsCategories);
onAfterUiUpdate(addSettingsCategories);
