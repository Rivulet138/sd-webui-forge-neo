// various hints and extra info for the settings tab

const settingsHintLabels = new WeakSet();

function addSettingsHints() {
    const { _comments_before: before, _comments_after: after } = opts;
    if (!before || !after) return;

    for (const component of gradioApp().querySelectorAll("#settings [id^=setting_]")) {
        const name = component.id.slice(8);
        if (!before[name] && !after[name]) continue;

        const label = component.querySelector('[data-testid="block-info"], label > .label-text');
        if (!label || settingsHintLabels.has(label)) continue;

        // Gradio can place a comment or an info control before the label text.
        const labelText = Array.from(label.childNodes).find((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
        if (!labelText) continue;
        settingsHintLabels.add(label);

        if (before[name]) {
            const comment = document.createElement("div");
            comment.className = "settings-comment";
            comment.innerHTML = before[name];
            labelText.before(comment, "\xa0");
        }
        if (after[name]) {
            const comment = document.createElement("div");
            comment.className = "settings-comment";
            comment.innerHTML = after[name];
            labelText.after("\xa0", comment);
        }
    }
}

onOptionsChanged(addSettingsHints);
// Settings sections may mount only after they are first opened.
onAfterUiUpdate(addSettingsHints);

function settingsHintsShowQuicksettings() {
    requestGet("./internal/quicksettings-hint", {}, function (data) {
        let table = document.createElement("table");
        table.className = "popup-table";

        data.forEach(function (obj) {
            let tr = document.createElement("tr");
            let td = document.createElement("td");
            td.textContent = obj.name;
            tr.appendChild(td);

            td = document.createElement("td");
            td.textContent = obj.label;
            tr.appendChild(td);

            table.appendChild(tr);
        });

        popup(table);
    });
}
