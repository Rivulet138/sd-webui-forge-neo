(function () {
    function isMobile(app) {
        for (const tab of ["txt2img", "img2img"]) {
            const imageTab = app.getElementById(tab + "_results");
            if (imageTab && imageTab.offsetParent && imageTab.offsetLeft === 0) {
                return true;
            }
        }

        return false;
    }

    function reportWindowSize() {
        const app = gradioApp();

        // not applicable for compact prompt layout
        if (app.querySelector(".toprow-compact-tools")) return;

        const currentlyMobile = isMobile(app);

        for (const tab of ["txt2img", "img2img"]) {
            const button = app.getElementById(tab + "_generate_box");
            const results = app.getElementById(tab + "_results");
            const actions = app.getElementById(tab + "_actions_column");
            if (!button || !results || !actions) continue;

            const target = currentlyMobile ? results : actions;
            if (button.parentElement !== target) {
                target.insertBefore(button, target.firstElementChild);
            }
            results.classList.toggle("mobile", currentlyMobile);
        }
    }

    window.addEventListener("resize", reportWindowSize);

    onUiLoaded(reportWindowSize);
    onAfterUiUpdate(reportWindowSize);
})();
