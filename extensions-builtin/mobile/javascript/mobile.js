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

        // Let Gradio retain ownership of the Generate row across resizes
        // and lazy tab mounts.
        for (const tab of ["txt2img", "img2img"]) {
            const results = app.getElementById(tab + "_results");
            results?.classList.toggle("mobile", currentlyMobile);
        }
    }

    window.addEventListener("resize", reportWindowSize);

    onUiLoaded(reportWindowSize);
    onAfterUiUpdate(reportWindowSize);
})();
