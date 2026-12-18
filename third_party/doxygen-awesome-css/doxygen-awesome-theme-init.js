const darkModeToggle = DoxygenAwesomeDarkModeToggle;
const themePreferenceKey = "lighter-docs-color-mode";

Object.defineProperty(darkModeToggle, "userPreference", {
    configurable: true,
    get() {
        return localStorage.getItem(themePreferenceKey) !== "light";
    },
    set(enabled) {
        localStorage.setItem(themePreferenceKey, enabled ? "dark" : "light");
        darkModeToggle.darkModeEnabled = enabled;
        darkModeToggle.onUserPreferenceChanged();
    },
});

darkModeToggle.enableDarkMode(darkModeToggle.userPreference);
darkModeToggle.init();
