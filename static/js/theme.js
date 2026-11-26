/* Loaded synchronously in <head>: applies the saved (or system) theme before the first paint. */
(function () {
  "use strict";
  var root = document.documentElement;
  var STORAGE_KEY = "medrec-theme";
  var media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  root.classList.add("js");

  function readStored() {
    try {
      var value = window.localStorage.getItem(STORAGE_KEY);
      return value === "dark" || value === "light" ? value : null;
    } catch (e) {
      return null;
    }
  }

  function store(value) {
    try {
      window.localStorage.setItem(STORAGE_KEY, value);
    } catch (e) {
      /* storage may be unavailable (private mode); the theme still applies for this page */
    }
  }

  function systemTheme() {
    return media && media.matches ? "dark" : "light";
  }

  function apply(theme) {
    root.setAttribute("data-theme", theme);
  }

  // ?theme=dark|light lets a demo link open in a specific theme.
  try {
    var requested = new URLSearchParams(window.location.search).get("theme");
    if (requested === "dark" || requested === "light") {
      store(requested);
    }
  } catch (e) {
    /* URLSearchParams unsupported: ignore */
  }

  apply(readStored() || systemTheme());

  if (media && media.addEventListener) {
    media.addEventListener("change", function () {
      if (!readStored()) {
        apply(systemTheme());
      }
    });
  }

  window.MedTheme = {
    current: function () {
      return root.getAttribute("data-theme") || "light";
    },
    toggle: function () {
      var next = this.current() === "dark" ? "light" : "dark";
      root.classList.add("theme-transition");
      apply(next);
      store(next);
      window.setTimeout(function () {
        root.classList.remove("theme-transition");
      }, 400);
      return next;
    }
  };
})();
