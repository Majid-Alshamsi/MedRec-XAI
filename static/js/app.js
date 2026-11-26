/* Shared behaviour: navigation, theme toggle, toasts and a CSRF-aware JSON helper. */
(function () {
  "use strict";
  var doc = document;
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- Navigation ------------------------------------------------------ */
  var nav = doc.querySelector("[data-nav]");
  var navToggle = doc.querySelector("[data-nav-toggle]");
  var menu = doc.getElementById("site-menu");

  function onScroll() {
    if (nav) {
      nav.classList.toggle("is-scrolled", window.scrollY > 8);
    }
  }
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  function setMenu(open) {
    if (!nav || !navToggle) {
      return;
    }
    nav.classList.toggle("is-open", open);
    navToggle.setAttribute("aria-expanded", String(open));
    navToggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  }

  if (nav && navToggle) {
    navToggle.addEventListener("click", function () {
      var open = !nav.classList.contains("is-open");
      setMenu(open);
      if (open && menu) {
        var first = menu.querySelector("a");
        if (first) {
          first.focus();
        }
      }
    });
    doc.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && nav.classList.contains("is-open")) {
        setMenu(false);
        navToggle.focus();
      }
    });
    doc.addEventListener("click", function (event) {
      if (nav.classList.contains("is-open") && !nav.contains(event.target)) {
        setMenu(false);
      }
    });
    if (window.matchMedia) {
      var desktop = window.matchMedia("(min-width: 961px)");
      var closeOnDesktop = function (e) {
        if (e.matches) {
          setMenu(false);
        }
      };
      if (desktop.addEventListener) {
        desktop.addEventListener("change", closeOnDesktop);
      }
    }
  }

  /* ---- Theme toggle ---------------------------------------------------- */
  var themeButton = doc.querySelector("[data-theme-toggle]");

  function syncThemeButton() {
    if (!themeButton || !window.MedTheme) {
      return;
    }
    var dark = window.MedTheme.current() === "dark";
    themeButton.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    themeButton.setAttribute("aria-pressed", String(dark));
  }

  if (themeButton && window.MedTheme) {
    syncThemeButton();
    themeButton.addEventListener("click", function () {
      window.MedTheme.toggle();
      syncThemeButton();
    });
  }

  /* ---- Toasts ---------------------------------------------------------- */
  var toastRegion = doc.querySelector("[data-toast-region]");
  var iconTemplates = doc.getElementById("toast-icons");

  function dismissToast(element) {
    if (!element || element.classList.contains("is-leaving")) {
      return;
    }
    element.classList.add("is-leaving");
    window.setTimeout(function () {
      if (element.parentNode) {
        element.parentNode.removeChild(element);
      }
    }, reduceMotion ? 0 : 300);
  }

  function wireToast(element, timeout) {
    var close = element.querySelector(".toast__close");
    if (close) {
      close.addEventListener("click", function () {
        dismissToast(element);
      });
    }
    window.setTimeout(function () {
      dismissToast(element);
    }, timeout || 5000);
  }

  function toast(message, kind, timeout) {
    if (!toastRegion) {
      return;
    }
    kind = kind || "info";
    var element = doc.createElement("div");
    element.className = "toast toast--" + kind;
    element.setAttribute("role", kind === "error" ? "alert" : "status");
    if (iconTemplates) {
      var icon = iconTemplates.content.querySelector('[data-kind="' + kind + '"]');
      if (icon) {
        element.appendChild(icon.cloneNode(true));
      }
    }
    var body = doc.createElement("div");
    body.className = "toast__body";
    body.textContent = message;
    element.appendChild(body);
    var close = doc.createElement("button");
    close.type = "button";
    close.className = "toast__close";
    close.setAttribute("aria-label", "Dismiss notification");
    close.textContent = "×";
    element.appendChild(close);
    toastRegion.appendChild(element);
    wireToast(element, timeout);
  }

  doc.querySelectorAll("[data-toast-region] .toast").forEach(function (element) {
    wireToast(element, 6500);
  });

  /* ---- JSON helper ----------------------------------------------------- */
  function csrfToken() {
    var meta = doc.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  function postJSON(url, payload, timeoutMs) {
    var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    var timer = controller
      ? window.setTimeout(function () {
          controller.abort();
        }, timeoutMs || 30000)
      : null;
    return fetch(url, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "X-CSRFToken": csrfToken()
      },
      body: JSON.stringify(payload || {}),
      signal: controller ? controller.signal : undefined
    })
      .then(function (response) {
        return response
          .json()
          .catch(function () {
            return {};
          })
          .then(function (data) {
            data.httpStatus = response.status;
            return data;
          });
      })
      .finally(function () {
        if (timer) {
          window.clearTimeout(timer);
        }
      });
  }

  window.MedUI = {
    toast: toast,
    postJSON: postJSON,
    reduceMotion: reduceMotion
  };
})();
