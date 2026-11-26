/* Analyze page: character counter, examples, searchable symptom browser and loading state. */
(function () {
  "use strict";
  var form = document.querySelector("[data-analyze-form]");
  if (!form) {
    return;
  }

  var ui = window.MedUI || { toast: function () {} };
  var textarea = form.querySelector("[data-symptom-text]");
  var counter = form.querySelector("[data-char-count]");
  var errorBox = form.querySelector("[data-form-error]");
  var errorText = form.querySelector("[data-form-error-text]");
  var browser = form.querySelector("[data-symptom-browser]");
  var grid = form.querySelector("[data-symptom-grid]");
  var search = form.querySelector("[data-symptom-search]");
  var visibleCount = form.querySelector("[data-visible-count]");
  var selectedList = form.querySelector("[data-selected-list]");
  var selectedEmpty = form.querySelector("[data-selected-empty]");
  var selectedCount = form.querySelector("[data-selected-count]");
  var hiddenInputs = form.querySelector("[data-hidden-inputs]");
  var submitButton = form.querySelector("[data-submit]");
  var card = form.closest("[data-analyze-card]");
  var overlay = card ? card.querySelector("[data-loading]") : null;
  var maxLength = parseInt(textarea.getAttribute("maxlength") || "1000", 10);
  var maxSelected = parseInt(form.getAttribute("data-max-selected") || "40", 10);

  var catalog = [];
  try {
    catalog = JSON.parse(document.getElementById("symptom-catalog").textContent);
  } catch (e) {
    catalog = [];
  }
  var labels = {};
  catalog.forEach(function (item) {
    labels[item.key] = item.label;
  });

  var ICON_CHECK =
    '<svg class="icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>';
  var ICON_X =
    '<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>';

  var selected = [];

  function normalize(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, " ")
      .trim();
  }

  /* ---- Character counter ---------------------------------------------- */
  function updateCounter() {
    var length = textarea.value.length;
    counter.textContent = length.toLocaleString("en-US") + " / " + maxLength.toLocaleString("en-US");
    counter.classList.toggle("is-near", length > maxLength * 0.9 && length <= maxLength);
    counter.classList.toggle("is-over", length > maxLength);
  }
  textarea.addEventListener("input", function () {
    updateCounter();
    hideError();
  });
  updateCounter();

  /* ---- Errors ---------------------------------------------------------- */
  function showError(message) {
    if (!errorBox) {
      return;
    }
    errorText.textContent = message;
    errorBox.hidden = false;
    form.classList.add("field--error");
  }

  function hideError() {
    if (errorBox && !errorBox.hasAttribute("data-server-error")) {
      errorBox.hidden = true;
    }
    form.classList.remove("field--error");
  }

  /* ---- Selected symptom chips ------------------------------------------ */
  function renderSelected() {
    selectedList.innerHTML = "";
    hiddenInputs.innerHTML = "";
    selected.forEach(function (key) {
      var label = labels[key] || key;
      var item = document.createElement("li");
      var chip = document.createElement("span");
      chip.className = "chip chip--selected chip-enter";
      chip.appendChild(document.createTextNode(label));
      var remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chip__remove";
      remove.setAttribute("aria-label", "Remove " + label);
      remove.innerHTML = ICON_X;
      remove.addEventListener("click", function () {
        setSelected(key, false);
        textarea.focus();
      });
      chip.appendChild(remove);
      item.appendChild(chip);
      selectedList.appendChild(item);

      var input = document.createElement("input");
      input.type = "hidden";
      input.name = "selected_symptoms";
      input.value = key;
      hiddenInputs.appendChild(input);
    });
    selectedEmpty.hidden = selected.length > 0;
    if (selectedCount) {
      selectedCount.textContent = String(selected.length);
    }
    if (grid) {
      grid.querySelectorAll("[data-key]").forEach(function (button) {
        button.setAttribute("aria-pressed", String(selected.indexOf(button.getAttribute("data-key")) !== -1));
      });
    }
  }

  function setSelected(key, on) {
    var index = selected.indexOf(key);
    if (on && index === -1) {
      if (selected.length >= maxSelected) {
        ui.toast("You can select up to " + maxSelected + " symptoms.", "warning");
        return false;
      }
      selected.push(key);
    } else if (!on && index !== -1) {
      selected.splice(index, 1);
    } else {
      return false;
    }
    renderSelected();
    hideError();
    return true;
  }

  /* ---- Symptom browser ------------------------------------------------- */
  if (grid && catalog.length) {
    var fragment = document.createDocumentFragment();
    catalog.forEach(function (item) {
      var li = document.createElement("li");
      li.setAttribute("data-search", normalize(item.label + " " + item.key));
      var button = document.createElement("button");
      button.type = "button";
      button.className = "symptom-option";
      button.setAttribute("data-key", item.key);
      button.setAttribute("aria-pressed", "false");
      button.innerHTML = '<span class="symptom-option__check" aria-hidden="true">' + ICON_CHECK + "</span>";
      button.appendChild(document.createTextNode(item.label));
      button.addEventListener("click", function () {
        var on = button.getAttribute("aria-pressed") !== "true";
        setSelected(item.key, on);
      });
      li.appendChild(button);
      fragment.appendChild(li);
    });
    grid.appendChild(fragment);
  }
  if (browser) {
    browser.hidden = false;
  }

  if (search && grid) {
    search.addEventListener("input", function () {
      var query = normalize(search.value);
      var shown = 0;
      grid.querySelectorAll("li[data-search]").forEach(function (li) {
        var match = !query || li.getAttribute("data-search").indexOf(query) !== -1;
        li.hidden = !match;
        if (match) {
          shown += 1;
        }
      });
      if (visibleCount) {
        visibleCount.textContent = String(shown);
      }
    });
    search.addEventListener("keydown", function (event) {
      if (event.key === "Enter") {
        event.preventDefault();
      }
    });
  }

  /* ---- Examples, suggestions and clear --------------------------------- */
  document.querySelectorAll("[data-example-text]").forEach(function (button) {
    button.addEventListener("click", function () {
      textarea.value = button.getAttribute("data-example-text");
      updateCounter();
      hideError();
      textarea.focus();
      ui.toast("Example inserted: " + button.textContent.trim(), "info", 2500);
    });
  });

  document.querySelectorAll("[data-suggest-key]").forEach(function (button) {
    button.addEventListener("click", function () {
      var key = button.getAttribute("data-suggest-key");
      if (setSelected(key, true)) {
        ui.toast("Added: " + (labels[key] || key), "success", 2500);
      }
      button.setAttribute("aria-pressed", "true");
    });
  });

  document.querySelectorAll("[data-clear]").forEach(function (button) {
    button.addEventListener("click", function () {
      textarea.value = "";
      selected = [];
      renderSelected();
      updateCounter();
      hideError();
      if (errorBox) {
        errorBox.removeAttribute("data-server-error");
        errorBox.hidden = true;
      }
      textarea.focus();
    });
  });

  /* ---- Initial selection (refine / retry) ------------------------------ */
  try {
    JSON.parse(form.getAttribute("data-initial-selected") || "[]").forEach(function (key) {
      if (labels[key] && selected.indexOf(key) === -1) {
        selected.push(key);
      }
    });
  } catch (e) {
    /* ignore malformed initial state */
  }
  renderSelected();

  /* ---- Submit + loading experience ------------------------------------- */
  var loadingTimer = null;

  function startLoading() {
    if (!overlay) {
      return;
    }
    overlay.classList.add("is-active");
    overlay.setAttribute("aria-hidden", "false");
    card.setAttribute("aria-busy", "true");
    var steps = overlay.querySelectorAll("[data-step]");
    var title = overlay.querySelector("[data-loading-title]");
    var index = 0;
    function advance() {
      steps.forEach(function (step, i) {
        step.classList.toggle("is-done", i < index);
        step.classList.toggle("is-active", i === index);
      });
      if (title && steps[index]) {
        title.textContent = steps[index].getAttribute("data-message");
      }
      if (index < steps.length - 1) {
        index += 1;
        loadingTimer = window.setTimeout(advance, ui.reduceMotion ? 900 : 520);
      }
    }
    advance();
  }

  function stopLoading() {
    window.clearTimeout(loadingTimer);
    if (overlay) {
      overlay.classList.remove("is-active");
      overlay.setAttribute("aria-hidden", "true");
    }
    if (card) {
      card.removeAttribute("aria-busy");
    }
    if (submitButton) {
      submitButton.disabled = false;
    }
  }

  form.addEventListener("submit", function (event) {
    var text = textarea.value.trim();
    if (!text && selected.length === 0) {
      event.preventDefault();
      if (errorBox) {
        errorBox.removeAttribute("data-server-error");
      }
      showError("Please describe at least one symptom, or choose one from the symptom list.");
      textarea.focus();
      return;
    }
    if (textarea.value.length > maxLength) {
      event.preventDefault();
      showError("Please shorten your description to " + maxLength.toLocaleString("en-US") + " characters or fewer.");
      textarea.focus();
      return;
    }
    if (submitButton) {
      submitButton.disabled = true;
    }
    startLoading();
  });

  // Restore the form when the page is shown again from the back/forward cache.
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) {
      stopLoading();
    }
  });
})();
