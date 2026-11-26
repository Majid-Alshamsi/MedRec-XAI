/* Optional AI assistance: review focus, automatic explanations, coverage guidance, simplified
   dataset wording and the Ask MedRec AI chat. Loaded only when AI assistance is configured.
   Generated text is always inserted with textContent, never as HTML. */
(function () {
  "use strict";
  var ui = window.MedUI;
  var doc = document;
  if (!ui || !ui.postJSON) {
    return;
  }
  var TIMEOUT_MS = 60000;
  var GENERIC_ERROR = "AI assistance is unavailable right now. Everything else on this page still works.";

  function el(tag, className, text) {
    var node = doc.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function empty(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function paragraphs(parent, text) {
    String(text || "")
      .split(/\n+/)
      .filter(function (part) {
        return part.trim();
      })
      .forEach(function (part) {
        parent.appendChild(el("p", null, part));
      });
  }

  function skeleton() {
    var box = el("div", "skeleton");
    box.setAttribute("aria-hidden", "true");
    for (var i = 0; i < 4; i += 1) {
      box.appendChild(el("div", "skeleton__line"));
    }
    return box;
  }

  function failed(data) {
    return !data || data.httpStatus >= 400;
  }

  /* ---- Review step: bring the confirmation area into view -------------------------------- */
  var review = doc.querySelector("[data-ai-review]");
  if (review) {
    var heading = review.querySelector("[tabindex='-1']");
    review.scrollIntoView({ block: "start", behavior: ui.reduceMotion ? "auto" : "smooth" });
    if (heading) {
      heading.focus({ preventScroll: true });
    }
  }

  /* ---- Automatic explanation / guidance cards --------------------------------------------- */
  function renderSections(output, sections) {
    empty(output);
    sections.forEach(function (section) {
      var block = el("div", "ai-section");
      block.appendChild(el("h3", "ai-section__title", section.title));
      paragraphs(block, section.text);
      output.appendChild(block);
    });
  }

  function renderMeta(meta, data) {
    empty(meta);
    var isAI = data.source === "ai";
    meta.appendChild(el("span", "badge " + (isAI ? "badge--ai" : "badge--neutral"), isAI ? "AI-assisted" : "Local summary"));
    meta.appendChild(el("span", null, isAI ? data.label + (data.model ? " · " + data.model : "") : data.label));
    if (data.cached) {
      meta.appendChild(el("span", null, "· saved for this result"));
    }
    if (data.notice) {
      meta.appendChild(el("span", "ai-meta__notice", data.notice));
    }
    meta.hidden = false;
  }

  function renderError(output, message) {
    empty(output);
    var box = el("div", "alert alert--warning");
    box.setAttribute("role", "status");
    var body = el("div", "alert__body");
    body.appendChild(el("p", null, message || GENERIC_ERROR));
    box.appendChild(body);
    output.appendChild(box);
  }

  function loadExplanation(card, refresh) {
    var output = card.querySelector("[data-ai-output]");
    var meta = card.querySelector("[data-ai-meta]");
    var refreshButton = card.querySelector("[data-ai-refresh]");
    if (!output || card.getAttribute("data-busy") === "true") {
      return;
    }
    card.setAttribute("data-busy", "true");
    output.setAttribute("aria-busy", "true");
    if (refreshButton) {
      refreshButton.disabled = true;
    }
    if (refresh) {
      empty(output);
      output.appendChild(skeleton());
    }
    ui.postJSON(card.getAttribute("data-endpoint"), { context: card.getAttribute("data-context") || "result", refresh: !!refresh }, TIMEOUT_MS)
      .then(function (data) {
        if (failed(data) || !Array.isArray(data.sections) || !data.sections.length) {
          throw new Error(data && data.message ? data.message : GENERIC_ERROR);
        }
        renderSections(output, data.sections);
        if (meta) {
          renderMeta(meta, data);
        }
        if (refreshButton) {
          refreshButton.hidden = false;
          refreshButton.textContent = data.source === "ai" ? "Regenerate" : "Try AI again";
        }
      })
      .catch(function (error) {
        renderError(output, error && error.name !== "AbortError" ? error.message : GENERIC_ERROR);
      })
      .finally(function () {
        card.removeAttribute("data-busy");
        output.setAttribute("aria-busy", "false");
        if (refreshButton) {
          refreshButton.disabled = false;
        }
      });
  }

  doc.querySelectorAll("[data-ai-explain]").forEach(function (card) {
    loadExplanation(card, false);
    var refreshButton = card.querySelector("[data-ai-refresh]");
    if (refreshButton) {
      refreshButton.addEventListener("click", function () {
        loadExplanation(card, true);
      });
    }
  });

  /* ---- Simplified dataset wording --------------------------------------------------------- */
  var simplify = doc.querySelector("[data-ai-simplify]");
  if (simplify) {
    var simplifyButton = simplify.querySelector("[data-simplify-button]");
    var simplifyOutput = simplify.querySelector("[data-simplify-output]");
    var loaded = false;

    var listSection = function (parent, title, items, ordered) {
      if (!items || !items.length) {
        return;
      }
      parent.appendChild(el("h4", "ai-section__title", title));
      var list = el(ordered ? "ol" : "ul", "ai-simple-list");
      items.forEach(function (item) {
        list.appendChild(el("li", null, item));
      });
      parent.appendChild(list);
    };

    var renderSimplified = function (data) {
      var s = data.simplified || {};
      empty(simplifyOutput);
      var head = el("div", "ai-simplify__head");
      head.appendChild(el("h3", "tabs__panel-title", "Simpler wording"));
      head.appendChild(el("span", "badge badge--ai", "AI-assisted"));
      simplifyOutput.appendChild(head);
      simplifyOutput.appendChild(el("p", "text-xs text-subtle",
        "Reworded by AI" + (data.model ? " (" + data.model + ")" : "") + " from the project dataset record for " +
        simplifyOutput.getAttribute("data-condition") + ", which is " + data.review_status +
        ". The original entries in the tabs above are the source; if anything differs, they take priority."));
      if (s.overview) {
        simplifyOutput.appendChild(el("h4", "ai-section__title", "Overview"));
        simplifyOutput.appendChild(el("p", null, s.overview));
      }
      listSection(simplifyOutput, "Diet", s.diet, false);
      listSection(simplifyOutput, "Precautions", s.precautions, true);
      listSection(simplifyOutput, "Workout & lifestyle", s.lifestyle, false);
      if (s.terms && s.terms.length) {
        simplifyOutput.appendChild(el("h4", "ai-section__title", "Words explained"));
        var terms = el("dl", "kv");
        s.terms.forEach(function (term) {
          terms.appendChild(el("dt", null, term.term));
          terms.appendChild(el("dd", null, term.meaning));
        });
        simplifyOutput.appendChild(terms);
      }
      if (data.missing && data.missing.length) {
        simplifyOutput.appendChild(el("p", "text-sm text-muted",
          "Not available in the project dataset, so nothing was written for: " + data.missing.join(", ") + "."));
      }
    };

    simplifyButton.addEventListener("click", function () {
      if (loaded) {
        simplifyOutput.hidden = !simplifyOutput.hidden;
        simplifyButton.textContent = simplifyOutput.hidden ? "Show simpler wording" : "Hide simpler wording";
        return;
      }
      simplifyButton.disabled = true;
      simplifyOutput.hidden = false;
      empty(simplifyOutput);
      simplifyOutput.appendChild(skeleton());
      ui.postJSON(simplify.getAttribute("data-endpoint"), {}, TIMEOUT_MS)
        .then(function (data) {
          if (failed(data) || !data.simplified) {
            throw new Error(data && data.message ? data.message : GENERIC_ERROR);
          }
          renderSimplified(data);
          loaded = true;
          simplifyButton.textContent = "Hide simpler wording";
        })
        .catch(function (error) {
          renderError(simplifyOutput, error && error.name !== "AbortError" ? error.message : GENERIC_ERROR);
        })
        .finally(function () {
          simplifyButton.disabled = false;
        });
    });
  }

  /* ---- Ask MedRec AI ------------------------------------------------------------------------ */
  var chat = doc.querySelector("[data-ai-chat]");
  if (chat) {
    var log = chat.querySelector("[data-chat-log]");
    var form = chat.querySelector("[data-chat-form]");
    var input = chat.querySelector("[data-chat-input]");
    var send = chat.querySelector("[data-chat-send]");
    var status = chat.querySelector("[data-chat-status]");
    var clearButton = chat.querySelector("[data-chat-clear]");
    var busy = false;

    var scrollToEnd = function () {
      log.scrollTop = log.scrollHeight;
    };

    var bubble = function (role, text, metaText, notice) {
      var node = el("div", "bubble bubble--" + role + (notice ? " bubble--notice" : ""));
      if (role === "user") {
        node.appendChild(el("span", "sr-only", "You said: "));
      } else {
        node.appendChild(el("span", "sr-only", "MedRec AI: "));
      }
      paragraphs(node, text);
      if (metaText) {
        node.appendChild(el("div", "bubble__meta", metaText));
      }
      log.appendChild(node);
      scrollToEnd();
      return node;
    };

    var typing = function () {
      var node = el("div", "bubble bubble--assistant");
      node.appendChild(el("span", "sr-only", "MedRec AI is typing"));
      var dots = el("span", "typing-dots");
      dots.setAttribute("aria-hidden", "true");
      for (var i = 0; i < 3; i += 1) {
        dots.appendChild(el("span"));
      }
      node.appendChild(dots);
      log.appendChild(node);
      scrollToEnd();
      return node;
    };

    var setBusy = function (value) {
      busy = value;
      send.disabled = value;
      input.disabled = value;
      chat.setAttribute("aria-busy", String(value));
    };

    var ask = function (raw) {
      var text = String(raw || "").replace(/\s+/g, " ").trim();
      if (busy || !text) {
        return;
      }
      setBusy(true);
      bubble("user", text);
      var indicator = typing();
      status.textContent = "MedRec AI is preparing an answer…";
      ui.postJSON(chat.getAttribute("data-endpoint"), { message: text }, TIMEOUT_MS)
        .then(function (data) {
          indicator.remove();
          if (failed(data) || typeof data.text !== "string") {
            var message = data && data.message ? data.message : GENERIC_ERROR;
            bubble("assistant", message, "Not answered", true);
            status.textContent = message;
            return;
          }
          var metaText = data.source === "local"
            ? "Safety guidance · written in advance, not AI-generated"
            : "AI-generated" + (data.topics && data.topics.length ? " · based on: " + data.topics.join(", ") : "");
          bubble("assistant", data.text, metaText, !!data.notice);
          status.textContent = data.remaining === 1 ? "1 question left in this conversation." : data.remaining + " questions left in this conversation.";
        })
        .catch(function () {
          indicator.remove();
          bubble("assistant", GENERIC_ERROR, "Not answered", true);
          status.textContent = GENERIC_ERROR;
        })
        .finally(function () {
          setBusy(false);
          input.focus();
        });
    };

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var text = input.value;
      if (!text.trim()) {
        status.textContent = "Type a question first.";
        input.focus();
        return;
      }
      input.value = "";
      ask(text);
    });

    chat.querySelectorAll("[data-question]").forEach(function (button) {
      button.addEventListener("click", function () {
        ask(button.textContent);
      });
    });

    chat.addEventListener("toggle", function () {
      if (chat.open && !busy) {
        input.focus();
      }
    });

    clearButton.addEventListener("click", function () {
      if (busy) {
        return;
      }
      ui.postJSON(chat.getAttribute("data-clear-endpoint"), {}, TIMEOUT_MS)
        .then(function (data) {
          if (failed(data)) {
            throw new Error(data.message || GENERIC_ERROR);
          }
          empty(log);
          status.textContent = "Conversation cleared. You can ask up to " + data.remaining + " questions.";
        })
        .catch(function (error) {
          status.textContent = error.message || GENERIC_ERROR;
        });
    });
  }
})();
