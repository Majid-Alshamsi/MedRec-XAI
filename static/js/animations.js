/* Scroll reveal, count-up statistics and the How-it-works timeline progress line. */
(function () {
  "use strict";
  var root = document.documentElement;
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function formatNumber(value, decimals, prefix, suffix) {
    return (
      prefix +
      value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) +
      suffix
    );
  }

  function countUp(element) {
    if (element.getAttribute("data-counted")) {
      return;
    }
    element.setAttribute("data-counted", "1");
    var target = parseFloat(element.getAttribute("data-target"));
    if (isNaN(target)) {
      return;
    }
    var decimals = parseInt(element.getAttribute("data-decimals") || "0", 10);
    var prefix = element.getAttribute("data-prefix") || "";
    var suffix = element.getAttribute("data-suffix") || "";
    if (reduceMotion) {
      element.textContent = formatNumber(target, decimals, prefix, suffix);
      return;
    }
    var duration = 1400;
    var start = null;
    function step(timestamp) {
      if (start === null) {
        start = timestamp;
      }
      var progress = Math.min((timestamp - start) / duration, 1);
      var eased = 1 - Math.pow(1 - progress, 4);
      element.textContent = formatNumber(target * eased, decimals, prefix, suffix);
      if (progress < 1) {
        window.requestAnimationFrame(step);
      }
    }
    window.requestAnimationFrame(step);
  }

  function reveal(element) {
    if (element.classList.contains("is-visible")) {
      return;
    }
    element.classList.add("is-visible");
    if (element.hasAttribute("data-countup")) {
      countUp(element);
    }
    element.querySelectorAll("[data-countup]").forEach(countUp);
  }

  var revealItems = document.querySelectorAll("[data-reveal]");
  if (reduceMotion || !("IntersectionObserver" in window)) {
    revealItems.forEach(reveal);
  } else {
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            reveal(entry.target);
            observer.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.08 }
    );
    revealItems.forEach(function (element) {
      observer.observe(element);
    });
  }
  root.classList.add("reveal-ready");

  /* Timeline progress line follows the scroll position. */
  var timeline = document.querySelector("[data-timeline]");
  if (timeline) {
    var ticking = false;
    var update = function () {
      ticking = false;
      var rect = timeline.getBoundingClientRect();
      var anchor = window.innerHeight * 0.6;
      var progress = Math.max(0, Math.min(1, (anchor - rect.top) / Math.max(rect.height, 1)));
      timeline.style.setProperty("--progress", (progress * 100).toFixed(1) + "%");
    };
    if (reduceMotion) {
      timeline.style.setProperty("--progress", "100%");
    } else {
      update();
      window.addEventListener(
        "scroll",
        function () {
          if (!ticking) {
            ticking = true;
            window.requestAnimationFrame(update);
          }
        },
        { passive: true }
      );
      window.addEventListener("resize", update);
    }
  }

  window.MedAnim = { reveal: reveal, countUp: countUp };
})();
