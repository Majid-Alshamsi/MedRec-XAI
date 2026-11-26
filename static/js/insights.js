/* Model Insights: sortable tables, table/chart filtering and the metric switcher. */
(function () {
  "use strict";

  /* ---- Sortable tables -------------------------------------------------- */
  document.querySelectorAll("table[data-sortable]").forEach(function (table) {
    var headers = Array.prototype.slice.call(table.querySelectorAll("th[data-sort]"));
    headers.forEach(function (th) {
      var button = th.querySelector(".sort-btn");
      if (!button) {
        return;
      }
      button.addEventListener("click", function () {
        var current = th.getAttribute("aria-sort");
        var direction;
        if (current === "ascending") {
          direction = "descending";
        } else if (current === "descending") {
          direction = "ascending";
        } else {
          direction = th.getAttribute("data-sort-default") || "descending";
        }
        headers.forEach(function (other) {
          other.removeAttribute("aria-sort");
        });
        th.setAttribute("aria-sort", direction);

        var column = Array.prototype.indexOf.call(th.parentNode.children, th);
        var body = table.tBodies[0];
        var rows = Array.prototype.slice.call(body.rows);
        rows.sort(function (a, b) {
          var av = a.cells[column].getAttribute("data-value");
          var bv = b.cells[column].getAttribute("data-value");
          var an = parseFloat(av);
          var bn = parseFloat(bv);
          var cmp = !isNaN(an) && !isNaN(bn) ? an - bn : String(av).localeCompare(String(bv));
          return direction === "ascending" ? cmp : -cmp;
        });
        rows.forEach(function (row) {
          body.appendChild(row);
        });
      });
    });
  });

  /* ---- Text filters (per-class table and chart) ------------------------- */
  document.querySelectorAll("[data-filter]").forEach(function (input) {
    var targets = document.querySelectorAll(input.getAttribute("data-filter"));
    var counter = document.querySelector(input.getAttribute("data-filter-count"));
    input.addEventListener("input", function () {
      var query = input.value.trim().toLowerCase();
      var shown = 0;
      targets.forEach(function (container) {
        container.querySelectorAll("[data-filter-text]").forEach(function (row) {
          var match = !query || row.getAttribute("data-filter-text").indexOf(query) !== -1;
          row.hidden = !match;
          if (match && container === targets[0]) {
            shown += 1;
          }
        });
      });
      if (counter) {
        counter.textContent = String(shown);
      }
    });
  });

  /* ---- Per-class chart ordering ---------------------------------------- */
  var classChart = document.querySelector("[data-class-chart]");
  var classSort = document.querySelector("[data-class-sort]");
  if (classChart && classSort) {
    classSort.addEventListener("change", function () {
      var rows = Array.prototype.slice.call(classChart.querySelectorAll("[data-f1]"));
      var mode = classSort.value;
      rows.sort(function (a, b) {
        if (mode === "name") {
          return a.getAttribute("data-name").localeCompare(b.getAttribute("data-name"));
        }
        var diff = parseFloat(a.getAttribute("data-f1")) - parseFloat(b.getAttribute("data-f1"));
        if (diff === 0) {
          return a.getAttribute("data-name").localeCompare(b.getAttribute("data-name"));
        }
        return mode === "f1-desc" ? -diff : diff;
      });
      rows.forEach(function (row) {
        classChart.appendChild(row);
      });
    });
  }

  /* ---- Model comparison metric switcher -------------------------------- */
  var modelChart = document.querySelector("[data-model-chart]");
  var metricSelect = document.querySelector("[data-metric-select]");
  if (modelChart && metricSelect) {
    var axisMin = parseFloat(modelChart.getAttribute("data-axis-min") || "0");
    var widthFor = function (value) {
      return Math.max(0, Math.min(100, ((value - axisMin) / (1 - axisMin)) * 100));
    };
    metricSelect.addEventListener("change", function () {
      var metric = metricSelect.value;
      var rows = Array.prototype.slice.call(modelChart.querySelectorAll("[data-values]"));
      var entries = rows.map(function (row) {
        var values = {};
        try {
          values = JSON.parse(row.getAttribute("data-values"));
        } catch (e) {
          values = {};
        }
        return { row: row, value: typeof values[metric] === "number" ? values[metric] : null };
      });
      entries.sort(function (a, b) {
        return (b.value === null ? -1 : b.value) - (a.value === null ? -1 : a.value);
      });
      entries.forEach(function (entry, index) {
        var fill = entry.row.querySelector(".bar-chart__fill");
        var label = entry.row.querySelector(".bar-chart__value");
        fill.style.setProperty("--i", String(index));
        fill.style.setProperty("--w", entry.value === null ? "0%" : widthFor(entry.value).toFixed(2) + "%");
        label.textContent = entry.value === null ? "—" : (entry.value * 100).toFixed(2) + "%";
        modelChart.appendChild(entry.row);
      });
      var caption = document.querySelector("[data-metric-caption]");
      if (caption) {
        caption.textContent = metricSelect.options[metricSelect.selectedIndex].text;
      }
    });
  }
})();
