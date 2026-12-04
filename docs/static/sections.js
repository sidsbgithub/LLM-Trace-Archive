/* Section tabs (Bootstrap tabs and pills). Opens the section named in the URL hash, or the section that holds the
   element named there, and keeps the open section in the hash so a link leads back to it. */
(function ($) {
  function panesOf(el) {
    var out = [];
    for (var p = el.closest(".tab-pane"); p; p = p.parentElement.closest(".tab-pane")) out.unshift(p);
    return out;
  }

  function open(id, scroll) {
    var el = id && document.getElementById(id);
    if (!el) return;
    var panes = panesOf(el);
    if (!panes.length) return;
    panes.forEach(function (p) { $('.nav [href="#' + p.id + '"]').tab("show"); });
    if (!scroll) return;
    var go = el.classList.contains("tab-pane")
      ? function () { window.scrollTo(0, 0); }  // a section: show it from the top, with its tabs
      : function () { el.scrollIntoView(); window.scrollBy(0, -70); };
    go();
    // the browser jumps to the element itself once the page has loaded; go again after that
    if (document.readyState !== "complete") $(window).one("load", function () { setTimeout(go, 0); });
  }

  function fromHash() {
    try { return decodeURIComponent(location.hash.slice(1)); } catch (e) { return ""; }
  }

  $(function () {
    open(fromHash(), true);
    $(window).on("hashchange", function () { open(fromHash(), true); });
    $(document).on("shown.bs.tab", '.section-tabs [data-toggle], .section-pills [data-toggle]', function (e) {
      var pane = document.getElementById(e.target.getAttribute("href").slice(1));
      var inner = pane && pane.querySelector(".tab-pane.active");
      var id = (inner || pane).id;
      history.replaceState(null, "", location.pathname + location.search + "#" + id);
      $(pane).find("table.dataTable").each(function () { $(this).DataTable().columns.adjust(); });
    });
  });
})(jQuery);
