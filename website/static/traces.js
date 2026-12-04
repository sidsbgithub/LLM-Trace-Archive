/* Traces page: DataTables, dropdown filters, one search box, and a table/cards toggle on the same filtered rows. */
$(function () {
  var filters = { domain: "", source: "", licence: "", column: "" };

  $.fn.dataTable.ext.search.push(function (settings, data, index) {
    if (settings.nTable.id !== "traces") return true;
    var d = settings.aoData[index].nTr.dataset;
    if (filters.domain && d.domain !== filters.domain) return false;
    if (filters.source && d.source !== filters.source) return false;
    if (filters.licence && d.licence !== filters.licence) return false;
    if (filters.column && (" " + d.columns + " ").indexOf(" " + filters.column + " ") < 0) return false;
    return true;
  });

  var table = $("#traces").DataTable({
    paging: false,
    order: [[0, "asc"]],
    dom: "t<'dataTables_info_row'i>",
    language: { info: "Showing _TOTAL_ of _MAX_ traces", infoFiltered: "", infoEmpty: "No trace matches the filters" }
  });

  $("#ft-traces").DataTable({ paging: false, searching: false, info: false, autoWidth: false, order: [[0, "asc"]] });

  var cards = {};
  $("#trace-cards .trace-card").each(function () { cards[this.dataset.id] = $(this); });

  function syncCards() {
    var box = $("#trace-cards");
    var ids = table.rows({ search: "applied", order: "applied" }).nodes().toArray().map(function (n) { return n.dataset.id; });
    $.each(cards, function (_, card) { card.detach(); });
    ids.forEach(function (id) { box.append(cards[id]); });
    $("#cards-empty").toggleClass("d-none", ids.length > 0);
  }
  table.on("draw", syncCards);
  syncCards();

  $(".trace-filter").on("change", function () {
    filters[this.dataset.filter] = this.value;
    table.draw();
  });
  $("#trace-search").on("input", function () { table.search(this.value).draw(); });

  // the browser restores the dropdowns and the search box when a visitor comes back to the page
  function applyForm() {
    $(".trace-filter").each(function () { filters[this.dataset.filter] = this.value; });
    table.search($("#trace-search").val() || "").draw();
  }
  applyForm();
  $(window).on("pageshow", applyForm);

  function show(view) {
    var cardsOn = view === "cards";
    $("#cards-view").toggleClass("d-none", !cardsOn);
    $("#table-view").toggleClass("d-none", cardsOn);
    $(".view-toggle .btn").each(function () {
      var on = this.dataset.view === view;
      $(this).toggleClass("active", on).attr("aria-pressed", on);
    });
  }
  $(".view-toggle .btn").on("click", function () {
    show(this.dataset.view);
    history.replaceState(null, "", "#" + (this.dataset.view === "cards" ? "cards" : "inference"));
  });
  if (location.hash === "#cards") show("cards");
});
