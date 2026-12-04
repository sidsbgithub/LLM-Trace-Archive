/* Back to traces: returns to the traces page as it was left (filters, view, scroll) when the visitor came from it,
   otherwise opens it at the tab of this kind of trace. */
(function ($) {
  $(document).on("click", "a[data-back]", function (e) {
    var ref;
    try { ref = new URL(document.referrer); } catch (err) { return; }
    var page = this.getAttribute("data-back");
    if (ref.origin === location.origin && ref.pathname.split("/").pop() === page && history.length > 1) {
      e.preventDefault();
      history.back();
    }
  });
})(jQuery);
