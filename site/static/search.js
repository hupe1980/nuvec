// Docs search: loads Zola's elasticlunr index on first use and lists the top matches.
// Press "/" to focus the field, Escape to clear it.
(function () {
  const topics = document.querySelector(".sidebar .topics");
  if (topics) {
    const wide = matchMedia("(min-width: 861px)");
    const sync = () => { topics.open = wide.matches; };
    sync();
    wide.addEventListener("change", sync);
  }

  const input = document.getElementById("search");
  const list = document.getElementById("search-results");
  if (!input || !list) return;

  const base = document.querySelector('link[rel="icon"]').href.replace(/favicon\.svg.*$/, "");
  let index = null;
  let loading = null;

  function load() {
    loading = loading || fetch(base + "search_index.en.json")
      .then((r) => {
        if (!r.ok) throw new Error("Index unavailable");
        return r.json();
      })
      .then((data) => { index = elasticlunr.Index.load(data); });
    return loading;
  }

  function escape(text) {
    const div = document.createElement("div");
    div.textContent = text || "";
    return div.innerHTML;
  }

  function render(query) {
    if (!query.trim()) { list.hidden = true; list.innerHTML = ""; return; }
    const hits = index.search(query, {
      bool: "AND",
      expand: true,
      fields: { title: { boost: 3 }, description: { boost: 2 }, body: { boost: 1 } },
    }).slice(0, 8);
    list.innerHTML = hits.length
      ? hits.map((h) => {
          const doc = index.documentStore.getDoc(h.ref);
          return `<li><a href="${h.ref}">${escape(doc.title)}<small>${escape(doc.description || doc.body.slice(0, 90))}</small></a></li>`;
        }).join("")
      : '<li class="empty">No results</li>';
    list.hidden = false;
  }

  input.addEventListener("input", async () => {
    if (!input.value.trim()) return render("");
    try {
      await load();
      render(input.value);
    } catch {
      loading = null;
      if (!input.value.trim()) return;
      list.innerHTML = '<li class="empty">Search unavailable. Browse the guides or try again.</li>';
      list.hidden = false;
    }
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { input.value = ""; render(""); input.blur(); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.matches("input, textarea, [contenteditable]")) { e.preventDefault(); input.focus(); }
  });
})();
