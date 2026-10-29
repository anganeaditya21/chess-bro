/* Chess Bro application shell. Classic script: no imports, no network calls.
   Game logic lives elsewhere; the shell only changes views and announces "chessbro:start". */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const views = ["landing", "game"];

  function go(view) {
    const swap = () => {
      views.forEach(v => { const el = $("#view-" + v); if (el) el.hidden = v !== view; });
      document.body.dataset.view = view;
      document.querySelectorAll("[data-views]").forEach(el => {
        el.hidden = !el.dataset.views.split(" ").includes(view);
      });
      scrollTo(0, 0);
      const f = $("#view-" + view + " [data-focus]");
      if (f) { f.tabIndex = -1; f.focus({ preventScroll: true }); }
    };
    if (document.startViewTransition && !reduce.matches) document.startViewTransition(swap);
    else swap();
  }

  /* new game sheet */
  const dlg = $("#setup"), level = $("#level"), levelOut = $("#levelOut");
  const syncLevel = () => { levelOut.textContent = level.value + " of 9"; };
  level.addEventListener("input", syncLevel);
  syncLevel();
  const openSetup = () => { if (!dlg.open) dlg.showModal(); };
  $("#setupCancel").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
  $("#setupForm").addEventListener("submit", e => {
    e.preventDefault();
    const color = new FormData(e.target).get("color");
    dlg.close();
    go("game");
    // The #level input already holds the chosen level, exactly as the original <select> did.
    document.dispatchEvent(new CustomEvent("chessbro:start", { detail: { color, level: Number(level.value) } }));
  });

  document.addEventListener("click", e => {
    if (e.target.closest("[data-open-setup]")) openSetup();
    const g = e.target.closest("[data-go]");
    if (g) { e.preventDefault(); go(g.dataset.go); }
  });

  /* errors stay visible until dismissed */
  function notify(msg) { $("#noticeText").textContent = msg; $("#notice").hidden = false; }
  $("#noticeClose").addEventListener("click", () => { $("#notice").hidden = true; });

  /* pointer-responsive light on glass, and a slight board turn on the landing page */
  let raf = 0;
  document.addEventListener("pointermove", e => {
    if (reduce.matches || raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      const g = e.target.closest && e.target.closest(".glass");
      if (g) {
        const r = g.getBoundingClientRect();
        g.style.setProperty("--mx", (e.clientX - r.left) + "px");
        g.style.setProperty("--my", (e.clientY - r.top) + "px");
      }
      const hb = $(".hero-board");
      if (hb && !$("#view-landing").hidden) hb.style.setProperty("--rz", ((e.clientX / innerWidth - .5) * 6).toFixed(2) + "deg");
    });
  }, { passive: true });

  /* one reveal for the "how it adapts" section */
  const io = "IntersectionObserver" in window
    ? new IntersectionObserver(es => es.forEach(x => { if (x.isIntersecting) { x.target.classList.add("in"); io.unobserve(x.target); } }), { threshold: .2 })
    : null;
  document.querySelectorAll(".reveal").forEach(el => io ? io.observe(el) : el.classList.add("in"));

  window.ChessBro = { go, openSetup, notify };
})();
