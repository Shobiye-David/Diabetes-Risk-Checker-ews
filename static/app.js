const $ = i => document.getElementById(i);
// Mobile sidebar menu
const nav = $("nav"), openBtn = document.querySelector(".menu"), scrim = document.querySelector(".scrim"), closeBtn = document.querySelector(".close");
const setNav = open => {
  document.body.classList.toggle("nav-open", open); openBtn.setAttribute("aria-expanded", open); scrim.hidden = !open;
  if (open) closeBtn.focus();
};
openBtn.addEventListener("click", () => setNav(true));
closeBtn.addEventListener("click", () => { setNav(false); openBtn.focus(); });
scrim.addEventListener("click", () => setNav(false));
document.addEventListener("keydown", e => { if (e.key === "Escape" && document.body.classList.contains("nav-open")) { setNav(false); openBtn.focus(); } });
// Evaluation page: live threshold slider
if (window.BEST) {
  const B = window.BEST, r = $("thr"), pc = (a, b) => b ? Math.round(a / b * 100) + "%" : "n/a";
  const f = () => {
    const t = +r.value; let tp = 0, fp = 0, tn = 0, fn = 0;
    B.scores.forEach((p, i) => { const pos = p >= t; if (B.y[i]) pos ? tp++ : fn++; else pos ? fp++ : tn++; });
    $("thr-v").textContent = t.toFixed(2);
    Object.entries({ tp, fn, fp, tn }).forEach(([k, v]) => $("o-" + k).textContent = v);
    $("o-rec").textContent = pc(tp, tp + fn); $("o-prec").textContent = pc(tp, tp + fp); $("o-spec").textContent = pc(tn, tn + fp);
  };
  r.addEventListener("input", f); f();
}
