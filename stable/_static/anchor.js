// fempy's documentation: links to a section of a page with equations.
// The browser scrolls to the section named in the address before MathJax
// has typeset the equations, which then change the height of the page
// above it; once MathJax is done, the section is scrolled to again,
// unless the reader has scrolled the page in the meantime.
document.addEventListener("DOMContentLoaded", () => {
  const mathjax = window.MathJax;
  if (!location.hash || !mathjax || !mathjax.startup
      || !mathjax.startup.promise) {
    return;
  }
  let moved = false;
  for (const event of ["wheel", "touchmove", "keydown", "mousedown"]) {
    window.addEventListener(event, () => { moved = true; },
                            {once: true, passive: true});
  }
  mathjax.startup.promise.then(() => {
    const target = document.getElementById(
      decodeURIComponent(location.hash.slice(1)));
    if (target && !moved) {
      target.scrollIntoView();
    }
  });
});
