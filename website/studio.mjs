// Sweep only the stationary poster. A launch never waits for the introduction.
const scope = document.querySelector("#curation-sandbox picture");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
if (scope && !motion.matches && !document.hidden && "IntersectionObserver" in window) {
  const controller = new AbortController();
  const { signal } = controller;
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) scope.classList.add("sweeping");
    else if (scope.classList.contains("sweeping")) stop();
  });
  function stop() {
    scope.classList.remove("sweeping");
    observer.disconnect();
    controller.abort();
  }
  observer.observe(scope);
  scope.addEventListener("animationend", stop, { signal });
  motion.addEventListener("change", stop, { signal });
  for (const type of ["visibilitychange", "pointerdown", "keydown", "click"]) {
    document.addEventListener(type, stop, { signal, capture: true });
  }
}

// Plinth filters by OS. Give both Windows archives equal prominence unless
// the browser can resolve the architecture without guessing from "Win32".
const builds = document.querySelector("#downloads .install-routes");
const hints = navigator.userAgentData;
if (builds && /^Win/i.test(hints?.platform || navigator.platform)) {
  const zip = document.querySelector('#downloads a[href$="aarch64-windows.zip"]').closest("article");
  zip.classList.add("install-route");
  zip.querySelector("span").classList.add("route-meta");
  const x64 = builds.querySelector('[data-platforms="windows"]');
  x64.after(zip);
  const info = await hints?.getHighEntropyValues?.(["architecture", "bitness"]).catch(() => null);
  if (info?.bitness === "64" && ["arm", "x86"].includes(info.architecture)) {
    const match = info.architecture === "arm" ? zip : x64;
    builds.prepend(match);
    match.classList.add("recommended");
    const badge = document.createElement("span");
    badge.className = "route-badge";
    badge.textContent = "Recommended";
    match.querySelector(".route-meta").append(badge);
  }
}
