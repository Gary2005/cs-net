(function () {
  "use strict";

  var root = document.documentElement;
  var state = { lang: root.lang === "en" ? "en" : "zh" };

  var copy = {
    zh: {
      title: "CS-NET — 把一场 CS2，拆到每一帧",
      description: "CS-NET 是一款本地运行的 CS2 回放与分析工具：3D 回放、几何可见性、图权、经过校准的 AI 概率，以及玩家档案和比赛统计。",
      ogTitle: "CS-NET — 把一场 CS2，拆到每一帧",
      ogDescription: "3D 回放、几何可见性、图权与校准后的 AI 概率。把 demo 的每个瞬间，放回它发生的位置。",
      ogLocale: "zh_CN"
    },
    en: {
      title: "CS-NET — A CS2 match, frame by frame",
      description: "CS-NET is a local-first CS2 analysis and 3D replay studio: 3D replay, geometric visibility, map control, calibrated AI probabilities, player profiles and match stats.",
      ogTitle: "CS-NET — A CS2 match, frame by frame",
      ogDescription: "3D replay, geometric visibility, map control and calibrated AI probabilities. Putting a demo back into the space where it happened.",
      ogLocale: "en_US"
    }
  };

  function setMeta(selector, value) {
    var el = document.querySelector(selector);
    if (el) el.setAttribute("content", value);
  }

  function applyLanguage(lang, options) {
    var opts = options || {};
    state.lang = lang === "en" ? "en" : "zh";
    root.lang = state.lang === "en" ? "en" : "zh-CN";

    var words = copy[state.lang];
    document.title = words.title;
    setMeta('meta[name="description"]', words.description);
    setMeta('meta[property="og:title"]', words.ogTitle);
    setMeta('meta[property="og:description"]', words.ogDescription);
    setMeta('meta[property="og:locale"]', words.ogLocale);
    setMeta('meta[name="twitter:title"]', words.ogTitle);
    setMeta('meta[name="twitter:description"]', words.ogDescription);

    var toggle = document.querySelector(".lang-toggle");
    if (toggle) {
      toggle.setAttribute("aria-label", state.lang === "en" ? "切换到中文 / Switch to Chinese" : "切换到英文 / Switch to English");
    }

    var images = document.querySelectorAll("img[data-alt-zh]");
    for (var i = 0; i < images.length; i++) {
      var img = images[i];
      img.alt = state.lang === "en" ? img.getAttribute("data-alt-en") : img.getAttribute("data-alt-zh");
    }

    if (opts.persist) {
      try {
        localStorage.setItem("csnet-landing-lang", state.lang);
      } catch (err) {}
    }

    if (opts.syncUrl) {
      try {
        var url = new URL(location.href);
        if (state.lang === "en") url.searchParams.set("lang", "en");
        else url.searchParams.delete("lang");
        history.replaceState(null, "", url.pathname + url.search + url.hash);
      } catch (err) {}
    }
  }

  var langToggle = document.querySelector(".lang-toggle");
  if (langToggle) {
    langToggle.addEventListener("click", function () {
      applyLanguage(state.lang === "zh" ? "en" : "zh", { persist: true, syncUrl: true });
    });
  }

  /* One set of tabs, four readings. All panel content is already in the HTML. */
  var tabs = Array.prototype.slice.call(document.querySelectorAll(".reader-tab"));
  var panels = tabs.map(function (tab) {
    return document.getElementById(tab.getAttribute("aria-controls"));
  });
  var tabIndexByName = { replay: 0, map: 1, ai: 2, player: 3 };

  function selectTab(index, moveFocus) {
    if (!tabs.length) return;
    var next = (index + tabs.length) % tabs.length;
    tabs.forEach(function (tab, i) {
      var on = i === next;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.tabIndex = on ? 0 : -1;
      panels[i].hidden = !on;
    });
    if (moveFocus) tabs[next].focus();
  }

  tabs.forEach(function (tab, i) {
    tab.addEventListener("click", function () { selectTab(i, false); });
    tab.addEventListener("keydown", function (event) {
      var next = null;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") next = i + 1;
      else if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = i - 1;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      if (next === null) return;
      event.preventDefault();
      selectTab(next, true);
    });
  });

  document.querySelectorAll("[data-open-tab]").forEach(function (link) {
    link.addEventListener("click", function () {
      var index = tabIndexByName[link.getAttribute("data-open-tab")];
      if (typeof index === "number") selectTab(index, false);
    });
  });

  /* Each reader panel has its own horizontal gallery. Drag / swipe changes the
     slide; the arrow keys and the buttons do the same for keyboard users. */
  Array.prototype.forEach.call(document.querySelectorAll("[data-gallery]"), function (gallery) {
    var track = gallery.querySelector(".gallery-track");
    var viewport = gallery.querySelector(".gallery-viewport");
    var slides = Array.prototype.slice.call(gallery.querySelectorAll(".gallery-slide"));
    var dots = Array.prototype.slice.call(gallery.querySelectorAll("[data-gallery-to]"));
    var previous = gallery.querySelector("[data-gallery-prev]");
    var next = gallery.querySelector("[data-gallery-next]");
    var current = gallery.querySelector("[data-gallery-current]");
    var total = gallery.querySelector("[data-gallery-total]");
    var index = 0;
    var drag = null;

    if (!track || !viewport || !slides.length) return;
    if (total) total.textContent = (slides.length < 10 ? "0" : "") + slides.length;

    function pad(number) {
      return (number < 10 ? "0" : "") + number;
    }

    function setIndex(nextIndex) {
      index = Math.max(0, Math.min(slides.length - 1, nextIndex));
      gallery.style.setProperty("--gallery-index", String(index));
      track.style.transform = "";
      for (var i = 0; i < slides.length; i++) {
        var active = i === index;
        slides[i].setAttribute("aria-hidden", active ? "false" : "true");
        try {
          slides[i].inert = !active;
        } catch (err) {}
      }
      for (var d = 0; d < dots.length; d++) {
        if (d === index) dots[d].setAttribute("aria-current", "true");
        else dots[d].removeAttribute("aria-current");
      }
      if (current) current.textContent = pad(index + 1);
      if (previous) previous.disabled = index === 0;
      if (next) next.disabled = index === slides.length - 1;
    }

    function stopDrag(pointerId) {
      if (!drag) return;
      try {
        if (pointerId != null && viewport.hasPointerCapture(pointerId)) viewport.releasePointerCapture(pointerId);
      } catch (err) {}
      drag = null;
      gallery.classList.remove("is-dragging");
    }

    function cancelDrag() {
      if (!drag) return;
      var pointerId = drag.pointerId;
      stopDrag(pointerId);
      setIndex(index);
    }

    function finishDrag(event) {
      if (!drag || event.pointerId !== drag.pointerId) return;
      var finished = drag;
      var dx = event.clientX - finished.startX;
      stopDrag(finished.pointerId);
      if (!finished.started) return;

      var threshold = Math.max(24, Math.min(64, finished.width * 0.14));
      var flick = Math.abs(dx) > 16 && (Date.now() - finished.startTime) < 420;
      var target = index;
      if (Math.abs(dx) > threshold || flick) target += dx < 0 ? 1 : -1;
      setIndex(target);
    }

    if (previous) {
      previous.addEventListener("click", function () { setIndex(index - 1); });
    }
    if (next) {
      next.addEventListener("click", function () { setIndex(index + 1); });
    }
    dots.forEach(function (dot) {
      dot.addEventListener("click", function () {
        setIndex(parseInt(dot.getAttribute("data-gallery-to"), 10) || 0);
      });
    });

    gallery.addEventListener("keydown", function (event) {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        setIndex(index - 1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        setIndex(index + 1);
      } else if (event.key === "Home") {
        event.preventDefault();
        setIndex(0);
      } else if (event.key === "End") {
        event.preventDefault();
        setIndex(slides.length - 1);
      }
    });

    viewport.addEventListener("pointerdown", function (event) {
      if (drag) return;
      if (event.pointerType === "mouse" && event.button !== 0) return;
      if (!event.target.closest || !event.target.closest(".screen-frame")) return;
      var gap = parseFloat(getComputedStyle(track).columnGap) || 0;
      var width = viewport.getBoundingClientRect().width;
      drag = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        startTime: Date.now(),
        width: width,
        step: width + gap,
        started: false,
        cancelled: false
      };
      try {
        viewport.setPointerCapture(event.pointerId);
      } catch (err) {}
    });

    viewport.addEventListener("pointermove", function (event) {
      if (!drag || event.pointerId !== drag.pointerId || drag.cancelled) return;
      var dx = event.clientX - drag.startX;
      var dy = event.clientY - drag.startY;

      if (!drag.started) {
        if (Math.abs(dx) < 6 && Math.abs(dy) < 6) return;
        if (Math.abs(dy) > Math.abs(dx)) {
          drag.cancelled = true;
          stopDrag(drag.pointerId);
          return;
        }
        drag.started = true;
        gallery.classList.add("is-dragging");
      }

      if (event.cancelable) event.preventDefault();
      if ((index === 0 && dx > 0) || (index === slides.length - 1 && dx < 0)) dx *= 0.3;
      track.style.transform = "translate3d(" + (-index * drag.step + dx) + "px, 0, 0)";
    });

    viewport.addEventListener("pointerup", finishDrag);
    viewport.addEventListener("pointercancel", cancelDrag);
    viewport.addEventListener("lostpointercapture", function (event) {
      if (drag && event.pointerId === drag.pointerId) cancelDrag();
    });

    setIndex(0);
  });

  /* Copy the clone command without handing it to a third-party service. */
  var copyButton = document.querySelector(".copy-btn");
  if (copyButton) {
    var clearCopied;
    copyButton.addEventListener("click", function () {
      var value = copyButton.getAttribute("data-copy") || "";
      var copied = function (ok) {
        if (!ok) return;
        copyButton.classList.add("is-copied");
        window.clearTimeout(clearCopied);
        clearCopied = window.setTimeout(function () {
          copyButton.classList.remove("is-copied");
        }, 1800);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(value).then(function () { copied(true); }, function () { copied(false); });
        return;
      }

      try {
        var input = document.createElement("textarea");
        input.value = value;
        input.setAttribute("readonly", "");
        input.style.position = "fixed";
        input.style.opacity = "0";
        document.body.appendChild(input);
        input.select();
        copied(document.execCommand("copy"));
        document.body.removeChild(input);
      } catch (err) {}
    });
  }

  applyLanguage(state.lang, {});
})();
