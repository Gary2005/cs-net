(function () {
  "use strict";

  var root = document.documentElement;
  var state = { lang: root.lang === "en" ? "en" : "zh" };

  var copy = {
    zh: {
      title: "CS-NET — 把一场 CS2，拆到每一帧",
      description: "CS-NET 是本地运行的 CS2 分析回放工具：3D 回放、几何可见性、图权、校准后的 AI 概率，以及玩家档案与比赛统计。",
      ogTitle: "CS-NET — 把一场 CS2，拆到每一帧",
      ogDescription: "3D 回放、几何可见性、图权与校准后的 AI 概率。把一场 demo 放回它真正发生的空间。",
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
