/**
 * Main controller: language switching (EN / ZH), link configuration,
 * figure switcher tabs, lightbox viewer, BibTeX copy, and widget bootstrap.
 */
(function () {
  const cfg = window.SOIBENCH_CONFIG || { links: {}, defaultLang: "en" };
  let currentLang = localStorage.getItem("soibench_lang") || cfg.defaultLang || "en";
  if (!window.SOIBENCH_I18N[currentLang]) currentLang = "en";

  window.getSOILang = () => currentLang;

  function showToast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.remove("show"), 2600);
  }
  window.showSOIToast = showToast;

  // Resilient image loader: background preloading + automatic retry + fast jsDelivr CDN fallback
  const CDN_MIRRORS = [
    "https://fastly.jsdelivr.net/gh/OWLab22/SOIBench@main/docs/",
    "https://cdn.jsdelivr.net/gh/OWLab22/SOIBench@main/docs/",
  ];
  const isGitHubPages = /github\.io$/i.test(window.location.hostname || "");
  const resolvedAssetUrl = new Map();
  const preloadedSet = new Set();

  function cleanRelAsset(src) {
    if (!src) return "";
    const s = String(src).split("?")[0];
    const idx = s.indexOf("assets/");
    return idx >= 0 ? s.slice(idx) : s;
  }

  function buildFallbackChain(rel) {
    const clean = cleanRelAsset(rel);
    if (!clean.startsWith("assets/")) return [rel];
    if (!isGitHubPages) return [clean, `${clean}?r=1`];
    return [
      clean,
      `${CDN_MIRRORS[0]}${clean}`,
      `${CDN_MIRRORS[1]}${clean}`,
      `${clean}?r=1`,
    ];
  }

  window.resolveSOIAsset = function (rel) {
    const clean = cleanRelAsset(rel);
    return resolvedAssetUrl.get(clean) || rel;
  };

  window.wireResilientImages = function (root) {
    const scope = root || document;
    scope.querySelectorAll("img").forEach((img) => {
      if (img.dataset.soiGuarded) return;
      const orig = img.getAttribute("data-orig-src") || img.getAttribute("src") || "";
      const rel = cleanRelAsset(orig);
      if (!rel.startsWith("assets/")) return;
      img.dataset.soiGuarded = "1";
      img.setAttribute("data-orig-src", rel);
      const chain = buildFallbackChain(rel);
      let attempt = Math.max(0, chain.indexOf(img.getAttribute("src")));

      const tryNext = () => {
        clearTimeout(stallTimer);
        attempt += 1;
        if (attempt < chain.length) {
          img.src = chain[attempt];
          scheduleWatchdog();
        }
      };

      let stallTimer = null;
      const scheduleWatchdog = () => {
        clearTimeout(stallTimer);
        if (!isGitHubPages || attempt >= chain.length - 1) return;
        stallTimer = setTimeout(() => {
          if (!img.complete || img.naturalWidth === 0) {
            tryNext();
          }
        }, 4000);
      };

      img.addEventListener("load", () => {
        clearTimeout(stallTimer);
        if (img.naturalWidth > 0) {
          resolvedAssetUrl.set(rel, img.currentSrc || img.src);
        }
      });
      img.addEventListener("error", tryNext);

      // Handle already-failed images before listener attachment
      if (img.complete && img.naturalWidth === 0) {
        tryNext();
      } else if (!img.complete) {
        scheduleWatchdog();
      }
    });
  };

  window.preloadSOIImages = function (relList) {
    const queue = [];
    (relList || []).forEach((item) => {
      const rel = cleanRelAsset(item);
      if (rel && rel.startsWith("assets/") && !preloadedSet.has(rel)) {
        preloadedSet.add(rel);
        queue.push(rel);
      }
    });
    if (!queue.length) return;
    let cursor = 0;
    const workers = Math.min(3, queue.length);
    function runWorker() {
      if (cursor >= queue.length) return;
      const rel = queue[cursor++];
      const chain = buildFallbackChain(rel);
      let idx = 0;
      const loader = new Image();
      loader.decoding = "async";
      loader.onload = () => {
        if (loader.naturalWidth > 0) {
          resolvedAssetUrl.set(rel, chain[idx]);
        }
        runWorker();
      };
      loader.onerror = () => {
        idx += 1;
        if (idx < chain.length) {
          loader.src = chain[idx];
        } else {
          runWorker();
        }
      };
      loader.src = chain[0];
    }
    for (let i = 0; i < workers; i++) runWorker();
  };

  function applyLanguage(lang) {
    currentLang = lang;
    localStorage.setItem("soibench_lang", lang);
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    const dict = window.SOIBENCH_I18N[lang] || window.SOIBENCH_I18N.en;

    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        node.textContent = dict[key];
      }
    });

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === lang);
    });

    document.dispatchEvent(new CustomEvent("soibench:langchange", { detail: { lang } }));
  }

  function wireConfigLinks() {
    const { arxiv, github, baiduDataset } = cfg.links || {};
    if (arxiv) {
      const a = document.getElementById("btn-arxiv");
      if (a) a.href = arxiv;
    }
    if (github) {
      ["btn-github", "card-github"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) {
          el.href = github;
          el.target = "_blank";
          el.rel = "noopener noreferrer";
          el.classList.remove("btn-muted");
          el.removeAttribute("data-pending");
          const tag = el.querySelector(".btn-tag");
          if (tag) tag.remove();
        }
      });
    }
    if (baiduDataset) {
      ["btn-dataset", "card-dataset"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) {
          el.href = baiduDataset;
          el.target = "_blank";
          el.rel = "noopener noreferrer";
          el.classList.remove("btn-muted");
          el.removeAttribute("data-pending");
          const tag = el.querySelector(".btn-tag");
          if (tag) tag.remove();
        }
      });
    }

    document.querySelectorAll("[data-pending]").forEach((el) => {
      el.addEventListener("click", (e) => {
        const kind = el.getAttribute("data-pending");
        if (kind === "github") {
          showToast(
            currentLang === "zh"
              ? "GitHub 仓库正在整理中，代码与评测脚本将随论文正式开源"
              : "GitHub repository is being prepared and will be released publicly soon."
          );
        } else if (kind === "baidu") {
          showToast(
            currentLang === "zh"
              ? "SOIBench 完整数据集计划托管至百度网盘，发布后将在此开放提取链接"
              : "SOIBench dataset will be hosted on Baidu Netdisk upon public release."
          );
        }
      });
    });
  }

  function wireFigureTabs(tabBarId, imgId, wrapId) {
    const bar = document.getElementById(tabBarId);
    const img = document.getElementById(imgId);
    const wrap = document.getElementById(wrapId);
    if (!bar || !img || !wrap) return;
    bar.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        bar.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const src = btn.getAttribute("data-src");
        img.src = src;
        wrap.setAttribute("data-lightbox", src);
      });
    });
  }

  function wireLightbox() {
    const modal = document.getElementById("lightbox");
    const img = document.getElementById("lightbox-img");
    const cap = document.getElementById("lightbox-cap");
    const closeBtn = document.getElementById("lightbox-close");
    if (!modal || !img) return;

    function open(src, caption) {
      img.src = window.resolveSOIAsset ? window.resolveSOIAsset(src) : src;
      cap.textContent = caption || "";
      modal.classList.add("open");
      document.body.style.overflow = "hidden";
      if (window.wireResilientImages) window.wireResilientImages(modal);
    }
    function close() {
      modal.classList.remove("open");
      document.body.style.overflow = "";
    }

    document.addEventListener("click", (e) => {
      const wrap = e.target.closest("[data-lightbox]");
      if (!wrap) return;
      const src = wrap.getAttribute("data-lightbox");
      const capKey = wrap.getAttribute("data-caption-key");
      const dict = window.SOIBENCH_I18N[currentLang] || window.SOIBENCH_I18N.en;
      const caption = capKey && dict[capKey] ? dict[capKey] : wrap.getAttribute("data-caption") || "";
      open(src, caption);
    });

    closeBtn.addEventListener("click", close);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) close();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) close();
    });
  }

  function wireBibtexCopy() {
    const btn = document.getElementById("copy-bib-btn");
    const pre = document.getElementById("bibtex-code");
    if (!btn || !pre) return;
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.textContent.trim());
      } catch (_) {
        const ta = document.createElement("textarea");
        ta.value = pre.textContent.trim();
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      const dict = window.SOIBENCH_I18N[currentLang] || window.SOIBENCH_I18N.en;
      btn.textContent = dict["resrc.bib.copied"] || "Copied!";
      showToast(currentLang === "zh" ? "BibTeX 已复制到剪贴板" : "BibTeX copied to clipboard!");
      setTimeout(() => {
        btn.textContent = (window.SOIBENCH_I18N[currentLang] || window.SOIBENCH_I18N.en)["resrc.bib.copy"];
      }, 1800);
    });
  }

  function wireScrollSpy() {
    const links = Array.from(document.querySelectorAll(".nav-links a"));
    const sections = links
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);
    if (!sections.length) return;

    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            links.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === "#" + entry.target.id));
          }
        });
      },
      { rootMargin: "-25% 0px -65% 0px" }
    );
    sections.forEach((s) => obs.observe(s));
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyLanguage(btn.getAttribute("data-lang")));
    });
    applyLanguage(currentLang);
    wireConfigLinks();
    wireFigureTabs("oim-fig-tabs", "oim-fig-img", "oim-fig-wrap");
    wireFigureTabs("bench-fig-tabs", "bench-fig-img", "bench-fig-wrap");
    wireLightbox();
    wireBibtexCopy();
    wireScrollSpy();

    // Initialize interactive components
    if (window.wireResilientImages) window.wireResilientImages(document);
    if (window.initTeaserFigure) window.initTeaserFigure("teaser-fig-root");
    if (window.initL4Explorer) window.initL4Explorer("l4-explorer-root");
    if (window.initMetricsBoard) window.initMetricsBoard("metrics-board-root");
    if (window.initCasePlayer) window.initCasePlayer("case-player-root");
    if (window.initOrdinalQuiz) window.initOrdinalQuiz("ordinal-quiz-root");
  });
})();
