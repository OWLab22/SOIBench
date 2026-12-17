/**
 * Interactive Explorer: L1–L4 Hierarchical Text & Controlled Diagnostic Protocols
 * Uses 100% clean unboxed raw keyframes from main-server + crisp toggleable vector GT box.
 */
(function () {
  const SHORT_NAMES = {
    penguin: { en: "Penguins", zh: "冰川企鹅" },
    sheep: { en: "Sheep", zh: "草地羊群" },
    pig: { en: "Pink Pig", zh: "动画小猪" },
    cloak: { en: "Red Cloak", zh: "红披风" },
    robot: { en: "Robots", zh: "对抗机器人" },
    bus: { en: "Red Bus", zh: "道路客车" },
  };

  function seededNoise(str, pct, seedStr) {
    if (!pct || pct <= 0) return str;
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seedStr.length; i++) {
      h ^= seedStr.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    function rand() {
      h += 0x6d2b79f5;
      let t = Math.imul(h ^ (h >>> 15), 1 | h);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    const alphabet = "abcdefghijklmnopqrstuvwxyz0123456789";
    const chars = Array.from(str);
    const nonSpaceIdx = [];
    chars.forEach((ch, idx) => {
      if (!/\s/.test(ch)) nonSpaceIdx.push(idx);
    });
    const k = Math.round((nonSpaceIdx.length * pct) / 100);
    for (let i = nonSpaceIdx.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [nonSpaceIdx[i], nonSpaceIdx[j]] = [nonSpaceIdx[j], nonSpaceIdx[i]];
    }
    for (let i = 0; i < k; i++) {
      chars[nonSpaceIdx[i]] = alphabet[Math.floor(rand() * alphabet.length)];
    }
    return chars.join("");
  }

  function countWords(text, lang) {
    if (!text) return 0;
    if (lang === "zh") return text.replace(/\s+/g, "").length;
    return text.trim().split(/\s+/).filter(Boolean).length;
  }

  function gtSvg(gt, strokeW = 1.9) {
    if (!gt) return "";
    const [x, y, w, h] = gt;
    return `<svg class="vector-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
      <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="0.5" fill="none" stroke="#22c55e" stroke-width="${strokeW}" vector-effect="non-scaling-stroke" />
    </svg>`;
  }

  window.initL4Explorer = async function (rootId) {
    const root = document.getElementById(rootId);
    if (!root) return;

    let data = [];
    try {
      const res = await fetch("data/annotations.json");
      data = await res.json();
    } catch (e) {
      root.innerHTML = `<p style="color:var(--neg)">Failed to load annotations.json</p>`;
      return;
    }

    const state = {
      seqIdx: 0,
      frameIdx: 0,
      levels: { l1: true, l2: true, l3: true, l4: true },
      noisePct: 0,
      showGT: true,
    };

    if (window.preloadSOIImages) {
      const imgs = [];
      data.forEach((s) => (s.frames || []).forEach((f) => { if (f.img) imgs.push(f.img); }));
      window.preloadSOIImages(imgs);
    }

    function render() {
      const lang = window.getSOILang ? window.getSOILang() : "en";
      const isZh = lang === "zh";
      const seq = data[state.seqIdx];
      const fr = seq.frames[state.frameIdx];

      const rawL = {
        l1: isZh ? fr.l1_zh : fr.l1_en,
        l2: isZh ? fr.l2_zh : fr.l2_en,
        l3: isZh ? fr.l3_zh : fr.l3_en,
        l4: isZh ? fr.l4_zh : fr.l4_en,
      };

      const activeParts = [];
      let totalWords = 0;
      let l4Words = 0;
      ["l1", "l2", "l3", "l4"].forEach((k) => {
        const w = countWords(rawL[k], lang);
        if (state.levels[k]) {
          totalWords += w;
          if (k === "l4") l4Words = w;
        }
        const txt =
          state.levels[k] && state.noisePct > 0
            ? seededNoise(rawL[k], state.noisePct, `${seq.id}_${fr.frame}_${k}_${state.noisePct}`)
            : rawL[k];
        activeParts.push(`<span class="seg seg-${k} ${state.levels[k] ? "" : "seg-hidden"}">${txt}</span>`);
      });

      const l4Pct = totalWords > 0 ? Math.round((l4Words / totalWords) * 100) : 0;
      const isFull = state.levels.l1 && state.levels.l2 && state.levels.l3 && state.levels.l4 && state.noisePct === 0;
      const isMinusL4 = state.levels.l1 && state.levels.l2 && state.levels.l3 && !state.levels.l4 && state.noisePct === 0;

      const insightText =
        state.noisePct > 0
          ? isZh
            ? `N${state.noisePct} 随机字符替换已开启（可读率 ${100 - state.noisePct}%）：用于检验模型是否真正读懂文本；MLLM-SR 在 N90 下全线跌破原生 RGB，而多数 VLT 几乎无感。`
            : `Random character corruption N${state.noisePct} active (${100 - state.noisePct}% readable): tests whether trackers actually read text. MLLM-SR drops below native RGB at N90 while most VLT models barely react.`
          : !state.levels.l4
          ? isZh
            ? "已移除 L4 判别层：仅靠 L1–L3 无法区分画面中的同类干扰物；MLLM-SR 均值 ΔAUC 从 +0.86 骤降至 +0.33。"
            : "L4 removed (−L4): L1–L3 fit nearby distractors equally well, cutting MLLM-SR mean ΔAUC gain from +0.86 to +0.33."
          : isZh
          ? fr.why_zh
          : fr.why_en;

      root.innerHTML = `
        <div class="seg-bar seg-bar-6">
          ${data
            .map((s, i) => {
              const nm = SHORT_NAMES[s.id] ? (isZh ? SHORT_NAMES[s.id].zh : SHORT_NAMES[s.id].en) : s.id;
              return `
              <button type="button" class="seg-tab ${i === state.seqIdx ? "active" : ""}" data-seq="${i}">
                <span>${nm}</span>
                <small>${s.source}</small>
              </button>`;
            })
            .join("")}
        </div>

        <div class="explorer-grid">
          <div>
            <div class="explorer-main-img">
              <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(fr.img) : fr.img}" data-orig-src="${fr.img}" alt="${seq.title_en} ${fr.frame}" />
              ${state.showGT ? gtSvg(fr.gt, 2.0) : ""}
              <span class="raw-seq-badge">${fr.frame}</span>
              <button type="button" class="gt-toggle-chip ${state.showGT ? "on" : ""}" id="l4-gt-toggle">
                ${state.showGT ? (isZh ? "真值框：开" : "GT Box: ON") : isZh ? "真值框：关" : "GT Box: OFF"}
              </button>
            </div>
            <div class="frame-thumbs">
              ${seq.frames
                .map(
                  (f, idx) => `
                <button type="button" class="frame-thumb ${idx === state.frameIdx ? "active" : ""}" data-fr="${idx}">
                  <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(f.img) : f.img}" data-orig-src="${f.img}" alt="${f.frame}" />
                  ${state.showGT ? gtSvg(f.gt, 1.3) : ""}
                  <span>${f.frame}</span>
                </button>`
                )
                .join("")}
            </div>
          </div>

          <div class="explorer-right">
            <div class="control-toolbar">
              <div class="lvl-group">
                <button type="button" class="lvl-pill ${state.levels.l1 ? "on" : ""}" data-lvl="l1">L1 ${isZh ? "位置" : "Pos"}</button>
                <button type="button" class="lvl-pill ${state.levels.l2 ? "on" : ""}" data-lvl="l2">L2 ${isZh ? "外观" : "App"}</button>
                <button type="button" class="lvl-pill ${state.levels.l3 ? "on" : ""}" data-lvl="l3">L3 ${isZh ? "动作" : "Act"}</button>
                <button type="button" class="lvl-pill ${state.levels.l4 ? "on" : ""}" data-lvl="l4">L4 ${isZh ? "判别" : "Discrim"}</button>
              </div>
              <div class="proto-group">
                <button type="button" class="proto-pill ${isFull ? "active" : ""}" data-preset="full">${isZh ? "完整" : "Full"}</button>
                <button type="button" class="proto-pill ${isMinusL4 ? "active" : ""}" data-preset="minus_l4">−L4</button>
                <button type="button" class="proto-pill ${state.noisePct === 50 ? "active" : ""}" data-noise="50">N50</button>
                <button type="button" class="proto-pill ${state.noisePct === 90 ? "active" : ""}" data-noise="90">N90</button>
              </div>
            </div>

            <div class="text-showcase">
              <div class="orig-line">
                <span class="orig-tag">${isZh ? "原描述" : "Original"}</span>
                “${isZh ? seq.original_zh : seq.original_en}”
              </div>

              <div class="assembled-copy">${activeParts.join(" ")}</div>

              <div class="text-meta-row">
                <span>${isZh ? "激活词长" : "Active"}: <strong>${totalWords}</strong> · L4: <strong style="color:var(--lvl-l4)">${l4Pct}%</strong></span>
                ${
                  state.noisePct > 0
                    ? `<button type="button" id="clear-noise-pill" style="border:none;background:var(--lvl-l4-bg);color:var(--lvl-l4);font-family:var(--font-mono);font-size:0.7rem;font-weight:700;padding:2px 8px;border-radius:999px;cursor:pointer;">
                         ⚠ ${isZh ? `N${state.noisePct} 字符乱码 · 恢复` : `N${state.noisePct} Noise · Reset`}
                       </button>`
                    : `<span>${seq.source} ${fr.frame}</span>`
                }
              </div>
            </div>

            <div class="insight-line">${insightText}</div>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-seq]").forEach((b) =>
        b.addEventListener("click", () => {
          state.seqIdx = Number(b.getAttribute("data-seq"));
          state.frameIdx = 0;
          render();
        })
      );
      root.querySelectorAll("[data-fr]").forEach((b) =>
        b.addEventListener("click", () => {
          state.frameIdx = Number(b.getAttribute("data-fr"));
          render();
        })
      );
      root.querySelectorAll("[data-lvl]").forEach((b) =>
        b.addEventListener("click", () => {
          state.noisePct = 0;
          const k = b.getAttribute("data-lvl");
          state.levels[k] = !state.levels[k];
          render();
        })
      );
      root.querySelectorAll("[data-preset]").forEach((b) =>
        b.addEventListener("click", () => {
          state.noisePct = 0;
          const p = b.getAttribute("data-preset");
          state.levels = p === "full" ? { l1: true, l2: true, l3: true, l4: true } : { l1: true, l2: true, l3: true, l4: false };
          render();
        })
      );
      root.querySelectorAll("[data-noise]").forEach((b) =>
        b.addEventListener("click", () => {
          const p = Number(b.getAttribute("data-noise"));
          state.levels = { l1: true, l2: true, l3: true, l4: true };
          state.noisePct = state.noisePct === p ? 0 : p;
          render();
        })
      );
      const gtBtn = root.querySelector("#l4-gt-toggle");
      if (gtBtn) gtBtn.addEventListener("click", () => { state.showGT = !state.showGT; render(); });
      const clr = root.querySelector("#clear-noise-pill");
      if (clr) clr.addEventListener("click", () => { state.noisePct = 0; render(); });
      if (window.wireResilientImages) window.wireResilientImages(root);
    }

    render();
    document.addEventListener("soibench:langchange", render);
  };
})();
