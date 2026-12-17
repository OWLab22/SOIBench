/**
 * Curated 4-Case Single-Intervention Trajectory Comparator
 * Powered by 100% clean unboxed raw frames from main-server + crisp thin vector SVG boxes.
 */
(function () {
  function svgRect(rect, attrs) {
    if (!rect) return "";
    const [x, y, w, h] = rect;
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="0.5" ${attrs} />`;
  }

  window.initCasePlayer = async function (rootId) {
    const root = document.getElementById(rootId);
    if (!root) return;

    let raw = null;
    try {
      const res = await fetch("data/cases.json");
      raw = await res.json();
    } catch (e) {
      root.innerHTML = `<p style="color:var(--neg)">Failed to load cases.json</p>`;
      return;
    }

    const curated = [
      { ...raw.mllmsr[0], kind: "mllmsr", tab_en: "MLLM-SR Corrects", tab_zh: "MLLM-SR 关键纠偏", sub: "hat-1 · SUTrack" },
      { ...raw.mllmsr[1], kind: "mllmsr", tab_en: "MLLM-SR Recovers", tab_zh: "MLLM-SR 失跟找回", sub: "volleyball-13 · OSTrack" },
      { ...raw.vlt[2], kind: "vlt", tab_en: "VLT Distractor Pull", tab_zh: "VLT 误选干扰物", sub: "tank-6 · MMTrack" },
      { ...raw.mllmsr[2], kind: "mllmsr", tab_en: "Ordinal Write-Back Error", tab_zh: "序数定位写回失误", sub: "robot-1 · ODTrack" },
    ];

    const state = { idx: 0, stepIdx: 1, playing: false, timer: null };

    // Preload landing frames + IoU traces for all 4 cases first, then remaining playback frames
    if (window.preloadSOIImages) {
      const priority = [];
      const rest = [];
      curated.forEach((item) => {
        if (item.steps && item.steps[1]) priority.push(item.steps[1].img);
        if (item.iou_plot) priority.push(item.iou_plot);
        (item.steps || []).forEach((s, i) => {
          if (i !== 1 && s.img) rest.push(s.img);
        });
      });
      window.preloadSOIImages([...priority, ...rest]);
    }

    function stopPlay() {
      state.playing = false;
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
    }

    function togglePlay() {
      if (state.playing) {
        stopPlay();
        render();
        return;
      }
      state.playing = true;
      render();
      state.timer = setInterval(() => {
        const c = curated[state.idx];
        state.stepIdx = (state.stepIdx + 1) % c.steps.length;
        render();
      }, 1350);
    }

    function render() {
      const isZh = (window.getSOILang ? window.getSOILang() : "en") === "zh";
      const c = curated[state.idx];
      const st = c.steps[state.stepIdx] || c.steps[0];
      const bx = st.boxes || {};

      const isVlt = c.kind === "vlt";
      const baseColor = isVlt ? "#8b5cf6" : "#2563eb";
      const guidedColor = isVlt ? "#dc2626" : "#f59e0b";

      const overlaySVG = bx.gt
        ? `<svg class="vector-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            ${svgRect(bx.gt, `fill="none" stroke="#22c55e" stroke-width="2.0" vector-effect="non-scaling-stroke"`)}
            ${svgRect(bx.base, `fill="none" stroke="${baseColor}" stroke-width="1.8" vector-effect="non-scaling-stroke"`)}
            ${bx.mllm ? svgRect(bx.mllm, `fill="none" stroke="${guidedColor}" stroke-width="2.0" stroke-dasharray="5 3" vector-effect="non-scaling-stroke"`) : svgRect(bx.guided, `fill="none" stroke="${guidedColor}" stroke-width="1.8" vector-effect="non-scaling-stroke"`)}
          </svg>`
        : "";

      const legend = isVlt
        ? isZh
          ? [
              ["#22c55e", "真值 GT"],
              ["#8b5cf6", "原文本 (Original)"],
              ["#dc2626", "SOI 文本"],
            ]
          : [
              ["#22c55e", "Ground Truth"],
              ["#8b5cf6", "Original Text"],
              ["#dc2626", "SOI Text"],
            ]
        : isZh
        ? [
            ["#22c55e", "真值 GT"],
            ["#2563eb", "原生 RGB"],
            ["#f59e0b", "+MLLM-SR（写回帧为虚线）"],
          ]
        : [
            ["#22c55e", "Ground Truth"],
            ["#2563eb", "Native RGB"],
            ["#f59e0b", "+MLLM-SR (dashed = write-back)"],
          ];

      root.innerHTML = `
        <div class="seg-bar seg-bar-4">
          ${curated
            .map(
              (item, i) => `
            <button type="button" class="seg-tab ${i === state.idx ? "active" : ""}" data-cidx="${i}">
              <span>${isZh ? item.tab_zh : item.tab_en}</span>
              <small>${item.sub}</small>
            </button>`
            )
            .join("")}
        </div>

        <div class="case-grid">
          <div>
            <div class="case-frame-bar">
              <span style="font-family:var(--font-mono);font-size:0.78rem;font-weight:700;color:var(--ink-secondary);">${c.seq} · ${c.tracker}</span>
              <span class="case-status-pill ${st.highlight ? "highlight" : ""}">${st.label} · ${isZh ? st.tag_zh : st.tag_en}</span>
            </div>

            <div class="case-main-frame">
              <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(st.img) : st.img}" data-orig-src="${st.img}" alt="${c.seq} ${st.label}" />
              ${overlaySVG}
              <span class="raw-seq-badge">${st.label.split(" ")[0]}</span>
            </div>

            <div class="case-playback-bar">
              <button type="button" class="play-btn" id="case-play-btn">
                ${state.playing ? (isZh ? "⏸ 暂停" : "⏸ Pause") : isZh ? "▶ 播放" : "▶ Play"}
              </button>
              <div class="step-strip">
                ${c.steps
                  .map(
                    (s, i) => `
                  <button type="button" class="step-btn ${s.highlight ? "highlight" : ""} ${i === state.stepIdx ? "active" : ""}" data-step="${i}">
                    ${s.label.split(" ")[0]}
                  </button>`
                  )
                  .join("")}
              </div>
            </div>

            <div class="legend-strip">
              ${legend
                .map(([col, txt]) => `<span class="legend-item"><span class="legend-swatch" style="background:${col};"></span>${txt}</span>`)
                .join("")}
            </div>
          </div>

          <div class="case-right">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
              <span class="outcome-pill ${c.outcome}">${isZh ? c.badge_zh : c.badge_en}</span>
              <span style="font-family:var(--font-mono);font-size:0.76rem;font-weight:700;color:var(--ink-secondary);">${isZh ? c.metric_zh : c.metric_en}</span>
            </div>

            <div class="iou-trace-wrap figure-img-wrap" data-lightbox="${c.iou_plot}" data-caption="${c.seq} — ${isZh ? c.metric_zh : c.metric_en}">
              <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(c.iou_plot) : c.iou_plot}" data-orig-src="${c.iou_plot}" alt="${c.seq} IoU trace" />
              <span class="zoom-pill">${isZh ? "点击放大" : "Zoom"}</span>
            </div>

            <div class="case-quote">${isZh ? c.text_zh : c.text_en}</div>
            <p class="case-note">${isZh ? c.takeaway_zh : c.takeaway_en}</p>
          </div>
        </div>
      `;

      root.querySelectorAll("[data-cidx]").forEach((b) =>
        b.addEventListener("click", () => {
          stopPlay();
          state.idx = Number(b.getAttribute("data-cidx"));
          state.stepIdx = 1;
          render();
        })
      );
      root.querySelectorAll("[data-step]").forEach((b) =>
        b.addEventListener("click", () => {
          stopPlay();
          state.stepIdx = Number(b.getAttribute("data-step"));
          render();
        })
      );
      const pb = root.querySelector("#case-play-btn");
      if (pb) pb.addEventListener("click", togglePlay);
      if (window.wireResilientImages) window.wireResilientImages(root);
    }

    render();
    document.addEventListener("soibench:langchange", render);
  };
})();
