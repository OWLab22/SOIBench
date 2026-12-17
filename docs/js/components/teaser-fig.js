/**
 * Redesigned Web Fig. 1 — Top-Venue (Nature Machine Intelligence × CVPR 2025 DAM4SAM/SAM 2)
 * Bilingual, vector-crisp SVG overlays over real 16:9 sheep sequence frames.
 */
(function () {
  const BOXES = {
    f1: { img: "assets/teaser/teaser_f1.webp", gt: [6.25, 20.0, 40.0, 55.62] },
    f880: {
      img: "assets/teaser/teaser_f880.webp",
      gt: [25.75, 36.25, 40.75, 49.0],
      drift: [5.87, 35.0, 28.5, 53.12],
      oimMask: [4.38, 33.5, 21.25, 55.62],
      black: [54.5, 37.5, 40.0, 50.0],
      mother: [21.2, 2.0, 44.5, 72.0],
    },
    f882: {
      img: "assets/teaser/teaser_f882.webp",
      gt: [25.75, 36.25, 40.75, 49.0],
      drift: [5.87, 35.0, 28.5, 53.12],
    },
    f2097: {
      img: "assets/teaser/teaser_f2097.webp",
      gt: [17.5, 20.62, 20.0, 51.88],
      drift: [58.13, 22.5, 35.0, 47.5],
    },
  };

  function svgRect([x, y, w, h], attrs) {
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="1.6" ${attrs} />`;
  }

  function renderFrame({ img, overlays, status, statusKind, frameBadge, highlightBorder }) {
    const borderCls = highlightBorder ? ` teaser-frame-ring-${highlightBorder}` : "";
    return `
      <div class="teaser-frame-card${borderCls}">
        <div class="teaser-frame-media">
          <img src="${window.resolveSOIAsset ? window.resolveSOIAsset(img) : img}" data-orig-src="${img}" alt="${frameBadge || "Tracking frame"}" />
          <svg class="teaser-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <pattern id="oim-hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="4" height="4" fill="rgba(30,41,59,0.58)" />
                <line x1="0" y1="0" x2="0" y2="4" stroke="rgba(255,255,255,0.28)" stroke-width="1.2" />
              </pattern>
            </defs>
            ${overlays}
          </svg>
          ${frameBadge ? `<span class="teaser-fbadge">${frameBadge}</span>` : ""}
        </div>
        ${status ? `<div class="teaser-fstatus is-${statusKind || "neutral"}">${status}</div>` : ""}
      </div>`;
  }

  function renderDots(marks, labels) {
    return `
      <div class="teaser-criteria">
        ${marks
          .map((m, i) => {
            const cls = m === "yes" ? "yes" : m === "no" ? "no" : "na";
            const sym = m === "yes" ? "✓" : m === "no" ? "✕" : "–";
            return `
            <div class="crit-item">
              <span class="crit-dot ${cls}">${sym}</span>
              <span class="crit-lbl">${labels[i]}</span>
            </div>`;
          })
          .join("")}
      </div>`;
  }

  window.initTeaserFigure = function (rootId) {
    const root = document.getElementById(rootId);
    if (!root) return;

    let focusTrack = "all"; // all | a | b | c

    function render() {
      const isZh = (window.getSOILang ? window.getSOILang() : "en") === "zh";

      const t = isZh
        ? {
            priorTag: "既有视角",
            priorTitle: "仅靠跟踪器内部视觉匹配",
            priorStep1: "模板 ⇄ 搜索",
            priorStep2: "竞争多峰",
            priorStep3: "身份飘移",
            oursTag: "本文视角",
            oursTitle: "引入外部判别式文本指引",
            oursStep1: "跟踪 + L4 线索",
            oursStep2: "绑定目标",
            oursStep3: "写回状态保持",

            initBadge: "第 #1 帧 · 初始化",
            initCap: "原描述：“the little white sheep”",
            convSpan: "2–879 帧 · 同类聚集",
            onsetBadge: "第 #880 帧 · 相似物体干扰",
            onsetCap: "哪一只才是目标小白羊？外观与原描述均无法区分",

            filterAll: "全部对比",
            filterA: "(a) 纯视觉",
            filterB: "(b) OIM 掩蔽",
            filterC: "(c) 文本指引",

            colMethod: "方法 / 外部指引",
            col881: "第 #881 帧 · 干预瞬间",
            col882: "第 #882 帧 · 下一帧",
            col2097: "第 #2097 帧 · 长程检验",
            colCrit: "实用性三准则",
            critLabels: ["无真值", "绑目标", "写状态"],

            aTitle: "(a) 视觉跟踪基线",
            aSub: "无外部指引",
            a881: "飘移失跟",
            a882: "持续失跟",
            a2097: "彻底丢失",

            bTitle: "(b) 视觉掩蔽 (OIM)",
            bSub: "输入层掩蔽干扰物",
            b881: "掩蔽纠偏",
            b882: "撤掩蔽即回漂",
            b2097: "再次丢失",

            cTitle: "(c) 判别式文本 (本文)",
            cSub: "SOIBench + MLLM-SR",
            cCueLabel: "L4 判别式线索",
            cCueText: "“目标位于羊群中间，左侧紧邻一只相似小白羊……”",
            cWrite: "显式定位 → 写回状态",
            c881: "文本纠偏锁定",
            c882: "状态持续生效",
            c2097: "千帧后仍锁定 ✓",

            legGT: "真值目标框 (GT)",
            legPred: "跟踪器预测框",
            legMask: "OIM 视觉掩蔽区",
            legText: "L4 判别式文本写回",
            figCap: "图 1 — 相似物体干扰（SOI）下的外部判别式指引视角。相比强化内部外观匹配，本文对比纯视觉跟踪、视觉掩蔽（OIM）与判别式文本指引：OIM 在撤除掩蔽的下一帧（#882）即发生回漂，而绑定目标实例并写回跟踪器状态的判别式文本可稳定保持至第 #2097 帧之后。",
          }
        : {
            priorTag: "Prior Focus",
            priorTitle: "Closed-Loop Visual Matching",
            priorStep1: "Template ⇄ Search",
            priorStep2: "Competing Peaks",
            priorStep3: "Drift",
            oursTag: "Our Perspective",
            oursTitle: "External Discriminative Guidance",
            oursStep1: "Tracker + L4 Cue",
            oursStep2: "Bind Target",
            oursStep3: "State Write-Back",

            initBadge: "Frame #1 · Init",
            initCap: 'Original text: "the little white sheep"',
            convSpan: "frames 2–879 · SOI",
            onsetBadge: "Frame #880 · SOI Onset",
            onsetCap: "Which little white sheep is the target?",

            filterAll: "All Tracks",
            filterA: "(a) Visual Only",
            filterB: "(b) OIM Mask",
            filterC: "(c) Text Guidance",

            colMethod: "Paradigm",
            col881: "Frame #881 · Intervention",
            col882: "Frame #882 · Next Frame",
            col2097: "Frame #2097 · Long-Term",
            colCrit: "Practicality",
            critLabels: ["No GT", "Binds", "Persists"],

            aTitle: "(a) Visual Tracking",
            aSub: "No external cue",
            a881: "Drifted to Distractor",
            a882: "Target Lost",
            a2097: "Target Lost",

            bTitle: "(b) Visual Mask (OIM)",
            bSub: "Input-level masking",
            b881: "Masked · Corrected",
            b882: "Unmasked · Reverts",
            b2097: "Target Lost",

            cTitle: "(c) Discriminative Text",
            cSub: "SOIBench + MLLM-SR",
            cCueLabel: "L4 Discriminative Cue",
            cCueText: '"in the middle of a flock, with a similar white sheep on its left..."',
            cWrite: "Rectified → Tracker State",
            c881: "Text-Guided Fix",
            c882: "State Persists",
            c2097: "Target Retained ✓",

            legGT: "Ground Truth",
            legPred: "Tracker Prediction",
            legMask: "OIM Visual Mask",
            legText: "L4 Text State Write-Back",
            figCap: "Fig. 1 — External discriminative guidance under similar-object interference (SOI). Unlike closed-loop visual matching or transient input masking (OIM, which reverts immediately at frame #882 once unmasked), discriminative text bound to the target and written back into the tracker state carries over past frame #2097.",
          };

      const S_GT = `fill="none" stroke="#22c55e" stroke-width="1.9" vector-effect="non-scaling-stroke"`;
      const S_PRED = `fill="none" stroke="#2563eb" stroke-width="1.9" vector-effect="non-scaling-stroke"`;
      const S_PRED_OK = `fill="rgba(37,99,235,0.06)" stroke="#2563eb" stroke-width="1.9" vector-effect="non-scaling-stroke"`;
      const S_CAND1 = `fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"`;
      const S_CAND2 = `fill="none" stroke="#c2412d" stroke-width="1.8" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"`;
      const S_CAND3 = `fill="none" stroke="#a855f7" stroke-width="1.6" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"`;
      const S_MASK = `fill="url(#oim-hatch)" stroke="rgba(255,255,255,0.75)" stroke-width="1.2" vector-effect="non-scaling-stroke"`;

      // Offset slightly when blue prediction aligns with green GT so both lines stay crisp
      const gtAligned = (b) => [b[0] + 0.9, b[1] + 0.9, b[2] - 1.8, b[3] - 1.8];

      const dimCls = (id) => (focusTrack !== "all" && focusTrack !== id ? " is-dimmed" : "");

      root.innerHTML = `
        <div class="teaser-shell">
          <!-- Top Zone: Crisp Paradigm Contrast (Nature Machine Intelligence Style) -->
          <div class="teaser-paradigm-grid">
            <div class="paradigm-card is-prior">
              <div class="paradigm-head">
                <span class="paradigm-tag">${t.priorTag}</span>
                <strong>${t.priorTitle}</strong>
              </div>
              <div class="paradigm-flow">
                <span class="pnode">${t.priorStep1}</span>
                <span class="parrow">→</span>
                <span class="pnode is-warn">${t.priorStep2}</span>
                <span class="parrow">→</span>
                <span class="pnode is-bad">✕ ${t.priorStep3}</span>
              </div>
            </div>

            <div class="paradigm-card is-ours">
              <div class="paradigm-head">
                <span class="paradigm-tag is-ours">${t.oursTag}</span>
                <strong>${t.oursTitle}</strong>
              </div>
              <div class="paradigm-flow">
                <span class="pnode is-coral">${t.oursStep1}</span>
                <span class="parrow">→</span>
                <span class="pnode is-good">${t.oursStep2}</span>
                <span class="parrow">→</span>
                <span class="pnode is-good-solid">✓ ${t.oursStep3}</span>
              </div>
            </div>
          </div>

          <!-- Middle Zone: Shared Sequence Setup (Frame #1 -> Frame #880) -->
          <div class="teaser-setup-band">
            <div class="teaser-setup-item">
              ${renderFrame({
                img: BOXES.f1.img,
                overlays: svgRect(BOXES.f1.gt, S_GT),
                frameBadge: t.initBadge,
              })}
              <div class="setup-caption">${t.initCap}</div>
            </div>

            <div class="teaser-connector" aria-hidden="true">
              <span class="connector-pill">${t.convSpan}</span>
              <svg width="100%" height="18" viewBox="0 0 160 18" fill="none">
                <line x1="6" y1="9" x2="146" y2="9" stroke="#9ca3af" stroke-width="1.8" stroke-dasharray="4 3" />
                <polyline points="140,4 150,9 140,14" stroke="#6b7280" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none" />
              </svg>
            </div>

            <div class="teaser-setup-item">
              ${renderFrame({
                img: BOXES.f880.img,
                overlays:
                  svgRect(BOXES.f880.drift, S_CAND1) +
                  svgRect(BOXES.f880.gt, S_CAND2) +
                  svgRect(BOXES.f880.black, S_CAND3),
                frameBadge: t.onsetBadge,
              })}
              <div class="setup-caption is-alert">${t.onsetCap}</div>
            </div>
          </div>

          <!-- Filter & Legend Toolbar -->
          <div class="teaser-toolbar">
            <div class="teaser-filter-group" role="group">
              ${[
                ["all", t.filterAll],
                ["a", t.filterA],
                ["b", t.filterB],
                ["c", t.filterC],
              ]
                .map(
                  ([id, lbl]) =>
                    `<button type="button" class="teaser-filter-btn ${focusTrack === id ? "active" : ""}" data-tf="${id}">${lbl}</button>`
                )
                .join("")}
            </div>
            <div class="legend-strip">
              <span class="legend-item"><span class="legend-swatch" style="background:#22c55e;"></span>${t.legGT}</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#2563eb;"></span>${t.legPred}</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#64748b;"></span>${t.legMask}</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#c2412d;"></span>${t.legText}</span>
            </div>
          </div>

          <!-- Bottom Main Stage: Aligned 3-Track Storyboard (CVPR 2025 DAM4SAM / SAM 2 Style) -->
          <div class="teaser-matrix">
            <div class="teaser-col-heads">
              <div>${t.colMethod}</div>
              <div>${t.col881}</div>
              <div>${t.col882}</div>
              <div>${t.col2097}</div>
              <div style="text-align:center;">${t.colCrit}</div>
            </div>

            <!-- Row (a): Visual Tracking -->
            <div class="teaser-row${dimCls("a")}" data-row="a">
              <div class="teaser-row-meta">
                <strong>${t.aTitle}</strong>
                <span>${t.aSub}</span>
              </div>
              ${renderFrame({
                img: BOXES.f880.img,
                overlays: svgRect(BOXES.f880.gt, S_GT) + svgRect(BOXES.f880.drift, S_PRED),
                status: t.a881,
                statusKind: "bad",
              })}
              ${renderFrame({
                img: BOXES.f882.img,
                overlays: svgRect(BOXES.f882.gt, S_GT) + svgRect(BOXES.f882.drift, S_PRED),
                status: t.a882,
                statusKind: "bad",
              })}
              ${renderFrame({
                img: BOXES.f2097.img,
                overlays: svgRect(BOXES.f2097.gt, S_GT) + svgRect(BOXES.f2097.drift, S_PRED),
                status: t.a2097,
                statusKind: "bad",
              })}
              ${renderDots(["na", "na", "na"], t.critLabels)}
            </div>

            <!-- Row (b): Visual Mask (OIM) -->
            <div class="teaser-row${dimCls("b")}" data-row="b">
              <div class="teaser-row-meta">
                <strong>${t.bTitle}</strong>
                <span>${t.bSub}</span>
              </div>
              ${renderFrame({
                img: BOXES.f880.img,
                overlays:
                  svgRect(BOXES.f880.oimMask, S_MASK) +
                  svgRect(BOXES.f880.gt, S_GT) +
                  svgRect(gtAligned(BOXES.f880.gt), S_PRED_OK),
                status: t.b881,
                statusKind: "warn",
              })}
              ${renderFrame({
                img: BOXES.f882.img,
                overlays: svgRect(BOXES.f882.gt, S_GT) + svgRect(BOXES.f882.drift, S_PRED),
                status: t.b882,
                statusKind: "bad",
              })}
              ${renderFrame({
                img: BOXES.f2097.img,
                overlays: svgRect(BOXES.f2097.gt, S_GT) + svgRect(BOXES.f2097.drift, S_PRED),
                status: t.b2097,
                statusKind: "bad",
              })}
              ${renderDots(["no", "no", "no"], t.critLabels)}
            </div>

            <!-- Row (c): Discriminative Text (SOIBench + MLLM-SR) -->
            <div class="teaser-row is-hero-row${dimCls("c")}" data-row="c">
              <div class="teaser-row-meta">
                <strong>${t.cTitle}</strong>
                <span>${t.cSub}</span>
              </div>
              ${renderFrame({
                img: BOXES.f880.img,
                overlays: svgRect(BOXES.f880.gt, S_GT) + svgRect(gtAligned(BOXES.f880.gt), S_PRED_OK),
                status: t.c881,
                statusKind: "good",
                highlightBorder: "coral",
              })}
              ${renderFrame({
                img: BOXES.f882.img,
                overlays: svgRect(BOXES.f882.gt, S_GT) + svgRect(gtAligned(BOXES.f882.gt), S_PRED_OK),
                status: t.c882,
                statusKind: "good",
                highlightBorder: "good",
              })}
              ${renderFrame({
                img: BOXES.f2097.img,
                overlays: svgRect(BOXES.f2097.gt, S_GT) + svgRect(gtAligned(BOXES.f2097.gt), S_PRED_OK),
                status: t.c2097,
                statusKind: "good",
                highlightBorder: "good",
              })}
              ${renderDots(["yes", "yes", "yes"], t.critLabels)}

              <!-- Integrated L4 Text Cue Callout Strip -->
              <div class="teaser-l4-strip">
                <span class="teaser-l4-tag">${t.cCueLabel}</span>
                <span class="teaser-l4-quote">${t.cCueText}</span>
                <span class="teaser-l4-arrow">${t.cWrite}</span>
              </div>
            </div>
          </div>
        </div>
        <figcaption class="figure-caption">${t.figCap}</figcaption>
      `;

      root.querySelectorAll("[data-tf]").forEach((btn) =>
        btn.addEventListener("click", () => {
          focusTrack = btn.getAttribute("data-tf");
          render();
        })
      );
      root.querySelectorAll("[data-row]").forEach((row) =>
        row.addEventListener("click", () => {
          const id = row.getAttribute("data-row");
          focusTrack = focusTrack === id ? "all" : id;
          render();
        })
      );
      if (window.wireResilientImages) window.wireResilientImages(root);
    }

    render();
    document.addEventListener("soibench:langchange", render);
  };
})();
