/**
 * Focused 3-Tab Key Empirical Findings Board
 * Curated to the paper's 3 highest-signal findings (no bloated full-table dump).
 */
(function () {
  function fmtDelta(v) {
    if (v === null || v === undefined) return "—";
    const sign = v > 0 ? "+" : v < 0 ? "−" : "";
    return `${sign}${Math.abs(v).toFixed(2)}`;
  }

  function renderFallbackBars(container, items) {
    const maxAbs = Math.max(1, ...items.map((x) => Math.abs(x.val)));
    container.innerHTML = `
      <div style="padding:12px 6px;display:flex;flex-direction:column;gap:7px;max-height:410px;overflow-y:auto;">
        ${items
          .map((it) => {
            const pct = Math.min(100, (Math.abs(it.val) / maxAbs) * 100);
            const color = it.color || "#3b6ea5";
            return `
            <div style="display:grid;grid-template-columns:160px 1fr 68px;align-items:center;gap:10px;font-size:0.78rem;">
              <span style="font-weight:600;color:var(--ink-primary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${it.name}</span>
              <div style="background:var(--bg-subtle);height:14px;border-radius:4px;overflow:hidden;">
                <div style="width:${pct.toFixed(1)}%;height:100%;background:${color};border-radius:4px;"></div>
              </div>
              <span style="font-family:var(--font-mono);text-align:right;font-weight:700;color:${color};">${it.val.toFixed(2)}</span>
            </div>`;
          })
          .join("")}
      </div>`;
  }

  window.initMetricsBoard = async function (rootId) {
    const root = document.getElementById(rootId);
    if (!root) return;

    let db = null;
    try {
      const res = await fetch("data/metrics.json");
      db = await res.json();
    } catch (e) {
      root.innerHTML = `<p style="color:var(--neg)">Failed to load metrics.json</p>`;
      return;
    }

    const state = {
      tab: "main", // main | noise | grounding
      metric: "miou", // miou | auc
      showMinusL4: true,
    };

    let chartInstance = null;

    function drawChart(chartEl, isZh) {
      if (chartInstance) {
        chartInstance.dispose();
        chartInstance = null;
      }

      const hasECharts = typeof window.echarts !== "undefined";

      if (state.tab === "main") {
        const useMiou = state.metric === "miou";
        const all = [
          ...db.vlt.map((r) => ({
            name: r.tracker,
            group: "VLT",
            full: useMiou ? r.soi_miou.delta : r.guided.d_auc,
            noL4: useMiou
              ? +(r.soi_miou.delta + r.minus_l4.d_miou).toFixed(2)
              : +(r.guided.d_auc + r.minus_l4.d_auc).toFixed(2),
          })),
          ...db.mllmsr.map((r) => ({
            name: r.tracker,
            group: "MLLM-SR",
            full: useMiou ? r.soi_miou.delta : r.guided.d_auc,
            noL4: useMiou
              ? +(r.soi_miou.delta + r.minus_l4.d_miou).toFixed(2)
              : +(r.guided.d_auc + r.minus_l4.d_auc).toFixed(2),
          })),
        ];

        if (!hasECharts) {
          renderFallbackBars(
            chartEl,
            all.map((d) => ({
              name: d.name,
              val: d.full,
              color: d.group === "MLLM-SR" ? "#c2412d" : "#4e79a7",
            }))
          );
          return;
        }

        chartInstance = window.echarts.init(chartEl);
        const series = [
          {
            name: isZh ? "VLT 完整 SOI (14 配置)" : "VLT Full SOI (14 configs)",
            type: "bar",
            stack: "full",
            itemStyle: { color: "#4e79a7", borderRadius: [4, 4, 0, 0] },
            data: all.map((d) =>
              d.group === "VLT"
                ? {
                    value: d.full,
                    itemStyle: {
                      color: d.full >= 0 ? "#4e79a7" : "#94a3b8",
                      borderRadius: d.full >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4],
                    },
                  }
                : null
            ),
            barMaxWidth: 20,
          },
          {
            name: isZh ? "MLLM-SR 完整 SOI (10 配置)" : "MLLM-SR Full SOI (10 configs)",
            type: "bar",
            stack: "full",
            itemStyle: { color: "#c2412d", borderRadius: [4, 4, 0, 0] },
            data: all.map((d) => (d.group === "MLLM-SR" ? d.full : null)),
            barMaxWidth: 20,
          },
        ];
        if (state.showMinusL4) {
          series.push({
            name: isZh ? "移除 L4 (−L4)" : "Without L4 (−L4)",
            type: "scatter",
            symbolSize: 8,
            itemStyle: { color: "#111827", borderColor: "#ffffff", borderWidth: 1.5 },
            data: all.map((d) => d.noL4),
            z: 5,
          });
        }
        chartInstance.setOption({
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (params) => {
              const d = all[params[0].dataIndex];
              const l4Diff = (d.full - d.noL4).toFixed(2);
              return `<strong>${d.name}</strong> (${d.group})<br/>
                Full (L1–L4): <b>${fmtDelta(d.full)}</b><br/>
                −L4 (L1–L3): <b>${fmtDelta(d.noL4)}</b><br/>
                L4 gain: <b>${fmtDelta(Number(l4Diff))}</b>`;
            },
          },
          legend: { top: 4, textStyle: { fontSize: 12 } },
          grid: { left: 36, right: 16, top: 54, bottom: 16, containLabel: true },
          xAxis: {
            type: "category",
            data: all.map((d) => d.name),
            axisLabel: { rotate: 40, interval: 0, fontSize: 10.5, color: "#4b5563" },
          },
          yAxis: {
            type: "value",
            name: useMiou ? (isZh ? "SOI 帧 ΔmIoU (点)" : "SOI-frame ΔmIoU (pts)") : isZh ? "全序列 ΔAUC (点)" : "Full-seq ΔAUC (pts)",
            nameTextStyle: { align: "left", padding: [0, 0, 6, -24], fontSize: 11, color: "#6b7280" },
            splitLine: { lineStyle: { color: "#eceef2" } },
          },
          series,
        });
      } else if (state.tab === "noise") {
        const useMiou = state.metric === "miou";
        const lvls = ["Clean", "N30", "N50", "N70", "N90"];
        const vltNoJoint = [0, 0, 0, 0, 0];
        const srMean = [0, 0, 0, 0, 0];
        const srNoSeq = [0, 0, 0, 0, 0];

        db.vlt.forEach((r) => {
          if (r.tracker === "JointNLT-B320") return;
          const arr = useMiou ? r.noise_miou : r.noise_auc;
          arr.forEach((v, i) => {
            vltNoJoint[i + 1] += v / (db.vlt.length - 1);
          });
        });
        db.mllmsr.forEach((r) => {
          const arr = useMiou ? r.noise_miou : r.noise_auc;
          arr.forEach((v, i) => {
            srMean[i + 1] += v / db.mllmsr.length;
            if (!r.tracker.startsWith("SeqTrack")) srNoSeq[i + 1] += v / (db.mllmsr.length - 2);
          });
        });
        const sutrackL = [0, ...(useMiou ? db.vlt[7].noise_miou : db.vlt[7].noise_auc)];

        if (!hasECharts) {
          renderFallbackBars(chartEl, [
            { name: "MLLM-SR Mean (N90)", val: srMean[4], color: "#c2412d" },
            { name: "MLLM-SR excl. SeqTrack (N90)", val: srNoSeq[4], color: "#d97706" },
            { name: "VLT Mean excl. JointNLT (N90)", val: vltNoJoint[4], color: "#4e79a7" },
          ]);
          return;
        }

        chartInstance = window.echarts.init(chartEl);
        chartInstance.setOption({
          tooltip: { trigger: "axis" },
          legend: { top: 4, textStyle: { fontSize: 12 } },
          grid: { left: 20, right: 24, top: 56, bottom: 20, containLabel: true },
          xAxis: { type: "category", data: lvls, boundaryGap: false },
          yAxis: {
            type: "value",
            name: useMiou ? (isZh ? "相对清晰 SOI ΔmIoU" : "ΔSOI-frame mIoU vs. Clean") : isZh ? "相对清晰 SOI ΔAUC" : "ΔAUC vs. Clean",
            nameTextStyle: { align: "left", padding: [0, 0, 6, -24], fontSize: 11, color: "#6b7280" },
            splitLine: { lineStyle: { color: "#eceef2" } },
          },
          series: [
            {
              name: isZh ? "MLLM-SR 均值 (10配置全跌)" : "MLLM-SR Mean (10/10 drop)",
              type: "line",
              symbolSize: 8,
              lineStyle: { width: 3.5, color: "#c2412d" },
              itemStyle: { color: "#c2412d" },
              data: srMean.map((v) => +v.toFixed(2)),
            },
            {
              name: isZh ? "MLLM-SR (不含 SeqTrack)" : "MLLM-SR (excl. SeqTrack)",
              type: "line",
              symbolSize: 7,
              lineStyle: { width: 2.2, type: "dashed", color: "#d97706" },
              itemStyle: { color: "#d97706" },
              data: srNoSeq.map((v) => +v.toFixed(2)),
            },
            {
              name: isZh ? "VLT 均值 (不含 JointNLT)" : "VLT Mean (excl. JointNLT)",
              type: "line",
              symbolSize: 7,
              lineStyle: { width: 2.5, color: "#4e79a7" },
              itemStyle: { color: "#4e79a7" },
              data: vltNoJoint.map((v) => +v.toFixed(2)),
            },
            {
              name: "SUTrack-L384 (VLT)",
              type: "line",
              symbolSize: 6,
              lineStyle: { width: 2, type: "dotted", color: "#15803d" },
              itemStyle: { color: "#15803d" },
              data: sutrackL.map((v) => +v.toFixed(2)),
            },
          ],
        });
      } else {
        const g = db.grounding;
        if (!hasECharts) {
          renderFallbackBars(
            chartEl,
            g.map((r) => ({ name: r.locator, val: r.ordinal, color: r.is_human ? "#15803d" : "#c2412d" }))
          );
          return;
        }
        chartInstance = window.echarts.init(chartEl);
        chartInstance.setOption({
          tooltip: {
            trigger: "axis",
            axisPointer: { type: "shadow" },
            formatter: (ps) => {
              const r = g[ps[0].dataIndex];
              return `<strong>${r.locator}</strong><br/>
                Overall (5,560): <b>${r.miou.toFixed(3)}</b><br/>
                Other (5,164): <b>${r.other.toFixed(3)}</b><br/>
                Ordinal (396): <b>${r.ordinal.toFixed(3)}</b> (${fmtDelta(r.d_ord)})<br/>
                Acc@0.75: ${r.acc75}%`;
            },
          },
          legend: { top: 4, textStyle: { fontSize: 12 } },
          grid: { left: 20, right: 20, top: 54, bottom: 20, containLabel: true },
          xAxis: {
            type: "category",
            data: g.map((r) => r.locator),
            axisLabel: { fontSize: 11.5, fontWeight: 600, interval: 0 },
          },
          yAxis: {
            type: "value",
            min: 0,
            max: 1,
            name: "mIoU (0–1)",
            nameTextStyle: { align: "left", padding: [0, 0, 6, -24], fontSize: 11, color: "#6b7280" },
            splitLine: { lineStyle: { color: "#eceef2" } },
          },
          series: [
            {
              name: isZh ? "非序数子集 (5,164 帧)" : "Other Frames (5,164)",
              type: "bar",
              barMaxWidth: 28,
              itemStyle: { color: "#4e79a7", borderRadius: [4, 4, 0, 0] },
              data: g.map((r) => r.other),
            },
            {
              name: isZh ? "序数子集 (396 帧 · 绿=人类)" : "Ordinal Subset (396 · Green = Human)",
              type: "bar",
              barMaxWidth: 28,
              itemStyle: { color: "#c2412d", borderRadius: [4, 4, 0, 0] },
              data: g.map((r) => ({
                value: r.ordinal,
                itemStyle: { color: r.is_human ? "#15803d" : "#c2412d", borderRadius: [4, 4, 0, 0] },
              })),
            },
          ],
        });
      }
    }

    function render() {
      const isZh = (window.getSOILang ? window.getSOILang() : "en") === "zh";

      const tabs = [
        { id: "main", en: "1. Main & −L4 Ablation", sub_en: "VLT 7/7 vs. MLLM-SR 10/10", zh: "① 主对比与 −L4 消融", sub_zh: "VLT 7/7 vs MLLM-SR 10/10" },
        { id: "noise", en: "2. Noise Stress (N30–N90)", sub_en: "Readability Sensitivity", zh: "② 字符噪声压力测试", sub_zh: "N30–N90 可读性检验" },
        { id: "grounding", en: "3. Human vs. MLLM", sub_en: "5,560 Keyframes & Ordinal Gap", zh: "③ 人机独立定位对比", sub_zh: "5,560 帧与序数鸿沟" },
      ];

      const summaries = {
        main: isZh
          ? [
              ["+0.86 vs +0.05", "全序列 ΔAUC（MLLM-SR vs VLT）"],
              ["+3.32 vs +0.17", "SOI 帧 ΔmIoU（10/10 显著为正）"],
              ["+0.86 → +0.33", "移除 L4 后 MLLM-SR 增益骤降"],
            ]
          : [
              ["+0.86 vs +0.05", "Mean ΔAUC (MLLM-SR vs. VLT)"],
              ["+3.32 vs +0.17", "SOI-frame ΔmIoU (10/10 significant)"],
              ["+0.86 → +0.33", "MLLM-SR ΔAUC drop without L4"],
            ],
        noise: isZh
          ? [
              ["−3.65 mIoU", "N90 下 MLLM-SR 均值暴跌（10/10 下降）"],
              ["10 / 10 跌破原生", "N90 乱码使 MLLM-SR 低于原生 RGB"],
              ["±1 AUC 内波动", "14 个 VLT 中 10 个对字符破坏迟钝"],
            ]
          : [
              ["−3.65 mIoU", "MLLM-SR N90 mean drop (10/10 down)"],
              ["Below Native RGB", "All 10 MLLM-SR configs at N90"],
              ["Within ±1 AUC", "10 / 14 VLT configs barely react"],
            ],
        grounding: isZh
          ? [
              ["0.809 vs 0.673", "5,560 关键帧总 mIoU（人 vs 最强 MLLM）"],
              ["0.846 vs 0.563", "396 帧序数子集（人机差距翻倍至 0.283）"],
              ["75.7% vs 56.0%", "高精度 Acc@0.75 仍有近 20 点鸿沟"],
            ]
          : [
              ["0.809 vs 0.673", "Overall mIoU across 5,560 keyframes"],
              ["0.846 vs 0.563", "396 ordinal frames (gap doubles to 0.283)"],
              ["75.7% vs 56.0%", "Acc@0.75 precision gap remains ~20 pts"],
            ],
      };

      const captions = {
        main: isZh
          ? "仅展示跨范式核心对比：MLLM-SR（红）全线提升且移除 L4（黑点）后大幅回落；VLT（蓝/灰）正负抵消且对 L4 反应微弱。完整分源、SOI-RT 与 OIM 细表详见论文 PDF。"
          : "MLLM-SR (coral) improves every configuration and relies strongly on L4 (black dots), whereas VLT trackers (blue/gray) split evenly. Full per-source, SOI-RT, and OIM tables are in the paper.",
        noise: isZh
          ? "随机字符替换（N30→N90）检验模型是否真正读懂文本：MLLM-SR 随可读性降低单调下跌，而多数 VLT 几乎不受影响。"
          : "Random character replacement (N30→N90) tests true text reading: MLLM-SR degrades monotonically as text turns unreadable, whereas most VLT trackers remain flat.",
        grounding: isZh
          ? "脱离跟踪器单帧评测：所有 MLLM 在 396 帧序数线索子集上暴跌 0.11–0.19，而独立人类盲标反而升至 0.846。"
          : "Standalone single-frame grounding: every MLLM drops 0.11–0.19 mIoU on ordinal cues while blind human localizers climb to 0.846.",
      };

      const showMetricToggle = state.tab !== "grounding";

      root.innerHTML = `
        <div class="seg-bar seg-bar-3">
          ${tabs
            .map(
              (t) => `
            <button type="button" class="seg-tab ${state.tab === t.id ? "active" : ""}" data-btab="${t.id}">
              <span>${isZh ? t.zh : t.en}</span>
              <small>${isZh ? t.sub_zh : t.sub_en}</small>
            </button>`
            )
            .join("")}
        </div>

        <div class="results-summary-row">
          ${summaries[state.tab]
            .map(
              ([num, desc]) => `
            <div class="result-highlight">
              <strong>${num}</strong>
              <span>${desc}</span>
            </div>`
            )
            .join("")}
        </div>

        ${
          showMetricToggle
            ? `
          <div class="board-toolbar">
            <div class="sub-toggle-group">
              <button type="button" class="sub-toggle ${state.metric === "miou" ? "active" : ""}" data-bmetric="miou">${isZh ? "SOI 帧 mIoU" : "SOI-frame mIoU"}</button>
              <button type="button" class="sub-toggle ${state.metric === "auc" ? "active" : ""}" data-bmetric="auc">${isZh ? "全序列 AUC" : "Full-seq AUC"}</button>
            </div>
            ${
              state.tab === "main"
                ? `<label style="font-size:0.8rem;font-weight:600;color:var(--ink-secondary);display:inline-flex;align-items:center;gap:6px;cursor:pointer;">
                     <input type="checkbox" id="toggle-minus-l4" ${state.showMinusL4 ? "checked" : ""} />
                     ${isZh ? "显示 −L4 消融黑点" : "Show −L4 markers"}
                   </label>`
                : ""
            }
          </div>`
            : ""
        }

        <div class="chart-stage" id="soibench-echarts"></div>
        <p class="chart-caption">${captions[state.tab]}</p>
      `;

      const chartEl = root.querySelector("#soibench-echarts");
      drawChart(chartEl, isZh);

      root.querySelectorAll("[data-btab]").forEach((btn) =>
        btn.addEventListener("click", () => {
          state.tab = btn.getAttribute("data-btab");
          render();
        })
      );
      root.querySelectorAll("[data-bmetric]").forEach((btn) =>
        btn.addEventListener("click", () => {
          state.metric = btn.getAttribute("data-bmetric");
          render();
        })
      );
      const chk = root.querySelector("#toggle-minus-l4");
      if (chk) {
        chk.addEventListener("change", () => {
          state.showMinusL4 = chk.checked;
          drawChart(chartEl, isZh);
        });
      }
    }

    render();
    window.addEventListener("resize", () => {
      if (chartInstance) chartInstance.resize();
    });
    if (typeof window.echarts === "undefined") {
      window.addEventListener("load", () => {
        if (typeof window.echarts !== "undefined") render();
      });
    }
    document.addEventListener("soibench:langchange", render);
  };
})();
