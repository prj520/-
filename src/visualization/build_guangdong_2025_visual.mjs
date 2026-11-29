import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = fileURLToPath(new URL("../..", import.meta.url));
const outputDir = path.join(root, "docs", "reports", "energy_structure");
const figureDir = path.join(root, "outputs", "figures");
const assetsDir = path.join(root, "data_raw", "assets", "gem");
const outputPath = `${outputDir}/广东能源结构_2025至2026上半年_风光地市分布可视化.xlsx`;
const previewPath = `${figureDir}/广东能源结构_综合总览.png`;
const font = "Microsoft YaHei";

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(figureDir, { recursive: true });

const wb = Workbook.create();
const dashboard = wb.worksheets.add("综合总览");
const overview = wb.worksheets.add("2025装机结构");
const spatial = wb.worksheets.add("风光空间参考");
const city = wb.worksheets.add("地市综合统计");
const sources = wb.worksheets.add("来源与口径");

const navy = "#17324D";
const blue = "#2B6CB0";
const cyan = "#0E7490";
const green = "#2F855A";
const amber = "#D69E2E";
const red = "#C05640";
const ink = "#1F2937";
const muted = "#5B6573";
const paleBlue = "#EAF2F8";
const paleGreen = "#EAF7EF";
const paleAmber = "#FFF7E6";
const line = "#D6DEE6";

const titleFmt = {
  fill: navy,
  font: { name: font, size: 18, bold: true, color: "#FFFFFF" },
  verticalAlignment: "center",
};
const sectionFmt = {
  fill: paleBlue,
  font: { name: font, size: 11, bold: true, color: navy },
  verticalAlignment: "center",
};
const headerFmt = {
  fill: navy,
  font: { name: font, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
const bodyFmt = {
  font: { name: font, size: 10, color: ink },
  verticalAlignment: "center",
  wrapText: true,
};
const border = { preset: "all", style: "thin", color: line };

// ---------- Combined dashboard ----------
dashboard.showGridLines = false;
dashboard.tabColor = navy;
dashboard.mergeCells("A1:P1");
dashboard.getRange("A1:P1").values = [["广东能源结构与风光空间分布综合总览"]];
dashboard.getRange("A1:P1").format = { ...titleFmt, rowHeight: 36 };
dashboard.mergeCells("A2:P2");
dashboard.getRange("A2:P2").values = [["完整基准：2025年12月31日统调装机｜阶段更新：2026年6月30日统调装机｜空间参考：GEM运行项目（投运年不晚于2025年）"]];
dashboard.getRange("A2:P2").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, color: muted, italic: true },
  verticalAlignment: "center",
  rowHeight: 25,
};

const dashboardKpis = [
  ["A4:D4", "A5:D6", "2025年末总统调装机", "260.78 GW", paleBlue, navy],
  ["E4:H4", "E5:H6", "2025年末风电+光伏", "79.73 GW｜30.6%", paleGreen, green],
  ["I4:L4", "I5:L6", "2026年6月底风电+光伏", "87.20 GW｜31.6%", paleGreen, green],
  ["M4:P4", "M5:P6", "2026上半年风光容量变化", "+9.4%", paleAmber, red],
];
for (const [labelRange, valueRange, label, value, fill, color] of dashboardKpis) {
  dashboard.mergeCells(labelRange);
  dashboard.mergeCells(valueRange);
  dashboard.getRange(labelRange).values = [[label]];
  dashboard.getRange(valueRange).values = [[value]];
  dashboard.getRange(labelRange).format = {
    fill,
    font: { name: font, size: 9, bold: true, color: muted },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: border,
  };
  dashboard.getRange(valueRange).format = {
    fill,
    font: { name: font, size: 15, bold: true, color },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: border,
  };
}

dashboard.mergeCells("A8:E8");
dashboard.getRange("A8:E8").values = [["2025年底完整统调装机结构"]];
dashboard.getRange("A8:E8").format = { ...sectionFmt, rowHeight: 25 };
dashboard.getRange("A9:E9").values = [["类型", "容量（万千瓦）", "容量（GW）", "占比", "同比"]];
dashboard.getRange("A9:E9").format = headerFmt;
const dashboardStructure = [
  ["燃煤", 7888.9, null, null, 0.094],
  ["光伏", 6119.7, null, null, 0.488],
  ["燃气", 5698.3, null, null, 0.141],
  ["风电", 1853.3, null, null, 0.029],
  ["核电", 1613.6, null, null, 0.000],
  ["蓄能及储能", 1343.3, null, null, 0.325],
  ["水电", 934.8, null, null, 0.001],
  ["生物质", 479.7, null, null, 0.039],
  ["其他", 146.7, null, null, 0.196],
];
dashboard.getRange("A10:E18").values = dashboardStructure;
dashboard.getRange("C10:C18").formulasR1C1 = dashboardStructure.map(() => ["=RC[-1]/100"]);
dashboard.getRange("D10:D18").formulasR1C1 = dashboardStructure.map(() => ["=RC[-2]/26078.3"]);
dashboard.getRange("A19:E19").values = [["合计", 26078.3, null, 1, 0.171]];
dashboard.getRange("C19").formulas = [["=B19/100"]];
dashboard.getRange("A10:E19").format = bodyFmt;
dashboard.getRange("A9:E19").format.borders = border;
dashboard.getRange("B10:C19").format.numberFormat = "#,##0.0";
dashboard.getRange("D10:E19").format.numberFormat = "0.0%";
dashboard.getRange("A19:E19").format = {
  fill: "#EDF2F7",
  font: { name: font, size: 10, bold: true, color: navy },
  verticalAlignment: "center",
  borders: border,
};
dashboard.getRange("D10:D18").conditionalFormats.addDataBar({ color: blue, gradient: true });
dashboard.getRange("E10:E18").conditionalFormats.addDataBar({ color: green, gradient: true });

const dashboardCapacityChart = dashboard.charts.add("bar", [dashboard.getRange("A9:A18"), dashboard.getRange("C9:C18")]);
dashboardCapacityChart.setPosition("G8", "P20");
dashboardCapacityChart.title = "2025年底各类装机容量（GW）";
dashboardCapacityChart.titleTextStyle.fontSize = 12;
dashboardCapacityChart.titleTextStyle.typeface = font;
dashboardCapacityChart.hasLegend = false;
dashboardCapacityChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
dashboardCapacityChart.yAxis = { numberFormatCode: "0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
dashboardCapacityChart.series.items[0].fill = blue;

dashboard.mergeCells("A22:E22");
dashboard.getRange("A22:E22").values = [["2025年末 → 2026年6月底"]];
dashboard.getRange("A22:E22").format = { ...sectionFmt, rowHeight: 25 };
dashboard.getRange("A23:D23").values = [["指标", "2025年末（GW）", "2026年6月底（GW）", "半年变化"]];
dashboard.getRange("A23:D23").format = headerFmt;
const halfYearRows = [
  ["总装机", 260.783, 276.200, null],
  ["风电", 18.533, 19.817, null],
  ["光伏", 61.197, 67.381, null],
  ["风电+光伏", 79.730, 87.198, null],
  ["蓄能及储能", 13.433, 15.241, null],
];
dashboard.getRange("A24:D28").values = halfYearRows;
dashboard.getRange("D24:D28").formulasR1C1 = halfYearRows.map(() => ["=RC[-1]/RC[-2]-1"]);
dashboard.getRange("A24:D28").format = bodyFmt;
dashboard.getRange("A23:D28").format.borders = border;
dashboard.getRange("B24:C28").format.numberFormat = "0.000";
dashboard.getRange("D24:D28").format.numberFormat = "0.0%";
dashboard.getRange("D24:D28").conditionalFormats.addDataBar({ color: green, gradient: true });
dashboard.mergeCells("A29:E30");
dashboard.getRange("A29:E30").values = [["注意：这里的“半年变化”是2026年6月底相对2025年末的阶段变化，不是同比增速。2026年完整年度结构需等年末数据发布。"]];
dashboard.getRange("A29:E30").format = {
  fill: paleAmber,
  font: { name: font, size: 9, color: "#8A3B12" },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};

dashboard.getRange("R22:T26").values = [
  ["指标", "2025年末", "2026年6月底"],
  ["风电", 18.533, 19.817],
  ["光伏", 61.197, 67.381],
  ["风电+光伏", 79.730, 87.198],
  ["蓄能及储能", 13.433, 15.241],
];
dashboard.getRange("R:T").format.columnWidth = 2;
dashboard.getRange("R22:T26").format.font = { name: font, size: 8, color: "#FFFFFF" };
const dashboardUpdateChart = dashboard.charts.add("bar", dashboard.getRange("R22:T26"));
dashboardUpdateChart.setPosition("F22", "J35");
dashboardUpdateChart.title = "风光与储能阶段更新（GW）";
dashboardUpdateChart.titleTextStyle.fontSize = 12;
dashboardUpdateChart.titleTextStyle.typeface = font;
dashboardUpdateChart.legend = { position: "top", textStyle: { typeface: font, fontSize: 9 } };
dashboardUpdateChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
dashboardUpdateChart.yAxis = { numberFormatCode: "0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
dashboardUpdateChart.series.items[0].fill = "#8FB9DD";
dashboardUpdateChart.series.items[1].fill = green;

dashboard.mergeCells("K22:M22");
dashboard.mergeCells("N22:P22");
dashboard.getRange("K22:M22").values = [["风电较多地市"]];
dashboard.getRange("N22:P22").values = [["光伏较多地市"]];
dashboard.getRange("K22:P22").format = sectionFmt;
dashboard.getRange("K23:M23").values = [["排名", "地市", "容量（MW）"]];
dashboard.getRange("N23:P23").values = [["排名", "地市", "容量（MW）"]];
dashboard.getRange("K23:P23").format = headerFmt;
dashboard.getRange("K24:M28").values = [
  [1, "阳江", 5246.5], [2, "湛江", 3355.3], [3, "汕尾", 1651.0], [4, "汕头", 1323.2], [5, "揭阳", 1272.5],
];
dashboard.getRange("N24:P28").values = [
  [1, "湛江", 2450.3], [2, "江门", 2239.5], [3, "清远", 1839.8], [4, "阳江", 1802.4], [5, "肇庆", 1685.9],
];
dashboard.getRange("K24:P28").format = bodyFmt;
dashboard.getRange("K23:P28").format.borders = border;
dashboard.getRange("M24:M28").format.numberFormat = "#,##0.0";
dashboard.getRange("P24:P28").format.numberFormat = "#,##0.0";
dashboard.getRange("M24:M28").conditionalFormats.addDataBar({ color: cyan, gradient: true });
dashboard.getRange("P24:P28").conditionalFormats.addDataBar({ color: amber, gradient: true });
dashboard.mergeCells("K30:P32");
dashboard.getRange("K30:P32").values = [["空间结论：风电重点在阳江、湛江以及粤东沿海；光伏项目级容量以湛江、江门、清远、阳江、肇庆较高。阳江和湛江同时进入两类前列，是风光联合气象选点的重点区域。"]];
dashboard.getRange("K30:P32").format = {
  fill: paleGreen,
  font: { name: font, size: 10, color: ink },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
dashboard.mergeCells("K33:P35");
dashboard.getRange("K33:P35").values = [["口径限制：上述地市统计来自GEM项目追踪器，不是广东官方全口径装机；光伏主要覆盖1 MW及以上项目，广州、深圳等地大量分布式屋顶光伏可能未被充分计入。"]];
dashboard.getRange("K33:P35").format = {
  fill: paleAmber,
  font: { name: font, size: 9, color: "#8A3B12" },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
dashboard.mergeCells("A37:P38");
dashboard.getRange("A37:P38").values = [["对课题的直接用法：先按风光容量确定能源权重，再按地市分布确定重点区域，最后用历史实际出力预测误差检验每个气象网格的边际贡献。装机分布只提供先验，不能代替预测标签。"]];
dashboard.getRange("A37:P38").format = {
  fill: "#EDF2F7",
  font: { name: font, size: 10, bold: true, color: navy },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
dashboard.getRange("A:A").format.columnWidth = 14;
dashboard.getRange("B:B").format.columnWidth = 18;
dashboard.getRange("C:C").format.columnWidth = 15;
dashboard.getRange("D:E").format.columnWidth = 13;
dashboard.getRange("F:F").format.columnWidth = 3;
dashboard.getRange("G:J").format.columnWidth = 11;
dashboard.getRange("K:P").format.columnWidth = 11;
dashboard.getRange("9:28").format.rowHeight = 23;
dashboard.freezePanes.freezeRows(2);

// ---------- Main 2025 dashboard ----------
overview.showGridLines = false;
overview.tabColor = blue;
overview.mergeCells("A1:N1");
overview.getRange("A1:N1").values = [["广东能源结构：2025年底统调装机可视化"]];
overview.getRange("A1:N1").format = { ...titleFmt, rowHeight: 36 };
overview.mergeCells("A2:N2");
overview.getRange("A2:N2").values = [["统一时点：2025年12月31日｜口径：广东电网统调装机｜单位：GW（1万千瓦 = 0.01 GW）"]];
overview.getRange("A2:N2").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, color: muted, italic: true },
  verticalAlignment: "center",
  rowHeight: 25,
};

const kpis = [
  ["A4:C4", "A5:C6", "总统调装机", "260.78 GW", paleBlue, navy],
  ["D4:F4", "D5:F6", "风电 + 光伏", "79.73 GW", paleGreen, green],
  ["G4:I4", "G5:I6", "风光装机占比", "30.6%", paleGreen, green],
  ["J4:L4", "J5:L6", "煤电装机占比", "30.3%", paleAmber, red],
  ["M4:N4", "M5:N6", "总装机同比", "+17.1%", paleBlue, blue],
];
for (const [labelRange, valueRange, label, value, fill, color] of kpis) {
  overview.mergeCells(labelRange);
  overview.mergeCells(valueRange);
  overview.getRange(labelRange).values = [[label]];
  overview.getRange(valueRange).values = [[value]];
  overview.getRange(labelRange).format = {
    fill,
    font: { name: font, size: 9, bold: true, color: muted },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: border,
  };
  overview.getRange(valueRange).format = {
    fill,
    font: { name: font, size: 16, bold: true, color },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: border,
  };
}

overview.mergeCells("A8:E8");
overview.getRange("A8:E8").values = [["2025年底各类机组统调装机"]];
overview.getRange("A8:E8").format = { ...sectionFmt, rowHeight: 25 };
overview.getRange("A9:E9").values = [["装机类型", "容量（万千瓦）", "容量（GW）", "装机占比", "同比增速"]];
overview.getRange("A9:E9").format = headerFmt;

const generationRows = [
  ["燃煤", 7888.9, null, null, 0.094],
  ["光伏", 6119.7, null, null, 0.488],
  ["燃气", 5698.3, null, null, 0.141],
  ["风电", 1853.3, null, null, 0.029],
  ["核电", 1613.6, null, null, 0.000],
  ["蓄能及储能", 1343.3, null, null, 0.325],
  ["水电", 934.8, null, null, 0.001],
  ["生物质", 479.7, null, null, 0.039],
  ["其他", 146.7, null, null, 0.196],
];
overview.getRange("A10:E18").values = generationRows;
overview.getRange("C10:C18").formulasR1C1 = generationRows.map(() => ["=RC[-1]/100"]);
overview.getRange("D10:D18").formulasR1C1 = generationRows.map(() => ["=RC[-2]/R19C2"]);
overview.getRange("A19:E19").values = [["合计", 26078.3, null, 1, 0.171]];
overview.getRange("C19").formulas = [["=B19/100"]];
overview.getRange("A10:E19").format = bodyFmt;
overview.getRange("A9:E19").format.borders = border;
overview.getRange("B10:C19").format.numberFormat = "#,##0.0";
overview.getRange("D10:E19").format.numberFormat = "0.0%";
overview.getRange("A19:E19").format = {
  fill: "#EDF2F7",
  font: { name: font, size: 10, bold: true, color: navy },
  verticalAlignment: "center",
  borders: border,
};
overview.getRange("A10:A18").format.font = { name: font, size: 10, bold: true, color: ink };
overview.getRange("D10:D18").conditionalFormats.addDataBar({ color: blue, gradient: true });
overview.getRange("E10:E18").conditionalFormats.addDataBar({ color: green, gradient: true });
overview.tables.add("A9:E19", true, "GuangdongCapacity2025");

const capacityChart = overview.charts.add("bar", [overview.getRange("A9:A18"), overview.getRange("C9:C18")]);
capacityChart.setPosition("G8", "N21");
capacityChart.title = "各类型装机容量（GW）";
capacityChart.titleTextStyle.fontSize = 12;
capacityChart.titleTextStyle.typeface = font;
capacityChart.hasLegend = false;
capacityChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
capacityChart.yAxis = { numberFormatCode: "0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
capacityChart.series.items[0].fill = blue;

overview.mergeCells("A22:E22");
overview.getRange("A22:E22").values = [["这张结构图怎么用于课题"]];
overview.getRange("A22:E22").format = { ...sectionFmt, rowHeight: 25 };
overview.getRange("A23:E31").values = [
  ["1", "风光合计79.73 GW，已略高于煤电78.89 GW，风光是气象选点的主要服务对象。", "", "", ""],
  ["2", "光伏占23.5%，且同比增长48.8%，辐射、云量、温度等太阳能气象信息应得到较高权重。", "", "", ""],
  ["3", "风电占7.1%，总体规模低于光伏，但沿海海上风电集中，风速与风向网格仍是关键。", "", "", ""],
  ["4", "储能同比增长32.5%，说明系统调节能力同步扩张；它影响电价与净负荷，但不是气象预测目标。", "", "", ""],
  ["!", "装机容量不是某时刻出力，也不是全年发电量。真正训练选点算法还需要风/光历史实际出力和同期NWP。", "", "", ""],
  ["口径", "主表来自2025年度报告，不能与GEM项目级数据直接相加或据此校正官方总量。", "", "", ""],
  ["校验", "分类容量求和应等于26078.3万千瓦；风电+光伏占比按原始容量计算为30.57%。", "", "", ""],
  ["研究用途", "能源结构用于确定重点能源类型；空间分布用于确定重点区域；预测误差贡献用于最终确定气象点。", "", "", ""],
  ["下一步", "先建立地市级风光容量权重，再与候选气象网格和预测误差连接，形成可检验的选点目标函数。", "", "", ""],
];
for (let row = 23; row <= 31; row += 1) overview.mergeCells(`B${row}:E${row}`);
overview.getRange("A23:E31").format = {
  ...bodyFmt,
  rowHeight: 34,
  borders: border,
};
overview.getRange("A23:A31").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, bold: true, color: navy },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  borders: border,
};
overview.getRange("A27:E27").format.fill = "#FFF4E5";
overview.getRange("A27:E27").format.font = { name: font, size: 10, bold: true, color: "#8A3B12" };

const growthChart = overview.charts.add("bar", [overview.getRange("A9:A18"), overview.getRange("E9:E18")]);
growthChart.setPosition("G23", "N36");
growthChart.title = "2025年装机同比增速";
growthChart.titleTextStyle.fontSize = 12;
growthChart.titleTextStyle.typeface = font;
growthChart.hasLegend = false;
growthChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
growthChart.yAxis = { numberFormatCode: "0%", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
growthChart.series.items[0].fill = green;

overview.mergeCells("A34:E35");
overview.getRange("A34:E35").values = [["资料来源：广东电力交易中心《广东电力市场2025年度报告》，表1；原表数据来源为广东电网公司。详细链接见“来源与口径”工作表。"]];
overview.getRange("A34:E35").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 9, color: muted, italic: true },
  verticalAlignment: "center",
  wrapText: true,
  borders: border,
};

overview.getRange("A:A").format.columnWidth = 14;
overview.getRange("B:B").format.columnWidth = 19;
overview.getRange("C:C").format.columnWidth = 15;
overview.getRange("D:E").format.columnWidth = 13;
overview.getRange("F:F").format.columnWidth = 3;
overview.getRange("G:N").format.columnWidth = 11;
overview.getRange("9:19").format.rowHeight = 23;
overview.freezePanes.freezeRows(2);

// ---------- Spatial reference from GEM project trackers ----------
spatial.showGridLines = false;
spatial.tabColor = green;
spatial.mergeCells("A1:P1");
spatial.getRange("A1:P1").values = [["广东风光空间参考：运行项目的地市分布"]];
spatial.getRange("A1:P1").format = { ...titleFmt, rowHeight: 36 };
spatial.mergeCells("A2:P2");
spatial.getRange("A2:P2").values = [["数据集：GEM 2026年2月发布版；筛选广东、operating、投运年份不晚于2025年。用于空间权重参考，不替代官方2025统调总量。"]];
spatial.getRange("A2:P2").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, color: muted, italic: true },
  verticalAlignment: "center",
  wrapText: true,
  rowHeight: 30,
};

spatial.mergeCells("A4:C4");
spatial.getRange("A4:C4").values = [["风电项目级容量"]];
spatial.getRange("A4:C4").format = sectionFmt;
spatial.getRange("A5:C5").values = [["地市", "容量（MW）", "占GEM广东风电"]];
spatial.getRange("A5:C5").format = headerFmt;
const windRows = [
  ["阳江", 5246.5, null], ["湛江", 3355.3, null], ["汕尾", 1651.0, null], ["汕头", 1323.2, null],
  ["揭阳", 1272.5, null], ["惠州", 1132.0, null], ["清远", 904.9, null], ["珠海", 578.0, null],
  ["韶关", 509.9, null], ["茂名", 352.0, null], ["肇庆", 335.3, null], ["江门", 252.0, null],
  ["潮州", 197.5, null], ["河源", 100.0, null], ["梅州", 88.0, null], ["云浮", 87.0, null],
];
spatial.getRange("A6:C21").values = windRows;
spatial.getRange("C6:C21").formulasR1C1 = windRows.map(() => ["=RC[-1]/17385.1"]);
spatial.getRange("A22:C22").values = [["合计", 17385.1, 1]];
spatial.getRange("A5:C22").format.borders = border;
spatial.getRange("A6:C22").format = bodyFmt;
spatial.getRange("B6:B22").format.numberFormat = "#,##0.0";
spatial.getRange("C6:C22").format.numberFormat = "0.0%";
spatial.getRange("A22:C22").format.fill = "#EDF2F7";
spatial.getRange("A22:C22").format.font = { name: font, size: 10, bold: true, color: navy };

spatial.mergeCells("E4:G4");
spatial.getRange("E4:G4").values = [["光伏项目级容量（1 MW及以上）"]];
spatial.getRange("E4:G4").format = sectionFmt;
spatial.getRange("E5:G5").values = [["地市", "容量（MW）", "占GEM广东光伏"]];
spatial.getRange("E5:G5").format = headerFmt;
const solarRows = [
  ["湛江", 2450.3, null], ["江门", 2239.5, null], ["清远", 1839.8, null], ["阳江", 1802.4, null],
  ["肇庆", 1685.9, null], ["韶关", 1545.8, null], ["惠州", 1542.2, null], ["梅州", 1258.6, null],
  ["汕尾", 929.0, null], ["云浮", 685.5, null], ["汕头", 661.3, null], ["河源", 653.8, null],
  ["揭阳", 544.2, null], ["茂名", 497.8, null], ["佛山", 336.8, null], ["珠海", 301.7, null],
  ["广州", 288.0, null], ["潮州", 103.4, null], ["未识别", 40.3, null], ["东莞", 28.2, null],
  ["深圳", 11.5, null], ["中山", 5.6, null],
];
spatial.getRange("E6:G27").values = solarRows;
spatial.getRange("G6:G27").formulasR1C1 = solarRows.map(() => ["=RC[-1]/19451.6"]);
spatial.getRange("E28:G28").values = [["合计", 19451.6, 1]];
spatial.getRange("E5:G28").format.borders = border;
spatial.getRange("E6:G28").format = bodyFmt;
spatial.getRange("F6:F28").format.numberFormat = "#,##0.0";
spatial.getRange("G6:G28").format.numberFormat = "0.0%";
spatial.getRange("E28:G28").format.fill = "#EDF2F7";
spatial.getRange("E28:G28").format.font = { name: font, size: 10, bold: true, color: navy };

const windChart = spatial.charts.add("bar", [spatial.getRange("A5:A13"), spatial.getRange("B5:B13")]);
windChart.setPosition("I4", "P16");
windChart.title = "风电容量前8地市（MW）";
windChart.titleTextStyle.fontSize = 12;
windChart.titleTextStyle.typeface = font;
windChart.hasLegend = false;
windChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
windChart.yAxis = { numberFormatCode: "#,##0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
windChart.series.items[0].fill = cyan;

const solarChart = spatial.charts.add("bar", [spatial.getRange("E5:E13"), spatial.getRange("F5:F13")]);
solarChart.setPosition("I18", "P30");
solarChart.title = "光伏容量前8地市（MW）";
solarChart.titleTextStyle.fontSize = 12;
solarChart.titleTextStyle.typeface = font;
solarChart.hasLegend = false;
solarChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
solarChart.yAxis = { numberFormatCode: "#,##0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
solarChart.series.items[0].fill = amber;

spatial.mergeCells("I32:P33");
spatial.getRange("I32:P33").values = [["解释：风电前两位阳江、湛江合计约占GEM广东风电49.5%，海上风电约占65.4%；光伏更分散。GEM光伏主要是1 MW及以上项目，明显漏掉大量分布式屋顶光伏，因此不可据此断言广州、深圳等地不重要。"]];
spatial.getRange("I32:P33").format = {
  fill: paleAmber,
  font: { name: font, size: 10, color: ink },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
spatial.getRange("A:A").format.columnWidth = 12;
spatial.getRange("B:B").format.columnWidth = 16;
spatial.getRange("C:C").format.columnWidth = 18;
spatial.getRange("D:D").format.columnWidth = 3;
spatial.getRange("E:E").format.columnWidth = 12;
spatial.getRange("F:F").format.columnWidth = 16;
spatial.getRange("G:G").format.columnWidth = 18;
spatial.getRange("H:H").format.columnWidth = 3;
spatial.getRange("I:P").format.columnWidth = 11;
spatial.getRange("5:28").format.rowHeight = 22;
spatial.freezePanes.freezeRows(2);

// ---------- Combined city statistics ----------
city.showGridLines = false;
city.tabColor = cyan;
city.mergeCells("A1:P1");
city.getRange("A1:P1").values = [["广东地市风电、光伏项目级容量综合统计"]];
city.getRange("A1:P1").format = { ...titleFmt, rowHeight: 36 };
city.mergeCells("A2:P2");
city.getRange("A2:P2").values = [["GEM 2026年2月发布版｜筛选广东、operating、投运年份不晚于2025年｜容量单位：MW｜地市按风光合计容量降序，未识别记录置底"]];
city.getRange("A2:P2").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, color: muted, italic: true },
  verticalAlignment: "center",
  rowHeight: 25,
};
city.getRange("A4:F4").values = [["地市", "风电（MW）", "光伏（MW）", "风光合计（MW）", "占GEM广东风光", "主导类型"]];
city.getRange("A4:F4").format = headerFmt;
const cityRows = [
  ["阳江", 5246.5, 1802.4, null, null, null],
  ["湛江", 3355.3, 2450.3, null, null, null],
  ["清远", 904.9, 1839.8, null, null, null],
  ["惠州", 1132.0, 1542.2, null, null, null],
  ["汕尾", 1651.0, 929.0, null, null, null],
  ["江门", 252.0, 2239.5, null, null, null],
  ["韶关", 509.9, 1545.8, null, null, null],
  ["肇庆", 335.3, 1685.9, null, null, null],
  ["汕头", 1323.2, 661.3, null, null, null],
  ["揭阳", 1272.5, 544.2, null, null, null],
  ["梅州", 88.0, 1258.6, null, null, null],
  ["珠海", 578.0, 301.7, null, null, null],
  ["茂名", 352.0, 497.8, null, null, null],
  ["云浮", 87.0, 685.5, null, null, null],
  ["河源", 100.0, 653.8, null, null, null],
  ["佛山", 0.0, 336.8, null, null, null],
  ["潮州", 197.5, 103.4, null, null, null],
  ["广州", 0.0, 288.0, null, null, null],
  ["东莞", 0.0, 28.2, null, null, null],
  ["深圳", 0.0, 11.5, null, null, null],
  ["中山", 0.0, 5.6, null, null, null],
  ["未识别", 0.0, 40.3, null, null, null],
];
city.getRange("A5:F26").values = cityRows;
city.getRange("D5:D26").formulasR1C1 = cityRows.map(() => ["=SUM(RC[-2]:RC[-1])"]);
city.getRange("E5:E26").formulasR1C1 = cityRows.map(() => ["=RC[-1]/36836.7"]);
city.getRange("F5:F26").formulasR1C1 = cityRows.map(() => ["=IF(RC[-4]>RC[-3],\"风电\",IF(RC[-3]>RC[-4],\"光伏\",\"相当\"))"]);
city.getRange("A27:F27").values = [["合计", 17385.1, 19451.6, null, 1, "—"]];
city.getRange("D27").formulas = [["=SUM(B27:C27)"]];
city.getRange("A5:F27").format = bodyFmt;
city.getRange("A4:F27").format.borders = border;
city.getRange("B5:D27").format.numberFormat = "#,##0.0";
city.getRange("E5:E27").format.numberFormat = "0.0%";
city.getRange("A27:F27").format = {
  fill: "#EDF2F7",
  font: { name: font, size: 10, bold: true, color: navy },
  verticalAlignment: "center",
  borders: border,
};
city.getRange("B5:B26").conditionalFormats.addDataBar({ color: cyan, gradient: true });
city.getRange("C5:C26").conditionalFormats.addDataBar({ color: amber, gradient: true });
city.getRange("D5:D26").conditionalFormats.addDataBar({ color: blue, gradient: true });
city.tables.add("A4:F27", true, "CityWindSolarStats");

const cityChart = city.charts.add("bar", [city.getRange("A4:A16"), city.getRange("B4:B16"), city.getRange("C4:C16")]);
cityChart.setPosition("H4", "P20");
cityChart.title = "风光合计容量前12地市：风电与光伏构成（MW）";
cityChart.titleTextStyle.fontSize = 12;
cityChart.titleTextStyle.typeface = font;
cityChart.legend = { position: "top", textStyle: { typeface: font, fontSize: 9 } };
cityChart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 9 } };
cityChart.yAxis = { numberFormatCode: "#,##0", numberFormatSourceLinked: false, textStyle: { typeface: font, fontSize: 9 } };
cityChart.series.items[0].fill = cyan;
cityChart.series.items[1].fill = amber;

city.mergeCells("H22:P23");
city.getRange("H22:P23").values = [["风电最集中：阳江、湛江两地合计约占GEM广东风电49.5%；前五位还包括汕尾、汕头和揭阳，呈明显沿海带分布。"]];
city.getRange("H22:P23").format = {
  fill: paleBlue,
  font: { name: font, size: 10, color: ink },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
city.mergeCells("H25:P26");
city.getRange("H25:P26").values = [["项目级光伏较多：湛江、江门、清远、阳江、肇庆；前六地市约占GEM广东光伏59.4%，整体比风电分散。"]];
city.getRange("H25:P26").format = {
  fill: paleGreen,
  font: { name: font, size: 10, color: ink },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
city.mergeCells("H28:P30");
city.getRange("H28:P30").values = [["重要限制：GEM光伏主要覆盖1 MW及以上项目，不能完整表示分布式屋顶光伏。表中0 MW表示该项目库筛选结果未记录符合条件的项目，不等于该地市现实中没有风电或光伏。"]];
city.getRange("H28:P30").format = {
  fill: paleAmber,
  font: { name: font, size: 9, color: "#8A3B12" },
  wrapText: true,
  verticalAlignment: "center",
  borders: border,
};
city.getRange("A:A").format.columnWidth = 12;
city.getRange("B:D").format.columnWidth = 18;
city.getRange("E:E").format.columnWidth = 19;
city.getRange("F:F").format.columnWidth = 13;
city.getRange("G:G").format.columnWidth = 3;
city.getRange("H:P").format.columnWidth = 11;
city.getRange("4:27").format.rowHeight = 23;
city.freezePanes.freezeRows(4);

// ---------- Sources and definitions ----------
sources.showGridLines = false;
sources.tabColor = amber;
sources.mergeCells("A1:F1");
sources.getRange("A1:F1").values = [["数据来源、口径与使用边界"]];
sources.getRange("A1:F1").format = { ...titleFmt, rowHeight: 36 };
sources.getRange("A3:F3").values = [["类型", "资料", "发布日期/时点", "本工作簿用途", "链接或本地文件", "注意事项"]];
sources.getRange("A3:F3").format = headerFmt;
const sourceRows = [
  ["主数据", "广东电力交易中心《广东电力市场2025年度报告》", "2026-03发布；数据截至2025年底", "2025统调装机总量、分类型容量、占比和同比增速", "https://pdf.dfcfw.com/pdf/H3_AP202603191820636877_1.pdf?1773911933000.pdf=", "报告表1注明数据来源为广东电网公司。"],
  ["阶段更新", "广东电力交易中心《2026广东电力市场半年报告》", "2026-09发布；数据截至2026-06-30", "2026年6月底统调总量、风电、光伏和储能更新", "https://k.sina.cn/article_5952915705_162d248f906703n6oi.html?from=finance | https://www.escn.com.cn/news/show-2268941.html", "前一链接核对总量、风电和光伏；后一链接核对储能。半年值不能标成完整年度结构。"],
  ["交叉核验", "广州恒运企业集团股份有限公司2025年年度报告", "2026-04；引用2025年数据", "核对总装机与分类表", "https://static.cninfo.com.cn/finalpage/2026-04-10/1225089914.PDF", "上市公司公告引用广东电力交易中心年度报告。"],
  ["交叉核验", "广东电力发展股份有限公司2025年年度报告", "2026-03；引用2025年数据", "核对广东统调总量与新能源装机", "https://disc.static.szse.cn/disc/disk03/finalpage/2026-03-31/07735727-f60a-4a65-b45a-d3bedb3a8192.PDF", "深交所披露文件。"],
  ["空间参考", "Global Wind Power Tracker", "2026-02发布版；筛选运行且投运年<=2025", "广东风电项目地市分布", path.join(assetsDir, "Global-Wind-Power-Tracker-February-2026.xlsx"), "GEM为项目级追踪器，不等于官方统调口径。"],
  ["空间参考", "Global Solar Power Tracker", "2026-02发布版；筛选运行且投运年<=2025", "广东光伏项目地市分布", path.join(assetsDir, "Global-Solar-Power-Tracker-February-2026.xlsx"), "主要覆盖1 MW及以上项目，分布式光伏覆盖不足。"],
  ["方法说明", "GEM风电追踪器方法页面", "持续更新", "说明覆盖阈值", "https://globalenergymonitor.org/projects/global-wind-power-tracker", "通常跟踪10 MW及以上风电项目。"],
  ["方法说明", "GEM光伏追踪器方法页面", "持续更新", "说明覆盖边界", "https://globalenergymonitor.org/projects/global-solar-power-tracker", "公用事业规模项目与部分汇总分布式数据并存。"],
];
sources.getRange("A4:F11").values = sourceRows;
sources.getRange("A4:F11").format = { ...bodyFmt, rowHeight: 58 };
sources.getRange("A3:F11").format.borders = border;
sources.tables.add("A3:F11", true, "SourceRegister");

sources.mergeCells("A12:F12");
sources.getRange("A12:F12").values = [["四个必须区分的概念"]];
sources.getRange("A12:F12").format = sectionFmt;
sources.getRange("A13:B16").values = [
  ["统调装机", "纳入电网调度统计的机组额定容量。本工作簿的官方主结构使用这一口径。"],
  ["装机容量", "设备理论最大功率规模，不代表某时刻实际出力，也不等于全年发电量。"],
  ["实际出力", "某时刻实际发电功率，是风光预测模型通常需要的标签。"],
  ["发电量", "一段时间内累计电能，需要同时考虑容量、资源条件、限电、检修和利用小时。"],
];
sources.mergeCells("B13:F13");
sources.mergeCells("B14:F14");
sources.mergeCells("B15:F15");
sources.mergeCells("B16:F16");
sources.getRange("A13:F16").format = { ...bodyFmt, rowHeight: 38, borders: border };
sources.getRange("A13:A16").format = {
  fill: "#F4F7FA",
  font: { name: font, size: 10, bold: true, color: navy },
  verticalAlignment: "center",
  horizontalAlignment: "center",
  borders: border,
};

sources.mergeCells("A18:F18");
sources.getRange("A18:F18").values = [["计算校验"]];
sources.getRange("A18:F18").format = sectionFmt;
sources.getRange("A19:B22").values = [
  ["分类容量合计", "26078.3 万千瓦"],
  ["风电+光伏", "7973.0 万千瓦 = 79.73 GW"],
  ["风光占比（原始容量计算）", "30.57%"],
  ["风光与煤电容量差", "+84.1 万千瓦（风光略高）"],
];
sources.mergeCells("B19:F19");
sources.mergeCells("B20:F20");
sources.mergeCells("B21:F21");
sources.mergeCells("B22:F22");
sources.getRange("A19:F22").format = { ...bodyFmt, rowHeight: 30, borders: border };
sources.getRange("A19:A22").format.font = { name: font, size: 10, bold: true, color: navy };
sources.getRange("A:A").format.columnWidth = 14;
sources.getRange("B:B").format.columnWidth = 36;
sources.getRange("C:C").format.columnWidth = 24;
sources.getRange("D:D").format.columnWidth = 34;
sources.getRange("E:E").format.columnWidth = 72;
sources.getRange("F:F").format.columnWidth = 38;
sources.freezePanes.freezeRows(3);

wb.recalculate();

const mainInspect = await wb.inspect({
  kind: "table",
  sheetId: "综合总览",
  range: "A1:P38",
  include: "values,formulas",
  tableMaxRows: 30,
  tableMaxCols: 16,
  maxChars: 18000,
});
console.log(mainInspect.ndjson);

const formulaErrors = await wb.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(formulaErrors.ndjson);

const preview = await wb.render({ sheetName: "综合总览", range: "A1:P38", scale: 1.0, format: "png" });
await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));

const spatialPreview = await wb.render({ sheetName: "风光空间参考", range: "A1:P33", scale: 1.0, format: "png" });
await fs.writeFile(`${figureDir}/广东风光地市空间参考_预览.png`, new Uint8Array(await spatialPreview.arrayBuffer()));

const sourcesPreview = await wb.render({ sheetName: "来源与口径", range: "A1:F22", scale: 0.9, format: "png" });
await fs.writeFile(`${figureDir}/广东能源结构_来源与口径_预览.png`, new Uint8Array(await sourcesPreview.arrayBuffer()));

const cityPreview = await wb.render({ sheetName: "地市综合统计", range: "A1:P30", scale: 1.0, format: "png" });
await fs.writeFile(`${figureDir}/广东地市风光综合统计_预览.png`, new Uint8Array(await cityPreview.arrayBuffer()));

const xlsx = await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(outputPath);
console.log(`SAVED ${outputPath}`);
console.log(`PREVIEW ${previewPath}`);
