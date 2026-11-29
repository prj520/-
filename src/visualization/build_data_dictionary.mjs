import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = fileURLToPath(new URL("../..", import.meta.url));
const outputDir = path.join(root, "docs", "data_dictionary");
const figureDir = path.join(root, "outputs", "figures");
const outputPath = `${outputDir}/广东实时电价边界数据_数据字典.xlsx`;
const font = "Arial";

await fs.mkdir(outputDir, { recursive: true });
await fs.mkdir(figureDir, { recursive: true });

const workbook = Workbook.create();
const dict = workbook.worksheets.add("字段字典");
const missing = workbook.worksheets.add("缺失概览");
const questions = workbook.worksheets.add("待确认问题");
const notes = workbook.worksheets.add("说明");

const header = {
  fill: "#1F4E78",
  font: { name: font, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
const body = { font: { name: font, size: 10, color: "#1F2937" }, verticalAlignment: "center", wrapText: true };
const border = { preset: "all", style: "thin", color: "#D9E2F3" };

dict.showGridLines = false;
dict.getRange("A1:J1").values = [["广东实时电价边界数据：字段字典", "", "", "", "", "", "", "", "", ""]];
dict.mergeCells("A1:J1");
dict.getRange("A1:J1").format = { font: { name: font, size: 14, bold: true, color: "#1F2937" }, rowHeight: 28 };
dict.getRange("A2:J2").values = [["来源文件", "广东_实时电价边界数据_全量.csv", "", "", "统计行数", 43200, "有记录日期", 450, "每日记录数", 96]];
dict.getRange("A2:J2").format = { font: { name: font, size: 10, italic: true, color: "#4B5563" }, wrapText: true };
const dictHeaders = ["原始字段", "暂定中文含义", "数据类型", "非空数", "空值数", "非空率", "观测到的范围/取值", "预测目标或输入角色", "当前状态", "确认依据与备注"];
dict.getRange("A4:J4").values = [dictHeaders];
dict.getRange("A4:J4").format = header;

const rows = [
  ["id", "数据库行标识", "整数编号", 43200, 0, 1, "325215–932243；全唯一", "不作为预测特征", "已确认（文件统计）", "仅用于追踪记录。"],
  ["area_id", "区域编码，具体编码含义待确认", "整数编码", 43200, 0, 1, "全为 2", "分组/筛选字段", "待确认", "文件名指向广东，但不能仅凭文件名确认编码定义。"],
  ["running_date", "运行日期", "日期", 43200, 0, 1, "450 个日期；2025-02-14 至 2026-08-30", "时间索引", "部分已确认", "存在 113 个完整日期缺失。"],
  ["running_time", "运行时刻", "时间/字符串", 43200, 0, 1, "96 个取值/天，疑似 15 分钟间隔", "时间索引", "待确认", "需确认是瞬时值、区间平均值还是结算时刻。"],
  ["price", "实时电价，价格类型和单位待确认", "数值", 9816, 33384, 9816 / 43200, "-85.32 至 1554.10；非空主要为整点", "后续可作为应用变量", "待确认", "不能把空值填为 0；需确认整点记录的业务原因。"],
  ["price_type", "电价类型编码", "整数编码", 9816, 33384, 9816 / 43200, "非空值全为 1", "解释电价字段", "待确认", "需要编码表或接口说明。"],
  ["system_demand_load", "系统负荷，具体范围/单位待确认", "数值", 43200, 0, 1, "33097.90 至 176074.00", "可能是预测特征或边界变量", "待确认", "需确认实测/预测属性、单位及发布时间。"],
  ["hydropower", "水电相关功率，负值含义待确认", "数值", 42816, 384, 42816 / 43200, "-9426.19 至 9565.44；负值较多", "可能是边界变量", "待确认", "需确认是否包含抽水蓄能、净出力或调整项。"],
  ["inter_provincial_transmission", "省间输电功率/电量，具体含义待确认", "数值/空列", 0, 43200, 0, "整列为空", "可能是边界变量", "数据缺失", "列存在但没有有效记录。"],
  ["generator_power", "发电功率，具体口径待确认", "数值", 42816, 384, 42816 / 43200, "0 至 176074.00；大多数值与负荷相同", "可能是边界变量", "待确认", "需解释为何与 system_demand_load 高度相同。"],
  ["non_market_power", "非市场电力，具体含义待确认", "数值/空列", 0, 43200, 0, "整列为空", "可能是边界变量", "数据缺失", "列存在但没有有效记录。"],
  ["renewable_energy_power_wind", "风电出力", "数值/空列", 0, 43200, 0, "整列为空", "重要预测目标", "数据缺失", "课题需要风电分项标签，但当前文件未提供有效值。"],
  ["renewable_energy_power_solar", "光伏出力", "数值/空列", 0, 43200, 0, "整列为空", "重要预测目标", "数据缺失", "课题需要光伏分项标签，但当前文件未提供有效值。"],
  ["renewable_energy_power", "新能源合计出力，具体构成待确认", "数值", 42816, 384, 42816 / 43200, "0 至 24089.60", "可能的预测目标", "待确认", "需确认是否只包含风电和光伏，以及单位、实测属性。"],
  ["price_id", "电价记录关联编号", "整数编号", 9816, 33384, 9816 / 43200, "9816 个非空值且全唯一", "关联键，不作为预测特征", "已确认（文件统计）", "用于关联电价记录；需确认是否能连接其他表。"],
];
dict.getRange(`A5:J${4 + rows.length}`).values = rows;
dict.getRange(`A5:J${4 + rows.length}`).format = body;
dict.getRange(`D5:E${4 + rows.length}`).format.numberFormat = "#,##0";
dict.getRange(`F5:F${4 + rows.length}`).format.numberFormat = "0.0%";
dict.getRange(`A4:J${4 + rows.length}`).format.borders = border;
dict.getRange("A4:J4").format.rowHeight = 34;
dict.getRange(`A5:J${4 + rows.length}`).format.rowHeight = 34;
dict.getRange("A:A").format.columnWidth = 30;
dict.getRange("B:B").format.columnWidth = 28;
dict.getRange("C:C").format.columnWidth = 15;
dict.getRange("D:F").format.columnWidth = 12;
dict.getRange("G:G").format.columnWidth = 28;
dict.getRange("H:H").format.columnWidth = 22;
dict.getRange("I:I").format.columnWidth = 15;
dict.getRange("J:J").format.columnWidth = 42;
dict.freezePanes.freezeRows(4);
dict.tables.add(`A4:J${4 + rows.length}`, true, "FieldDictionary");

missing.showGridLines = false;
missing.getRange("A1:F1").values = [["缺失概览", "", "", "", "", ""]];
missing.mergeCells("A1:F1");
missing.getRange("A1:F1").format = { font: { name: font, size: 14, bold: true, color: "#1F2937" }, rowHeight: 28 };
missing.getRange("A2:F2").values = [["区分“列存在但为空”和“CSV 中没有该列”。空值不自动等于 0。", "", "", "", "", ""]];
missing.mergeCells("A2:F2");
missing.getRange("A2:F2").format = { font: { name: font, size: 10, italic: true, color: "#4B5563" }, wrapText: true };
missing.getRange("A4:F4").values = [["类别", "字段或需求", "当前状态", "非空数", "空值数", "下一步"]];
missing.getRange("A4:F4").format = header;
const missingRows = [
  ["时间完整性", "running_date", "部分日期缺失", 450, "113 个完整日期缺失", "确认数据是否本来就是非连续采样，不能直接当连续训练集。"],
  ["时间粒度", "running_time", "疑似 15 分钟", 43200, 0, "确认记录值是瞬时值、区间平均值还是结算值。"],
  ["目标标签", "renewable_energy_power_wind", "整列为空", 0, 43200, "向师兄索取风电分别出力或确认研究目标调整。"],
  ["目标标签", "renewable_energy_power_solar", "整列为空", 0, 43200, "向师兄索取光伏分别出力或确认研究目标调整。"],
  ["合计标签", "renewable_energy_power", "有值但口径待确认", 42816, 384, "确认构成、单位、实测/预测属性和缺失原因。"],
  ["气象输入", "风速、风向、辐射、云量、气温等", "CSV 中没有这些列", "—", "—", "确认历史 NWP 档案来源；不要用事后 ERA5 直接代替业务预报。"],
  ["资产输入", "电站经纬度、容量、投运日期", "CSV 中没有这些列", "—", "—", "由 GEM 或其他资产库补充，并核对历史时点。"],
  ["边界变量", "inter_provincial_transmission", "整列为空", 0, 43200, "确认是否未采集，或另有数据表。"],
  ["边界变量", "non_market_power", "整列为空", 0, 43200, "确认是否未采集，或另有数据表。"],
];
missing.getRange(`A5:F${4 + missingRows.length}`).values = missingRows;
missing.getRange(`A5:F${4 + missingRows.length}`).format = body;
missing.getRange(`A4:F${4 + missingRows.length}`).format.borders = border;
missing.getRange("A:A").format.columnWidth = 16;
missing.getRange("B:B").format.columnWidth = 34;
missing.getRange("C:C").format.columnWidth = 20;
missing.getRange("D:E").format.columnWidth = 14;
missing.getRange("F:F").format.columnWidth = 56;
missing.getRange("A4:F4").format.rowHeight = 28;
missing.getRange(`A5:F${4 + missingRows.length}`).format.rowHeight = 36;
missing.freezePanes.freezeRows(4);
missing.tables.add(`A4:F${4 + missingRows.length}`, true, "MissingOverview");

questions.showGridLines = false;
questions.getRange("A1:F1").values = [["待确认问题清单", "", "", "", "", ""]];
questions.mergeCells("A1:F1");
questions.getRange("A1:F1").format = { font: { name: font, size: 14, bold: true, color: "#1F2937" }, rowHeight: 28 };
questions.getRange("A3:F3").values = [["优先级", "问题", "为什么重要", "向谁确认", "当前答案", "确认结果/日期"]];
questions.getRange("A3:F3").format = header;
const questionRows = [
  ["高", "CSV 的来源、数据字典、字段单位是什么？", "决定每一列能否用于建模。", "师兄/数据提供方", "未知", ""],
  ["高", "renewable_energy_power 是否只包含风电和光伏？", "决定预测标签是否可用。", "师兄/数据提供方", "未知", ""],
  ["高", "能否提供风电和光伏分别的历史实际出力？", "当前两列整列为空。", "师兄", "当前 CSV 未提供", ""],
  ["高", "是否有历史数值天气预报档案？来源、变量、日期范围是什么？", "气象选点研究必须有可用的历史 NWP。", "师兄", "未知", ""],
  ["中", "running_time 的 96 个值具体表示什么？", "影响样本对齐与预测时点。", "数据提供方", "疑似 15 分钟", ""],
  ["中", "system_demand_load 和 generator_power 的单位及业务定义是什么？", "两列几乎相同，可能存在字段映射问题。", "数据提供方", "未知", ""],
  ["中", "hydropower 为什么有大量负值？", "影响异常值处理和系统边界解释。", "数据提供方", "未知", ""],
  ["中", "price 只有整点记录的原因是什么？", "不能把缺失价格当成 0 或普通随机缺失。", "数据提供方", "未知", ""],
  ["低", "area_id=2、price_type=1 分别代表什么？", "用于确认区域和电价编码。", "数据提供方", "未知", ""],
];
questions.getRange(`A4:F${3 + questionRows.length}`).values = questionRows;
questions.getRange(`A4:F${3 + questionRows.length}`).format = body;
questions.getRange(`A3:F${3 + questionRows.length}`).format.borders = border;
questions.getRange("A:A").format.columnWidth = 12;
questions.getRange("B:B").format.columnWidth = 48;
questions.getRange("C:C").format.columnWidth = 42;
questions.getRange("D:D").format.columnWidth = 18;
questions.getRange("E:E").format.columnWidth = 20;
questions.getRange("F:F").format.columnWidth = 22;
questions.getRange("A3:F3").format.rowHeight = 30;
questions.getRange(`A4:F${3 + questionRows.length}`).format.rowHeight = 42;
questions.freezePanes.freezeRows(3);
questions.tables.add(`A3:F${3 + questionRows.length}`, true, "QuestionsTable");

notes.showGridLines = false;
notes.getRange("A1:D1").values = [["填写说明", "", "", ""]];
notes.mergeCells("A1:D1");
notes.getRange("A1:D1").format = { font: { name: font, size: 14, bold: true, color: "#1F2937" }, rowHeight: 28 };
notes.getRange("A3:B9").values = [
  ["用途", "这是第一版数据字典，用来区分已知事实、推测和待确认信息。"],
  ["状态填写", "已确认：有数据字典或明确来源；待确认：只能由字段名或数值分布推测；数据缺失：列存在但无有效值。"],
  ["空值处理", "空值不自动填 0。先确认空值的业务含义，再决定删除、插补或保留缺失标记。"],
  ["预测可用性", "只有在预测发布时已经能够获得的变量，才能作为模型输入。"],
  ["标签注意", "CSV 中风电和光伏分项列为空，暂时不能声称已有风电/光伏分别预测标签。"],
  ["时间注意", "450 个有记录日期不等于 450 个连续日样本；中间有完整日期缺失。"],
  ["来源", "统计基于用户提供的广东_实时电价边界数据_全量.csv，统计日期为 2026-09-10。"],
];
notes.getRange("A3:B9").format = body;
notes.getRange("A3:B9").format.borders = border;
notes.getRange("A:A").format.columnWidth = 18;
notes.getRange("B:B").format.columnWidth = 100;
notes.getRange("A3:A9").format.font = { name: font, size: 10, bold: true, color: "#1F2937" };
notes.getRange("A3:B9").format.rowHeight = 34;

workbook.recalculate();

const inspect = await workbook.inspect({ kind: "table", sheetId: "字段字典", range: "A1:J19", include: "values,formulas", tableMaxRows: 6, tableMaxCols: 10, maxChars: 5000 });
console.log(inspect.ndjson);

const preview = await workbook.render({ sheetName: "字段字典", range: "A1:J19", scale: 1, format: "png" });
await fs.writeFile(`${figureDir}/字段字典预览.png`, new Uint8Array(await preview.arrayBuffer()));

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(`SAVED ${outputPath}`);
