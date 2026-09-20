import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WORKSPACE = path.resolve(SCRIPT_DIR, "..", "..");
const USER_HOME = process.env.USERPROFILE ?? process.env.HOME ?? "";
const SKILL_DIR = process.env.SKILL_DIR ?? path.join(
  USER_HOME,
  ".codex", "plugins", "cache", "openai-primary-runtime",
  "presentations", "26.909.12148", "skills", "presentations",
);
const RUNTIME_PYTHON = process.env.RUNTIME_PYTHON ?? path.join(
  USER_HOME,
  ".cache", "codex-runtimes", "codex-primary-runtime",
  "dependencies", "python", "python.exe",
);
const TMP_DIR = path.join(WORKSPACE, "defense", ".build");
const FINAL_PPTX = path.join(WORKSPACE, "defense", "Hannemann_MSc_Defense_Working.pptx");

const { applyPresentationChartFont, finalizePresentation } = await import(
  pathToFileURL(path.join(SKILL_DIR, "container_tools", "artifact_tool_utils.mjs")).href,
);

await fs.mkdir(TMP_DIR, { recursive: true });
await fs.mkdir(path.dirname(FINAL_PPTX), { recursive: true });

const W = 1280;
const H = 720;
const FONT = "Arial";
const MONO = "Consolas";
const C = {
  ink: "#20252B",
  muted: "#5F6973",
  light: "#E8ECEF",
  lighter: "#F6F7F8",
  red: "#E2001A",
  blue: "#1F77B4",
  bluePale: "#E8F2F9",
  orange: "#D95F02",
  orangePale: "#FCEEE4",
  green: "#2A7F62",
  greenPale: "#E9F5F0",
  white: "#FFFFFF",
  gray: "#9AA2A9",
  darkRed: "#9F0013",
  ambiguous: "#007C91",
  ambiguousPale: "#E6F4F6",
  hypothesis: "#66717C",
  hypothesisPale: "#EEF1F3",
  readingOne: "#2A7F62",
  readingOnePale: "#E9F5F0",
  readingTwo: "#7752A8",
  readingTwoPale: "#F1ECF7",
  distractor: "#C1354A",
  distractorPale: "#FBEAEC",
  continuation: "#A66F00",
  continuationPale: "#FFF4D6",
  softRed: "#FCEDEF",
  softInk: "#F1F3F5",
};

const assets = {
  logo: path.join(WORKSPACE, "thesis", "graphics", "uhh_logo.png"),
  ar: path.join(WORKSPACE, "thesis", "graphics", "autoregressive_bottleneck.png"),
  diffusion: path.join(WORKSPACE, "thesis", "graphics", "diffusion_architecture.png"),
  quality: path.join(WORKSPACE, "thesis", "graphics", "task1_task2_tradeoff.png"),
  sensitivity: path.join(WORKSPACE, "thesis", "graphics", "study1_mc_sensitivity.png"),
  profile: path.join(WORKSPACE, "thesis", "graphics", "task5_semantic_entropy_profiles.png"),
  probe: path.join(WORKSPACE, "thesis", "graphics", "task4_fully_disambiguated_accuracy.png"),
  coverageConcept: path.join(WORKSPACE, "defense", "assets", "reading_coverage_figure.png"),
  profileConcept: path.join(WORKSPACE, "defense", "assets", "reading_profile_figure.png"),
};

const imageBytes = {};
for (const [key, filePath] of Object.entries(assets)) {
  imageBytes[key] = new Uint8Array(await fs.readFile(filePath));
}

const presentation = Presentation.create({
  slideSize: { width: W, height: H },
});

function textBox(slide, text, position, options = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: options.fill ?? "none",
    line: options.line ?? { fill: "none", width: 0 },
    borderRadius: options.borderRadius,
  });
  if (Array.isArray(text)) shape.text.set(text);
  else shape.text = text;
  shape.text.style = {
    typeface: options.typeface ?? FONT,
    fontSize: options.fontSize ?? 24,
    bold: options.bold ?? false,
    color: options.color ?? C.ink,
    alignment: options.alignment ?? "left",
    verticalAlignment: options.verticalAlignment ?? "top",
    autoFit: options.autoFit ?? "shrinkText",
    wrap: "square",
    lineSpacing: options.lineSpacing ?? 1.0,
    insets: options.insets ?? { top: 4, right: 4, bottom: 4, left: 4 },
  };
  return shape;
}

function rect(slide, position, fill, lineFill = "none", radius = 0) {
  return slide.shapes.add({
    geometry: radius ? "roundRect" : "rect",
    position,
    fill,
    line: { fill: lineFill, width: lineFill === "none" ? 0 : 1 },
    borderRadius: radius || undefined,
  });
}

function line(slide, left, top, width, height, color = C.light, stroke = 2) {
  return slide.shapes.add({
    geometry: "line",
    position: { left, top, width, height },
    fill: "none",
    line: { fill: color, width: stroke },
  });
}

function addImage(slide, key, position, options = {}) {
  return slide.images.add({
    blob: imageBytes[key],
    contentType: "image/png",
    alt: options.alt ?? key,
    fit: options.fit ?? "contain",
    position,
    crop: options.crop,
  });
}

function semanticBlock(slide, label, body, position, palette, options = {}) {
  rect(slide, position, palette.pale, palette.color, 6);
  rect(slide, { left: position.left, top: position.top, width: 8, height: position.height }, palette.color);
  textBox(slide, label.toUpperCase(), {
    left: position.left + 20,
    top: position.top + 10,
    width: position.width - 34,
    height: options.labelHeight ?? 24,
  }, {
    fontSize: options.labelSize ?? 15,
    bold: true,
    color: palette.color,
    autoFit: "none",
    insets: { top: 0, right: 0, bottom: 0, left: 0 },
  });
  textBox(slide, body, {
    left: position.left + 20,
    top: position.top + (options.bodyTop ?? 40),
    width: position.width - 36,
    height: position.height - (options.bodyTop ?? 40) - (options.tag ? 34 : 12),
  }, {
    fontSize: options.bodySize ?? 20,
    bold: options.bodyBold ?? false,
    color: C.ink,
    verticalAlignment: options.verticalAlignment ?? "middle",
    insets: { top: 0, right: 0, bottom: 0, left: 0 },
  });
  if (options.tag) {
    textBox(slide, options.tag, {
      left: position.left + 20,
      top: position.top + position.height - 30,
      width: position.width - 36,
      height: 20,
    }, {
      fontSize: options.tagSize ?? 14,
      bold: true,
      color: palette.color,
      autoFit: "none",
      insets: { top: 0, right: 0, bottom: 0, left: 0 },
    });
  }
}

function flowArrow(slide, position, color = C.gray, direction = "rightArrow") {
  return slide.shapes.add({
    geometry: direction,
    position,
    fill: color,
    line: { fill: color, width: 0 },
  });
}

function messageBand(slide, text, position, options = {}) {
  const accent = options.accent ?? C.red;
  rect(slide, position, options.fill ?? C.lighter, options.lineFill ?? C.light, 6);
  rect(slide, {
    left: position.left,
    top: position.top,
    width: 8,
    height: position.height,
  }, accent);
  textBox(slide, text, {
    left: position.left + 26,
    top: position.top + 8,
    width: position.width - 48,
    height: position.height - 16,
  }, {
    fontSize: options.fontSize ?? 22,
    bold: options.bold ?? true,
    color: options.color ?? C.ink,
    alignment: options.alignment ?? "center",
    verticalAlignment: "middle",
  });
}

function modelMetricCard(slide, model, setting, value, label, details, position, palette) {
  rect(slide, position, palette.pale, palette.color, 6);
  rect(slide, { left: position.left, top: position.top, width: 8, height: position.height }, palette.color);
  textBox(slide, model, {
    left: position.left + 22,
    top: position.top + 12,
    width: position.width - 40,
    height: 28,
  }, { fontSize: 22, bold: true, color: palette.color, autoFit: "none" });
  textBox(slide, setting, {
    left: position.left + 22,
    top: position.top + 42,
    width: position.width - 40,
    height: 24,
  }, { fontSize: 16, color: C.muted, autoFit: "none" });
  textBox(slide, value, {
    left: position.left + 20,
    top: position.top + 72,
    width: position.width - 40,
    height: 56,
  }, { fontSize: 42, bold: true, color: C.ink, autoFit: "none" });
  textBox(slide, label, {
    left: position.left + 22,
    top: position.top + 126,
    width: position.width - 40,
    height: 24,
  }, { fontSize: 16, color: C.muted, autoFit: "none" });
  textBox(slide, details, {
    left: position.left + 22,
    top: position.top + 154,
    width: position.width - 40,
    height: position.height - 164,
  }, { fontSize: 14, bold: true, color: C.ink, verticalAlignment: "top", autoFit: "none" });
}

function modelLegend(slide, left, top) {
  rect(slide, { left, top: top + 4, width: 14, height: 14 }, C.blue, C.blue, 2);
  textBox(slide, "LLaMA", { left: left + 22, top, width: 90, height: 24 }, {
    fontSize: 16, color: C.ink, autoFit: "none", insets: { top: 0, right: 0, bottom: 0, left: 0 },
  });
  rect(slide, { left: left + 112, top: top + 4, width: 14, height: 14 }, C.orange, C.orange, 2);
  textBox(slide, "LLaDA", { left: left + 134, top, width: 90, height: 24 }, {
    fontSize: 16, color: C.ink, autoFit: "none", insets: { top: 0, right: 0, bottom: 0, left: 0 },
  });
}

function slideBase(slide, title, number, backup = false) {
  slide.background.fill = C.white;
  rect(slide, { left: 0, top: 0, width: 14, height: H }, C.red);
  textBox(slide, title, { left: 60, top: 34, width: 1100, height: 64 }, {
    fontSize: 36,
    bold: true,
    color: C.ink,
    autoFit: "none",
    verticalAlignment: "middle",
  });
  if (backup) {
    textBox(slide, "BACKUP", { left: 1110, top: 43, width: 100, height: 32 }, {
      fontSize: 15,
      bold: true,
      color: C.red,
      alignment: "right",
      autoFit: "none",
    });
  }
  line(slide, 60, 105, 1160, 0, C.light, 1);
  textBox(slide, `Niels Hannemann  |  Master's Thesis Defense`, { left: 60, top: 684, width: 520, height: 22 }, {
    fontSize: 12,
    color: C.muted,
    autoFit: "none",
  });
  textBox(slide, String(number), { left: 1160, top: 682, width: 54, height: 24 }, {
    fontSize: 12,
    color: C.muted,
    alignment: "right",
    autoFit: "none",
  });
}

const mainSlideTimings = [
  "0:20", "1:10", "1:20", "1:15", "1:30", "2:00", "1:30",
  "1:20", "1:30", "1:30", "1:20", "1:20", "1:20", "1:00",
];
let mainSlideNoteIndex = 0;

function addNotes(slide, timing, body, source = "") {
  const resolvedTiming = timing === "Backup"
    ? timing
    : (mainSlideTimings[mainSlideNoteIndex++] ?? timing);
  const parts = [`Timing: ${resolvedTiming}`, body];
  if (source) parts.push(`Sources: ${source}`);
  slide.speakerNotes.textFrame.setText(parts);
  slide.speakerNotes.setVisible(true);
}

function addBulletList(slide, items, position, options = {}) {
  const paragraphs = items.map((item) => ({
    bulletCharacter: "•",
    marginLeft: 20 * 12700,
    indent: -10 * 12700,
    spaceAfter: (options.spaceAfterPt ?? 10) * 100,
    runs: [item],
  }));
  return textBox(slide, paragraphs, position, {
    fontSize: options.fontSize ?? 24,
    color: options.color ?? C.ink,
    lineSpacing: options.lineSpacing ?? 1.0,
  });
}

function applyChartFont(chart) {
  applyPresentationChartFont(chart, { fontFamily: FONT });
}

// Slide 1: title
{
  const slide = presentation.slides.add();
  slide.background.fill = C.white;
  rect(slide, { left: 0, top: 0, width: 18, height: H }, C.red);
  addImage(slide, "logo", { left: 64, top: 32, width: 430, height: 158 }, {
    alt: "University of Hamburg logo",
    crop: { left: 0.05, top: 0.16, right: 0.18, bottom: 0.24 },
  });
  textBox(slide, "Evaluating Linguistic Ambiguity", { left: 76, top: 224, width: 1080, height: 72 }, {
    fontSize: 46,
    bold: true,
    color: C.ink,
    autoFit: "none",
  });
  textBox(slide, "in Autoregressive and Masked Diffusion Language Models", { left: 76, top: 298, width: 1080, height: 108 }, {
    fontSize: 38,
    bold: true,
    color: C.red,
    autoFit: "shrinkText",
  });
  textBox(slide, "Master's Thesis Defense", { left: 78, top: 440, width: 460, height: 44 }, {
    fontSize: 25,
    color: C.muted,
    autoFit: "none",
  });
  textBox(slide, "Niels Hannemann", { left: 78, top: 520, width: 420, height: 42 }, {
    fontSize: 28,
    bold: true,
    autoFit: "none",
  });
  textBox(slide, "Primary supervisor: Dr. Michaela Regneri\nSecondary supervisor: Prof. Dr. Sören Laue", { left: 78, top: 572, width: 720, height: 64 }, {
    fontSize: 18,
    color: C.muted,
  });
  textBox(slide, "University of Hamburg  |  Department of Informatics", { left: 78, top: 668, width: 700, height: 24 }, {
    fontSize: 14,
    color: C.muted,
    autoFit: "none",
  });
  addNotes(slide, "0:20", "Good morning. This thesis asks what it means for a language model to handle an ambiguous sentence well. I compare one autoregressive checkpoint, LLaMA 3.1 8B, with one masked diffusion checkpoint, LLaDA 8B. The central result is methodological: the apparent winner changes with the behavior that the evaluation measures.");
}

// Slide 2: hook
{
  const slide = presentation.slides.add();
  slideBase(slide, "One sentence, two valid readings", 2);
  textBox(slide, "“The editor did not find many mistakes in the paper.”", { left: 98, top: 136, width: 1084, height: 86 }, {
    fontSize: 36,
    bold: true,
    alignment: "center",
    verticalAlignment: "middle",
    fill: C.lighter,
    line: { fill: C.light, width: 1 },
    borderRadius: 8,
  });
  rect(slide, { left: 112, top: 276, width: 10, height: 198 }, C.readingOne);
  textBox(slide, "Reading A", { left: 148, top: 270, width: 420, height: 44 }, { fontSize: 24, bold: true, color: C.readingOne });
  textBox(slide, "The paper contained only a few mistakes.", { left: 148, top: 328, width: 430, height: 92 }, { fontSize: 29, bold: true });
  textBox(slide, "The editor found most of what was there.", { left: 148, top: 424, width: 430, height: 50 }, { fontSize: 20, color: C.muted });
  rect(slide, { left: 668, top: 276, width: 10, height: 198 }, C.readingTwo);
  textBox(slide, "Reading B", { left: 704, top: 270, width: 420, height: 44 }, { fontSize: 24, bold: true, color: C.readingTwo });
  textBox(slide, "Many mistakes may have existed, but the editor missed them.", { left: 704, top: 328, width: 430, height: 106 }, { fontSize: 29, bold: true });
  textBox(slide, "Later context could resolve which reading was intended.", { left: 704, top: 440, width: 430, height: 54 }, { fontSize: 20, color: C.muted });
  messageBand(slide, "Does a model recognize both readings, express both, or settle on one?", {
    left: 116, top: 548, width: 1048, height: 64,
  }, { fontSize: 25 });
  addNotes(slide, "1:20", "Start with the sentence and let the audience read it. The first reading says that only a few mistakes existed. The second allows many mistakes, but says that the editor did not find them. A model can react to this ambiguity in several ways. It might assign sensible scores to both readings when they are supplied, yet generate only one of them. It might also shift toward one reading as its own continuation grows. Those are different behaviors, and the thesis separates them rather than treating ambiguity handling as one score.", "Thesis Figure 1 and Introduction; AMBIENT example from Liu et al. (2023)");
}

// Slide 3: research questions
{
  const slide = presentation.slides.add();
  slideBase(slide, "Three behaviors under one broad label", 3);
  const rows = [
    { n: "1", y: 154, title: "Rank supplied readings", body: "Does every valid reading score ahead of a related invalid distractor?" },
    { n: "2", y: 302, title: "Cover readings in free generation", body: "Which annotated readings receive support in the model's own continuations?" },
    { n: "3", y: 450, title: "Change score balance as context grows", body: "Do two fixed reading scores become more balanced or more one-sided?" },
  ];
  for (const row of rows) {
    textBox(slide, row.n, { left: 88, top: row.y, width: 80, height: 78 }, {
      fontSize: 47,
      bold: true,
      alignment: "center",
      verticalAlignment: "middle",
      color: C.white,
      fill: C.darkRed,
      line: { fill: C.darkRed, width: 0 },
      borderRadius: 39,
      autoFit: "none",
    });
    textBox(slide, row.title, { left: 208, top: row.y - 2, width: 880, height: 44 }, {
      fontSize: 29,
      bold: true,
      color: C.ink,
      autoFit: "none",
    });
    textBox(slide, row.body, { left: 208, top: row.y + 49, width: 940, height: 48 }, {
      fontSize: 23,
      color: C.ink,
    });
  }
  messageBand(slide, "Do these three evaluations lead to the same comparison of LLaMA and LLaDA?", {
    left: 116, top: 594, width: 1048, height: 62,
  }, { fontSize: 23 });
  addNotes(slide, "1:30", "The thesis turns the broad phrase ambiguity handling into three concrete questions. First, can a checkpoint rank readings that the benchmark gives it? Second, does it express those readings when it generates freely? Third, how does the relative score balance of two readings change as context is added? These questions share the same AMBIENT inputs and the same two base checkpoints, but they do not test the same behavior. The main empirical question is whether they nevertheless produce the same model comparison.");
}

// Slide 4: mechanisms
{
  const slide = presentation.slides.add();
  slideBase(slide, "Two generation paradigms", 4);
  rect(slide, { left: 66, top: 126, width: 548, height: 426 }, C.bluePale, C.light, 8);
  rect(slide, { left: 666, top: 126, width: 548, height: 426 }, C.orangePale, C.light, 8);
  textBox(slide, "Autoregressive: LLaMA 3.1 8B", { left: 76, top: 130, width: 520, height: 40 }, { fontSize: 26, bold: true, color: C.blue });
  addImage(slide, "ar", { left: 72, top: 183, width: 535, height: 208 }, { alt: "Autoregressive next-token prediction" });
  textBox(slide, "Predicts one next token from the fixed left context.\nEach emitted token becomes context for the next choice.", {
    left: 104, top: 410, width: 470, height: 104,
  }, { fontSize: 21, alignment: "center", verticalAlignment: "middle" });
  textBox(slide, "Masked diffusion: LLaDA 8B", { left: 680, top: 130, width: 520, height: 40 }, { fontSize: 26, bold: true, color: C.orange });
  addImage(slide, "diffusion", { left: 672, top: 183, width: 535, height: 208 }, { alt: "Masked diffusion token reconstruction" });
  textBox(slide, "Predicts masked positions over repeated updates.\nVisible tokens on both sides can influence the remaining masks.", {
    left: 704, top: 410, width: 470, height: 104,
  }, { fontSize: 21, alignment: "center", verticalAlignment: "middle" });
  messageBand(slide, "The checkpoints are similar in scale, but differ in training and other design choices; this is a checkpoint comparison, not a causal architecture test.", {
    left: 88, top: 574, width: 1100, height: 64,
  }, { accent: C.hypothesis, fontSize: 20, bold: false });
  addNotes(slide, "1:30", "At a high level, LLaMA generates from left to right. Once it emits a token, that token becomes part of the context for every later prediction. LLaDA begins with masked continuation positions and reveals predictions over repeated updates. A word near the end can therefore be visible while an earlier position remains masked. This difference motivates the comparison, because it changes how context becomes available. The checkpoints are similarly sized and the LLaDA authors aligned many architecture parameters with LLaMA 3 8B. They still differ in training and other design choices, so any architecture-level explanation remains a hypothesis rather than an isolated causal effect.", "Dubey et al. (2024); Nie et al. (2025); thesis Sections 1.1 and 2.2");
}

// Slide 5: AMBIENT example and color key
{
  const slide = presentation.slides.add();
  slideBase(slide, "One AMBIENT item", 5);
  textBox(slide, "AMBIENT provides 543 items with this basic structure. Here, the premise is ambiguous.", { left: 76, top: 122, width: 1120, height: 36 }, {
    fontSize: 22,
    color: C.muted,
    alignment: "center",
    autoFit: "none",
  });

  semanticBlock(slide, "Ambiguous premise", "I don't know how big the music school is.", {
    left: 74, top: 174, width: 550, height: 116,
  }, { color: C.ambiguous, pale: C.ambiguousPale }, { bodySize: 23, bodyBold: true });
  semanticBlock(slide, "Hypothesis", "I don't know how many people attend the music school.", {
    left: 656, top: 174, width: 550, height: 116,
  }, { color: C.hypothesis, pale: C.hypothesisPale }, { bodySize: 23, bodyBold: true });

  textBox(slide, "Candidate sentences for the ambiguous premise", { left: 74, top: 314, width: 1132, height: 32 }, {
    fontSize: 22,
    bold: true,
    color: C.ink,
    alignment: "center",
    autoFit: "none",
  });

  semanticBlock(slide, "Gold reading 1", "I don't know how many people attend the music school.", {
    left: 74, top: 360, width: 354, height: 180,
  }, { color: C.readingOne, pale: C.readingOnePale }, {
    bodySize: 19,
    tag: "NLI label: entailment",
  });
  semanticBlock(slide, "Gold reading 2", "I don't know how big the music school building is.", {
    left: 463, top: 360, width: 354, height: 180,
  }, { color: C.readingTwo, pale: C.readingTwoPale }, {
    bodySize: 19,
    tag: "NLI label: neutral",
  });
  semanticBlock(slide, "Distractor", "I don't know how big the music library is.", {
    left: 852, top: 360, width: 354, height: 180,
  }, { color: C.distractor, pale: C.distractorPale }, {
    bodySize: 19,
    tag: "Related, but not a valid reading",
  });

  messageBand(slide, "The hypothesis stays fixed. Replacing the premise with a gold reading determines the NLI label.", {
    left: 116, top: 578, width: 1048, height: 54,
  }, { accent: C.hypothesis, fontSize: 21 });
  addNotes(slide, "1:30", "AMBIENT contains 543 original items. This music-school item is ambiguous in the premise. The hypothesis asks about attendance. The first gold reading also concerns attendance and therefore entails the hypothesis. The second makes the building-size interpretation explicit, which leaves the hypothesis neutral. AMBIENT also supplies a related but invalid distractor about a music library. These colors now stay fixed across the three primary experiments: teal for the ambiguous premise, gray for the hypothesis, green and purple for the two readings, and red for the distractor. Some items contain more than two readings, but this two-reading example is sufficient to explain the experimental logic.", "Liu et al. (2023); thesis Section 3.1");
}

// Legacy Slide 5 layout retained as disabled source reference.
if (false) {
  const slide = presentation.slides.add();
  slideBase(slide, "Evaluation setup", 5);
  textBox(slide, "AMBIENT", { left: 78, top: 136, width: 280, height: 48 }, { fontSize: 31, bold: true, color: C.red });
  textBox(slide, "543", { left: 78, top: 192, width: 220, height: 86 }, { fontSize: 64, bold: true, color: C.ink, autoFit: "none" });
  textBox(slide, "ambiguous premise–hypothesis pairs", { left: 82, top: 274, width: 310, height: 70 }, { fontSize: 23, color: C.muted });
  addBulletList(slide, [
    "Explicit disambiguated readings",
    "NLI labels for each reading",
    "One related invalid distractor",
  ], { left: 74, top: 366, width: 330, height: 170 }, { fontSize: 21, spaceAfterPt: 8 });
  line(slide, 438, 132, 0, 470, C.light, 2);
  textBox(slide, "The same inputs support three primary experiments", { left: 492, top: 136, width: 690, height: 48 }, { fontSize: 28, bold: true });
  const exp = [
    { y: 210, c: C.blue, t: "Reading ranking", d: "Change the source candidate; compare rescoring under the ambiguous input." },
    { y: 326, c: C.green, t: "Free-continuation coverage", d: "Fix the ambiguous prompt; compare sampled outputs with the readings." },
    { y: 442, c: C.orange, t: "Reading-score profiles", d: "Fix two readings; vary the AR prefix or diffusion mask ratio." },
  ];
  for (const e of exp) {
    rect(slide, { left: 492, top: e.y + 3, width: 9, height: 73 }, e.c);
    textBox(slide, e.t, { left: 522, top: e.y, width: 620, height: 36 }, { fontSize: 25, bold: true, color: e.c });
    textBox(slide, e.d, { left: 522, top: e.y + 42, width: 650, height: 48 }, { fontSize: 20, color: C.ink });
  }
  textBox(slide, "Controls examine generation quality and hidden-state accessibility. An instruction-following comparison remains supplementary.", { left: 492, top: 574, width: 690, height: 58 }, {
    fontSize: 20,
    color: C.muted,
    fill: C.lighter,
    line: { fill: C.light, width: 1 },
    borderRadius: 6,
    verticalAlignment: "middle",
  });
  addNotes(slide, "1:30", "All three primary experiments use AMBIENT. It provides 543 ambiguous NLI items, explicit disambiguations, the NLI label that follows from each reading, and a related distractor that is not a valid reading. The same data can therefore support three different tests. Ranking changes the source candidate. Free generation fixes the ambiguous prompt and examines the resulting output pool. The profile experiment fixes two target readings and changes the context used to score them. Generation quality and probing are controls rather than additional research questions.", "Liu et al. (2023); thesis Sections 3.1 and 3.2");
}

// Slide 6: ranking with the shared AMBIENT example
{
  const slide = presentation.slides.add();
  slideBase(slide, "Reading ranking", 6);
  textBox(slide, "Generation prompts", { left: 70, top: 126, width: 500, height: 30 }, {
    fontSize: 22, bold: true, alignment: "center", autoFit: "none",
  });
  semanticBlock(slide, "Reading 1", "people attend", {
    left: 70, top: 168, width: 155, height: 108,
  }, { color: C.readingOne, pale: C.readingOnePale }, { bodySize: 17, bodyBold: true, labelSize: 13 });
  semanticBlock(slide, "Reading 2", "school building", {
    left: 242, top: 168, width: 155, height: 108,
  }, { color: C.readingTwo, pale: C.readingTwoPale }, { bodySize: 17, bodyBold: true, labelSize: 13 });
  semanticBlock(slide, "Distractor", "music library", {
    left: 414, top: 168, width: 155, height: 108,
  }, { color: C.distractor, pale: C.distractorPale }, { bodySize: 17, bodyBold: true, labelSize: 13 });

  flowArrow(slide, { left: 288, top: 286, width: 62, height: 32 }, C.gray, "downArrow");
  semanticBlock(slide, "Continuation pools", "Sample one pool from each candidate, then keep every continuation fixed.", {
    left: 132, top: 326, width: 376, height: 92,
  }, { color: C.continuation, pale: C.continuationPale }, { bodySize: 17, labelSize: 13, bodyTop: 34 });
  flowArrow(slide, { left: 288, top: 428, width: 62, height: 32 }, C.gray, "downArrow");
  semanticBlock(slide, "Rescore after ambiguous premise", "I don't know how big the music school is.", {
    left: 120, top: 468, width: 400, height: 100,
  }, { color: C.ambiguous, pale: C.ambiguousPale }, { bodySize: 18, labelSize: 13, bodyTop: 34 });

  textBox(slide, "Strict ranking accuracy", { left: 618, top: 126, width: 570, height: 30 }, {
    fontSize: 22, bold: true, alignment: "center", autoFit: "none",
  });
  const chart = slide.charts.add("bar", {
    position: { left: 602, top: 164, width: 606, height: 350 },
    categories: ["LLaMA original\nN=100", "LLaDA best\nN=10", "LLaMA subsampled\nN=10"],
    series: [{
      name: "Strict ranking accuracy",
      values: [76.06, 70.40, 70.40],
      fill: C.blue,
      points: [{ idx: 1, fill: C.orange }],
      valuesFormatCode: "0.0",
    }],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 62 },
    hasLegend: false,
    xAxis: { textStyle: { fontSize: 13, fill: C.ink }, line: { fill: C.light, width: 1 } },
    yAxis: { min: 0, max: 90, majorUnit: 10, title: "Strict accuracy (%)", majorGridlines: { fill: C.light, width: 1 }, textStyle: { fontSize: 13, fill: C.muted } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 14, bold: true, fill: C.ink } },
    chartFill: C.white,
    plotAreaFill: C.white,
    chartLine: { fill: "none", width: 0 },
    plotAreaLine: { fill: "none", width: 0 },
  });
  applyChartFont(chart);
  messageBand(slide, "Strict accuracy requires both readings to beat the distractor. After matching N, both estimates round to 70.4%.", {
    left: 92, top: 584, width: 1096, height: 62,
  }, { fontSize: 20 });
  addNotes(slide, "2:00", "The colors show exactly which parts of the AMBIENT item enter the ranking experiment. The attendance reading, the building-size reading, and the music-library distractor each serve as a separate generation prompt. Each prompt produces its own continuation pool. The generated text is then kept fixed and scored again after the teal ambiguous premise. The gray hypothesis established the NLI labels in the benchmark, but it is not an input to this scoring comparison. Strict accuracy requires both gold readings to rank ahead of the red distractor. With the original runs, LLaMA scores 76.06 percent and the best observed LLaDA setting scores 70.40 percent. Repeatedly subsampling LLaMA from 100 to 10 continuations per candidate produces the same rounded mean of 70.4 percent, although the uncertainty sources and evaluable item sets still differ.", "Thesis Sections 3.3 and 4.1");
}

// Legacy Slide 6 layout retained as disabled source reference.
if (false) {
  const slide = presentation.slides.add();
  slideBase(slide, "Reading ranking", 6);
  textBox(slide, "Procedure", { left: 74, top: 135, width: 330, height: 36 }, { fontSize: 25, bold: true, color: C.blue });
  const steps = [
    "Generate continuations from each reading and the distractor.",
    "Score each fixed continuation again after the ambiguous sentence.",
    "Count an item as correct only if every reading ranks ahead of the distractor.",
  ];
  steps.forEach((s, i) => {
    textBox(slide, String(i + 1), { left: 82, top: 198 + i * 116, width: 52, height: 52 }, {
      fontSize: 28, bold: true, color: C.white, alignment: "center", verticalAlignment: "middle",
      fill: C.blue, line: { fill: C.blue, width: 0 }, borderRadius: 26, autoFit: "none",
    });
    textBox(slide, s, { left: 154, top: 190 + i * 116, width: 350, height: 72 }, { fontSize: 21, verticalAlignment: "middle" });
  });
  const chart = slide.charts.add("bar", {
    position: { left: 534, top: 160, width: 666, height: 380 },
    categories: ["LLaMA original\nN=100", "LLaDA best\nN=10", "LLaMA subsampled\nN=10"],
    series: [{
      name: "Strict ranking accuracy",
      values: [76.06, 70.40, 70.40],
      fill: C.blue,
      points: [{ idx: 1, fill: C.orange }],
      valuesFormatCode: "0.0",
    }],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 62 },
    hasLegend: false,
    xAxis: { textStyle: { fontSize: 14, fill: C.ink }, line: { fill: C.light, width: 1 } },
    yAxis: { min: 0, max: 90, majorUnit: 10, title: "Strict accuracy (%)", majorGridlines: { fill: C.light, width: 1 }, textStyle: { fontSize: 14, fill: C.muted } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 15, bold: true, fill: C.ink } },
    chartFill: C.white,
    plotAreaFill: C.white,
    chartLine: { fill: "none", width: 0 },
    plotAreaLine: { fill: "none", width: 0 },
  });
  applyChartFont(chart);
  rect(slide, { left: 554, top: 560, width: 620, height: 68 }, C.lighter, C.light, 6);
  textBox(slide, "The 5.66-point LLaMA lead disappears after matching the continuation count. Both estimates round to 70.4%.", { left: 572, top: 570, width: 584, height: 48 }, {
    fontSize: 21,
    bold: true,
    alignment: "center",
    verticalAlignment: "middle",
  });
  addNotes(slide, "2:00", "The ranking experiment follows AMBIENT's basic idea. For every reading and for the distractor, I generate a pool of continuations. I then keep each continuation fixed and replace its original source sentence with the ambiguous sentence. A valid reading should suffer a smaller increase in loss than the distractor. Strict accuracy requires every reading to beat the distractor. With the original runs, LLaMA scores 76.06 percent and the best observed LLaDA setting scores 70.40 percent. The original pool sizes differ, however: 100 continuations per candidate for LLaMA and 10 for LLaDA. Repeatedly subsampling LLaMA to 10 produces a mean of 70.4 percent. The rounded estimates coincide, although their uncertainty reflects different sources and this does not prove equivalence.", "Thesis Sections 3.3 and 4.1");
}

// Slide 7: quality control
{
  const slide = presentation.slides.add();
  slideBase(slide, "High ranking accuracy can hide poor text quality", 7);
  modelMetricCard(slide, "LLaMA", "temperature 2.0", "84.7%", "ranking accuracy", "49.4% artifacts\nmedian PPL 108,848.7", {
    left: 70, top: 140, width: 320, height: 202,
  }, { color: C.blue, pale: C.bluePale });
  modelMetricCard(slide, "LLaDA", "T = 2", "70.4%", "ranking accuracy", "20.5% artifacts\nmedian PPL 1,368.4", {
    left: 70, top: 360, width: 320, height: 202,
  }, { color: C.orange, pale: C.orangePale });
  addImage(slide, "quality", { left: 420, top: 132, width: 790, height: 430 }, { alt: "Ranking accuracy versus external-model perplexity" });
  messageBand(slide, "Ranking accuracy answers a narrow compatibility question; it does not show whether the continuations are usable.", {
    left: 92, top: 584, width: 1096, height: 62,
  }, { fontSize: 21 });
  addNotes(slide, "1:40", "The quality control changes the interpretation of the ranking result. The highest ranking accuracy in the sweep comes from LLaMA at temperature 2.0, but almost half of its outputs are flagged as artifacts, and the median perplexity of the remaining outputs is extreme under both reference models. The best-ranking LLaDA setting also has a substantial artifact rate and high perplexity. More reverse updates improve the surface quality of LLaDA's text, but ranking accuracy falls. This means ranking is useful for the narrow compatibility question, but it cannot by itself tell us whether the model generates useful language.", "Thesis Sections 3.4 and 4.2; plot generated from archived results");
}

// Slide 8: free-continuation coverage with the shared AMBIENT example
{
  const slide = presentation.slides.add();
  slideBase(slide, "Free continuations: spread versus reading coverage", 8);
  textBox(slide, "The model sees the ambiguous premise alone. The gold readings enter when the outputs are evaluated.", {
    left: 84, top: 122, width: 1112, height: 42,
  }, { fontSize: 23, bold: true, alignment: "center", color: C.ink });

  semanticBlock(slide, "Generation prompt", "I don't know how big the music school is.", {
    left: 66, top: 190, width: 360, height: 128,
  }, { color: C.ambiguous, pale: C.ambiguousPale }, { bodySize: 21, bodyBold: true });
  flowArrow(slide, { left: 446, top: 230, width: 64, height: 40 }, C.gray);
  semanticBlock(slide, "100 continuations", "Sample a pool directly from the ambiguous premise.", {
    left: 530, top: 190, width: 296, height: 128,
  }, { color: C.continuation, pale: C.continuationPale }, { bodySize: 19, bodyTop: 38 });
  flowArrow(slide, { left: 844, top: 230, width: 64, height: 40 }, C.gray);
  semanticBlock(slide, "Reading 1", "people attend", {
    left: 928, top: 174, width: 280, height: 92,
  }, { color: C.readingOne, pale: C.readingOnePale }, { bodySize: 18, bodyBold: true, labelSize: 13, bodyTop: 34 });
  semanticBlock(slide, "Reading 2", "school building", {
    left: 928, top: 278, width: 280, height: 92,
  }, { color: C.readingTwo, pale: C.readingTwoPale }, { bodySize: 18, bodyBold: true, labelSize: 13, bodyTop: 34 });

  line(slide, 76, 390, 1128, 0, C.light, 1);
  textBox(slide, "Output geometry", { left: 88, top: 414, width: 500, height: 38 }, {
    fontSize: 26, bold: true, color: C.ink, alignment: "center",
  });
  textBox(slide, "MCD measures pairwise spread.\nSilhouette measures separation under a fixed partition.", {
    left: 104, top: 466, width: 468, height: 80,
  }, { fontSize: 21, alignment: "center", verticalAlignment: "middle" });

  textBox(slide, "Support for both readings", { left: 692, top: 414, width: 500, height: 38 }, {
    fontSize: 26, bold: true, color: C.ink, alignment: "center",
  });
  textBox(slide, "MTC-Cos assigns outputs by similarity.\nMTC-NLI counts direct entailment support.", {
    left: 708, top: 466, width: 468, height: 80,
  }, { fontSize: 21, alignment: "center", verticalAlignment: "middle" });

  messageBand(slide, "Different wording can widen the pool without increasing support for both readings.", {
    left: 116, top: 574, width: 1048, height: 60,
  }, { fontSize: 21 });
  addNotes(slide, "1:20", "The free-continuation experiment uses the same AMBIENT item differently. The model receives only the teal ambiguous premise. It generates 100 continuations without seeing the green attendance reading or the purple building-size reading. Those readings enter only during evaluation. The gray original hypothesis is also absent from the generation prompt. MCD and silhouette describe the geometry of the whole pool. MTC-Cos and MTC-NLI instead compare each continuation with the two colored reading targets and focus on the reading that receives the least support. A varied pool can therefore remain concentrated on one interpretation.", "Thesis Sections 3.5 and 4.3");
}

// Legacy Slide 8 layout retained as disabled source reference.
if (false) {
  const slide = presentation.slides.add();
  slideBase(slide, "Free continuations: variation is not reading coverage", 8);
  textBox(slide, "A varied output pool can still repeat one interpretation in many different words.", { left: 96, top: 128, width: 1088, height: 50 }, {
    fontSize: 26,
    bold: true,
    alignment: "center",
    color: C.darkRed,
  });
  addImage(slide, "coverageConcept", { left: 72, top: 196, width: 1136, height: 360 }, { alt: "Difference between output spread and reading coverage" });
  textBox(slide, "Dispersion and clustering describe output geometry.", { left: 96, top: 580, width: 520, height: 42 }, { fontSize: 22, bold: true, color: C.blue, alignment: "center" });
  textBox(slide, "MTC asks how much support reaches the least-covered reading.", { left: 658, top: 580, width: 520, height: 42 }, { fontSize: 22, bold: true, color: C.orange, alignment: "center" });
  addNotes(slide, "1:20", "The second primary experiment generates 100 continuations directly from every ambiguous sentence. Before showing the numbers, this distinction matters. A pool can be very diverse in wording or topic while expressing the same reading. I therefore combine geometric measures with two minimum-target-coverage measures. For every item, MTC focuses on the annotated reading that receives the least support. MTC-Cos assigns outputs by embedding similarity. MTC-NLI counts only outputs that an NLI classifier judges to entail a reading. The two approaches answer related but different questions.", "Thesis Sections 3.5 and 4.3");
}

// Slide 9: coverage results
{
  const slide = presentation.slides.add();
  slideBase(slide, "Free generation gives a split result", 9);
  textBox(slide, "Output geometry", { left: 72, top: 126, width: 540, height: 40 }, { fontSize: 25, bold: true, alignment: "center" });
  const geometry = slide.charts.add("bar", {
    position: { left: 72, top: 174, width: 540, height: 342 },
    categories: ["Mean cosine distance", "Silhouette"],
    series: [
      { name: "LLaMA", values: [0.823, 0.140], fill: C.blue, valuesFormatCode: "0.000" },
      { name: "LLaDA", values: [0.645, 0.273], fill: C.orange, valuesFormatCode: "0.000" },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 55 },
    hasLegend: false,
    yAxis: { min: 0, max: 0.9, majorUnit: 0.1, numberFormatCode: "0.0", majorGridlines: { fill: C.light, width: 1 }, textStyle: { fontSize: 13, fill: C.muted } },
    xAxis: { textStyle: { fontSize: 13, fill: C.ink } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 13, bold: true, fill: C.ink } },
    chartFill: C.white, plotAreaFill: C.white, chartLine: { fill: "none", width: 0 }, plotAreaLine: { fill: "none", width: 0 },
  });
  applyChartFont(geometry);
  textBox(slide, "Support for annotated readings", { left: 668, top: 126, width: 540, height: 40 }, { fontSize: 25, bold: true, alignment: "center" });
  const support = slide.charts.add("bar", {
    position: { left: 668, top: 174, width: 540, height: 342 },
    categories: ["MTC-Cos (%)", "MTC-NLI (%)"],
    series: [
      { name: "LLaMA", values: [33.3, 2.2], fill: C.blue, valuesFormatCode: "0.0" },
      { name: "LLaDA", values: [30.3, 9.7], fill: C.orange, valuesFormatCode: "0.0" },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 55 },
    hasLegend: false,
    yAxis: { min: 0, max: 40, majorUnit: 5, numberFormatCode: "0", majorGridlines: { fill: C.light, width: 1 }, textStyle: { fontSize: 13, fill: C.muted } },
    xAxis: { textStyle: { fontSize: 13, fill: C.ink } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 13, bold: true, fill: C.ink } },
    chartFill: C.white, plotAreaFill: C.white, chartLine: { fill: "none", width: 0 }, plotAreaLine: { fill: "none", width: 0 },
  });
  applyChartFont(support);
  modelLegend(slide, 530, 516);
  messageBand(slide, "LLaMA spreads farther; LLaDA provides more NLI support for the least-covered reading. Spread and reading coverage are different properties.", {
    left: 84, top: 558, width: 1120, height: 70,
  }, { fontSize: 21 });
  addNotes(slide, "1:40", "The four measures do not produce one ordering. LLaMA has the larger mean cosine distance, so its continuations are more dispersed. LLaDA has the larger silhouette score when the number of clusters is fixed to the number of annotated readings. When continuations are forced to the nearest reading in embedding space, MTC-Cos slightly favors LLaMA. The stricter NLI-based measure strongly favors LLaDA: the least-covered reading receives 9.7 percent support, compared with 2.2 percent for LLaMA. The same contrast remains under disambiguated prompts and several robustness checks. The conclusion is not that one checkpoint has more diversity, but that spread, cluster geometry, and reading support are different properties.", "Thesis Section 4.3 and Table 7");
}

// Slide 10: reading-score profiles with the shared AMBIENT example
{
  const slide = presentation.slides.add();
  slideBase(slide, "Reading-score profiles", 10);
  textBox(slide, "The ambiguous premise provides context. The same two reading targets are rescored at 21 states.", {
    left: 84, top: 120, width: 1112, height: 42,
  }, { fontSize: 23, bold: true, alignment: "center" });

  semanticBlock(slide, "Context", "I don't know how big the music school is.", {
    left: 70, top: 176, width: 350, height: 112,
  }, { color: C.ambiguous, pale: C.ambiguousPale }, { bodySize: 19, bodyBold: true });
  semanticBlock(slide, "Reading 1 target", "people attend", {
    left: 455, top: 176, width: 350, height: 112,
  }, { color: C.readingOne, pale: C.readingOnePale }, { bodySize: 20, bodyBold: true });
  semanticBlock(slide, "Reading 2 target", "school building", {
    left: 840, top: 176, width: 370, height: 112,
  }, { color: C.readingTwo, pale: C.readingTwoPale }, { bodySize: 20, bodyBold: true });

  line(slide, 76, 310, 1128, 0, C.light, 1);
  textBox(slide, "LLaMA: generated prefix grows", { left: 70, top: 330, width: 540, height: 36 }, {
    fontSize: 24, bold: true, color: C.blue, alignment: "center",
  });
  textBox(slide, "prompt", { left: 78, top: 386, width: 142, height: 82 }, {
    fontSize: 19, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.bluePale, line: { fill: C.blue, width: 1 }, borderRadius: 6,
  });
  flowArrow(slide, { left: 228, top: 410, width: 34, height: 30 }, C.gray);
  textBox(slide, "prompt + 10\ngenerated tokens", { left: 270, top: 386, width: 150, height: 82 }, {
    fontSize: 18, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.bluePale, line: { fill: C.blue, width: 1 }, borderRadius: 6,
  });
  flowArrow(slide, { left: 428, top: 410, width: 34, height: 30 }, C.gray);
  textBox(slide, "prompt + 20\ngenerated tokens", { left: 470, top: 386, width: 150, height: 82 }, {
    fontSize: 18, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.bluePale, line: { fill: C.blue, width: 1 }, borderRadius: 6,
  });

  textBox(slide, "LLaDA: fewer target tokens remain masked", { left: 670, top: 330, width: 540, height: 36 }, {
    fontSize: 24, bold: true, color: C.orange, alignment: "center",
  });
  textBox(slide, "all target\ntokens masked", { left: 678, top: 386, width: 142, height: 82 }, {
    fontSize: 18, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.orangePale, line: { fill: C.orange, width: 1 }, borderRadius: 6,
  });
  flowArrow(slide, { left: 828, top: 410, width: 34, height: 30 }, C.gray);
  textBox(slide, "half of the target\ntokens visible", { left: 870, top: 386, width: 150, height: 82 }, {
    fontSize: 18, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.orangePale, line: { fill: C.orange, width: 1 }, borderRadius: 6,
  });
  flowArrow(slide, { left: 1028, top: 410, width: 34, height: 30 }, C.gray);
  textBox(slide, "one target\ntoken masked", { left: 1070, top: 386, width: 142, height: 82 }, {
    fontSize: 18, bold: true, alignment: "center", verticalAlignment: "middle",
    fill: C.orangePale, line: { fill: C.orange, width: 1 }, borderRadius: 6,
  });

  messageBand(slide, "At every state, score the green and purple targets. Binary entropy H summarizes the balance between their normalized weights.", {
    left: 116, top: 512, width: 1048, height: 72,
  }, { accent: C.hypothesis, fontSize: 20 });
  textBox(slide, "H = 1: equal weights", { left: 200, top: 610, width: 300, height: 34 }, {
    fontSize: 22, bold: true, color: C.ink, alignment: "center",
  });
  textBox(slide, "H near 0: one reading dominates", { left: 700, top: 610, width: 380, height: 34 }, {
    fontSize: 22, bold: true, color: C.distractor, alignment: "center",
  });
  addNotes(slide, "1:30", "The profile experiment keeps the green attendance reading and the purple building-size reading fixed as targets. The teal ambiguous premise supplies the initial context; the gray original hypothesis is not rescored. For LLaMA, I append one greedily generated token at a time and rescore both targets after every prefix, up to 20 tokens. For LLaDA, the prompt remains fixed while progressively more tokens of each target become visible; the same mask schedule is applied separately to both readings. At each of 21 states, the two losses become normalized weights. Binary entropy equals one when the weights are equal and approaches zero when one target dominates. The horizontal progress variable therefore indexes two model-specific procedures rather than a shared generation timeline.", "Thesis Section 3.7 and Figure 4");
}

// Legacy Slide 10 layout retained as disabled source reference.
if (false) {
  const slide = presentation.slides.add();
  slideBase(slide, "Reading-score profiles", 10);
  textBox(slide, "Keep two readings fixed and change the scoring context over 21 states.", { left: 92, top: 126, width: 1096, height: 44 }, {
    fontSize: 25,
    bold: true,
    alignment: "center",
  });
  addImage(slide, "profileConcept", { left: 60, top: 184, width: 1160, height: 372 }, { alt: "Construction of LLaMA and LLaDA reading-score profiles" });
  textBox(slide, "H = 1.0", { left: 146, top: 582, width: 160, height: 34 }, { fontSize: 24, bold: true, color: C.green, alignment: "center" });
  textBox(slide, "equal weights", { left: 128, top: 618, width: 196, height: 28 }, { fontSize: 18, color: C.muted, alignment: "center" });
  textBox(slide, "H ≈ 0.47", { left: 542, top: 582, width: 180, height: 34 }, { fontSize: 24, bold: true, color: C.orange, alignment: "center" });
  textBox(slide, "90/10 weights", { left: 536, top: 618, width: 192, height: 28 }, { fontSize: 18, color: C.muted, alignment: "center" });
  textBox(slide, "H → 0", { left: 956, top: 582, width: 150, height: 34 }, { fontSize: 24, bold: true, color: C.red, alignment: "center" });
  textBox(slide, "one-sided weights", { left: 926, top: 618, width: 212, height: 28 }, { fontSize: 18, color: C.muted, alignment: "center" });
  addNotes(slide, "1:40", "The third experiment follows the balance between two fixed reading scores. For LLaMA, I extend the ambiguous prompt one greedily generated token at a time and rescore the same two readings after every extension. For LLaDA, I keep the prompt fixed and reveal progressively more tokens of each target reading while reconstructing the remaining masks. At each of 21 states, the two losses become normalized weights. Binary entropy measures their balance: one bit means equal weights, while values near zero mean that one reading receives almost all weight. The horizontal axis is relative progress within each model-specific procedure, not a shared generation timeline.", "Thesis Section 3.7 and Figure 4");
}

// Slide 11: profile results
{
  const slide = presentation.slides.add();
  slideBase(slide, "LLaDA ends less one-sided on the gold-reading comparison", 11);
  addImage(slide, "profile", { left: 58, top: 136, width: 812, height: 430 }, { alt: "Mean reading-preference entropy profiles" });
  rect(slide, { left: 900, top: 140, width: 310, height: 420 }, C.lighter, C.light, 8);
  textBox(slide, "Endpoint summaries", { left: 922, top: 162, width: 266, height: 34 }, {
    fontSize: 23, bold: true, alignment: "center", autoFit: "none",
  });
  textBox(slide, "End entropy", { left: 928, top: 214, width: 254, height: 30 }, {
    fontSize: 19, bold: true, alignment: "center", color: C.muted,
  });
  textBox(slide, "0.243", { left: 918, top: 254, width: 128, height: 48 }, {
    fontSize: 37, bold: true, color: C.blue, alignment: "center", autoFit: "none",
  });
  textBox(slide, "0.319", { left: 1060, top: 254, width: 128, height: 48 }, {
    fontSize: 37, bold: true, color: C.orange, alignment: "center", autoFit: "none",
  });
  textBox(slide, "LLaMA", { left: 918, top: 304, width: 128, height: 24 }, { fontSize: 16, color: C.muted, alignment: "center" });
  textBox(slide, "LLaDA", { left: 1060, top: 304, width: 128, height: 24 }, { fontSize: 16, color: C.muted, alignment: "center" });
  line(slide, 928, 348, 254, 0, C.light, 1);
  textBox(slide, "One-sided endpoints", { left: 924, top: 370, width: 262, height: 30 }, {
    fontSize: 19, bold: true, alignment: "center", color: C.muted,
  });
  textBox(slide, "53.2%", { left: 918, top: 412, width: 128, height: 48 }, {
    fontSize: 35, bold: true, color: C.blue, alignment: "center", autoFit: "none",
  });
  textBox(slide, "38.5%", { left: 1060, top: 412, width: 128, height: 48 }, {
    fontSize: 35, bold: true, color: C.orange, alignment: "center", autoFit: "none",
  });
  textBox(slide, "lower is less one-sided", { left: 930, top: 482, width: 250, height: 28 }, {
    fontSize: 16, color: C.muted, alignment: "center",
  });
  messageBand(slide, "This is a descriptive, target-dependent comparison: the distractor control reverses the endpoint point estimate.", {
    left: 84, top: 584, width: 1120, height: 62,
  }, { fontSize: 20 });
  addNotes(slide, "1:30", "On the gold-reading comparison, LLaMA's mean profile stays fairly flat. LLaDA first becomes more one-sided and then grows more balanced toward the endpoint. Its mean end entropy is higher, and fewer profiles end below the fixed 0.05-bit cutoff: 38.5 percent compared with 53.2 percent for LLaMA. These are descriptive cross-model differences. The procedures use different kinds of context and different loss scales. The target pair also matters. When one gold reading is replaced by the distractor, the endpoint point estimate reverses, although its interval includes zero. The result therefore supports a target-dependent profile difference, not a calibrated claim that one architecture preserves more uncertainty.", "Thesis Sections 4.5 and 5.3");
}

// Slide 12: synthesis
{
  const slide = presentation.slides.add();
  slideBase(slide, "The answer depends on the behavior measured", 12);
  textBox(slide, "Behavior", { left: 142, top: 124, width: 190, height: 26 }, {
    fontSize: 16, bold: true, color: C.muted, autoFit: "none",
  });
  textBox(slide, "What we observed", { left: 370, top: 124, width: 410, height: 26 }, {
    fontSize: 16, bold: true, color: C.muted, autoFit: "none",
  });
  textBox(slide, "What it means", { left: 824, top: 124, width: 340, height: 26 }, {
    fontSize: 16, bold: true, color: C.muted, autoFit: "none",
  });
  const rows = [
    {
      n: "1", top: 154, title: "Reading\nranking",
      observed: "LLaMA leads at N=100; matched N=10 estimates both round to 70.4%.",
      meaning: "The comparison changes with sampling and scoring budgets.",
    },
    {
      n: "2", top: 270, title: "Free\ncontinuations",
      observed: "LLaMA spreads farther; LLaDA has stronger NLI support for the least-covered reading.",
      meaning: "Output variation and reading coverage are different properties.",
    },
    {
      n: "3", top: 386, title: "Reading-score\nprofiles",
      observed: "Fewer LLaDA gold-reading profiles end below the one-sided cutoff.",
      meaning: "The profile difference is descriptive and target-dependent.",
    },
  ];
  for (const row of rows) {
    rect(slide, { left: 70, top: row.top, width: 1138, height: 102 }, C.lighter, C.light, 6);
    textBox(slide, row.n, { left: 88, top: row.top + 23, width: 56, height: 56 }, {
      fontSize: 29, bold: true, color: C.white, alignment: "center", verticalAlignment: "middle",
      fill: C.darkRed, line: { fill: C.darkRed, width: 0 }, borderRadius: 28, autoFit: "none",
    });
    textBox(slide, row.title, { left: 160, top: row.top + 19, width: 176, height: 66 }, {
      fontSize: 21, bold: true, verticalAlignment: "middle",
    });
    line(slide, 348, row.top + 16, 0, 70, C.light, 1);
    textBox(slide, row.observed, { left: 370, top: row.top + 14, width: 410, height: 74 }, {
      fontSize: 19, verticalAlignment: "middle",
    });
    line(slide, 802, row.top + 16, 0, 70, C.light, 1);
    textBox(slide, row.meaning, { left: 824, top: row.top + 14, width: 356, height: 74 }, {
      fontSize: 19, verticalAlignment: "middle",
    });
  }
  rect(slide, { left: 116, top: 510, width: 1048, height: 54 }, C.softInk, C.light, 6);
  textBox(slide, "Controls", { left: 142, top: 524, width: 120, height: 28 }, {
    fontSize: 18, bold: true, color: C.darkRed, autoFit: "none",
  });
  textBox(slide, "High ranking can coexist with poor text, and the probe crossover also appears without ambiguity.", {
    left: 264, top: 518, width: 870, height: 40,
  }, { fontSize: 18, verticalAlignment: "middle" });
  messageBand(slide, "No checkpoint performs best across all three primary evaluations.", {
    left: 116, top: 584, width: 1048, height: 62,
  }, { fontSize: 24 });
  addNotes(slide, "1:30", "Putting the results together answers the main question. The ranking experiment gives LLaMA an advantage only under the original unequal continuation counts. The free-generation experiment splits: LLaMA spreads farther, while LLaDA's least-covered reading receives more support from the NLI evaluator. The profile experiment finds fewer one-sided LLaDA endpoints for two gold readings, but on model-specific scales. The controls matter as well. High ranking accuracy can come from degraded text, and the layerwise probe crossover is not specific to ambiguity. There is therefore no defensible single ordering of the two checkpoints across these behaviors.", "Thesis Chapters 4 and 5");
}

// Slide 13: limitations
{
  const slide = presentation.slides.add();
  slideBase(slide, "Scope and limitations", 13);
  textBox(slide, "Limits of the evidence", { left: 74, top: 132, width: 520, height: 40 }, {
    fontSize: 26, bold: true, color: C.ink,
  });
  const limits = [
    { left: 72, top: 188, title: "Model coverage", body: "One benchmark and one base checkpoint per generation paradigm." },
    { left: 336, top: 188, title: "Configuration selection", body: "The best LLaDA ranking setting was selected on the evaluation data." },
    { left: 72, top: 330, title: "Semantic judgments", body: "Most semantic decisions come from automatic evaluators." },
    { left: 336, top: 330, title: "Open checks", body: "Profile convergence and threshold sensitivity remain untested." },
  ];
  for (const item of limits) {
    rect(slide, { left: item.left, top: item.top, width: 250, height: 122 }, C.softInk, C.light, 6);
    rect(slide, { left: item.left, top: item.top, width: 6, height: 122 }, C.hypothesis);
    textBox(slide, item.title, { left: item.left + 20, top: item.top + 12, width: 214, height: 28 }, {
      fontSize: 18, bold: true, color: C.hypothesis, autoFit: "none",
    });
    textBox(slide, item.body, { left: item.left + 20, top: item.top + 46, width: 210, height: 62 }, {
      fontSize: 17, verticalAlignment: "middle",
    });
  }
  line(slide, 624, 142, 0, 402, C.light, 2);
  rect(slide, { left: 666, top: 144, width: 542, height: 182 }, C.greenPale, C.readingOne, 8);
  textBox(slide, "What generalizes", { left: 692, top: 164, width: 490, height: 30 }, {
    fontSize: 21, bold: true, color: C.readingOne, alignment: "center",
  });
  textBox(slide, "Evaluation design", { left: 692, top: 208, width: 490, height: 48 }, {
    fontSize: 34, bold: true, color: C.readingOne, alignment: "center", autoFit: "none",
  });
  textBox(slide, "Ranking, free-generation coverage, and score profiles should be reported as different behaviors.", {
    left: 712, top: 264, width: 450, height: 48,
  }, { fontSize: 19, alignment: "center", verticalAlignment: "middle" });
  rect(slide, { left: 666, top: 352, width: 542, height: 182 }, C.softRed, C.distractor, 8);
  textBox(slide, "Scope of the model claim", { left: 692, top: 372, width: 490, height: 30 }, {
    fontSize: 21, bold: true, color: C.distractor, alignment: "center",
  });
  textBox(slide, "Evaluated checkpoints", { left: 692, top: 416, width: 490, height: 48 }, {
    fontSize: 32, bold: true, color: C.distractor, alignment: "center", autoFit: "none",
  });
  textBox(slide, "The experiments do not establish an architecture-wide ordering.", {
    left: 712, top: 476, width: 450, height: 42,
  }, { fontSize: 20, alignment: "center", verticalAlignment: "middle" });
  messageBand(slide, "The broadest conclusion is about evaluation design, not a universal model ranking.", {
    left: 84, top: 584, width: 1120, height: 62,
  }, { accent: C.hypothesis, fontSize: 21 });
  addNotes(slide, "1:30", "The strongest general conclusion concerns evaluation design, not a universal ordering of architectures. The model comparison covers one benchmark and one checkpoint from each generation paradigm. The best LLaDA ranking configuration was selected and evaluated on the same data, so it needs confirmation on a held-out test set. Most semantic judgments are automatic. Finally, the reading-score profiles still need a reconstruction-sample convergence study and a threshold sweep. These limitations restrict the checkpoint-level claims, but they do not remove the central lesson: the three evaluations measure different behaviors and should not be collapsed into one number.", "Thesis Section 5.4");
}

// Slide 14: conclusion
{
  const slide = presentation.slides.add();
  slideBase(slide, "Conclusion", 14);
  textBox(slide, "Ambiguity handling is not one capability", { left: 104, top: 142, width: 1070, height: 74 }, {
    fontSize: 43,
    bold: true,
    alignment: "center",
    color: C.darkRed,
    autoFit: "none",
  });
  const rows = [
    { n: "1", y: 250, text: "Ranking supplied readings is sensitive to continuation count and LLaDA's reconstruction budget." },
    { n: "2", y: 356, text: "Broad output variation does not guarantee support for every annotated reading." },
    { n: "3", y: 462, text: "Score profiles add a target-dependent view, but remain descriptive across models." },
  ];
  for (const row of rows) {
    rect(slide, { left: 96, top: row.y - 10, width: 1088, height: 82 }, C.lighter, C.light, 6);
    textBox(slide, row.n, { left: 122, top: row.y + 2, width: 58, height: 58 }, {
      fontSize: 30, bold: true, color: C.white, alignment: "center", verticalAlignment: "middle",
      fill: C.darkRed, line: { fill: C.darkRed, width: 0 }, borderRadius: 29, autoFit: "none",
    });
    textBox(slide, row.text, { left: 212, top: row.y - 2, width: 930, height: 62 }, { fontSize: 24, verticalAlignment: "middle" });
  }
  messageBand(slide, "An ambiguity evaluation should state which behavior it measures.", {
    left: 116, top: 584, width: 1048, height: 62,
  }, { fontSize: 25 });
  addNotes(slide, "1:10", "The thesis therefore answers its research questions with a qualified no: the three evaluations do not lead to the same model ordering. Ranking supplied readings is sensitive to how many continuations and reconstruction samples enter the estimate. Free-generation diversity does not by itself show that several readings are represented. Reading-score profiles provide another useful view, but the cross-model values remain descriptive. The practical conclusion is simple: an evaluation of ambiguity should state the behavior it measures and report the controls needed to interpret it. Thank you.", "Thesis Chapter 6");
}

// Backup 15: scoring
{
  const slide = presentation.slides.add();
  slideBase(slide, "Scoring procedures", 15, true);
  textBox(slide, "Autoregressive continuation loss", { left: 82, top: 140, width: 520, height: 42 }, { fontSize: 27, bold: true, color: C.blue });
  textBox(slide, "L_AR(y | x) = − Σ_j log p(w_j | x, w_<j)", { left: 88, top: 216, width: 520, height: 76 }, { fontSize: 25, bold: true, typeface: MONO, alignment: "center", verticalAlignment: "middle", fill: C.bluePale, line: { fill: C.blue, width: 1 }, borderRadius: 6 });
  textBox(slide, "Exact next-token negative log-likelihood for the fixed continuation.", { left: 100, top: 316, width: 494, height: 62 }, { fontSize: 22, alignment: "center" });
  textBox(slide, "Masked reconstruction estimate", { left: 682, top: 140, width: 520, height: 42 }, { fontSize: 27, bold: true, color: C.orange });
  textBox(slide, "L_rec(y | x) = average loss over K random mask patterns", { left: 688, top: 216, width: 520, height: 76 }, { fontSize: 23, bold: true, typeface: MONO, alignment: "center", verticalAlignment: "middle", fill: C.orangePale, line: { fill: C.orange, width: 1 }, borderRadius: 6 });
  textBox(slide, "Each sample predicts selected masked tokens from the prompt and the visible target tokens.", { left: 700, top: 316, width: 494, height: 82 }, { fontSize: 22, alignment: "center" });
  messageBand(slide, "K controls estimator variance and cost. T controls how many reverse updates generate the continuation. They affect different parts of the pipeline.", {
    left: 112, top: 474, width: 1056, height: 112,
  }, { accent: C.hypothesis, fontSize: 23 });
  addNotes(slide, "Backup", "Use this slide if asked how the two models produce comparable sequence scores. LLaMA has an exact autoregressive factorization. LLaDA does not assign a standard left-to-right likelihood, so the thesis uses the repository's Monte Carlo reconstruction estimator. K is the number of random masks used for the estimate. T is the number of reverse updates used during generation.", "Thesis Section 3.2.3; official LLaDA scoring implementation");
}

// Backup 16: sensitivity
{
  const slide = presentation.slides.add();
  slideBase(slide, "LLaDA ranking sensitivity", 16, true);
  addImage(slide, "sensitivity", { left: 94, top: 130, width: 1090, height: 470 }, { alt: "LLaDA ranking accuracy over K and T" });
  messageBand(slide, "Increasing K changes the estimate for the same generated text. Changing T changes the generated text itself.", {
    left: 132, top: 606, width: 1010, height: 54,
  }, { accent: C.hypothesis, fontSize: 19 });
  addNotes(slide, "Backup", "The plot separates the two budgets. At low K, strict ranking accuracy is roughly 0.37 to 0.43. At K=256 it rises to roughly 0.59 to 0.70. The conclusion is that the reconstruction budget must be reported and calibrated before comparing ranking scores.", "Thesis Section 4.1 and Figure 6");
}

// Backup 17: quality table
{
  const slide = presentation.slides.add();
  slideBase(slide, "Selected generation-quality results", 17, true);
  const table = slide.tables.add({
    rows: 7,
    columns: 6,
    left: 62,
    top: 146,
    width: 1156,
    height: 416,
    columnWidths: [280, 150, 145, 145, 230, 120],
    values: [
      ["Configuration", "Rank acc.", "Artifacts", "MCD", "Median PPL", "LexO"],
      ["LLaMA temp. 1.0", "0.761", "2.5%", "0.792", "48.9", "10.5%"],
      ["LLaMA temp. 2.0", "0.847", "49.4%", "0.822", "108,848.7", "0.5%"],
      ["LLaDA T=2", "0.704", "20.5%", "0.769", "1,368.4", "12.2%"],
      ["LLaDA T=4", "0.660", "41.2%", "0.806", "7,049.2", "6.2%"],
      ["LLaDA T=16", "0.676", "8.4%", "0.741", "162.1", "18.3%"],
      ["LLaDA T=64", "0.617", "6.4%", "0.616", "24.0", "27.6%"],
    ],
  });
  table.borders.assign({ style: "solid", fill: C.light, width: 1 });
  table.cells.block({ row: 0, column: 0, rowCount: 1, columnCount: 6 }).assign({ fill: C.ink, textStyle: { color: C.white, bold: true, fontSize: 17, typeface: FONT }, margins: { top: 7, right: 6, bottom: 7, left: 6 }, anchor: "middle" });
  table.cells.block({ row: 1, column: 0, rowCount: 6, columnCount: 6 }).assign({ textStyle: { color: C.ink, fontSize: 17, typeface: FONT }, margins: { top: 7, right: 6, bottom: 7, left: 6 }, anchor: "middle" });
  table.getCell(2, 0).fill = "#FDEBED";
  table.getCell(3, 0).fill = C.orangePale;
  table.getCell(4, 0).fill = C.orangePale;
  messageBand(slide, "Perplexity is computed only on unflagged continuations. The alternative Pythia scorer identifies the same extreme settings.", {
    left: 100, top: 586, width: 1080, height: 60,
  }, { accent: C.hypothesis, fontSize: 19, bold: false });
  addNotes(slide, "Backup", "Use this table to answer detailed questions about the quality control. MCD is embedding dispersion. LexO is lexical overlap with the prompt. Perplexity comes from a frozen reference model and is not treated as a complete quality measure.", "Thesis Table 6");
}

// Backup 18: coverage definitions
{
  const slide = presentation.slides.add();
  slideBase(slide, "Free-continuation metrics", 18, true);
  const defs = [
    { y: 140, c: C.ambiguous, title: "Mean cosine distance (MCD)", body: "Average pairwise distance between continuation embeddings. Higher values mean broader spread." },
    { y: 258, c: C.hypothesis, title: "Silhouette", body: "Separation under k-means with k fixed to the number of gold readings. It does not match clusters to readings." },
    { y: 376, c: C.readingTwo, title: "MTC-Cos", body: "Assign every continuation to its nearest gold reading, then report the smallest reading share." },
    { y: 494, c: C.readingOne, title: "MTC-NLI", body: "Count continuations that entail each gold reading, then report the smallest support share." },
  ];
  for (const d of defs) {
    rect(slide, { left: 80, top: d.y + 4, width: 10, height: 82 }, d.c);
    textBox(slide, d.title, { left: 116, top: d.y, width: 450, height: 38 }, { fontSize: 25, bold: true, color: d.c });
    textBox(slide, d.body, { left: 116, top: d.y + 42, width: 1030, height: 54 }, { fontSize: 21 });
  }
  addNotes(slide, "Backup", "The four metrics deliberately separate geometry from reading-anchored support. The two MTC metrics are defined in the thesis. MTC-Cos always assigns an output, even if it is off topic. MTC-NLI can assign one continuation to several readings or to none, depending on the classifier.", "Thesis Section 3.5");
}

// Backup 19: probing
{
  const slide = presentation.slides.add();
  slideBase(slide, "Supporting probing experiments", 19, true);
  addImage(slide, "probe", { left: 74, top: 150, width: 760, height: 470 }, { alt: "Layerwise NLI probe accuracy" });
  textBox(slide, "Linear probes", { left: 878, top: 162, width: 270, height: 38 }, { fontSize: 26, bold: true, color: C.hypothesis, alignment: "center" });
  textBox(slide, "LLaMA is higher in middle layers. LLaDA is higher in later layers.", { left: 862, top: 218, width: 306, height: 96 }, { fontSize: 23, alignment: "center" });
  textBox(slide, "Control result", { left: 878, top: 356, width: 270, height: 38 }, { fontSize: 26, bold: true, color: C.red, alignment: "center" });
  textBox(slide, "The same crossover appears on unambiguous NLI pairs, so it is not specific to ambiguity.", { left: 854, top: 412, width: 322, height: 110 }, { fontSize: 23, alignment: "center" });
  textBox(slide, "VNE changes are similarly small for disambiguations, distractors, and matched texts from other items.", { left: 850, top: 556, width: 330, height: 80 }, { fontSize: 19, color: C.muted, alignment: "center" });
  addNotes(slide, "Backup", "The probe predicts the NLI label from one hidden-state position. It measures linear accessibility, not whether the model uses the information during generation. The adapted VNE statistic summarizes the spectrum across token states. Its controls do not support an ambiguity-specific geometric change.", "Thesis Sections 3.6 and 4.4");
}

// Backup 20: profile details
{
  const slide = presentation.slides.add();
  slideBase(slide, "Reading-score profile summaries and controls", 20, true);
  textBox(slide, "Five summaries", { left: 76, top: 140, width: 430, height: 42 }, { fontSize: 27, bold: true });
  addBulletList(slide, [
    "Start entropy H₀",
    "End entropy H₁₀₀",
    "Peak entropy Hmax",
    "Area under the entropy curve",
    "Collapse Rate: share with H₁₀₀ < 0.05 bits",
  ], { left: 82, top: 204, width: 480, height: 330 }, { fontSize: 23, spaceAfterPt: 12 });
  line(slide, 622, 142, 0, 430, C.light, 2);
  textBox(slide, "Two target controls", { left: 676, top: 140, width: 440, height: 42 }, { fontSize: 27, bold: true });
  textBox(slide, "Distractor control", { left: 680, top: 218, width: 420, height: 36 }, { fontSize: 25, bold: true, color: C.distractor });
  textBox(slide, "Replace one gold reading with the fixed distractor from the same item.", { left: 684, top: 270, width: 430, height: 72 }, { fontSize: 22 });
  textBox(slide, "Cross-instance matched control", { left: 680, top: 384, width: 440, height: 36 }, { fontSize: 25, bold: true, color: C.hypothesis });
  textBox(slide, "Pair one reading with a length- and label-matched reading from another item.", { left: 684, top: 436, width: 430, height: 72 }, { fontSize: 22 });
  rect(slide, { left: 680, top: 550, width: 440, height: 70 }, C.lighter, C.light, 6);
  textBox(slide, "Bootstrap intervals quantify item variation. They do not calibrate the two score scales.", { left: 696, top: 560, width: 408, height: 50 }, { fontSize: 20, bold: true, alignment: "center" });
  addNotes(slide, "Backup", "Use this slide if asked about the profile summaries, the threshold, or target dependence. The 0.05-bit cutoff corresponds to a weight split of about 99.44 versus 0.56 percent. No threshold sweep was conducted, which is a stated limitation.", "Thesis Section 3.7");
}

// Backup 21: explanation
{
  const slide = presentation.slides.add();
  slideBase(slide, "Supplementary prompted explanation", 21, true);
  textBox(slide, "Instruction-tuned checkpoints receive a worked example and must state two interpretations with their NLI consequences.", { left: 100, top: 132, width: 1080, height: 66 }, { fontSize: 24, alignment: "center", bold: true });
  const chart = slide.charts.add("bar", {
    position: { left: 130, top: 230, width: 660, height: 320 },
    categories: ["LLaMA preferred", "LLaDA preferred", "Tie"],
    series: [{ name: "Judge decisions", values: [501, 42, 0], fill: C.blue, points: [{ idx: 1, fill: C.orange }, { idx: 2, fill: C.gray }] }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 58 },
    hasLegend: false,
    xAxis: { min: 0, max: 550, majorUnit: 100, majorGridlines: { fill: C.light, width: 1 }, textStyle: { fontSize: 14, fill: C.muted } },
    yAxis: { textStyle: { fontSize: 16, fill: C.ink } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fontSize: 16, bold: true, fill: C.ink } },
    chartFill: C.white, plotAreaFill: C.white, chartLine: { fill: "none", width: 0 }, plotAreaLine: { fill: "none", width: 0 },
  });
  applyChartFont(chart);
  textBox(slide, "Qualifications", { left: 852, top: 240, width: 290, height: 40 }, { fontSize: 27, bold: true, color: C.red, alignment: "center" });
  addBulletList(slide, [
    "The judge belongs to the LLaMA family.",
    "The fixed prompt targets premise ambiguity even for hypothesis-only items.",
    "Only aggregate historical decisions remain archived.",
  ], { left: 838, top: 310, width: 330, height: 240 }, { fontSize: 21, spaceAfterPt: 12 });
  addNotes(slide, "Backup", "This is supplementary because it uses instruction-tuned models and an explicit reasoning prompt rather than the base-model behaviors in the research questions. The judge prefers LLaMA in 501 of 543 comparisons, but the fixed prompt and judge family limit interpretation.", "Thesis Sections 3.8 and 4.6");
}

// Backup 22: reproducibility
{
  const slide = presentation.slides.add();
  slideBase(slide, "Reproducibility", 22, true);
  rect(slide, { left: 78, top: 140, width: 1124, height: 112 }, C.softRed, C.red, 7);
  rect(slide, { left: 78, top: 140, width: 8, height: 112 }, C.red);
  textBox(slide, "Repository", { left: 104, top: 156, width: 230, height: 30 }, {
    fontSize: 21, bold: true, color: C.red, autoFit: "none",
  });
  textBox(slide, "github.com/nielshannemann/ambient-thesis-evaluation", { left: 104, top: 196, width: 1058, height: 34 }, {
    fontSize: 22, bold: true, typeface: MONO, color: C.blue, autoFit: "shrinkText",
  });
  rect(slide, { left: 78, top: 270, width: 1124, height: 112 }, C.hypothesisPale, C.hypothesis, 7);
  rect(slide, { left: 78, top: 270, width: 8, height: 112 }, C.hypothesis);
  textBox(slide, "Frozen thesis revision", { left: 104, top: 286, width: 330, height: 30 }, {
    fontSize: 21, bold: true, color: C.hypothesis, autoFit: "none",
  });
  textBox(slide, "06565551f8998c744a500e33a2b92c19413058d5", { left: 104, top: 326, width: 920, height: 34 }, {
    fontSize: 21, typeface: MONO, color: C.ink, autoFit: "shrinkText",
  });
  rect(slide, { left: 78, top: 400, width: 1124, height: 154 }, C.ambiguousPale, C.ambiguous, 7);
  rect(slide, { left: 78, top: 400, width: 8, height: 154 }, C.ambiguous);
  textBox(slide, "Archived artifacts", { left: 104, top: 416, width: 300, height: 30 }, {
    fontSize: 21, bold: true, color: C.ambiguous, autoFit: "none",
  });
  textBox(slide, "Generated continuations and score summaries\nPrompt templates, split files, and analysis commands\nRuntime metadata and documented historical gaps", {
    left: 104, top: 456, width: 1036, height: 82,
  }, { fontSize: 19, lineSpacing: 1.12, verticalAlignment: "middle" });
  messageBand(slide, "Most analyses can be rerun from archived outputs without repeating expensive model inference.", {
    left: 112, top: 584, width: 1056, height: 62,
  }, { accent: C.hypothesis, fontSize: 20 });
  addNotes(slide, "Backup", "The public repository is frozen at the revision printed in the thesis. Most analyses can be repeated from archived generations without rerunning the expensive model inference. Some historical runs lack immutable model revision hashes or exact GPU metadata; those gaps are documented rather than reconstructed after the fact.", "Thesis Appendix A");
}

const requirements = {
  explicitTotalSlideCount: 22,
  requiredNativeChartOwnerSlides: [6, 9, 21],
  requiredNativeTableOwnerSlides: [17],
  materializeLiteralChartWorkbooks: true,
};
const fontPolicy = { basis: "design", families: [FONT, MONO] };
const expectedSlideSizeEmu = "12192000,6858000";
const stagingDir = path.join(WORKSPACE, "defense", ".codex-finalizer");
const receiptDir = path.join(WORKSPACE, ".codex-finalizer");
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(receiptDir, { recursive: true });
const candidatePath = path.join(stagingDir, "candidate-working.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

await finalizePresentation({
  ...requirements,
  workspaceDir: WORKSPACE,
  candidatePath,
  finalPath: FINAL_PPTX,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", expectedSlideSizeEmu,
    "--validate-bullet-geometry",
    "--validate-heading-fit",
    "--require-native-table-slide", "17",
  ],
  requiredNativeTableOwnerSlides: requirements.requiredNativeTableOwnerSlides,
  fontPolicy,
  verifyArtifactToolImport: true,
  receiptPath: path.join(
    receiptDir,
    "Hannemann_MSc_Defense_Working.validation.json",
  ),
});

console.log(FINAL_PPTX);
