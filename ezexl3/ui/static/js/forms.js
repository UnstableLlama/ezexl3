// ── Dynamic form rendering from command schemas ─────────────────

function renderForm(commandKey) {
  const cmd = COMMANDS[commandKey];
  if (!cmd) return;

  const container = document.getElementById("form-fields");
  container.innerHTML = "";

  // Fields with afterField are pinned directly under their anchor instead of
  // falling into the Options block, so they read as part of that control.
  const required = cmd.fields.filter(f => f.required && f.type !== "boolean" && !f.section && !f.group);
  const optional = cmd.fields.filter(f => !f.required && !f.section && !f.group && !f.afterField && (f.type !== "boolean" || f.toggleable));
  const booleans = cmd.fields.filter(f => f.type === "boolean" && !f.toggleable && !f.section && !f.group);
  const grouped = cmd.fields.filter(f => f.group && !f.section);
  const evals = cmd.fields.filter(f => f.section === "evals");

  // Required fields
  if (required.length) {
    for (const field of required) {
      appendFieldWithFollowers(container, cmd, field);
    }
  }

  // Optional fields
  if (optional.length) {
    const heading = document.createElement("div");
    heading.className = "form-section-label";
    heading.textContent = "Options";
    container.appendChild(heading);
    for (const field of optional) {
      appendFieldWithFollowers(container, cmd, field);
    }
  }

  // Collapsed subsections for rarely-used field groups (e.g. N-gram)
  for (const gid of [...new Set(grouped.map(f => f.group))]) {
    container.appendChild(createGroupEl(cmd, gid, grouped.filter(f => f.group === gid)));
  }

  // Boolean flags in a compact grid
  if (booleans.length) {
    const heading = document.createElement("div");
    heading.className = "form-section-label";
    heading.textContent = "Flags";
    container.appendChild(heading);
    const grid = document.createElement("div");
    grid.className = "toggle-grid";
    for (const field of booleans) {
      grid.appendChild(createToggleEl(field));
    }
    container.appendChild(grid);
  }

  // BPW fields render their tokens on input, but the flag buttons live in
  // the same container — build them once now so they show on an empty form.
  for (const field of cmd.fields) {
    if (field.bpwPaintFlags) rebuildBpwTokens(field.name, field.bpwPaintFlags);
  }

  // Side panels (right column)
  renderEvalsPanel(commandKey);
  renderMetadataPanel(commandKey);

  // Show/hide right panels container
  const rightPanels = document.getElementById("right-panels");
  const hasRight = cmd.hasMetadata || evals.length > 0;
  rightPanels.style.display = hasRight ? "" : "none";
}


function appendFieldWithFollowers(container, cmd, field) {
  container.appendChild(createFieldEl(field));
  for (const f of cmd.fields) {
    if (f.afterField === field.name) container.appendChild(createFieldEl(f));
  }
}


// A showWhen field is only rendered (and only contributes an arg) while the
// named global paint flag is on — e.g. sc_donor follows the -sc toggle.
function isFieldVisible(field) {
  if (!field.showWhen) return true;
  const { field: srcField, globalFlag } = field.showWhen;
  return !!(bpwGlobalState[srcField] && bpwGlobalState[srcField].has(globalFlag));
}


function updateConditionalFields() {
  const cmd = COMMANDS[activeCommand];
  if (!cmd) return;
  for (const field of cmd.fields) {
    if (!field.showWhen) continue;
    const row = document.getElementById(`row-${field.name}`);
    if (row) row.style.display = isFieldVisible(field) ? "" : "none";
  }
}


function createGroupEl(cmd, groupId, fields) {
  const meta = (cmd.groups || {})[groupId] || { label: groupId };
  const wrap = document.createElement("div");
  wrap.className = "form-group-collapsible";

  const header = document.createElement("div");
  header.className = "subsection-header";
  const title = document.createElement("span");
  title.textContent = meta.label;
  header.appendChild(title);
  const chevron = document.createElement("span");
  chevron.className = "chevron";
  chevron.innerHTML = "&#9660;";
  header.appendChild(chevron);
  wrap.appendChild(header);

  const body = document.createElement("div");
  body.className = "subsection-body";
  body.style.display = "none";
  if (meta.help) {
    const help = document.createElement("div");
    help.className = "form-help";
    help.textContent = meta.help;
    body.appendChild(help);
  }
  for (const field of fields) {
    body.appendChild(createFieldEl(field));
  }
  wrap.appendChild(body);

  header.addEventListener("click", () => {
    const open = body.style.display === "none";
    body.style.display = open ? "" : "none";
    chevron.innerHTML = open ? "&#9650;" : "&#9660;";
  });

  return wrap;
}


function createFieldEl(field) {
  const row = document.createElement("div");
  row.className = "form-row";
  row.id = `row-${field.name}`;
  if (field.showWhen) row.style.display = "none";

  const labelRow = document.createElement("div");
  labelRow.className = "form-label-row";
  const label = document.createElement("label");
  label.className = "form-label";
  label.textContent = field.label;
  if (field.required) {
    const star = document.createElement("span");
    star.className = "required-star";
    star.textContent = " *";
    label.appendChild(star);
  }
  labelRow.appendChild(label);

  if (field.toggleable) {
    const toggle = document.createElement("label");
    toggle.className = "field-toggle";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.id = `toggle-${field.name}`;
    toggle.appendChild(cb);
    const slider = document.createElement("span");
    slider.className = "toggle-slider";
    toggle.appendChild(slider);
    labelRow.appendChild(toggle);
  }
  row.appendChild(labelRow);

  if (field.help) {
    const help = document.createElement("div");
    help.className = "form-help";
    help.textContent = field.help;
    row.appendChild(help);
  }

  // Helper: also expose field.help as a hover tooltip on the input itself
  function attachHelpTooltip(el) {
    if (el && field.help) el.title = field.help;
  }

  let input;

  if (field.type === "boolean" && field.toggleable) {
    // Toggleable boolean — the toggle in the label row IS the input, no extra field needed
    // Create a hidden checkbox to serve as the field value for collectArgs
    input = document.createElement("input");
    input.type = "checkbox";
    input.id = `field-${field.name}`;
    input.style.display = "none";
    row.appendChild(input);
    // Sync the label-row toggle with the hidden field checkbox
    const toggleCb = row.querySelector(`#toggle-${field.name}`);
    if (toggleCb) {
      // defaultOn: start checked (e.g. KL Div and PPL are on by default)
      if (field.defaultOn) {
        toggleCb.checked = true;
        input.checked = true;
      }
      toggleCb.addEventListener("change", () => { input.checked = toggleCb.checked; });
    }
    return row;
  } else if (field.type === "path") {
    const wrap = document.createElement("div");
    wrap.className = "path-input-wrap";
    input = document.createElement("input");
    input.type = "text";
    input.className = "form-input";
    input.id = `field-${field.name}`;
    input.placeholder = field.placeholder || "/path/to/model";
    // Restore saved model directory
    if (field.name === "models" && savedConfig.last_model_dir) {
      input.value = savedConfig.last_model_dir;
    }
    // Save model directory on change
    if (field.name === "models") {
      input.addEventListener("change", () => {
        const v = input.value.trim();
        if (v) saveModelDir(v);
      });
    }
    const browseBtn = document.createElement("button");
    browseBtn.className = "browse-btn";
    browseBtn.textContent = "Browse";
    browseBtn.addEventListener("click", () => openBrowser(field.name));
    wrap.appendChild(input);
    wrap.appendChild(browseBtn);
    row.appendChild(wrap);
  } else if (field.type === "select") {
    input = document.createElement("select");
    input.className = "form-select";
    input.id = `field-${field.name}`;
    for (const c of field.choices) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      if (c === field.default) opt.selected = true;
      input.appendChild(opt);
    }
    row.appendChild(input);
  } else if (field.type === "template") {
    input = document.createElement("select");
    input.className = "form-select";
    input.id = `field-${field.name}`;
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "(default: basic)";
    input.appendChild(none);
    for (const t of templates) {
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      input.appendChild(opt);
    }
    row.appendChild(input);
  } else if (field.type === "number") {
    input = document.createElement("input");
    input.type = "number";
    input.className = "form-input";
    input.id = `field-${field.name}`;
    if (field.placeholder) input.placeholder = field.placeholder;
    if (field.default !== undefined) input.value = field.default;
    if (field.stripFlag) {
      // "Strip" sits beside the bits input: when checked the component is
      // removed from the quant, so its bitrate no longer applies.
      const wrap = document.createElement("div");
      wrap.className = "strip-wrap";
      const strip = document.createElement("label");
      strip.className = "strip-check";
      strip.title = field.stripHelp || "";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.id = `strip-${field.name}`;
      cb.addEventListener("change", () => row.classList.toggle("field-stripped", cb.checked));
      strip.appendChild(cb);
      strip.appendChild(document.createTextNode("Strip"));
      wrap.appendChild(input);
      wrap.appendChild(strip);
      row.appendChild(wrap);
    } else {
      row.appendChild(input);
    }
  } else if (field.type === "csv" && field.bpwPaintFlags) {
    // Tokenized BPW input with paint-mode flag highlighting
    const wrap = document.createElement("div");
    wrap.className = "bpw-token-wrap";

    input = document.createElement("input");
    input.type = "text";
    input.className = "form-input bpw-token-input";
    input.id = `field-${field.name}`;
    if (field.placeholder) input.placeholder = field.placeholder;

    const tokenDisplay = document.createElement("div");
    tokenDisplay.className = "bpw-token-display";
    tokenDisplay.id = `tokens-${field.name}`;

    // Sync: when input changes, rebuild tokens
    input.addEventListener("input", () => rebuildBpwTokens(field.name, field.bpwPaintFlags));
    input.addEventListener("change", () => rebuildBpwTokens(field.name, field.bpwPaintFlags));

    wrap.appendChild(input);
    wrap.appendChild(tokenDisplay);
    row.appendChild(wrap);
  } else {
    // text, csv
    input = document.createElement("input");
    input.type = "text";
    input.className = "form-input";
    input.id = `field-${field.name}`;
    if (field.placeholder) input.placeholder = field.placeholder;
    if (field.default !== undefined) input.value = field.default;
    // Auto-populate CUDA devices from detected GPUs
    if (field.name === "devices" && gpus.length > 0) {
      input.value = gpus.map(g => g.index).join(",");
    }
    row.appendChild(input);
  }

  // Expose field.help as a hover tooltip on the input element too
  attachHelpTooltip(input);

  // Wire up toggleable: start disabled (or enabled if defaultOn), grey out until toggled on
  if (field.toggleable) {
    const toggleCb = row.querySelector(`#toggle-${field.name}`);
    const setEnabled = (on) => {
      row.classList.toggle("field-disabled", !on);
      const inp = row.querySelector(`#field-${field.name}`);
      if (inp) inp.disabled = !on;
    };
    if (field.defaultOn) {
      setEnabled(true);
      if (toggleCb) toggleCb.checked = true;
    } else {
      setEnabled(false);
    }
    toggleCb.addEventListener("change", () => setEnabled(toggleCb.checked));
  }

  return row;
}


// ── BPW Paint Mode System ────────────────────────────────────────
// Per-BPW flag state: { fieldName: { bpwStr: Set<flagName> } }
const bpwFlagState = {};
// Global (non-paint) toggles for buttons rendered alongside paint
// buttons but applied universally instead of per-BPW: { fieldName: Set<flagName> }
const bpwGlobalState = {};

// BPW range: 1.0 to 8.0 inclusive. Below 1 is incoherent but allowed,
// above 8 isn't supported by exllamav3 and will error out.
function isValidBpw(s) {
  if (!s) return false;
  const n = Number(s);
  return Number.isFinite(n) && n >= 1 && n <= 8;
}
// Active paint mode: { fieldName, flagName } or null
let activePaint = null;

function togglePaintMode(fieldName, flagName, btn) {
  // Only clear the paint-mode buttons. Global toggles (e.g. -sc) own their
  // own active state via bpwGlobalState and must not be wiped here.
  const paintBtns = btn.parentElement.querySelectorAll(".bpw-paint-btn:not(.bpw-paint-btn-global)");

  if (activePaint && activePaint.fieldName === fieldName && activePaint.flagName === flagName) {
    // Deactivate current paint mode
    btn.classList.remove("active");
    activePaint = null;
  } else {
    // Deactivate any other paint button, activate this one
    paintBtns.forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activePaint = { fieldName, flagName };
  }
}

function rebuildBpwTokens(fieldName, paintFlags) {
  const input = document.getElementById(`field-${fieldName}`);
  const display = document.getElementById(`tokens-${fieldName}`);
  if (!input || !display) return;

  const raw = input.value.replace(/\s+/g, "");
  const parts = raw.split(",").filter(Boolean);

  // Initialize state for this field if needed
  if (!bpwFlagState[fieldName]) bpwFlagState[fieldName] = {};
  // Clean up flags for BPWs no longer in the input
  const currentSet = new Set(parts);
  for (const key of Object.keys(bpwFlagState[fieldName])) {
    if (!currentSet.has(key)) delete bpwFlagState[fieldName][key];
  }

  display.innerHTML = "";

  // Global toggles (e.g. -sc) apply to every token rather than being painted
  // on one at a time: they fold into each token's stripe pattern alongside
  // whatever was painted on it.
  const globalSet = bpwGlobalState[fieldName] || new Set();
  const globalStripes = [...globalSet];

  const validParts = parts.filter(isValidBpw);
  validParts.forEach((bpw, idx) => {
    const token = document.createElement("span");
    token.className = "bpw-token";
    token.textContent = bpw;
    token.dataset.bpw = bpw;
    token.title = "click a color then click me";

    // Apply flag colors — painted flags plus any global stripe flags, skipping
    // globals that don't reach this BPW (-frac stops at 4) and combo aliases
    // (-scp) whose member flags already draw their own stripes.
    const tokenStripes = globalStripes.filter(n => {
      const pf = paintFlags.find(p => p.name === n);
      if (!pf || pf.comboOf) return false;
      return !(pf.maxBpw && parseFloat(bpw) > pf.maxBpw);
    });
    const flags = new Set([...(bpwFlagState[fieldName][bpw] || []), ...tokenStripes]);
    applyTokenColor(token, flags, paintFlags);

    token.addEventListener("mousedown", (e) => {
      if (jobRunning) return;
      e.preventDefault();
      onTokenClick(fieldName, bpw, paintFlags);
    });
    display.appendChild(token);

    // Add comma separator (not the last one)
    if (idx < validParts.length - 1) {
      const sep = document.createElement("span");
      sep.className = "bpw-token-sep";
      sep.textContent = ",";
      display.appendChild(sep);
    }
  });

  // Paint buttons render inline after the tokens, always — they're the
  // legend for the colors as much as the control, so they shouldn't
  // vanish just because no BPW has been typed yet.
  const paintWrap = document.createElement("div");
  paintWrap.className = "bpw-paint-buttons";
  for (const pf of paintFlags) {
    // Dependent toggles (-frac) only appear once their parent (-sc) is on
    if (pf.showWhenGlobal && !globalSet.has(pf.showWhenGlobal)) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "bpw-paint-btn";
    if (pf.isGlobal) btn.classList.add("bpw-paint-btn-global");
    btn.dataset.paintFlag = pf.name;
    btn.dataset.paintColor = pf.color;
    btn.textContent = pf.label;
    btn.style.setProperty("--paint-color", pf.color);
    if (pf.tooltip) btn.title = pf.tooltip;
    if (jobRunning) btn.disabled = true;
    if (pf.isGlobal) {
      // Global toggle (e.g. -sc) — independent on/off, not paint mode.
      if (bpwGlobalState[fieldName]?.has(pf.name)) {
        btn.classList.add("active");
      }
      btn.addEventListener("mousedown", (e) => {
        if (jobRunning) return;
        e.preventDefault();
        if (!bpwGlobalState[fieldName]) bpwGlobalState[fieldName] = new Set();
        const set = bpwGlobalState[fieldName];
        const hadSc = set.has("sc");
        const turningOn = !set.has(pf.name);
        if (pf.comboOf) {
          // Combo toggle (e.g. -scp): toggles itself and all member flags together
          if (turningOn) {
            set.add(pf.name);
            for (const m of pf.comboOf) set.add(m);
          } else {
            set.delete(pf.name);
            for (const m of pf.comboOf) set.delete(m);
          }
        } else if (turningOn) {
          set.add(pf.name);
        } else {
          set.delete(pf.name);
          // Turning -sc off takes its dependents (-frac) with it
          for (const dep of paintFlags) {
            if (dep.showWhenGlobal === pf.name) set.delete(dep.name);
          }
        }
        // Keep combo toggles (-scp) in sync: active iff all member flags are active
        for (const combo of paintFlags) {
          if (!combo.comboOf) continue;
          if (combo.comboOf.every(m => set.has(m))) set.add(combo.name);
          else set.delete(combo.name);
        }
        // Rebuild so the token stripes + button active state stay in sync
        rebuildBpwTokens(fieldName, paintFlags);
        // -sc needs a low-distortion model to sample its calibration trace
        // from. It always runs, but with nothing >= 6 bpw around it falls back
        // to the bf16 model, which is far slower — worth flagging up front.
        if (!hadSc && set.has("sc")) {
          checkSelfcalDonor(document.querySelector(`#tokens-${fieldName} [data-paint-flag="sc"]`));
        }
      });
    } else {
      // Restore active state if this paint mode is currently on
      if (activePaint && activePaint.fieldName === fieldName && activePaint.flagName === pf.name) {
        btn.classList.add("active");
      }
      // Use mousedown so the click isn't eaten by the BPW input's blur
      // when the user clicks straight from typing into the entry field.
      btn.addEventListener("mousedown", (e) => {
        if (jobRunning) return;
        e.preventDefault();
        togglePaintMode(fieldName, pf.name, btn);
      });
    }
    paintWrap.appendChild(btn);
  }
  display.appendChild(paintWrap);

  updateConditionalFields();
}


// Ask the server what the -sc trace stage would pick as its donor for the
// current model dir, using repo_selfcal's own detection so the UI can't drift
// from the pipeline. Advisory only: a missing donor still runs, just slowly.
async function checkSelfcalDonor(btn) {
  const donorEl = document.getElementById("field-sc_donor");
  const modelEl = document.getElementById("field-models");
  const modelDir = modelEl ? modelEl.value.trim() : "";
  if (!modelDir) {
    if (donorEl) donorEl.placeholder = "auto (set a model directory first)";
    return;
  }

  let data;
  try {
    const res = await fetch("/api/selfcal-check?path=" + encodeURIComponent(modelDir));
    data = await res.json();
  } catch (_) {
    return;
  }
  if (!data || data.error) return;

  if (data.donor) {
    // Show the auto-pick as a placeholder rather than a value, so we don't
    // bake a path into the command that goes stale if the model dir changes.
    if (donorEl) donorEl.placeholder = `auto: ${data.donor}`;
    return;
  }

  if (donorEl) donorEl.placeholder = `auto: unquantized model (slow)`;
  flashPaintButton(btn);
  appendTerminal(
    `\n⚠️  No quant >= ${data.min_bpw} bpw under ${modelDir}. Self-calibrated ` +
    `quants will sample their calibration trace from the unquantized model — ` +
    `correct, but much slower. Point "SC Trace Generation Model" at a 6bpw+ ` +
    `quant to speed this up.\n`,
    "term-warn",
  );
}


function flashPaintButton(btn) {
  if (!btn) return;
  btn.classList.remove("paint-btn-flash");
  // Force a reflow so a repeated click restarts the animation
  void btn.offsetWidth;
  btn.classList.add("paint-btn-flash");
  setTimeout(() => btn.classList.remove("paint-btn-flash"), 1200);
}

function onTokenClick(fieldName, bpw, paintFlags) {
  if (!bpwFlagState[fieldName]) bpwFlagState[fieldName] = {};
  if (!bpwFlagState[fieldName][bpw]) bpwFlagState[fieldName][bpw] = new Set();

  const flags = bpwFlagState[fieldName][bpw];

  if (activePaint && activePaint.fieldName === fieldName) {
    // Toggle the active paint flag on this BPW
    if (flags.has(activePaint.flagName)) {
      flags.delete(activePaint.flagName);
    } else {
      flags.add(activePaint.flagName);
    }
  } else {
    // No paint mode active: clear all flags on this token
    flags.clear();
  }

  rebuildBpwTokens(fieldName, paintFlags);
}

function lighten(hex, amount) {
  // Lighten a hex color by mixing toward white
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  const nr = Math.min(255, Math.round(r + (255 - r) * amount));
  const ng = Math.min(255, Math.round(g + (255 - g) * amount));
  const nb = Math.min(255, Math.round(b + (255 - b) * amount));
  return `#${nr.toString(16).padStart(2,"0")}${ng.toString(16).padStart(2,"0")}${nb.toString(16).padStart(2,"0")}`;
}

function applyTokenColor(token, flags, paintFlags) {
  // Reset every style this function might set, so consecutive rebuilds
  // never leave stale visual state on a token.
  token.style.backgroundColor = "";
  token.style.backgroundImage = "";
  token.style.color = "";
  token.style.border = "";
  token.style.outline = "";
  token.style.outlineOffset = "";
  token.style.boxShadow = "";
  token.classList.remove("bpw-token-flagged");

  if (flags.size === 0) return;

  token.classList.add("bpw-token-flagged");

  // One stripe layer per flag, each keeping its own color and angle, so a
  // token carrying two flags reads as both patterns crossing rather than
  // as some third color. Layers stack over black; gaps are transparent so
  // the ones underneath show through.
  const layers = [...flags]
    .map(name => paintFlags.find(p => p.name === name))
    .filter(Boolean)
    .map(pf => `repeating-linear-gradient(${stripeAngle(pf.name)}, ` +
               `${pf.color} 0px, ${pf.color} 1px, transparent 1px, transparent 6px)`);
  if (!layers.length) return;

  token.style.color = "#fff";
  token.style.backgroundImage = layers.join(", ");
  token.style.backgroundColor = "#000";
}

// Accessibility: stripe angle distinguishes the flags without relying on
// color alone. -hq = horizontal, -sc = diagonal, -frac = the other diagonal
// (so -sc + -frac tokens cross-hatch), -yaqa = vertical.
function stripeAngle(flagName) {
  if (flagName === "hq") return "180deg";
  if (flagName === "sc") return "45deg";
  if (flagName === "frac") return "135deg";
  if (flagName === "yaqa") return "90deg";
  return "90deg";
}

function getBpwFlags(fieldName) {
  return bpwFlagState[fieldName] || {};
}


function syncFormLockState() {
  const container = document.getElementById("form-fields");
  if (!container) return;

  // Disable/enable all form inputs
  for (const el of container.querySelectorAll("input, select, button.browse-btn")) {
    el.disabled = jobRunning;
  }
  // Disable/enable all toggle sliders
  for (const el of container.querySelectorAll(".toggle-item input, .field-toggle input")) {
    el.disabled = jobRunning;
  }
  // Disable/enable paint buttons
  for (const btn of document.querySelectorAll(".bpw-paint-btn")) {
    btn.disabled = jobRunning;
  }
  // Disable/enable token clicks via CSS class
  for (const display of document.querySelectorAll(".bpw-token-display")) {
    display.classList.toggle("locked", jobRunning);
  }
  // Visual dim
  container.classList.toggle("form-locked", jobRunning);
}


function createToggleEl(field) {
  const item = document.createElement("label");
  item.className = "toggle-item";

  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.id = `field-${field.name}`;
  if (field.defaultOn) cb.checked = true;
  item.appendChild(cb);

  const slider = document.createElement("span");
  slider.className = "toggle-slider";
  item.appendChild(slider);

  const text = document.createElement("span");
  text.className = "toggle-label-text";
  text.textContent = field.label;
  if (field.help) text.title = field.help;
  item.appendChild(text);

  return item;
}


function collectArgs() {
  const cmd = COMMANDS[activeCommand];
  if (!cmd) return [];

  const args = [];
  const missing = [];

  for (const field of cmd.fields) {
    const el = document.getElementById(`field-${field.name}`);
    if (!el) continue;
    if (!isFieldVisible(field)) continue;

    if (field.type === "boolean") {
      if (field.invertFlag) {
        // Inverted: emit flag when UNchecked (e.g. --no-kl when KL toggle is off)
        if (!el.checked) args.push(field.flag);
      } else {
        if (el.checked) args.push(field.flag);
      }
      continue;
    }

    // A stripped component replaces its bits flag with the strip flag
    if (field.stripFlag) {
      const stripCb = document.getElementById(`strip-${field.name}`);
      if (stripCb && stripCb.checked) {
        args.push(field.stripFlag);
        continue;
      }
    }

    // Skip toggleable fields that are toggled off
    if (field.toggleable) {
      const toggleCb = document.getElementById(`toggle-${field.name}`);
      if (!toggleCb || !toggleCb.checked) continue;
    }

    const val = el.value.trim();

    if (field.required && !val) {
      missing.push(field.label);
      el.classList.add("input-error");
      continue;
    }
    el.classList.remove("input-error");

    if (!val) {
      // Toggleable fields with no value still emit the flag (e.g. -cb defaults to 3)
      if (field.toggleable) args.push(field.flag);
      continue;
    }

    if (field.type === "csv") {
      // Normalize: strip spaces around commas so "-d 0, 1" becomes "-d 0,1"
      let csv = val.replace(/\s*,\s*/g, ",").replace(/\s+/g, ",");
      // For BPW fields, drop out-of-range values (1-8 only)
      if (field.bpwPaintFlags) {
        csv = csv.split(",").filter(v => isValidBpw(v)).join(",");
        if (!csv) continue;
      }
      args.push(field.flag, csv);
      // Emit per-BPW paint flags (e.g. -hq 4,6 -sc 2.5)
      // and collect any global toggles (e.g. -sc) to append at the end.
      if (field.bpwPaintFlags) {
        const flagState = getBpwFlags(field.name);
        const globalSet = bpwGlobalState[field.name] || new Set();
        // When a combo toggle (-scp) is active, emit its shorthand flag
        // instead of redundantly emitting each member (-sc -frac -yaqa).
        const coveredByCombo = new Set();
        for (const pf of field.bpwPaintFlags) {
          if (pf.isGlobal && pf.comboOf && globalSet.has(pf.name)) {
            for (const m of pf.comboOf) coveredByCombo.add(m);
          }
        }
        for (const pf of field.bpwPaintFlags) {
          if (pf.isGlobal) {
            if (coveredByCombo.has(pf.name)) continue;
            const parentOn = !pf.showWhenGlobal || globalSet.has(pf.showWhenGlobal);
            if (globalSet.has(pf.name) && parentOn) args.push(pf.flag);
            continue;
          }
          const flagged = Object.entries(flagState)
            .filter(([, flags]) => flags.has(pf.name))
            .map(([bpw]) => bpw);
          if (flagged.length > 0) {
            args.push(pf.flag, flagged.join(","));
          }
        }
      }
    } else if (field.type === "select" || field.type === "template") {
      if (val) {
        args.push(field.flag, val);
      }
    } else if (field.type === "number") {
      args.push(field.flag, val);
    } else {
      // text, path
      args.push(field.flag, val);
    }
  }

  if (missing.length) {
    return { error: `Required: ${missing.join(", ")}` };
  }
  return args;
}


function saveModelDir(dir) {
  savedConfig.last_model_dir = dir;
  fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ last_model_dir: dir }),
  }).catch(() => {});
}


// ── Metadata panel (README fields with lock buttons) ─────────────

const META_FIELDS = [
  { key: "AUTHOR", label: "Author", help: "Model author / organization" },
  { key: "MODEL_DIR", label: "Model Directory", help: "Filesystem path that holds the quantized BPW subfolders. Mirrors the Model Directory form field above — lock to confirm it's the right path.", mirror: "models", transient: true },
  { key: "MODEL", label: "Model Name", help: "Base model name" },
  { key: "REPOLINK", label: "Repo Link", help: "Link to original model" },
  { key: "USER", label: "Quantized By", help: "Your HuggingFace username" },
];

// Return the metadata fields the active command should expose. Commands
// may set `metadataFields: ["MODEL", "USER"]` to show only a subset; by
// default all non-transient fields are shown. Transient fields (e.g.
// MODEL_DIR, which is a UI-only mirror) are opt-in via metadataFields.
function getVisibleMetaFields(cmd) {
  if (cmd && Array.isArray(cmd.metadataFields) && cmd.metadataFields.length) {
    const set = new Set(cmd.metadataFields);
    return META_FIELDS.filter(f => set.has(f.key));
  }
  return META_FIELDS.filter(f => !f.transient);
}

function allVisibleMetaFieldsReady(cmd) {
  const visible = getVisibleMetaFields(cmd);
  if (!visible.length) return true;
  return visible.every(f => {
    const field = document.querySelector(`.meta-field[data-key="${f.key}"]`);
    const input = document.getElementById(`meta-${f.key}`);
    return field && field.classList.contains("locked") && input && input.value.trim();
  });
}

function renderMetadataPanel(commandKey) {
  const panel = document.getElementById("metadata-panel");
  const cmd = COMMANDS[commandKey];

  if (!cmd || !cmd.hasMetadata) {
    panel.style.display = "none";
    return;
  }

  panel.style.display = "";
  // Preserve waiting state across re-renders (pulse animation on the panel
  // signals "lock me to resume" — there is no Resume button anymore; the
  // backend auto-resumes as soon as it polls a locked model-name field).
  if (metadataWaitingDir) {
    panel.classList.add("metadata-waiting");
  }

  const container = document.getElementById("metadata-fields");
  container.innerHTML = "";

  const visibleFields = getVisibleMetaFields(cmd);
  for (const f of visibleFields) {
    const div = document.createElement("div");
    div.className = "meta-field";
    div.dataset.key = f.key;

    const row = document.createElement("div");
    row.className = "meta-field-row";

    const label = document.createElement("label");
    label.className = "meta-label";
    label.textContent = f.label;
    row.appendChild(label);
    div.appendChild(row);

    if (f.help) {
      const help = document.createElement("div");
      help.className = "meta-help";
      help.textContent = f.help;
      div.appendChild(help);
    }

    // Input + lock button side by side
    const inputRow = document.createElement("div");
    inputRow.className = "meta-input-row";

    const input = document.createElement("input");
    input.type = "text";
    input.className = "meta-input";
    input.id = `meta-${f.key}`;
    // Mirror fields (e.g. MODEL_DIR mirrors the -m form field) are read-only
    // — the user edits the source and this just reflects the value.
    if (f.mirror) {
      input.readOnly = true;
      input.placeholder = "Set via Model Directory above";
    }
    input.addEventListener("input", updateMetadataConfirm);
    inputRow.appendChild(input);

    const lockBtn = document.createElement("button");
    lockBtn.type = "button";
    lockBtn.className = "meta-lock";
    lockBtn.dataset.key = f.key;
    lockBtn.title = "Lock this field";
    lockBtn.textContent = "\u{1F513}";  // unlocked
    lockBtn.addEventListener("click", () => toggleMetaLock(f.key));
    inputRow.appendChild(lockBtn);

    div.appendChild(inputRow);
    container.appendChild(div);
  }

  // Wire model dir changes to reload defaults + sync any mirror fields
  const modelInput = document.getElementById("field-models");
  if (modelInput) {
    modelInput.addEventListener("change", () => {
      loadMetadataDefaults(true);
      syncModelDirMirror(true);
    });
    // Live sync while the user is typing, so the mirror never falls behind.
    modelInput.addEventListener("input", () => syncModelDirMirror(true));
  }

  // Apply run-locked state if a job is already running
  syncMetaLockState();
  syncModelDirMirror(false);
  updateMetadataConfirm();
  loadMetadataDefaults(false);
}


// Copy the -m form field's value into any metadata fields marked with
// `mirror: "models"` (currently just MODEL_DIR). If the value actually
// changed, clear that field's lock — the user has to re-confirm after
// editing the path. Called from the form input handler AND from the
// browser modal after a path is picked.
function syncModelDirMirror(clearLockOnChange) {
  const src = document.getElementById("field-models");
  if (!src) return;
  const newValue = (src.value || "").trim();

  for (const f of META_FIELDS) {
    if (f.mirror !== "models") continue;
    const input = document.getElementById(`meta-${f.key}`);
    if (!input) continue;
    const prev = input.value;
    if (prev === newValue) continue;
    input.value = newValue;

    if (clearLockOnChange) {
      const field = document.querySelector(`.meta-field[data-key="${f.key}"]`);
      const lockBtn = document.querySelector(`.meta-lock[data-key="${f.key}"]`);
      if (field && field.classList.contains("locked")) {
        field.classList.remove("locked");
        if (lockBtn) {
          lockBtn.classList.remove("locked");
          lockBtn.textContent = "\u{1F513}";
          lockBtn.title = "Lock this field";
        }
      }
    }
  }
  updateMetadataConfirm();
}


function toggleMetaLock(key) {
  const lockBtn = document.querySelector(`.meta-lock[data-key="${key}"]`);
  if (!lockBtn) return;

  const field = lockBtn.closest(".meta-field");
  const input = document.getElementById(`meta-${key}`);
  const isLocked = field.classList.contains("locked");

  if (isLocked) {
    // Only prevent unlocking while the README is actively being written.
    // During quant/measure/etc. the user can freely lock & unlock.
    if (metadataFrozen) return;
    // Unlock
    field.classList.remove("locked");
    lockBtn.classList.remove("locked");
    lockBtn.textContent = "\u{1F513}";  // unlocked
    lockBtn.title = "Lock this field";
    if (input) input.readOnly = false;
  } else {
    // Lock
    field.classList.add("locked");
    lockBtn.classList.add("locked");
    lockBtn.textContent = "\u{1F512}";  // locked
    lockBtn.title = "Unlock this field";
    if (input) input.readOnly = true;
  }

  // Sync lock state to disk so backend always sees current UI state
  saveMetadata();
  updateMetadataConfirm();
}


function syncMetaLockState() {
  // Visually mark locked fields as frozen only during the README write
  // window (between README_WRITING and README_DONE markers). Outside
  // that window — even during the rest of the run — users can freely
  // toggle locks.
  const locks = document.querySelectorAll(".meta-lock.locked");
  for (const btn of locks) {
    btn.classList.toggle("run-locked", metadataFrozen);
  }
}


async function loadMetadataDefaults(force) {
  const modelDir = getModelDir();
  if (!modelDir) return;

  const cmd = COMMANDS[activeCommand];
  const visible = getVisibleMetaFields(cmd);

  try {
    const res = await fetch(`/api/metadata?model_dir=${encodeURIComponent(modelDir)}`);
    if (!res.ok) return;
    const data = await res.json();
    for (const f of visible) {
      // Transient fields (e.g. MODEL_DIR) aren't stored on the server —
      // skip them here so we don't overwrite the mirror.
      if (f.transient) continue;
      const input = document.getElementById(`meta-${f.key}`);
      if (!input) continue;
      // Don't overwrite locked fields
      const field = input.closest(".meta-field");
      if (field && field.classList.contains("locked")) continue;
      if (data[f.key] && (!input.value || force)) {
        input.value = data[f.key];
      }
    }
    // Always start with locks unlocked on page load — the user re-locks
    // per session as needed. The backend's _locked state is overwritten
    // by the saveMetadata() call below.
    updateMetadataConfirm();
    // Sync on-disk state with current UI (clears stale _locked from previous sessions)
    saveMetadata();
  } catch (e) { /* non-critical */ }
}


async function saveMetadata() {
  const dir = getModelDir() || metadataWaitingDir;
  if (!dir) return;

  const cmd = COMMANDS[activeCommand];
  const visible = getVisibleMetaFields(cmd);

  const meta = { model_dir: dir };
  const locked = {};
  for (const f of visible) {
    // Skip transient fields (MODEL_DIR) — they live in the UI only.
    if (f.transient) continue;
    const input = document.getElementById(`meta-${f.key}`);
    const field = document.querySelector(`.meta-field[data-key="${f.key}"]`);
    meta[f.key] = input ? input.value.trim() : "";
    locked[f.key] = !!(field && field.classList.contains("locked"));
  }
  meta._locked = locked;

  try {
    const res = await fetch("/api/metadata", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(meta),
    });
    if (!res.ok) {
      let detail = "";
      try { detail = (await res.json()).error || ""; } catch (_) {}
      console.warn("saveMetadata: server rejected request", { status: res.status, detail });
    }
  } catch (e) {
    console.warn("saveMetadata: request failed", e);
  }
}


function updateMetadataConfirm() {
  const cmd = COMMANDS[activeCommand];
  const allLocked = allVisibleMetaFieldsReady(cmd);

  // Upload tab uses the two-action Create/Upload buttons — gate them on the
  // same "all visible fields locked" condition. The user must lock MODEL +
  // USER before either button becomes clickable.
  if (cmd && cmd.twoActions) {
    const createBtn = document.getElementById("create-repos-btn");
    const uploadBtn = document.getElementById("upload-btn");
    const disabled = !allLocked || jobRunning;
    if (createBtn) createBtn.disabled = disabled;
    if (uploadBtn) uploadBtn.disabled = disabled;
  }

  // Pre-fill mode: auto-save when all locked and not waiting for pipeline
  if (allLocked && !metadataWaitingDir) {
    saveMetadata();
  }
}


function renderEvalsPanel(commandKey) {
  const panel = document.getElementById("evals-panel");
  const container = document.getElementById("evals-fields");
  container.innerHTML = "";

  const cmd = COMMANDS[commandKey];
  const evals = cmd ? cmd.fields.filter(f => f.section === "evals") : [];

  if (!evals.length) {
    panel.style.display = "none";
    return;
  }

  panel.style.display = "";

  for (const field of evals) {
    // Compact: omit help text in side panel
    const compactField = Object.assign({}, field, { help: null });
    if (field.type === "boolean") {
      Object.assign(compactField, { toggleable: true });
    }
    container.appendChild(createFieldEl(compactField));
  }
}


function showModelNameWait(modelDir) {
  metadataWaitingDir = modelDir;
  metadataFrozen = false;

  // Stay on current command (measure) — don't switch to readme
  switchTab("command");

  const panel = document.getElementById("metadata-panel");
  if (panel) {
    panel.style.display = "";
    panel.classList.add("metadata-waiting");
  }

  // Allow lock toggles even though a job is running. The backend polls
  // the locked state and auto-resumes once the user clicks the lock —
  // no explicit "Resume" button needed.
  const locks = document.querySelectorAll(".meta-lock");
  for (const btn of locks) {
    btn.classList.remove("run-locked");
  }

  loadMetadataDefaults(true);
  updateMetadataConfirm();
}


function showMetadataWait(modelDir) {
  metadataWaitingDir = modelDir;
  // If we ever get back here (e.g. README retry), make sure the freeze
  // window is considered closed — the pipeline is waiting for input now.
  metadataFrozen = false;

  // If current command doesn't have a metadata panel, or only shows a
  // subset of fields (e.g. upload tab shows just MODEL + USER), switch to
  // the readme tab so the user sees all four fields the README needs.
  const activeCmd = COMMANDS[activeCommand];
  const hasFullMetadata = activeCmd && activeCmd.hasMetadata && !activeCmd.metadataFields;
  if (!hasFullMetadata) {
    selectCommand("readme");
  }

  switchTab("command");

  const panel = document.getElementById("metadata-panel");
  if (panel) {
    panel.style.display = "";
    panel.classList.add("metadata-waiting");
  }

  // Allow lock toggles even though a job is running (user needs to lock fields).
  // The backend polls the locked state each second and auto-resumes once every
  // required field is locked — no explicit "Resume" button needed.
  const locks = document.querySelectorAll(".meta-lock");
  for (const btn of locks) {
    btn.classList.remove("run-locked");
  }

  // Populate with defaults the subprocess wrote
  loadMetadataDefaults(true);
  updateMetadataConfirm();
}
