"use strict";

const MODES = {
  after_2d: {
    key: "after_2d",
    label: "2D RPG LoRA 0.60",
    dir: "assets/after_2d",
    skyTop: "#13232c",
    skyGlow: "#2c6460",
  },
  after: {
    key: "after",
    label: "Puppet LoRA 0.85",
    dir: "assets/after",
    skyTop: "#1f1512",
    skyGlow: "#7a4429",
  },
  before: {
    key: "before",
    label: "Before: Base SD 1.5",
    dir: "assets/before",
    skyTop: "#1c1f26",
    skyGlow: "#4e5666",
  },
};

const HEROES = [
  {
    id: "01_arjuna_archer",
    name: "Pangeran Arjuna",
    role: "RPG Hero / Archer",
    hp: 125,
    mp: 90,
    atk: 30,
    def: 14,
    basicName: "Panah Kilat",
    ultimateName: "Panah Pasopati",
    ultimateDesc: "Tembakan panah emas berdaya tinggi + Timing Critical",
    faceRightByMode: { after_2d: true, after: true, before: true },
  },
  {
    id: "02_cepot_rogue",
    name: "Cepot",
    role: "Punakawan / Rogue",
    hp: 112,
    mp: 85,
    atk: 33,
    def: 11,
    basicName: "Sabetan Iket",
    ultimateName: "Tipu Daya Punakawan",
    ultimateDesc: "Serangan kejutan cepat dengan bonus Critical tinggi",
    faceRightByMode: { after_2d: true, after: true, before: true },
  },
  {
    id: "04_sinta_mage",
    name: "Putri Sinta",
    role: "Mystic Mage",
    hp: 115,
    mp: 130,
    atk: 29,
    def: 13,
    basicName: "Sinar Siger",
    ultimateName: "Cahaya Priangan",
    ultimateDesc: "Ledakan energi mistis + Timing Critical (30 MP)",
    faceRightByMode: { after_2d: true, after: true, before: true },
  },
  {
    id: "05_hanoman_guardian",
    name: "Hanoman",
    role: "Beast Guardian",
    hp: 150,
    mp: 80,
    atk: 28,
    def: 18,
    basicName: "Hantaman Bayu",
    ultimateName: "Benteng Bayu",
    ultimateDesc: "Pukulan keras yang sekaligus memberi perisai 1 giliran",
    faceRightByMode: { after_2d: true, after: true, before: true },
  },
  {
    id: "06_cyber_knight",
    name: "Cyber Sunda",
    role: "OOD Cyber Knight",
    hp: 136,
    mp: 100,
    atk: 31,
    def: 16,
    basicName: "Tebasan Siber",
    ultimateName: "Sabetan Siber",
    ultimateDesc: "Tebasan energi cyan + Timing Critical berdaya besar",
    faceRightByMode: { after_2d: true, after: true, before: true },
  },
];

const BOSS_RAHWANA = {
  id: "03_rahwana_boss",
  name: "Prabu Rahwana",
  role: "Final Boss / Alengka",
  hp: 245,
  atk: 34,
  def: 15,
  skillName: "Murka Dasamuka",
};

const ALL_ASSET_IDS = [
  "01_arjuna_archer",
  "02_cepot_rogue",
  "03_rahwana_boss",
  "04_sinta_mage",
  "05_hanoman_guardian",
  "06_cyber_knight",
];

// Synthesizer pentatonis Sunda (skala Degung: D4, E4, G4, A4, C5, D5, E5, G5) berbasis Web Audio API.
class PentatonicAudio {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.scale = [293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99];
  }

  ensureContext() {
    if (this.muted) return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx) {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  setMuted(flag) {
    this.muted = Boolean(flag);
  }

  playTone(freq, startOffset, duration, gainPeak = 0.14, type = "triangle") {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const overtone = ctx.createOscillator();
    const gain = ctx.createGain();
    const overGain = ctx.createGain();

    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    overtone.type = "sine";
    overtone.frequency.setValueAtTime(freq * 2.0, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.014);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    overGain.gain.setValueAtTime(0.0001, now);
    overGain.gain.exponentialRampToValueAtTime(gainPeak * 0.25, now + 0.01);
    overGain.gain.exponentialRampToValueAtTime(0.0001, now + duration * 0.65);

    osc.connect(gain);
    overtone.connect(overGain);
    overGain.connect(gain);
    gain.connect(ctx.destination);

    osc.start(now);
    overtone.start(now);
    osc.stop(now + duration + 0.03);
    overtone.stop(now + duration + 0.03);
  }

  playKendang(startOffset = 0, freq = 115, gainPeak = 0.2) {
    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime + startOffset;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now);
    osc.frequency.exponentialRampToValueAtTime(48, now + 0.16);
    gain.gain.setValueAtTime(gainPeak, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.2);
  }

  playSelect() {
    this.playTone(this.scale[3], 0, 0.16, 0.1);
    this.playTone(this.scale[5], 0.06, 0.2, 0.1);
  }

  playModeSwitch() {
    this.playTone(this.scale[2], 0, 0.15, 0.09);
    this.playTone(this.scale[4], 0.05, 0.18, 0.09);
    this.playTone(this.scale[6], 0.1, 0.22, 0.08);
  }

  playHit() {
    this.playKendang(0, 130, 0.2);
    this.playTone(this.scale[2], 0.02, 0.22, 0.12);
  }

  playCritical() {
    this.playKendang(0, 155, 0.25);
    this.playTone(this.scale[3], 0.0, 0.24, 0.15);
    this.playTone(this.scale[5], 0.07, 0.28, 0.15);
    this.playTone(this.scale[7], 0.14, 0.45, 0.16);
    this.playTone(146.83, 0.04, 0.65, 0.14, "sine");
  }

  playParryPerfect() {
    this.playTone(this.scale[5], 0, 0.18, 0.15);
    this.playTone(this.scale[7], 0.05, 0.34, 0.16);
    this.playKendang(0.03, 180, 0.16);
  }

  playBlock() {
    this.playKendang(0, 95, 0.18);
    this.playTone(this.scale[1], 0.02, 0.18, 0.1);
  }

  playHeal() {
    this.playTone(this.scale[2], 0, 0.25, 0.1);
    this.playTone(this.scale[4], 0.09, 0.28, 0.11);
    this.playTone(this.scale[5], 0.18, 0.38, 0.12);
  }

  playEnemyStrike() {
    this.playKendang(0, 86, 0.26);
    this.playTone(220, 0.02, 0.28, 0.13, "sawtooth");
  }

  playVictory() {
    const notes = [0, 2, 3, 5, 6, 7];
    notes.forEach((n, idx) => {
      this.playTone(this.scale[n], idx * 0.09, 0.42, 0.13);
    });
    this.playTone(146.83, 0.12, 1.1, 0.16, "sine");
  }

  playDefeat() {
    this.playTone(this.scale[3], 0, 0.32, 0.12);
    this.playTone(this.scale[2], 0.16, 0.36, 0.12);
    this.playTone(this.scale[0], 0.34, 0.72, 0.14);
    this.playTone(146.83, 0.36, 0.9, 0.14, "sine");
  }
}

const audio = new PentatonicAudio();

const state = {
  mode: "after_2d",
  screen: "select",
  selectedHeroId: HEROES[0].id,
  customHero: null,
  assets: {
    after_2d: { sprites: {}, portraits: {} },
    after: { sprites: {}, portraits: {} },
    before: { sprites: {}, portraits: {} },
  },
  assetsReady: false,
  battle: null,
  timing: {
    active: false,
    kind: "attack",
    pos: 0.1,
    dir: 1,
    speed: 1.35,
    perfectHalf: 0.095,
    goodHalf: 0.23,
    resolve: null,
  },
  anim: {
    time: 0,
    heroOffsetX: 0,
    enemyOffsetX: 0,
    heroFlash: 0,
    enemyFlash: 0,
    shake: 0,
    particles: [],
    floats: [],
  },
};

const el = {
  statusBanner: document.getElementById("asset-status"),
  selectScreen: document.getElementById("select-screen"),
  battleScreen: document.getElementById("battle-screen"),
  heroGrid: document.getElementById("hero-grid"),
  btnStartDuel: document.getElementById("btn-start-duel"),
  btnMute: document.getElementById("btn-mute"),
  btnBackSelect: document.getElementById("btn-back-select"),
  customNameInput: document.getElementById("custom-name-input"),
  customFileInput: document.getElementById("custom-sprite-input"),
  btnUseCustom: document.getElementById("btn-use-custom"),
  uploadFeedback: document.getElementById("upload-feedback"),
  customPreviewBox: document.getElementById("custom-preview-box"),
  hudHeroPortrait: document.getElementById("hud-hero-portrait"),
  hudHeroName: document.getElementById("hud-hero-name"),
  hudHeroRole: document.getElementById("hud-hero-role"),
  hudHeroHpText: document.getElementById("hud-hero-hp-text"),
  hudHeroHpFill: document.getElementById("hud-hero-hp-fill"),
  hudHeroMpText: document.getElementById("hud-hero-mp-text"),
  hudHeroMpFill: document.getElementById("hud-hero-mp-fill"),
  hudHeroBuffs: document.getElementById("hud-hero-buffs"),
  hudRoundLabel: document.getElementById("hud-round-label"),
  hudStageName: document.getElementById("hud-stage-name"),
  hudModeTag: document.getElementById("hud-mode-tag"),
  hudEnemyPortrait: document.getElementById("hud-enemy-portrait"),
  hudEnemyName: document.getElementById("hud-enemy-name"),
  hudEnemyRole: document.getElementById("hud-enemy-role"),
  hudEnemyHpText: document.getElementById("hud-enemy-hp-text"),
  hudEnemyHpFill: document.getElementById("hud-enemy-hp-fill"),
  hudEnemyIntent: document.getElementById("hud-enemy-intent"),
  canvas: document.getElementById("battle-canvas"),
  timingOverlay: document.getElementById("timing-overlay"),
  timingTitle: document.getElementById("timing-title"),
  timingHint: document.getElementById("timing-hint"),
  timingGoodZone: document.getElementById("timing-good-zone"),
  timingPerfectZone: document.getElementById("timing-perfect-zone"),
  timingCursor: document.getElementById("timing-cursor"),
  btnTimingLock: document.getElementById("btn-timing-lock"),
  resultOverlay: document.getElementById("result-overlay"),
  resultKicker: document.getElementById("result-kicker"),
  resultTitle: document.getElementById("result-title"),
  resultDesc: document.getElementById("result-desc"),
  resultStats: document.getElementById("result-stats"),
  btnResultPrimary: document.getElementById("btn-result-primary"),
  btnResultSecondary: document.getElementById("btn-result-secondary"),
  combatLogList: document.getElementById("combat-log-list"),
  skillButtons: [0, 1, 2, 3].map((i) => document.getElementById(`skill-btn-${i}`)),
  skillName0: document.getElementById("skill-name-0"),
  skillName1: document.getElementById("skill-name-1"),
  skillDesc1: document.getElementById("skill-desc-1"),
};

const ctx = el.canvas.getContext("2d");

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Gagal memuat ${src}`));
    img.src = src;
  });
}

async function preloadAllModes() {
  const tasks = [];
  for (const modeKey of Object.keys(MODES)) {
    const baseDir = MODES[modeKey].dir;
    for (const id of ALL_ASSET_IDS) {
      const sprUrl = `${baseDir}/sprites/${id}.png`;
      const prtUrl = `${baseDir}/portraits/${id}_portrait_128.png`;
      tasks.push(
        loadImage(sprUrl).then((img) => {
          state.assets[modeKey].sprites[id] = img;
        })
      );
      tasks.push(
        loadImage(prtUrl).then((img) => {
          state.assets[modeKey].portraits[id] = img;
        })
      );
    }
  }

  try {
    await Promise.all(tasks);
    state.assetsReady = true;
    el.statusBanner.textContent =
      "Seluruh 36 aset sprite 512px & potret HUD 128px (3 mode visual) siap dimainkan.";
    el.statusBanner.classList.add("is-ready");
    el.btnStartDuel.disabled = false;
    renderHeroCards();
  } catch (err) {
    el.statusBanner.textContent =
      `Sebagian aset gagal dimuat (${err.message}). Jalankan server melalui python scripts/play_game.py pada port 8090.`;
    el.statusBanner.classList.add("is-error");
  }
}

function getSpriteForFighter(fighter) {
  if (fighter.isCustom && fighter.customSpriteImg) {
    return fighter.customSpriteImg;
  }
  return state.assets[state.mode].sprites[fighter.id] || null;
}

function getPortraitSrcForFighter(fighter) {
  if (fighter.isCustom && fighter.customPortraitUrl) {
    return fighter.customPortraitUrl;
  }
  const img = state.assets[state.mode].portraits[fighter.id];
  return img ? img.src : "";
}

function renderHeroCards() {
  el.heroGrid.innerHTML = "";
  const modeDir = MODES[state.mode].dir;

  for (const hero of HEROES) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `hero-card${state.selectedHeroId === hero.id ? " is-selected" : ""}`;
    card.dataset.heroId = hero.id;
    card.setAttribute("aria-pressed", String(state.selectedHeroId === hero.id));

    card.innerHTML = `
      <div class="hero-card-stage">
        <img class="hero-sprite" src="${modeDir}/sprites/${hero.id}.png" alt="${hero.name}">
        <img class="hero-mini-hud" src="${modeDir}/portraits/${hero.id}_portrait_128.png" alt="HUD ${hero.name}">
      </div>
      <h3 class="hero-card-name">${hero.name}</h3>
      <div class="hero-card-role">${hero.role}</div>
      <div class="hero-stat-list">
        <span>HP ${hero.hp}</span>
        <span>MP ${hero.mp}</span>
        <span>ATK ${hero.atk}</span>
        <span>DEF ${hero.def}</span>
      </div>
      <div class="hero-skill-tag">Pusaka: <strong>${hero.ultimateName}</strong></div>
    `;

    card.addEventListener("click", () => {
      state.selectedHeroId = hero.id;
      audio.playSelect();
      renderHeroCards();
      syncCustomButtonState();
    });

    el.heroGrid.appendChild(card);
  }
}

function syncCustomButtonState() {
  if (!state.customHero) return;
  const active = state.selectedHeroId === "custom_hero";
  el.btnUseCustom.textContent = active ? "Karakter Kustom Terpilih" : "Gunakan Karakter Kustom";
  el.btnUseCustom.style.borderColor = active ? "#e3ba58" : "";
}

// Potong otomatis ikon HUD 128x128 dari bagian atas-tengah PNG kustom yang diunggah pengguna.
function buildPortraitDataUrlFromImage(img) {
  const probe = document.createElement("canvas");
  probe.width = img.width;
  probe.height = img.height;
  const pctx = probe.getContext("2d");
  pctx.drawImage(img, 0, 0);
  const data = pctx.getImageData(0, 0, probe.width, probe.height).data;

  let minX = probe.width;
  let minY = probe.height;
  let maxX = 0;
  let maxY = 0;
  let found = false;

  for (let y = 0; y < probe.height; y += 2) {
    for (let x = 0; x < probe.width; x += 2) {
      if (data[(y * probe.width + x) * 4 + 3] >= 20) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        found = true;
      }
    }
  }

  const out = document.createElement("canvas");
  out.width = 128;
  out.height = 128;
  const octx = out.getContext("2d");

  if (!found) {
    octx.drawImage(img, 0, 0, 128, 128);
    return out.toDataURL("image/png");
  }

  const fgH = Math.max(32, maxY - minY);
  const side = Math.max(64, Math.min(probe.width, Math.round(fgH * 0.48)));
  const cx = (minX + maxX) * 0.5;
  const sx = Math.max(0, Math.min(probe.width - side, Math.round(cx - side * 0.5)));
  const sy = Math.max(0, Math.round(minY - side * 0.06));
  const sw = Math.min(side, probe.width - sx);
  const sh = Math.min(side, probe.height - sy);

  octx.drawImage(img, sx, sy, sw, sh, 0, 0, 128, 128);
  return out.toDataURL("image/png");
}

function handleCustomSpriteUpload(file) {
  el.uploadFeedback.classList.remove("is-error");
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".png") && file.type !== "image/png") {
    el.uploadFeedback.textContent = "Format file harus PNG (.png) dari Streamlit Game Asset Studio.";
    el.uploadFeedback.classList.add("is-error");
    return;
  }

  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const dataUrl = String(reader.result);
      const spriteImg = await loadImage(dataUrl);
      const portraitUrl = buildPortraitDataUrlFromImage(spriteImg);
      const rawBase = file.name.replace(/\.png$/i, "").replace(/[_-]+/g, " ").trim();
      const chosenName = el.customNameInput.value.trim() || rawBase || "Ksatria Kustom";

      state.customHero = {
        id: "custom_hero",
        isCustom: true,
        name: chosenName.slice(0, 28),
        role: "Custom LoRA Hero",
        hp: 132,
        mp: 100,
        atk: 31,
        def: 15,
        basicName: "Sabetan Pusaka",
        ultimateName: "Jurus Kustom Sunda",
        ultimateDesc: "Serangan khusus karakter unggahan Streamlit + Timing Critical",
        customSpriteImg: spriteImg,
        customSpriteUrl: dataUrl,
        customPortraitUrl: portraitUrl,
      };
      state.selectedHeroId = "custom_hero";

      el.customPreviewBox.classList.remove("is-empty");
      el.customPreviewBox.innerHTML = `
        <img class="custom-sprite-prev" src="${dataUrl}" alt="Sprite kustom">
        <img class="custom-hud-prev" src="${portraitUrl}" alt="Potret HUD kustom 128px">
      `;
      el.btnUseCustom.classList.remove("is-hidden");
      el.uploadFeedback.textContent =
        `Sprite "${state.customHero.name}" (${spriteImg.width}x${spriteImg.height}) berhasil dimuat dan terpilih.`;
      renderHeroCards();
      syncCustomButtonState();
      audio.playSelect();
    } catch (err) {
      el.uploadFeedback.textContent = `Gagal membaca gambar PNG: ${err.message}`;
      el.uploadFeedback.classList.add("is-error");
    }
  };
  reader.readAsDataURL(file);
}

function getSelectedHeroSpec() {
  if (state.selectedHeroId === "custom_hero" && state.customHero) {
    const customName = el.customNameInput.value.trim();
    if (customName) state.customHero.name = customName.slice(0, 28);
    return state.customHero;
  }
  return HEROES.find((h) => h.id === state.selectedHeroId) || HEROES[0];
}

function pickRoundOneOpponent(heroId) {
  const rivalOrder = ["06_cyber_knight", "05_hanoman_guardian", "01_arjuna_archer"];
  const pickedId = rivalOrder.find((id) => id !== heroId) || "05_hanoman_guardian";
  const base = HEROES.find((h) => h.id === pickedId) || HEROES[3];
  return {
    id: base.id,
    name: `Patih ${base.name}`,
    role: "Penjaga Gerbang Alengka",
    hp: 155,
    atk: 24,
    def: 11,
    skillName: base.ultimateName,
  };
}

function startDuel() {
  if (!state.assetsReady) return;
  const heroSpec = getSelectedHeroSpec();
  const round1Enemy = pickRoundOneOpponent(heroSpec.id);

  state.battle = {
    round: 1,
    turn: "player",
    busy: false,
    hero: {
      ...heroSpec,
      maxHp: heroSpec.hp,
      hp: heroSpec.hp,
      maxMp: heroSpec.mp,
      mp: heroSpec.mp,
      defBuffTurns: 0,
      parryBoost: false,
    },
    enemy: {
      ...round1Enemy,
      maxHp: round1Enemy.hp,
      hp: round1Enemy.hp,
      turnCount: 0,
    },
    stats: {
      totalDamage: 0,
      crits: 0,
      parries: 0,
    },
    logs: [],
  };

  state.screen = "battle";
  el.selectScreen.classList.add("is-hidden");
  el.battleScreen.classList.remove("is-hidden");
  el.btnBackSelect.classList.remove("is-hidden");
  el.resultOverlay.classList.add("is-hidden");

  syncSkillLabels();
  addCombatLog(`Ronde 1 dimulai: ${state.battle.hero.name} menghadapi ${state.battle.enemy.name}.`);
  updateBattleHud();
  setSkillsEnabled(true);
  audio.playSelect();
}

function advanceToBossRound() {
  const b = state.battle;
  if (!b) return;
  b.round = 2;
  b.turn = "player";
  b.busy = false;

  // Pemulihan sebagian HP & MP sebelum menghadapi Final Boss Prabu Rahwana.
  const healAmt = Math.round(b.hero.maxHp * 0.45);
  b.hero.hp = Math.min(b.hero.maxHp, b.hero.hp + healAmt);
  b.hero.mp = Math.min(b.hero.maxMp, b.hero.mp + 35);
  b.hero.defBuffTurns = 0;
  b.hero.parryBoost = false;

  b.enemy = {
    ...BOSS_RAHWANA,
    maxHp: BOSS_RAHWANA.hp,
    hp: BOSS_RAHWANA.hp,
    turnCount: 0,
  };

  el.resultOverlay.classList.add("is-hidden");
  addCombatLog(
    `Ronde 2 Final Boss: Prabu Rahwana memasuki panggung Alengka! ${b.hero.name} pulih +${healAmt} HP dan +35 MP.`
  );
  updateBattleHud();
  setSkillsEnabled(true);
  audio.playEnemyStrike();
}

function syncSkillLabels() {
  const hero = state.battle.hero;
  el.skillName0.textContent = hero.basicName;
  el.skillName1.textContent = hero.ultimateName;
  el.skillDesc1.textContent = hero.ultimateDesc;
}

function addCombatLog(text) {
  if (!state.battle) return;
  state.battle.logs.unshift(text);
  if (state.battle.logs.length > 10) state.battle.logs.pop();
  el.combatLogList.innerHTML = state.battle.logs.map((line) => `<li>${line}</li>`).join("");
}

function updateBattleHud() {
  const b = state.battle;
  if (!b) return;

  el.hudHeroPortrait.src = getPortraitSrcForFighter(b.hero);
  el.hudHeroName.textContent = b.hero.name;
  el.hudHeroRole.textContent = b.hero.role;
  el.hudHeroHpText.textContent = `${Math.max(0, b.hero.hp)} / ${b.hero.maxHp}`;
  el.hudHeroHpFill.style.width = `${Math.max(0, (b.hero.hp / b.hero.maxHp) * 100)}%`;
  el.hudHeroMpText.textContent = `${Math.max(0, b.hero.mp)} / ${b.hero.maxMp}`;
  el.hudHeroMpFill.style.width = `${Math.max(0, (b.hero.mp / b.hero.maxMp) * 100)}%`;

  const buffs = [];
  if (b.hero.defBuffTurns > 0) buffs.push(`Perisai (${b.hero.defBuffTurns} giliran)`);
  if (b.hero.parryBoost) buffs.push("Siaga Tangkis Aktif");
  el.hudHeroBuffs.textContent = buffs.join(" | ");

  el.hudRoundLabel.textContent = `RONDE ${b.round} / 2`;
  el.hudStageName.textContent = b.round === 1 ? "Gerbang Alengka" : "Keraton Final Boss";
  el.hudModeTag.textContent = MODES[state.mode].label;

  el.hudEnemyPortrait.src = getPortraitSrcForFighter(b.enemy);
  el.hudEnemyName.textContent = b.enemy.name;
  el.hudEnemyRole.textContent = b.enemy.role;
  el.hudEnemyHpText.textContent = `${Math.max(0, b.enemy.hp)} / ${b.enemy.maxHp}`;
  el.hudEnemyHpFill.style.width = `${Math.max(0, (b.enemy.hp / b.enemy.maxHp) * 100)}%`;

  const nextHeavy = (b.enemy.turnCount + 1) % 3 === 0;
  el.hudEnemyIntent.textContent = nextHeavy
    ? `Ancaman berikut: ${b.enemy.skillName} (Serangan Berat!)`
    : "Ancaman berikut: Serangan Cakar & Pusaka";
}

function setSkillsEnabled(enabled) {
  const b = state.battle;
  el.skillButtons.forEach((btn, idx) => {
    if (!enabled || !b || b.busy) {
      btn.disabled = true;
      return;
    }
    if (idx === 1 && b.hero.mp < 30) {
      btn.disabled = true;
    } else if (idx === 2 && b.hero.mp < 20) {
      btn.disabled = true;
    } else {
      btn.disabled = false;
    }
  });
}

function spawnParticles(x, y, color, count = 16) {
  for (let i = 0; i < count; i++) {
    const angle = (Math.PI * 2 * i) / count + Math.random() * 0.4;
    const speed = 1.8 + Math.random() * 4.5;
    state.anim.particles.push({
      x,
      y,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed - 1.5,
      size: 3 + Math.random() * 4,
      color,
      life: 1.0,
    });
  }
}

function spawnFloatText(x, y, text, color) {
  state.anim.floats.push({
    x,
    y,
    text,
    color,
    life: 1.0,
  });
}

function openTimingBar({ kind, speed, perfectHalf, goodHalf, title, hint, buttonLabel }) {
  return new Promise((resolve) => {
    const t = state.timing;
    t.active = true;
    t.kind = kind;
    t.pos = 0.06;
    t.dir = 1;
    t.speed = speed;
    t.perfectHalf = perfectHalf;
    t.goodHalf = goodHalf;
    t.resolve = resolve;

    el.timingOverlay.classList.remove("is-hidden");
    el.timingOverlay.classList.toggle("is-parry", kind === "parry");
    el.timingTitle.textContent = title;
    el.timingHint.textContent = hint;
    el.btnTimingLock.textContent = buttonLabel;

    el.timingGoodZone.style.left = `${(0.5 - goodHalf) * 100}%`;
    el.timingGoodZone.style.width = `${goodHalf * 200}%`;
    el.timingPerfectZone.style.left = `${(0.5 - perfectHalf) * 100}%`;
    el.timingPerfectZone.style.width = `${perfectHalf * 200}%`;
    el.timingCursor.style.left = `${t.pos * 100}%`;

    // Batas otomatis 3.4 detik agar pemain tidak macet bila tidak menekan tombol.
    t.timeoutId = window.setTimeout(() => {
      if (state.timing.active) {
        lockTimingBar(true);
      }
    }, 3400);
  });
}

function lockTimingBar(timedOut = false) {
  const t = state.timing;
  if (!t.active) return;
  t.active = false;
  window.clearTimeout(t.timeoutId);
  el.timingOverlay.classList.add("is-hidden");

  const dist = timedOut ? 1.0 : Math.abs(t.pos - 0.5);
  let grade = "miss";
  if (dist <= t.perfectHalf) {
    grade = "perfect";
  } else if (dist <= t.goodHalf) {
    grade = "good";
  }

  const cb = t.resolve;
  t.resolve = null;
  if (cb) cb(grade);
}

function sleep(ms) {
  return new Promise((r) => window.setTimeout(r, ms));
}

async function handlePlayerSkill(skillIndex) {
  const b = state.battle;
  if (!b || b.busy || b.turn !== "player") return;
  b.busy = true;
  setSkillsEnabled(false);

  const hero = b.hero;
  const enemy = b.enemy;

  if (skillIndex === 0 || skillIndex === 1) {
    const isUltimate = skillIndex === 1;
    if (isUltimate) {
      if (hero.mp < 30) {
        b.busy = false;
        setSkillsEnabled(true);
        return;
      }
      hero.mp -= 30;
    } else {
      hero.mp = Math.min(hero.maxMp, hero.mp + 10);
    }
    updateBattleHud();

    const grade = await openTimingBar({
      kind: "attack",
      speed: isUltimate ? 1.65 : 1.35,
      perfectHalf: isUltimate ? 0.085 : 0.1,
      goodHalf: 0.24,
      title: isUltimate ? `CRITICAL TIMING: ${hero.ultimateName.toUpperCase()}` : "CRITICAL HIT TIMING",
      hint: "Tekan Spasi atau klik tepat di zona emas tengah",
      buttonLabel: "Hantam Sekarang (Spasi)",
    });

    const mult = grade === "perfect" ? (isUltimate ? 1.85 : 1.7) : grade === "good" ? 1.15 : 0.78;
    const rawPower = (isUltimate ? hero.atk * 1.58 : hero.atk) * mult;
    const dmg = Math.max(10, Math.round(rawPower - enemy.def * 0.42 + (Math.random() * 5 - 2)));

    // Animasi maju menghantam musuh.
    state.anim.heroOffsetX = 110;
    await sleep(140);
    enemy.hp = Math.max(0, enemy.hp - dmg);
    b.stats.totalDamage += dmg;
    state.anim.enemyFlash = 1.0;

    if (grade === "perfect") {
      b.stats.crits += 1;
      state.anim.shake = 14;
      audio.playCritical();
      spawnParticles(820, 290, "#e3ba58", 24);
      spawnFloatText(820, 210, `CRITICAL -${dmg}!`, "#e3ba58");
      addCombatLog(
        `CRITICAL HIT! ${hero.name} melancarkan ${isUltimate ? hero.ultimateName : hero.basicName} sebesar ${dmg} damage.`
      );
    } else {
      state.anim.shake = 6;
      audio.playHit();
      spawnParticles(820, 300, "#f5ede0", 12);
      spawnFloatText(820, 225, `-${dmg}`, "#f5ede0");
      addCombatLog(
        `${hero.name} menyerang dengan ${isUltimate ? hero.ultimateName : hero.basicName} (${dmg} damage${grade === "miss" ? ", meleset tipis" : ""}).`
      );
    }

    if (isUltimate && hero.id === "05_hanoman_guardian") {
      hero.defBuffTurns = Math.max(hero.defBuffTurns, 2);
      addCombatLog("Benteng Bayu memberi Hanoman perisai pertahanan tambahan.");
    }

    updateBattleHud();
    await sleep(220);
    state.anim.heroOffsetX = 0;
  } else if (skillIndex === 2) {
    if (hero.mp < 20) {
      b.busy = false;
      setSkillsEnabled(true);
      return;
    }
    hero.mp -= 20;
    const heal = Math.round(hero.maxHp * 0.34);
    hero.hp = Math.min(hero.maxHp, hero.hp + heal);
    hero.defBuffTurns = 2;
    audio.playHeal();
    spawnParticles(290, 300, "#2d9b66", 18);
    spawnFloatText(290, 220, `+${heal} HP`, "#5ce09e");
    addCombatLog(`${hero.name} bermeditasi Tapa & Pulih: +${heal} HP dan pertahanan meningkat.`);
    updateBattleHud();
    await sleep(360);
  } else if (skillIndex === 3) {
    hero.mp = Math.min(hero.maxMp, hero.mp + 25);
    hero.parryBoost = true;
    hero.defBuffTurns = Math.max(hero.defBuffTurns, 1);
    audio.playSelect();
    spawnParticles(290, 310, "#5cb5ac", 14);
    spawnFloatText(290, 220, "SIAGA +25 MP", "#6bd1c7");
    addCombatLog(
      `${hero.name} memasang Siaga Tangkis (+25 MP). Zona Perfect Parry melebar dan serangan balik diperkuat!`
    );
    updateBattleHud();
    await sleep(340);
  }

  if (enemy.hp <= 0) {
    handleEnemyDefeated();
    return;
  }

  b.turn = "enemy";
  await sleep(380);
  await runEnemyTurn();
}

async function runEnemyTurn() {
  const b = state.battle;
  if (!b || state.screen !== "battle") return;
  const hero = b.hero;
  const enemy = b.enemy;

  enemy.turnCount += 1;
  const isHeavy = enemy.turnCount % 3 === 0;
  const attackName = isHeavy ? enemy.skillName : "Serangan Alengka";

  addCombatLog(`${enemy.name} menyiapkan ${attackName}! Bersiap menangkis!`);
  updateBattleHud();

  const parryHalf = hero.parryBoost ? 0.145 : 0.095;
  const goodHalf = hero.parryBoost ? 0.3 : 0.22;

  const grade = await openTimingBar({
    kind: "parry",
    speed: b.round === 2 ? (isHeavy ? 1.78 : 1.55) : 1.38,
    perfectHalf: parryHalf,
    goodHalf: goodHalf,
    title: `PERFECT PARRY: ${attackName.toUpperCase()}`,
    hint: hero.parryBoost
      ? "Zona Parry melebar! Tekan Spasi di zona emas untuk serangan balik"
      : "Tekan Spasi tepat di zona emas untuk menangkis dan membalas",
    buttonLabel: "Tangkis Sekarang (Spasi)",
  });

  state.anim.enemyOffsetX = -110;
  await sleep(140);

  const baseEnemyDmg = (isHeavy ? enemy.atk * 1.42 : enemy.atk) - hero.def * (hero.defBuffTurns > 0 ? 0.85 : 0.45);
  const fullDmg = Math.max(10, Math.round(baseEnemyDmg + (Math.random() * 4 - 2)));

  if (grade === "perfect") {
    b.stats.parries += 1;
    const chip = 0;
    const counterDmg = Math.round(hero.atk * (hero.parryBoost ? 0.95 : 0.65));
    hero.mp = Math.min(hero.maxMp, hero.mp + 15);
    enemy.hp = Math.max(0, enemy.hp - counterDmg);
    b.stats.totalDamage += counterDmg;

    state.anim.shake = 12;
    state.anim.enemyFlash = 1.0;
    audio.playParryPerfect();
    spawnParticles(320, 290, "#6bd1c7", 20);
    spawnParticles(820, 300, "#e3ba58", 16);
    spawnFloatText(300, 210, "PERFECT PARRY!", "#6bd1c7");
    spawnFloatText(820, 220, `BALAS -${counterDmg}`, "#e3ba58");
    addCombatLog(
      `PERFECT PARRY! ${hero.name} menahan ${attackName} (${chip} damage), memulihkan +15 MP, dan membalas ${counterDmg} damage!`
    );
  } else if (grade === "good") {
    const reduced = Math.max(4, Math.round(fullDmg * 0.55));
    hero.hp = Math.max(0, hero.hp - reduced);
    state.anim.heroFlash = 0.7;
    state.anim.shake = 6;
    audio.playBlock();
    spawnParticles(300, 300, "#d4a843", 10);
    spawnFloatText(300, 225, `TANGKIS -${reduced}`, "#e3ba58");
    addCombatLog(`${hero.name} menangkis sebagian ${attackName} dan hanya menerima ${reduced} damage.`);
  } else {
    hero.hp = Math.max(0, hero.hp - fullDmg);
    state.anim.heroFlash = 1.0;
    state.anim.shake = 11;
    audio.playEnemyStrike();
    spawnParticles(300, 300, "#c73c35", 16);
    spawnFloatText(300, 220, `-${fullDmg}`, "#f6b0a9");
    addCombatLog(`${enemy.name} menghantam ${hero.name} dengan ${attackName} sebesar ${fullDmg} damage!`);
  }

  hero.parryBoost = false;
  if (hero.defBuffTurns > 0) hero.defBuffTurns -= 1;

  updateBattleHud();
  await sleep(230);
  state.anim.enemyOffsetX = 0;

  if (enemy.hp <= 0) {
    handleEnemyDefeated();
    return;
  }
  if (hero.hp <= 0) {
    showResultModal({
      kicker: "DUEL TERHENTI",
      title: `${hero.name} Tumbang di Alengka`,
      desc: `${enemy.name} masih bertahan. Gunakan Siaga Tangkis dan zona emas Perfect Parry untuk membalikkan duel.`,
      primaryLabel: "Coba Ulang Duel",
      onPrimary: () => startDuel(),
    });
    audio.playDefeat();
    return;
  }

  b.turn = "player";
  b.busy = false;
  setSkillsEnabled(true);
}

function handleEnemyDefeated() {
  const b = state.battle;
  b.busy = true;
  setSkillsEnabled(false);
  audio.playVictory();

  if (b.round === 1) {
    showResultModal({
      kicker: "RONDE 1 DITAKLUKKAN",
      title: "Gerbang Alengka Terbuka",
      desc: `${b.hero.name} mengalahkan ${b.enemy.name}. Siapkan dirimu menghadapi Final Boss Prabu Rahwana di Ronde 2!`,
      primaryLabel: "Lanjut Ronde 2: Prabu Rahwana",
      onPrimary: () => advanceToBossRound(),
    });
  } else {
    showResultModal({
      kicker: "KEMENANGAN PARAHYANGAN",
      title: "Prabu Rahwana Tumbang!",
      desc: `${b.hero.name} menuntaskan Duel Alengka 2 ronde menggunakan aset LoRA Wayang Golek (${MODES[state.mode].label}).`,
      primaryLabel: "Main Lagi 2 Ronde",
      onPrimary: () => startDuel(),
    });
  }
}

function showResultModal({ kicker, title, desc, primaryLabel, onPrimary }) {
  const b = state.battle;
  el.resultKicker.textContent = kicker;
  el.resultTitle.textContent = title;
  el.resultDesc.textContent = desc;
  el.resultStats.innerHTML = `
    <div class="stat-pill"><strong>${b.stats.totalDamage}</strong><span>Total Damage</span></div>
    <div class="stat-pill"><strong>${b.stats.crits}</strong><span>Critical Hit</span></div>
    <div class="stat-pill"><strong>${b.stats.parries}</strong><span>Perfect Parry</span></div>
  `;
  el.btnResultPrimary.textContent = primaryLabel;
  el.btnResultPrimary.onclick = onPrimary;
  el.resultOverlay.classList.remove("is-hidden");
}

function returnToCharacterSelect() {
  if (state.timing.active) {
    lockTimingBar(true);
  }
  state.screen = "select";
  state.battle = null;
  el.battleScreen.classList.add("is-hidden");
  el.selectScreen.classList.remove("is-hidden");
  el.btnBackSelect.classList.add("is-hidden");
  el.resultOverlay.classList.add("is-hidden");
  renderHeroCards();
}

function switchVisualMode(newMode) {
  if (!MODES[newMode] || state.mode === newMode) return;
  state.mode = newMode;
  audio.playModeSwitch();

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    const active = btn.dataset.mode === newMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  if (state.screen === "select") {
    renderHeroCards();
  } else if (state.battle) {
    updateBattleHud();
    addCombatLog(`Mode visual beralih langsung ke ${MODES[newMode].label} tanpa menghentikan pertarungan.`);
  }
}

// Render panggung Priangan / Alengka + sprite RGBA 512px dengan kaki rata di lantai.
function drawBattleFrame(dt) {
  const w = el.canvas.width;
  const h = el.canvas.height;
  state.anim.time += dt;

  // Update timing bar cursor jika aktif.
  if (state.timing.active) {
    const t = state.timing;
    t.pos += t.dir * t.speed * dt;
    if (t.pos >= 0.98) {
      t.pos = 0.98;
      t.dir = -1;
    } else if (t.pos <= 0.02) {
      t.pos = 0.02;
      t.dir = 1;
    }
    el.timingCursor.style.left = `${t.pos * 100}%`;
  }

  if (state.screen !== "battle" || !state.battle) return;

  const b = state.battle;
  const modeCfg = MODES[state.mode];
  const isBossRound = b.round === 2;

  ctx.save();
  if (state.anim.shake > 0.2) {
    const sx = (Math.random() - 0.5) * state.anim.shake;
    const sy = (Math.random() - 0.5) * state.anim.shake;
    ctx.translate(sx, sy);
    state.anim.shake *= 0.85;
  } else {
    state.anim.shake = 0;
  }

  const horizonY = Math.round(h * 0.68);
  const skyGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
  skyGrad.addColorStop(0, isBossRound ? "#240e12" : modeCfg.skyTop);
  skyGrad.addColorStop(1, isBossRound ? "#7c261f" : modeCfg.skyGlow);
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, w, horizonY);

  // Siluet pegunungan Priangan berlapis.
  ctx.fillStyle = isBossRound ? "#2e1216" : "#221a1e";
  ctx.beginPath();
  ctx.moveTo(0, horizonY);
  ctx.lineTo(140, horizonY - 82);
  ctx.lineTo(310, horizonY - 46);
  ctx.lineTo(520, horizonY - 115);
  ctx.lineTo(720, horizonY - 92);
  ctx.lineTo(940, horizonY - 56);
  ctx.lineTo(w, horizonY - 96);
  ctx.lineTo(w, horizonY);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = "#1b1412";
  ctx.beginPath();
  ctx.moveTo(0, horizonY);
  ctx.lineTo(220, horizonY - 42);
  ctx.lineTo(460, horizonY - 22);
  ctx.lineTo(680, horizonY - 54);
  ctx.lineTo(960, horizonY - 28);
  ctx.lineTo(w, horizonY - 40);
  ctx.lineTo(w, horizonY);
  ctx.closePath();
  ctx.fill();

  // Panggung kayu Wayang dengan garis perspektif halus.
  const floorGrad = ctx.createLinearGradient(0, horizonY, 0, h);
  floorGrad.addColorStop(0, "#3a291d");
  floorGrad.addColorStop(1, "#1c140e");
  ctx.fillStyle = floorGrad;
  ctx.fillRect(0, horizonY, w, h - horizonY);

  ctx.strokeStyle = "rgba(212, 168, 67, 0.55)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(0, horizonY);
  ctx.lineTo(w, horizonY);
  ctx.stroke();

  ctx.strokeStyle = "rgba(181, 146, 70, 0.16)";
  ctx.lineWidth = 1;
  for (let row = 28; row < h - horizonY; row += 36) {
    ctx.beginPath();
    ctx.moveTo(0, horizonY + row);
    ctx.lineTo(w, horizonY + row);
    ctx.stroke();
  }
  for (let vx = -160; vx <= w + 160; vx += 150) {
    ctx.beginPath();
    ctx.moveTo(w * 0.5 + (vx - w * 0.5) * 0.45, horizonY);
    ctx.lineTo(vx, h);
    ctx.stroke();
  }

  // Garis pijakan lantai bersama agar kaki hero & lawan selalu sejajar (pivot y = 495/512).
  const groundY = 446;
  const footRatio = 495 / 512;
  const bobHero = Math.sin(state.anim.time * 3.1) * 3.2;
  const bobEnemy = Math.sin(state.anim.time * 2.6 + 1.4) * 3.5;

  drawFighterOnCanvas({
    fighter: b.hero,
    centerX: 290 + state.anim.heroOffsetX,
    groundY,
    drawSize: 288,
    footRatio,
    bobY: bobHero,
    flipX: false,
    flash: state.anim.heroFlash,
  });

  drawFighterOnCanvas({
    fighter: b.enemy,
    centerX: 830 + state.anim.enemyOffsetX,
    groundY,
    drawSize: isBossRound ? 344 : 296,
    footRatio,
    bobY: bobEnemy,
    flipX: true,
    flash: state.anim.enemyFlash,
  });

  state.anim.heroFlash = Math.max(0, state.anim.heroFlash - dt * 4.5);
  state.anim.enemyFlash = Math.max(0, state.anim.enemyFlash - dt * 4.5);

  // Partikel percikan serangan / parry.
  for (let i = state.anim.particles.length - 1; i >= 0; i--) {
    const p = state.anim.particles[i];
    p.x += p.vx;
    p.y += p.vy;
    p.vy += 0.14;
    p.life -= dt * 1.9;
    if (p.life <= 0) {
      state.anim.particles.splice(i, 1);
      continue;
    }
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size * p.life, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // Angka damage / status melayang.
  ctx.font = "bold 24px Georgia, serif";
  ctx.textAlign = "center";
  for (let i = state.anim.floats.length - 1; i >= 0; i--) {
    const f = state.anim.floats[i];
    f.y -= dt * 46;
    f.life -= dt * 0.95;
    if (f.life <= 0) {
      state.anim.floats.splice(i, 1);
      continue;
    }
    ctx.globalAlpha = Math.max(0, f.life);
    ctx.fillStyle = "#140e0a";
    ctx.fillText(f.text, f.x + 2, f.y + 2);
    ctx.fillStyle = f.color;
    ctx.fillText(f.text, f.x, f.y);
  }
  ctx.globalAlpha = 1;
  ctx.restore();
}

function drawFighterOnCanvas({ fighter, centerX, groundY, drawSize, footRatio, bobY, flipX, flash }) {
  // Bayangan pijakan kaki.
  ctx.fillStyle = "rgba(8, 5, 3, 0.56)";
  ctx.beginPath();
  ctx.ellipse(centerX, groundY + 4, drawSize * 0.28, 15, 0, 0, Math.PI * 2);
  ctx.fill();

  const img = getSpriteForFighter(fighter);
  if (!img) return;

  const drawX = centerX - drawSize * 0.5;
  const drawY = groundY - drawSize * footRatio + bobY;

  ctx.save();
  if (flipX) {
    ctx.translate(centerX, 0);
    ctx.scale(-1, 1);
    ctx.translate(-centerX, 0);
  }
  if (flash > 0.05) {
    ctx.filter = `brightness(${1 + flash * 1.4})`;
  }
  ctx.drawImage(img, drawX, drawY, drawSize, drawSize);
  ctx.restore();
}

let lastTs = performance.now();
function loop(now) {
  const dt = Math.min(0.05, (now - lastTs) / 1000);
  lastTs = now;
  drawBattleFrame(dt);
  window.requestAnimationFrame(loop);
}

// Pengikatan seluruh event UI dan pintasan keyboard.
function bindEvents() {
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchVisualMode(btn.dataset.mode));
  });

  el.btnMute.addEventListener("click", () => {
    const nextMuted = !audio.muted;
    audio.setMuted(nextMuted);
    el.btnMute.setAttribute("aria-pressed", String(nextMuted));
    el.btnMute.textContent = nextMuted ? "Suara: Senyap" : "Suara: Aktif";
  });

  el.btnStartDuel.addEventListener("click", startDuel);
  el.btnBackSelect.addEventListener("click", returnToCharacterSelect);
  el.btnResultSecondary.addEventListener("click", returnToCharacterSelect);
  el.btnTimingLock.addEventListener("click", () => lockTimingBar(false));

  el.skillButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => handlePlayerSkill(idx));
  });

  el.customFileInput.addEventListener("change", (ev) => {
    handleCustomSpriteUpload(ev.target.files[0]);
  });

  const uploadLabel = document.querySelector(".upload-btn");
  uploadLabel.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      el.customFileInput.click();
    }
  });

  el.btnUseCustom.addEventListener("click", () => {
    if (!state.customHero) return;
    state.selectedHeroId = "custom_hero";
    renderHeroCards();
    syncCustomButtonState();
    audio.playSelect();
  });

  window.addEventListener("keydown", (ev) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA") return;

    if (ev.key.toLowerCase() === "m") {
      el.btnMute.click();
      return;
    }

    if (state.timing.active && (ev.code === "Space" || ev.key === "Enter")) {
      ev.preventDefault();
      lockTimingBar(false);
      return;
    }

    if (state.screen === "battle" && state.battle && !state.battle.busy) {
      if (["1", "2", "3", "4"].includes(ev.key)) {
        const idx = Number(ev.key) - 1;
        if (!el.skillButtons[idx].disabled) {
          handlePlayerSkill(idx);
        }
      }
    }
  });
}

bindEvents();
preloadAllModes();
window.requestAnimationFrame(loop);
