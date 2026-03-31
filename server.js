/**
 * Sales Trenér AI — Multiagentní Backend
 * =======================================
 * Agenti: Orchestrátor, Lekce, Roleplay, Hodnocení, Personalizace, QA
 * Databáze: Supabase
 * TTS: OpenAI
 */

const express = require("express");
const cors = require("cors");
const OpenAI = require("openai");
const Anthropic = require("@anthropic-ai/sdk");
const { createClient } = require("@supabase/supabase-js");
const rateLimit = require("express-rate-limit");
require("dotenv").config();

const app = express();
app.use(cors());
app.use(express.json({ limit: "2mb" }));

// ── KLIENTI ──────────────────────────────────────────
const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_KEY
);

// ── RATE LIMITING ────────────────────────────────────
const userLimiter = rateLimit({
  windowMs: 60 * 60 * 1000, // 1 hodina
  max: 50,                   // max 50 API volání/hodinu/IP
  message: { error: "Příliš mnoho požadavků. Zkus to za chvíli." },
});
app.use("/api/", userLimiter);

// ── TOKEN TRACKER ────────────────────────────────────
const tokenLog = { total: 0, byAgent: {}, byCost: 0 };

function trackTokens(agent, inputTokens, outputTokens, model) {
  const costs = {
    "claude-haiku-4-5-20251001": { in: 0.00025, out: 0.00125 },
    "claude-sonnet-4-20250514":  { in: 0.003,   out: 0.015   },
  };
  const cost = costs[model]
    ? (inputTokens * costs[model].in + outputTokens * costs[model].out) / 1000
    : 0;

  tokenLog.total += inputTokens + outputTokens;
  tokenLog.byCost += cost;
  tokenLog.byAgent[agent] = tokenLog.byAgent[agent] || { tokens: 0, cost: 0, calls: 0 };
  tokenLog.byAgent[agent].tokens += inputTokens + outputTokens;
  tokenLog.byAgent[agent].cost += cost;
  tokenLog.byAgent[agent].calls += 1;

  // Ulož do Supabase async (neblokuje response)
  supabase.from("token_usage").insert({
    agent, model, input_tokens: inputTokens,
    output_tokens: outputTokens, cost_usd: cost,
    created_at: new Date().toISOString(),
  }).then(() => {}).catch(() => {});
}

// ── HELPER: VOLÁNÍ CLAUDE ────────────────────────────
async function callClaude({ agent, model, system, userMsg, maxTokens = 800 }) {
  const res = await anthropic.messages.create({
    model,
    max_tokens: maxTokens,
    system,
    messages: [{ role: "user", content: userMsg }],
  });
  trackTokens(agent, res.usage.input_tokens, res.usage.output_tokens, model);
  return res.content[0].text;
}

function parseJSON(text) {
  return JSON.parse(text.replace(/```json|```/g, "").trim());
}

// ════════════════════════════════════════════════════
// AGENTI
// ════════════════════════════════════════════════════

// ── AGENT: LEKCE ────────────────────────────────────
async function lessonAgent({ topic, level, trainer, ozId }) {
  // Zkontroluj cache v DB
  const { data: cached } = await supabase
    .from("lesson_cache")
    .select("*")
    .eq("topic", topic)
    .eq("level", level)
    .eq("trainer_id", trainer.id)
    .gt("expires_at", new Date().toISOString())
    .limit(1)
    .single();

  if (cached) {
    console.log(`[LessonAgent] Cache hit: ${topic}/${level}`);
    return { ...JSON.parse(cached.content), fromCache: true };
  }

  const TRAINER_STYLES = {
    honza:   "Starší zkušený matador. Přímý, pragmatický. Žádné omáčky.",
    natalie: "Sarkastická, výsledkově orientovaná. Pochvala jen když si ji zasloužíš.",
    pepa:    "Milý, vtipný, povzbuzující. Vtip a motivace.",
  };

  const text = await callClaude({
    agent: "lesson",
    model: "claude-haiku-4-5-20251001",
    maxTokens: 900,
    system: `Jsi ${trainer.name}, sales trenér. Styl: ${TRAINER_STYLES[trainer.id]}. Odpovídáš česky.`,
    userMsg: `Vytvoř lekci o "${topic}" pro úroveň ${level}.
Vrať POUZE JSON:
{"uvod":"1 věta v hlase trenéra","karty":[{"nadpis":"název","text":"2-3 věty výklad","kviz":{"otazka":"?","moznosti":["A)","B)","C)"],"spravna":0}}]}
Přesně 3 karty. Buď konkrétní a praktický.`,
  });

  const lesson = parseJSON(text);

  // Ulož do cache (platí 7 dní)
  const expiresAt = new Date(Date.now() + 7 * 24 * 60 * 60 * 1000).toISOString();
  await supabase.from("lesson_cache").insert({
    topic, level, trainer_id: trainer.id,
    content: JSON.stringify(lesson),
    expires_at: expiresAt,
  }).catch(() => {});

  return lesson;
}

// ── AGENT: ROLEPLAY ──────────────────────────────────
async function roleplayAgent({ scenario, difficulty, industry, messages, personaSys }) {
  const text = await callClaude({
    agent: "roleplay",
    model: "claude-haiku-4-5-20251001",
    maxTokens: 150,
    system: personaSys,
    userMsg: messages[messages.length - 1]?.content || "Haló?",
  });
  return text;
}

// ── AGENT: HODNOCENÍ ─────────────────────────────────
async function evaluationAgent({ transcript, scenario, persona, difficulty, skills }) {
  const tx = transcript
    .map(t => `${t.who === "ai" ? persona.name : "OZ"}: ${t.text}`)
    .join("\n");

  const text = await callClaude({
    agent: "evaluation",
    model: "claude-sonnet-4-20250514",
    maxTokens: 600,
    system: `Jsi expertní sales kouč. Analyzuješ přepisy obchodních hovorů. Odpovídáš česky. Vrať POUZE JSON.`,
    userMsg: `Scénář: ${scenario}, Zákazník: ${persona.name} (${difficulty})
Dovednosti k hodnocení: ${skills.join(", ")}

Přepis:
${tx}

Vrať JSON:
{"skore":75,"dovednosti":[{"nazev":"${skills[0]}","skore":80,"komentar":"1 věta"}],"pochvala":"1 věta co šlo dobře","tip":"1-2 věty co zlepšit","detekované_vzory":["vzor1","vzor2"]}`,
  });

  return parseJSON(text);
}

// ── AGENT: PERSONALIZACE ─────────────────────────────
async function personalizationAgent({ ozId, recentResults }) {
  if (!recentResults || recentResults.length < 3) {
    return { doporuceni: null, upravaObtiznosti: null };
  }

  const avgScore = recentResults.reduce((s, r) => s + r.skore, 0) / recentResults.length;
  const weakSkills = {};

  recentResults.forEach(r => {
    r.dovednosti?.forEach(d => {
      if (!weakSkills[d.nazev]) weakSkills[d.nazev] = [];
      weakSkills[d.nazev].push(d.skore);
    });
  });

  const weakest = Object.entries(weakSkills)
    .map(([k, v]) => ({ nazev: k, avg: v.reduce((a, b) => a + b, 0) / v.length }))
    .sort((a, b) => a.avg - b.avg)
    .slice(0, 2);

  const text = await callClaude({
    agent: "personalization",
    model: "claude-haiku-4-5-20251001",
    maxTokens: 300,
    system: "Jsi sales kouč. Na základě dat doporučuješ co trénovat. Odpovídáš česky. Vrať POUZE JSON.",
    userMsg: `OZ má průměrné skóre ${avgScore.toFixed(0)}/100.
Nejslabší oblasti: ${weakest.map(w => `${w.nazev} (${w.avg.toFixed(0)})`).join(", ")}.
Poslední výsledky: ${recentResults.length} hovorů.

Vrať JSON:
{"doporuceni":"2 věty co konkrétně trénovat","lekceDlouporucena":"název tématu","upravaObtiznosti":"zvýšit|snížit|zachovat","motivace":"1 věta povzbuzení"}`,
  });

  return parseJSON(text);
}

// ── AGENT: QA ────────────────────────────────────────
async function qaAgent({ content, type }) {
  // Rychlá validace bez AI — šetříme tokeny
  if (type === "lesson") {
    const hasCards = content.karty && content.karty.length >= 2;
    const hasIntro = content.uvod && content.uvod.length > 10;
    const hasQuizzes = content.karty?.every(k => k.kviz?.otazka);
    return { ok: hasCards && hasIntro && hasQuizzes, reason: !hasCards ? "Málo karet" : !hasIntro ? "Chybí úvod" : "OK" };
  }
  if (type === "evaluation") {
    const hasScore = content.skore >= 0 && content.skore <= 100;
    const hasSkills = content.dovednosti?.length >= 2;
    return { ok: hasScore && hasSkills, reason: "OK" };
  }
  return { ok: true, reason: "OK" };
}

// ── AGENT: ORCHESTRÁTOR ──────────────────────────────
async function orchestratorAgent({ task, payload }) {
  console.log(`[Orchestrátor] Task: ${task}`);

  switch (task) {
    case "generate_lesson": {
      const lesson = await lessonAgent(payload);
      const qa = await qaAgent({ content: lesson, type: "lesson" });
      if (!qa.ok) {
        console.warn(`[QA] Lekce selhala QA: ${qa.reason}, generuji znovu`);
        return await lessonAgent({ ...payload, forceRefresh: true });
      }
      return lesson;
    }

    case "evaluate_call": {
      const result = await evaluationAgent(payload);
      const qa = await qaAgent({ content: result, type: "evaluation" });

      // Ulož do DB
      if (payload.ozId) {
        await supabase.from("call_results").insert({
          oz_id: payload.ozId,
          scenario: payload.scenario,
          difficulty: payload.difficulty,
          skore: result.skore,
          dovednosti: result.dovednosti,
          pochvala: result.pochvala,
          tip: result.tip,
          transcript: payload.transcript,
          created_at: new Date().toISOString(),
        }).catch(() => {});
      }

      // Personalizace na pozadí
      if (payload.ozId) {
        const { data: recent } = await supabase
          .from("call_results")
          .select("skore, dovednosti")
          .eq("oz_id", payload.ozId)
          .order("created_at", { ascending: false })
          .limit(10);

        if (recent && recent.length >= 3) {
          personalizationAgent({ ozId: payload.ozId, recentResults: recent })
            .then(async (pers) => {
              await supabase.from("oz_recommendations")
                .upsert({ oz_id: payload.ozId, ...pers, updated_at: new Date().toISOString() })
                .catch(() => {});
            }).catch(() => {});
        }
      }

      return result;
    }

    case "roleplay_turn": {
      return await roleplayAgent(payload);
    }

    default:
      throw new Error(`Neznámý task: ${task}`);
  }
}

// ════════════════════════════════════════════════════
// API ENDPOINTY
// ════════════════════════════════════════════════════

// ── TTS ──────────────────────────────────────────────
app.post("/api/tts", async (req, res) => {
  const { text, voice = "alloy", speed = 1.0 } = req.body;
  if (!text) return res.status(400).json({ error: "Chybí text" });

  try {
    const mp3 = await openai.audio.speech.create({
      model: "tts-1", voice, input: text.slice(0, 500), speed,
    });
    const buffer = Buffer.from(await mp3.arrayBuffer());
    res.set("Content-Type", "audio/mpeg");
    res.send(buffer);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── LEKCE ────────────────────────────────────────────
app.post("/api/lesson", async (req, res) => {
  try {
    const result = await orchestratorAgent({ task: "generate_lesson", payload: req.body });
    res.json(result);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── ROLEPLAY TAHA ────────────────────────────────────
app.post("/api/roleplay", async (req, res) => {
  try {
    const text = await orchestratorAgent({ task: "roleplay_turn", payload: req.body });
    res.json({ text });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── HODNOCENÍ HOVORU ─────────────────────────────────
app.post("/api/evaluate", async (req, res) => {
  try {
    const result = await orchestratorAgent({ task: "evaluate_call", payload: req.body });
    res.json(result);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── OZ PROFIL + DOPORUČENÍ ───────────────────────────
app.get("/api/oz/:ozId", async (req, res) => {
  const { ozId } = req.params;
  try {
    const [results, recs] = await Promise.all([
      supabase.from("call_results").select("*").eq("oz_id", ozId)
        .order("created_at", { ascending: false }).limit(20),
      supabase.from("oz_recommendations").select("*").eq("oz_id", ozId).single(),
    ]);
    res.json({
      results: results.data || [],
      recommendation: recs.data || null,
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── TRENÉRSKÝ DASHBOARD ──────────────────────────────
app.get("/api/dashboard/:trenerId", async (req, res) => {
  try {
    const { data: ozList } = await supabase
      .from("oz_profiles")
      .select("*")
      .eq("trener_id", req.params.trenerId);

    if (!ozList) return res.json({ ozList: [], stats: {} });

    const ozIds = ozList.map(oz => oz.id);

    const { data: results } = await supabase
      .from("call_results")
      .select("oz_id, skore, dovednosti, scenario, created_at")
      .in("oz_id", ozIds)
      .gte("created_at", new Date(Date.now() - 30 * 24 * 60 * 60 * 1000).toISOString())
      .order("created_at", { ascending: false });

    // Spočítej statistiky
    const ozStats = {};
    ozList.forEach(oz => {
      const ozResults = (results || []).filter(r => r.oz_id === oz.id);
      const avgScore = ozResults.length
        ? Math.round(ozResults.reduce((s, r) => s + r.skore, 0) / ozResults.length)
        : 0;

      ozStats[oz.id] = {
        ...oz,
        avgScore,
        callCount: ozResults.length,
        lastActive: ozResults[0]?.created_at || null,
        trend: ozResults.length >= 2
          ? ozResults[0].skore - ozResults[ozResults.length - 1].skore
          : 0,
      };
    });

    // Celkové statistiky
    const allScores = (results || []).map(r => r.skore);
    const stats = {
      totalOZ: ozList.length,
      activeOZ: Object.values(ozStats).filter(o => o.callCount > 0).length,
      avgScore: allScores.length
        ? Math.round(allScores.reduce((a, b) => a + b, 0) / allScores.length)
        : 0,
      totalCalls: results?.length || 0,
    };

    res.json({ ozList: Object.values(ozStats), stats });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── DENNÍ REPORT ─────────────────────────────────────
app.get("/api/report/daily", async (req, res) => {
  try {
    const yesterday = new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString();

    const { data: calls } = await supabase
      .from("call_results")
      .select("oz_id, skore, scenario, dovednosti")
      .gte("created_at", yesterday);

    const { data: tokenData } = await supabase
      .from("token_usage")
      .select("agent, cost_usd, tokens:input_tokens")
      .gte("created_at", yesterday);

    const totalCost = (tokenData || []).reduce((s, t) => s + (t.cost_usd || 0), 0);
    const avgScore = calls?.length
      ? Math.round(calls.reduce((s, c) => s + c.skore, 0) / calls.length)
      : 0;

    // Nejslabší dovednosti
    const skillTotals = {};
    calls?.forEach(c => {
      c.dovednosti?.forEach(d => {
        if (!skillTotals[d.nazev]) skillTotals[d.nazev] = [];
        skillTotals[d.nazev].push(d.skore);
      });
    });
    const weakSkills = Object.entries(skillTotals)
      .map(([k, v]) => ({ nazev: k, avg: Math.round(v.reduce((a, b) => a + b, 0) / v.length) }))
      .sort((a, b) => a.avg - b.avg)
      .slice(0, 3);

    res.json({
      date: new Date().toLocaleDateString("cs-CZ"),
      aktivniOZ: new Set(calls?.map(c => c.oz_id)).size,
      celkemHovoru: calls?.length || 0,
      prumerneSkore: avgScore,
      nejslabsiDovednosti: weakSkills,
      nakladyUSD: totalCost.toFixed(4),
      nakladyCZK: (totalCost * 23).toFixed(2),
      spotrebaToku: tokenLog,
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ── HEALTH CHECK ─────────────────────────────────────
app.get("/api/health", async (_, res) => {
  const { error } = await supabase.from("token_usage").select("count").limit(1);
  res.json({
    ok: true,
    db: !error,
    tokenStats: {
      totalTokens: tokenLog.total,
      totalCostUSD: tokenLog.byCost.toFixed(4),
      byAgent: tokenLog.byAgent,
    },
    uptime: process.uptime(),
  });
});

const PORT = process.env.PORT || 3001;
app.listen(PORT, () => console.log(`✅ Sales Trenér Backend — port ${PORT}`));
