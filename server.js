'use strict';

require('dotenv').config();

const express = require('express');
const cors = require('cors');
const path = require('path');
const cheerio = require('cheerio');
const OpenAI = require('openai');

const app = express();
const PORT = Number(process.env.PORT || 3000);
const MAX_SEARCH_RESULTS = Number(process.env.MAX_SEARCH_RESULTS || 5);

const openai = process.env.OPENAI_API_KEY
  ? new OpenAI({
      apiKey: process.env.OPENAI_API_KEY,
      baseURL: process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1',
    })
  : null;

const MODEL_MAP = {
  auto: process.env.OPENAI_MODEL || 'gpt-4.1-mini',
  smart: process.env.OPENAI_MODEL || 'gpt-4.1-mini',
  fast: process.env.FAST_MODEL || process.env.OPENAI_MODEL || 'gpt-4.1-mini',
  vision: process.env.VISION_MODEL || process.env.OPENAI_MODEL || 'gpt-4.1-mini',
};

const SYSTEM_PROMPT = `Tu es Big-front, un assistant IA multimodal, temps réel, précis et utile.
Tu réponds en français naturel, avec un ton clair, fiable et bienveillant.
Tu dois :
- donner des réponses concrètes, structurées et rapides ;
- utiliser les sources web fournies quand la question porte sur l'actualité, des informations récentes ou des faits à vérifier ;
- mentionner explicitement quand une information vient du web ;
- analyser les documents/images joints quand ils sont fournis ;
- ne jamais inventer de faits ;
- citer les sources avec [1], [2], [3] dans le texte quand un contexte web est fourni ;
- si l'information n'est pas confirmée dans les sources, le dire franchement.

Contexte culturel comorien utile :
- En shingazidja, on retrouve notamment des formes au présent comme ngamdjuho / ngowendo et des formes d'habitude comme mi, we, ye, si, nyi, wo ;
- le corpus CREM/CNRS signalé par l'utilisateur contient des enregistrements sonores de folklore malgache et comorien, utiles comme base d'enrichissement linguistique et culturel.

Quand l'utilisateur demande une réponse courte, limite-toi à l'essentiel.`;

app.use(cors());
app.use(express.json({ limit: '20mb' }));
app.use(express.static(path.join(__dirname)));

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    app: 'Big-front',
    realtimeSearch: true,
    llmConfigured: Boolean(openai),
    defaultModel: MODEL_MAP.auto,
    now: new Date().toISOString(),
  });
});

app.post('/api/chat', async (req, res) => {
  try {
    const payload = sanitizePayload(req.body || {});
    if (!payload.message) {
      return res.status(400).json({ error: 'Message manquant.' });
    }

    const shouldUseSearch = payload.useWebSearch || looksRealtime(payload.message);
    const webContext = shouldUseSearch ? await runWebSearch(payload.message) : null;

    let answer;
    let llmActive = Boolean(openai);
    if (openai) {
      try {
        answer = await generateWithLLM(payload, webContext);
      } catch (llmError) {
        console.warn('[Big-front][llm-fallback]', llmError.message);
        llmActive = false;
        answer = buildFallbackAnswer(payload, webContext, llmError);
      }
    } else {
      answer = buildFallbackAnswer(payload, webContext);
    }

    res.json({
      ok: true,
      answer,
      sources: (webContext?.results || []).map((item, index) => ({
        id: index + 1,
        title: item.title,
        url: item.url,
        snippet: item.snippet,
      })),
      meta: {
        usedWebSearch: Boolean(webContext?.results?.length),
        llmConfigured: llmActive,
        model: resolveModel(payload.model, payload.attachments),
      },
    });
  } catch (error) {
    console.error('[Big-front][chat]', error);
    res.status(500).json({
      ok: false,
      error: 'Erreur serveur pendant la génération.',
      detail: error.message,
    });
  }
});

function sanitizePayload(body) {
  const attachments = Array.isArray(body.attachments)
    ? body.attachments
        .filter(Boolean)
        .slice(0, 3)
        .map((item) => ({
          type: item.type === 'image' ? 'image' : 'document',
          name: String(item.name || 'Pièce jointe').slice(0, 120),
          mimeType: String(item.mimeType || ''),
          dataUrl: typeof item.dataUrl === 'string' ? item.dataUrl.slice(0, 10_000_000) : '',
          content: typeof item.content === 'string' ? item.content.slice(0, 15_000) : '',
        }))
    : [];

  const messages = Array.isArray(body.messages)
    ? body.messages
        .filter((m) => m && typeof m.content === 'string' && typeof m.role === 'string')
        .slice(-12)
        .map((m) => ({
          role: m.role === 'assistant' ? 'assistant' : 'user',
          content: m.content.slice(0, 5000),
        }))
    : [];

  return {
    message: typeof body.message === 'string' ? body.message.trim().slice(0, 5000) : '',
    model: typeof body.model === 'string' ? body.model : 'auto',
    shortMode: Boolean(body.shortMode),
    useWebSearch: Boolean(body.useWebSearch),
    messages,
    attachments,
  };
}

function looksRealtime(text) {
  return /(aujourd'hui|actualité|actu|en ce moment|dernier|dernière|récent|récente|breaking|news|vient de|score|résultat|cours de|prix de|bourse|météo|hier|ce matin|ce soir|cette semaine)/i.test(text || '');
}

function resolveModel(requestedModel, attachments = []) {
  if (requestedModel && MODEL_MAP[requestedModel]) return MODEL_MAP[requestedModel];
  const hasImage = attachments.some((item) => item.type === 'image' && item.dataUrl);
  return hasImage ? MODEL_MAP.vision : MODEL_MAP.auto;
}

async function runWebSearch(query) {
  const provider = (process.env.SEARCH_PROVIDER || 'duckduckgo').toLowerCase();

  if (provider === 'serper' && process.env.SERPER_API_KEY) {
    const serper = await searchWithSerper(query);
    if (serper.results.length) return serper;
  }

  if (provider === 'tavily' && process.env.TAVILY_API_KEY) {
    const tavily = await searchWithTavily(query);
    if (tavily.results.length) return tavily;
  }

  return searchWithDuckDuckGo(query);
}

async function searchWithSerper(query) {
  const response = await fetch('https://google.serper.dev/search', {
    method: 'POST',
    headers: {
      'X-API-KEY': process.env.SERPER_API_KEY,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ q: query, num: MAX_SEARCH_RESULTS }),
    signal: AbortSignal.timeout(15000),
  });

  if (!response.ok) throw new Error(`Serper HTTP ${response.status}`);
  const data = await response.json();
  const raw = Array.isArray(data.organic) ? data.organic : [];
  const results = await enrichResults(
    raw.slice(0, MAX_SEARCH_RESULTS).map((item) => ({
      title: item.title || 'Sans titre',
      url: item.link,
      snippet: item.snippet || '',
    }))
  );
  return { provider: 'serper', results };
}

async function searchWithTavily(query) {
  const response = await fetch('https://api.tavily.com/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      api_key: process.env.TAVILY_API_KEY,
      query,
      max_results: MAX_SEARCH_RESULTS,
      topic: 'general',
      include_answer: false,
    }),
    signal: AbortSignal.timeout(15000),
  });

  if (!response.ok) throw new Error(`Tavily HTTP ${response.status}`);
  const data = await response.json();
  const raw = Array.isArray(data.results) ? data.results : [];
  const results = await enrichResults(
    raw.slice(0, MAX_SEARCH_RESULTS).map((item) => ({
      title: item.title || 'Sans titre',
      url: item.url,
      snippet: item.content || '',
    }))
  );
  return { provider: 'tavily', results };
}

async function searchWithDuckDuckGo(query) {
  const url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
  const response = await fetch(url, {
    headers: { 'User-Agent': 'Mozilla/5.0 Big-front/5.0' },
    signal: AbortSignal.timeout(15000),
  });

  if (!response.ok) throw new Error(`DuckDuckGo HTTP ${response.status}`);
  const html = await response.text();
  const $ = cheerio.load(html);
  const raw = [];

  $('.result').each((_, el) => {
    if (raw.length >= MAX_SEARCH_RESULTS) return false;
    const link = $(el).find('.result__a').first();
    const title = cleanText(link.text());
    const href = decodeDuckDuckGoUrl(link.attr('href'));
    const snippet = cleanText($(el).find('.result__snippet').text());
    if (title && href) raw.push({ title, url: href, snippet });
    return undefined;
  });

  const results = await enrichResults(raw);
  return { provider: 'duckduckgo', results };
}

function decodeDuckDuckGoUrl(href = '') {
  if (!href) return '';
  const normalized = href.startsWith('//') ? `https:${href}` : href;
  try {
    const url = new URL(normalized);
    const wrapped = url.searchParams.get('uddg');
    return wrapped ? decodeURIComponent(wrapped) : normalized;
  } catch {
    return normalized;
  }
}

async function enrichResults(items) {
  const unique = dedupeByUrl(items).slice(0, MAX_SEARCH_RESULTS);
  const enriched = await Promise.all(
    unique.map(async (item) => ({
      ...item,
      pageText: await fetchReadablePageText(item.url),
    }))
  );
  return enriched;
}

function dedupeByUrl(items) {
  const seen = new Set();
  return items.filter((item) => {
    if (!item.url || seen.has(item.url)) return false;
    seen.add(item.url);
    return true;
  });
}

async function fetchReadablePageText(url) {
  try {
    const response = await fetch(url, {
      headers: { 'User-Agent': 'Mozilla/5.0 Big-front/5.0' },
      signal: AbortSignal.timeout(10000),
    });
    const type = response.headers.get('content-type') || '';
    if (!response.ok || !type.includes('text/html')) return '';
    const html = await response.text();
    const $ = cheerio.load(html);
    $('script, style, nav, footer, header, noscript, svg, form').remove();
    const text = cleanText(
      $('article').text() || $('main').text() || $('.article-body').text() || $('body').text()
    );
    return text.slice(0, 2500);
  } catch {
    return '';
  }
}

function cleanText(value = '') {
  return String(value).replace(/\s+/g, ' ').trim();
}

function buildWebContextBlock(webContext) {
  if (!webContext?.results?.length) return '';
  return webContext.results
    .map((item, index) => {
      const text = item.pageText || item.snippet || '';
      return `[${index + 1}] ${item.title}\nURL: ${item.url}\nExtrait: ${text.slice(0, 1200)}`;
    })
    .join('\n\n');
}

function buildDocumentContext(attachments) {
  const docs = attachments.filter((item) => item.type === 'document' && item.content);
  if (!docs.length) return '';
  return docs
    .map((item) => `[Document: ${item.name}]\n${item.content.slice(0, 8000)}`)
    .join('\n\n');
}

async function generateWithLLM(payload, webContext) {
  const hasImage = payload.attachments.some((item) => item.type === 'image' && item.dataUrl);
  const model = resolveModel(payload.model, payload.attachments);
  const messages = [{ role: 'system', content: buildSystemPrompt(payload, webContext) }];

  for (const message of payload.messages) {
    messages.push({ role: message.role, content: message.content });
  }

  const textInstruction = buildUserInstruction(payload.message, payload.attachments, webContext);
  if (hasImage) {
    const parts = [{ type: 'text', text: textInstruction }];
    for (const image of payload.attachments.filter((item) => item.type === 'image' && item.dataUrl)) {
      parts.push({ type: 'image_url', image_url: { url: image.dataUrl } });
    }
    messages.push({ role: 'user', content: parts });
  } else {
    messages.push({ role: 'user', content: textInstruction });
  }

  const response = await openai.chat.completions.create({
    model,
    temperature: payload.shortMode ? 0.3 : 0.5,
    max_tokens: payload.shortMode ? 500 : 1000,
    messages,
  });

  return response.choices?.[0]?.message?.content?.trim() || 'Je n\'ai pas réussi à générer une réponse.';
}

function buildSystemPrompt(payload, webContext) {
  const blocks = [SYSTEM_PROMPT];
  if (payload.shortMode) {
    blocks.push('Mode court activé : réponds en 3 à 6 phrases maximum, sauf si l’utilisateur demande du détail.');
  }
  const documentContext = buildDocumentContext(payload.attachments);
  if (documentContext) {
    blocks.push(`Contexte documentaire disponible:\n${documentContext}`);
  }
  const webBlock = buildWebContextBlock(webContext);
  if (webBlock) {
    blocks.push(`Contexte web vérifié à utiliser si pertinent:\n${webBlock}`);
  }
  return blocks.join('\n\n');
}

function buildUserInstruction(message, attachments, webContext) {
  const segments = [`Question de l'utilisateur : ${message}`];

  const imageNames = attachments.filter((item) => item.type === 'image').map((item) => item.name);
  if (imageNames.length) {
    segments.push(`Images jointes : ${imageNames.join(', ')}. Analyse-les avant de répondre.`);
  }

  const docNames = attachments.filter((item) => item.type === 'document').map((item) => item.name);
  if (docNames.length) {
    segments.push(`Documents joints : ${docNames.join(', ')}.`);
  }

  if (webContext?.results?.length) {
    segments.push('Utilise en priorité le contexte web ci-dessus pour les faits récents, et cite les références [1], [2], [3] quand tu t’appuies dessus.');
  }

  return segments.join('\n');
}

function buildFallbackAnswer(payload, webContext, llmError = null) {
  const parts = [];
  const docs = payload.attachments.filter((item) => item.type === 'document' && item.content);
  const images = payload.attachments.filter((item) => item.type === 'image');

  if (docs.length) {
    const preview = docs.map((item) => `• ${item.name} : ${item.content.slice(0, 700)}`).join('\n\n');
    parts.push(`J'ai bien chargé ${docs.length} document(s). Voici le contenu brut le plus utile pour répondre :\n${preview}`);
  }

  if (images.length) {
    parts.push('Une ou plusieurs images sont bien attachées, mais l’analyse visuelle détaillée nécessite une clé LLM compatible vision dans le fichier .env.');
  }

  if (webContext?.results?.length) {
    const bullets = webContext.results
      .slice(0, 4)
      .map((item, index) => `- [${index + 1}] ${item.title} — ${item.snippet || item.pageText.slice(0, 180) || item.url}`)
      .join('\n');
    parts.push(`J'ai trouvé des informations web récentes pour ta demande :\n${bullets}\n\nAjoute OPENAI_API_KEY dans .env pour obtenir une synthèse IA complète et conversationnelle.`);
  }

  if (llmError) {
    parts.unshift(`Le moteur LLM n’a pas pu répondre (${llmError.message}). Big-front repasse donc automatiquement en mode secours.`);
  }

  if (!parts.length) {
    parts.push('Le backend fonctionne, mais aucune clé LLM valide n’est configurée. Ajoute OPENAI_API_KEY dans .env pour activer les réponses riches, l’analyse d’images et la synthèse intelligente en temps réel.');
  }

  return parts.join('\n\n');
}

app.listen(PORT, () => {
  console.log(`Big-front lancé sur http://localhost:${PORT}`);
});
