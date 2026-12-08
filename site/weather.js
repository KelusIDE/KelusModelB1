// Weather questions ("what's the weather today", "will it rain tomorrow in Seoul") are answered from OpenWeather, not by the
// model: the search Worker holds the key. With no place named, the browser's location is used, only after the person asks,
// rounded to about a kilometre (places.js roughly()). The reply text is written here from the numbers.

const PROXY = 'https://somewhat.chatgpt-ai-5-2o2.workers.dev/weather';
import { lookupHeaders, noteLookups } from './lookups.js';
const NODE = typeof process !== 'undefined' && Boolean(process.versions?.node) && typeof document === 'undefined';

const WORDS = String.raw`weather|forecast|temperature|temp outside|rain(?:ing|y)?|snow(?:ing|y)?|umbrella|sunny|humid(?:ity)?|windy|storm(?:y|ing|s)?|degrees outside|hot|cold|warm|chilly|cloudy|freezing|foggy`;
// Asking about the weather now or soon, not about weather as a topic.
const ASKS = [
  new RegExp(String.raw`^(?:(?:hey|hi|ok|okay|so|and|kani)[\s,!.]+)*(?:what(?:'s| is| will be| was)?|how(?:'s| is| will be)?|hows|whats|tell me|show me|give me|check|get|is there|any|can you (?:tell me|check|show me|get))\b[^?]{0,40}\b(?:weather|forecast|temperature|temp)\b`, 'i'),
  /^(?:(?:hey|hi|ok|okay|so|and|kani)[\s,!.]+)*(?:will|is|does|did|should|do)\s+(?:it|i|we)\b[^?]{0,40}\b(?:rain|snow|(?:be |going to be |getting )?(?:hot|cold|warm|chilly|sunny|windy|cloudy|freezing|stormy)|need (?:an? )?(?:umbrella|jacket|coat))/i,
  /^(?:(?:hey|hi|ok|okay|so|and|kani)[\s,!.]+)*how (?:hot|cold|warm|chilly) (?:is it|will it be|it is)\b/i,
  /^(?:(?:the|today'?s|tomorrow'?s|current)\s+)?(?:weather|forecast)(?:\s+(?:for|in|at|near)\s+[^?!.]{1,60}|\s+(?:today|tonight|tomorrow|now|this week|this weekend|here|outside))*[?!.]*$/i,
  /^[a-z .'-]{2,40}\s+(?:weather|forecast)(?:\s+(?:today|tonight|tomorrow|now|this week))?[?!.]*$/i,
  /^(?:(?:hey|hi|ok|okay|so|and|kani)[\s,!.]+)*(?:any|is there any|chance of|will there be)\s+(?:rain|snow|storms?|sun)\b/i,
];
const TOPIC = /\btemperature of\b|\b(?:oven|cpu|gpu|fever|body temperature|boiling|freezing point|melting point)\b|\b(?:why|explain|cause[sd]?|climate|poem|story|essay|song|haiku|joke|code|python|javascript|api|app|website|function|class|program|history of|science|definition|define|meaning|in (?:spanish|french|korean|japanese|chinese|german))\b/i;
const WHEN = /\b(today|tonight|tomorrow|this week(?:end)?|weekend|right now|now)\b/i;
const PLACE = /\b(?:in|for|at|near|around)\s+((?:the\s+)?[A-Za-z][A-Za-z .'\-]{1,58}?)(?=\s*(?:today|tonight|tomorrow|this week(?:end)?|right now|now|outside|\?|!|\.|,|$))/i;
const NOT_PLACES = /^(?:here|my area|my city|my location|me|the morning|the evening|the afternoon|the weekend|general|celsius|fahrenheit|f|c)$/i;

/** {where, when} for a weather question, or null. where is null when the person means where they are. */
export function weatherRequest(text) {
  const ask = String(text ?? '').trim();
  if (!ask || ask.length > 160 || TOPIC.test(ask) || !new RegExp(`\\b(?:${WORDS})\\b`, 'i').test(ask)) return null;
  const leading = ask.match(/^([a-z .'-]{2,40}?)\s+(?:weather|forecast)\b/i);
  if (!ASKS.some(pattern => pattern.test(ask))) return null;
  let where = ask.match(PLACE)?.[1]?.trim().replace(/^the\s+/i, '') ?? null;
  if (!where && leading && !/^(?:what|how|the|today'?s|tomorrow'?s|current|whats|hows|is|any|check|get|show|tell)\b/i.test(leading[1])) where = leading[1].trim();
  if (where && (NOT_PLACES.test(where) || !where.replace(new RegExp(WHEN.source, 'gi'), '').trim())) where = null;
  const when = (ask.match(WHEN)?.[1] || 'now').toLowerCase().replace('right now', 'now').replace(/^weekend$/, 'this weekend');
  return { where, when };
}

export const weatherPhrase = ({ where }) => where ? `the weather in ${where}` : 'the weather where you are';

/** Asks the search Worker. near comes from locate() only when no place was named. */
export async function findWeather(request, { locate, fetcher = fetch, signal } = {}) {
  let near = null;
  if (!request.where) {
    near = await locate?.().catch(() => null);
    if (!near) return { status: 'location', request };
  }
  try {
    const response = noteLookups(await fetcher(PROXY, { method: 'POST', headers: { 'Content-Type': 'application/json', ...(NODE && { Origin: 'https://kelus-b1.web.app' }), ...await lookupHeaders() }, signal,
      body: JSON.stringify(request.where ? { where: request.where } : { near }) }));
    const data = await response.json().catch(() => ({}));
    if (!response.ok) return { status: 'error', request, message: data.error || 'Weather is unavailable right now.' };
    if (data.status === 'none') return { status: 'none', request };
    if (data.status !== 'found' || !data.current) return { status: 'error', request, message: 'Weather is unavailable right now.' };
    return { ...data, request };
  } catch (error) {
    if (error?.name === 'AbortError') throw error;
    return { status: 'error', request, message: 'Weather is unavailable right now.' };
  }
}

export const toUnit = (celsius, unit) => Math.round(unit === 'F' ? celsius * 9 / 5 + 32 : celsius);
export const placeName = place => [place?.name, place?.region, place?.country].filter(Boolean).join(', ');
// The location's own calendar day and clock, from OpenWeather's UTC offset.
export const localDate = (seconds, offset) => new Date((seconds + offset) * 1000);
export const dayName = (isoDate, todayIso) => {
  if (isoDate === todayIso) return 'Today';
  const date = new Date(isoDate + 'T00:00:00Z');
  const next = new Date(todayIso + 'T00:00:00Z'); next.setUTCDate(next.getUTCDate() + 1);
  return date.getTime() === next.getTime() ? 'Tomorrow' : date.toLocaleDateString('en-US', { weekday: 'long', timeZone: 'UTC' });
};
export const UNIT_KEY = 'kani-weather-unit';
export function storedUnit() {
  try { const value = globalThis.localStorage?.getItem(UNIT_KEY); if (value === 'C' || value === 'F') return value; } catch { /* private mode */ }
  return defaultUnit();
}
export const defaultUnit = (language = globalThis.navigator?.language || 'en-US') => /^en-(?:US|LR|MM)$|^(?:my|ee)-/i.test(language) ? 'F' : 'C';

/** Plain words for the transcript, screen readers and the next turn's context. */
export function weatherText(result, unit = 'C') {
  const { status, request } = result;
  if (status === 'location') return 'I need your location for that. Allow location for this site when your browser asks, or name a place: "weather in Seoul".';
  if (status === 'none') return `I couldn't find a place called "${request.where}". Try a city name, like "weather in Paris".`;
  if (status === 'error') return result.message || 'Weather is unavailable right now.';
  const { current, days, place, offset } = result;
  const today = localDate(current.at, offset).toISOString().slice(0, 10);
  const name = placeName(place);
  const t = c => `${toUnit(c, unit)}°${unit}`;
  const lines = [`Now in ${name}: ${t(current.temp)}, ${current.description || current.main.toLowerCase()} (feels like ${t(current.feels)}).`];
  const wanted = request.when === 'tomorrow' ? 1 : 0;
  const day = wanted ? days.find(d => d.date > today) || days[days.length - 1] : days.find(d => d.date === today) || days[0];
  if (day) lines.push(`${dayName(day.date, today)}: ${t(day.min)} to ${t(day.max)}, ${day.description || day.main.toLowerCase()}${day.pop >= 20 ? `, ${day.pop}% chance of rain` : ''}.`);
  if (/week/.test(request.when)) for (const d of days.filter(d => d.date > today).slice(0, 4)) lines.push(`${dayName(d.date, today)}: ${t(d.min)} to ${t(d.max)}, ${d.description || d.main.toLowerCase()}.`);
  return lines.join(' ');
}
