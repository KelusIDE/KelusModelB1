// Music links for /playlist: only plain http(s) links are kept; titles are cleaned so they cannot break the list's
// Markdown (link brackets, mentions).

export const MAX_LINKS_PER_RESTOCK = 25;
export const MAX_SONGS = 500;

export function cleanTitle(title) {
  return String(title || '')
    .replace(/[\[\]()<>`*_~|\\@#]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
}

/** "youtube.com" for https://www.youtube.com/watch?v=..., used when a song has no title. */
export function siteName(url) {
  try {
    return new URL(url).hostname.replace(/^(www|m|music|open)\./, '');
  } catch {
    return 'link';
  }
}

/**
 * Text with one or more links (spaces or new lines between them) -> { links: [{ url, title }], rejected: [text] }.
 * `title` names the song when there is exactly one link.
 */
export function parseLinks(text, title) {
  const links = [], rejected = [];
  for (const part of String(text || '').split(/[\s,]+/).filter(Boolean)) {
    let url;
    try {
      url = new URL(part);
    } catch {
      rejected.push(part);
      continue;
    }
    if (!['https:', 'http:'].includes(url.protocol) || !url.hostname.includes('.') || url.username || url.password || part.length > 400) {
      rejected.push(part);
      continue;
    }
    if (!links.some(l => l.url === url.href)) links.push({ url: url.href, title: null });
  }
  if (links.length === 1 && cleanTitle(title)) links[0].title = cleanTitle(title);
  return { links: links.slice(0, MAX_LINKS_PER_RESTOCK), rejected, extra: Math.max(0, links.length - MAX_LINKS_PER_RESTOCK) };
}

/** One numbered song as message text: "**3.** **Title** https://..." (the plain link gets Discord's player). */
export function songText(song, number) {
  const title = cleanTitle(song.title);
  return `**${number}.** ${title ? `**${title}** ` : ''}${song.url}`;
}
