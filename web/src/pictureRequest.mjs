// Chat requests for a picture, handed to Kani Pixels v4 instead of the chat model: a making word at the start and a
// picture word ("make a banana image", "draw me a picture of a lake", "generate an image of a red bus", "make img of a
// car", "give me a pic of space"), a picture word first ("image of a beach", "img: a castle"), a slash command
// ("/image a boat", "/draw a bus"), or "draw" / "paint" / "sketch" with anything ("draw a cat", "paint a boat").
// SVG, 3D and file questions keep their own routes; questions ("how do I make an image smaller") stay with the chat model.
const MAKE = String.raw`(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:draw|make|create|generate|gen|paint|render|produce|show|give|send|get)(?:\s+(?:me|us))?`;
const WANT = String.raw`(?:i\s+(?:want|need|would\s+like|'d\s+like|wanna)|i'd\s+like|id\s+like)(?:\s+(?:to\s+see|you\s+to\s+(?:make|draw|create|generate)))?`;
const PICTURE = String.raw`(?:image|img|picture|pic|photo|photograph|drawing|painting|illustration|artwork|wallpaper|sketch)`;
const LINK = String.raw`(?:\s+(?:of|showing|with|for|about)\s+|\s*:\s*)`;
const KIND = String.raw`(?:an?\s+|one\s+|some\s+)?(?:(?:small|little|quick|nice|cool|cute|pretty|beautiful|hd|1080p|new)\s+)?`;
const OF = new RegExp(String.raw`^(?:${MAKE}|${WANT})\s+${KIND}${PICTURE}s?${LINK}(.+)$`, 'i');
const AFTER = new RegExp(String.raw`^(?:${MAKE}|${WANT})\s+(?:an?\s+|the\s+)?(.+?)\s+${PICTURE}$`, 'i');
const FIRST = new RegExp(String.raw`^${KIND}${PICTURE}${LINK}(.+)$`, 'i');  // "image of a beach", "picture: snowy mountain"
const DRAW = /^(?:please\s+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?(?:draw|paint|sketch)(?:\s+(?:me|us))?\s+(.+)$/i;  // drawing is always a picture
const SLASH = /^\/(?:image|img|picture|pic|pixels|draw|paint)\s+(.+)$/i;
const NOT_PICTURE = /\b(?:svg|3d|stl|glb|ascii|logo|icon|favicon|html|css|code|website|web ?page|chart|graph|table|diagram|smaller|bigger|larger|resize|crop|compress|transparent|background of|black and white|file|format|upload|attach)\b/i;
// words that are not a subject on their own
const EMPTY = /^(?:an?|the|one|some|it|this|that|something|anything|me|us|for me|please)$/i;

function tidy(found) {
  let subject = found.replace(/^(?:please\s+)|\s+(?:please|for me|thanks|thank you|pls|plz)$/gi, '').trim();
  if (!subject || EMPTY.test(subject) || !/[a-z]/i.test(subject) || subject.split(' ').length > 40) return null;
  if (!/^(?:an?|the|some|two|three|four|five|many|several|my|your|our|his|her|their|its|space|water|snow|rain|fire|sand|grass|\d+)\b/i.test(subject) && !/s$/i.test(subject.split(' ')[0])) {
    subject = (/^[aeiou]/i.test(subject) ? 'an ' : 'a ') + subject;
  }
  return subject;
}

/** The subject to draw ("a banana"), or null when the message is not a request for a picture. */
export function pictureRequest(text) {
  const message = String(text || '').replace(/\s+/g, ' ').trim().replace(/[.!?]+$/, '');
  if (!message || message.length > 300) return null;
  const slash = message.match(SLASH);
  if (slash) return tidy(slash[1]);
  if (NOT_PICTURE.test(message)) return null;
  const found = (message.match(OF) || message.match(AFTER) || message.match(FIRST) || message.match(DRAW) || [])[1];
  return found ? tidy(found) : null;
}

/** Image mode in chat: every message is a picture to draw. The words of a request ("draw a lake") are trimmed to the
 *  subject; anything else is drawn as written. Null for an empty message. */
export function pictureSubject(text) {
  const message = String(text || '').replace(/\s+/g, ' ').trim().replace(/[.!?]+$/, '');
  if (!message) return null;
  const slash = message.match(SLASH);
  const found = slash ? slash[1] : (message.match(OF) || message.match(AFTER) || message.match(FIRST) || message.match(DRAW) || [])[1];
  return (found && tidy(found)) || message.slice(0, 300);
}
