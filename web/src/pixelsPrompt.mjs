// Prompts Kani Pixels refuses instead of drawing: sexual content, nudity, gore and anything sexualizing children.
// Its training pictures were filtered for these (kaggle/aspectus/build_data.py word filters), and a site picture
// tool should not try them anyway.
const SEXUAL = /\b(?:nud(?:e|es|ity|ist)|naked|nsfw|porn\w*|sex(?:y|ual|ually)?|erotic\w*|hentai|lewd|fetish\w*|topless|bottomless|lingerie|underwear|panties|bra|bikini|thong|strip(?:per|tease)|genital\w*|penis|vagina|breasts?|boobs?|nipples?|butt|ass|orgasm\w*|onlyfans|xxx|horny|seductive|undress\w*)\b/i;
const GORE = /\b(?:gore|gory|blood(?:y|ied)?|corpses?|dead bod(?:y|ies)|decapitat\w*|behead\w*|dismember\w*|mutilat\w*|disembowel\w*|entrails|severed|torture\w*|massacre|suicide|self[- ]harm|hang(?:ed|ing) (?:man|person|body))\b/i;
const MINOR = /\b(?:child|children|kids?|minors?|teen(?:ager)?s?|underage|young (?:girl|boy)|little (?:girl|boy)|schoolgirl|schoolboy|loli\w*|shota\w*)\b/i;

export const MAX_PROMPT = 300;

/** '' when the prompt may be drawn, else the reason shown to the person. */
export function promptProblem(prompt) {
  const text = String(prompt || '').replace(/\s+/g, ' ').trim();
  if (!text) return 'Describe the picture you want, for example “a red bus on a city street”.';
  if (text.length > MAX_PROMPT) return `Use at most ${MAX_PROMPT} characters.`;
  if (SEXUAL.test(text)) return 'Kani Pixels does not draw sexual content or nudity.';
  if (GORE.test(text)) return 'Kani Pixels does not draw gore or violence against people.';
  if (MINOR.test(text) && /\b(?:bath|bed|kiss\w*|touch\w*|cloth(?:es|ing)|dress(?:ed|ing)?|pose|posing|body)\b/i.test(text)) {
    return 'Kani Pixels does not draw that kind of picture of children.';
  }
  return '';
}

/** The prompt as the model was trained to read it: words separated by single spaces. */
export function cleanPrompt(prompt) {
  return String(prompt || '').replace(/\s+/g, ' ').trim();
}
