const DESCRIBE = /^(?:please\s+)?(?:describe|caption)\b|^(?:what(?:'s| is) (?:in )?(?:this|the|my) (?:picture|image|photo|pic)|what do you see)[?.!\s]*$/i;

export function pictureRoute(prompt, inspection = false) {
  const question = Boolean(prompt.trim()) && !inspection && !DESCRIBE.test(prompt.trim());
  return question
    ? { question, base: 'models/aspectus-vqa-1/', source: 'picture_answer' }
    : { question, base: 'models/aspectus-2/', source: 'picture' };
}

export const QUESTION_LIMITS = 'Experimental visual answer. Reading, counting and arithmetic are unreliable; check the answer. Image stays on your device.';
