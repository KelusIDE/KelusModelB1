// Fun commands' logic and lines, kept apart from Discord so it can be tested. `random` returns [0, 1).

export const EIGHT_BALL = [
  'It is certain.', 'It is decidedly so.', 'Without a doubt.', 'Yes, definitely.', 'You may rely on it.',
  'As I see it, yes.', 'Most likely.', 'Outlook good.', 'Yes.', 'Signs point to yes.',
  'Reply hazy, try again.', 'Ask again later.', 'Better not tell you now.', 'Cannot predict now.', 'Concentrate and ask again.',
  "Don't count on it.", 'My reply is no.', 'My sources say no.', 'Outlook not so good.', 'Very doubtful.',
];

export const JOKES = [
  "Why don't skeletons fight each other? They don't have the guts.",
  'I told my computer I needed a break. It said: "No problem, I\'ll go to sleep."',
  'Why did the scarecrow win an award? He was outstanding in his field.',
  'What do you call fake spaghetti? An impasta.',
  'Why do programmers prefer dark mode? Because light attracts bugs.',
  'Why did the math book look sad? It had too many problems.',
  'What do you call a fish with no eyes? A fsh.',
  "I'm reading a book about anti-gravity. It's impossible to put down.",
  "Why can't you trust atoms? They make up everything.",
  'What do you call a bear with no teeth? A gummy bear.',
  'Why did the bicycle fall over? It was two-tired.',
  'What did the ocean say to the beach? Nothing, it just waved.',
  'How does a penguin build its house? Igloos it together.',
  'Why was the computer cold? It left its Windows open.',
  'Why did the developer go broke? He used up all his cache.',
  "There are 10 kinds of people: those who understand binary and those who don't.",
  'Why did the golfer bring two pairs of pants? In case he got a hole in one.',
  'What do you call a sleeping dinosaur? A dino-snore.',
  'Why did the cookie go to the doctor? It felt crummy.',
  "What has keys but can't open locks? A piano.",
  "Parallel lines have so much in common. It's a shame they'll never meet.",
  'Why are otters so good at chatting? They float ideas all day.',
  "Why did the JavaScript developer wear glasses? Because he couldn't C#.",
  'What did one wall say to the other? "Meet you at the corner."',
];

export const FACTS = [
  'Octopuses have three hearts.',
  'Venus takes longer to spin once than to go around the Sun.',
  "Botanically, bananas are berries but strawberries aren't.",
  'Sharks have been around longer than trees.',
  'Wombat poop is cube-shaped.',
  'Sea otters hold hands while they sleep so they do not drift apart.',
  'A group of flamingos is called a flamboyance.',
  'There are more possible games of chess than atoms in the observable universe.',
  'Butterflies taste with their feet.',
  'The shortest war in history, between Britain and Zanzibar in 1896, lasted under an hour.',
  'A lightning bolt is about five times hotter than the surface of the Sun.',
  'Sea otters have the thickest fur of any animal.',
  'Venus is the hottest planet, even though Mercury is closer to the Sun.',
  'Sunlight takes about 8 minutes to reach Earth.',
  "The unicorn is Scotland's national animal.",
  "Peanuts aren't nuts: they are legumes, like beans and peas.",
  "An ostrich's eye is bigger than its brain.",
  'Saturn is less dense than water.',
  'Honey kept sealed can stay edible for thousands of years.',
  'Koalas sleep up to about 20 hours a day.',
  'The Eiffel Tower grows a few centimetres in summer as its iron expands.',
  'A blue whale is the largest animal known to have ever lived.',
];

/** [question, correct answer, three wrong answers] */
export const TRIVIA = [
  ['What is the largest planet in our solar system?', 'Jupiter', 'Saturn', 'Neptune', 'Earth'],
  ['How many legs does a spider have?', '8', '6', '10', '12'],
  ['Which gas do plants take from the air to make food?', 'Carbon dioxide', 'Oxygen', 'Nitrogen', 'Helium'],
  ['What is the capital of Japan?', 'Tokyo', 'Kyoto', 'Osaka', 'Seoul'],
  ['Which ocean is the largest?', 'Pacific', 'Atlantic', 'Indian', 'Arctic'],
  ['How many continents are there?', '7', '5', '6', '8'],
  ['Which planet is called the Red Planet?', 'Mars', 'Venus', 'Jupiter', 'Mercury'],
  ['What is the hardest natural material?', 'Diamond', 'Gold', 'Iron', 'Quartz'],
  ['How many sides does a hexagon have?', '6', '5', '7', '8'],
  ['What is the largest mammal?', 'Blue whale', 'African elephant', 'Giraffe', 'Orca'],
  ['Which language runs in web browsers next to HTML and CSS?', 'JavaScript', 'Python', 'C++', 'Kotlin'],
  ['Who painted the Mona Lisa?', 'Leonardo da Vinci', 'Michelangelo', 'Vincent van Gogh', 'Pablo Picasso'],
  ['At what temperature (°C) does water freeze?', '0', '32', '-10', '100'],
  ['What is the smallest prime number?', '2', '1', '3', '0'],
  ['In which country are the pyramids of Giza?', 'Egypt', 'Mexico', 'Peru', 'Greece'],
  ['How many minutes are in a day?', '1440', '1240', '1400', '2400'],
  ['What is the chemical symbol for gold?', 'Au', 'Ag', 'Go', 'Gd'],
  ['Which instrument usually has 88 keys?', 'Piano', 'Guitar', 'Violin', 'Flute'],
  ['What does CPU stand for?', 'Central Processing Unit', 'Computer Personal Unit', 'Central Program Utility', 'Core Power Unit'],
  ['What is the tallest mountain above sea level?', 'Mount Everest', 'K2', 'Kilimanjaro', 'Mont Blanc'],
  ['How many players does a soccer team have on the field?', '11', '10', '9', '12'],
  ['Which colour do you get by mixing blue and yellow paint?', 'Green', 'Purple', 'Orange', 'Brown'],
  ['What is the largest organ of the human body?', 'Skin', 'Liver', 'Brain', 'Lungs'],
  ['How many bits are in a byte?', '8', '4', '16', '10'],
  ['Which planet has the best-known rings?', 'Saturn', 'Mars', 'Mercury', 'Venus'],
  ['What do bees make?', 'Honey', 'Milk', 'Silk', 'Wax paper'],
];

export const pick = (list, random = Math.random) => list[Math.floor(random() * list.length)];

/** FNV-1a: the same text always gives the same number (ship and rate answers stay the same when asked again). */
export function stableNumber(text) {
  let hash = 0x811c9dc5;
  for (const char of String(text)) {
    hash ^= char.codePointAt(0);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

/** "2d6+3" -> { rolls, modifier, total, count, sides } or { error }. */
export function roll(spec = '1d6', random = Math.random) {
  const match = /^\s*(\d*)\s*d\s*(\d+)\s*(?:([+-])\s*(\d+))?\s*$/i.exec(spec || '1d6');
  if (!match) return { error: 'Use dice like `d20`, `2d6` or `3d8+2`.' };
  const count = match[1] ? Number(match[1]) : 1, sides = Number(match[2]);
  const modifier = match[3] ? (match[3] === '-' ? -1 : 1) * Number(match[4]) : 0;
  if (count < 1 || count > 20) return { error: 'Roll between 1 and 20 dice.' };
  if (sides < 2 || sides > 1000) return { error: 'Dice need between 2 and 1000 sides.' };
  if (Math.abs(modifier) > 1000) return { error: 'Keep the bonus between -1000 and +1000.' };
  const rolls = Array.from({ length: count }, () => 1 + Math.floor(random() * sides));
  return { rolls, modifier, total: rolls.reduce((a, b) => a + b, 0) + modifier, count, sides };
}

const BEATS = { rock: 'scissors', paper: 'rock', scissors: 'paper' };
export const RPS_EMOJI = { rock: '🪨', paper: '📄', scissors: '✂️' };

export function rps(choice, random = Math.random) {
  const bot = pick(Object.keys(BEATS), random);
  const result = choice === bot ? 'tie' : BEATS[choice] === bot ? 'win' : 'lose';
  return { bot, result };
}

/** "pizza, tacos, sushi" -> one of them, or null with fewer than two options. */
export function choose(text, random = Math.random) {
  const options = String(text).split(/,|\bor\b|\|/i).map(s => s.trim()).filter(Boolean);
  return options.length >= 2 ? { choice: pick(options, random), options } : null;
}

/** Love match of two people, 0-100, the same both ways round. */
export function ship(a, b) {
  return stableNumber([String(a), String(b)].sort().join('💞')) % 101;
}

export function shipLine(score) {
  if (score >= 90) return 'Soulmates! 💍';
  if (score >= 70) return 'A great match! 💖';
  if (score >= 50) return 'There is something there. 💕';
  if (score >= 30) return 'Maybe as friends. 🤝';
  return 'Not meant to be. 💔';
}

/** Any thing out of 10, always the same for the same thing. */
export function rate(thing) {
  const key = String(thing).toLowerCase().replace(/\s+/g, ' ').trim();
  if (/^(kani|kelus|kelus corp\.?)$/.test(key)) return 10;
  return stableNumber(key) % 11;
}

/** A trivia question with its answers in a random order: { number, question, answers: [{ text, index }] }. */
export function triviaQuestion(random = Math.random) {
  const number = Math.floor(random() * TRIVIA.length);
  const [question, ...texts] = TRIVIA[number];
  const answers = texts.map((text, index) => ({ text, index }));
  for (let i = answers.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [answers[i], answers[j]] = [answers[j], answers[i]];
  }
  return { number, question, answers };
}

/** Poll answers from "a, b, c": 2-10 distinct answers of at most 55 characters. */
export function pollAnswers(text) {
  const answers = [...new Set(String(text).split(',').map(s => s.trim().slice(0, 55)).filter(Boolean))];
  return answers.length >= 2 && answers.length <= 10 ? answers : null;
}
